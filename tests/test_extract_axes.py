"""Unit and integration tests for domain-agnostic multi-axis evidence extraction."""

from __future__ import annotations

from pathlib import Path

import yaml

from scriptorium.core.config import ScriptoriumConfig
from scriptorium.extract.axes import AxisDefinition, extract_axes_evidence, load_axes_from_yaml
from scriptorium.index.embedder import DeterministicHashEmbedder
from scriptorium.index.pipeline import run_index
from scriptorium.ingest.pipeline import run_ingest
from scriptorium.retrieve.hybrid import HybridRetriever

SAMPLE_EN = """# Archival Protocol Notes

## Seafront Narrative

It was said that a new person had appeared on the sea-front: a lady with a little dog.
Dmitri Dmitritch Gurov had been a fortnight at Yalta and watched the white Pomeranian dog
walking beside her near Verney's pavilion.

## Technical Safeguards

The MCP server exposes read-only retrieval tools backed by CDX archival timestamps and
strict UTF-8 verification without relying on external APIs.
"""

SAMPLE_RU = """# Заметки об архиве

## Больничный флигель

В больничном дворе стоит небольшой флигель, окруженный репейником и крапивой.
Доктор Андрей Ефимыч Рагин беседовал с Иваном Дмитричем Громовым о стоицизме и
исторических изданиях советских ЭВМ в библиотеке.
"""


def _build_offline_corpus(tmp_path: Path) -> Path:
    raw_dir = tmp_path / "inputs"
    raw_dir.mkdir()
    (raw_dir / "en.md").write_text(SAMPLE_EN, encoding="utf-8", newline="\n")
    (raw_dir / "ru.md").write_text(SAMPLE_RU, encoding="utf-8", newline="\n")

    cfg = ScriptoriumConfig.model_validate(
        {
            "project": {"name": "axes-test", "version": "0.1.0", "corpus_id": "axes_v1"},
            "targets": [{"name": "local", "uri": str(raw_dir), "type": "files"}],
        }
    )
    corpus_dir = tmp_path / "corpora" / "axes_v1"
    run_ingest(cfg, output_dir=corpus_dir, min_words=10)
    run_index(cfg, corpus_dir=corpus_dir, embedder=DeterministicHashEmbedder(), max_chars=400)
    return corpus_dir


def test_load_axes_from_yaml_supports_list_mapping_and_structured_formats(tmp_path: Path) -> None:
    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text(yaml.safe_dump(["axis one", "axis two"]), encoding="utf-8")
    loaded_list = load_axes_from_yaml(list_yaml)
    assert [a.name for a in loaded_list] == ["axis one", "axis two"]
    assert loaded_list[0].queries == ["axis one"]

    map_yaml = tmp_path / "map.yaml"
    map_yaml.write_text(
        yaml.safe_dump({"protocol": ["MCP read-only", "CDX timestamps"], "yalta": "white dog"}),
        encoding="utf-8",
    )
    loaded_map = load_axes_from_yaml(map_yaml)
    assert loaded_map[0].name == "protocol"
    assert loaded_map[0].queries == ["MCP read-only", "CDX timestamps"]
    assert loaded_map[1].queries == ["white dog"]

    struct_yaml = tmp_path / "struct.yaml"
    struct_yaml.write_text(
        yaml.safe_dump(
            {
                "axes": [
                    {
                        "name": "tech",
                        "queries": ["MCP server", "CDX archive"],
                        "acronyms": ["MCP", "CDX"],
                        "lang": "en",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded_struct = load_axes_from_yaml(struct_yaml)
    assert len(loaded_struct) == 1
    assert loaded_struct[0].acronyms == ["MCP", "CDX"]
    assert loaded_struct[0].lang == "en"


def test_extract_axes_evidence_fuses_queries_and_audits_acronyms(tmp_path: Path) -> None:
    corpus_dir = _build_offline_corpus(tmp_path)
    retriever = HybridRetriever(corpus_dir, embedder=DeterministicHashEmbedder())

    axes = [
        AxisDefinition(
            name="technical_protocol",
            queries=["MCP read-only server", "CDX archival timestamps"],
            acronyms=["MCP", "CDX"],
            lang="en",
        ),
        "больничный флигель ЭВМ",
    ]
    result = extract_axes_evidence(retriever, axes, k=3, mode="hybrid")

    assert result.corpus == "axes_v1"
    assert result.axes == ["technical_protocol", "больничный флигель ЭВМ"]
    assert result.summary["total_axes"] == 2
    assert result.summary["axes_with_evidence"] == 2

    tech_items = result.evidence_by_axis["technical_protocol"]
    assert len(tech_items) >= 1
    assert "MCP" in tech_items[0].acronym_matches
    assert "CDX" in tech_items[0].acronym_matches
    assert len(tech_items[0].matched_queries) >= 1

    ru_items = result.evidence_by_axis["больничный флигель ЭВМ"]
    assert len(ru_items) >= 1
    assert "ЭВМ" in ru_items[0].acronym_matches
    assert ru_items[0].citation.lang == "ru"
