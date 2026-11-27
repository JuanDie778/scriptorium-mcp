"""Offline end-to-end tests for M2 indexing, RRF hybrid retrieval, tamper guard, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from scriptorium.cli import app
from scriptorium.index.embedder import DeterministicHashEmbedder, EmbeddingModelMismatchError
from scriptorium.retrieve.hybrid import (
    HybridRetriever,
    SpanVerificationError,
    reciprocal_rank_fusion,
    verify_corpus_citations,
)

runner = CliRunner()

EN_DOC = """# The Lady with the Dog

## Chapter I — Yalta Promenade

It was said that a new person had appeared on the sea-front: a lady with a little dog.
Dmitri Dmitritch Gurov, who had by then been a fortnight at Yalta, and so was fairly at home
there, had begun to take an interest in new arrivals. Sitting in Verney's pavilion, he saw
walking on the sea-front a fair-haired young lady wearing a beret; a white Pomeranian dog
was running behind her along the promenade.

## Chapter II — Technical Appendix

This archive note documents the MCP retrieval contract and CDX archive boundaries for
historical literary editions without relying on proprietary cloud search APIs.
"""

RU_DOC = """# Палата номер шесть

## Глава I — Больничный флигель

В больничном дворе стоит небольшой флигель, окруженный целым лесом репейника, крапивы и
дикой конопли. Крыша на нем ржавая, труба наполовину обвалилась, ступеньки у крыльца
сгнили и поросли травой, а от штукатурки остались одни только следы. Доктор Андрей
Ефимыч Рагин часто заходил в палату поговорить с Иваном Дмитричем Громовым о стоицизме.
"""


def test_reciprocal_rank_fusion_exact_scoring_and_deterministic_order() -> None:
    fused = reciprocal_rank_fusion(
        [
            [("a", 10.0), ("b", 8.0), ("c", 5.0)],
            [("b", 0.9), ("c", 0.8), ("d", 0.7)],
        ],
        k=60,
    )
    scores = dict(fused)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["d"] == pytest.approx(1 / 63)
    assert fused[0][0] == "b"
    assert fused[1][0] == "c"


def test_full_offline_ingest_index_search_idempotency_and_tamper_detection(tmp_path: Path) -> None:
    inputs_dir = tmp_path / "raw_inputs"
    inputs_dir.mkdir()
    (inputs_dir / "lady_en.md").write_text(EN_DOC, encoding="utf-8", newline="\n")
    (inputs_dir / "ward6_ru.md").write_text(RU_DOC, encoding="utf-8", newline="\n")

    cfg_path = tmp_path / "corpus.yaml"
    cfg_data = {
        "project": {"name": "bilingual-test", "version": "0.1.0", "corpus_id": "bilingual_m2"},
        "targets": [
            {
                "name": "local_texts",
                "uri": str(inputs_dir),
                "type": "files",
                "lang": "auto",
                "encoding_hint": "utf-8",
            }
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    corpus_dir = tmp_path / "data" / "corpora" / "bilingual_m2"

    # 1. CLI ingest
    res_ingest = runner.invoke(
        app,
        ["ingest", str(cfg_path), "--output-dir", str(corpus_dir), "--min-words", "20"],
    )
    assert res_ingest.exit_code == 0, res_ingest.stdout

    # 2. CLI index (100% offline deterministic hash embedder)
    res_index = runner.invoke(
        app,
        [
            "index",
            str(cfg_path),
            "--output-dir",
            str(corpus_dir),
            "--embedder-backend",
            "hash",
            "--max-chars",
            "450",
            "--overlap-chars",
            "50",
        ],
    )
    assert res_index.exit_code == 0, res_index.stdout
    assert "verified=100.0%" in res_index.stdout
    assert "anomalies=0" in res_index.stdout

    # Verify canonical disk layout
    assert (corpus_dir / "normalized").is_dir()
    assert (corpus_dir / "manifest.jsonl").exists()
    assert (corpus_dir / "ingest_report.json").exists()
    assert (corpus_dir / "chroma_db").is_dir()
    assert (corpus_dir / "bm25").is_dir()
    assert (corpus_dir / "corpus_info.json").exists()
    assert (corpus_dir / "index_report.json").exists()

    info = json.loads((corpus_dir / "corpus_info.json").read_text(encoding="utf-8"))
    assert info["id"] == "bilingual_m2"
    assert info["docs"] == 2
    assert info["chunks"] >= 2
    assert info["languages"] == ["en", "ru"]
    assert info["embedding_dimensions"] == 384
    assert info["distance_metric"] == "cosine"

    # 3. Idempotent re-index must produce 0% duplicate vectors!
    res_reindex = runner.invoke(
        app,
        [
            "index",
            str(cfg_path),
            "--output-dir",
            str(corpus_dir),
            "--embedder-backend",
            "hash",
            "--max-chars",
            "450",
            "--overlap-chars",
            "50",
        ],
    )
    assert res_reindex.exit_code == 0, res_reindex.stdout
    report_after = json.loads((corpus_dir / "index_report.json").read_text(encoding="utf-8"))
    assert report_after["chroma_vector_count"] == report_after["chunks_indexed"]
    assert report_after["citation_verifiability_rate"] == 1.0

    # 4. Deterministic 100% citation verifiability check
    ver = verify_corpus_citations(corpus_dir)
    assert ver["verifiability_rate"] == 1.0
    assert ver["failures"] == []

    # 5. CLI search in hybrid, dense, and lexical modes + lang filtering
    for mode in ("hybrid", "dense", "lexical"):
        res_search = runner.invoke(
            app,
            [
                "search",
                "Yalta Pomeranian dog",
                "--corpus-dir",
                str(corpus_dir),
                "--mode",
                mode,
                "--lang",
                "en",
                "--k",
                "3",
                "--embedder-backend",
                "hash",
                "--json",
            ],
        )
        assert res_search.exit_code == 0, res_search.stdout
        payload = json.loads(res_search.stdout)
        assert len(payload["results"]) >= 1
        assert all(item["citation"]["lang"] == "en" for item in payload["results"])
        assert "Pomeranian" in payload["results"][0]["text"]

    # Russian query with lang="ru"
    res_ru = runner.invoke(
        app,
        [
            "search",
            "больничный флигель стоицизме",
            "--corpus",
            "bilingual_m2",
            "--data-dir",
            str(tmp_path / "data" / "corpora"),
            "--mode",
            "hybrid",
            "--lang",
            "ru",
            "--embedder-backend",
            "hash",
            "--json",
        ],
    )
    assert res_ru.exit_code == 0, res_ru.stdout
    ru_payload = json.loads(res_ru.stdout)
    assert len(ru_payload["results"]) >= 1
    assert all(item["citation"]["lang"] == "ru" for item in ru_payload["results"])

    # 6. Gate 4 mismatch guard during retrieval
    wrong_retriever = HybridRetriever(
        corpus_dir,
        embedder=DeterministicHashEmbedder(model_name="other/wrong-model", dimensions=384),
    )
    with pytest.raises(EmbeddingModelMismatchError):
        wrong_retriever.search("Yalta", mode="hybrid")

    # 7. Verified get_source by chunk_id and doc_id
    retriever = HybridRetriever(corpus_dir, embedder=DeterministicHashEmbedder())
    top_hit = retriever.search("MCP retrieval contract", mode="hybrid", k=1)[0]
    src_chunk = retriever.get_source(chunk_id=top_hit.chunk_id, window=80)
    assert src_chunk is not None
    assert src_chunk["verified"] is True
    assert src_chunk["matched_text"] == top_hit.text
    assert top_hit.text in src_chunk["context_text"]

    src_doc = retriever.get_source(doc_id=top_hit.citation.doc_id, window=100)
    assert src_doc is not None
    assert src_doc["verified"] is True

    # 8. Disk tampering triggers hard SpanVerificationError!
    md_file = corpus_dir / "normalized" / f"{top_hit.citation.doc_id}.md"
    original_disk = md_file.read_text(encoding="utf-8")
    md_file.write_text(original_disk + "\nTAMPERED", encoding="utf-8", newline="\n")

    tampered_retriever = HybridRetriever(corpus_dir, embedder=DeterministicHashEmbedder())
    with pytest.raises(SpanVerificationError):
        tampered_retriever.search("MCP retrieval contract", mode="hybrid", k=1)

    # Restore file and verify non-matching lang filter and empty query edge cases
    md_file.write_text(original_disk, encoding="utf-8", newline="\n")
    clean_retriever = HybridRetriever(corpus_dir, embedder=DeterministicHashEmbedder())
    assert clean_retriever.search("Yalta", mode="hybrid", lang="es") == []
    assert clean_retriever.search("Yalta", mode="dense", lang="es") == []
    assert clean_retriever.search("Yalta", mode="lexical", lang="es") == []
    assert clean_retriever.search("   ", mode="hybrid") == []


def test_empty_corpus_index_and_search_handle_zero_chunks_cleanly(tmp_path: Path) -> None:
    empty_inputs = tmp_path / "empty_inputs"
    empty_inputs.mkdir()
    (empty_inputs / "stub.txt").write_text("tiny stub", encoding="utf-8")

    cfg_path = tmp_path / "empty.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "project": {"name": "empty", "version": "0.1.0", "corpus_id": "empty_v1"},
                "targets": [{"name": "t", "uri": str(empty_inputs), "type": "files"}],
            }
        ),
        encoding="utf-8",
    )
    corpus_dir = tmp_path / "corpora" / "empty_v1"

    assert runner.invoke(
        app, ["ingest", str(cfg_path), "--output-dir", str(corpus_dir), "--min-words", "50"]
    ).exit_code == 0
    assert runner.invoke(
        app,
        ["index", str(cfg_path), "--output-dir", str(corpus_dir), "--embedder-backend", "hash"],
    ).exit_code == 0

    retriever = HybridRetriever(corpus_dir, embedder=DeterministicHashEmbedder())
    assert retriever.search("anything", mode="hybrid") == []
    assert retriever.search("anything", mode="dense") == []
    assert retriever.search("anything", mode="lexical") == []
    assert verify_corpus_citations(corpus_dir)["verifiability_rate"] == 1.0


def test_reindex_after_doc_deletion_and_chunk_change_prunes_stale_chroma_vectors(
    tmp_path: Path,
) -> None:
    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir()
    (inputs_dir / "lady_en.md").write_text(EN_DOC, encoding="utf-8", newline="\n")
    (inputs_dir / "ward6_ru.md").write_text(RU_DOC, encoding="utf-8", newline="\n")

    cfg_path = tmp_path / "prune.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "project": {"name": "prune", "version": "0.1.0", "corpus_id": "prune_v1"},
                "targets": [{"name": "local", "uri": str(inputs_dir), "type": "files"}],
            }
        ),
        encoding="utf-8",
    )
    corpus_dir = tmp_path / "corpora" / "prune_v1"

    assert runner.invoke(
        app, ["ingest", str(cfg_path), "--output-dir", str(corpus_dir), "--min-words", "10"]
    ).exit_code == 0
    assert runner.invoke(
        app,
        [
            "index",
            str(cfg_path),
            "--output-dir",
            str(corpus_dir),
            "--embedder-backend",
            "hash",
            "--max-chars",
            "260",
            "--overlap-chars",
            "30",
        ],
    ).exit_code == 0

    # Delete Russian doc, re-ingest, and re-index with larger max_chars.
    (inputs_dir / "ward6_ru.md").unlink()
    assert runner.invoke(
        app, ["ingest", str(cfg_path), "--output-dir", str(corpus_dir), "--min-words", "10"]
    ).exit_code == 0
    assert len(list((corpus_dir / "normalized").glob("*.md"))) == 1

    assert runner.invoke(
        app,
        [
            "index",
            str(cfg_path),
            "--output-dir",
            str(corpus_dir),
            "--embedder-backend",
            "hash",
            "--max-chars",
            "500",
            "--overlap-chars",
            "30",
        ],
    ).exit_code == 0

    report = json.loads((corpus_dir / "index_report.json").read_text(encoding="utf-8"))
    assert report["chroma_vector_count"] == report["chunks_indexed"]
    assert report["bm25_chunk_count"] == report["chunks_indexed"]

    retriever = HybridRetriever(corpus_dir, embedder=DeterministicHashEmbedder())
    dense_hits = retriever.search("больничный флигель Рагин", mode="dense", k=5)
    assert all(hit.citation.lang == "en" for hit in dense_hits)
    for hit in dense_hits:
        assert retriever.get_source(chunk_id=hit.chunk_id) is not None
