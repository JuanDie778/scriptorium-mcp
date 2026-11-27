"""Domain-agnostic multi-axis evidence extraction with Gate 6 acronym auditing."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from scriptorium.core.models import Citation, SearchResult
from scriptorium.index.bm25_store import (
    _UNICODE_WORD_RE,
    is_short_acronym,
    match_acronym_boundaries,
)
from scriptorium.retrieve.hybrid import DEFAULT_RRF_K, HybridRetriever, reciprocal_rank_fusion


class AxisDefinition(BaseModel):
    """User-supplied conceptual or analytical axis for structured evidence gathering."""

    name: str = Field(..., min_length=1)
    queries: list[str] = Field(default_factory=list)
    acronyms: list[str] = Field(default_factory=list)
    lang: str | None = None


class AxisEvidenceItem(BaseModel):
    """Single verified evidence chunk grouped under an analytical axis."""

    chunk_id: str
    text: str
    score: float
    matched_queries: list[str] = Field(default_factory=list)
    acronym_matches: dict[str, list[tuple[int, int]]] = Field(default_factory=dict)
    citation: Citation


class AxisExtractionResult(BaseModel):
    """Structured multi-axis retrieval output (strictly evidence, never generated prose)."""

    corpus: str
    mode: Literal["hybrid", "dense", "lexical"]
    k: int
    axes: list[str]
    evidence_by_axis: dict[str, list[AxisEvidenceItem]]
    summary: dict[str, Any]


def parse_axes_yaml_text(
    yaml_text: str,
    *,
    source_label: str = "inline YAML",
) -> list[AxisDefinition]:
    """Parse user-defined analytical axes from YAML text (list, mapping, or structured schema)."""
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML axes definition ({source_label}): {exc}") from exc

    if isinstance(raw, list):
        return [_coerce_axis(item) for item in raw]
    if isinstance(raw, dict):
        if "axes" in raw and isinstance(raw["axes"], list):
            return [_coerce_axis(item) for item in raw["axes"]]
        axes: list[AxisDefinition] = []
        for key, value in raw.items():
            if isinstance(value, str):
                axes.append(_coerce_axis({"name": str(key), "queries": [value]}))
            elif isinstance(value, list):
                axes.append(_coerce_axis({"name": str(key), "queries": [str(q) for q in value]}))
            elif isinstance(value, dict):
                axes.append(_coerce_axis({"name": str(key), **value}))
            else:
                raise ValueError(f"Unsupported axis value for '{key}': {type(value).__name__}")
        return axes
    raise ValueError(f"Expected YAML list or mapping for axes definition: {source_label}")


def load_axes_from_yaml(path: Path) -> list[AxisDefinition]:
    """Load user-defined analytical axes from a YAML file (list, mapping, or structured schema)."""
    file_path = Path(path)
    return parse_axes_yaml_text(
        file_path.read_text(encoding="utf-8"),
        source_label=str(file_path),
    )


def _coerce_axis(item: str | dict[str, Any] | AxisDefinition) -> AxisDefinition:
    if isinstance(item, AxisDefinition):
        if not item.name.strip():
            raise ValueError("Axis name must not be empty.")
        if not item.queries:
            return item.model_copy(update={"queries": [item.name]})
        return item
    if isinstance(item, str):
        cleaned = item.strip()
        if not cleaned:
            raise ValueError("Axis string must not be empty.")
        return AxisDefinition(name=cleaned, queries=[cleaned])
    if isinstance(item, dict):
        axis = AxisDefinition.model_validate(item)
        if not axis.name.strip():
            raise ValueError("Axis name must not be empty.")
        if not axis.queries:
            axis = axis.model_copy(update={"queries": [axis.name]})
        return axis
    raise TypeError(f"Unsupported axis definition type: {type(item).__name__}")


def _collect_axis_acronyms(axis: AxisDefinition) -> list[str]:
    found: list[str] = []
    for acr in axis.acronyms:
        if acr and acr not in found:
            found.append(acr)
    for query in axis.queries:
        for tok in _UNICODE_WORD_RE.findall(query):
            if is_short_acronym(tok) and tok not in found:
                found.append(tok)
    return found


def extract_axes_evidence(
    retriever: HybridRetriever,
    axes: Sequence[str | dict[str, Any] | AxisDefinition],
    *,
    k: int = 5,
    mode: Literal["hybrid", "dense", "lexical"] = "hybrid",
    lang: str | None = None,
    rrf_k: int = DEFAULT_RRF_K,
) -> AxisExtractionResult:
    """Gather deterministically verified evidence grouped across arbitrary user-defined axes."""
    parsed_axes = [_coerce_axis(axis) for axis in axes]
    evidence_by_axis: dict[str, list[AxisEvidenceItem]] = {}
    unique_chunks: set[str] = set()
    unique_docs: set[str] = set()
    languages_seen: set[str] = set()

    for axis in parsed_axes:
        acronyms = _collect_axis_acronyms(axis)
        axis_lang = axis.lang if axis.lang is not None else lang

        by_chunk_id: dict[str, SearchResult] = {}
        matched_queries_map: dict[str, list[str]] = {}
        ranked_lists: list[list[tuple[str, float]]] = []

        valid_queries = [q.strip() for q in axis.queries if q and q.strip()]
        for query in valid_queries:
            hits = retriever.search(
                query,
                k=max(k, 1),
                mode=mode,
                lang=axis_lang,
                verify_spans=True,
            )
            ranked_lists.append([(h.chunk_id, h.score) for h in hits])
            for hit in hits:
                by_chunk_id.setdefault(hit.chunk_id, hit)
                matched_queries_map.setdefault(hit.chunk_id, [])
                if query not in matched_queries_map[hit.chunk_id]:
                    matched_queries_map[hit.chunk_id].append(query)

        items: list[AxisEvidenceItem] = []
        if len(valid_queries) <= 1:
            ordered = list(by_chunk_id.values())[: max(k, 0)]
            scored_pairs = [(h.chunk_id, h.score) for h in ordered]
        else:
            scored_pairs = reciprocal_rank_fusion(ranked_lists, k=rrf_k)[: max(k, 0)]

        for chunk_id, score in scored_pairs:
            base = by_chunk_id[chunk_id]
            acronym_hits: dict[str, list[tuple[int, int]]] = {}
            for acr in acronyms:
                spans = match_acronym_boundaries(base.text, acr)
                if spans:
                    acronym_hits[acr] = spans

            items.append(
                AxisEvidenceItem(
                    chunk_id=base.chunk_id,
                    text=base.text,
                    score=round(float(score), 6),
                    matched_queries=matched_queries_map.get(chunk_id, []),
                    acronym_matches=acronym_hits,
                    citation=base.citation,
                )
            )
            unique_chunks.add(base.chunk_id)
            unique_docs.add(base.citation.doc_id)
            languages_seen.add(base.citation.lang)

        evidence_by_axis[axis.name] = items

    axes_with_evidence = sum(1 for items in evidence_by_axis.values() if items)
    return AxisExtractionResult(
        corpus=retriever.corpus_info.id,
        mode=mode,
        k=k,
        axes=[axis.name for axis in parsed_axes],
        evidence_by_axis=evidence_by_axis,
        summary={
            "total_axes": len(parsed_axes),
            "axes_with_evidence": axes_with_evidence,
            "unique_chunks": len(unique_chunks),
            "unique_docs": len(unique_docs),
            "languages": sorted(languages_seen),
        },
    )
