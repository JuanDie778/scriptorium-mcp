"""Reproducible retrieval benchmark engine and M4 demo orchestrator."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from pydantic import BaseModel, Field

from scriptorium.core.config import HardwareGovernance
from scriptorium.core.models import SearchResult
from scriptorium.core.resource_guard import ResourceGuard
from scriptorium.evaluate.demo_corpus import (
    DEFAULT_USER_AGENT,
    DemoCorpusPrepReport,
    build_demo_scriptorium_config,
    fetch_and_prepare_demo_corpus,
    load_corpus_manifest,
)
from scriptorium.evaluate.etl_benchmark import (
    format_markdown_table as format_etl_markdown_table,
)
from scriptorium.evaluate.etl_benchmark import run_etl_benchmark
from scriptorium.index.embedder import (
    DEFAULT_EMBEDDING_MODEL,
    Embedder,
    resolve_embedder,
)
from scriptorium.index.pipeline import IndexReport, run_index
from scriptorium.ingest.pipeline import IngestReport, default_corpus_dir, run_ingest
from scriptorium.retrieve.hybrid import (
    DEFAULT_RRF_K,
    HybridRetriever,
    verify_corpus_citations,
)

RetrievalMode = Literal["lexical", "dense", "hybrid"]
GoldenSubset = Literal["monolingual_en", "monolingual_ru", "cross_lingual_en_ru"]

SUBSET_ORDER: tuple[GoldenSubset, ...] = (
    "monolingual_en",
    "monolingual_ru",
    "cross_lingual_en_ru",
)
MODE_ORDER: tuple[RetrievalMode, ...] = ("lexical", "dense", "hybrid")

_WHITESPACE_RE = re.compile(r"\s+", re.UNICODE)


class GoldenQuery(BaseModel):
    """Single manually curated retrieval benchmark query with document & passage ground truth."""

    query_id: str = Field(..., min_length=1)
    subset: GoldenSubset
    pair_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    query_lang: str = Field(..., min_length=2)
    target_lang: str = Field(..., min_length=2)
    relevant_slugs: list[str] = Field(..., min_length=1)
    passage_anchors: list[str] = Field(..., min_length=1)


class QueryEvalRecord(BaseModel):
    """Per-query auditable evaluation trace."""

    query_id: str
    subset: GoldenSubset
    pair_id: str
    target_lang: str | None
    doc_recall_at_5: float
    doc_recall_at_10: float
    doc_mrr_at_10: float
    doc_first_rank: int | None
    passage_recall_at_5: float
    passage_recall_at_10: float
    passage_mrr_at_10: float
    passage_first_rank: int | None
    hits_returned: int
    latency_ms: float


class SubsetMetrics(BaseModel):
    """Aggregated document-level, passage-level, and latency metrics over a query slice."""

    query_count: int = Field(..., ge=0)
    doc_recall_at_5: float = Field(..., ge=0.0, le=1.0)
    doc_recall_at_10: float = Field(..., ge=0.0, le=1.0)
    doc_mrr_at_10: float = Field(..., ge=0.0, le=1.0)
    passage_recall_at_5: float = Field(..., ge=0.0, le=1.0)
    passage_recall_at_10: float = Field(..., ge=0.0, le=1.0)
    passage_mrr_at_10: float = Field(..., ge=0.0, le=1.0)
    latency_p50_ms: float = Field(..., ge=0.0)
    latency_p90_ms: float = Field(..., ge=0.0)
    latency_mean_ms: float = Field(..., ge=0.0)


class ModeEvaluation(BaseModel):
    """Complete evaluation summary for a single retrieval mode (lexical, dense, or hybrid)."""

    mode: RetrievalMode
    overall: SubsetMetrics
    by_subset: dict[str, SubsetMetrics]
    cross_lingual_unfiltered: SubsetMetrics | None = None
    verified_hits: int = Field(..., ge=0)
    total_hits: int = Field(..., ge=0)
    hit_verifiability_rate: float = Field(..., ge=0.0, le=1.0)
    per_query: list[QueryEvalRecord] = Field(default_factory=list)


class DiskFootprintMetrics(BaseModel):
    """Measured corpus and index footprint on disk."""

    raw_downloads_bytes: int = Field(default=0, ge=0)
    extracted_html_bytes: int = Field(default=0, ge=0)
    normalized_bytes: int = Field(default=0, ge=0)
    chroma_bytes: int = Field(default=0, ge=0)
    bm25_bytes: int = Field(default=0, ge=0)
    total_index_bytes: int = Field(default=0, ge=0)
    raw_downloads_mb: float = Field(default=0.0, ge=0.0)
    extracted_html_mb: float = Field(default=0.0, ge=0.0)
    normalized_mb: float = Field(default=0.0, ge=0.0)
    chroma_mb: float = Field(default=0.0, ge=0.0)
    bm25_mb: float = Field(default=0.0, ge=0.0)
    total_index_mb: float = Field(default=0.0, ge=0.0)
    index_expansion_ratio: float = Field(default=0.0, ge=0.0)


class RetrievalBenchmarkReport(BaseModel):
    """Full retrieval and citation-verifiability benchmark report."""

    corpus_id: str
    golden_set_path: str
    query_count: int
    k_eval: int = 10
    rrf_k: int = DEFAULT_RRF_K
    embedding_model: str
    embedding_dimensions: int
    distance_metric: str
    corpus_total_chunks: int
    corpus_verified_chunks: int
    corpus_citation_verifiability_rate: float
    modes: dict[str, ModeEvaluation]
    disk_footprint: DiskFootprintMetrics
    peak_rss_mb: float


class DemoBenchmarkReport(BaseModel):
    """End-to-end M4 demo report combining prep, ingest, index, retrieval, and ETL benchmarks."""

    environment: dict[str, Any]
    prep: DemoCorpusPrepReport
    ingest: IngestReport
    ingest_duration_sec: float
    index: IndexReport
    index_duration_sec: float
    retrieval: RetrievalBenchmarkReport
    etl: dict[str, Any]
    overall_peak_rss_mb: float


def load_golden_set(path: Path) -> list[GoldenQuery]:
    """Load and validate eval/golden_set.jsonl."""
    golden_path = Path(path)
    if not golden_path.exists():
        raise FileNotFoundError(f"Golden set file not found: {golden_path}")

    queries: list[GoldenQuery] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(
        golden_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            item = GoldenQuery.model_validate_json(stripped)
        except Exception as exc:
            raise ValueError(f"Invalid golden query at {golden_path}:{line_no}: {exc}") from exc
        if item.query_id in seen_ids:
            raise ValueError(f"Duplicate query_id '{item.query_id}' in {golden_path}")
        seen_ids.add(item.query_id)
        queries.append(item)

    if not queries:
        raise ValueError(f"Golden set contains zero queries: {golden_path}")
    return queries


def normalize_for_anchor_match(text: str) -> str:
    """Normalize case, Russian ё/е equivalence, quotes, and whitespace for passage anchor checks."""
    lowered = (
        text.casefold()
        .replace("ё", "е")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("—", "-")
        .replace("–", "-")
    )
    return _WHITESPACE_RE.sub(" ", lowered).strip()


def matches_passage_anchor(chunk_text: str, passage_anchors: Sequence[str]) -> bool:
    """Return True if normalized chunk_text contains at least one expected passage anchor."""
    norm_chunk = normalize_for_anchor_match(chunk_text)
    for anchor in passage_anchors:
        norm_anchor = normalize_for_anchor_match(anchor)
        if norm_anchor and norm_anchor in norm_chunk:
            return True
    return False


def _dir_size_bytes(directory: Path | None) -> int:
    if directory is None or not directory.exists():
        return 0
    total = 0
    for item in directory.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def _bytes_to_mb(byte_count: int) -> float:
    return round(byte_count / (1024 * 1024), 4)


def measure_disk_footprint(
    corpus_dir: Path,
    raw_dir: Path | None = None,
) -> DiskFootprintMetrics:
    """Measure raw, normalized, ChromaDB, and BM25 disk usage plus expansion ratio."""
    root = Path(corpus_dir)
    raw_downloads_bytes = _dir_size_bytes(raw_dir / "_downloads") if raw_dir is not None else 0
    extracted_html_bytes = _dir_size_bytes(raw_dir / "stories") if raw_dir is not None else 0
    normalized_bytes = _dir_size_bytes(root / "normalized")
    chroma_bytes = _dir_size_bytes(root / "chroma_db")
    bm25_bytes = _dir_size_bytes(root / "bm25")
    total_index_bytes = chroma_bytes + bm25_bytes
    expansion = round(total_index_bytes / normalized_bytes, 2) if normalized_bytes > 0 else 0.0

    return DiskFootprintMetrics(
        raw_downloads_bytes=raw_downloads_bytes,
        extracted_html_bytes=extracted_html_bytes,
        normalized_bytes=normalized_bytes,
        chroma_bytes=chroma_bytes,
        bm25_bytes=bm25_bytes,
        total_index_bytes=total_index_bytes,
        raw_downloads_mb=_bytes_to_mb(raw_downloads_bytes),
        extracted_html_mb=_bytes_to_mb(extracted_html_bytes),
        normalized_mb=_bytes_to_mb(normalized_bytes),
        chroma_mb=_bytes_to_mb(chroma_bytes),
        bm25_mb=_bytes_to_mb(bm25_bytes),
        total_index_mb=_bytes_to_mb(total_index_bytes),
        index_expansion_ratio=expansion,
    )


def _evaluate_single_query(
    query: GoldenQuery,
    hits: Sequence[SearchResult],
    relevant_doc_ids: set[str],
    *,
    latency_ms: float,
    effective_lang: str | None,
) -> QueryEvalRecord:
    top_5 = hits[:5]
    top_10 = hits[:10]

    matched_docs_5 = {h.citation.doc_id for h in top_5 if h.citation.doc_id in relevant_doc_ids}
    matched_docs_10 = {h.citation.doc_id for h in top_10 if h.citation.doc_id in relevant_doc_ids}
    denom = max(len(relevant_doc_ids), 1)
    doc_recall_5 = len(matched_docs_5) / denom
    doc_recall_10 = len(matched_docs_10) / denom

    doc_first_rank: int | None = None
    for rank, hit in enumerate(top_10, start=1):
        if hit.citation.doc_id in relevant_doc_ids:
            doc_first_rank = rank
            break
    doc_mrr_10 = (1.0 / doc_first_rank) if doc_first_rank is not None else 0.0

    def _is_passage_hit(hit: SearchResult) -> bool:
        return hit.citation.doc_id in relevant_doc_ids and matches_passage_anchor(
            hit.text,
            query.passage_anchors,
        )

    passage_recall_5 = 1.0 if any(_is_passage_hit(h) for h in top_5) else 0.0
    passage_recall_10 = 1.0 if any(_is_passage_hit(h) for h in top_10) else 0.0

    passage_first_rank: int | None = None
    for rank, hit in enumerate(top_10, start=1):
        if _is_passage_hit(hit):
            passage_first_rank = rank
            break
    passage_mrr_10 = (1.0 / passage_first_rank) if passage_first_rank is not None else 0.0

    return QueryEvalRecord(
        query_id=query.query_id,
        subset=query.subset,
        pair_id=query.pair_id,
        target_lang=effective_lang,
        doc_recall_at_5=round(doc_recall_5, 4),
        doc_recall_at_10=round(doc_recall_10, 4),
        doc_mrr_at_10=round(doc_mrr_10, 4),
        doc_first_rank=doc_first_rank,
        passage_recall_at_5=round(passage_recall_5, 4),
        passage_recall_at_10=round(passage_recall_10, 4),
        passage_mrr_at_10=round(passage_mrr_10, 4),
        passage_first_rank=passage_first_rank,
        hits_returned=len(hits),
        latency_ms=round(latency_ms, 2),
    )


def aggregate_subset_metrics(records: Sequence[QueryEvalRecord]) -> SubsetMetrics:
    """Aggregate mean Recall@5, Recall@10, MRR@10, and latency percentiles over query records."""
    if not records:
        return SubsetMetrics(
            query_count=0,
            doc_recall_at_5=0.0,
            doc_recall_at_10=0.0,
            doc_mrr_at_10=0.0,
            passage_recall_at_5=0.0,
            passage_recall_at_10=0.0,
            passage_mrr_at_10=0.0,
            latency_p50_ms=0.0,
            latency_p90_ms=0.0,
            latency_mean_ms=0.0,
        )

    n = len(records)
    latencies = [r.latency_ms for r in records]
    return SubsetMetrics(
        query_count=n,
        doc_recall_at_5=round(sum(r.doc_recall_at_5 for r in records) / n, 4),
        doc_recall_at_10=round(sum(r.doc_recall_at_10 for r in records) / n, 4),
        doc_mrr_at_10=round(sum(r.doc_mrr_at_10 for r in records) / n, 4),
        passage_recall_at_5=round(sum(r.passage_recall_at_5 for r in records) / n, 4),
        passage_recall_at_10=round(sum(r.passage_recall_at_10 for r in records) / n, 4),
        passage_mrr_at_10=round(sum(r.passage_mrr_at_10 for r in records) / n, 4),
        latency_p50_ms=round(float(np.percentile(latencies, 50)), 2),
        latency_p90_ms=round(float(np.percentile(latencies, 90)), 2),
        latency_mean_ms=round(float(np.mean(latencies)), 2),
    )


def _load_indexed_doc_ids(corpus_dir: Path) -> set[str]:
    manifest_path = Path(corpus_dir) / "manifest.jsonl"
    if not manifest_path.exists():
        return set()
    doc_ids: set[str] = set()
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if "doc_id" in rec:
                doc_ids.add(str(rec["doc_id"]))
    return doc_ids


def run_retrieval_benchmark(
    corpus_dir: Path,
    golden_set_path: Path,
    slug_to_doc_id: dict[str, str],
    *,
    embedder: Embedder,
    raw_dir: Path | None = None,
    k_eval: int = 10,
    rrf_k: int = DEFAULT_RRF_K,
    modes: Sequence[RetrievalMode] = MODE_ORDER,
) -> RetrievalBenchmarkReport:
    """Evaluate lexical, dense, and hybrid retrieval on golden_set.jsonl with 100% span checks."""
    if k_eval < 10:
        raise ValueError(
            f"k_eval must be >= 10 to compute Recall@10 and MRR@10 accurately (got {k_eval})."
        )
    root = Path(corpus_dir)
    queries = load_golden_set(golden_set_path)
    indexed_doc_ids = _load_indexed_doc_ids(root)

    for q in queries:
        for slug in q.relevant_slugs:
            if slug not in slug_to_doc_id:
                raise ValueError(
                    f"Golden query '{q.query_id}' references unknown story slug '{slug}'."
                )
            expected_id = slug_to_doc_id[slug]
            if indexed_doc_ids and expected_id not in indexed_doc_ids:
                raise ValueError(
                    f"Golden query '{q.query_id}' expects doc_id '{expected_id}' (slug='{slug}') "
                    f"which is absent from indexed corpus '{root}'."
                )

    guard = ResourceGuard(HardwareGovernance())
    guard.check_and_enforce("retrieval_benchmark_start")

    citation_audit = verify_corpus_citations(root)
    if citation_audit["verifiability_rate"] < 1.0:
        raise RuntimeError(
            f"Corpus citation verification below 100%: {citation_audit['failures'][:3]}"
        )

    retriever = HybridRetriever(root, embedder=embedder, rrf_k=rrf_k)

    mode_results: dict[str, ModeEvaluation] = {}
    for mode in modes:
        # Warm up indexes / model weights before measuring warm query latency.
        retriever.search(queries[0].query, k=1, mode=mode, verify_spans=False)

        per_query_records: list[QueryEvalRecord] = []
        total_hits = 0
        verified_hits = 0

        for q in queries:
            relevant_ids = {slug_to_doc_id[slug] for slug in q.relevant_slugs}
            t0 = time.perf_counter()
            hits = retriever.search(
                q.query,
                k=k_eval,
                mode=mode,
                lang=q.target_lang,
                verify_spans=True,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # verify_spans=True raises SpanVerificationError on any single mismatch.
            total_hits += len(hits)
            verified_hits += len(hits)
            per_query_records.append(
                _evaluate_single_query(
                    q,
                    hits,
                    relevant_ids,
                    latency_ms=elapsed_ms,
                    effective_lang=q.target_lang,
                )
            )
            guard.check_and_enforce(f"eval:{mode}:{q.query_id}")

        by_subset: dict[str, SubsetMetrics] = {}
        for subset_name in SUBSET_ORDER:
            subset_records = [r for r in per_query_records if r.subset == subset_name]
            if subset_records:
                by_subset[subset_name] = aggregate_subset_metrics(subset_records)

        # Evaluate cross-lingual queries without a language filter over the full bilingual pool.
        xling_queries = [q for q in queries if q.subset == "cross_lingual_en_ru"]
        xling_unfiltered_metrics: SubsetMetrics | None = None
        if xling_queries:
            unfiltered_records: list[QueryEvalRecord] = []
            for q in xling_queries:
                relevant_ids = {slug_to_doc_id[slug] for slug in q.relevant_slugs}
                t0 = time.perf_counter()
                hits = retriever.search(
                    q.query,
                    k=k_eval,
                    mode=mode,
                    lang=None,
                    verify_spans=True,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                total_hits += len(hits)
                verified_hits += len(hits)
                unfiltered_records.append(
                    _evaluate_single_query(
                        q,
                        hits,
                        relevant_ids,
                        latency_ms=elapsed_ms,
                        effective_lang=None,
                    )
                )
            xling_unfiltered_metrics = aggregate_subset_metrics(unfiltered_records)

        hit_rate = round(verified_hits / total_hits, 6) if total_hits > 0 else 1.0
        mode_results[mode] = ModeEvaluation(
            mode=mode,
            overall=aggregate_subset_metrics(per_query_records),
            by_subset=by_subset,
            cross_lingual_unfiltered=xling_unfiltered_metrics,
            verified_hits=verified_hits,
            total_hits=total_hits,
            hit_verifiability_rate=hit_rate,
            per_query=per_query_records,
        )

    guard.check_and_enforce("retrieval_benchmark_end")
    footprint = measure_disk_footprint(root, raw_dir=raw_dir)

    return RetrievalBenchmarkReport(
        corpus_id=retriever.corpus_info.id,
        golden_set_path=str(golden_set_path),
        query_count=len(queries),
        k_eval=k_eval,
        rrf_k=rrf_k,
        embedding_model=retriever.corpus_info.embedding_model,
        embedding_dimensions=int(retriever.corpus_info.embedding_dimensions or embedder.dimensions),
        distance_metric=retriever.corpus_info.distance_metric,
        corpus_total_chunks=int(citation_audit["total_chunks"]),
        corpus_verified_chunks=int(citation_audit["verified_chunks"]),
        corpus_citation_verifiability_rate=float(citation_audit["verifiability_rate"]),
        modes=mode_results,
        disk_footprint=footprint,
        peak_rss_mb=guard.peak_rss_mb,
    )


def run_demo_benchmark(
    *,
    manifest_path: Path = Path("corpus/manifest.yaml"),
    data_dir: Path = Path("data/corpora"),
    raw_dir: Path = Path("corpus/raw/chekhov_bilingual_v1"),
    golden_set_path: Path = Path("eval/golden_set.jsonl"),
    embedder_backend: Literal["sentence-transformers", "hash"] = "sentence-transformers",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    max_chars: int = 1000,
    overlap_chars: int = 120,
    offline: bool = False,
    verify_revision_fallback: bool = False,
    clean: bool = False,
    output_json: Path | None = None,
    output_markdown: Path | None = None,
    transport: httpx.BaseTransport | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    politeness_delay_sec: float = 0.2,
) -> DemoBenchmarkReport:
    """Orchestrate full M4 demo: fetch -> verify -> ETL eval -> ingest -> index -> retrieval."""
    # Run synthetic ETL benchmark before loading heavy ML weights so its RSS reflects pure ETL.
    etl_report = run_etl_benchmark()

    manifest = load_corpus_manifest(manifest_path)
    prep = fetch_and_prepare_demo_corpus(
        manifest_path,
        raw_dir,
        offline=offline,
        verify_revision_fallback=verify_revision_fallback,
        politeness_delay_sec=politeness_delay_sec,
        user_agent=DEFAULT_USER_AGENT,
        transport=transport,
        sleep_fn=sleep_fn,
    )

    cfg = build_demo_scriptorium_config(manifest, Path(prep.stories_dir))
    corpus_dir = default_corpus_dir(manifest.corpus_id, data_root=data_dir)
    if clean and corpus_dir.exists():
        shutil.rmtree(corpus_dir)

    t_ingest = time.perf_counter()
    ingest_report = run_ingest(cfg, output_dir=corpus_dir, min_words=50)
    ingest_duration_sec = round(time.perf_counter() - t_ingest, 3)

    embedder = resolve_embedder(backend=embedder_backend, model_name=embedding_model)

    t_index = time.perf_counter()
    index_report = run_index(
        cfg,
        corpus_dir=corpus_dir,
        embedder=embedder,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    index_duration_sec = round(time.perf_counter() - t_index, 3)

    retrieval_report = run_retrieval_benchmark(
        corpus_dir,
        golden_set_path,
        prep.story_doc_ids,
        embedder=embedder,
        raw_dir=raw_dir,
    )

    overall_peak_rss = round(
        max(
            ingest_report.peak_rss_mb,
            index_report.peak_rss_mb,
            retrieval_report.peak_rss_mb,
            float(etl_report["peak_rss_mb"]),
        ),
        2,
    )

    env_meta: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count_logical": os.cpu_count() or 1,
        "python_version": platform.python_version(),
        "embedder_backend": embedder_backend,
        "embedding_model": embedder.model_name,
        "embedding_dimensions": embedder.dimensions,
        "distance_metric": embedder.distance_metric,
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
        "inference_api_cost_usd": 0.0,
    }

    report = DemoBenchmarkReport(
        environment=env_meta,
        prep=prep,
        ingest=ingest_report,
        ingest_duration_sec=ingest_duration_sec,
        index=index_report,
        index_duration_sec=index_duration_sec,
        retrieval=retrieval_report,
        etl=etl_report,
        overall_peak_rss_mb=overall_peak_rss,
    )

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")

    if output_markdown is not None:
        md_path = Path(output_markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(
            format_demo_benchmark_markdown(report) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return report


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _dense_model_short_name(env: dict[str, Any]) -> str:
    if env.get("embedder_backend") == "hash":
        return "hash-stub"
    model_name = str(env.get("embedding_model") or "dense")
    short = model_name.rsplit("/", 1)[-1]
    if short == "paraphrase-multilingual-MiniLM-L12-v2":
        return "MiniLM-L12-v2"
    return short


def _mode_label(mode: str, *, dense_tag: str = "MiniLM-L12-v2", rrf_k: int = DEFAULT_RRF_K) -> str:
    labels = {
        "lexical": "BM25-only (Gate 6 stopwords)",
        "dense": f"Dense-only (`{dense_tag}`)",
        "hybrid": f"**Hybrid RRF (`k={rrf_k}`)**",
    }
    return labels.get(mode, mode)


def _subset_label(subset: str) -> str:
    labels = {
        "monolingual_en": "Monolingual EN (`en` -> `en`)",
        "monolingual_ru": "Monolingual RU (`ru` -> `ru`)",
        "cross_lingual_en_ru": "Cross-Lingual EN->RU (`lang='ru'`)",
    }
    return labels.get(subset, subset)


def format_demo_benchmark_markdown(report: DemoBenchmarkReport) -> str:
    """Render observed DemoBenchmarkReport values as publication-ready Markdown."""
    env = report.environment
    prep = report.prep
    ingest = report.ingest
    idx = report.index
    ret = report.retrieval
    fp = ret.disk_footprint

    corpus_id = ingest.corpus_id
    golden_posix = Path(ret.golden_set_path).as_posix()
    dense_tag = _dense_model_short_name(env)
    backend_label = (
        "offline hash stub"
        if env.get("embedder_backend") == "hash"
        else "CPU"
    )

    en_docs = ingest.languages.get("en", 0)
    ru_docs = ingest.languages.get("ru", 0)
    pair_count = prep.pair_count if prep.pair_count > 0 else min(en_docs, ru_docs)
    ws_artifacts = prep.wikisource_artifact_count
    pg_artifacts = prep.gutenberg_artifact_count
    if pg_artifacts + ws_artifacts == prep.artifacts_total and (
        pg_artifacts > 0 or ws_artifacts > 0
    ):
        artifact_breakdown = (
            f" (`{pg_artifacts}` Project Gutenberg volumes + "
            f"`{ws_artifacts}` Wikisource `oldid` pages)"
        )
    else:
        artifact_breakdown = ""

    docs_per_min = (
        round((ingest.docs_clean / report.ingest_duration_sec) * 60.0, 1)
        if report.ingest_duration_sec > 0
        else 0.0
    )
    chunks_per_sec = (
        round(idx.chunks_indexed / report.index_duration_sec, 1)
        if report.index_duration_sec > 0
        else 0.0
    )
    md_body_mb = _bytes_to_mb(ingest.markdown_bytes_total)
    total_dups = ingest.docs_duplicate_url + ingest.docs_duplicate_hash

    if corpus_id == "chekhov_bilingual_v1":
        intro_quote = (
            "> **Reproducible Public-Domain Evidence:** Every metric in this document was "
            "generated directly from a live local CPU execution of "
            "`uv run scriptorium-mcp demo --clean` over public-domain Anton Chekhov works "
            "(Russian originals from **Wikisource**, pinned `oldid` revisions; English Constance "
            "Garnett translations from **Project Gutenberg**), verified by pinned SHA-256 "
            "checksums with `$0.00` inference API cost."
        )
    else:
        intro_quote = (
            f"> **Reproducible Corpus Benchmark (`{corpus_id}`):** Every metric in this document "
            "was generated directly from `scriptorium-mcp demo` "
            f"(`backend={env['embedder_backend']}`) verified by pinned SHA-256 checksums "
            "with `$0.00` inference API cost."
        )

    lines: list[str] = [
        f"# Scriptorium Layer 2 Benchmark Report (`{corpus_id}`)",
        "",
        intro_quote,
        "",
        "---",
        "",
        "## 1. Reproduction Commands & Test Environment",
        "",
        "```bash",
        "# Full reproducible clean live run (download, verify SHA-256, index on CPU, evaluate)",
        f"uv run scriptorium-mcp demo --clean "
        f"--output-json data/corpora/{corpus_id}/benchmark_report.json",
        "",
        "# Re-run completely offline from verified local cache (zero network traffic)",
        "uv run scriptorium-mcp demo --offline",
        "```",
        "",
        "| Parameter | Observed Value |",
        "|---|---|",
        f"| **Generated (UTC)** | `{env['generated_at_utc']}` |",
        f"| **Operating System** | `{env['os']}` (`{env['machine']}`) |",
        f"| **Python Runtime** | `{env['python_version']}` |",
        f"| **CPU** | `{env['processor']}` ({env['cpu_count_logical']} logical cores) |",
        f"| **Embedding Model** | `{env['embedding_model']}` "
        f"(`{env['embedding_dimensions']}`-dim, `{env['distance_metric']}`, {backend_label}) |",
        f"| **Chunking Contract** | `max_chars={env['max_chars']}`, "
        f"`overlap_chars={env['overlap_chars']}` |",
        f"| **Golden Set** | `{golden_posix}` "
        f"(`{ret.query_count}` queries; `k={ret.k_eval}`; RRF `k={ret.rrf_k}`) |",
        f"| **Inference API Cost** | `${env['inference_api_cost_usd']:.2f}` (100% local CPU) |",
        "",
        "---",
        "",
        f"## 2. Corpus Profile (`{corpus_id}`)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| **Verified Upstream Artifacts** | `{prep.artifacts_total}`{artifact_breakdown} |",
        f"| **Parallel Stories Indexed** | `{ingest.docs_clean}` "
        f"(`{ru_docs}` RU + `{en_docs}` EN, `{pair_count}` aligned pairs) |",
        f"| **Stubs / Duplicates / Quarantined** | `{ingest.docs_stubs}` stubs / "
        f"`{total_dups}` dups / `{ingest.docs_quarantined}` quarantined |",
        f"| **Raw Upstream Archive Downloads** | `{fp.raw_downloads_bytes:,}` bytes "
        f"(`{fp.raw_downloads_mb:.2f}` MB) |",
        f"| **Extracted Story HTML Bytes** | `{ingest.raw_bytes_total:,}` bytes "
        f"(`{fp.extracted_html_mb:.2f}` MB) |",
        f"| **Normalized Markdown Body Bytes** | `{ingest.markdown_bytes_total:,}` bytes "
        f"(`{md_body_mb:.2f}` MB) |",
        f"| **Useful Text Ratio (MD / Story HTML)** | `{ingest.useful_text_ratio * 100:.2f}%` |",
        f"| **Indexed Chunks (`ChromaDB` = `BM25`)** | `{idx.chunks_indexed}` "
        f"(`chroma={idx.chroma_vector_count}`, `bm25={idx.bm25_chunk_count}`) |",
        "",
        "---",
        "",
        f"## 3. Retrieval Quality & Latency (`{golden_posix}`)",
        "",
        "Evaluation compares **BM25-only (Gate 6 language-aware stopwords)**, **Dense-only**, and "
        f"**Hybrid RRF (`k={ret.rrf_k}`)** across both **Document-Level** (target story retrieved) "
        "and **Passage-Level** (target story AND expected passage anchor present in chunk text) "
        "metrics.",
        "",
        f"### 3.1 Overall Summary (All {ret.query_count} Queries)",
        "",
        "| Mode | Doc R@5 | Doc R@10 | Doc MRR@10 | Passage R@5 | Passage R@10 "
        "| Passage MRR@10 | Latency p50 | Latency p90 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for mode in MODE_ORDER:
        if mode not in ret.modes:
            continue
        m = ret.modes[mode].overall
        lines.append(
            f"| {_mode_label(mode, dense_tag=dense_tag, rrf_k=ret.rrf_k)} "
            f"| {_pct(m.doc_recall_at_5)} | {_pct(m.doc_recall_at_10)} | "
            f"{m.doc_mrr_at_10:.4f} | {_pct(m.passage_recall_at_5)} | "
            f"{_pct(m.passage_recall_at_10)} | {m.passage_mrr_at_10:.4f} | "
            f"{m.latency_p50_ms:.2f} ms | {m.latency_p90_ms:.2f} ms |"
        )

    lines.extend(
        [
            "",
            "### 3.2 Breakdown by Evaluation Subset",
            "",
            "| Subset | Queries | Mode | Doc R@5 | Doc R@10 | Doc MRR@10 "
            "| Passage R@5 | Passage R@10 | Passage MRR@10 | p50 (ms) |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for subset in SUBSET_ORDER:
        for mode in MODE_ORDER:
            if mode not in ret.modes or subset not in ret.modes[mode].by_subset:
                continue
            sm = ret.modes[mode].by_subset[subset]
            lines.append(
                f"| {_subset_label(subset)} | {sm.query_count} "
                f"| {_mode_label(mode, dense_tag=dense_tag, rrf_k=ret.rrf_k)} | "
                f"{_pct(sm.doc_recall_at_5)} | {_pct(sm.doc_recall_at_10)} | "
                f"{sm.doc_mrr_at_10:.4f} | {_pct(sm.passage_recall_at_5)} | "
                f"{_pct(sm.passage_recall_at_10)} | {sm.passage_mrr_at_10:.4f} | "
                f"{sm.latency_p50_ms:.2f} |"
            )

    # Unfiltered bilingual pool cross-lingual breakdown
    has_unfiltered = any(
        ret.modes[m].cross_lingual_unfiltered is not None for m in MODE_ORDER if m in ret.modes
    )
    if has_unfiltered:
        lines.extend(
            [
                "",
                "### 3.3 Cross-Lingual EN->RU Over Unfiltered Bilingual Pool "
                f"(`lang=None`, {ingest.docs_clean} RU+EN Docs)",
                "",
                f"English queries executed **without** a `lang='ru'` filter against all "
                f"{ingest.docs_clean} documents (both Russian originals and their parallel "
                "English translations competing directly), scoring hits only when the "
                "**Russian original** is retrieved:",
                "",
                "| Mode | Queries | RU Doc R@5 | RU Doc R@10 | RU Doc MRR@10 "
                "| RU Passage R@5 | RU Passage R@10 | RU Passage MRR@10 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mode in MODE_ORDER:
            if mode not in ret.modes or ret.modes[mode].cross_lingual_unfiltered is None:
                continue
            um = ret.modes[mode].cross_lingual_unfiltered
            assert um is not None
            lines.append(
                f"| {_mode_label(mode, dense_tag=dense_tag, rrf_k=ret.rrf_k)} | {um.query_count} "
                f"| {_pct(um.doc_recall_at_5)} | {_pct(um.doc_recall_at_10)} | "
                f"{um.doc_mrr_at_10:.4f} | {_pct(um.passage_recall_at_5)} | "
                f"{_pct(um.passage_recall_at_10)} | {um.passage_mrr_at_10:.4f} |"
            )
        lines.extend(
            [
                "",
                "> **Empirical takeaway:** Without a `lang` filter over a parallel corpus, BM25 "
                "strongly boosts the same-script English translation into top ranks under RRF. "
                "When querying across scripts for primary sources in another language, pass "
                "`lang=\"ru\"` (or use `mode=\"dense\"` for unfiltered cross-script discovery).",
            ]
        )

    total_query_hits = sum(ret.modes[m].total_hits for m in ret.modes)
    total_verified_hits = sum(ret.modes[m].verified_hits for m in ret.modes)
    query_hit_rate = (total_verified_hits / total_query_hits) if total_query_hits > 0 else 1.0
    anomaly = idx.anomaly_report

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Deterministic Citation Verifiability & Gate 5 Anomaly Audit",
            "",
            "| Audit Check | Observed Result |",
            "|---|---:|",
            f"| **Full-Corpus Chunk Span & SHA-256 Audit** | "
            f"`{ret.corpus_verified_chunks}/{ret.corpus_total_chunks}` "
            f"(`{ret.corpus_citation_verifiability_rate * 100:.1f}%`) |",
            f"| **Per-Query Live Hit Span Verification (`verify_spans=True`)** | "
            f"`{total_verified_hits}/{total_query_hits}` (`{query_hit_rate * 100:.1f}%`) |",
            f"| **Gate 5 Vector-Density Anomaly Check (`cos > {anomaly.threshold}`)** | "
            f"`passed={anomaly.passed}` (`{anomaly.anomalous_pair_count}` non-adjacent pairs "
            f"across `{anomaly.sampled_vectors}` vectors) |",
            "",
            "---",
            "",
            "## 5. ETL Encoding & Double-Mojibake Resilience (`etl_benchmark.py`)",
            "",
            f"Evaluated on `{report.etl['fixture_counts']['total']}` deterministic Chekhov "
            f"fixtures (`{report.etl['fixture_counts']['recoverable']}` recoverable legacy "
            f"`cp1251`/`koi8-r`/mislabeled-`<meta>`/`fb2.zip` + "
            f"`{report.etl['fixture_counts']['corrupted']}` double-mojibake payloads):",
            "",
            format_etl_markdown_table(report.etl),
            "",
            "---",
            "",
            "## 6. Hardware & Storage Footprint (Local CPU, `$0` API Cost)",
            "",
            "| Resource Metric | Observed Value |",
            "|---|---:|",
            f"| **Ingestion Duration & Throughput** | `{report.ingest_duration_sec:.2f} s` "
            f"(`{docs_per_min:.1f}` docs/min) |",
            f"| **Index Build Duration & Throughput (CPU)** | `{report.index_duration_sec:.2f} s` "
            f"(`{chunks_per_sec:.1f}` chunks/sec) |",
            f"| **Peak Process RSS (Ingest / Index / Eval / Overall)** | "
            f"`{ingest.peak_rss_mb:.1f}` / `{idx.peak_rss_mb:.1f}` / "
            f"`{ret.peak_rss_mb:.1f}` / **`{report.overall_peak_rss_mb:.1f} MB`** |",
            f"| **Normalized Markdown on Disk (incl. YAML frontmatter)** | "
            f"`{fp.normalized_mb:.2f} MB` (`{fp.normalized_bytes:,}` bytes) |",
            f"| **ChromaDB Index Disk Size** | `{fp.chroma_mb:.2f} MB` "
            f"(`{fp.chroma_bytes:,}` bytes) |",
            f"| **BM25 Index Disk Size** | `{fp.bm25_mb:.2f} MB` (`{fp.bm25_bytes:,}` bytes) |",
            f"| **Total Index Footprint & Expansion Ratio** | **`{fp.total_index_mb:.2f} MB`** "
            f"(`{fp.index_expansion_ratio:.2f}x` over normalized Markdown) |",
        ]
    )

    return "\n".join(lines)
