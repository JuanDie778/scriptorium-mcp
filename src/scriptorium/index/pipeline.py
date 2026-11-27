"""Indexing pipeline connecting normalized corpora to ChromaDB, BM25, and Gates 4 & 5."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from scriptorium.core.config import ScriptoriumConfig
from scriptorium.core.models import Chunk, CorpusInfo
from scriptorium.core.resource_guard import ResourceGuard
from scriptorium.evaluate.vector_anomaly import (
    VectorAnomalyReport,
    check_vector_density_anomalies,
)
from scriptorium.index.bm25_store import BM25LexicalStore
from scriptorium.index.chroma_store import ChromaVectorStore
from scriptorium.index.chunker import HierarchicalMarkdownChunker
from scriptorium.index.embedder import Embedder, resolve_embedder
from scriptorium.ingest.html_to_md import NormalizedDocument, parse_markdown_file
from scriptorium.ingest.pipeline import default_corpus_dir
from scriptorium.retrieve.hybrid import (
    load_corpus_info,
    validate_embedder_against_corpus_info,
    verify_corpus_citations,
)


class VectorDensityAnomalyError(RuntimeError):
    """Raised when fail_on_anomaly=True and Gate 5 detects cos > threshold collapse pairs."""


class IndexReport(BaseModel):
    """Machine-readable audit summary persisted to index_report.json."""

    corpus_id: str
    corpus_dir: str
    docs_indexed: int
    chunks_indexed: int
    chroma_vector_count: int
    bm25_chunk_count: int
    languages: list[str]
    embedding_model: str
    embedding_dimensions: int
    distance_metric: Literal["cosine", "l2", "ip"]
    citation_verifiability_rate: float
    anomaly_report: VectorAnomalyReport
    peak_rss_mb: float


def _load_normalized_documents(corpus_dir: Path) -> list[NormalizedDocument]:
    manifest_path = corpus_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Ingestion manifest not found: {manifest_path}. Run `scriptorium-mcp ingest` first."
        )

    docs: list[NormalizedDocument] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rel_path = rec.get("file_path") or f"normalized/{rec['doc_id']}.md"
        md_path = corpus_dir / rel_path
        if not md_path.exists():
            raise FileNotFoundError(f"Normalized Markdown file missing: {md_path}")

        _, body = parse_markdown_file(md_path.read_text(encoding="utf-8"))
        actual_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if actual_hash.lower() != str(rec["content_hash"]).lower():
            raise ValueError(
                f"Normalized file '{md_path}' failed SHA-256 check "
                f"(disk={actual_hash}, manifest={rec['content_hash']})."
            )

        rec_data = dict(rec)
        rec_data.pop("file_path", None)
        rec_data["markdown"] = body
        docs.append(NormalizedDocument.model_validate(rec_data))

    return docs


def run_index(
    config: ScriptoriumConfig,
    *,
    corpus_dir: Path | None = None,
    embedder: Embedder | None = None,
    max_chars: int = 1000,
    overlap_chars: int = 120,
    anomaly_threshold: float = 0.99,
    fail_on_anomaly: bool = False,
) -> IndexReport:
    """Chunk normalized docs, upsert ChromaDB + BM25, run Gate 4 & Gate 5 checks, persist info."""
    target_dir = (
        Path(corpus_dir)
        if corpus_dir is not None
        else default_corpus_dir(config.project.corpus_id)
    )
    active_embedder = embedder if embedder is not None else resolve_embedder()

    # Gate 4: If corpus_info.json already exists on disk, enforce hard embedding contract first!
    info_path = target_dir / "corpus_info.json"
    if info_path.exists():
        existing_info = load_corpus_info(target_dir)
        validate_embedder_against_corpus_info(existing_info, active_embedder)

    guard = ResourceGuard(config.hardware_governance)
    guard.check_and_enforce("index_start")

    docs = _load_normalized_documents(target_dir)
    chunker = HierarchicalMarkdownChunker(max_chars=max_chars, overlap_chars=overlap_chars)

    all_chunks: list[Chunk] = []
    languages_set: set[str] = set()
    for doc in docs:
        languages_set.add(doc.lang)
        doc_chunks = chunker.chunk_document(doc)
        all_chunks.extend(doc_chunks)
        guard.check_and_enforce(f"chunk:{doc.doc_id}")

    # Persist into ChromaDB (idempotent upsert + stale-ID pruning so 0% ghost/duplicate vectors).
    chroma = ChromaVectorStore(
        target_dir / "chroma_db",
        active_embedder,
        governance=config.hardware_governance,
        resource_guard=guard,
    )
    embeddings = chroma.upsert_chunks(all_chunks)
    chroma.prune_stale_ids({chunk.chunk_id for chunk in all_chunks})

    # Gate 5: Post-indexing vector-density anomaly check (cos > 0.99).
    anomaly_report = check_vector_density_anomalies(
        all_chunks,
        embeddings,
        threshold=anomaly_threshold,
    )
    if fail_on_anomaly and not anomaly_report.passed:
        raise VectorDensityAnomalyError(
            f"Vector-density anomaly gate failed: {anomaly_report.anomalous_pair_count} "
            f"non-adjacent pairs exceeded cos > {anomaly_threshold}."
        )

    # Persist language-aware BM25 lexical index + aligned chunk metadata.
    bm25 = BM25LexicalStore(target_dir / "bm25")
    bm25.build_and_save(all_chunks)
    guard.check_and_enforce("bm25_saved")

    # Persist authoritative CorpusInfo contract.
    corpus_info = CorpusInfo(
        id=config.project.corpus_id,
        docs=len(docs),
        chunks=len(all_chunks),
        languages=sorted(languages_set),
        embedding_model=active_embedder.model_name,
        embedding_dimensions=active_embedder.dimensions,
        distance_metric=active_embedder.distance_metric,
        built_at=datetime.now(UTC),
    )
    with info_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(corpus_info.model_dump_json(indent=2) + "\n")

    # Verify 100% citation compliance against normalized files on disk.
    verification = verify_corpus_citations(target_dir)
    if verification["verifiability_rate"] < 1.0:
        raise RuntimeError(
            f"Citation verifiability below 100%: {verification['failures'][:3]}"
        )

    guard.check_and_enforce("index_complete")
    report = IndexReport(
        corpus_id=corpus_info.id,
        corpus_dir=str(target_dir),
        docs_indexed=len(docs),
        chunks_indexed=len(all_chunks),
        chroma_vector_count=chroma.count(),
        bm25_chunk_count=bm25.count(),
        languages=corpus_info.languages,
        embedding_model=corpus_info.embedding_model,
        embedding_dimensions=active_embedder.dimensions,
        distance_metric=corpus_info.distance_metric,
        citation_verifiability_rate=float(verification["verifiability_rate"]),
        anomaly_report=anomaly_report,
        peak_rss_mb=guard.peak_rss_mb,
    )
    report_path = target_dir / "index_report.json"
    with report_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(report.model_dump_json(indent=2) + "\n")

    return report
