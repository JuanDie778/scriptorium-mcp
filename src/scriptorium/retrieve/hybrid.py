"""Hybrid (BM25 + dense RRF) retrieval, corpus discovery, and deterministic span verification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from scriptorium.core.models import Chunk, Citation, CorpusInfo, SearchResult
from scriptorium.index.bm25_store import BM25LexicalStore
from scriptorium.index.chroma_store import ChromaVectorStore
from scriptorium.index.embedder import Embedder, EmbeddingModelMismatchError
from scriptorium.ingest.html_to_md import parse_markdown_file

DEFAULT_RRF_K = 60


class SpanVerificationError(RuntimeError):
    """Raised when a retrieved chunk fails SHA-256 or exact character-slice verification."""


class CorpusNotFoundError(FileNotFoundError):
    """Raised when a requested corpus directory or metadata file does not exist."""


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[tuple[str, float]]],
    *,
    k: int = DEFAULT_RRF_K,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked (chunk_id, score) lists via Reciprocal Rank Fusion (1 / (k + rank))."""
    if k <= 0:
        raise ValueError("RRF constant k must be positive")
    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (chunk_id, _score) in enumerate(ranked, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + (1.0 / (k + rank))

    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


def load_corpus_info(corpus_dir: Path) -> CorpusInfo:
    """Load persisted CorpusInfo from <corpus_dir>/corpus_info.json."""
    info_path = Path(corpus_dir) / "corpus_info.json"
    if not info_path.exists():
        raise CorpusNotFoundError(f"Corpus metadata not found: {info_path}")
    return CorpusInfo.model_validate_json(info_path.read_text(encoding="utf-8"))


def discover_persisted_corpora(data_root: Path) -> list[tuple[Path, CorpusInfo]]:
    """Discover valid indexed corpora as (corpus_dir, CorpusInfo), skipping malformed entries."""
    root = Path(data_root)
    if not root.exists():
        return []
    discovered: list[tuple[Path, CorpusInfo]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        info_file = child / "corpus_info.json"
        if not info_file.exists():
            continue
        try:
            info = CorpusInfo.model_validate_json(info_file.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        discovered.append((child, info))
    return discovered


def list_persisted_corpora(data_root: Path) -> list[CorpusInfo]:
    """Discover all indexed corpora under data_root containing a valid corpus_info.json."""
    return [info for _, info in discover_persisted_corpora(data_root)]


def validate_embedder_against_corpus_info(info: CorpusInfo, embedder: Embedder) -> None:
    """Enforce Gate 4 hard contract between persisted CorpusInfo and active embedder."""
    if info.embedding_model != embedder.model_name:
        raise EmbeddingModelMismatchError(
            f"Corpus '{info.id}' was indexed with embedding_model='{info.embedding_model}', "
            f"cannot query with '{embedder.model_name}'."
        )
    if info.embedding_dimensions is not None and info.embedding_dimensions != embedder.dimensions:
        raise EmbeddingModelMismatchError(
            f"Corpus '{info.id}' requires embedding_dimensions={info.embedding_dimensions}, "
            f"got {embedder.dimensions}."
        )
    if info.distance_metric != embedder.distance_metric:
        raise EmbeddingModelMismatchError(
            f"Corpus '{info.id}' uses distance_metric='{info.distance_metric}', "
            f"got '{embedder.distance_metric}'."
        )


def verify_corpus_citations(corpus_dir: Path) -> dict[str, Any]:
    """Deterministically verify 100% of indexed chunks against normalized Markdown files on disk."""
    root = Path(corpus_dir)
    bm25 = BM25LexicalStore(root / "bm25")
    bm25.load()
    chunks = bm25.chunks

    doc_cache: dict[str, str] = {}
    verified = 0
    failures: list[dict[str, str]] = []

    for chunk in chunks:
        doc_id = chunk.citation.doc_id
        if doc_id not in doc_cache:
            md_path = root / "normalized" / f"{doc_id}.md"
            if not md_path.exists():
                failures.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": doc_id,
                        "reason": f"Missing normalized file: {md_path}",
                    }
                )
                continue
            _, body = parse_markdown_file(md_path.read_text(encoding="utf-8"))
            doc_cache[doc_id] = body

        if chunk.verify_against(doc_cache[doc_id]):
            verified += 1
        else:
            failures.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": doc_id,
                    "reason": "SHA-256 content_hash or exact [char_start:char_end] slice mismatch",
                }
            )

    total = len(chunks)
    rate = round(verified / total, 6) if total > 0 else 1.0
    return {
        "total_chunks": total,
        "verified_chunks": verified,
        "verifiability_rate": rate,
        "failures": failures,
    }


class HybridRetriever:
    """Read-only hybrid (BM25 + ChromaDB RRF), dense, and lexical retriever over a corpus."""

    def __init__(
        self,
        corpus_dir: Path,
        *,
        embedder: Embedder | None = None,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.corpus_info = load_corpus_info(self.corpus_dir)
        self.embedder = embedder
        self.rrf_k = rrf_k

        self._bm25 = BM25LexicalStore(self.corpus_dir / "bm25")
        self._bm25.load()
        self._chroma: ChromaVectorStore | None = None

    def _get_chroma(self) -> ChromaVectorStore:
        if self.embedder is None:
            raise ValueError(
                "An Embedder instance is required for 'dense' or 'hybrid' retrieval modes."
            )
        validate_embedder_against_corpus_info(self.corpus_info, self.embedder)
        if self._chroma is None:
            self._chroma = ChromaVectorStore(
                self.corpus_dir / "chroma_db",
                self.embedder,
            )
        return self._chroma

    def _load_doc_body(
        self,
        doc_id: str,
        *,
        call_cache: dict[str, str] | None = None,
    ) -> str:
        """Read normalized document body fresh from disk with path-traversal guard."""
        if call_cache is not None and doc_id in call_cache:
            return call_cache[doc_id]
        norm_root = (self.corpus_dir / "normalized").resolve()
        md_path = (norm_root / f"{doc_id}.md").resolve()
        try:
            md_path.relative_to(norm_root)
        except ValueError as exc:
            raise SpanVerificationError(
                f"Invalid normalized document path for doc_id='{doc_id}'."
            ) from exc
        if not md_path.exists():
            raise SpanVerificationError(
                f"Normalized source document missing for doc_id='{doc_id}': {md_path}"
            )
        _, body = parse_markdown_file(md_path.read_text(encoding="utf-8"))
        if call_cache is not None:
            call_cache[doc_id] = body
        return body

    def verify_result(
        self,
        result: SearchResult,
        *,
        call_cache: dict[str, str] | None = None,
    ) -> bool:
        """Verify sha256(doc) and doc[char_start:char_end] == result.text on disk."""
        body = self._load_doc_body(result.citation.doc_id, call_cache=call_cache)
        chunk = Chunk(chunk_id=result.chunk_id, text=result.text, citation=result.citation)
        return chunk.verify_against(body)

    def search(
        self,
        query: str,
        *,
        k: int = 8,
        mode: Literal["hybrid", "dense", "lexical"] = "hybrid",
        lang: str | None = None,
        verify_spans: bool = True,
    ) -> list[SearchResult]:
        """Run hybrid, dense, or lexical search and verify every returned citation span."""
        if k <= 0 or not query.strip():
            return []

        if mode == "lexical":
            results = self._bm25.query(query, k=k, lang=lang)
        elif mode == "dense":
            chroma = self._get_chroma()
            results = chroma.query(query, k=k, lang=lang)
        elif mode == "hybrid":
            chroma = self._get_chroma()
            candidate_k = max(k * 3, 20)
            lexical_hits = self._bm25.query(query, k=candidate_k, lang=lang)
            dense_hits = chroma.query(query, k=candidate_k, lang=lang)

            by_id: dict[str, SearchResult] = {}
            for hit in lexical_hits:
                by_id[hit.chunk_id] = hit
            for hit in dense_hits:
                by_id.setdefault(hit.chunk_id, hit)

            fused = reciprocal_rank_fusion(
                [
                    [(h.chunk_id, h.score) for h in lexical_hits],
                    [(h.chunk_id, h.score) for h in dense_hits],
                ],
                k=self.rrf_k,
            )
            results = []
            for chunk_id, rrf_score in fused[:k]:
                base = by_id[chunk_id]
                results.append(
                    SearchResult(
                        chunk_id=base.chunk_id,
                        text=base.text,
                        score=round(rrf_score, 6),
                        citation=base.citation,
                    )
                )
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        if verify_spans:
            call_cache: dict[str, str] = {}
            for item in results:
                if not self.verify_result(item, call_cache=call_cache):
                    raise SpanVerificationError(
                        f"Deterministic span verification failed for chunk '{item.chunk_id}' "
                        f"(doc_id='{item.citation.doc_id}')."
                    )

        return results

    def get_source(
        self,
        *,
        chunk_id: str | None = None,
        doc_id: str | None = None,
        window: int = 200,
    ) -> dict[str, Any] | None:
        """Fetch verified exact substring + surrounding context window by chunk_id or doc_id."""
        window = max(0, int(window))

        if chunk_id:
            chunk = self._bm25.get_chunk(chunk_id)
            if chunk is None:
                return None
            body = self._load_doc_body(chunk.citation.doc_id)
            if not chunk.verify_against(body):
                raise SpanVerificationError(
                    f"Stored chunk '{chunk_id}' failed verification against normalized document."
                )
            ctx_start = max(0, chunk.citation.char_start - window)
            ctx_end = min(len(body), chunk.citation.char_end + window)
            return {
                "corpus": self.corpus_info.id,
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.citation.doc_id,
                "matched_text": chunk.text,
                "context_text": body[ctx_start:ctx_end],
                "context_char_start": ctx_start,
                "context_char_end": ctx_end,
                "doc_total_chars": len(body),
                "verified": True,
                "citation": chunk.citation.model_dump(mode="json"),
            }

        if doc_id:
            manifest_path = self.corpus_dir / "manifest.jsonl"
            if not manifest_path.exists():
                return None
            record: dict[str, Any] | None = None
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get("doc_id") == doc_id:
                    record = item
                    break
            if record is None:
                return None

            body = self._load_doc_body(doc_id)
            digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            if digest.lower() != str(record["content_hash"]).lower():
                raise SpanVerificationError(
                    f"SHA-256 mismatch for doc_id='{doc_id}': disk={digest} "
                    f"manifest={record['content_hash']}"
                )

            excerpt_end = min(len(body), max(window * 2, 400)) if window > 0 else len(body)
            excerpt = body[0:excerpt_end]
            date_source_raw = str(record.get("date_source") or "unknown")
            date_source: Literal["published", "first_seen_archive", "unknown"]
            if date_source_raw in ("published", "first_seen_archive", "unknown"):
                date_source = date_source_raw  # type: ignore[assignment]
            else:
                date_source = "unknown"

            citation = Citation(
                doc_id=doc_id,
                source_url=str(record["source_url"]),
                title=str(record["title"]),
                heading_path=[],
                lang=str(record["lang"]),
                char_start=0,
                char_end=excerpt_end,
                content_hash=str(record["content_hash"]),
                retrieved_at=datetime.fromisoformat(str(record["retrieved_at"])),
                encoding_detected=str(record["encoding_detected"]),
                date_value=record.get("date_value"),
                date_source=date_source,
                technical_format=record.get("technical_format"),
            )
            return {
                "corpus": self.corpus_info.id,
                "chunk_id": None,
                "doc_id": doc_id,
                "matched_text": excerpt,
                "context_text": excerpt,
                "context_char_start": 0,
                "context_char_end": excerpt_end,
                "doc_total_chars": len(body),
                "verified": True,
                "citation": citation.model_dump(mode="json"),
            }

        return None
