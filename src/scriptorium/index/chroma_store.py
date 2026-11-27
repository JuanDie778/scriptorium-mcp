"""Persistent ChromaDB vector store with hard embedding-model guard (Gate 4)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import chromadb

from scriptorium.core.config import HardwareGovernance
from scriptorium.core.models import Chunk, Citation, SearchResult
from scriptorium.core.resource_guard import ResourceGuard
from scriptorium.index.embedder import Embedder, EmbeddingModelMismatchError

COLLECTION_NAME = "scriptorium_chunks"


def _citation_to_metadata(citation: Citation) -> dict[str, str | int]:
    return {
        "doc_id": citation.doc_id,
        "source_url": citation.source_url,
        "title": citation.title,
        "heading_path_json": json.dumps(citation.heading_path, ensure_ascii=False),
        "lang": citation.lang,
        "char_start": citation.char_start,
        "char_end": citation.char_end,
        "content_hash": citation.content_hash,
        "retrieved_at": citation.retrieved_at.isoformat(),
        "encoding_detected": citation.encoding_detected,
        "date_value": citation.date_value or "",
        "date_source": citation.date_source,
        "technical_format": citation.technical_format or "",
    }


def _metadata_to_citation(meta: dict[str, Any]) -> Citation:
    raw_date_val = str(meta.get("date_value") or "").strip()
    raw_format = str(meta.get("technical_format") or "").strip()
    date_source_raw = str(meta.get("date_source") or "unknown")
    date_source: Literal["published", "first_seen_archive", "unknown"]
    if date_source_raw in ("published", "first_seen_archive", "unknown"):
        date_source = date_source_raw  # type: ignore[assignment]
    else:
        date_source = "unknown"

    heading_path = json.loads(str(meta.get("heading_path_json") or "[]"))
    return Citation(
        doc_id=str(meta["doc_id"]),
        source_url=str(meta["source_url"]),
        title=str(meta["title"]),
        heading_path=[str(h) for h in heading_path],
        lang=str(meta["lang"]),
        char_start=int(meta["char_start"]),
        char_end=int(meta["char_end"]),
        content_hash=str(meta["content_hash"]),
        retrieved_at=datetime.fromisoformat(str(meta["retrieved_at"])),
        encoding_detected=str(meta["encoding_detected"]),
        date_value=raw_date_val if raw_date_val else None,
        date_source=date_source,
        technical_format=raw_format if raw_format else None,
    )


def _distance_to_score(distance: float, metric: Literal["cosine", "l2", "ip"]) -> float:
    if metric == "cosine":
        return float(1.0 - distance)
    if metric == "ip":
        return float(1.0 - distance)
    return float(1.0 / (1.0 + max(0.0, distance)))


class ChromaVectorStore:
    """Persistent local ChromaDB store enforcing hard embedding contract invariants."""

    def __init__(
        self,
        persist_dir: Path,
        embedder: Embedder,
        *,
        governance: HardwareGovernance | None = None,
        resource_guard: ResourceGuard | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.governance = governance or HardwareGovernance()
        self.resource_guard = resource_guard
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._open_or_create_collection()

    def _open_or_create_collection(self) -> Any:
        existing_names = {c.name for c in self._client.list_collections()}
        if COLLECTION_NAME in existing_names:
            collection = self._client.get_collection(name=COLLECTION_NAME)
            self._validate_contract(collection.metadata or {})
            return collection

        metadata = {
            "hnsw:space": self.embedder.distance_metric,
            "embedding_model": self.embedder.model_name,
            "embedding_dimensions": int(self.embedder.dimensions),
            "distance_metric": self.embedder.distance_metric,
        }
        return self._client.create_collection(name=COLLECTION_NAME, metadata=metadata)

    def _validate_contract(self, meta: dict[str, Any]) -> None:
        persisted_model = meta.get("embedding_model")
        persisted_dims = meta.get("embedding_dimensions")
        persisted_metric = meta.get("distance_metric") or meta.get("hnsw:space")

        if persisted_model is not None and str(persisted_model) != self.embedder.model_name:
            raise EmbeddingModelMismatchError(
                f"ChromaDB collection uses embedding_model='{persisted_model}', "
                f"but active embedder is '{self.embedder.model_name}'."
            )
        if persisted_dims is not None and int(persisted_dims) != int(self.embedder.dimensions):
            raise EmbeddingModelMismatchError(
                f"ChromaDB collection uses embedding_dimensions={persisted_dims}, "
                f"but active embedder produces {self.embedder.dimensions} dims."
            )
        if persisted_metric is not None and str(persisted_metric) != self.embedder.distance_metric:
            raise EmbeddingModelMismatchError(
                f"ChromaDB collection uses distance_metric='{persisted_metric}', "
                f"but active embedder uses '{self.embedder.distance_metric}'."
            )

    def count(self) -> int:
        """Return total number of persisted chunk vectors in this store."""
        return int(self._collection.count())

    def prune_stale_ids(self, valid_ids: set[str]) -> int:
        """Remove persisted chunk IDs absent from valid_ids so re-indexing leaves zero ghosts."""
        existing = self._collection.get(include=[])
        existing_ids = [str(cid) for cid in (existing.get("ids") or [])]
        stale_ids = [cid for cid in existing_ids if cid not in valid_ids]
        if not stale_ids:
            return 0
        batch_size = self.governance.chroma_batch_size
        for start in range(0, len(stale_ids), batch_size):
            self._collection.delete(ids=stale_ids[start : start + batch_size])
        return len(stale_ids)

    def upsert_chunks(self, chunks: Sequence[Chunk]) -> list[list[float]]:
        """Embed and idempotently upsert chunks in governed batches; returns embeddings."""
        if not chunks:
            return []

        all_embeddings: list[list[float]] = []
        batch_size = self.governance.chroma_batch_size
        embed_batch = self.governance.embedding_batch_size

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.text for chunk in batch]
            embeddings = self.embedder.embed_texts(texts, batch_size=embed_batch)

            for vec in embeddings:
                if len(vec) != self.embedder.dimensions:
                    raise EmbeddingModelMismatchError(
                        f"Embedder produced {len(vec)}-dim vector, "
                        f"expected {self.embedder.dimensions}."
                    )

            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=embeddings,
                documents=texts,
                metadatas=[_citation_to_metadata(chunk.citation) for chunk in batch],
            )
            all_embeddings.extend(embeddings)

            if self.resource_guard is not None:
                self.resource_guard.check_and_enforce(f"chroma_upsert:{start}")

        return all_embeddings

    def query(
        self,
        query_text: str,
        *,
        k: int = 8,
        lang: str | None = None,
    ) -> list[SearchResult]:
        """Run dense vector search with optional exact language filter."""
        total = self.count()
        if total == 0 or k <= 0 or not query_text.strip():
            return []

        query_vec = self.embedder.embed_query(query_text)
        if len(query_vec) != self.embedder.dimensions:
            raise EmbeddingModelMismatchError(
                f"Query embedding dimension {len(query_vec)} != expected "
                f"{self.embedder.dimensions}."
            )

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": min(k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if lang:
            kwargs["where"] = {"lang": lang}

        try:
            raw = self._collection.query(**kwargs)
        except Exception as exc:
            # Chroma may raise if requested n_results exceeds filtered subset count.
            if lang and "cannot be greater than" in str(exc).lower():
                filtered = self._collection.get(where={"lang": lang}, include=[])
                filtered_count = len(filtered.get("ids") or [])
                if filtered_count == 0:
                    return []
                kwargs["n_results"] = min(k, filtered_count)
                raw = self._collection.query(**kwargs)
            else:
                raise

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[SearchResult] = []
        for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists, strict=True):
            citation = _metadata_to_citation(meta)
            score = _distance_to_score(float(dist), self.embedder.distance_metric)
            results.append(
                SearchResult(
                    chunk_id=str(chunk_id),
                    text=str(doc_text),
                    score=round(score, 6),
                    citation=citation,
                )
            )
        return results
