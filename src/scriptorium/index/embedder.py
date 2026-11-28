"""Embedding protocol, production SentenceTransformer wrapper, and deterministic offline stub."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_EMBEDDING_DIMENSIONS = 384
DEFAULT_DISTANCE_METRIC: Literal["cosine", "l2", "ip"] = "cosine"

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


class EmbeddingModelMismatchError(ValueError):
    """Raised when an index or query embedder violates the persisted corpus embedding contract."""


@runtime_checkable
class Embedder(Protocol):
    """Protocol implemented by both production SentenceTransformers and offline test embedders."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    @property
    def distance_metric(self) -> Literal["cosine", "l2", "ip"]: ...

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Lazy-loading CPU-first SentenceTransformers embedder for production multilingual corpora."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        distance_metric: Literal["cosine", "l2", "ip"] = DEFAULT_DISTANCE_METRIC,
        device: str = "cpu",
    ) -> None:
        self._model_name = model_name
        self._dimensions = dimensions
        self._distance_metric: Literal["cosine", "l2", "ip"] = distance_metric
        self._device = device
        self._model: Any | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def distance_metric(self) -> Literal["cosine", "l2", "ip"]:
        return self._distance_metric

    def _load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device=self._device)
            dim_getter = getattr(
                self._model,
                "get_embedding_dimension",
                getattr(self._model, "get_sentence_embedding_dimension", None),
            )
            detected_dim = dim_getter() if callable(dim_getter) else None
            if detected_dim is not None and int(detected_dim) != self._dimensions:
                raise EmbeddingModelMismatchError(
                    f"Loaded model '{self._model_name}' produces {detected_dim}-dim vectors, "
                    f"expected {self._dimensions}."
                )
        return self._model

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=(self._distance_metric == "cosine"),
            convert_to_numpy=True,
        )
        return [vec.astype(float).tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query], batch_size=1)[0]


class DeterministicHashEmbedder:
    """100% offline deterministic feature-hashing embedder for fast unit/integration tests."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        distance_metric: Literal["cosine", "l2", "ip"] = DEFAULT_DISTANCE_METRIC,
    ) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be >= 8")
        self._model_name = model_name
        self._dimensions = dimensions
        self._distance_metric: Literal["cosine", "l2", "ip"] = distance_metric

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def distance_metric(self) -> Literal["cosine", "l2", "ip"]:
        return self._distance_metric

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
        features: list[tuple[str, float]] = []

        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            padded = f"<{tok}>"
            if len(padded) >= 3:
                for i in range(len(padded) - 2):
                    features.append((f"g:{padded[i : i + 3]}", 0.5))

        if not features:
            features.append(("__empty__", 1.0))

        for feat, weight in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        _ = batch_size
        return [self._embed_one(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


def resolve_embedder(
    *,
    backend: Literal["sentence-transformers", "hash"] = "sentence-transformers",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
    distance_metric: Literal["cosine", "l2", "ip"] = DEFAULT_DISTANCE_METRIC,
) -> Embedder:
    """Instantiate either the production SentenceTransformers embedder or the offline hash stub."""
    if backend == "hash":
        return DeterministicHashEmbedder(
            model_name=model_name,
            dimensions=dimensions,
            distance_metric=distance_metric,
        )
    return SentenceTransformerEmbedder(
        model_name=model_name,
        dimensions=dimensions,
        distance_metric=distance_metric,
    )
