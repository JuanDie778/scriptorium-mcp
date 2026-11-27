"""Post-indexing vector-density anomaly gate (Gate 5: cos > 0.99 collapse check)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, Field

from scriptorium.core.models import Chunk


class VectorAnomalyPair(BaseModel):
    """A flagged non-adjacent chunk pair exhibiting anomalous cosine collapse."""

    chunk_id_a: str
    chunk_id_b: str
    doc_id_a: str
    doc_id_b: str
    cosine_similarity: float


class VectorAnomalyReport(BaseModel):
    """Post-indexing cosine-density audit result (Gate 5)."""

    total_vectors: int = Field(..., ge=0)
    sampled_vectors: int = Field(..., ge=0)
    threshold: float = Field(default=0.99, gt=0.0, le=1.0)
    anomalous_pair_count: int = Field(default=0, ge=0)
    anomalous_chunk_ids: list[str] = Field(default_factory=list)
    sample_pairs: list[VectorAnomalyPair] = Field(default_factory=list)
    passed: bool = True


def check_vector_density_anomalies(
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
    *,
    threshold: float = 0.99,
    max_sample: int = 2000,
    max_reported_pairs: int = 25,
) -> VectorAnomalyReport:
    """Detect anomalous non-adjacent chunk pairs with cosine similarity above threshold."""
    total = len(chunks)
    if total != len(embeddings):
        raise ValueError(
            f"chunks length ({total}) must match embeddings length ({len(embeddings)})"
        )
    if total < 2:
        return VectorAnomalyReport(
            total_vectors=total,
            sampled_vectors=total,
            threshold=threshold,
            anomalous_pair_count=0,
            anomalous_chunk_ids=[],
            sample_pairs=[],
            passed=True,
        )

    # Compute per-document chunk sequence order BEFORE strided sampling so distant
    # same-document chunks sampled adjacently are never misclassified as adjacent overlap.
    all_doc_positions: list[int] = []
    seen_per_doc: dict[str, int] = {}
    for ch in chunks:
        doc_id = ch.citation.doc_id
        pos = seen_per_doc.get(doc_id, 0)
        all_doc_positions.append(pos)
        seen_per_doc[doc_id] = pos + 1

    # Deterministic strided sampling if corpus exceeds max_sample for bounded CPU RAM.
    if total > max_sample:
        indices = np.linspace(0, total - 1, num=max_sample, dtype=int).tolist()
    else:
        indices = list(range(total))

    sampled_chunks = [chunks[i] for i in indices]
    doc_positions = [all_doc_positions[i] for i in indices]
    mat = np.asarray([embeddings[i] for i in indices], dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit = mat / norms
    sim_matrix = np.clip(unit @ unit.T, -1.0, 1.0)

    # Inspect upper triangle only (i < j).
    upper_i, upper_j = np.where(np.triu(sim_matrix, k=1) > threshold)

    anomalous_pairs: list[VectorAnomalyPair] = []
    flagged_ids: set[str] = set()
    anomalous_count = 0

    for idx_i, idx_j in zip(upper_i.tolist(), upper_j.tolist(), strict=True):
        ch_a = sampled_chunks[idx_i]
        ch_b = sampled_chunks[idx_j]
        # Skip legitimately adjacent chunks inside the same document (sliding overlap).
        if (
            ch_a.citation.doc_id == ch_b.citation.doc_id
            and abs(doc_positions[idx_i] - doc_positions[idx_j]) <= 1
        ):
            continue

        anomalous_count += 1
        flagged_ids.add(ch_a.chunk_id)
        flagged_ids.add(ch_b.chunk_id)
        if len(anomalous_pairs) < max_reported_pairs:
            anomalous_pairs.append(
                VectorAnomalyPair(
                    chunk_id_a=ch_a.chunk_id,
                    chunk_id_b=ch_b.chunk_id,
                    doc_id_a=ch_a.citation.doc_id,
                    doc_id_b=ch_b.citation.doc_id,
                    cosine_similarity=round(float(sim_matrix[idx_i, idx_j]), 6),
                )
            )

    return VectorAnomalyReport(
        total_vectors=total,
        sampled_vectors=len(sampled_chunks),
        threshold=threshold,
        anomalous_pair_count=anomalous_count,
        anomalous_chunk_ids=sorted(flagged_ids),
        sample_pairs=anomalous_pairs,
        passed=(anomalous_count == 0),
    )
