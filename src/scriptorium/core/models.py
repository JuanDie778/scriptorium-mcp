"""Pydantic v2 contracts for verifiable citations, chunks, and retrieval outputs."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Citation(BaseModel):
    """Machine-verifiable provenance pointer back to a normalized UTF-8 source document."""

    doc_id: str = Field(..., min_length=1, description="Canonical document identifier.")
    source_url: str = Field(..., min_length=1, description="Original URL or file URI.")
    title: str = Field(..., description="Normalized document title.")
    heading_path: list[str] = Field(
        default_factory=list,
        description="Hierarchical Markdown heading breadcrumb.",
    )
    lang: str = Field(..., min_length=2, description="ISO language code (e.g., 'en', 'ru').")
    char_start: int = Field(..., ge=0, description="Inclusive 0-based start character offset.")
    char_end: int = Field(..., ge=0, description="Exclusive 0-based end character offset.")
    content_hash: str = Field(
        ...,
        pattern=r"^[a-fA-F0-9]{64}$",
        description="SHA-256 hex digest of the normalized UTF-8 document.",
    )
    retrieved_at: datetime = Field(..., description="UTC timestamp when the source was ingested.")
    encoding_detected: str = Field(
        ...,
        min_length=1,
        description="Detected source encoding prior to UTF-8 normalization.",
    )
    date_value: str | None = Field(
        default=None,
        description="ISO date or year string (e.g., '2018-05-12' or '2018'), if known.",
    )
    date_source: Literal["published", "first_seen_archive", "unknown"] = Field(
        default="unknown",
        description=(
            "Provenance of date_value; never conflate archive bounds with publication dates."
        ),
    )
    technical_format: str | None = Field(
        default=None,
        description=(
            "Source format category (e.g., 'book', 'static_web', 'blog', 'forum', 'local_file')."
        ),
    )

    @model_validator(mode="after")
    def _validate_span_order(self) -> Citation:
        if self.char_end < self.char_start:
            raise ValueError(
                f"Invalid citation span: char_end ({self.char_end}) "
                f"< char_start ({self.char_start})"
            )
        return self

    @model_validator(mode="after")
    def _validate_date_provenance(self) -> Citation:
        if self.date_source in ("published", "first_seen_archive") and not self.date_value:
            raise ValueError(
                "date_value is required when date_source is 'published' or 'first_seen_archive'"
            )
        return self


class Chunk(BaseModel):
    """Indexed text segment bound to an exact, hash-verified source span."""

    chunk_id: str = Field(..., min_length=1, description="Unique chunk identifier.")
    text: str = Field(..., description="Exact slice from the normalized document.")
    citation: Citation

    def verify_against(self, normalized_doc: str) -> bool:
        """Verify deterministically that hash and exact character slice match normalized_doc."""
        doc_hash = hashlib.sha256(normalized_doc.encode("utf-8")).hexdigest()
        if doc_hash.lower() != self.citation.content_hash.lower():
            return False
        if self.citation.char_end > len(normalized_doc):
            return False
        return normalized_doc[self.citation.char_start : self.citation.char_end] == self.text


class CorpusInfo(BaseModel):
    """Metadata describing an indexed corpus available for read-only search."""

    id: str = Field(..., min_length=1)
    docs: int = Field(..., ge=0)
    chunks: int = Field(..., ge=0)
    languages: list[str] = Field(default_factory=list)
    embedding_model: str = Field(..., min_length=1)
    embedding_dimensions: int | None = Field(default=None, ge=1)
    distance_metric: Literal["cosine", "l2", "ip"] = Field(default="cosine")
    built_at: datetime | None = None


class SearchResult(BaseModel):
    """Ranked retrieval match returned by search tools."""

    chunk_id: str
    text: str
    score: float
    citation: Citation
