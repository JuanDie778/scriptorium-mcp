"""Unit tests for verifiable citation and chunk contracts."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from scriptorium.core.models import Chunk, Citation


def _make_sample_doc() -> tuple[str, str]:
    doc = (
        "# Anton Chekhov\n\n## The Lady with the Dog\n\n"
        "It was said that a new person had appeared."
    )
    digest = hashlib.sha256(doc.encode("utf-8")).hexdigest()
    return doc, digest


def test_chunk_verify_against_valid_span() -> None:
    doc, digest = _make_sample_doc()
    needle = "a new person had appeared."
    start = doc.index(needle)
    end = start + len(needle)

    citation = Citation(
        doc_id="chekhov_lady_en",
        source_url="https://www.gutenberg.org/ebooks/13415",
        title="The Lady with the Dog",
        heading_path=["Anton Chekhov", "The Lady with the Dog"],
        lang="en",
        char_start=start,
        char_end=end,
        content_hash=digest,
        retrieved_at=datetime.now(UTC),
        encoding_detected="utf-8",
    )
    chunk = Chunk(chunk_id="chunk_001", text=needle, citation=citation)
    assert chunk.verify_against(doc) is True


def test_chunk_verify_fails_on_tampered_text() -> None:
    doc, digest = _make_sample_doc()
    needle = "a new person had appeared."
    start = doc.index(needle)
    end = start + len(needle)

    citation = Citation(
        doc_id="chekhov_lady_en",
        source_url="https://www.gutenberg.org/ebooks/13415",
        title="The Lady with the Dog",
        heading_path=["Anton Chekhov"],
        lang="en",
        char_start=start,
        char_end=end,
        content_hash=digest,
        retrieved_at=datetime.now(UTC),
        encoding_detected="utf-8",
    )
    chunk = Chunk(chunk_id="chunk_001", text="a different sentence.", citation=citation)
    assert chunk.verify_against(doc) is False


def test_chunk_verify_fails_on_wrong_hash() -> None:
    doc, _ = _make_sample_doc()
    needle = "a new person had appeared."
    start = doc.index(needle)
    end = start + len(needle)

    citation = Citation(
        doc_id="chekhov_lady_en",
        source_url="https://www.gutenberg.org/ebooks/13415",
        title="The Lady with the Dog",
        heading_path=[],
        lang="en",
        char_start=start,
        char_end=end,
        content_hash="0" * 64,
        retrieved_at=datetime.now(UTC),
        encoding_detected="utf-8",
    )
    chunk = Chunk(chunk_id="chunk_001", text=needle, citation=citation)
    assert chunk.verify_against(doc) is False


def test_citation_rejects_inverted_offsets() -> None:
    _, digest = _make_sample_doc()
    with pytest.raises(ValidationError, match="char_end"):
        Citation(
            doc_id="doc_1",
            source_url="https://example.org",
            title="Test",
            lang="en",
            char_start=50,
            char_end=10,
            content_hash=digest,
            retrieved_at=datetime.now(UTC),
            encoding_detected="utf-8",
        )


def test_citation_rejects_negative_offset() -> None:
    _, digest = _make_sample_doc()
    with pytest.raises(ValidationError):
        Citation(
            doc_id="doc_1",
            source_url="https://example.org",
            title="Test",
            lang="en",
            char_start=-1,
            char_end=10,
            content_hash=digest,
            retrieved_at=datetime.now(UTC),
            encoding_detected="utf-8",
        )
