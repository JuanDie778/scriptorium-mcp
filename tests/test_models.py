"""Unit tests for verifiable citation and chunk contracts."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from scriptorium.core.models import Chunk, Citation, CorpusInfo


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


def test_citation_defaults_date_source_to_unknown() -> None:
    _, digest = _make_sample_doc()
    citation = Citation(
        doc_id="doc_1",
        source_url="https://example.org",
        title="Test",
        lang="en",
        char_start=0,
        char_end=10,
        content_hash=digest,
        retrieved_at=datetime.now(UTC),
        encoding_detected="utf-8",
    )
    assert citation.date_source == "unknown"
    assert citation.date_value is None
    assert citation.technical_format is None


def test_citation_accepts_published_and_archive_dates_with_format() -> None:
    _, digest = _make_sample_doc()
    pub = Citation(
        doc_id="doc_pub",
        source_url="https://example.org/post",
        title="Published Post",
        lang="ru",
        char_start=0,
        char_end=10,
        content_hash=digest,
        retrieved_at=datetime.now(UTC),
        encoding_detected="utf-8",
        date_value="2018-05-12",
        date_source="published",
        technical_format="blog",
    )
    arch = Citation(
        doc_id="doc_arch",
        source_url="https://web.archive.org/web/20190101000000/https://example.org/book",
        title="Archived Book",
        lang="ru",
        char_start=0,
        char_end=10,
        content_hash=digest,
        retrieved_at=datetime.now(UTC),
        encoding_detected="cp1251",
        date_value="2019",
        date_source="first_seen_archive",
        technical_format="book",
    )
    assert pub.date_source == "published"
    assert pub.technical_format == "blog"
    assert arch.date_source == "first_seen_archive"
    assert arch.date_value == "2019"
    assert arch.technical_format == "book"


@pytest.mark.parametrize("source_kind", ["published", "first_seen_archive"])
def test_citation_rejects_missing_date_value_for_published_or_archive(source_kind: str) -> None:
    _, digest = _make_sample_doc()
    with pytest.raises(ValidationError, match="date_value"):
        Citation(
            doc_id="doc_1",
            source_url="https://example.org",
            title="Test",
            lang="en",
            char_start=0,
            char_end=10,
            content_hash=digest,
            retrieved_at=datetime.now(UTC),
            encoding_detected="utf-8",
            date_source=source_kind,  # type: ignore[arg-type]
            date_value=None,
        )


def test_corpus_info_stores_embedding_contract() -> None:
    info = CorpusInfo(
        id="chekhov_bilingual_v1",
        docs=10,
        chunks=120,
        languages=["ru", "en"],
        embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        embedding_dimensions=384,
    )
    assert info.embedding_dimensions == 384
    assert info.distance_metric == "cosine"
