"""Unit tests for hierarchical ATX Markdown chunking and deterministic span verification."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest

from scriptorium.index.chunker import HierarchicalMarkdownChunker, compute_chunk_id
from scriptorium.ingest.html_to_md import NormalizedDocument


def _make_doc(
    markdown: str,
    *,
    doc_id: str = "doc_test_01",
    lang: str = "en",
) -> NormalizedDocument:
    body_bytes = markdown.encode("utf-8")
    return NormalizedDocument(
        doc_id=doc_id,
        source_url="https://example.org/test",
        normalized_url="https://example.org/test",
        title="Test Document",
        markdown=markdown,
        content_hash=hashlib.sha256(body_bytes).hexdigest(),
        lang=lang,
        word_count=len(markdown.split()),
        encoding_detected="utf-8",
        date_value="1899",
        date_source="published",
        technical_format="book",
        retrieved_at=datetime.now(UTC),
        is_stub=False,
        raw_bytes_len=len(body_bytes),
        markdown_bytes_len=len(body_bytes),
    )


def test_chunker_tracks_atx_hierarchy_ignores_code_fences_and_verifies_100pct() -> None:
    md = (
        "# Anton Chekhov\n\n"
        "Introductory note before chapters.\n\n"
        "## Chapter I — Yalta\n\n"
        "Говорили, что на набережной появилось новое лицо: дама с собачкой.\n\n"
        "### Code Example\n\n"
        "```python\n"
        "# This is a Python comment, NOT a Markdown heading!\n"
        "x = 42\n"
        "```\n\n"
        "## Chapter II — Moscow\n\n"
        "Back in Moscow, winter had already begun and snow covered the avenues."
    )
    doc = _make_doc(md, lang="ru")
    chunker = HierarchicalMarkdownChunker(max_chars=500, overlap_chars=50)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 4
    paths = [c.citation.heading_path for c in chunks]
    assert paths == [
        ["Anton Chekhov"],
        ["Anton Chekhov", "Chapter I — Yalta"],
        ["Anton Chekhov", "Chapter I — Yalta", "Code Example"],
        ["Anton Chekhov", "Chapter II — Moscow"],
    ]

    for ch in chunks:
        assert ch.verify_against(md) is True
        assert md[ch.citation.char_start : ch.citation.char_end] == ch.text
        assert ch.citation.date_value == "1899"
        assert ch.citation.date_source == "published"
        assert ch.citation.technical_format == "book"
        expected_id = compute_chunk_id(
            doc.doc_id,
            ch.citation.char_start,
            ch.citation.char_end,
            doc.content_hash,
        )
        assert ch.chunk_id == expected_id


def test_chunker_splits_long_sections_with_overlap_and_exact_unicode_offsets() -> None:
    paras = [
        f"Абзац номер {i}: Дмитрий Дмитрич Гуров гулял по набережной Ялты у моря."
        for i in range(1, 15)
    ]
    md = "# Дама с собачкой\n\n" + "\n\n".join(paras)
    doc = _make_doc(md, lang="ru")
    chunker = HierarchicalMarkdownChunker(max_chars=260, overlap_chars=60)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 4
    for ch in chunks:
        assert len(ch.text) <= 260
        assert ch.verify_against(md) is True
        assert ch.citation.heading_path == ["Дама с собачкой"]

    # Deterministic re-chunking produces identical chunk_ids and spans.
    chunks_again = chunker.chunk_document(doc)
    assert [c.chunk_id for c in chunks] == [c.chunk_id for c in chunks_again]
    assert [(c.citation.char_start, c.citation.char_end) for c in chunks] == [
        (c.citation.char_start, c.citation.char_end) for c in chunks_again
    ]


def test_chunker_handles_headingless_empty_and_tampered_hash_docs() -> None:
    chunker = HierarchicalMarkdownChunker(max_chars=200, overlap_chars=30)

    plain = "Plain paragraph without any Markdown headings at all."
    doc_plain = _make_doc(plain)
    chunks = chunker.chunk_document(doc_plain)
    assert len(chunks) == 1
    assert chunks[0].citation.heading_path == []
    assert chunks[0].verify_against(plain) is True

    empty_doc = _make_doc("")
    assert chunker.chunk_document(empty_doc) == []

    bad_doc = doc_plain.model_copy(update={"content_hash": "0" * 64})
    with pytest.raises(ValueError, match="content_hash mismatch"):
        chunker.chunk_document(bad_doc)

    # Unbroken token longer than max_chars must terminate and verify 100%.
    long_token = "https://example.org/" + ("a" * 120)
    doc_long = _make_doc(long_token)
    tight_chunker = HierarchicalMarkdownChunker(max_chars=40, overlap_chars=8)
    long_chunks = tight_chunker.chunk_document(doc_long)
    assert len(long_chunks) >= 4
    assert all(c.verify_against(long_token) for c in long_chunks)


def test_chunker_respects_commonmark_closing_fence_without_info_string() -> None:
    md = (
        "# Real Heading\n\n"
        "```markdown\n"
        "```python\n"
        "# Still inside code fence because closing fences cannot carry info strings\n"
        "```\n\n"
        "After the fenced code block."
    )
    doc = _make_doc(md)
    chunks = HierarchicalMarkdownChunker(max_chars=500, overlap_chars=50).chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].citation.heading_path == ["Real Heading"]
    assert chunks[0].verify_against(md) is True
