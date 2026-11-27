"""Hierarchical ATX Markdown chunker preserving exact Unicode offsets and deterministic IDs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from scriptorium.core.models import Chunk, Citation
from scriptorium.ingest.html_to_md import NormalizedDocument

_ATX_HEADING_RE = re.compile(r"^[ ]{0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+[ \t]*)?$")
_FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")


def compute_chunk_id(doc_id: str, char_start: int, char_end: int, content_hash: str) -> str:
    """Derive a deterministic chunk_id from (doc_id, char_start, char_end, content_hash)."""
    payload = f"{doc_id}:{char_start}:{char_end}:{content_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass(slots=True)
class _SectionSpan:
    start: int
    end: int
    heading_path: list[str]


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _split_markdown_sections(markdown: str) -> list[_SectionSpan]:
    """Partition Markdown into contiguous offset spans tagged with ATX heading breadcrumbs."""
    if not markdown:
        return []

    sections: list[_SectionSpan] = []
    heading_stack: list[tuple[int, str]] = []
    current_start = 0
    current_path: list[str] = []

    in_fence = False
    fence_char = ""
    fence_len = 0

    pos = 0
    for line in markdown.splitlines(keepends=True):
        line_start = pos
        pos += len(line)
        stripped = line.rstrip("\r\n")

        fence_match = _FENCE_RE.match(stripped)
        if fence_match:
            marker = fence_match.group(1)
            trailing = stripped[fence_match.end() :]
            if not in_fence:
                # CommonMark: backtick opening fence info strings cannot contain backticks.
                if marker[0] == "`" and "`" in trailing:
                    pass
                else:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                    continue
            elif (
                marker[0] == fence_char
                and len(marker) >= fence_len
                and trailing.strip() == ""
            ):
                in_fence = False
                fence_char = ""
                fence_len = 0
                continue

        if in_fence:
            continue

        heading_match = _ATX_HEADING_RE.match(stripped)
        if heading_match:
            if line_start > current_start:
                s, e = _trim_span(markdown, current_start, line_start)
                if s < e:
                    sections.append(_SectionSpan(start=s, end=e, heading_path=list(current_path)))

            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_path = [item[1] for item in heading_stack]
            current_start = line_start

    if current_start < len(markdown):
        s, e = _trim_span(markdown, current_start, len(markdown))
        if s < e:
            sections.append(_SectionSpan(start=s, end=e, heading_path=list(current_path)))

    return sections


def _find_split_point(text: str, start: int, hard_end: int, min_end: int) -> int:
    """Choose a clean boundary (paragraph > newline > sentence > space > hard_end) inside text."""
    # 1. Paragraph break (\n\n)
    idx = text.rfind("\n\n", min_end, hard_end)
    if idx != -1:
        return idx

    # 2. Single newline
    idx = text.rfind("\n", min_end, hard_end)
    if idx != -1:
        return idx

    # 3. Sentence punctuation followed by whitespace
    for sep in (". ", "! ", "? ", "; "):
        idx = text.rfind(sep, min_end, hard_end)
        if idx != -1:
            return idx + 1

    # 4. Word boundary space
    idx = text.rfind(" ", min_end, hard_end)
    if idx != -1:
        return idx

    # 5. Hard character boundary
    return hard_end


class HierarchicalMarkdownChunker:
    """Split normalized UTF-8 Markdown into verifiable offset-preserving chunks."""

    def __init__(self, *, max_chars: int = 1000, overlap_chars: int = 120) -> None:
        if max_chars < 20:
            raise ValueError("max_chars must be >= 20")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def _split_section(self, markdown: str, section: _SectionSpan) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        cursor = section.start

        while cursor < section.end:
            if section.end - cursor <= self.max_chars:
                s, e = _trim_span(markdown, cursor, section.end)
                if s < e:
                    spans.append((s, e))
                break

            hard_end = min(section.end, cursor + self.max_chars)
            min_end = cursor + max(1, self.max_chars // 3)
            cut = _find_split_point(markdown, cursor, hard_end, min_end)
            if cut <= cursor:
                cut = hard_end

            s, e = _trim_span(markdown, cursor, cut)
            if s < e:
                spans.append((s, e))

            if cut >= section.end:
                break

            next_cursor = max(cursor + 1, cut - self.overlap_chars)
            # Align overlap start cleanly to a word/line boundary when possible.
            if next_cursor > cursor + 1 and next_cursor < cut:
                space_idx = markdown.find(" ", next_cursor, cut)
                if space_idx != -1 and space_idx + 1 < cut:
                    next_cursor = space_idx + 1
            while next_cursor < section.end and markdown[next_cursor].isspace():
                next_cursor += 1
            if next_cursor <= cursor:
                next_cursor = cut
            cursor = next_cursor

        return spans

    def chunk_document(self, doc: NormalizedDocument) -> list[Chunk]:
        """Produce deterministic, hash-verified Chunk objects for a NormalizedDocument."""
        markdown = doc.markdown
        if not markdown:
            return []

        expected_hash = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
        if expected_hash.lower() != doc.content_hash.lower():
            raise ValueError(
                f"Document '{doc.doc_id}' content_hash mismatch: expected {expected_hash}, "
                f"got {doc.content_hash}"
            )

        sections = _split_markdown_sections(markdown)
        chunks: list[Chunk] = []
        seen_ids: set[str] = set()

        for section in sections:
            for char_start, char_end in self._split_section(markdown, section):
                text_slice = markdown[char_start:char_end]
                if not text_slice:
                    continue
                chunk_id = compute_chunk_id(doc.doc_id, char_start, char_end, doc.content_hash)
                if chunk_id in seen_ids:
                    continue
                seen_ids.add(chunk_id)

                citation = Citation(
                    doc_id=doc.doc_id,
                    source_url=doc.source_url,
                    title=doc.title,
                    heading_path=list(section.heading_path),
                    lang=doc.lang,
                    char_start=char_start,
                    char_end=char_end,
                    content_hash=doc.content_hash,
                    retrieved_at=doc.retrieved_at,
                    encoding_detected=doc.encoding_detected,
                    date_value=doc.date_value,
                    date_source=doc.date_source,
                    technical_format=doc.technical_format,
                )
                chunk = Chunk(chunk_id=chunk_id, text=text_slice, citation=citation)
                chunks.append(chunk)

        return chunks
