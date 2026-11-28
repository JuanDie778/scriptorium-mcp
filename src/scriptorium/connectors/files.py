"""Local filesystem connector supporting HTML, MD, TXT, EPUB, FB2, and FB2.ZIP."""

from __future__ import annotations

import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Literal
from urllib.parse import unquote

from markdownify import markdownify

from scriptorium.connectors.base import ConnectorOutcome
from scriptorium.core.resource_guard import ResourceGuard
from scriptorium.ingest.encoding import EncodingDecodeError, EncodingNormalizer
from scriptorium.ingest.html_to_md import (
    HTMLToMarkdownNormalizer,
    NormalizedDocument,
    _strip_boilerplate_dom,
    parse_html_soup,
)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".html", ".htm", ".md", ".txt", ".epub", ".fb2"})
_XML_DECL_ENCODING_RE = re.compile(
    r"""(<\?xml[^?]*?)\s+encoding\s*=\s*["'][^"']+["']""",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2}|\d{4})(?!\d)")


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _iter_supported_files(target_path: Path) -> list[Path]:
    if target_path.is_file():
        return [target_path]
    if not target_path.exists():
        raise FileNotFoundError(f"Local target path does not exist: {target_path}")

    found: list[Path] = []
    for path in sorted(target_path.rglob("*")):
        if not path.is_file():
            continue
        lower_name = path.name.lower()
        if lower_name.endswith(".fb2.zip") or path.suffix.lower() in SUPPORTED_EXTENSIONS:
            found.append(path)
    return found


def _element_text(elem: ET.Element) -> str:
    return " ".join("".join(elem.itertext()).split()).strip()


def _render_fb2_body(root: ET.Element) -> tuple[str, str | None, str]:
    """Convert parsed FB2 XML ElementTree into (title, pub_date, markdown_body)."""
    title = ""
    date_value: str | None = None
    publish_year: str | None = None

    # Gate 3 (Temporal Provenance): Extract work publication date ONLY from <title-info><date>
    # or <publish-info><year>, never from <document-info><date> (which is file creation date).
    for elem in root.iter():
        tag = _local_name(elem.tag)
        if tag == "title-info":
            for child in elem:
                ctag = _local_name(child.tag)
                if ctag == "book-title" and not title:
                    title = _element_text(child)
                elif ctag == "date" and date_value is None:
                    raw_date = child.attrib.get("value") or _element_text(child)
                    match = _ISO_DATE_RE.search(raw_date)
                    if match:
                        date_value = match.group(1)
        elif tag == "publish-info" and publish_year is None:
            for child in elem:
                if _local_name(child.tag) == "year":
                    match = _ISO_DATE_RE.search(_element_text(child))
                    if match:
                        publish_year = match.group(1)
                        break

    if not title:
        for elem in root.iter():
            if _local_name(elem.tag) == "book-title":
                title = _element_text(elem)
                if title:
                    break

    if date_value is None and publish_year is not None:
        date_value = publish_year

    blocks: list[str] = []
    if title:
        blocks.append(f"# {title}")

    def _walk_section(node: ET.Element, depth: int) -> None:
        heading_level = min(6, max(1, depth))
        for child in node:
            tag = _local_name(child.tag)
            if tag == "title":
                heading_text = _element_text(child)
                if heading_text and heading_text != title:
                    blocks.append(f"{'#' * heading_level} {heading_text}")
            elif tag == "subtitle":
                sub_text = _element_text(child)
                if sub_text:
                    blocks.append(f"{'#' * min(6, heading_level + 1)} {sub_text}")
            elif tag == "section":
                _walk_section(child, depth + 1)
            elif tag in ("p", "v", "text-author"):
                para = _element_text(child)
                if para:
                    blocks.append(para)
            elif tag in ("poem", "stanza", "epigraph", "cite"):
                _walk_section(child, depth)

    for child in root:
        if _local_name(child.tag) == "body":
            _walk_section(child, depth=2)

    return title, date_value, "\n\n".join(blocks)


def _strip_xml_encoding_decl(xml_text: str) -> str:
    return _XML_DECL_ENCODING_RE.sub(r"\1", xml_text.lstrip(), count=1)


def _extract_html_provenance_overrides(html_text: str) -> tuple[str | None, str | None]:
    """Extract optional Scriptorium provenance <meta> tags from local archival HTML."""
    head_snippet = html_text[:8192]
    if "scriptorium:" not in head_snippet.lower():
        return None, None
    soup = parse_html_soup(head_snippet)
    url_tag = soup.find("meta", attrs={"name": re.compile(r"^scriptorium:source_url$", re.I)})
    fmt_tag = soup.find(
        "meta",
        attrs={"name": re.compile(r"^scriptorium:technical_format$", re.I)},
    )
    source_override = (
        str(url_tag["content"]).strip() if url_tag and url_tag.get("content") else None
    )
    format_override = (
        str(fmt_tag["content"]).strip() if fmt_tag and fmt_tag.get("content") else None
    )
    return source_override or None, format_override or None


class LocalFileConnector:
    """Ingest local HTML, Markdown, text, EPUB, FB2, and FB2.ZIP files with Gate 1 checks."""

    def __init__(
        self,
        *,
        encoding_normalizer: EncodingNormalizer | None = None,
        html_normalizer: HTMLToMarkdownNormalizer | None = None,
        resource_guard: ResourceGuard | None = None,
    ) -> None:
        self.encoding_normalizer = encoding_normalizer or EncodingNormalizer()
        self.html_normalizer = html_normalizer or HTMLToMarkdownNormalizer()
        self.resource_guard = resource_guard

    def _ingest_fb2_bytes(
        self,
        raw_bytes: bytes,
        *,
        source_url: str,
        fallback_title: str,
        encoding_hint: str,
        raw_bytes_len: int,
    ) -> NormalizedDocument:
        decoded = self.encoding_normalizer.decode_bytes(raw_bytes, encoding_hint=encoding_hint)
        xml_clean = _strip_xml_encoding_decl(decoded.text)
        root = ET.fromstring(xml_clean)
        title, pub_date, md_body = _render_fb2_body(root)
        date_source: Literal["published", "first_seen_archive", "unknown"] = (
            "published" if pub_date else "unknown"
        )
        return self.html_normalizer.normalize_text(
            md_body,
            source_url=source_url,
            encoding_detected=decoded.encoding_detected,
            raw_bytes_len=raw_bytes_len,
            title=title or fallback_title,
            technical_format="book",
            date_value=pub_date,
            date_source=date_source,
        )

    def _ingest_epub(
        self,
        path: Path,
        *,
        source_url: str,
        encoding_hint: str,
    ) -> NormalizedDocument:
        raw_bytes_len = path.stat().st_size
        title = path.stem
        pub_date: str | None = None
        chapter_members: list[str] = []

        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            name_set = set(names)
            opf_path: str | None = None

            if "META-INF/container.xml" in name_set:
                container_raw = zf.read("META-INF/container.xml")
                container_dec = self.encoding_normalizer.decode_bytes(container_raw)
                container_root = ET.fromstring(_strip_xml_encoding_decl(container_dec.text))
                for elem in container_root.iter():
                    if _local_name(elem.tag) == "rootfile" and elem.attrib.get("full-path"):
                        opf_path = elem.attrib["full-path"]
                        break

            if opf_path and opf_path in name_set:
                opf_raw = zf.read(opf_path)
                opf_dec = self.encoding_normalizer.decode_bytes(opf_raw)
                opf_root = ET.fromstring(_strip_xml_encoding_decl(opf_dec.text))
                opf_dir = posixpath.dirname(opf_path)

                manifest_map: dict[str, str] = {}
                spine_ids: list[str] = []
                for elem in opf_root.iter():
                    tag = _local_name(elem.tag)
                    if tag == "title" and _element_text(elem):
                        title = _element_text(elem)
                    elif tag == "date" and pub_date is None:
                        match = _ISO_DATE_RE.search(_element_text(elem))
                        if match:
                            pub_date = match.group(1)
                    elif tag == "item":
                        item_id = elem.attrib.get("id")
                        href = elem.attrib.get("href")
                        if item_id and href:
                            clean_href = unquote(href.split("#", 1)[0]).lstrip("/")
                            resolved = posixpath.normpath(posixpath.join(opf_dir, clean_href))
                            manifest_map[item_id] = resolved
                    elif tag == "itemref":
                        idref = elem.attrib.get("idref")
                        if idref:
                            spine_ids.append(idref)

                for idref in spine_ids:
                    member = manifest_map.get(idref)
                    if member and member in name_set:
                        chapter_members.append(member)

            if not chapter_members:
                chapter_members = sorted(
                    n for n in names if n.lower().endswith((".xhtml", ".html", ".htm"))
                )

            chapters_md: list[str] = []
            detected_encodings: list[str] = []
            for member in chapter_members:
                chapter_bytes = zf.read(member)
                decoded = self.encoding_normalizer.decode_bytes(
                    chapter_bytes,
                    encoding_hint=encoding_hint,
                )
                detected_encodings.append(decoded.encoding_detected)
                soup = parse_html_soup(decoded.text)
                _strip_boilerplate_dom(soup)
                body_node = soup.body if soup.body is not None else soup
                chapter_md = markdownify(str(body_node), heading_style="ATX", bullets="-").strip()
                if chapter_md:
                    chapters_md.append(chapter_md)

        combined = "\n\n".join(chapters_md)
        if title and not combined.startswith("# "):
            combined = f"# {title}\n\n{combined}" if combined else f"# {title}"

        primary_encoding = detected_encodings[0] if detected_encodings else "utf-8"
        date_source: Literal["published", "first_seen_archive", "unknown"] = (
            "published" if pub_date else "unknown"
        )
        return self.html_normalizer.normalize_text(
            combined,
            source_url=source_url,
            encoding_detected=primary_encoding,
            raw_bytes_len=raw_bytes_len,
            title=title,
            technical_format="book",
            date_value=pub_date,
            date_source=date_source,
        )

    def ingest_path(
        self,
        path_or_uri: str | Path,
        *,
        encoding_hint: str = "auto",
    ) -> ConnectorOutcome:
        """Walk path_or_uri and normalize all supported documents."""
        target = Path(path_or_uri)
        outcome = ConnectorOutcome()
        files = _iter_supported_files(target)

        for file_path in files:
            source_url = file_path.resolve().as_uri()
            lower_name = file_path.name.lower()
            try:
                if lower_name.endswith(".fb2.zip"):
                    with zipfile.ZipFile(file_path, "r") as zf:
                        fb2_members = [
                            n
                            for n in zf.namelist()
                            if not n.endswith("/") and n.lower().endswith(".fb2")
                        ]
                        if not fb2_members:
                            fb2_members = [n for n in zf.namelist() if not n.endswith("/")]
                        if not fb2_members:
                            raise ValueError(f"Empty archive: {file_path}")
                        raw_inner = zf.read(fb2_members[0])
                    doc = self._ingest_fb2_bytes(
                        raw_inner,
                        source_url=source_url,
                        fallback_title=file_path.name[:-8],
                        encoding_hint=encoding_hint,
                        raw_bytes_len=file_path.stat().st_size,
                    )
                elif file_path.suffix.lower() == ".fb2":
                    raw_bytes = file_path.read_bytes()
                    doc = self._ingest_fb2_bytes(
                        raw_bytes,
                        source_url=source_url,
                        fallback_title=file_path.stem,
                        encoding_hint=encoding_hint,
                        raw_bytes_len=len(raw_bytes),
                    )
                elif file_path.suffix.lower() == ".epub":
                    doc = self._ingest_epub(
                        file_path,
                        source_url=source_url,
                        encoding_hint=encoding_hint,
                    )
                elif file_path.suffix.lower() in (".html", ".htm"):
                    raw_bytes = file_path.read_bytes()
                    decoded = self.encoding_normalizer.decode_bytes(
                        raw_bytes,
                        encoding_hint=encoding_hint,
                    )
                    meta_url, meta_format = _extract_html_provenance_overrides(decoded.text)
                    doc = self.html_normalizer.normalize_html(
                        decoded.text,
                        source_url=meta_url or source_url,
                        encoding_detected=decoded.encoding_detected,
                        raw_bytes_len=len(raw_bytes),
                        technical_format=meta_format or "local_file",
                    )
                else:
                    raw_bytes = file_path.read_bytes()
                    decoded = self.encoding_normalizer.decode_bytes(
                        raw_bytes,
                        encoding_hint=encoding_hint,
                    )
                    explicit_title = ""
                    if file_path.suffix.lower() == ".md":
                        heading_match = re.search(
                            r"^#{1,6}\s+(.+)$",
                            decoded.text,
                            flags=re.MULTILINE,
                        )
                        if heading_match:
                            explicit_title = heading_match.group(1).strip()
                    doc = self.html_normalizer.normalize_text(
                        decoded.text,
                        source_url=source_url,
                        encoding_detected=decoded.encoding_detected,
                        raw_bytes_len=len(raw_bytes),
                        title=explicit_title or file_path.stem,
                        technical_format="local_file",
                    )

                outcome.documents.append(doc)
            except EncodingDecodeError as exc:
                outcome.quarantined.append({"source_url": source_url, "reason": str(exc)})
            except Exception as exc:
                outcome.errors.append({"source_url": source_url, "error": str(exc)})

            if self.resource_guard is not None:
                self.resource_guard.check_and_enforce(f"files:{file_path.name}")

        return outcome
