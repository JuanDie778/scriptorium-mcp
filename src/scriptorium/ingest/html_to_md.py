"""HTML-to-Markdown normalization, URL canonicalization, language detection, and frontmatter I/O."""

from __future__ import annotations

import hashlib
import html as html_lib
import re
import warnings
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import yaml
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from langdetect import DetectorFactory, LangDetectException, detect, detect_langs
from markdownify import markdownify
from pydantic import BaseModel, Field, model_validator
from readability import Document as ReadabilityDocument

TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "igshid",
        "yclid",
        "ref_src",
        "_hsenc",
        "_hsmi",
    }
)

_NON_CONTENT_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "nav",
    "footer",
    "aside",
    "iframe",
    "noscript",
    "svg",
)

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_ALPHA_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_MD_SYNTAX_RE = re.compile(r"[#*_`>\[\]()~|]+")
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2}|\d{4})(?!\d)")
_CYRILLIC_LANGS: frozenset[str] = frozenset({"ru", "uk", "bg", "mk", "sr", "be"})

_ARCHIVAL_BOILERPLATE_SELECTORS = (
    '[id^="wm-ipp"], #donato, #playback, '
    "#pg-header, #pg-footer, .pg-boilerplate, section.pg-boilerplate, "
    ".mw-editsection, sup.mw-ref, sup.reference, .ws-noexport, .noprint, "
    "#headertemplate, #ws-footer, .references-small, ol.mw-references, ol.references"
)

_PG_START_RE = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:\*{1,2}|_{1,2})?(?:\\?\*){3}[ \t]*"
    r"START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*(?:\\?\*){3}(?:\*{1,2}|_{1,2})?[ \t]*$"
)
_PG_END_RE = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:\*{1,2}|_{1,2})?(?:\\?\*){3}[ \t]*"
    r"END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*(?:\\?\*){3}(?:\*{1,2}|_{1,2})?[ \t]*$"
)
_ANY_ATX_HEADING_RE = re.compile(r"(?m)^[ \t]*(#{1,6})[ \t]+\S")
_WS_EDITOR_NOTES_RE = re.compile(
    r"(?im)^[ \t]*(#{1,6})[ \t]+Примечания[ \t]+редакторов[ \t]+Викитеки[ \t]*$"
)
_WS_TRAILING_NOTES_RE = re.compile(
    r"(?im)(?:\n+[ \t]*(?:---|\*\*\*|___)[ \t]*)?\n*[ \t]*#{1,6}[ \t]+Примечания[ \t]*"
    r"(?:\n+(?:[ \t]*(?:---|\*\*\*|___)[ \t]*|[ \t]*(?:\d+\.[ \t]+)?\[?↑[^\n]*))*\s*\Z"
)


def parse_html_soup(html: str | bytes) -> BeautifulSoup:
    """Parse HTML/XHTML via lxml while suppressing benign XMLParsedAsHTMLWarning."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        return BeautifulSoup(html, "lxml")


def _strip_heading_section(text: str, heading_pattern: re.Pattern[str]) -> str:
    """Remove every section headed by heading_pattern up to the next peer/parent heading."""
    cleaned = text
    while True:
        match = heading_pattern.search(cleaned)
        if match is None:
            break
        level = len(match.group(1))
        cut_end = len(cleaned)
        for next_heading in _ANY_ATX_HEADING_RE.finditer(cleaned, match.end()):
            if len(next_heading.group(1)) <= level:
                cut_end = next_heading.start()
                break
        prefix = cleaned[: match.start()].rstrip("\n")
        suffix = cleaned[cut_end:].lstrip("\n")
        if prefix and suffix:
            cleaned = f"{prefix}\n\n{suffix}"
        else:
            cleaned = prefix or suffix
    return cleaned


def _strip_gutenberg_text_markers(markdown: str) -> str:
    """Strip Project Gutenberg start/end boilerplate and Wikisource editorial note sections."""
    cleaned = markdown
    start_match = _PG_START_RE.search(cleaned)
    if start_match:
        cleaned = cleaned[start_match.end() :]

    end_match = _PG_END_RE.search(cleaned)
    if end_match:
        cleaned = cleaned[: end_match.start()]

    cleaned = _strip_heading_section(cleaned, _WS_EDITOR_NOTES_RE)
    cleaned = _WS_TRAILING_NOTES_RE.sub("", cleaned)
    return cleaned


def normalize_url(url: str) -> str:
    """Canonicalize URLs for deduplication (strip fragments, tracking params, trailing slashes)."""
    raw = url.strip()
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()

    if scheme == "file":
        return urlunsplit((scheme, parts.netloc.lower(), parts.path, "", ""))

    hostname = (parts.hostname or "").lower()
    port = parts.port
    if port is not None and not (
        (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    ):
        netloc = f"{hostname}:{port}"
    else:
        netloc = hostname

    path = re.sub(r"(?<!:)/{2,}", "/", parts.path or "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    if not path:
        path = "/"

    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_QUERY_PARAMS
    ]
    filtered_params.sort(key=lambda pair: (pair[0], pair[1]))
    query = urlencode(filtered_params, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))


def compute_doc_id(normalized_url: str) -> str:
    """Derive deterministic 16-hex-char doc_id from a canonical URL."""
    return hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()[:16]


def normalize_markdown_body(text: str) -> str:
    """Normalize line endings, strip archival boilerplate markers, and collapse blank lines."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _strip_gutenberg_text_markers(normalized)
    lines = [line.rstrip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def count_words(text: str) -> int:
    """Count Unicode word tokens in normalized text."""
    return len(_WORD_RE.findall(text))


def _script_fallback_language(text: str) -> str:
    cyrillic = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
    latin = sum(1 for ch in text if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    if cyrillic > latin and cyrillic > 0:
        return "ru"
    if latin > 0:
        return "en"
    return "und"


def detect_language(text: str) -> str:
    """Auto-detect ISO language code from normalized text with deterministic script fallback."""
    cleaned = _URL_RE.sub(" ", text)
    cleaned = _MD_SYNTAX_RE.sub(" ", cleaned)
    alpha_chars = "".join(_ALPHA_RE.findall(cleaned))

    if len(alpha_chars) < 20:
        return _script_fallback_language(alpha_chars)

    cyrillic = sum(1 for ch in alpha_chars if "\u0400" <= ch <= "\u04ff")
    cyrillic_ratio = cyrillic / max(len(alpha_chars), 1)

    DetectorFactory.seed = 0
    try:
        langs = detect_langs(cleaned[:5000])
        if cyrillic_ratio >= 0.7:
            for item in langs:
                if item.lang in _CYRILLIC_LANGS:
                    return str(item.lang)
            return "ru"
        if langs:
            return str(langs[0].lang)
        return str(detect(cleaned[:5000]))
    except LangDetectException:
        return _script_fallback_language(alpha_chars)


class NormalizedDocument(BaseModel):
    """Normalized UTF-8 Markdown document with deterministic hash and provenance metadata."""

    doc_id: str = Field(..., min_length=1)
    source_url: str = Field(..., min_length=1)
    normalized_url: str = Field(..., min_length=1)
    title: str = Field(...)
    markdown: str = Field(...)
    content_hash: str = Field(..., pattern=r"^[a-fA-F0-9]{64}$")
    lang: str = Field(..., min_length=2)
    word_count: int = Field(..., ge=0)
    encoding_detected: str = Field(..., min_length=1)
    date_value: str | None = None
    date_source: Literal["published", "first_seen_archive", "unknown"] = "unknown"
    technical_format: str = "local_file"
    retrieved_at: datetime
    is_stub: bool = False
    raw_bytes_len: int = Field(..., ge=0)
    markdown_bytes_len: int = Field(..., ge=0)

    @model_validator(mode="after")
    def _validate_date_provenance(self) -> NormalizedDocument:
        if self.date_source in ("published", "first_seen_archive") and not self.date_value:
            raise ValueError(
                "date_value is required when date_source is 'published' or 'first_seen_archive'"
            )
        return self

    def to_manifest_record(self, relative_file_path: str | None = None) -> dict[str, Any]:
        """Serialize document metadata (excluding full body) for manifest.jsonl."""
        data = self.model_dump(mode="json", exclude={"markdown"})
        if relative_file_path is not None:
            data["file_path"] = relative_file_path
        return data

    def to_markdown_file(self) -> str:
        """Render YAML frontmatter + exact normalized Markdown body."""
        frontmatter = {
            "doc_id": self.doc_id,
            "source_url": self.source_url,
            "normalized_url": self.normalized_url,
            "title": self.title,
            "lang": self.lang,
            "content_hash": self.content_hash,
            "encoding_detected": self.encoding_detected,
            "date_value": self.date_value,
            "date_source": self.date_source,
            "technical_format": self.technical_format,
            "retrieved_at": self.retrieved_at.isoformat(),
            "word_count": self.word_count,
        }
        yaml_block = yaml.safe_dump(
            frontmatter,
            allow_unicode=True,
            sort_keys=False,
        ).strip()
        return f"---\n{yaml_block}\n---\n\n{self.markdown}"


def parse_markdown_file(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter and return (metadata, exact_markdown_body) lossless round-trip."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.startswith("---\n"):
        return {}, normalized

    end_marker = normalized.find("\n---\n", 4)
    if end_marker == -1:
        return {}, normalized

    yaml_text = normalized[4:end_marker]
    rest = normalized[end_marker + len("\n---\n") :]
    if rest.startswith("\n"):
        rest = rest[1:]

    meta = yaml.safe_load(yaml_text)
    if not isinstance(meta, dict):
        meta = {}
    return meta, rest


def _extract_published_date(soup: BeautifulSoup) -> str | None:
    meta_selectors: tuple[tuple[str, str], ...] = (
        ("property", "article:published_time"),
        ("name", "pubdate"),
        ("name", "publishdate"),
        ("name", "date"),
        ("name", "dc.date.issued"),
        ("name", "DC.date.issued"),
    )
    for attr_name, attr_val in meta_selectors:
        tag = soup.find("meta", attrs={attr_name: re.compile(f"^{re.escape(attr_val)}$", re.I)})
        if tag and tag.get("content"):
            match = _ISO_DATE_RE.search(str(tag["content"]))
            if match:
                return match.group(1)

    time_tag = soup.find("time", attrs={"datetime": True})
    if time_tag and time_tag.get("datetime"):
        match = _ISO_DATE_RE.search(str(time_tag["datetime"]))
        if match:
            return match.group(1)
    return None


def _strip_boilerplate_dom(soup: BeautifulSoup) -> None:
    # Remove Wayback Machine, Project Gutenberg, and MediaWiki/Wikisource editorial chrome.
    for elem in list(soup.select(_ARCHIVAL_BOILERPLATE_SELECTORS)):
        if elem.attrs is not None:
            elem.decompose()
    for elem in list(soup.find_all(attrs={"class": True})):
        if elem.attrs is None:
            continue
        classes = elem.get("class") or []
        if isinstance(classes, str):
            classes = classes.split()
        if any(str(cls).startswith("wm-") for cls in classes):
            elem.decompose()
    for tag_name in _NON_CONTENT_TAGS:
        for elem in list(soup.find_all(tag_name)):
            if elem.attrs is not None:
                elem.decompose()


class HTMLToMarkdownNormalizer:
    """Clean noisy HTML/text into deterministic UTF-8 Markdown with language & stub metadata."""

    def __init__(self, *, min_words: int = 50) -> None:
        self.min_words = min_words

    def normalize_text(
        self,
        text: str,
        *,
        source_url: str,
        encoding_detected: str,
        raw_bytes_len: int,
        title: str = "",
        technical_format: str = "local_file",
        date_value: str | None = None,
        date_source: Literal["published", "first_seen_archive", "unknown"] = "unknown",
        retrieved_at: datetime | None = None,
    ) -> NormalizedDocument:
        """Normalize plain text or Markdown into a NormalizedDocument."""
        norm_url = normalize_url(source_url)
        doc_id = compute_doc_id(norm_url)
        body = normalize_markdown_body(text)

        resolved_title = title.strip()
        if not resolved_title:
            first_heading = re.search(r"^#{1,6}\s+(.+)$", body, flags=re.MULTILINE)
            resolved_title = first_heading.group(1).strip() if first_heading else doc_id

        words = count_words(body)
        lang = detect_language(body)
        body_bytes = body.encode("utf-8")
        content_hash = hashlib.sha256(body_bytes).hexdigest()

        eff_date_source = date_source if date_value else "unknown"
        return NormalizedDocument(
            doc_id=doc_id,
            source_url=source_url,
            normalized_url=norm_url,
            title=resolved_title,
            markdown=body,
            content_hash=content_hash,
            lang=lang,
            word_count=words,
            encoding_detected=encoding_detected,
            date_value=date_value if eff_date_source != "unknown" else None,
            date_source=eff_date_source,
            technical_format=technical_format,
            retrieved_at=retrieved_at or datetime.now(UTC),
            is_stub=words < self.min_words,
            raw_bytes_len=raw_bytes_len,
            markdown_bytes_len=len(body_bytes),
        )

    def normalize_html(
        self,
        html: str,
        *,
        source_url: str,
        encoding_detected: str,
        raw_bytes_len: int,
        technical_format: str = "static_web",
        date_value: str | None = None,
        date_source: Literal["published", "first_seen_archive", "unknown"] = "unknown",
        title_override: str | None = None,
        retrieved_at: datetime | None = None,
    ) -> NormalizedDocument:
        """Strip boilerplate, extract main content, convert to ATX Markdown, and detect metadata."""
        soup = parse_html_soup(html)

        resolved_date = date_value
        resolved_date_source = date_source
        if resolved_date is None:
            detected_pub = _extract_published_date(soup)
            if detected_pub:
                resolved_date = detected_pub
                resolved_date_source = "published"

        title = (title_override or "").strip()
        if not title:
            if soup.title:
                title = soup.title.get_text(" ", strip=True)
            if not title:
                h1 = soup.find("h1")
                if h1:
                    title = h1.get_text(" ", strip=True)

        _strip_boilerplate_dom(soup)
        body_tag = soup.body if soup.body is not None else soup
        cleaned_body_html = str(body_tag)
        cleaned_body_words = count_words(body_tag.get_text(" ", strip=True))

        # Preserve top-level H1 if readability drops it from summary().
        h1_tag = body_tag.find("h1")
        h1_text = h1_tag.get_text(" ", strip=True) if h1_tag else ""

        selected_html = cleaned_body_html
        try:
            doc = ReadabilityDocument(str(soup))
            summary_html = doc.summary(html_partial=True)
            summary_soup = parse_html_soup(summary_html)
            summary_words = count_words(summary_soup.get_text(" ", strip=True))
            # Use readability output unless it over-stripped a short/medium valid page.
            if summary_words > 0 and (
                cleaned_body_words == 0
                or summary_words >= max(15, int(cleaned_body_words * 0.45))
            ):
                selected_html = summary_html
                if h1_text and not summary_soup.find("h1"):
                    selected_html = f"<h1>{html_lib.escape(h1_text)}</h1>\n{selected_html}"
        except Exception:
            selected_html = cleaned_body_html

        md_raw = markdownify(selected_html, heading_style="ATX", bullets="-")
        return self.normalize_text(
            md_raw,
            source_url=source_url,
            encoding_detected=encoding_detected,
            raw_bytes_len=raw_bytes_len,
            title=title,
            technical_format=technical_format,
            date_value=resolved_date,
            date_source=resolved_date_source,
            retrieved_at=retrieved_at,
        )
