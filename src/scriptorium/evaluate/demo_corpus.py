"""Reproducible public-domain demo corpus manifest, mirror fetcher, and story extractor."""

from __future__ import annotations

import hashlib
import html as html_lib
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
import yaml
from pydantic import BaseModel, Field, model_validator

from scriptorium.core.config import (
    HardwareGovernance,
    ProjectMetadata,
    ScrapingConfig,
    ScriptoriumConfig,
    SourceTarget,
)
from scriptorium.ingest.encoding import EncodingNormalizer
from scriptorium.ingest.html_to_md import compute_doc_id, normalize_url, parse_html_soup

DEFAULT_USER_AGENT = "ScriptoriumMCP/0.1 (+https://github.com/JuanDie778/scriptorium-mcp)"
_PG_END_MARKER_RE = re.compile(
    r"END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK",
    re.IGNORECASE,
)
_HEADING_RANK: dict[str, int] = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 502, 504})
_PARSOID_ABOUT_REVID_RE = re.compile(r'about=["\'][^"\']*/revision/(\d+)["\']', re.IGNORECASE)
_PARSOID_META_SHA1_RE = re.compile(
    r'<meta\b[^>]*property=["\']mw:revisionSHA1["\'][^>]*content=["\']([0-9a-zA-Z]+)["\']'
    r'|<meta\b[^>]*content=["\']([0-9a-zA-Z]+)["\'][^>]*property=["\']mw:revisionSHA1["\']',
    re.IGNORECASE,
)


class ChecksumMismatchError(RuntimeError):
    """Raised when a downloaded or cached artifact fails pinned SHA-256 verification."""


class RawDownloadSpec(BaseModel):
    """Single upstream archival artifact with mirror failover URLs and pinned SHA-256."""

    artifact_id: str = Field(..., min_length=1)
    urls: list[str] = Field(..., min_length=1)
    sha256: str = Field(..., pattern=r"^[a-fA-F0-9]{64}$")
    encoding: str = Field(default="utf-8", min_length=1)
    oldid: int | None = Field(default=None, ge=1)
    revision_sha1: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{40}$")
    wikisource_title: str | None = None


class StorySpec(BaseModel):
    """Single parallel story entry mapped from one or more verified raw artifacts."""

    slug: str = Field(..., min_length=1)
    pair_id: str = Field(..., min_length=1)
    lang: str = Field(..., min_length=2)
    title: str = Field(..., min_length=1)
    published_year: str = Field(..., pattern=r"^\d{4}$")
    technical_format: str = Field(..., min_length=1)
    artifact_id: str | None = None
    artifact_ids: list[str] = Field(default_factory=list)
    extract_section_h2: str | None = None
    extract_section_tag: Literal["h1", "h2", "h3", "h4"] = "h2"
    canonical_url: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_artifact_binding(self) -> StorySpec:
        has_single = bool(self.artifact_id)
        has_multi = bool(self.artifact_ids)
        if has_single == has_multi:
            raise ValueError(
                f"Story '{self.slug}' must specify exactly one of 'artifact_id' or 'artifact_ids'."
            )
        if has_multi and self.extract_section_h2 is not None:
            raise ValueError(
                f"Story '{self.slug}' cannot combine multi-artifact assembly with "
                "'extract_section_h2'."
            )
        return self

    @property
    def resolved_artifact_ids(self) -> list[str]:
        """Return ordered artifact IDs backing this story."""
        if self.artifact_id is not None:
            return [self.artifact_id]
        return list(self.artifact_ids)

    @property
    def expected_doc_id(self) -> str:
        """Return deterministic 16-hex doc_id derived from normalized canonical_url."""
        return compute_doc_id(normalize_url(self.canonical_url))


class CorpusManifest(BaseModel):
    """Schema for corpus/manifest.yaml describing reproducible public-domain corpora."""

    corpus_id: str = Field(..., min_length=1)
    version: str = Field(default="1.0.0", min_length=1)
    description: str = Field(..., min_length=1)
    license: str = Field(..., min_length=1)
    raw_downloads: list[RawDownloadSpec] = Field(..., min_length=1)
    stories: list[StorySpec] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_integrity(self) -> CorpusManifest:
        artifact_ids: set[str] = set()
        for spec in self.raw_downloads:
            if spec.artifact_id in artifact_ids:
                raise ValueError(f"Duplicate artifact_id in manifest: '{spec.artifact_id}'")
            artifact_ids.add(spec.artifact_id)

        slugs: set[str] = set()
        normalized_urls: set[str] = set()
        for story in self.stories:
            if story.slug in slugs:
                raise ValueError(f"Duplicate story slug in manifest: '{story.slug}'")
            slugs.add(story.slug)

            norm_url = normalize_url(story.canonical_url)
            if norm_url in normalized_urls:
                raise ValueError(
                    f"Duplicate normalized canonical_url in manifest for story '{story.slug}': "
                    f"'{norm_url}'"
                )
            normalized_urls.add(norm_url)

            for aid in story.resolved_artifact_ids:
                if aid not in artifact_ids:
                    raise ValueError(
                        f"Story '{story.slug}' references unknown artifact_id '{aid}'."
                    )
        return self

    def artifact_map(self) -> dict[str, RawDownloadSpec]:
        """Return mapping from artifact_id to RawDownloadSpec."""
        return {spec.artifact_id: spec for spec in self.raw_downloads}

    def slug_to_doc_id(self) -> dict[str, str]:
        """Return deterministic mapping from story slug to expected doc_id."""
        return {story.slug: story.expected_doc_id for story in self.stories}


class DemoCorpusPrepReport(BaseModel):
    """Summary of raw download verification and story-level extraction."""

    corpus_id: str
    manifest_version: str
    raw_dir: str
    stories_dir: str
    artifacts_total: int
    artifacts_cached: int
    artifacts_downloaded: int
    raw_download_bytes_total: int
    stories_prepared: int
    gutenberg_artifact_count: int = 0
    wikisource_artifact_count: int = 0
    pair_count: int = 0
    story_doc_ids: dict[str, str] = Field(default_factory=dict)
    story_files: dict[str, str] = Field(default_factory=dict)


def load_corpus_manifest(path: Path) -> CorpusManifest:
    """Load and strictly validate corpus/manifest.yaml."""
    raw_text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at root of corpus manifest: {path}")
    return CorpusManifest.model_validate(data)


def _normalize_heading_text(text: str) -> str:
    return " ".join(text.split()).casefold()


def extract_gutenberg_section_html(
    raw_bytes: bytes,
    heading_text: str,
    *,
    tag_name: Literal["h1", "h2", "h3", "h4"] = "h2",
    encoding: str = "utf-8",
) -> str:
    """Deterministically extract a single story's inner HTML between heading boundaries."""
    decoded = EncodingNormalizer().decode_bytes(raw_bytes, encoding_hint=encoding)
    soup = parse_html_soup(decoded.text)

    target_norm = _normalize_heading_text(heading_text)
    target_heading = None
    for candidate in soup.find_all(tag_name):
        if _normalize_heading_text(candidate.get_text(" ", strip=True)) == target_norm:
            target_heading = candidate
            break

    if target_heading is None:
        raise ValueError(
            f"Heading <{tag_name}> matching '{heading_text}' not found in Gutenberg volume."
        )

    target_rank = _HEADING_RANK[tag_name]
    stop_tags = {tag for tag, rank in _HEADING_RANK.items() if rank <= target_rank}

    parts: list[str] = []
    cursor = target_heading.next_sibling
    while cursor is not None:
        elem_name = getattr(cursor, "name", None)
        if elem_name in stop_tags:
            break
        if elem_name is not None:
            elem_id = str(cursor.get("id") or "")
            classes = cursor.get("class") or []
            if isinstance(classes, str):
                classes = classes.split()
            if elem_id == "pg-footer" or "pg-boilerplate" in classes:
                break
            rendered = str(cursor)
            if _PG_END_MARKER_RE.search(rendered):
                break
            parts.append(rendered)
        cursor = cursor.next_sibling

    extracted = "\n".join(parts).strip()
    if not extracted:
        raise ValueError(
            f"Extracted empty content for heading <{tag_name}> '{heading_text}'."
        )
    return extracted


def extract_wikisource_body_html(raw_bytes: bytes, *, encoding: str = "utf-8") -> str:
    """Extract inner HTML body from a pinned Wikisource Parsoid HTML revision."""
    decoded = EncodingNormalizer().decode_bytes(raw_bytes, encoding_hint=encoding)
    soup = parse_html_soup(decoded.text)
    body = soup.body if soup.body is not None else soup
    inner = "".join(str(child) for child in body.children).strip()
    if not inner:
        raise ValueError("Wikisource artifact produced empty HTML body.")
    return inner


def _wrap_story_html(story: StorySpec, inner_html: str) -> str:
    escaped_title = html_lib.escape(story.title, quote=True)
    escaped_url = html_lib.escape(story.canonical_url, quote=True)
    escaped_fmt = html_lib.escape(story.technical_format, quote=True)
    escaped_year = html_lib.escape(story.published_year, quote=True)
    escaped_lang = html_lib.escape(story.lang, quote=True)
    return (
        "<!doctype html>\n"
        f'<html lang="{escaped_lang}">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        f"  <title>{escaped_title}</title>\n"
        f'  <meta name="date" content="{escaped_year}">\n'
        f'  <meta name="scriptorium:source_url" content="{escaped_url}">\n'
        f'  <meta name="scriptorium:technical_format" content="{escaped_fmt}">\n'
        "</head>\n"
        "<body>\n"
        "<article>\n"
        f"<h1>{escaped_title}</h1>\n"
        f"{inner_html}\n"
        "</article>\n"
        "</body>\n"
        "</html>\n"
    )


def _is_wikisource_host(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host == "wikisource.org" or host.endswith(".wikisource.org")


def _parsoid_html_matches_revision(
    raw_bytes: bytes,
    oldid: int,
    expected_sha1: str,
) -> bool:
    """Verify Parsoid HTML embeds matching revision oldid and base-36 mw:revisionSHA1 metadata."""
    if len(raw_bytes) <= 200:
        return False
    try:
        html_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return False

    lower_html = html_text.lower()
    if "<body" not in lower_html:
        return False

    head_window = html_text[:8192]
    about_match = _PARSOID_ABOUT_REVID_RE.search(head_window)
    if about_match is None or int(about_match.group(1)) != oldid:
        return False

    sha1_match = _PARSOID_META_SHA1_RE.search(head_window)
    if sha1_match is None:
        return False
    base36_sha1 = sha1_match.group(1) or sha1_match.group(2)
    try:
        decoded_hex = format(int(base36_sha1, 36), "040x")
    except ValueError:
        return False
    return decoded_hex.lower() == expected_sha1.lower()


def _verify_wikisource_revision_sha1(
    client: httpx.Client,
    oldid: int,
    expected_sha1: str,
    *,
    api_host: str = "ru.wikisource.org",
) -> bool:
    """Verify immutable MediaWiki revision SHA-1 for a pinned oldid via the Action API."""
    resp = client.get(
        f"https://{api_host}/w/api.php",
        params={
            "action": "query",
            "revids": str(oldid),
            "prop": "revisions",
            "rvprop": "ids|sha1",
            "format": "json",
        },
    )
    if resp.status_code != 200:
        return False
    payload = resp.json()
    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        for rev in page.get("revisions", []):
            if int(rev.get("revid", -1)) == oldid:
                actual_sha1 = str(rev.get("sha1") or "").lower()
                return actual_sha1 == expected_sha1.lower()
    return False


def _download_and_verify_artifact(
    spec: RawDownloadSpec,
    *,
    client: httpx.Client,
    verify_revision_fallback: bool,
    politeness_delay_sec: float,
    sleep_fn: Callable[[float], None],
    network_calls_made: int,
) -> tuple[bytes, int]:
    """Fetch artifact across mirror URLs with polite spacing and strict SHA-256 verification."""
    checksum_errors: list[str] = []
    transport_errors: list[str] = []
    calls = network_calls_made

    for url in spec.urls:
        max_attempts = 2
        for attempt in range(max_attempts):
            if calls > 0 and politeness_delay_sec > 0:
                sleep_fn(politeness_delay_sec)
            calls += 1

            try:
                resp = client.get(url)
            except httpx.HTTPError as exc:
                transport_errors.append(f"{url}: {exc}")
                if attempt + 1 < max_attempts:
                    continue
                break

            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < max_attempts:
                transport_errors.append(f"{url}: HTTP {resp.status_code}")
                continue

            if resp.status_code != 200:
                transport_errors.append(f"{url}: HTTP {resp.status_code}")
                break

            raw_bytes = resp.content
            actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha256.lower() == spec.sha256.lower():
                return raw_bytes, calls

            if (
                verify_revision_fallback
                and spec.oldid is not None
                and spec.revision_sha1 is not None
                and _is_wikisource_host(url)
                and _parsoid_html_matches_revision(raw_bytes, spec.oldid, spec.revision_sha1)
            ):
                if calls > 0 and politeness_delay_sec > 0:
                    sleep_fn(politeness_delay_sec)
                calls += 1
                api_host = (urlsplit(url).hostname or "ru.wikisource.org").lower()
                if _verify_wikisource_revision_sha1(
                    client,
                    spec.oldid,
                    spec.revision_sha1,
                    api_host=api_host,
                ):
                    return raw_bytes, calls

            checksum_errors.append(
                f"{url}: expected sha256={spec.sha256}, got {actual_sha256}"
            )
            break

    if checksum_errors:
        raise ChecksumMismatchError(
            f"SHA-256 verification failed for artifact '{spec.artifact_id}': "
            + "; ".join(checksum_errors)
        )

    raise RuntimeError(
        f"Failed to download artifact '{spec.artifact_id}' from all mirrors: "
        + "; ".join(transport_errors)
    )


def fetch_and_prepare_demo_corpus(
    manifest_path: Path,
    raw_dir: Path,
    *,
    offline: bool = False,
    verify_revision_fallback: bool = False,
    politeness_delay_sec: float = 0.2,
    timeout_sec: float = 30.0,
    user_agent: str = DEFAULT_USER_AGENT,
    transport: httpx.BaseTransport | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> DemoCorpusPrepReport:
    """Fetch, SHA-256 verify, and extract story-level HTML files from corpus/manifest.yaml."""
    manifest = load_corpus_manifest(manifest_path)
    raw_root = Path(raw_dir)
    downloads_dir = raw_root / "_downloads"
    stories_dir = raw_root / "stories"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    stories_dir.mkdir(parents=True, exist_ok=True)

    artifact_bytes: dict[str, bytes] = {}
    artifacts_cached = 0
    artifacts_downloaded = 0
    network_calls_made = 0

    client_kwargs: dict[str, object] = {
        "headers": {"User-Agent": user_agent},
        "follow_redirects": True,
        "timeout": timeout_sec,
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:  # type: ignore[arg-type]
        for spec in manifest.raw_downloads:
            cache_path = downloads_dir / f"{spec.artifact_id}.html"
            if cache_path.exists():
                cached = cache_path.read_bytes()
                actual_sha256 = hashlib.sha256(cached).hexdigest()
                if actual_sha256.lower() == spec.sha256.lower():
                    artifact_bytes[spec.artifact_id] = cached
                    artifacts_cached += 1
                    continue
                # Never trust mismatched local cached bytes directly: fail closed unless
                # online revision fallback re-fetches and verifies fresh Parsoid HTML.
                if not (
                    verify_revision_fallback
                    and not offline
                    and spec.oldid is not None
                    and spec.revision_sha1 is not None
                ):
                    raise ChecksumMismatchError(
                        f"Cached artifact '{spec.artifact_id}' at {cache_path} failed SHA-256 "
                        f"check (expected={spec.sha256}, actual={actual_sha256})."
                    )

            if offline:
                raise FileNotFoundError(
                    f"Offline mode enabled, missing cached artifact '{spec.artifact_id}' "
                    f"at {cache_path}. Run without --offline first to populate cache."
                )

            raw_bytes, network_calls_made = _download_and_verify_artifact(
                spec,
                client=client,
                verify_revision_fallback=verify_revision_fallback,
                politeness_delay_sec=politeness_delay_sec,
                sleep_fn=sleep_fn,
                network_calls_made=network_calls_made,
            )
            cache_path.write_bytes(raw_bytes)
            artifact_bytes[spec.artifact_id] = raw_bytes
            artifacts_downloaded += 1

    spec_by_id = manifest.artifact_map()
    story_doc_ids: dict[str, str] = {}
    story_files: dict[str, str] = {}
    written_filenames: set[str] = set()

    for story in manifest.stories:
        if story.extract_section_h2 is not None:
            assert story.artifact_id is not None
            raw_spec = spec_by_id[story.artifact_id]
            inner_html = extract_gutenberg_section_html(
                artifact_bytes[story.artifact_id],
                story.extract_section_h2,
                tag_name=story.extract_section_tag,
                encoding=raw_spec.encoding,
            )
        else:
            chapter_parts: list[str] = []
            for aid in story.resolved_artifact_ids:
                raw_spec = spec_by_id[aid]
                chapter_parts.append(
                    extract_wikisource_body_html(
                        artifact_bytes[aid],
                        encoding=raw_spec.encoding,
                    )
                )
            inner_html = "\n".join(chapter_parts)

        story_html = _wrap_story_html(story, inner_html)
        story_path = stories_dir / f"{story.slug}.html"
        story_path.write_text(story_html, encoding="utf-8", newline="\n")
        written_filenames.add(story_path.name)
        story_doc_ids[story.slug] = story.expected_doc_id
        story_files[story.slug] = str(story_path)

    # Remove stale extracted story HTML files from earlier runs.
    for existing in stories_dir.glob("*.html"):
        if existing.name not in written_filenames:
            existing.unlink()

    wikisource_count = sum(1 for spec in manifest.raw_downloads if spec.oldid is not None)
    gutenberg_count = len(manifest.raw_downloads) - wikisource_count
    pair_count = len({story.pair_id for story in manifest.stories})

    return DemoCorpusPrepReport(
        corpus_id=manifest.corpus_id,
        manifest_version=manifest.version,
        raw_dir=str(raw_root),
        stories_dir=str(stories_dir),
        artifacts_total=len(manifest.raw_downloads),
        artifacts_cached=artifacts_cached,
        artifacts_downloaded=artifacts_downloaded,
        raw_download_bytes_total=sum(len(b) for b in artifact_bytes.values()),
        stories_prepared=len(manifest.stories),
        gutenberg_artifact_count=gutenberg_count,
        wikisource_artifact_count=wikisource_count,
        pair_count=pair_count,
        story_doc_ids=story_doc_ids,
        story_files=story_files,
    )


def build_demo_scriptorium_config(
    manifest: CorpusManifest,
    stories_dir: Path,
) -> ScriptoriumConfig:
    """Build a ScriptoriumConfig pointing LocalFileConnector at extracted demo story files."""
    return ScriptoriumConfig(
        project=ProjectMetadata(
            name=f"{manifest.corpus_id}_demo",
            version=manifest.version,
            corpus_id=manifest.corpus_id,
        ),
        hardware_governance=HardwareGovernance(),
        scraping=ScrapingConfig(),
        targets=[
            SourceTarget(
                name=f"{manifest.corpus_id}_stories",
                uri=str(stories_dir),
                type="files",
                lang="auto",
                encoding_hint="utf-8",
            )
        ],
    )
