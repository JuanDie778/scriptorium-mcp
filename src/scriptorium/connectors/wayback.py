"""Wayback Machine connector with id_ raw retrieval and CDX first_seen_archive provenance."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from scriptorium.connectors.base import ConnectorOutcome
from scriptorium.core.config import ScrapingConfig
from scriptorium.core.resource_guard import ResourceGuard
from scriptorium.ingest.encoding import EncodingDecodeError, EncodingNormalizer
from scriptorium.ingest.html_to_md import HTMLToMarkdownNormalizer, normalize_url

_WAYBACK_URL_RE = re.compile(
    r"^https?://web\.archive\.org/web/(\d{4,14})(?:[a-z_]+)?/(https?://.+)$",
    re.IGNORECASE,
)
CDX_ENDPOINT = "https://web.archive.org/cdx/search/cdx"
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def parse_wayback_url(uri: str) -> tuple[str | None, str]:
    """Return (timestamp, original_url) from a Wayback URL, or (None, uri) for a plain URL."""
    match = _WAYBACK_URL_RE.match(uri.strip())
    if not match:
        return None, uri.strip()
    return match.group(1), match.group(2)


def format_wayback_timestamp(timestamp: str) -> str:
    """Convert YYYYMMDDhhmmss (or YYYY) capture timestamp to ISO YYYY-MM-DD (or YYYY)."""
    digits = "".join(ch for ch in timestamp if ch.isdigit())
    if len(digits) >= 8:
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"
    if len(digits) >= 4:
        return digits[:4]
    return digits


def build_wayback_id_url(timestamp: str, original_url: str) -> str:
    """Build a raw-capture Wayback URL using the id_ modifier to prevent UI banner injection."""
    return f"https://web.archive.org/web/{timestamp}id_/{original_url}"


class WaybackConnector:
    """Fetch archived web snapshots via Wayback id_ and tag first_seen_archive dates via CDX."""

    def __init__(
        self,
        scraping: ScrapingConfig,
        *,
        encoding_normalizer: EncodingNormalizer | None = None,
        html_normalizer: HTMLToMarkdownNormalizer | None = None,
        resource_guard: ResourceGuard | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        offline_cache_only: bool = False,
    ) -> None:
        self.scraping = scraping
        self.encoding_normalizer = encoding_normalizer or EncodingNormalizer()
        self.html_normalizer = html_normalizer or HTMLToMarkdownNormalizer()
        self.resource_guard = resource_guard
        self.transport = transport
        self.sleep_fn = sleep_fn
        self.monotonic_fn = monotonic_fn
        self.offline_cache_only = offline_cache_only
        self._cdx_cache_dir = Path(scraping.cache_dir) / "wayback_cdx"
        self._raw_cache_dir = Path(scraping.cache_dir) / "wayback_raw"
        self._last_cdx_ts: float | None = None
        self._min_cdx_delay = max(1.5, scraping.politeness_delay_sec)

    def _throttle_cdx(self) -> None:
        now = self.monotonic_fn()
        if self._last_cdx_ts is not None:
            elapsed = now - self._last_cdx_ts
            if elapsed < self._min_cdx_delay:
                self.sleep_fn(self._min_cdx_delay - elapsed)
        self._last_cdx_ts = self.monotonic_fn()

    def _get_with_retries(self, client: httpx.Client, url: str) -> httpx.Response:
        attempts = self.scraping.retry_attempts + 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            self._throttle_cdx()
            try:
                resp = client.get(url)
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < attempts - 1:
                    self.sleep_fn(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                return resp
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt < attempts - 1:
                    self.sleep_fn(0.5 * (2**attempt))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Failed to fetch Wayback URL: {url}")

    def lookup_first_seen_timestamp(
        self,
        client: httpx.Client,
        original_url: str,
    ) -> str | None:
        """Query Wayback CDX API (cached locally) for earliest 200-OK snapshot timestamp."""
        key = hashlib.sha256(normalize_url(original_url).encode("utf-8")).hexdigest()
        cache_file = self._cdx_cache_dir / f"{key}.json"
        if cache_file.exists():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            if self.offline_cache_only:
                return None
            query_url = (
                f"{CDX_ENDPOINT}?url={quote(original_url, safe='')}"
                "&output=json&filter=statuscode:200&limit=1"
            )
            resp = self._get_with_retries(client, query_url)
            payload = resp.json()
            self._cdx_cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        if isinstance(payload, list) and len(payload) >= 2:
            headers = payload[0]
            first_row = payload[1]
            if isinstance(headers, list) and isinstance(first_row, list):
                if "timestamp" in headers:
                    idx = headers.index("timestamp")
                    if idx < len(first_row):
                        return str(first_row[idx])
                elif len(first_row) >= 2:
                    return str(first_row[1])
        return None

    def _load_or_fetch_snapshot(
        self,
        client: httpx.Client,
        fetch_url: str,
    ) -> tuple[bytes, dict[str, Any]]:
        key = hashlib.sha256(fetch_url.encode("utf-8")).hexdigest()
        bin_path = self._raw_cache_dir / f"{key}.bin"
        meta_path = self._raw_cache_dir / f"{key}.meta.json"
        if bin_path.exists() and meta_path.exists():
            return bin_path.read_bytes(), json.loads(meta_path.read_text(encoding="utf-8"))

        if self.offline_cache_only:
            raise FileNotFoundError(f"Offline cache miss for Wayback snapshot {fetch_url}")

        resp = self._get_with_retries(client, fetch_url)
        meta = {
            "fetch_url": fetch_url,
            "status_code": resp.status_code,
            "content_type": resp.headers.get("content-type", ""),
            "fetched_at": datetime.now(UTC).isoformat(),
        }
        self._raw_cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path.write_bytes(resp.content)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return resp.content, meta

    def ingest_urls(
        self,
        uris: list[str],
        *,
        encoding_hint: str = "auto",
        technical_format: str = "static_web",
    ) -> ConnectorOutcome:
        """Fetch Wayback snapshots cleanly via id_ and preserve first_seen_archive dates."""
        outcome = ConnectorOutcome()
        seen_urls: set[str] = set()
        seen_hashes: set[str] = set()

        client_kwargs: dict[str, Any] = {
            "verify": True,
            "timeout": self.scraping.timeout_sec,
            "headers": {"User-Agent": self.scraping.user_agent},
            "follow_redirects": True,
        }
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        with httpx.Client(**client_kwargs) as client:
            for uri in uris:
                url_ts, original_url = parse_wayback_url(uri)
                norm_orig = normalize_url(original_url)
                if norm_orig in seen_urls:
                    outcome.duplicate_urls += 1
                    continue
                seen_urls.add(norm_orig)

                try:
                    try:
                        cdx_ts = self.lookup_first_seen_timestamp(client, original_url)
                    except httpx.HTTPError:
                        if url_ts is None:
                            raise
                        cdx_ts = None
                    fetch_ts = url_ts or cdx_ts
                    if not fetch_ts:
                        raise ValueError(f"No Wayback snapshot timestamp found for {original_url}")

                    fetch_url = build_wayback_id_url(fetch_ts, original_url)
                    raw_bytes, meta = self._load_or_fetch_snapshot(client, fetch_url)
                    decoded = self.encoding_normalizer.decode_bytes(
                        raw_bytes,
                        encoding_hint=encoding_hint,
                        http_content_type=meta.get("content_type"),
                    )

                    # Archive date bound MUST always be tagged first_seen_archive (never published).
                    first_seen_ts = cdx_ts or fetch_ts
                    date_value = format_wayback_timestamp(first_seen_ts)
                    content_type = str(meta.get("content_type", "")).lower()
                    if "text/plain" in content_type or "text/markdown" in content_type:
                        doc = self.html_normalizer.normalize_text(
                            decoded.text,
                            source_url=fetch_url,
                            encoding_detected=decoded.encoding_detected,
                            raw_bytes_len=len(raw_bytes),
                            technical_format=technical_format,
                            date_value=date_value,
                            date_source="first_seen_archive",
                        )
                    else:
                        doc = self.html_normalizer.normalize_html(
                            decoded.text,
                            source_url=fetch_url,
                            encoding_detected=decoded.encoding_detected,
                            raw_bytes_len=len(raw_bytes),
                            technical_format=technical_format,
                            date_value=date_value,
                            date_source="first_seen_archive",
                        )

                    if doc.content_hash in seen_hashes:
                        outcome.duplicate_hashes += 1
                        continue
                    seen_hashes.add(doc.content_hash)
                    outcome.documents.append(doc)
                except EncodingDecodeError as exc:
                    outcome.quarantined.append({"source_url": uri, "reason": str(exc)})
                except Exception as exc:
                    outcome.errors.append({"source_url": uri, "error": str(exc)})

                if self.resource_guard is not None:
                    self.resource_guard.check_and_enforce(f"wayback:{norm_orig}")

        return outcome
