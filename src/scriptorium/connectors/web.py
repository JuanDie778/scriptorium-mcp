"""Polite HTTP web connector with robots.txt, rate limiting, retries, and raw byte cache."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from scriptorium.connectors.base import ConnectorOutcome
from scriptorium.core.config import ScrapingConfig
from scriptorium.core.resource_guard import ResourceGuard
from scriptorium.ingest.encoding import EncodingDecodeError, EncodingNormalizer
from scriptorium.ingest.html_to_md import HTMLToMarkdownNormalizer, normalize_url

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class WebConnector:
    """Fetch web pages politely with TLS verification, robots.txt, raw caching, and Gate 1."""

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
        self._cache_dir = Path(scraping.cache_dir) / "web"
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self._last_request_by_host: dict[str, float] = {}

    def _cache_paths(self, normalized_url: str) -> tuple[Path, Path]:
        key = hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()
        return self._cache_dir / f"{key}.bin", self._cache_dir / f"{key}.meta.json"

    def _enforce_politeness(self, host: str) -> None:
        delay = self.scraping.politeness_delay_sec
        if delay <= 0:
            return
        now = self.monotonic_fn()
        last = self._last_request_by_host.get(host)
        if last is not None:
            elapsed = now - last
            if elapsed < delay:
                self.sleep_fn(delay - elapsed)
        self._last_request_by_host[host] = self.monotonic_fn()

    def _is_allowed_by_robots(self, client: httpx.Client, url: str) -> bool:
        if not self.scraping.respect_robots_txt:
            return True
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots_cache:
            robots_url = f"{origin}/robots.txt"
            rp: RobotFileParser | None = None
            try:
                resp = client.get(robots_url)
                if resp.status_code == 200:
                    rp = RobotFileParser()
                    rp.set_url(robots_url)
                    rp.parse(resp.text.splitlines())
            except httpx.HTTPError:
                rp = None
            self._robots_cache[origin] = rp

        parser = self._robots_cache[origin]
        if parser is None:
            return True
        return parser.can_fetch(self.scraping.user_agent, url)

    def _fetch_with_retries(
        self,
        client: httpx.Client,
        url: str,
    ) -> httpx.Response:
        host = (urlsplit(url).hostname or "").lower()
        attempts = self.scraping.retry_attempts + 1
        last_exc: Exception | None = None

        for attempt in range(attempts):
            self._enforce_politeness(host)
            try:
                response = client.get(url)
                if response.status_code in RETRYABLE_STATUS_CODES and attempt < attempts - 1:
                    self.sleep_fn(0.5 * (2**attempt))
                    continue
                response.raise_for_status()
                return response
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt < attempts - 1:
                    self.sleep_fn(0.5 * (2**attempt))
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Failed to fetch {url}")

    def _load_or_fetch(
        self,
        client: httpx.Client,
        url: str,
        normalized_url: str,
    ) -> tuple[bytes, dict[str, Any]]:
        bin_path, meta_path = self._cache_paths(normalized_url)
        if bin_path.exists() and meta_path.exists():
            raw_bytes = bin_path.read_bytes()
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return raw_bytes, meta

        if self.offline_cache_only:
            raise FileNotFoundError(
                f"Offline cache miss for {normalized_url} (expected {bin_path})"
            )

        response = self._fetch_with_retries(client, url)
        raw_bytes = response.content
        meta = {
            "source_url": url,
            "final_url": str(response.url),
            "status_code": response.status_code,
            "content_type": response.headers.get("content-type", ""),
            "fetched_at": datetime.now(UTC).isoformat(),
        }
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path.write_bytes(raw_bytes)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return raw_bytes, meta

    def ingest_urls(
        self,
        urls: list[str],
        *,
        encoding_hint: str = "auto",
        technical_format: str = "static_web",
    ) -> ConnectorOutcome:
        """Fetch, cache, strictly decode, deduplicate, and normalize a batch of web URLs."""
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
            for url in urls:
                norm_url = normalize_url(url)
                if norm_url in seen_urls:
                    outcome.duplicate_urls += 1
                    continue
                seen_urls.add(norm_url)

                bin_path, meta_path = self._cache_paths(norm_url)
                is_cached = bin_path.exists() and meta_path.exists()
                if not is_cached and not self.offline_cache_only:
                    if not self._is_allowed_by_robots(client, url):
                        outcome.skipped_robots.append(url)
                        continue

                try:
                    raw_bytes, meta = self._load_or_fetch(client, url, norm_url)
                    decoded = self.encoding_normalizer.decode_bytes(
                        raw_bytes,
                        encoding_hint=encoding_hint,
                        http_content_type=meta.get("content_type"),
                    )
                    content_type = str(meta.get("content_type", "")).lower()
                    if "text/plain" in content_type or "text/markdown" in content_type:
                        doc = self.html_normalizer.normalize_text(
                            decoded.text,
                            source_url=url,
                            encoding_detected=decoded.encoding_detected,
                            raw_bytes_len=len(raw_bytes),
                            technical_format=technical_format,
                        )
                    else:
                        doc = self.html_normalizer.normalize_html(
                            decoded.text,
                            source_url=url,
                            encoding_detected=decoded.encoding_detected,
                            raw_bytes_len=len(raw_bytes),
                            technical_format=technical_format,
                        )

                    if doc.content_hash in seen_hashes:
                        outcome.duplicate_hashes += 1
                        continue
                    seen_hashes.add(doc.content_hash)
                    outcome.documents.append(doc)
                except EncodingDecodeError as exc:
                    outcome.quarantined.append({"source_url": url, "reason": str(exc)})
                except Exception as exc:
                    outcome.errors.append({"source_url": url, "error": str(exc)})

                if self.resource_guard is not None:
                    self.resource_guard.check_and_enforce(f"web:{norm_url}")

        return outcome
