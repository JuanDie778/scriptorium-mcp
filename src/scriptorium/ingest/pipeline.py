"""End-to-end local-first ingestion pipeline orchestrating connectors and disk persistence."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from scriptorium.connectors.base import ConnectorOutcome
from scriptorium.connectors.files import LocalFileConnector
from scriptorium.connectors.wayback import WaybackConnector
from scriptorium.connectors.web import WebConnector
from scriptorium.core.config import ScriptoriumConfig
from scriptorium.core.resource_guard import ResourceGuard
from scriptorium.ingest.encoding import EncodingNormalizer
from scriptorium.ingest.html_to_md import HTMLToMarkdownNormalizer


class IngestReport(BaseModel):
    """Machine-readable audit report persisted to ingest_report.json."""

    corpus_id: str
    output_dir: str
    docs_raw: int = 0
    docs_clean: int = 0
    docs_stubs: int = 0
    docs_duplicate_url: int = 0
    docs_duplicate_hash: int = 0
    docs_quarantined: int = 0
    docs_skipped_robots: int = 0
    docs_errors: int = 0
    raw_bytes_total: int = 0
    markdown_bytes_total: int = 0
    useful_text_ratio: float = 0.0
    languages: dict[str, int] = Field(default_factory=dict)
    peak_rss_mb: float = 0.0


def default_corpus_dir(corpus_id: str, data_root: Path | None = None) -> Path:
    """Return canonical on-disk corpus root: data/corpora/<corpus_id>."""
    base = data_root if data_root is not None else Path("data") / "corpora"
    return base / corpus_id


def run_ingest(
    config: ScriptoriumConfig,
    *,
    output_dir: Path | None = None,
    min_words: int = 50,
    offline_cache_only: bool = False,
    config_base_dir: Path | None = None,
    transport: httpx.BaseTransport | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> IngestReport:
    """Execute configured targets under ResourceGuard and persist normalized Markdown & manifest."""
    corpus_dir = output_dir if output_dir is not None else default_corpus_dir(
        config.project.corpus_id
    )
    normalized_dir = corpus_dir / "normalized"
    normalized_dir.mkdir(parents=True, exist_ok=True)

    guard = ResourceGuard(config.hardware_governance)
    guard.check_and_enforce("ingest_start")

    enc_normalizer = EncodingNormalizer()
    html_normalizer = HTMLToMarkdownNormalizer(min_words=min_words)

    file_connector = LocalFileConnector(
        encoding_normalizer=enc_normalizer,
        html_normalizer=html_normalizer,
        resource_guard=guard,
    )
    web_connector = WebConnector(
        config.scraping,
        encoding_normalizer=enc_normalizer,
        html_normalizer=html_normalizer,
        resource_guard=guard,
        transport=transport,
        sleep_fn=sleep_fn,
        offline_cache_only=offline_cache_only,
    )
    wayback_connector = WaybackConnector(
        config.scraping,
        encoding_normalizer=enc_normalizer,
        html_normalizer=html_normalizer,
        resource_guard=guard,
        transport=transport,
        sleep_fn=sleep_fn,
        offline_cache_only=offline_cache_only,
    )

    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    written_doc_ids: set[str] = set()
    manifest_records: list[dict[str, object]] = []
    languages: dict[str, int] = {}

    docs_raw = 0
    docs_clean = 0
    docs_stubs = 0
    docs_duplicate_url = 0
    docs_duplicate_hash = 0
    docs_quarantined = 0
    docs_skipped_robots = 0
    docs_errors = 0
    raw_bytes_total = 0
    markdown_bytes_total = 0

    for target in config.targets:
        outcome: ConnectorOutcome
        if target.type == "files":
            candidate_path = Path(target.uri)
            if (
                not candidate_path.is_absolute()
                and not candidate_path.exists()
                and config_base_dir is not None
                and (config_base_dir / target.uri).exists()
            ):
                candidate_path = config_base_dir / target.uri
            outcome = file_connector.ingest_path(
                candidate_path,
                encoding_hint=target.encoding_hint,
            )
        elif target.type == "web":
            outcome = web_connector.ingest_urls(
                [target.uri],
                encoding_hint=target.encoding_hint,
            )
        elif target.type == "wayback":
            outcome = wayback_connector.ingest_urls(
                [target.uri],
                encoding_hint=target.encoding_hint,
            )
        else:  # pragma: no cover - guarded by Pydantic Literal
            raise ValueError(f"Unsupported target type: {target.type}")

        docs_quarantined += len(outcome.quarantined)
        docs_skipped_robots += len(outcome.skipped_robots)
        docs_errors += len(outcome.errors)
        docs_duplicate_url += outcome.duplicate_urls
        docs_duplicate_hash += outcome.duplicate_hashes
        docs_raw += (
            len(outcome.documents)
            + len(outcome.quarantined)
            + outcome.duplicate_urls
            + outcome.duplicate_hashes
        )

        for doc in outcome.documents:
            if doc.normalized_url in seen_urls:
                docs_duplicate_url += 1
                continue
            seen_urls.add(doc.normalized_url)
            raw_bytes_total += doc.raw_bytes_len

            if doc.content_hash in seen_hashes:
                docs_duplicate_hash += 1
                continue
            seen_hashes.add(doc.content_hash)

            if doc.is_stub:
                docs_stubs += 1
                continue

            rel_path = f"normalized/{doc.doc_id}.md"
            md_path = normalized_dir / f"{doc.doc_id}.md"
            with md_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(doc.to_markdown_file())
            written_doc_ids.add(doc.doc_id)

            manifest_records.append(doc.to_manifest_record(relative_file_path=rel_path))
            docs_clean += 1
            markdown_bytes_total += doc.markdown_bytes_len
            languages[doc.lang] = languages.get(doc.lang, 0) + 1

            guard.check_and_enforce(f"persist:{doc.doc_id}")

    # Remove stale normalized files from earlier ingest runs so deleted docs cannot linger on disk.
    for existing_md in normalized_dir.glob("*.md"):
        if existing_md.stem not in written_doc_ids:
            existing_md.unlink()

    manifest_path = corpus_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in manifest_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    guard.check_and_enforce("ingest_complete")

    useful_ratio = round(markdown_bytes_total / raw_bytes_total, 4) if raw_bytes_total > 0 else 0.0
    report = IngestReport(
        corpus_id=config.project.corpus_id,
        output_dir=str(corpus_dir),
        docs_raw=docs_raw,
        docs_clean=docs_clean,
        docs_stubs=docs_stubs,
        docs_duplicate_url=docs_duplicate_url,
        docs_duplicate_hash=docs_duplicate_hash,
        docs_quarantined=docs_quarantined,
        docs_skipped_robots=docs_skipped_robots,
        docs_errors=docs_errors,
        raw_bytes_total=raw_bytes_total,
        markdown_bytes_total=markdown_bytes_total,
        useful_text_ratio=useful_ratio,
        languages=dict(sorted(languages.items())),
        peak_rss_mb=guard.peak_rss_mb,
    )

    report_path = corpus_dir / "ingest_report.json"
    with report_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(report.model_dump_json(indent=2) + "\n")

    return report
