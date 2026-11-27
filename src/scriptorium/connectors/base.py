"""Shared outcome contracts for Scriptorium ingestion connectors."""

from __future__ import annotations

from dataclasses import dataclass, field

from scriptorium.ingest.html_to_md import NormalizedDocument


@dataclass
class ConnectorOutcome:
    """Structured output returned by any ingestion connector."""

    documents: list[NormalizedDocument] = field(default_factory=list)
    quarantined: list[dict[str, str]] = field(default_factory=list)
    skipped_robots: list[str] = field(default_factory=list)
    duplicate_urls: int = 0
    duplicate_hashes: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)
