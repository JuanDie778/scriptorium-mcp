"""Command-line interface for Scriptorium."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Annotated

import typer

from scriptorium import __version__
from scriptorium.core.config import load_config
from scriptorium.ingest.pipeline import run_ingest
from scriptorium.mcp.server import run_server

app = typer.Typer(
    name="scriptorium-mcp",
    help="Turn messy, multilingual web archives into citable evidence for your AI agents.",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print the installed scriptorium-mcp version."""
    typer.echo(f"scriptorium-mcp {__version__}")


ConfigArg = Annotated[
    Path,
    typer.Argument(
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to YAML config file.",
    ),
]


@app.command("validate-config")
def validate_config(config_path: ConfigArg) -> None:
    """Validate a Scriptorium YAML configuration file."""
    cfg = load_config(config_path)
    typer.echo(
        f"Valid config: project={cfg.project.name} corpus={cfg.project.corpus_id} "
        f"targets={len(cfg.targets)}"
    )


@app.command()
def serve() -> None:
    """Start the read-only Scriptorium MCP server over stdio."""
    run_server()


@app.command()
def ingest(
    config_path: ConfigArg,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Corpus output directory (default: data/corpora/<corpus_id>).",
        ),
    ] = None,
    min_words: Annotated[
        int,
        typer.Option(
            "--min-words",
            min=0,
            help="Minimum word count threshold; shorter docs are stubs.",
        ),
    ] = 50,
    offline_cache_only: Annotated[
        bool,
        typer.Option(
            "--offline-cache-only",
            help="Read cached web/wayback payloads only without making network requests.",
        ),
    ] = False,
) -> None:
    """Ingest and normalize configured sources into UTF-8 Markdown, manifest, and report."""
    cfg = load_config(config_path)
    report = run_ingest(
        cfg,
        output_dir=output_dir,
        min_words=min_words,
        offline_cache_only=offline_cache_only,
        config_base_dir=config_path.resolve().parent,
    )
    typer.echo(
        f"Ingested corpus '{report.corpus_id}' -> {report.output_dir} | "
        f"clean={report.docs_clean} stubs={report.docs_stubs} "
        f"dup_url={report.docs_duplicate_url} dup_hash={report.docs_duplicate_hash} "
        f"quarantined={report.docs_quarantined} peak_rss_mb={report.peak_rss_mb:.2f}"
    )


@app.command()
def index(config_path: ConfigArg) -> None:
    """Chunk and index normalized documents into ChromaDB & BM25 (available in Milestone M2)."""
    cfg = load_config(config_path)
    typer.echo(
        f"[M2 stub] Indexing for corpus '{cfg.project.corpus_id}' is scheduled for Milestone M2."
    )


@app.command()
def demo() -> None:
    """Download the public Chekhov bilingual corpus and run benchmarks (Milestone M4)."""
    typer.echo(
        "[M4 stub] Reproducible bilingual demo & benchmark runner is scheduled for Milestone M4."
    )


def _configure_windows_utf8_console() -> None:
    if hasattr(sys.stdout, "buffer") and (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "buffer") and (sys.stderr.encoding or "").lower() != "utf-8":
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def main() -> None:
    """CLI entrypoint."""
    _configure_windows_utf8_console()
    app()


if __name__ == "__main__":
    main()
