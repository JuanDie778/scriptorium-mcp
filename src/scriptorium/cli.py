"""Command-line interface for Scriptorium."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Annotated

import typer

from scriptorium import __version__
from scriptorium.core.config import load_config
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
def ingest(config_path: ConfigArg) -> None:
    """Ingest and normalize configured sources (available in Milestone M1)."""
    cfg = load_config(config_path)
    typer.echo(
        f"[M1 stub] Ingestion for corpus '{cfg.project.corpus_id}' "
        f"({len(cfg.targets)} targets) is scheduled for Milestone M1."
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
