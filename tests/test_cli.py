"""CLI smoke tests using Typer's CliRunner."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from scriptorium import __version__
from scriptorium.cli import app

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "validate-config" in result.stdout
    assert "serve" in result.stdout


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert f"scriptorium-mcp {__version__}" in result.stdout


def test_cli_validate_config() -> None:
    example = REPO_ROOT / "configs" / "example.yaml"
    result = runner.invoke(app, ["validate-config", str(example)])
    assert result.exit_code == 0
    assert "chekhov_bilingual_v1" in result.stdout
