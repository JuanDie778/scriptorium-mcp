"""Unit tests for Scriptorium YAML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from scriptorium.core.config import ScriptoriumConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_example_config() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "example.yaml")
    assert cfg.project.corpus_id == "chekhov_bilingual_v1"
    assert cfg.scraping.respect_robots_txt is True
    assert [t.type for t in cfg.targets] == ["files", "web", "wayback"]


def test_invalid_source_type_rejected() -> None:
    with pytest.raises(ValidationError):
        ScriptoriumConfig.model_validate(
            {
                "project": {"name": "demo", "corpus_id": "demo_v1"},
                "targets": [{"name": "bad", "uri": "https://example.org", "type": "ftp"}],
            }
        )
