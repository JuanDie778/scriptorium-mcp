"""Configuration schemas and YAML loader for Scriptorium."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ProjectMetadata(BaseModel):
    """Top-level project and corpus metadata."""

    name: str = Field(..., min_length=1)
    version: str = Field(default="0.1.0", min_length=1)
    corpus_id: str = Field(..., min_length=1)


class HardwareGovernance(BaseModel):
    """Memory and batch-size limits for CPU-only execution."""

    max_ram_gb: float = Field(default=8.0, gt=0)
    gc_threshold_gb: float = Field(default=6.5, gt=0)
    max_concurrent_workers: int = Field(default=2, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1)
    chroma_batch_size: int = Field(default=100, ge=1)


class ScrapingConfig(BaseModel):
    """Polite crawling and HTTP caching parameters."""

    politeness_delay_sec: float = Field(default=1.5, ge=0.0)
    timeout_sec: int = Field(default=30, ge=1)
    retry_attempts: int = Field(default=3, ge=0)
    respect_robots_txt: bool = True
    user_agent: str = Field(
        default="ScriptoriumMCP/0.1 (+https://github.com/JuanDie778/scriptorium-mcp)",
        min_length=1,
    )
    cache_dir: str = "data/cache"
    raw_dir: str = "data/raw"


class SourceTarget(BaseModel):
    """Single ingestion target definition."""

    name: str = Field(..., min_length=1)
    uri: str = Field(..., min_length=1)
    type: Literal["web", "wayback", "files"]
    lang: str = Field(default="auto", min_length=2)
    encoding_hint: str = Field(default="auto", min_length=1)


class ScriptoriumConfig(BaseModel):
    """Root configuration model validated from YAML."""

    project: ProjectMetadata
    hardware_governance: HardwareGovernance = Field(default_factory=HardwareGovernance)
    scraping: ScrapingConfig = Field(default_factory=ScrapingConfig)
    targets: list[SourceTarget] = Field(default_factory=list)


def load_config(path: Path) -> ScriptoriumConfig:
    """Load and validate a Scriptorium YAML configuration file."""
    raw_text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of config file: {path}")
    return ScriptoriumConfig.model_validate(data)
