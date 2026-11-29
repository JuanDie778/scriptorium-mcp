"""Reproducible retrieval, citation, ETL resilience, and efficiency benchmarks."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from scriptorium.evaluate.demo_corpus import (
        ChecksumMismatchError,
        CorpusManifest,
        DemoCorpusPrepReport,
        RawDownloadSpec,
        StorySpec,
        build_demo_scriptorium_config,
        fetch_and_prepare_demo_corpus,
        load_corpus_manifest,
    )
    from scriptorium.evaluate.etl_benchmark import run_etl_benchmark
    from scriptorium.evaluate.retrieval_benchmark import (
        DemoBenchmarkReport,
        DiskFootprintMetrics,
        GoldenQuery,
        ModeEvaluation,
        RetrievalBenchmarkReport,
        SubsetMetrics,
        format_demo_benchmark_markdown,
        load_golden_set,
        run_demo_benchmark,
        run_retrieval_benchmark,
    )
    from scriptorium.evaluate.vector_anomaly import (
        VectorAnomalyPair,
        VectorAnomalyReport,
        check_vector_density_anomalies,
    )

# Lazy PEP 562 re-exports prevent circular imports when scriptorium.index.pipeline
# imports scriptorium.evaluate.vector_anomaly before retrieval_benchmark is loaded.
_EXPORTS: dict[str, str] = {
    "ChecksumMismatchError": "scriptorium.evaluate.demo_corpus",
    "CorpusManifest": "scriptorium.evaluate.demo_corpus",
    "DemoCorpusPrepReport": "scriptorium.evaluate.demo_corpus",
    "RawDownloadSpec": "scriptorium.evaluate.demo_corpus",
    "StorySpec": "scriptorium.evaluate.demo_corpus",
    "build_demo_scriptorium_config": "scriptorium.evaluate.demo_corpus",
    "fetch_and_prepare_demo_corpus": "scriptorium.evaluate.demo_corpus",
    "load_corpus_manifest": "scriptorium.evaluate.demo_corpus",
    "run_etl_benchmark": "scriptorium.evaluate.etl_benchmark",
    "DemoBenchmarkReport": "scriptorium.evaluate.retrieval_benchmark",
    "DiskFootprintMetrics": "scriptorium.evaluate.retrieval_benchmark",
    "GoldenQuery": "scriptorium.evaluate.retrieval_benchmark",
    "ModeEvaluation": "scriptorium.evaluate.retrieval_benchmark",
    "RetrievalBenchmarkReport": "scriptorium.evaluate.retrieval_benchmark",
    "SubsetMetrics": "scriptorium.evaluate.retrieval_benchmark",
    "format_demo_benchmark_markdown": "scriptorium.evaluate.retrieval_benchmark",
    "load_golden_set": "scriptorium.evaluate.retrieval_benchmark",
    "run_demo_benchmark": "scriptorium.evaluate.retrieval_benchmark",
    "run_retrieval_benchmark": "scriptorium.evaluate.retrieval_benchmark",
    "VectorAnomalyPair": "scriptorium.evaluate.vector_anomaly",
    "VectorAnomalyReport": "scriptorium.evaluate.vector_anomaly",
    "check_vector_density_anomalies": "scriptorium.evaluate.vector_anomaly",
}

__all__ = [
    "ChecksumMismatchError",
    "CorpusManifest",
    "DemoBenchmarkReport",
    "DemoCorpusPrepReport",
    "DiskFootprintMetrics",
    "GoldenQuery",
    "ModeEvaluation",
    "RawDownloadSpec",
    "RetrievalBenchmarkReport",
    "StorySpec",
    "SubsetMetrics",
    "VectorAnomalyPair",
    "VectorAnomalyReport",
    "build_demo_scriptorium_config",
    "check_vector_density_anomalies",
    "fetch_and_prepare_demo_corpus",
    "format_demo_benchmark_markdown",
    "load_corpus_manifest",
    "load_golden_set",
    "run_demo_benchmark",
    "run_etl_benchmark",
    "run_retrieval_benchmark",
]


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
