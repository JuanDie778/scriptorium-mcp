"""Reproducible retrieval, citation, ETL resilience, and efficiency benchmarks."""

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
