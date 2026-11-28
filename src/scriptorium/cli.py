"""Command-line interface for Scriptorium."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer

from scriptorium import __version__
from scriptorium.core.config import load_config
from scriptorium.evaluate.retrieval_benchmark import run_demo_benchmark
from scriptorium.index.embedder import DEFAULT_EMBEDDING_MODEL, resolve_embedder
from scriptorium.index.pipeline import run_index
from scriptorium.ingest.pipeline import default_corpus_dir, run_ingest
from scriptorium.mcp.server import run_server
from scriptorium.retrieve.hybrid import HybridRetriever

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
def serve(
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Base directory containing persisted corpora (default: data/corpora).",
        ),
    ] = None,
    embedder_backend: Annotated[
        Literal["sentence-transformers", "hash"] | None,
        typer.Option(
            "--embedder-backend",
            help="Embedding backend ('sentence-transformers' for production, 'hash' for offline).",
        ),
    ] = None,
    embedding_model: Annotated[
        str,
        typer.Option("--embedding-model", help="Embedding model identifier."),
    ] = DEFAULT_EMBEDDING_MODEL,
) -> None:
    """Start the read-only Scriptorium MCP server over stdio."""
    run_server(
        data_dir=data_dir,
        embedder_backend=embedder_backend,
        embedding_model=embedding_model,
    )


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
def index(
    config_path: ConfigArg,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Corpus directory containing manifest.jsonl and normalized/.",
        ),
    ] = None,
    max_chars: Annotated[
        int,
        typer.Option("--max-chars", min=20, help="Maximum Unicode characters per chunk."),
    ] = 1000,
    overlap_chars: Annotated[
        int,
        typer.Option("--overlap-chars", min=0, help="Character overlap between adjacent chunks."),
    ] = 120,
    embedder_backend: Annotated[
        Literal["sentence-transformers", "hash"],
        typer.Option(
            "--embedder-backend",
            help="Embedding backend ('sentence-transformers' for production, 'hash' for offline).",
        ),
    ] = "sentence-transformers",
    embedding_model: Annotated[
        str,
        typer.Option("--embedding-model", help="Embedding model identifier."),
    ] = DEFAULT_EMBEDDING_MODEL,
    anomaly_threshold: Annotated[
        float,
        typer.Option("--anomaly-threshold", min=0.5, max=1.0, help="Gate 5 cosine threshold."),
    ] = 0.99,
    fail_on_anomaly: Annotated[
        bool,
        typer.Option("--fail-on-anomaly", help="Abort if Gate 5 flags cos > threshold collapse."),
    ] = False,
) -> None:
    """Chunk and index normalized documents into ChromaDB & BM25 with Gates 4 & 5."""
    cfg = load_config(config_path)
    embedder = resolve_embedder(backend=embedder_backend, model_name=embedding_model)
    report = run_index(
        cfg,
        corpus_dir=output_dir,
        embedder=embedder,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        anomaly_threshold=anomaly_threshold,
        fail_on_anomaly=fail_on_anomaly,
    )
    typer.echo(
        f"Indexed corpus '{report.corpus_id}' -> {report.corpus_dir} | "
        f"docs={report.docs_indexed} chunks={report.chunks_indexed} "
        f"chroma={report.chroma_vector_count} bm25={report.bm25_chunk_count} "
        f"verified={report.citation_verifiability_rate * 100:.1f}% "
        f"anomalies={report.anomaly_report.anomalous_pair_count} "
        f"peak_rss_mb={report.peak_rss_mb:.2f}"
    )


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query string.")],
    corpus: Annotated[
        str | None,
        typer.Option("--corpus", "-c", help="Indexed corpus ID under --data-dir."),
    ] = None,
    corpus_dir: Annotated[
        Path | None,
        typer.Option("--corpus-dir", help="Explicit corpus directory path (overrides --corpus)."),
    ] = None,
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Base directory containing persisted corpora."),
    ] = Path("data/corpora"),
    k: Annotated[int, typer.Option("--k", "-k", min=1, help="Number of results to return.")] = 8,
    mode: Annotated[
        Literal["hybrid", "dense", "lexical"],
        typer.Option("--mode", "-m", help="Retrieval mode: hybrid, dense, or lexical."),
    ] = "hybrid",
    lang: Annotated[
        str | None,
        typer.Option("--lang", help="Optional ISO language code filter (e.g., 'en', 'ru')."),
    ] = None,
    embedder_backend: Annotated[
        Literal["sentence-transformers", "hash"],
        typer.Option("--embedder-backend", help="Embedding backend for dense/hybrid modes."),
    ] = "sentence-transformers",
    embedding_model: Annotated[
        str,
        typer.Option("--embedding-model", help="Embedding model identifier."),
    ] = DEFAULT_EMBEDDING_MODEL,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON search payload."),
    ] = False,
) -> None:
    """Search an indexed corpus and print deterministically verified evidence chunks."""
    if corpus_dir is not None:
        target_dir = corpus_dir
    elif corpus:
        target_dir = default_corpus_dir(corpus, data_root=data_dir)
    else:
        raise typer.BadParameter("Provide either --corpus or --corpus-dir.")

    embedder = (
        None
        if mode == "lexical"
        else resolve_embedder(backend=embedder_backend, model_name=embedding_model)
    )
    retriever = HybridRetriever(target_dir, embedder=embedder)
    results = retriever.search(query, k=k, mode=mode, lang=lang)

    if json_output:
        payload = {
            "corpus": retriever.corpus_info.id,
            "query": query,
            "mode": mode,
            "lang": lang,
            "results": [r.model_dump(mode="json") for r in results],
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if not results:
        typer.echo(f"No matches found for query '{query}' in corpus '{retriever.corpus_info.id}'.")
        return

    for rank, item in enumerate(results, start=1):
        breadcrumb = " > ".join(item.citation.heading_path) or "(root)"
        preview = item.text.replace("\n", " ")[:140]
        typer.echo(
            f"[{rank}] score={item.score:.4f} lang={item.citation.lang} "
            f"chunk={item.chunk_id} span={item.citation.char_start}:{item.citation.char_end} "
            f"path='{breadcrumb}' | {preview}"
        )


@app.command()
def demo(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", help="Path to public-domain corpus manifest YAML."),
    ] = Path("corpus/manifest.yaml"),
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Base directory for persisted corpus artifacts."),
    ] = Path("data/corpora"),
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", help="Directory for cached downloads and extracted stories."),
    ] = Path("corpus/raw/chekhov_bilingual_v1"),
    golden_set: Annotated[
        Path,
        typer.Option("--golden-set", help="Path to curated evaluation golden set JSONL."),
    ] = Path("eval/golden_set.jsonl"),
    embedder_backend: Annotated[
        Literal["sentence-transformers", "hash"],
        typer.Option(
            "--embedder-backend",
            help="Embedding backend ('sentence-transformers' for production CPU, 'hash' offline).",
        ),
    ] = "sentence-transformers",
    embedding_model: Annotated[
        str,
        typer.Option("--embedding-model", help="Embedding model identifier."),
    ] = DEFAULT_EMBEDDING_MODEL,
    max_chars: Annotated[
        int,
        typer.Option("--max-chars", min=20, help="Maximum Unicode characters per chunk."),
    ] = 1000,
    overlap_chars: Annotated[
        int,
        typer.Option("--overlap-chars", min=0, help="Character overlap between adjacent chunks."),
    ] = 120,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Use cached raw downloads only without network requests."),
    ] = False,
    verify_revision_fallback: Annotated[
        bool,
        typer.Option(
            "--verify-revision-fallback",
            help="Verify immutable MediaWiki oldid revision_sha1 if Parsoid HTML changes.",
        ),
    ] = False,
    clean: Annotated[
        bool,
        typer.Option(
            "--clean",
            help="Remove existing persisted corpus index before rebuilding cleanly.",
        ),
    ] = False,
    output_json: Annotated[
        Path | None,
        typer.Option("--output-json", help="Optional path to persist full JSON benchmark report."),
    ] = None,
    output_markdown: Annotated[
        Path | None,
        typer.Option("--output-markdown", help="Optional path to write Markdown benchmark report."),
    ] = None,
) -> None:
    """Download/verify the public Chekhov bilingual corpus, index on CPU, and run benchmarks."""
    report = run_demo_benchmark(
        manifest_path=manifest,
        data_dir=data_dir,
        raw_dir=raw_dir,
        golden_set_path=golden_set,
        embedder_backend=embedder_backend,
        embedding_model=embedding_model,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        offline=offline,
        verify_revision_fallback=verify_revision_fallback,
        clean=clean,
        output_json=output_json,
        output_markdown=output_markdown,
    )

    ret = report.retrieval
    idx = report.index
    typer.echo(
        f"Demo '{report.ingest.corpus_id}' complete | "
        f"docs={report.ingest.docs_clean} chunks={idx.chunks_indexed} "
        f"verified={ret.corpus_citation_verifiability_rate * 100:.1f}% "
        f"anomalies={idx.anomaly_report.anomalous_pair_count} "
        f"peak_rss_mb={report.overall_peak_rss_mb:.2f}"
    )
    for mode_name in ("lexical", "dense", "hybrid"):
        if mode_name not in ret.modes:
            continue
        ov = ret.modes[mode_name].overall
        typer.echo(
            f"  [{mode_name:7s}] Doc R@5={ov.doc_recall_at_5 * 100:5.1f}% "
            f"R@10={ov.doc_recall_at_10 * 100:5.1f}% MRR@10={ov.doc_mrr_at_10:.4f} | "
            f"Passage R@5={ov.passage_recall_at_5 * 100:5.1f}% "
            f"R@10={ov.passage_recall_at_10 * 100:5.1f}% MRR@10={ov.passage_mrr_at_10:.4f} | "
            f"p50={ov.latency_p50_ms:.2f}ms p90={ov.latency_p90_ms:.2f}ms"
        )
    if output_json is not None:
        typer.echo(f"Saved JSON report: {output_json}")
    if output_markdown is not None:
        typer.echo(f"Saved Markdown report: {output_markdown}")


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
