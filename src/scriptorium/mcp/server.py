"""Read-only MCP server exposing Scriptorium retrieval tools over persisted corpora."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from scriptorium.extract.axes import (
    AxisDefinition,
    extract_axes_evidence,
    parse_axes_yaml_text,
)
from scriptorium.index.embedder import (
    DEFAULT_EMBEDDING_MODEL,
    Embedder,
    EmbeddingModelMismatchError,
    resolve_embedder,
)
from scriptorium.retrieve.hybrid import (
    CorpusNotFoundError,
    HybridRetriever,
    SpanVerificationError,
    discover_persisted_corpora,
    list_persisted_corpora,
)

_SAFE_CORPUS_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _resolve_corpus_dir(data_root: Path, corpus_id: str) -> Path:
    """Resolve a corpus directory safely under data_root, preventing path traversal."""
    if not _SAFE_CORPUS_ID_RE.match(corpus_id):
        raise CorpusNotFoundError(f"Invalid corpus identifier: '{corpus_id}'.")
    root_resolved = data_root.resolve()
    candidate = (root_resolved / corpus_id).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise CorpusNotFoundError(f"Invalid corpus path: '{corpus_id}'.") from exc
    if (candidate / "corpus_info.json").exists():
        return candidate

    # Fallback: match corpus_info.json 'id' when directory name differs from corpus_id.
    for discovered_dir, info in discover_persisted_corpora(root_resolved):
        if info.id == corpus_id:
            return discovered_dir

    raise CorpusNotFoundError(
        f"Indexed corpus '{corpus_id}' not found under '{data_root}'."
    )


def _axis_error_labels(axes: list[str | dict[str, Any]] | str) -> list[str]:
    if isinstance(axes, str):
        return []
    labels: list[str] = []
    for item in axes:
        if isinstance(item, str):
            labels.append(item)
        elif isinstance(item, dict) and item.get("name"):
            labels.append(str(item["name"]))
    return labels


def create_server(
    *,
    data_dir: Path | None = None,
    embedder: Embedder | None = None,
    embedder_backend: Literal["sentence-transformers", "hash"] | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> MCPServer:
    """Create and configure the read-only Scriptorium MCP server."""
    corpora_root = (
        Path(data_dir)
        if data_dir is not None
        else Path(os.environ.get("SCRIPTORIUM_DATA_DIR", "data/corpora"))
    )

    if embedder is not None:
        active_embedder: Embedder = embedder
    else:
        backend_raw = (
            embedder_backend
            or os.environ.get("SCRIPTORIUM_EMBEDDER_BACKEND", "sentence-transformers")
        )
        backend: Literal["sentence-transformers", "hash"] = (
            "hash" if backend_raw == "hash" else "sentence-transformers"
        )
        model = os.environ.get("SCRIPTORIUM_EMBEDDING_MODEL", embedding_model)
        active_embedder = resolve_embedder(backend=backend, model_name=model)

    retriever_cache: dict[str, tuple[int, HybridRetriever]] = {}

    def _get_retriever_for_path(corpus_path: Path) -> HybridRetriever:
        mtime_ns = (corpus_path / "corpus_info.json").stat().st_mtime_ns
        cache_key = str(corpus_path)
        cached = retriever_cache.get(cache_key)
        if cached is None or cached[0] != mtime_ns:
            retriever_cache[cache_key] = (
                mtime_ns,
                HybridRetriever(corpus_path, embedder=active_embedder),
            )
        return retriever_cache[cache_key][1]

    def _get_retriever(corpus_id: str) -> HybridRetriever:
        corpus_path = _resolve_corpus_dir(corpora_root, corpus_id)
        return _get_retriever_for_path(corpus_path)

    mcp = MCPServer("scriptorium")

    @mcp.tool()
    def list_corpora() -> dict[str, Any]:
        """List all indexed corpora, document/chunk counts, languages, and embedding metadata."""
        corpora = list_persisted_corpora(corpora_root)
        if not corpora:
            return {
                "status": "empty",
                "data_dir": str(corpora_root),
                "count": 0,
                "corpora": [],
                "message": (
                    f"No indexed corpora found under '{corpora_root}'. "
                    "Run `scriptorium-mcp ingest` and `scriptorium-mcp index` first."
                ),
            }
        return {
            "status": "ok",
            "data_dir": str(corpora_root),
            "count": len(corpora),
            "corpora": [c.model_dump(mode="json") for c in corpora],
        }

    @mcp.tool()
    def search(
        query: str,
        corpus: str,
        k: int = 8,
        mode: Literal["hybrid", "dense", "lexical"] = "hybrid",
        lang: str | None = None,
    ) -> dict[str, Any]:
        """Search an indexed corpus and return scored chunks with verifiable citations."""
        if not query or not query.strip():
            return {
                "status": "invalid_request",
                "corpus": corpus,
                "query": query,
                "error": "Query string must not be empty.",
                "results": [],
            }
        if k < 1:
            return {
                "status": "invalid_request",
                "corpus": corpus,
                "query": query,
                "error": "Parameter 'k' must be >= 1.",
                "results": [],
            }
        try:
            retriever = _get_retriever(corpus)
            results = retriever.search(query, k=k, mode=mode, lang=lang, verify_spans=True)
            return {
                "status": "ok",
                "corpus": retriever.corpus_info.id,
                "query": query,
                "k": k,
                "mode": mode,
                "lang": lang,
                "count": len(results),
                "results": [r.model_dump(mode="json") for r in results],
            }
        except CorpusNotFoundError as exc:
            return {
                "status": "not_found",
                "corpus": corpus,
                "query": query,
                "error": str(exc),
                "results": [],
            }
        except EmbeddingModelMismatchError as exc:
            return {
                "status": "embedding_mismatch",
                "corpus": corpus,
                "query": query,
                "error": str(exc),
                "results": [],
            }
        except SpanVerificationError as exc:
            return {
                "status": "verification_failed",
                "corpus": corpus,
                "query": query,
                "error": str(exc),
                "results": [],
            }
        except ValueError as exc:
            return {
                "status": "invalid_request",
                "corpus": corpus,
                "query": query,
                "error": str(exc),
                "results": [],
            }

    @mcp.tool()
    def get_source(
        chunk_id: str | None = None,
        doc_id: str | None = None,
        window: int = 200,
        corpus: str | None = None,
    ) -> dict[str, Any]:
        """Fetch an exact verified substring and surrounding context window by chunk or doc ID."""
        if not chunk_id and not doc_id:
            return {
                "status": "invalid_request",
                "error": "Provide at least one of 'chunk_id' or 'doc_id'.",
            }
        if window < 0:
            return {
                "status": "invalid_request",
                "error": "Parameter 'window' must be >= 0.",
            }

        try:
            target_paths: list[Path]
            if corpus:
                target_paths = [_resolve_corpus_dir(corpora_root, corpus)]
            else:
                target_paths = [path for path, _ in discover_persisted_corpora(corpora_root)]

            if not target_paths:
                return {
                    "status": "not_found",
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "error": f"No indexed corpora found under '{corpora_root}'.",
                }

            for corpus_path in target_paths:
                retriever = _get_retriever_for_path(corpus_path)
                found = retriever.get_source(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    window=window,
                )
                if found is not None:
                    return {"status": "ok", **found}

            return {
                "status": "not_found",
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "error": "Requested chunk_id or doc_id was not found in indexed corpora.",
            }
        except CorpusNotFoundError as exc:
            return {
                "status": "not_found",
                "corpus": corpus,
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "error": str(exc),
            }
        except SpanVerificationError as exc:
            return {
                "status": "verification_failed",
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "error": str(exc),
            }

    @mcp.tool()
    def extract_axes(
        corpus: str,
        axes: list[str | dict[str, Any]] | str,
        k: int = 5,
        mode: Literal["hybrid", "dense", "lexical"] = "hybrid",
        lang: str | None = None,
    ) -> dict[str, Any]:
        """Gather structured evidence grouped across user-defined axes (list, dicts, or YAML)."""
        axis_labels = _axis_error_labels(axes)
        if not axes or (isinstance(axes, str) and not axes.strip()):
            return {
                "status": "invalid_request",
                "corpus": corpus,
                "axes": [],
                "evidence_by_axis": {},
                "error": "Provide at least one analytical axis.",
            }
        if k < 1:
            return {
                "status": "invalid_request",
                "corpus": corpus,
                "axes": axis_labels,
                "evidence_by_axis": {label: [] for label in axis_labels},
                "error": "Parameter 'k' must be >= 1.",
            }
        try:
            parsed_input: list[str | dict[str, Any] | AxisDefinition]
            if isinstance(axes, str):
                parsed_input = list(parse_axes_yaml_text(axes))
                if not parsed_input:
                    return {
                        "status": "invalid_request",
                        "corpus": corpus,
                        "axes": [],
                        "evidence_by_axis": {},
                        "error": "Provide at least one analytical axis.",
                    }
                axis_labels = [ax.name for ax in parsed_input if isinstance(ax, AxisDefinition)]
            else:
                parsed_input = list(axes)

            retriever = _get_retriever(corpus)
            extracted = extract_axes_evidence(
                retriever,
                parsed_input,
                k=k,
                mode=mode,
                lang=lang,
            )
            return {"status": "ok", **extracted.model_dump(mode="json")}
        except CorpusNotFoundError as exc:
            return {
                "status": "not_found",
                "corpus": corpus,
                "axes": axis_labels,
                "evidence_by_axis": {label: [] for label in axis_labels},
                "error": str(exc),
            }
        except EmbeddingModelMismatchError as exc:
            return {
                "status": "embedding_mismatch",
                "corpus": corpus,
                "axes": axis_labels,
                "evidence_by_axis": {label: [] for label in axis_labels},
                "error": str(exc),
            }
        except SpanVerificationError as exc:
            return {
                "status": "verification_failed",
                "corpus": corpus,
                "axes": axis_labels,
                "evidence_by_axis": {label: [] for label in axis_labels},
                "error": str(exc),
            }
        except (ValueError, TypeError) as exc:
            return {
                "status": "invalid_request",
                "corpus": corpus,
                "axes": axis_labels,
                "evidence_by_axis": {label: [] for label in axis_labels},
                "error": str(exc),
            }

    return mcp


def run_server(
    *,
    data_dir: Path | None = None,
    embedder_backend: Literal["sentence-transformers", "hash"] | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> None:
    """Run the Scriptorium MCP server over stdio transport."""
    server = create_server(
        data_dir=data_dir,
        embedder_backend=embedder_backend,
        embedding_model=embedding_model,
    )
    server.run(transport="stdio")
