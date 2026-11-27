"""Read-only MCP server exposing Scriptorium retrieval tools."""

from __future__ import annotations

from typing import Any, Literal

from mcp.server.mcpserver import MCPServer


def create_server() -> MCPServer:
    """Create and configure the read-only Scriptorium MCP server."""
    mcp = MCPServer("scriptorium")

    @mcp.tool()
    def list_corpora() -> dict[str, Any]:
        """List all indexed corpora, document/chunk counts, languages, and metadata."""
        return {
            "status": "not_indexed",
            "corpora": [],
            "message": "No indexed corpora found yet. Run CLI ingestion & indexing (M1-M2).",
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
        return {
            "status": "not_indexed",
            "query": query,
            "corpus": corpus,
            "k": k,
            "mode": mode,
            "lang": lang,
            "results": [],
            "message": "Retrieval backend will be wired in Milestones M2-M3.",
        }

    @mcp.tool()
    def get_source(
        chunk_id: str | None = None,
        doc_id: str | None = None,
        window: int = 200,
    ) -> dict[str, Any]:
        """Fetch an exact verified substring and surrounding context window by chunk or doc ID."""
        if not chunk_id and not doc_id:
            return {
                "status": "invalid_request",
                "error": "Provide at least one of 'chunk_id' or 'doc_id'.",
            }
        return {
            "status": "not_indexed",
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "window": window,
            "message": "Source verification lookup will be wired in Milestones M2-M3.",
        }

    @mcp.tool()
    def extract_axes(
        corpus: str,
        axes: list[str],
        k: int = 5,
    ) -> dict[str, Any]:
        """Gather structured evidence grouped across user-defined analytical axes."""
        return {
            "status": "not_indexed",
            "corpus": corpus,
            "axes": axes,
            "k": k,
            "evidence_by_axis": {axis: [] for axis in axes},
            "message": "Multi-axis extraction will be wired in Milestones M2-M3.",
        }

    return mcp


def run_server() -> None:
    """Run the Scriptorium MCP server over stdio transport."""
    server = create_server()
    server.run(transport="stdio")
