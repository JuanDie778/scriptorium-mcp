"""Tests for the read-only MCP server tool registration."""

from __future__ import annotations

import asyncio

from scriptorium.mcp.server import create_server


def test_mcp_server_exposes_expected_readonly_tools() -> None:
    server = create_server()
    tools = asyncio.run(server.list_tools())
    tool_names = {tool.name for tool in tools}
    assert tool_names == {"list_corpora", "search", "get_source", "extract_axes"}
