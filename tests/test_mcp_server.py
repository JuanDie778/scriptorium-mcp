"""Tests for the read-only MCP server tool registration and end-to-end execution."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import TextContent

from scriptorium.core.config import ScriptoriumConfig
from scriptorium.index.embedder import DeterministicHashEmbedder
from scriptorium.index.pipeline import run_index
from scriptorium.ingest.pipeline import run_ingest
from scriptorium.mcp.server import create_server

EN_TEXT = """# The Lady with the Dog

## Chapter I — Yalta

It was said that a new person had appeared on the sea-front: a lady with a little dog.
Dmitri Dmitritch Gurov had been a fortnight at Yalta and watched the white Pomeranian dog
walking on the sea-front near Verney's pavilion.

## Chapter II — Protocol Note

This edition documents the MCP retrieval engine and CDX snapshot provenance without
ever generating ungrounded prose.
"""

RU_TEXT = """# Палата номер шесть

## Глава I

В больничном дворе стоит небольшой флигель, окруженный репейником и крапивой.
Доктор Андрей Ефимыч Рагин беседовал с Иваном Дмитричем Громовым о стоицизме и
архивных каталогах ЭВМ.
"""


def _parse_tool_result(result: Any) -> dict[str, Any]:
    if getattr(result, "structuredContent", None) is not None:
        return dict(result.structuredContent)
    for item in result.content:
        if isinstance(item, TextContent):
            return dict(json.loads(item.text))
    raise AssertionError(f"Unexpected MCP CallToolResult payload: {result}")


def _create_persisted_corpus(data_root: Path, corpus_id: str = "chekhov_test_v1") -> Path:
    raw_dir = data_root.parent / f"inputs_{corpus_id}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "lady.md").write_text(EN_TEXT, encoding="utf-8", newline="\n")
    (raw_dir / "ward6.md").write_text(RU_TEXT, encoding="utf-8", newline="\n")

    cfg = ScriptoriumConfig.model_validate(
        {
            "project": {"name": "mcp-e2e", "version": "0.1.0", "corpus_id": corpus_id},
            "targets": [{"name": "local", "uri": str(raw_dir), "type": "files"}],
        }
    )
    corpus_dir = data_root / corpus_id
    run_ingest(cfg, output_dir=corpus_dir, min_words=10)
    run_index(
        cfg,
        corpus_dir=corpus_dir,
        embedder=DeterministicHashEmbedder(),
        max_chars=400,
        overlap_chars=40,
    )
    return corpus_dir


def test_mcp_server_exposes_expected_readonly_tools() -> None:
    server = create_server()
    tools = asyncio.run(server.list_tools())
    tool_names = {tool.name for tool in tools}
    assert tool_names == {"list_corpora", "search", "get_source", "extract_axes"}


def test_mcp_tools_end_to_end_in_process_and_error_guards(tmp_path: Path) -> None:
    data_root = tmp_path / "corpora"

    # Empty data directory -> clean empty response
    empty_server = create_server(data_dir=data_root, embedder=DeterministicHashEmbedder())
    empty_res = _parse_tool_result(asyncio.run(empty_server.call_tool("list_corpora", {})))
    assert empty_res["status"] == "empty"
    assert empty_res["corpora"] == []

    # Build a real persisted corpus on disk
    corpus_dir = _create_persisted_corpus(data_root, corpus_id="chekhov_test_v1")
    server = create_server(data_dir=data_root, embedder=DeterministicHashEmbedder())

    # 1. list_corpora
    listed = _parse_tool_result(asyncio.run(server.call_tool("list_corpora", {})))
    assert listed["status"] == "ok"
    assert listed["count"] == 1
    assert listed["corpora"][0]["id"] == "chekhov_test_v1"
    assert listed["corpora"][0]["docs"] == 2
    assert listed["corpora"][0]["languages"] == ["en", "ru"]
    assert listed["corpora"][0]["embedding_dimensions"] == 384

    # 2. search (hybrid + lang filter)
    searched = _parse_tool_result(
        asyncio.run(
            server.call_tool(
                "search",
                {
                    "query": "Yalta white Pomeranian dog",
                    "corpus": "chekhov_test_v1",
                    "k": 3,
                    "mode": "hybrid",
                    "lang": "en",
                },
            )
        )
    )
    assert searched["status"] == "ok"
    assert searched["count"] >= 1
    top = searched["results"][0]
    assert top["citation"]["lang"] == "en"
    assert "Pomeranian" in top["text"]

    # 3. get_source by chunk_id WITHOUT passing corpus (matches SKILL.md contract)
    src = _parse_tool_result(
        asyncio.run(
            server.call_tool(
                "get_source",
                {"chunk_id": top["chunk_id"], "window": 80},
            )
        )
    )
    assert src["status"] == "ok"
    assert src["verified"] is True
    assert src["matched_text"] == top["text"]
    assert top["text"] in src["context_text"]

    # get_source by doc_id
    src_doc = _parse_tool_result(
        asyncio.run(
            server.call_tool(
                "get_source",
                {"doc_id": top["citation"]["doc_id"], "window": 100},
            )
        )
    )
    assert src_doc["status"] == "ok"
    assert src_doc["verified"] is True

    # get_source invalid_request when neither chunk_id nor doc_id supplied
    bad_src = _parse_tool_result(asyncio.run(server.call_tool("get_source", {})))
    assert bad_src["status"] == "invalid_request"

    # 4. extract_axes
    axes_res = _parse_tool_result(
        asyncio.run(
            server.call_tool(
                "extract_axes",
                {
                    "corpus": "chekhov_test_v1",
                    "axes": ["MCP CDX retrieval", "больничный флигель ЭВМ"],
                    "k": 3,
                },
            )
        )
    )
    assert axes_res["status"] == "ok"
    assert axes_res["summary"]["axes_with_evidence"] == 2
    assert len(axes_res["evidence_by_axis"]["MCP CDX retrieval"]) >= 1
    assert "MCP" in axes_res["evidence_by_axis"]["MCP CDX retrieval"][0]["acronym_matches"]

    # Blank axis string returns structured invalid_request
    blank_axis = _parse_tool_result(
        asyncio.run(
            server.call_tool("extract_axes", {"corpus": "chekhov_test_v1", "axes": ["   "]})
        )
    )
    assert blank_axis["status"] == "invalid_request"

    # 5. Path traversal and unknown corpus guards
    traversal = _parse_tool_result(
        asyncio.run(server.call_tool("search", {"query": "test", "corpus": "../secret"}))
    )
    assert traversal["status"] == "not_found"

    missing = _parse_tool_result(
        asyncio.run(server.call_tool("search", {"query": "test", "corpus": "nonexistent"}))
    )
    assert missing["status"] == "not_found"

    # 6. Gate 4 hard embedding mismatch guard surfaced cleanly via MCP
    wrong_emb_server = create_server(
        data_dir=data_root,
        embedder=DeterministicHashEmbedder(model_name="wrong/model", dimensions=384),
    )
    mismatch = _parse_tool_result(
        asyncio.run(
            wrong_emb_server.call_tool(
                "search",
                {"query": "Yalta", "corpus": "chekhov_test_v1", "mode": "hybrid"},
            )
        )
    )
    assert mismatch["status"] == "embedding_mismatch"

    # 7. Disk tampering triggers verification_failed immediately on the SAME live MCP server!
    md_file = corpus_dir / "normalized" / f"{top['citation']['doc_id']}.md"
    md_file.write_text(
        md_file.read_text(encoding="utf-8") + "\nTAMPERED_BYTE",
        encoding="utf-8",
        newline="\n",
    )
    tampered_same_server = _parse_tool_result(
        asyncio.run(
            server.call_tool(
                "get_source",
                {"chunk_id": top["chunk_id"]},
            )
        )
    )
    assert tampered_same_server["status"] == "verification_failed"

    tampered_search_same_server = _parse_tool_result(
        asyncio.run(
            server.call_tool(
                "search",
                {"query": "Yalta white Pomeranian dog", "corpus": "chekhov_test_v1", "lang": "en"},
            )
        )
    )
    assert tampered_search_same_server["status"] == "verification_failed"


def test_mcp_structured_and_yaml_axes_plus_multi_corpus_and_custom_dir_resolution(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "corpora"
    _create_persisted_corpus(data_root, corpus_id="corpus_alpha")

    # Second corpus placed in a folder whose name differs from corpus_info.id!
    raw_dir = tmp_path / "inputs_custom"
    raw_dir.mkdir()
    (raw_dir / "lady.md").write_text(EN_TEXT, encoding="utf-8", newline="\n")
    custom_cfg = ScriptoriumConfig.model_validate(
        {
            "project": {"name": "custom", "version": "0.1.0", "corpus_id": "logical_beta_v1"},
            "targets": [{"name": "local", "uri": str(raw_dir), "type": "files"}],
        }
    )
    custom_dir = data_root / "custom_folder_beta"
    run_ingest(custom_cfg, output_dir=custom_dir, min_words=10)
    run_index(custom_cfg, corpus_dir=custom_dir, embedder=DeterministicHashEmbedder())

    # Sibling malformed corpus_info.json must NOT crash list_corpora or get_source.
    broken_dir = data_root / "broken_dir"
    broken_dir.mkdir()
    (broken_dir / "corpus_info.json").write_text("{corrupt json", encoding="utf-8")

    server = create_server(data_dir=data_root, embedder=DeterministicHashEmbedder())

    listed = _parse_tool_result(asyncio.run(server.call_tool("list_corpora", {})))
    assert listed["status"] == "ok"
    assert {c["id"] for c in listed["corpora"]} == {"corpus_alpha", "logical_beta_v1"}

    # Search and get_source resolve logical_beta_v1 cleanly despite custom folder name.
    found = _parse_tool_result(
        asyncio.run(
            server.call_tool(
                "search",
                {"query": "Pomeranian dog", "corpus": "logical_beta_v1", "mode": "hybrid"},
            )
        )
    )
    assert found["status"] == "ok"
    assert found["count"] >= 1
    beta_chunk_id = found["results"][0]["chunk_id"]

    src = _parse_tool_result(
        asyncio.run(server.call_tool("get_source", {"chunk_id": beta_chunk_id}))
    )
    assert src["status"] == "ok"
    assert src["corpus"] == "logical_beta_v1"

    # Structured dict axes via MCP
    dict_axes = _parse_tool_result(
        asyncio.run(
            server.call_tool(
                "extract_axes",
                {
                    "corpus": "corpus_alpha",
                    "axes": [
                        {
                            "name": "protocol_axis",
                            "queries": ["MCP retrieval engine", "CDX snapshot provenance"],
                            "acronyms": ["MCP", "CDX"],
                            "lang": "en",
                        }
                    ],
                    "k": 2,
                },
            )
        )
    )
    assert dict_axes["status"] == "ok"
    assert dict_axes["summary"]["axes_with_evidence"] == 1
    assert "MCP" in dict_axes["evidence_by_axis"]["protocol_axis"][0]["acronym_matches"]

    # Inline YAML axes string via MCP
    yaml_axes = _parse_tool_result(
        asyncio.run(
            server.call_tool(
                "extract_axes",
                {
                    "corpus": "corpus_alpha",
                    "axes": "seafront:\n  - Yalta Pomeranian dog\nward:\n  - больничный флигель\n",
                    "k": 2,
                },
            )
        )
    )
    assert yaml_axes["status"] == "ok"
    assert yaml_axes["summary"]["axes_with_evidence"] == 2


def test_mcp_cli_serve_real_stdio_e2e(tmp_path: Path) -> None:
    """Launch `scriptorium.cli serve` over real stdio and verify all 4 tools via MCP Client."""
    data_root = tmp_path / "corpora"
    _create_persisted_corpus(data_root, corpus_id="stdio_e2e_v1")

    async def _run_stdio_session() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "scriptorium.cli",
                "serve",
                "--data-dir",
                str(data_root),
                "--embedder-backend",
                "hash",
            ],
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                tools_resp = await session.list_tools()
                names = {t.name for t in tools_resp.tools}
                assert names == {"list_corpora", "search", "get_source", "extract_axes"}

                listed = _parse_tool_result(await session.call_tool("list_corpora", {}))
                assert listed["status"] == "ok"
                assert listed["corpora"][0]["id"] == "stdio_e2e_v1"

                searched = _parse_tool_result(
                    await session.call_tool(
                        "search",
                        {
                            "query": "больничный флигель стоицизме",
                            "corpus": "stdio_e2e_v1",
                            "k": 2,
                            "mode": "hybrid",
                            "lang": "ru",
                        },
                    )
                )
                assert searched["status"] == "ok"
                assert searched["count"] >= 1
                chunk_id = searched["results"][0]["chunk_id"]

                verified = _parse_tool_result(
                    await session.call_tool("get_source", {"chunk_id": chunk_id, "window": 60})
                )
                assert verified["status"] == "ok"
                assert verified["verified"] is True

                axes = _parse_tool_result(
                    await session.call_tool(
                        "extract_axes",
                        {
                            "corpus": "stdio_e2e_v1",
                            "axes": ["Yalta sea-front", "MCP retrieval"],
                            "k": 2,
                        },
                    )
                )
                assert axes["status"] == "ok"
                assert axes["summary"]["axes_with_evidence"] == 2

    asyncio.run(_run_stdio_session())
