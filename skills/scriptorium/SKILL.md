---
name: scriptorium
description: Query local, citable multilingual archives via the read-only Scriptorium MCP server (`scriptorium-mcp`). Use when researching an indexed corpus, retrieving primary-source quotes, verifying exact spans, or running multi-axis evidence extraction.
---

# Scriptorium Evidence Retrieval Skill

Scriptorium (`scriptorium-mcp`) is a **retrieval-only** knowledge engine. It never fabricates prose or alters indexed files; your role as the host agent is to query evidence, verify exact source spans, and synthesize cited answers.

## Available Read-Only Tools

1. `list_corpora()` — Discover indexed corpus IDs, document/chunk counts, and languages before running queries.
2. `search(query, corpus, k=8, mode="hybrid", lang=None)` — Retrieve ranked chunks (`hybrid`, `dense`, or `lexical`) along with full `citation` metadata.
3. `get_source(chunk_id=None, doc_id=None, window=200)` — Inspect the exact substring and surrounding context window inside the normalized document.
4. `extract_axes(corpus, axes, k=5)` — Gather structured evidence across multiple user-defined analytical axes.

## Mandatory Grounding Rules

1. **Discover first:** Call `list_corpora()` if you do not yet know the exact `corpus` identifier.
2. **Verify before quoting:** Before making a factual claim about a passage, call `get_source(chunk_id=...)` to inspect the surrounding context and confirm the snippet is not taken out of context.
3. **Always cite provenance:** Every non-trivial claim derived from a corpus MUST include the returned `source_url` (or `doc_id`), `heading_path`, and character span (`char_start:char_end`).
4. **Never extrapolate beyond evidence:** If `search` returns insufficient or low-relevance chunks, state explicitly what was searched and what gaps remain instead of filling gaps from parametric memory.
5. **Cross-script discovery on parallel corpora:** When querying in one language (e.g., English) for primary sources written in another script (e.g., Russian) inside a bilingual corpus, pass `lang="<target>"` (e.g., `lang="ru"`) to `search`, or use `mode="dense"` for unfiltered cross-script discovery so same-script BM25 matches do not outrank foreign-language originals under RRF.
