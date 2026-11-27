# Scriptorium (`scriptorium-mcp`)

> **Turn messy, multilingual web archives into citable evidence for your AI agents — local-first, no GPU.**

Scriptorium (`scriptorium-mcp`) is an open-source, retrieval-only Model Context Protocol (MCP) knowledge engine designed for researchers, analysts, and agent builders who need a dedicated, verifiable assistant over a specific historical, literary, or web corpus.

> [!NOTE]
> **Disambiguation:** Scriptorium (`scriptorium-mcp`) is a retrieval-only MCP engine for web and document archives. It is **not affiliated with eScriptorium** (the OCR/HTR platform for handwritten text recognition).

---

## Why Scriptorium?

Most off-the-shelf RAG pipelines assume clean, UTF-8 PDFs and emit free-form answers without proof. Real archival research faces two harder constraints:

1. **Messy, legacy, and multilingual corpora:** Valuable primary sources live across legacy encodings (`windows-1251`, `koi8-r`), inconsistent HTML, downed websites preserved only in the Wayback Machine, and languages the researcher may not read fluently.
2. **Zero-tolerance for fabricated citations:** When analyzing primary sources, an AI agent must return verifiable evidence—not ungrounded summaries.

Scriptorium solves this with **two core pillars**:

- **Resilient Local-First ETL:** Normalizes legacy encodings and web archives into clean Markdown with bounded memory usage on standard CPU hardware (`$0` inference API cost).
- **Deterministic Verifiable Citations:** Every indexed chunk carries `doc_id`, `source_url`, `heading_path`, `lang`, exact `char_start:char_end` offsets, and the document's `sha256` hash (`content_hash`). The engine **never generates prose**—it returns verified evidence payloads for your host agent (Antigravity, Claude Code, Cursor) to synthesize.

---

## Architecture

```mermaid
flowchart LR
    subgraph CLI["CLI (Human-Controlled Ingestion)"]
        W["connectors/web<br/>robots.txt + delay + cache"]
        A["connectors/wayback"]
        F["connectors/files<br/>HTML, TXT, MD, EPUB"]
    end
    W --> N["ingest/encoding<br/>chardet + cp1251/koi8-r heuristics"]
    A --> N
    F --> N
    N --> M["ingest/html_to_md<br/>Markdown + metadata"]
    M --> C["index/chunker<br/>hierarchical + offsets + sha256"]
    C --> V[("ChromaDB<br/>multilingual dense")]
    C --> B[("BM25<br/>lexical")]
    V --> R["retrieve/hybrid<br/>RRF fusion"]
    B --> R
    R --> S["mcp/server<br/>read-only"]
    S --> H["Host Agent<br/>Antigravity, Claude Code, Cursor"]
    R --> E["evaluate/<br/>benchmarks & report"]
```

---

## MCP Interface (Read-Only)

Ingestion runs strictly through the human-controlled CLI to enforce polite crawling (`robots.txt`, rate limits) and hardware governance. The MCP server exposes four read-only tools:

| Tool | Inputs | Purpose |
|---|---|---|
| `list_corpora` | — | List indexed corpora, document/chunk counts, languages, and embedding metadata. |
| `search` | `query, corpus, k=8, mode="hybrid", lang?` | Run hybrid (BM25 + dense RRF), dense, or lexical retrieval returning scored chunks and citation objects. |
| `get_source` | `chunk_id \| doc_id, window=200` | Fetch the exact normalized substring (`±window` characters) plus full citation metadata to verify claims before quoting. |
| `extract_axes` | `corpus, axes, k=5` | Structured retrieval across user-defined conceptual or analytical axes defined in YAML or passed as a list. |

A companion agent skill is included at [`skills/scriptorium/SKILL.md`](skills/scriptorium/SKILL.md).

---

## Planned Evaluation & Benchmarks

> [!IMPORTANT]
> The repository is currently at **Milestone M0 (Scaffold)**. Automated benchmark numbers will be published in `docs/benchmarks.md` as Milestones M1–M4 are completed, using a reproducible public-domain bilingual Chekhov corpus (`chekhov_bilingual_v1`: Wikisource RU + Project Gutenberg EN).

| Benchmark Dimension | Metric | Baseline Comparison | Status |
|---|---|---|---|
| **Retrieval Quality** | `Recall@5`, `Recall@10`, `MRR@10` | BM25-only vs. Dense-only vs. Hybrid (RRF), split monolingual & cross-lingual | Planned (M2 / M4) |
| **Citation Verifiability** | Deterministic exact-span & `sha256` match rate | Target: `100%` verifiable spans | Contract implemented in M0; full corpus check in M2 |
| **ETL Encoding Resilience** | Exact-match recovery rate & Character Error Rate (CER) | Naive UTF-8 replacement vs. raw `chardet` vs. Scriptorium pipeline on synthetic `cp1251`/`koi8-r` fixtures | Planned (M1) |
| **Hardware Efficiency** | Peak RSS RAM, pages/min on CPU, index disk footprint | Local CPU-only, `$0` API cost | Planned (M1 / M4) |

---

## Quickstart

Requires Python `3.11–3.13` and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies (pinned to Python 3.12 via .python-version)
uv sync --dev

# Inspect CLI and validate the sample config
uv run scriptorium-mcp --help
uv run scriptorium-mcp version
uv run scriptorium-mcp validate-config configs/example.yaml

# Run lint and unit tests
uv run ruff check .
uv run pytest -v
```

### Connecting to an MCP Host

Configure your MCP client (Antigravity, Claude Code, Cursor, etc.) to launch the read-only stdio server:

```json
{
  "mcpServers": {
    "scriptorium": {
      "command": "uvx",
      "args": ["scriptorium-mcp", "serve"]
    }
  }
}
```

---

## Roadmap

- [x] **M0 — Scaffold:** Package structure, `Citation` & `Chunk` contracts, config validation, read-only MCP server skeleton, pytest & GitHub Actions CI.
- [ ] **M1 — Resilient Ingestion:** `files`, `web`, and `wayback` connectors, legacy encoding normalizer, HTML-to-Markdown converter, and ETL CER benchmark.
- [ ] **M2 — Indexing & Hybrid Retrieval:** Hierarchical offset-preserving chunker, ChromaDB + `bm25s` indexing, RRF fusion, and 100% citation verifiability check.
- [ ] **M3 — Full MCP Wiring:** End-to-end tool execution backed by persisted corpora + `SKILL.md` host verification.
- [ ] **M4 — Reproducible Evaluation & Demo:** `scriptorium-mcp demo` (Chekhov bilingual corpus), hybrid golden set, and published benchmarks.
- [ ] **M5 — Post-MVP Extensions:** Generic forum (phpBB/SMF) and blog connectors, optional LLM-as-a-Judge faithfulness suite, and published time-saved case study.

See [`docs/DESIGN.md`](docs/DESIGN.md) for the full technical design specification.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
