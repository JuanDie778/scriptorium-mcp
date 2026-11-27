# Scriptorium (`scriptorium-mcp`) — Technical Design Specification

> **Status:** Active design specification (v0.1.0 / M0) · **License:** Apache-2.0

---

## 1. Identity

| Attribute | Value |
|---|---|
| **Brand** | Scriptorium |
| **Package / Repository / CLI** | `scriptorium-mcp` (`uvx scriptorium-mcp serve`) |
| **Tagline** | *Turn messy, multilingual web archives into citable evidence for your AI agents — local-first, no GPU.* |
| **License** | Apache-2.0 |

> **Disambiguation:** Scriptorium (`scriptorium-mcp`) is a retrieval-only MCP engine for web and document archives and is not affiliated with **eScriptorium** (OCR/HTR platform).

---

## 2. Problem Statement & Non-Goals

### Target Audience
Researchers, analysts, and AI agent builders who want a dedicated, verifiable knowledge assistant grounded in a specific corpus (an author's complete works, technical archives, historical websites, or public forums).

### Problem
High-value archival knowledge frequently lives in messy, heterogeneous web sources: legacy character encodings (`windows-1251`, `koi8-r`), legacy HTML markup, vanished sites recoverable only via the Wayback Machine, and languages outside the researcher's native fluency. Generic RAG pipelines assume clean UTF-8 PDFs and synthesize answers without machine-verifiable provenance.

### Two Core Pillars
1. **Resilient Ingestion:** Convert noisy, multi-encoding archives into normalized UTF-8 Markdown with deterministic character offsets on standard CPU hardware (`$0` API cost).
2. **Deterministic Traceability:** Return evidence objects (`text` + `source_url` + `heading_path` + `char_start:char_end` + `content_hash`) that can be verified programmatically against the normalized source document.

### Non-Goals
- **No built-in text generation:** The engine retrieves and ranks evidence only; the host agent's LLM (Antigravity, Claude Code, Cursor, etc.) synthesizes the final response.
- **Domain-agnostic scope:** The core engine ships no hard-coded analytical frameworks or ideological taxonomies; structured multi-query retrieval (`extract_axes`) accepts arbitrary user-defined axes.
- **Human-gated ingestion:** Web crawling and indexing run exclusively via the CLI so rate limiting, `robots.txt` compliance, and RAM budgets stay under explicit operator control.

---

## 3. Evaluation Metrics & Baselines

### 3.1 Reproducible Benchmark Suite (Targets for M1–M4)

| Metric | What It Measures | Baselines | Methodology |
|---|---|---|---|
| **Recall@5, Recall@10, MRR@10** | Retrieval relevance | BM25-only vs. Dense-only vs. Hybrid (RRF) | Evaluated on a versioned golden set split into *monolingual* and *cross-lingual* (EN query → RU source) subsets |
| **Citation Verifiability** | Zero fabricated spans | Target: `100%` | Deterministic invariant: `sha256(doc) == citation.content_hash` and `doc[char_start:char_end] == chunk.text` |
| **ETL Encoding Resilience** | Legacy encoding recovery | Naive `decode('utf-8', errors='replace')` vs. raw `chardet` vs. Scriptorium normalizer | Exact document match rate and Character Error Rate (CER) on synthetic `cp1251`/`koi8-r` fixtures with intentionally mismatched `<meta charset>` headers |
| **Hardware Efficiency** | CPU-only feasibility | — | Peak RSS RAM, throughput (pages/min), index footprint on disk, and `$0` inference API cost |

### 3.2 Complementary Evaluations (Out-of-Band)
- **Host Agent Faithfulness (optional):** Evaluates how faithfully a host LLM adheres to retrieved chunks using an external judge model. Tracked separately because it measures host-model behavior rather than retrieval mechanics.
- **Time-Saved Case Study:** Qualitative/quantitative comparison of manual archival search vs. Scriptorium-assisted synthesis following a published protocol (`docs/case_study_protocol.md`).

---

## 4. Public Demo Corpus & Ground Truth Strategy

To keep the benchmark 100% public, legal, and reproducible, the reference corpus (`chekhov_bilingual_v1`) pairs:
- Original Russian short stories by Anton Chekhov from **Wikisource** (public domain).
- English translations by Constance Garnett from **Project Gutenberg** (public domain; boilerplate headers/footers stripped during normalization).

Key benchmark properties:
1. **No raw copyright redistribution needed:** `corpus/manifest.yaml` stores source URLs and pinned `sha256` checksums; `scriptorium-mcp demo` fetches and verifies sources reproducibly.
2. **Exact ETL Ground Truth:** Clean UTF-8 originals are re-encoded into `windows-1251` and `koi8-r` with deliberately mislabeled HTML `<meta charset>` headers, giving pixel-exact ground truth for mojibake and CER evaluation.
3. **Free Cross-Lingual Alignment:** Parallel EN ↔ RU story pairs provide pre-aligned relevance pairs for cross-lingual retrieval evaluation (`Recall@k` / `MRR@10`), complemented by a manually curated hybrid golden set (`eval/golden_set.jsonl`).

---

## 5. System Architecture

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

### 5.1 Citation Contract
Every indexed chunk stores a `Citation` payload:
- `doc_id`: canonical document identifier
- `source_url`: original URL or file URI
- `title`: normalized document title
- `heading_path`: hierarchical Markdown breadcrumb (e.g., `["Section II", "Notes"]`)
- `lang`: ISO language code
- `char_start`, `char_end`: 0-based Unicode character slice in the normalized Markdown document
- `content_hash`: SHA-256 hex digest of the normalized Markdown document (UTF-8)
- `retrieved_at`: ISO-8601 UTC timestamp
- `encoding_detected`: detected source encoding prior to UTF-8 normalization

### 5.2 Read-Only MCP Tools
1. `list_corpora()` → registered corpora metadata (`id`, `docs`, `chunks`, `languages`, `embedding_model`, `built_at`)
2. `search(query, corpus, k=8, mode="hybrid", lang=None)` → ranked `SearchResult` items with embedded `Citation`
3. `get_source(chunk_id=None, doc_id=None, window=200)` → exact substring plus surrounding context window and full `Citation`
4. `extract_axes(corpus, axes, k=5)` → structured multi-axis evidence aggregation across user-supplied conceptual axes

### 5.3 Technology Stack
- **Runtime:** Python `>=3.11,<3.14` (pinned to `3.12` via `.python-version`), managed with `uv`
- **Core Interfaces:** Official `mcp` SDK (`MCPServer`), `typer` CLI, `pydantic` v2, `pyyaml`
- **Planned Retrieval & Indexing (M1–M2):** `chromadb`, `bm25s`, `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`, benchmarked against `multilingual-e5-small`), `chardet`, `beautifulsoup4` / `markdownify`
- **Quality & CI:** `ruff`, `pytest`, GitHub Actions (`ubuntu-latest` & `windows-latest`)

---

## 6. MVP Milestones

| Milestone | Scope | Exit Criteria |
|---|---|---|
| **M0 — Scaffold** | Repo layout, `uv`, Apache-2.0 license, CI, core schemas & read-only MCP stub | `uv run ruff check .` and `uv run pytest` pass on Linux & Windows CI |
| **M1 — Ingestion** | `files`, `web`, `wayback` connectors, legacy encoding normalizer, HTML→MD | Synthetic ETL encoding benchmark runs and reports CER vs. baselines |
| **M2 — Indexing & Hybrid Search** | Hierarchical offset-preserving chunker, ChromaDB + `bm25s`, RRF fusion | 100% deterministic `Chunk.verify_against` compliance across indexed fixtures |
| **M3 — MCP Integration** | Full read-only `serve` wiring + `skills/scriptorium/SKILL.md` verification | End-to-end query & citation flow verified from an MCP host |
| **M4 — Evaluation & Demo** | `scriptorium-mcp demo` (Chekhov corpus), `eval/golden_set.jsonl`, README benchmark table | Clean-machine reproducible benchmark run |
| **M5 — Post-MVP** | Generic forum (phpBB/SMF) & blog connectors, optional faithfulness judge, case study | — |
