# Scriptorium (`scriptorium-mcp`) — Technical Design Specification

> **Status:** Active design specification (v0.1.0 / M4 Completed — Verified MVP: Layer 1 Field Study + Layer 2 Chekhov Benchmark Published) · **License:** Apache-2.0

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

## 2. Manifesto, Problem Statement & Validation Strategy

### Target Audience
Researchers, analysts, and AI agent builders who want a dedicated, verifiable knowledge assistant grounded in a specific corpus (an author's complete works, technical archives, historical websites, or public forums).

### Manifesto: Why Local-First & Retrieval-Only
1. **Commodity CPU execution (`$0` inference API cost):** Dedicated corpus research should not require cloud vector subscriptions, inference API keys, or GPUs. Archives stay local and under the operator's hardware governance.
2. **Evidence over ungrounded prose:** Generic RAG systems optimize for fluent summaries and hide provenance. Scriptorium **never generates prose**; it acts as a deterministic evidence server returning exact character spans and SHA-256 hashes for a host agent (Antigravity, Claude Code, Cursor) to verify and synthesize.
3. **Human-gated ingestion:** Crawling and indexing run strictly via CLI so `robots.txt` compliance, rate limiting, and RAM ceilings stay explicitly controlled by a human operator, while the MCP surface stays strictly **read-only**.
4. **Silent corruption is a hard failure:** Multi-encoding archives break quietly (`errors="replace"` double-mojibake, mixed embedding spaces, collapsed archive vs. publication dates). Scriptorium encodes field-tested invariants as hard programmatic gates.

### Problem
High-value archival knowledge frequently lives in messy, heterogeneous web sources: legacy character encodings (`windows-1251`, `koi8-r`), legacy HTML markup, vanished sites recoverable only via the Wayback Machine, and languages outside the researcher's native fluency. Generic RAG pipelines assume clean UTF-8 PDFs and synthesize answers without machine-verifiable provenance.

### Two Core Pillars
1. **Resilient Ingestion:** Convert noisy, multi-encoding archives into normalized UTF-8 Markdown with deterministic character offsets on standard CPU hardware (`$0` inference API cost).
2. **Deterministic Traceability:** Return evidence objects (`text` + `source_url` + `heading_path` + `char_start:char_end` + `content_hash`) that can be verified programmatically against the normalized source document.

### Two-Layer Validation Strategy
1. **Layer 1 — Real-World Field Study ([`docs/field_study.md`](field_study.md)):** An anonymized aggregate engineering and impact study from a real multilingual archival research commission, documenting the exact failure modes (silent double-mojibake, embedding-space mismatch, HTML boilerplate ratios, temporal provenance skew) that motivated Scriptorium's hardened gates.
2. **Layer 2 — Reproducible Public-Domain Benchmark (`chekhov_bilingual_v1` in M4 + `docs/benchmarks.md`):** An open, end-to-end auditable bilingual benchmark built from public-domain Russian/English Anton Chekhov texts so any reviewer can reproduce synthetic encoding recovery, hybrid retrieval metrics, and 100% citation verifiability on a clean machine.

### Non-Goals
- **No built-in text generation:** The engine retrieves and ranks evidence only; the host agent's LLM synthesizes the final response.
- **Domain-agnostic scope:** The core engine ships no hard-coded analytical frameworks or taxonomies; structured multi-query retrieval (`extract_axes`) accepts arbitrary user-defined axes.
- **Human-gated ingestion:** Web crawling and indexing run exclusively via the CLI.

---

## 3. Evaluation Metrics & Baselines

### 3.1 Reproducible Benchmark Suite (Targets for M1–M4)

| Metric | What It Measures | Baselines | Methodology |
|---|---|---|---|
| **Recall@5, Recall@10, MRR@10** | Retrieval relevance | BM25-only vs. Dense-only vs. Hybrid (RRF) | Evaluated on a versioned golden set split into *monolingual* and *cross-lingual* (EN query → RU source) subsets |
| **Citation Verifiability** | Zero fabricated spans | Target: `100%` | Deterministic invariant: `sha256(doc) == citation.content_hash` and `doc[char_start:char_end] == chunk.text` |
| **ETL Encoding Resilience** | Legacy encoding & corruption recovery | Naive `decode('utf-8', errors='replace')` vs. raw `chardet` vs. Scriptorium normalizer | Exact document match rate, Character Error Rate (CER), and 100% double-mojibake detection recall on synthetic `cp1251`/`koi8-r` and double-decoded fixtures |
| **Hardware Efficiency** | CPU-only feasibility | — | Process RSS peak RAM, throughput (pages/min), index footprint on disk, and `$0` inference API cost |

### 3.2 Complementary Evaluations (Out-of-Band)
- **Host Agent Faithfulness (optional):** Evaluates how faithfully a host LLM adheres to retrieved chunks using an external judge model. Tracked separately because it measures host-model behavior rather than retrieval mechanics.
- **Time-Saved Case Study:** Qualitative/quantitative comparison of manual archival search vs. Scriptorium-assisted synthesis following a published protocol (`docs/case_study_protocol.md`).

---

## 4. Public Demo Corpus & Ground Truth Strategy

To keep the Layer 2 benchmark 100% public, legal, and reproducible, the reference corpus (`chekhov_bilingual_v1`) pairs:
- Original Russian short stories by Anton Chekhov from **Wikisource** (public domain).
- English translations by Constance Garnett from **Project Gutenberg** (public domain; boilerplate headers/footers stripped during normalization).

Key benchmark properties:
1. **No raw copyright redistribution needed:** `corpus/manifest.yaml` stores source URLs and pinned `sha256` checksums; `scriptorium-mcp demo` fetches and verifies sources reproducibly.
2. **Exact ETL Ground Truth:** Clean UTF-8 originals are re-encoded into `windows-1251` and `koi8-r` with deliberately mislabeled HTML `<meta charset>` headers—plus synthetic double-mojibake (`cp1251` decoded via `utf-8 errors='replace'` and re-decoded as `cp1251`)—giving pixel-exact ground truth for mojibake and CER evaluation.
3. **Free Cross-Lingual Alignment:** Parallel EN ↔ RU story pairs provide pre-aligned relevance pairs for cross-lingual retrieval evaluation (`Recall@k` / `MRR@10`), complemented by a manually curated hybrid golden set (`eval/golden_set.jsonl`).

---

## 5. System Architecture

```mermaid
flowchart LR
    subgraph CLI["CLI (Human-Controlled Ingestion)"]
        W["connectors/web<br/>robots.txt + delay + cache"]
        A["connectors/wayback"]
        F["connectors/files<br/>HTML, TXT, MD, EPUB, FB2"]
    end
    W --> N["ingest/encoding<br/>strict decode + mojibake guard"]
    A --> N
    F --> N
    N --> M["ingest/html_to_md<br/>Markdown + lang + dedup"]
    M --> C["index/chunker<br/>hierarchical + offsets + sha256"]
    C --> V[("ChromaDB<br/>multilingual dense")]
    C --> B[("BM25<br/>stopwords + lexical")]
    V --> R["retrieve/hybrid<br/>RRF fusion"]
    B --> R
    R --> S["mcp/server<br/>read-only"]
    S --> H["Host Agent<br/>Antigravity, Claude Code, Cursor"]
    R --> E["evaluate/<br/>benchmarks & anomaly gate"]
```

### 5.1 Citation & Corpus Contracts
Every indexed chunk stores a `Citation` payload:
- `doc_id`: canonical document identifier
- `source_url`: original URL or file URI
- `title`: normalized document title
- `heading_path`: hierarchical Markdown breadcrumb (e.g., `["Section II", "Notes"]`)
- `lang`: auto-detected ISO language code
- `char_start`, `char_end`: 0-based Unicode character slice in the normalized Markdown document
- `content_hash`: SHA-256 hex digest of the normalized Markdown document (UTF-8)
- `retrieved_at`: ISO-8601 UTC timestamp
- `encoding_detected`: detected source encoding prior to UTF-8 normalization
- `date_value`: optional ISO date or year string (`"2018-05-12"` or `"2018"`)
- `date_source`: `"published" | "first_seen_archive" | "unknown"` (requires `date_value` when `"published"` or `"first_seen_archive"`)
- `technical_format`: optional source format category (`"book"`, `"static_web"`, `"blog"`, `"forum"`, `"local_file"`)

`CorpusInfo` persists the corpus embedding contract (`embedding_model`, `embedding_dimensions`, `distance_metric`).

### 5.2 Read-Only MCP Tools
1. `list_corpora()` → registered corpora metadata (`id`, `docs`, `chunks`, `languages`, `embedding_model`, `embedding_dimensions`, `distance_metric`, `built_at`)
2. `search(query, corpus, k=8, mode="hybrid", lang=None)` → ranked `SearchResult` items with embedded `Citation`
3. `get_source(chunk_id=None, doc_id=None, window=200)` → exact substring plus surrounding context window and full `Citation`
4. `extract_axes(corpus, axes, k=5)` → structured multi-axis evidence aggregation across user-supplied conceptual axes

### 5.3 Technology Stack
- **Runtime:** Python `>=3.11,<3.14` (pinned to `3.12` via `.python-version`), managed with `uv`
- **Core Interfaces:** Official `mcp` SDK (`MCPServer`), `typer` CLI, `pydantic` v2, `pyyaml`
- **Ingestion & Retrieval Stack (Implemented in M1–M4):** `httpx`, `beautifulsoup4`, `lxml`, `readability-lxml`, `markdownify`, `charset-normalizer`, `chardet`, `langdetect`, `psutil`, `chromadb`, `bm25s`, `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`)
- **Quality & CI:** `ruff`, `pytest`, GitHub Actions (`ubuntu-latest` & `windows-latest`, Node 24 actions)

### 5.4 Six Field-Tested Engineering Invariants (Hardened Gates)

1. **Gate 1 — Strict Encoding & Double-Mojibake Defense (M1 `ingest/encoding.py`):** Ban silent `errors="replace"` across all connectors (`HTML`, `TXT`, `MD`, `EPUB`, `FB2`). Rank candidate encodings via strict decoding before trusting declared HTTP or `<meta charset>` headers, and detect double-mojibake artifacts (UTF-8 `U+FFFD` bytes `EF BF BD` re-decoded under single-byte codepages such as `cp1251`, `latin-1`, or `koi8-r`).
2. **Gate 2 — Content-Based Language Detection, Stub Filtering & Near-Duplicate Control (M1 `ingest/html_to_md.py`):** Never hardcode a default language; auto-detect `lang` from normalized Markdown text, filter configurable stubs (`min_words`), and deduplicate by both `content_hash` and canonical `normalized_url`.
3. **Gate 3 — Temporal Provenance & Format Stratification (M1/M2 `core/models.py`):** Preserve `date_value`, `date_source` (`published` vs. `first_seen_archive` vs. `unknown`), and `technical_format` so archive upper bounds (e.g., Wayback CDX) are never mixed with publication dates and format-driven Simpson's Paradox is avoided.
4. **Gate 4 — Hard Embedding-Model Contract & Deterministic Chunk IDs (M2 `index/`):** Persist `embedding_model`, `embedding_dimensions`, and `distance_metric` in the corpus manifest and raise a hard `EmbeddingModelMismatchError` if queried or appended with a different model; derive `chunk_id` deterministically from hash (`doc_id`, `char_start`, `char_end`, `content_hash`) for 100% idempotent re-indexing (`0%` duplicate vectors).
5. **Gate 5 — Post-Indexing Vector-Density Anomaly Gate (M2 `evaluate/`):** Run a fast non-adjacent cosine-similarity diagnostic after indexing to flag anomalous collapse clusters (`cos > 0.99`) that indicate silent encoding corruption or boilerplate collapse.
6. **Gate 6 — Language-Aware BM25 Stopwords & Unicode Word-Boundary Acronym Matching (M2/M3 `retrieve/`, `extract/`):** Strip query-language stopwords during `bm25s` tokenization so cross-lingual queries do not boost unrelated documents sharing function words, and require strict Unicode word boundaries with case awareness for short technical acronyms.

---

## 6. MVP Milestones

| Milestone | Status | Scope | Exit Criteria |
|---|---|---|---|
| **M0 — Scaffold** | **Done** | Repo layout, `uv`, Apache-2.0 license, CI, core schemas & read-only MCP stub | `uv run ruff check .` and `uv run pytest` pass on Linux & Windows CI |
| **M0.5 — Narrative Alignment & M1 Blueprint** | **Done** | Two-layer narrative in `README.md`, 6 hardened gates in `DESIGN.md`, `Citation`/`CorpusInfo` provenance extensions, [`docs/M1_PLAN.md`](M1_PLAN.md), Node 24 CI | Extended model tests pass; CI green on Linux & Windows with zero Node 20 warnings |
| **M1 — Resilient Ingestion** | **Done** | `files`, `web`, `wayback` connectors, `ResourceGuard` (process RSS), strict encoding + double-mojibake guard, HTML→MD (`lang` + `normalized_url` dedup) | Synthetic ETL encoding & double-mojibake benchmark passes (`100%` corruption recall, `0.000000` CER) |
| **M2 — Indexing & Hybrid Search** | **Done** | Hierarchical offset-preserving chunker (`chunk_id` hashes), hard embedding-model guard, ChromaDB + stopword-aware `bm25s`, RRF, density anomaly check | 100% deterministic `Chunk.verify_against` compliance and `0%` duplicate vectors |
| **M3 — MCP Integration** | **Done** | Full read-only `serve` wiring + `skills/scriptorium/SKILL.md` verification | End-to-end query & citation flow verified live over stdio MCP |
| **M4 — Reproducible Evaluation & Demo** | **Done** | `scriptorium-mcp demo` (`chekhov_bilingual_v1`), `eval/golden_set.jsonl`, published [`docs/benchmarks.md`](benchmarks.md) & [`docs/field_study.md`](field_study.md) | Clean-machine reproducible CPU benchmark (`96.9%` Doc R@5, `100%` span verification, `0` Gate 5 anomalies) |
| **M5 — Post-MVP Extensions** | Planned | Generic forum (phpBB/SMF) & blog connectors, optional faithfulness judge, time-saved protocol | — |
