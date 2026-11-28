# Scriptorium Layer 2 Benchmark Report (`chekhov_bilingual_v1`)

> **Reproducible Public-Domain Evidence:** Every metric in this document was generated directly from a live local CPU execution of `uv run scriptorium-mcp demo --clean` over public-domain Anton Chekhov works (Russian originals from **Wikisource**, pinned `oldid` revisions; English Constance Garnett translations from **Project Gutenberg**), verified by pinned SHA-256 checksums with `$0.00` inference API cost.

---

## 1. Reproduction Commands & Test Environment

```bash
# Full reproducible clean live run (download, verify SHA-256, index on CPU, evaluate)
uv run scriptorium-mcp demo --clean --output-json data/corpora/chekhov_bilingual_v1/benchmark_report.json

# Re-run completely offline from verified local cache (zero network traffic)
uv run scriptorium-mcp demo --offline
```

| Parameter | Observed Value |
|---|---|
| **Generated (UTC)** | `2026-11-28T17:57:41.626926+00:00` |
| **Operating System** | `Windows 11` (`AMD64`) |
| **Python Runtime** | `3.12.16` |
| **CPU** | `AMD64 Family 23 Model 104 Stepping 1, AuthenticAMD` (16 logical cores) |
| **Embedding Model** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`384`-dim, `cosine`, CPU) |
| **Chunking Contract** | `max_chars=1000`, `overlap_chars=120` |
| **Golden Set** | `eval/golden_set.jsonl` (`32` queries; `k=10`; RRF `k=60`) |
| **Inference API Cost** | `$0.00` (100% local CPU) |

---

## 2. Corpus Profile (`chekhov_bilingual_v1`)

| Metric | Value |
|---|---:|
| **Verified Upstream Artifacts** | `30` (`4` Project Gutenberg volumes + `26` Wikisource `oldid` pages) |
| **Parallel Stories Indexed** | `16` (`8` RU + `8` EN, `8` aligned pairs) |
| **Stubs / Duplicates / Quarantined** | `0` stubs / `0` dups / `0` quarantined |
| **Raw Upstream Archive Downloads** | `3,227,395` bytes (`3.08` MB) |
| **Extracted Story HTML Bytes** | `1,835,346` bytes (`1.75` MB) |
| **Normalized Markdown Body Bytes** | `936,166` bytes (`0.89` MB) |
| **Useful Text Ratio (MD / Story HTML)** | `51.01%` |
| **Indexed Chunks (`ChromaDB` = `BM25`)** | `989` (`chroma=989`, `bm25=989`) |

---

## 3. Retrieval Quality & Latency (`eval/golden_set.jsonl`)

Evaluation compares **BM25-only (Gate 6 language-aware stopwords)**, **Dense-only**, and **Hybrid RRF (`k=60`)** across both **Document-Level** (target story retrieved) and **Passage-Level** (target story AND expected passage anchor present in chunk text) metrics.

### 3.1 Overall Summary (All 32 Queries)

| Mode | Doc R@5 | Doc R@10 | Doc MRR@10 | Passage R@5 | Passage R@10 | Passage MRR@10 | Latency p50 | Latency p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25-only (Gate 6 stopwords) | 62.5% | 62.5% | 0.6042 | 56.2% | 56.2% | 0.5234 | 8.15 ms | 13.42 ms |
| Dense-only (`MiniLM-L12-v2`) | 93.8% | 96.9% | 0.8617 | 81.2% | 87.5% | 0.7084 | 41.55 ms | 44.63 ms |
| **Hybrid RRF (`k=60`)** | 96.9% | 96.9% | 0.9531 | 84.4% | 90.6% | 0.7970 | 46.27 ms | 52.60 ms |

### 3.2 Breakdown by Evaluation Subset

| Subset | Queries | Mode | Doc R@5 | Doc R@10 | Doc MRR@10 | Passage R@5 | Passage R@10 | Passage MRR@10 | p50 (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Monolingual EN (`en` -> `en`) | 10 | BM25-only (Gate 6 stopwords) | 100.0% | 100.0% | 1.0000 | 100.0% | 100.0% | 1.0000 | 8.68 |
| Monolingual EN (`en` -> `en`) | 10 | Dense-only (`MiniLM-L12-v2`) | 100.0% | 100.0% | 0.9500 | 100.0% | 100.0% | 0.9500 | 38.97 |
| Monolingual EN (`en` -> `en`) | 10 | **Hybrid RRF (`k=60`)** | 100.0% | 100.0% | 1.0000 | 100.0% | 100.0% | 1.0000 | 44.03 |
| Monolingual RU (`ru` -> `ru`) | 10 | BM25-only (Gate 6 stopwords) | 100.0% | 100.0% | 0.9333 | 80.0% | 80.0% | 0.6750 | 12.47 |
| Monolingual RU (`ru` -> `ru`) | 10 | Dense-only (`MiniLM-L12-v2`) | 90.0% | 100.0% | 0.7075 | 60.0% | 70.0% | 0.4025 | 42.22 |
| Monolingual RU (`ru` -> `ru`) | 10 | **Hybrid RRF (`k=60`)** | 100.0% | 100.0% | 0.9500 | 70.0% | 80.0% | 0.6361 | 47.70 |
| Cross-Lingual EN->RU (`lang='ru'`) | 12 | BM25-only (Gate 6 stopwords) | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% | 0.0000 | 3.53 |
| Cross-Lingual EN->RU (`lang='ru'`) | 12 | Dense-only (`MiniLM-L12-v2`) | 91.7% | 91.7% | 0.9167 | 83.3% | 91.7% | 0.7619 | 41.92 |
| Cross-Lingual EN->RU (`lang='ru'`) | 12 | **Hybrid RRF (`k=60`)** | 91.7% | 91.7% | 0.9167 | 83.3% | 91.7% | 0.7619 | 47.95 |

### 3.3 Cross-Lingual EN->RU Over Unfiltered Bilingual Pool (`lang=None`, 16 RU+EN Docs)

English queries executed **without** a `lang='ru'` filter against all 16 documents (both Russian originals and their parallel English translations competing directly), scoring hits only when the **Russian original** is retrieved:

| Mode | Queries | RU Doc R@5 | RU Doc R@10 | RU Doc MRR@10 | RU Passage R@5 | RU Passage R@10 | RU Passage MRR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25-only (Gate 6 stopwords) | 12 | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% | 0.0000 |
| Dense-only (`MiniLM-L12-v2`) | 12 | 91.7% | 91.7% | 0.6806 | 83.3% | 83.3% | 0.5903 |
| **Hybrid RRF (`k=60`)** | 12 | 33.3% | 75.0% | 0.1563 | 25.0% | 66.7% | 0.1300 |

> **Empirical takeaway:** Without a `lang` filter over a parallel corpus, BM25 strongly boosts the same-script English translation into top ranks under RRF. When querying across scripts for primary sources in another language, pass `lang="ru"` (or use `mode="dense"` for unfiltered cross-script discovery).

---

## 4. Deterministic Citation Verifiability & Gate 5 Anomaly Audit

| Audit Check | Observed Result |
|---|---:|
| **Full-Corpus Chunk Span & SHA-256 Audit** | `989/989` (`100.0%`) |
| **Per-Query Live Hit Span Verification (`verify_spans=True`)** | `1190/1190` (`100.0%`) |
| **Gate 5 Vector-Density Anomaly Check (`cos > 0.99`)** | `passed=True` (`0` non-adjacent pairs across `989` vectors) |

---

## 5. ETL Encoding & Double-Mojibake Resilience (`etl_benchmark.py`)

Evaluated on `12` deterministic Chekhov fixtures (`8` recoverable legacy `cp1251`/`koi8-r`/mislabeled-`<meta>`/`fb2.zip` + `4` double-mojibake payloads):

| Decoder | Exact Match Rate | Mean CER | Double-Mojibake Recall | False Quarantine Rate |
|---|---:|---:|---:|---:|
| Baseline A: Naive UTF-8 (`errors='replace'`) | 25.0% | 0.463793 | 0.0% | 0.0% |
| Baseline B: `<meta>` Priority + Raw `chardet` | 37.5% | 0.362923 | 0.0% | 0.0% |
| **Scriptorium `EncodingNormalizer`** | 100.0% | 0.000000 | 100.0% | 0.0% |

_Peak Process RSS: 149.57 MB_

---

## 6. Hardware & Storage Footprint (Local CPU, `$0` API Cost)

| Resource Metric | Observed Value |
|---|---:|
| **Ingestion Duration & Throughput** | `2.23 s` (`429.7` docs/min) |
| **Index Build Duration & Throughput (CPU)** | `78.02 s` (`12.7` chunks/sec) |
| **Peak Process RSS (Ingest / Index / Eval / Overall)** | `228.9` / `1435.9` / `1432.7` / **`1435.9 MB`** |
| **Normalized Markdown on Disk (incl. YAML frontmatter)** | `0.90 MB` (`945,023` bytes) |
| **ChromaDB Index Disk Size** | `13.78 MB` (`14,446,756` bytes) |
| **BM25 Index Disk Size** | `2.61 MB` (`2,732,555` bytes) |
| **Total Index Footprint & Expansion Ratio** | **`16.38 MB`** (`18.18x` over normalized Markdown) |
