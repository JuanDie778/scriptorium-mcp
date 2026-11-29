# Milestone M1 — Resilient Ingestion Technical Blueprint

> **Status:** Completed in Milestone M1 (`a0fc4a7`) — preserved as architectural record.  
> **Target Milestone:** M1 (`scriptorium-mcp` v0.2.0) · **Prerequisites:** M0 + M0.5 completed  
> **Scope:** `core/resource_guard.py`, `ingest/encoding.py`, `ingest/html_to_md.py`, `connectors/{files,web,wayback}.py`, CLI `ingest`, and `evaluate/etl_benchmark.py`.

---

## 1. Goal & Exit Criteria

Build a CPU-only, bounded-memory ingestion layer capable of converting local archives, live web pages, and Wayback Machine snapshots into normalized UTF-8 Markdown with deterministic hashes, detected language, canonical URL deduplication, and explicit temporal provenance (`published` vs. `first_seen_archive` vs. `unknown`).

### Exit Criteria
1. All new modules include full unit/integration tests using offline fixtures and mocked HTTP/CDX transport (zero network dependencies in `pytest`).
2. `EncodingNormalizer` bans silent `errors="replace"`, recovers mislabeled `cp1251` and `koi8-r` HTML fixtures, and achieves **100% detection recall** on synthetic double-mojibake fixtures.
3. Every ingested `NormalizedDocument` sets `content_hash = sha256(markdown.encode("utf-8")).hexdigest()` over the **normalized UTF-8 Markdown body** (never raw HTML), auto-detects `lang`, and tracks `is_stub` and `normalized_url` deduplication.
4. `scriptorium-mcp ingest configs/example.yaml` (against offline/local fixtures) outputs normalized `.md` documents, `manifest.jsonl`, and `ingest_report.json` with Peak Process RSS MB.
5. `evaluate/etl_benchmark.py` runs reproducibly and outputs JSON + Markdown tables comparing naive UTF-8 vs. raw `chardet` vs. Scriptorium.
6. `uv run ruff check .` and `uv run pytest -v` pass on both `ubuntu-latest` and `windows-latest`.

---

## 2. Planned M1 Dependencies (Add When Starting M1)

Add to `[project].dependencies` in `pyproject.toml` and re-lock via `uv lock`:
- `httpx>=0.27.0` (HTTP client with explicit timeouts and clean mock transport support)
- `beautifulsoup4>=4.12.0` + `lxml>=5.0.0` (DOM cleaning and metadata extraction)
- `readability-lxml>=0.8.1` (main-article extraction)
- `markdownify>=0.13.0` (deterministic HTML-to-Markdown conversion)
- `charset-normalizer>=3.3.0` + `chardet>=5.2.0` (encoding candidates + benchmark baseline)
- `langdetect>=1.0.9` (content-based language identification; wrap deterministic seed `DetectorFactory.seed = 0`)
- `psutil>=6.0.0` (process RSS monitoring)

*Note:* Python stdlib `zipfile` + `xml.etree.ElementTree` cover `.fb2`, `.fb2.zip`, and basic `.epub` extraction cleanly without adding heavyweight parser dependencies in M1.

---

## 3. Exact Module Contracts & Safeguards

### 3.1 `src/scriptorium/core/resource_guard.py`
**Anti-pattern prevented:** Measuring system-wide RAM causes false `MemoryError` failures on laptops/CI runners with unrelated background processes. Measure **current process RSS**.

```python
class ResourceGuard:
    def __init__(self, governance: HardwareGovernance) -> None: ...
    @property
    def peak_rss_mb(self) -> float: ...
    def current_rss_gb(self) -> float: ...
    def check_and_enforce(self, step_name: str = "general") -> float:
        """Sample process RSS, trigger gc.collect() at gc_threshold_gb, raise MemoryError above max_ram_gb."""
```

- Uses `psutil.Process().memory_info().rss`.
- Records running `peak_rss_mb` on every `check_and_enforce()` call so `ingest_report.json` and benchmarks report real peak process footprint.

### 3.2 `src/scriptorium/ingest/encoding.py` (Gate 1)
**Anti-pattern prevented:** `scrape` or file readers silently calling `.decode("utf-8", errors="replace")` and then saving or re-decoding bytes, creating invisible double-mojibake (`EF BF BD` interpreted as single-byte Cyrillic/Latin characters).

- **Data types:**
  - `class EncodingDecodeError(ValueError)`
  - `class DecodeResult(BaseModel)`:
    - `text: str`
    - `encoding_detected: str`
    - `confidence: float`
    - `double_mojibake_hits: int`
    - `replacement_char_count: int`
    - `is_quarantined: bool`
- **`detect_double_mojibake(text: str) -> int`:**
  - Counts known byte-reinterpretation signatures of UTF-8 `U+FFFD` (`0xEF 0xBF 0xBD`):
    - `cp1251`: `\u043f\u0457\u0405`
    - `latin-1` / `cp1252`: `\u00ef\u00bf\u00bd`
    - `koi8-r`: `\u043e\u00a9\u256b` (plus `U+2591` / box-drawing burst checks where applicable)
- **`EncodingNormalizer.decode_bytes(...) -> DecodeResult`:**
  1. Check UTF-8/UTF-16 BOMs first.
  2. Unless `encoding_hint` overrides, collect candidate codecs in priority order:
     - Explicit `encoding_hint` (if not `"auto"`)
     - Strict `utf-8`
     - Declared HTTP `Content-Type` charset and HTML `<meta charset=...>` / XML `<?xml encoding=...?>`
     - `charset_normalizer.from_bytes()` and `chardet.detect()` candidates
     - Cyrillic legacy fallback list (`cp1251`, `koi8-r`, `cp866`) when high-bit bytes are present
  3. **Verify strictly (`bytes.decode(codec, errors="strict")`):** Never trust declared HTML `<meta charset>` if strict decoding fails or produces zero valid script coherence against competing strict decodes (e.g., if bytes contain valid `koi8-r`/`cp1251` text mislabeled as `utf-8` or vice versa, prefer the candidate that passes strict decoding + character/script sanity scoring).
  4. **Never fall back silently to `errors="replace"`.** If no codec succeeds cleanly, raise `EncodingDecodeError` (or return `is_quarantined=True` only when `allow_quarantine=True`).
  5. Run `detect_double_mojibake(decoded)` and check raw `\ufffd` count; quarantine or raise `EncodingDecodeError` when corruption exceeds threshold (default `>= 3` double-mojibake hits or `> 0.01` replacement ratio).

### 3.3 `src/scriptorium/ingest/html_to_md.py` (Gates 2 & 3)
**Anti-patterns prevented:** Hardcoding `language: "ru"`, indexing `<50`-word stubs or boilerplate menus (`~88%` raw HTML), and keeping duplicate URLs with tracking params or trailing-slash variance.

- **`normalize_url(url: str) -> str`:**
  - Lowercase scheme and hostname; drop `#fragment`; strip common tracking query parameters (`utm_*`, `fbclid`, `gclid`, `mc_cid`, `mc_eid`); collapse empty path/trailing slash consistently; sort remaining query params.
- **`NormalizedDocument(BaseModel)`:**
  - `doc_id: str` (`sha256(normalized_url.encode("utf-8")).hexdigest()[:16]`)
  - `source_url: str`
  - `normalized_url: str`
  - `title: str`
  - `markdown: str` (UTF-8 Markdown body, normalized newlines `\n{3,}` → `\n\n`)
  - `content_hash: str` (`sha256(markdown.encode("utf-8")).hexdigest()`)
  - `lang: str` (auto-detected via `langdetect` with deterministic script fallback for `<20` chars)
  - `word_count: int`
  - `encoding_detected: str`
  - `date_value: str | None = None`
  - `date_source: Literal["published", "first_seen_archive", "unknown"] = "unknown"`
  - `technical_format: str` (`"static_web" | "blog" | "book" | "forum" | "local_file"`)
  - `retrieved_at: datetime`
  - `is_stub: bool` (`word_count < min_words`, default `min_words=50`)
  - `raw_bytes_len: int`
  - `markdown_bytes_len: int`
- **`HTMLToMarkdownNormalizer`:**
  - Strip Wayback Machine wrapper elements (`#wm-ipp*`, `.wm-*`) and non-content DOM tags (`script`, `style`, `nav`, `footer`, `aside`, `iframe`, `noscript`).
  - Extract main content with `readability-lxml` (`Document(html)`), falling back to cleaned `<body>` when `readability` strips short valid pages excessively.
  - Convert with `markdownify(heading_style="ATX")` so headings are strictly `#` / `##` / `###` for M2 hierarchical chunking.
  - Provide `to_markdown_file()` formatting YAML frontmatter + normalized body cleanly.

### 3.4 Connectors (`src/scriptorium/connectors/`)

1. **`files.py` (`LocalFileConnector`):**
   - Recursively walks local directories/files supporting `.html`, `.htm`, `.md`, `.txt`, `.epub`, `.fb2`, `.fb2.zip`.
   - **Invariant:** Every raw payload (including `.fb2` XML inside `.fb2.zip` and `.xhtml` inside `.epub`) passes through `EncodingNormalizer.decode_bytes()` before XML/HTML parsing so compressed e-books cannot trigger silent double-mojibake.
   - Derives `source_url` as `Path.as_uri()` and tags `technical_format` (`"book"` for `.epub`/`.fb2`, `"local_file"` otherwise).
2. **`web.py` (`WebConnector`):**
   - Uses `httpx.Client` with TLS verification always enabled (`verify=True`) and configured `User-Agent`.
   - Checks `urllib.robotparser.RobotFileParser` per origin when `respect_robots_txt=True`.
   - Enforces per-domain politeness delay (`politeness_delay_sec`) and bounded retries with exponential backoff on `429`/`500`/`502`/`503`/`504`.
   - Caches raw HTTP response bytes + headers (`raw_dir` / `cache_dir`) keyed by `sha256(normalized_url)` so re-runs skip repeated network calls.
   - Performs two-stage deduplication across a run: skip already-seen `normalized_url`, and mark exact `content_hash` duplicates cleanly in ingestion stats.
3. **`wayback.py` (`WaybackConnector`):**
   - Fetches exact archived payloads via `https://web.archive.org/web/<timestamp>id_/<url>` (`id_` modifier avoids Wayback UI frame injection) and runs through `EncodingNormalizer` + `HTMLToMarkdownNormalizer`.
   - Queries Wayback CDX API (`https://web.archive.org/cdx/search/cdx?url=...&output=json&filter=statuscode:200&limit=1`) with minimum `1.5s` delay and local JSON caching to populate `date_value` with `date_source="first_seen_archive"`.

### 3.5 CLI `ingest` (`src/scriptorium/cli.py`)
Replace the M0 stub for `scriptorium-mcp ingest <config.yaml>`:
- Adds `--output-dir` (defaults to `data/normalized/<corpus_id>`), `--min-words` (default `50`), and `--offline-cache-only` flag.
- Runs configured `files`, `web`, and `wayback` targets under `ResourceGuard`.
- Writes normalized Markdown files (`<doc_id>.md`), `manifest.jsonl`, and `ingest_report.json` containing:
  - `docs_raw`, `docs_clean`, `docs_stubs`, `docs_duplicate_url`, `docs_duplicate_hash`, `docs_quarantined`
  - `raw_bytes_total`, `markdown_bytes_total`, `useful_text_ratio`
  - `languages` histogram and `peak_rss_mb`

### 3.6 Synthetic ETL Encoding Benchmark (`src/scriptorium/evaluate/etl_benchmark.py`)
Builds deterministic fixtures from clean UTF-8 public-domain Russian & English excerpts (e.g., short Chekhov paragraphs):
1. `cp1251` bytes wrapped in HTML with mislabeled `<meta charset="utf-8">`.
2. `koi8-r` bytes wrapped in HTML with mislabeled `<meta charset="windows-1251">`.
3. Double-mojibake fixtures (`cp1251` decoded via `utf-8 errors="replace"` and re-decoded as `cp1251`), plus `.fb2.zip` fixture.

Compares three decoders:
- Baseline A: naive `raw_bytes.decode("utf-8", errors="replace")`
- Baseline B: raw `chardet.detect()` followed by HTML `<meta>` priority (naive tier ordering)
- Candidate: `Scriptorium EncodingNormalizer`

Reports **Exact Match Rate**, **Character Error Rate (CER)**, **Double-Mojibake Detection Recall**, and **Peak Process RSS (MB)** as machine-readable JSON + Markdown table.

---

## 4. Recommended Implementation Order in M1

1. Add dependencies to `pyproject.toml` and verify `uv lock && uv sync --dev`.
2. Implement `core/resource_guard.py` + unit tests (`tests/test_resource_guard.py`).
3. Implement `ingest/encoding.py` + comprehensive mojibake/mislabeled-charset tests (`tests/test_encoding.py`).
4. Implement `ingest/html_to_md.py` + URL normalization, lang detection, stub filtering tests (`tests/test_html_to_md.py`).
5. Implement `connectors/{files,web,wayback}.py` + offline/MockTransport tests (`tests/test_connectors.py`).
6. Wire `cli.py` `ingest` command + integration test (`tests/test_ingest_cli.py`).
7. Implement `evaluate/etl_benchmark.py` + run benchmark (`tests/test_etl_benchmark.py`).
8. Final gate: `uv run ruff check .` and `uv run pytest -v` (zero skips, all green locally and on GitHub Actions).
