# Field Study: From Two Million Unindexed Words to a Local Verifiable-Citation Engine

> **Anonymized Real-World Field Study** · Every figure below comes from an independently audited empirical benchmark (**159 consolidated metrics** verified against primary data and reproducible scripts), and every estimate explicitly declares its assumption and source.

---

## 1. The Research Commission

I received a technical and documentary research commission: thoroughly analyze the complete body of work of a contemporary independent author spanning more than a decade of online archives (and an even longer publishing trajectory), written primarily in a non-Latin language and scattered across several long-form volumes, static websites, a blog archive, forum threads, and third-party blog archives across a handful of languages—with a portion of the original web pages already offline.

The goal was not to produce a superficial summary grounded in an LLM's parametric memory, but to build an auditable foundation capable of answering complex questions with **exact traceability back to primary text**—document, character span, and cryptographic hash—without sending the corpus to external APIs.

---

## 2. The Wall: Real Volume vs. Human Time

Before writing a single line of analysis, we measured the size of the documentary wall. Initial crawling gathered **794 raw Markdown documents** (**2,301,312 words**). After deterministic cleaning—removing **102 non-useful documents** (`94` minimal stubs under `50` words, `16` exact body duplicates with `10` overlapping, and `2` synthetic aggregates)—the clean corpus stood at **692 documents** and **2,221,557 words** (**690 documents** and **2,187,936 words** after isolating two near-duplicate URL pairs).

A subsequent forensic audit (detailed in Section 5) uncovered that **3 long-form volumes** contained **589,033 words** affected by silent encoding corruption (`26.5%` of the clean corpus). For rigor, all scale and leverage figures are reported as a **dual reading**: over the full clean corpus (**2,221,557 words**) and over the conservative strictly legible subset (**1,632,524 words**; **1,598,903 words** across the `687` deduplicated legible documents).

| Scale Indicator | Full Clean Corpus | Legible Subset | Type & Declared Assumption |
|---|---:|---:|---|
| Clean documents (URL-deduped) | 692 (690) | 689 (687) | Measured |
| Total words | 2,221,557 | 1,632,524 | Measured |
| Equivalent printed pages | 7,405.2 pages | — | **[Estimate]** 300 words/page (editorial convention) |
| Paper stack height | 37.03 cm | — | **[Estimate]** 2 pages/sheet, 80 g/m² paper (0.1 mm/sheet) |
| Equivalent standard books | 27.77 books | — | **[Estimate]** 80,000 words/book |
| *War and Peace* equivalent | 3.78× | — | **[Estimate]** ~587,287 words (original edition) |
| Continuous audiobook | 246.84 h | — | **[Estimate]** 150 words/min (professional narration) |
| Native manual reading | 155.57 h | 114.32 h | **[Estimate]** 238 words/min non-fiction silent reading (Brysbaert, 2019) |
| Non-native reading with translator | **466.71 h** | **342.96 h** | **[Estimate]** declared 3× multiplier (range 2–4×) over Brysbaert (2019) |
| Equivalent 8 h workdays | 58.3 workdays | — | **[Estimate]** 466.71 h ÷ 8 h/day (non-native) |
| Equivalent reading 1 h/night | 15.6 months | — | **[Estimate]** 466.71 h ÷ 30 h/month (non-native) |
| Market-rate human translation | 222,155.70 USD | — | **[Estimate]** 0.10 USD/word (ASETRAD/ATA commercial rate) |

The document length distribution exhibits an extreme heavy tail: the median is **388 words per document** (`p25: 196`; `p75: 926`; `p90: 2,697`), yet the mean surges to **3,210.3 words** and the longest single document reaches **227,195 words**. Compounding this is a **severe language barrier**: **94.35%** of deduplicated documents and **93.2%** of clean words (**90.7%** on strictly legible text) exist exclusively in the corpus's original language. In parallel, digital preservation was already decaying: out of **790 audited URLs**, **20 clean documents** return live `5xx` server errors, though **20 of 20 (100%)** retained verifiable web-archive snapshots.

![Corpus volume by year and format](assets/field_study/timeline.png)

*The timeline explicitly separates verified publication dates (solid bars, 11 years covered in published metadata, averaging 42,647.4 words/year with a peak in 2021) from web-archive upper bounds (hatched bars, 13 years covered including first archived snapshots, which do not represent original drafting dates).*

![Format migration over time](assets/field_study/format_migration.png)

*Annual share by technical medium reveals a sharp migration: across verified publication dates, output shifts from **100% blog archive** (`2012–2014`) to **100% forum threads** (`2019–2022`), while archive upper bounds capture the dominant weight of long-form books (`2015–2016`: `92.2–96.4%` clean / `76.3–95.3%` legible) and the static website peak in `2018` (`242,384` words).*

---

## 3. The Build: A Local Verifiable-Retrieval Pipeline ($0 API Cost)

Rather than reading linearly for over a year at an hour a night—or spending over two hundred thousand dollars on human translation—we engineered a fully local pipeline for ingestion, normalization, chunking, and hybrid indexing (**multilingual dense search + BM25 with Reciprocal Rank Fusion, RRF**), guaranteeing that every returned hit can be deterministically verified via its `sha256` digest and exact character span (`char_start:char_end`).

![Local ETL pipeline funnel](assets/field_study/pipeline_funnel.png)

### Clean Index Engineering Profile

| Local Pipeline Parameter | Measured Value | Technical Note |
|---|---:|---|
| Indexed vector chunks | 14,589 chunks | Mean length: **1,638.52 characters** (target 1,800 / overlap 300) |
| Concept index entries | 1,145 entries | Detection with strict Unicode word boundaries |
| Projected legible chunks | 8,007 chunks | Excludes 152 near-duplicate URL chunks and 6,430 double-mojibake chunks |
| Total build time | 563.71 s (~9.4 min) | Local 384-dimensional embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) |
| Peak RAM (RSS) | 1,255.94 MB | Runs comfortably on standard consumer hardware |
| Clean index disk footprint | 287.59 MB | Down from **449.80 MB** in legacy v0 index; **8.1×** expansion over plain text |
| External API cost | **0.00 USD** | vs. **[Estimate]** **0.09 USD** equivalent cloud API (0.02 USD/1M tokens, ~2 tokens/word); local value is privacy, determinism, and control |

---

## 4. What It Unlocked: Cited Questions, Deep Structure, and Measured Leverage

### 4.1 Real Time Invested and Measured Leverage

Time invested was not recalled from memory—it was measured from step-level local telemetry using a 15-minute inactivity threshold, strictly separating three work buckets:

- **Bucket 1 — Research (headline):** **9.46 total active hours** across **12 sessions** (`2026-08-25` to `2026-11-03`), comprising **5.45 active human hours** and **4.01 agentic execution hours**.
- **Bucket 2 — Productization (separate):** **3.22 total active hours** spent formalizing the reusable engine architecture and deterministic audit.
- **Bucket 3 — Excluded:** **14 sessions** belonging to a parallel financial-auditing project, completely isolated from research metrics.

With **5.45 active human hours**, the engine unlocked an estimated leverage ratio of **28.5×** against native reading and **85.6×** against translator-assisted non-native reading over the full clean corpus; on the conservative strictly legible baseline, leverage remains **21.0×** (native) and **62.9×** (non-native assisted). The full corpus was condensed into **43,599 words** of verifiable synthesis—a **51.0:1** condensation factor.

![Manual reading versus local engine](assets/field_study/manual_vs_engine.png)

### 4.2 Real Question Bank, Blind Inter-Rater Validation, and Cross-Lingual Demo

We evaluated a bank of **14 real research questions** (plus **10** additional coverage queries—**24 queries** total), producing **720 question–chunk pairs** graded on a `0/1/2` scale by an LLM judge independent of the retriever's model family, and subsequently blind-audited by a second independent evaluator on a **20%** stratified sample (**144 pairs**, fixed `seed=42`):

- **Citation verifiability:** **100.0%** (`720/720` hits deterministically verified by `sha256` and character offsets).
- **Judged relevance and independent blind audit:** **29.03%** of top-30 candidates reached relevance `≥ 1` and **8.19%** reached maximum relevance (`= 2`). Across the **144-pair** blind audit, exact `0/1/2` agreement was **89.58%** (`129/144`) and binary agreement (`≥ 1` vs. `0`) was **90.28%** (`130/144`), yielding **binary Cohen's $\kappa = 0.7498$** (substantial agreement) and **quadratic weighted $\kappa = 0.8188$** (almost perfect agreement, with only `1` extreme `0 ↔ 2` discrepancy in the entire sample).
- **Real evidence dispersion:** answering each research question required cross-referencing a median of **4.0 relevant documents** (maximum **12**), spread across a median of **2.0 technical formats** and a median time span of **4.0 years**.
- **Engine latency vs. manual reading:** warm hybrid median latency of **60.92 ms** (`p90: 234.31 ms`) compared to an estimated median of **6.90 hours** of non-native manual reading per question—an estimated median speedup of **×429,446.9**.
- **Cross-lingual retrieval against the translation gap:** within the corpus's canonical conceptual core, **17.7%** of concepts (`11/62`) have no attested equivalent in the primary secondary translation language and **98.4%** (`61/62`) are absent in Spanish. Despite that gap, across **7 queries written purely in Spanish**, the engine retrieved relevant original-language passages with **85.71% Hit@5**, an **MRR@5 of 0.6905**, and a median latency of **53.43 ms**.

Below are the **10 public research questions** (`Q01–Q10`, phrased in general thematic terms) with their measured dispersion and latency:

| ID | Research Question (General Formulation) | Rel. Docs (≥1) | Formats | Est. Manual Reading (Non-Native) | Engine Latency (ms) | Cross-Lingual ES→orig. |
|---|---|---:|---:|---:|---:|---|
| Q01 | What is the central method proposed by the author, and how does it define negative emotions and positive states? | 12 | 4 | 71.29 h | 52.76 | Yes (rank 1) |
| Q02 | How does the author frame the relationship between emotional states, the epigenome, and the possibility of extending human longevity? | 7 | 2 | 48.25 h | 54.94 | Yes (rank 1) |
| Q03 | What does the author postulate regarding the emotional origin of serious illnesses and immune response? | 3 | 2 | 6.26 h | 53.43 | Yes (rank 1) |
| Q04 | With what arguments does the author dismiss academic psychology and traditional philosophy in favor of their own approach? | 6 | 2 | 16.00 h | 50.97 | Yes (outside top-5) |
| Q05 | What does the technique of repeated micro-actions proposed by the author to reshape emotional habits consist of? | 7 | 2 | 107.07 h | 49.49 | Yes (rank 3) |
| Q06 | How does the author define the practice of radical self-honesty, and what role does it play in the system? | 4 | 2 | 5.53 h | 57.44 | Yes (rank 2) |
| Q07 | Which earlier authors and philosophical or spiritual traditions directly influenced the system's terminology and practices? | 4 | 3 | 10.68 h | 56.29 | — |
| Q08 | How did the author's late-stage discourse evolve toward biological disciplines under a new editorial line? | 1 | 1 | 0.15 h | 54.48 | — |
| Q09 | What is the taxonomy of positive states developed by the author, and how does it classify its variants? | 1 | 1 | 0.11 h | 50.71 | — |
| Q10 | What role do the author's works of narrative fiction play in connection with the theoretical framework? | 3 | 2 | 79.50 h | 53.98 | — |

### 4.3 Deep Knowledge Structure: Extreme Pareto, Concept Graph, and Topic Clusters

Beyond question-level retrieval, the clean index enabled an empirical X-ray of the corpus's statistical structure over the strictly legible subset (`687` deduplicated documents and `8,007` legible chunks):

- **Technical glossary and conceptual self-reference:** the frozen vocabulary comprises **70 key concepts** (**46** coined or codified by the author and **62** in the public canonical core, whose most frequent coined term accumulates **1,853 mentions**), alongside **119 distinctive multi-word collocations** in the canonical core (`103` across the full corpus). Aggregate coined-vocabulary density reaches **6.90 mentions per 1,000 words** (`11,036` total mentions on legible text), revealing a highly self-referential idiolect.
- **Extreme Pareto and minimal reading path:** **80%** of all `14,705` conceptual mentions are concentrated in just **6.99% of documents** (`48/687`), with a **Gini index of 0.9001** (`50%` reside in only `11` documents). This extreme skew explains why greedy set cover covers `≥ 90%` (`63/70`) of the entire technical vocabulary by reading just **4 documents** out of `690` (**3** for `≥ 80%`, **6** for `≥ 95%`, and **8** for **100%**).
- **Simpson's Paradox in lexical richness (MTLD):** global lexical diversity on legible text reaches **MTLD = 318.34** (`MATTR-500 = 0.6895`). Looking at the aggregate series of documents with verified publication dates (`2012–2022`), a steep linear decline appears (**−27.43 points/year**, $\rho = -0.8214$, $p = 0.0234$). Once stratified by technical format, however, the effect reverses: the blog archive (`2012–2014`) exhibits an MTLD of **450.18** with an **upward** trend (`402.01 → 407.13 → 536.09`, slope **+67.04/year**), whereas forum threads (`2019–2022`, multi-participant colloquial dialogue) register **220.12** (slope `−6.69/year`), and expository/narrative formats remain high (**Static website = 354.65**, **Long-form books = 332.72**, **Third-party archive = 253.19**). The apparent temporal decline was a medium-migration artifact.
- **Co-occurrence topology and true redundancy:** the chunk-level co-occurrence graph (threshold `≥ 3` co-occurrences) links all **70 nodes** via **850 edges** (density **0.352**, mean degree **24.29**, **2** connected components, chunk↔document rank correlation $\rho = 0.893$). Meanwhile, true semantic redundancy across the `8,007` legible chunks is only **8.04%** with a non-adjacent neighbor at `cos > 0.85` (**4.37%** at `> 0.90`)—a dense, low-repetition corpus.
- **Semantic landscape and 6 thematic clusters:** deterministic K-Means clustering on L2-normalized embeddings (`k = 6`, peak cosine silhouette `0.0921` across a `k=6..10` sweep) partitions the `8,007` legible chunks into six crisp themes: *Core theory & practical methodology* (`28.25%`), *Interpersonal dialogue & affective life* (`23.27%`), *Long-form narrative & existential reflection* (`17.42%`), *Social essays, family & culture* (`17.05%`), *Short posts, web links & commentary* (`12.24%`), and *Discussion thread indexes & metadata* (`1.77%`).

![Minimal reading path](assets/field_study/minimal_reading_path.png)

![MTLD lexical richness and knowledge Pareto curve](assets/field_study/lexical_richness_and_pareto.png)

![Cumulative concept emergence curve](assets/field_study/concept_birth_curve.png)

![Evolution of the 6 generic thematic clusters](assets/field_study/topic_clusters_evolution.png)

![2D semantic landscape of the corpus](assets/field_study/semantic_map.png)

*Deterministic UMAP projection (`n_neighbors=15`, `min_dist=0.1`, metric `cosine`, `random_state=42`, converged in 43.08 s) over all 8,007 legible chunks, colored strictly by technical format with zero term labels.*

---

## 5. Field Lessons: Why the Engine Has Its Current Architecture

Every architectural safeguard in `scriptorium-mcp` ([`docs/DESIGN.md`](DESIGN.md)) traces directly to a measured failure in this corpus:

### Lesson 1 — Forensic Double-Mojibake Uncovered by Vector Redundancy
Auditing the **288 cached HTML files** (**68.70 MB**) produced an honest surprise that refuted our initial hypothesis: **288 of 288** were already UTF-8 (**0 files** required web encoding conversion), so the web normalizer acted purely as a preventive guardrail.

Yet when we ran the semantic redundancy metric over all **14,437 deduplicated chunks**, an unexplained alarm went off: **48.93%** of chunks appeared to have a near-duplicate at `cos > 0.85` (and **46.88%** at `cos > 0.90`). The post-mortem uncovered the true root cause: in the separate e-book connector, **3 long-form volumes** originally encoded in `cp1251` underwent permissive UTF-8 decoding that replaced invalid byte sequences with the replacement character `U+FFFD` (UTF-8 bytes `EF BF BD`), and those three bytes were subsequently re-decoded as `cp1251`.

The result was **2,964,415 substitution triplets**, equivalent to **589,033 words** (`26.5%` of the clean corpus) and **6,430 chunks** collapsed onto a single near-identical vector (`cos > 0.999`). Because those triplets are valid codepoints in the target codepage, they flew straight past naive `U+FFFD` counters. Once isolated, real redundancy dropped by **40.89 percentage points**, from **48.93%** down to **8.04%**.

![HTML-to-Markdown compression and forensic encoding audit](assets/field_study/encodings_and_html_ratio.png)

**Architectural consequence:** every documentary pipeline needs two mandatory gates: (a) strict encoding validation (banning silent `errors="replace"`) across both web HTML and e-book connectors, and (b) post-indexing vector-density diagnostics to flag anomalous `cos > 0.99` collapse clusters.

### Lesson 2 — Silent Embedding Mismatch and Duplication in Prototype v0
In the initial prototype, the ingestion script defaulted to an English monolingual model (`all-MiniLM-L6-v2`) while the query script loaded a multilingual model (`paraphrase-multilingual-MiniLM-L12-v2`). Moreover, repeated runs without deterministic IDs accumulated duplication (`~41%` repeated texts) and bloated disk usage to **449.80 MB**. Unifying a single multilingual model, enforcing hash-based deterministic chunk IDs, and attaching exact character offsets + `sha256` brought the index down to **287.59 MB** and achieved **100% citation verifiability**.

### Lesson 3 — Real HTML→Markdown Compression (12.01% Useful Text) and Reliable Metadata
Cross-checking the **207 documents matched to raw HTML** (`204` unique HTML files = **54.55 MB**) against their resulting Markdown (**6.55 MB**) showed that only **12.01%** of downloaded bytes were useful text (**12.77%** across the `149` clean docs / `146` unique HTML files); nearly **88%** was templates, menus, and markup. We also caught two subtle metadata bugs: hardcoding a single language in the scraper masked documents in other languages, and two-character technical acronyms triggered false positives against grammatical suffixes until strict Unicode word boundaries were enforced in regular expressions.

### Lesson 4 — Separating Published Dates from Archive Upper Bounds and Controlling Simpson's Paradox
Mixing explicit publication dates (**11 years** in this corpus) with first recorded web-archive snapshots (**13 years**) distorts conclusions about when a work was drafted. Even when restricting strictly to verified publication dates, omitting format stratification induces the **Simpson's Paradox** observed in MTLD (`−27.43/year` aggregate vs. `+67.04/year` in the blog archive). Metadata schemas must always preserve both `date_source` and `technical_format`.

### Lesson 5 — Disk and Memory Economics of a Local Dense Index
Even after deduplication, storing 384-dimensional vectors and HNSW graphs expands disk footprint by **8.1×** over plain text (**287.59 MB** index), yet at **1,255.94 MB** peak RAM and **~9.4 minutes** of local CPU build time, deploying on a personal workstation with zero cloud dependencies is completely practical.

---

## 6. Bridge to the Public Auditable Proof (`scriptorium-mcp` M4)

This field study preserves the confidentiality of a real research commission and therefore publishes only aggregates, methodology, and anonymized visualizations. Every safeguard learned here—lossless strict encoding ingestion, forensic vector-anomaly detection, dense + BM25 hybrid retrieval, strict temporal provenance separation, and deterministic citation verification via `sha256` + `char_start:char_end`—forms the core of **`scriptorium-mcp`**, a local-first, retrieval-only MCP server.

So that any engineer or researcher can audit every claim end-to-end on real open text, **Milestone M4** of `scriptorium-mcp` runs this exact pipeline and test battery over a public-domain bilingual corpus (**Anton Chekhov**), reproducible locally, with a synthetic legacy-encoding benchmark and character-exact verifiable citations.
