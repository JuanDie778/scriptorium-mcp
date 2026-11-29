# Scriptorium (`scriptorium-mcp`)

[English](README.md) | **Español**

[![CI](https://github.com/JuanDie778/scriptorium-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/JuanDie778/scriptorium-mcp/actions/workflows/ci.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![MCP Read-Only Server](https://img.shields.io/badge/MCP-Read--Only_Server-0ea5e9)](docs/DESIGN.md)

> **Convierte archivos web y documentales multilingües desordenados en evidencia citable para tus agentes de IA — local-first, sin GPU.**

Scriptorium (`scriptorium-mcp`) es un motor de conocimiento abierto, exclusivamente de recuperación (*retrieval-only*) sobre Model Context Protocol (MCP), diseñado para investigadores, analistas y creadores de agentes que necesitan un asistente dedicado y verificable sobre un corpus histórico, literario o web concreto.

![Demo en vivo de Scriptorium MCP — Recuperación cross-lingual EN a RU, verificación SHA-256 y extracción multi-eje en CPU](docs/assets/demo/mcp_demo.gif)

*Llamadas reales por `stdio` a `scriptorium-mcp serve` sobre `chekhov_bilingual_v1` (`16` obras, `989` chunks) ejecutándose en CPU local (`paraphrase-multilingual-MiniLM-L12-v2`, `$0` en APIs de inferencia). También disponible en [MP4 1080p](docs/assets/demo/mcp_demo.mp4) y [Poster PNG](docs/assets/demo/mcp_demo_poster.png).*

> [!NOTE]
> **Desambiguación:** Scriptorium (`scriptorium-mcp`) es un motor MCP de recuperación para archivos web y documentales. **No está afiliado a eScriptorium** (la plataforma de OCR/HTR para reconocimiento de escritura manuscrita).

---

## Cuándo usar Scriptorium (frente a NotebookLM y Agentes Web)

**El punto de inflexión:** Para `< 5` páginas web vivas, un agente web en un solo prompt es más rápido; para `5–30` PDFs o URLs públicas y limpias, **NotebookLM** suele ser mejor opción. Usa **Scriptorium** cuando tu proyecto cruce cualquiera de estos umbrales:
- **Escala y heterogeneidad:** `50–1,000+` capturas HTML sucias, libros electrónicos largos o formatos mixtos.
- **Fricción archivística:** Sitios caídos recuperables solo vía **Wayback Machine** o codificaciones legacy (`windows-1251`, `koi8-r`, `.fb2.zip`).
- **Privacidad estricta y `$0` coste API:** Ejecución 100% en CPU local sin subir documentos a nubes de terceros.
- **Auditabilidad cero-alucinaciones:** Cada cita debe respaldarse con un hash `sha256` determinista y offsets exactos `char_start:char_end`.
- **Flujos programáticos con agentes:** Tu agente de código o investigación necesita herramientas MCP estructuradas de solo lectura (`search`, `get_source`, `extract_axes`).

| Capacidad | Agente Web (un prompt) | NotebookLM | Scriptorium (`scriptorium-mcp`) |
|---|---|---|---|
| **Tamaño y estado del corpus** | `< 5` webs activas | `5–30` PDFs / URLs públicos limpios | `50–1,000+` archivos web y libros sucios |
| **Encodings legacy y Wayback** | Falla en URLs caídas / mojibake | Asume UTF-8 / texto limpio | Estricto `cp1251`/`koi8-r`/`.fb2.zip` + CDX `id_` |
| **Verificabilidad de citas** | Solo URL (sin prueba de span) | Fragmentos en UI (sin hash) | **Determinista: `sha256` + `char_start:char_end`** |
| **Privacidad y coste de inferencia** | Envía contexto a LLM en nube | Sube el corpus a la nube de Google | **100% CPU local · `$0` coste API** |
| **Control cross-lingual y acrónimos** | Depende del prompt | Q&A integrado, ranking opaco | **RRF híbrido + stopwords por idioma + acrónimos Unicode** |
| **Integración con agentes (MCP)** | Integrado en chat | Interfaz web cerrada (sin MCP) | **4 herramientas MCP solo lectura (`stdio`)** |

---

## Cómo funciona en 3 pasos

1. **Ingesta e indexa en local una sola vez:** Ejecuta `scriptorium-mcp ingest` y `scriptorium-mcp index` sobre tu configuración (o prueba de extremo a extremo con `uv run scriptorium-mcp demo` sobre el corpus público de Chéjov).
2. **Conecta tu cliente MCP con 6 líneas de JSON:** Añade `scriptorium-mcp serve` en Antigravity, Claude Code, Cursor o cualquier host compatible con MCP (ver [Conectar a un host MCP](#conectar-a-un-host-mcp)).
3. **Pregunta en tu idioma y verifica cada cita:** Tu agente busca entre escrituras distintas (`search`), inspecciona el contexto circundante (`get_source`) y comprueba cada afirmación frente a `sha256` y offsets exactos — sin inventar prosa.

---

## ¿Por qué Scriptorium? (Manifiesto y salvaguardas de ingeniería)

La mayoría de pipelines RAG estándar asumen PDFs limpios en UTF-8 y generan respuestas libres sin prueba documental. La investigación archivística real impone restricciones mucho más duras:

1. **Corpora sucios, legacy y multilingües:** Las fuentes primarias viven en codificaciones antiguas (`windows-1251`, `koi8-r`), plantillas HTML (`~88%` de ruido en capturas web reales), sitios caídos preservados solo en Wayback Machine e idiomas fuera de la fluidez nativa del investigador.
2. **Tolerancia cero a la corrupción silenciosa o citas fabricadas:** Un agente de IA que analiza fuentes primarias debe devolver evidencia verificable por máquina, no resúmenes sin fundamento ni fragmentos corruptos.

Scriptorium resuelve esto en hardware CPU estándar (`$0` en APIs de inferencia) mediante **dos pilares centrales** y **seis salvaguardas probadas en campo**:

- **ETL local-first resiliente:** Normaliza codificaciones legacy y archivos multiformato a Markdown UTF-8 limpio bajo gobernanza explícita de memoria (`ResourceGuard`).
- **Citas deterministas verificables:** Cada chunk indexado conserva `doc_id`, `source_url`, `heading_path`, `lang`, offsets exactos `char_start:char_end`, procedencia temporal (`date_value`, `date_source`, `technical_format`) y el digest `sha256` del documento normalizado (`content_hash`). El motor **nunca genera prosa**: devuelve evidencia verificada para que el agente anfitrión (Antigravity, Claude Code, Cursor) sintetice la respuesta.

### Seis salvaguardas probadas en campo (`docs/DESIGN.md § 5.4`)
- **Guarda estricta de encoding y doble mojibake:** Prohíbe `errors="replace"` silencioso en conectores HTML, texto y e-books, y detecta tripletas `U+FFFD` re-decodificadas antes de indexar.
- **Detección automática de idioma y control de duplicados:** Infiere `lang` desde el contenido normalizado, filtra *stubs* configurables y deduplica por `content_hash` y `normalized_url`.
- **Procedencia temporal y estratificación por formato:** Separa fechas verificadas `published` de cotas superiores `first_seen_archive` y etiqueta `technical_format` para evitar distorsiones cronológicas.
- **Contrato duro de embeddings y `chunk_id` deterministas:** Persiste modelo, dimensiones y métrica en el manifiesto del corpus, rechazando consultas incompatibles y evitando vectores duplicados.
- **Auditoría post-indexación de anomalías vectoriales:** Detecta clústeres colapsados no adyacentes (`cos > 0.99`) provocados por texto corrupto o *boilerplate*.
- **BM25 consciente del idioma y límites de palabra Unicode:** Elimina *stopwords* del idioma de la consulta en búsqueda léxica y exige límites Unicode estrictos sensibles a mayúsculas en acrónimos cortos.

---

## Arquitectura

```mermaid
flowchart LR
    subgraph CLI["CLI (Ingesta controlada por humano)"]
        W["connectors/web<br/>robots.txt + delay + caché"]
        A["connectors/wayback"]
        F["connectors/files<br/>HTML, TXT, MD, EPUB, FB2"]
    end
    W --> N["ingest/encoding<br/>decodificación estricta + guarda mojibake"]
    A --> N
    F --> N
    N --> M["ingest/html_to_md<br/>Markdown + lang + dedup"]
    M --> C["index/chunker<br/>jerárquico + offsets + sha256"]
    C --> V[("ChromaDB<br/>denso multilingüe")]
    C --> B[("BM25<br/>stopwords + léxico")]
    V --> R["retrieve/hybrid<br/>fusión RRF"]
    B --> R
    R --> S["mcp/server<br/>solo lectura"]
    S --> H["Host Agent<br/>Antigravity, Claude Code, Cursor"]
    R --> E["evaluate/<br/>benchmarks y puerta de anomalías"]
```

---

## Interfaz MCP (solo lectura)

La ingestión se ejecuta exclusivamente desde la CLI bajo control humano para respetar `robots.txt`, límites de tasa y topes de RAM. El servidor MCP expone cuatro herramientas de solo lectura:

| Herramienta | Entradas | Propósito |
|---|---|---|
| `list_corpora` | — | Lista corpora indexados, conteos de documentos/chunks, idiomas y contrato de embeddings. |
| `search` | `query, corpus, k=8, mode="hybrid", lang?` | Ejecuta recuperación híbrida (BM25 + denso RRF), densa o léxica devolviendo chunks puntuados y citas. |
| `get_source` | `chunk_id \| doc_id, window=200` | Obtiene la subcadena normalizada exacta (`±window` caracteres) y metadatos completos antes de citar. |
| `extract_axes` | `corpus, axes, k=5` | Recuperación estructurada sobre ejes conceptuales o analíticos definidos en YAML, lista o diccionarios. |

Se incluye una *skill* complementaria para agentes en [`skills/scriptorium/SKILL.md`](skills/scriptorium/SKILL.md).

---

## Evidencia en dos capas y benchmarks

Scriptorium separa **por qué existe la arquitectura** (fricción archivística real medida en producción) de **cómo cualquiera puede auditarla de extremo a extremo** (un benchmark abierto en dominio público):

### Capa 1 — Estudio de campo real (anonimizado)
Scriptorium nació en un encargo de investigación documental sobre colecciones multiformato, predominantemente en escritura no latina, con URLs caídas y fallos de codificación heredados. Cada salvaguarda de [`docs/DESIGN.md`](docs/DESIGN.md) responde a incidentes medidos en ese encargo (incluyendo doble mojibake silencioso en e-books, espacios vectoriales mezclados y sesgo temporal entre archivo y publicación).
- **Estudio publicado:** Consulta el estudio completo en inglés y sus 10 gráficos empíricos en [`docs/field_study.md`](docs/field_study.md) (159 métricas auditadas independientemente y verificadas sin fugas de privacidad).

### Capa 2 — Benchmark reproducible en dominio público (`chekhov_bilingual_v1`)
> [!TIP]
> **Publicado y reproducible (Hito M4):** Los resultados completos en CPU sobre 16 relatos paralelos ruso/inglés de Antón Chéjov (**Wikisource RU** con `oldid` fijado + **Project Gutenberg EN** traducido por Constance Garnett, 989 chunks, 32 consultas curadas) están publicados en [`docs/benchmarks.md`](docs/benchmarks.md). Reprodúcelo en local con `uv run scriptorium-mcp demo` (`$0` coste API).

| Dimensión del benchmark | Métrica | Comparativa con baselines | Resultado observado (`chekhov_bilingual_v1`) |
|---|---|---|---|
| **Calidad de recuperación** | `Recall@5`, `Recall@10`, `MRR@10` | Solo BM25 (`62.5%` Doc R@5 / `0.6042` MRR@10) vs. Solo Denso (`93.8%` / `0.8617`) vs. **Híbrido RRF (`k=60`)** | **Híbrido: `96.9%` Doc R@5, `0.9531` Doc MRR@10, `90.6%` Passage R@10, `0.7970` Passage MRR@10** (`91.7%` Cross-Lingual EN→RU Doc R@5 / `83.3%` Passage R@5 frente a `0.0%` BM25) |
| **Verificabilidad de citas** | Tasa determinista de coincidencia `sha256` y span | Objetivo: `100%` spans verificables + auditoría Gate 5 `cos > 0.99` | **`100.0%`** (`989/989` chunks del corpus + `1190/1190` aciertos en vivo; `0` anomalías Gate 5) |
| **Resiliencia ETL y mojibake** | Tasa de recuperación exacta, CER y recall doble mojibake | UTF-8 ingenuo (`25.0%` exacto, `0.464` CER) vs. `<meta>`+`chardet` (`37.5%` exacto, `0.363` CER) vs. Scriptorium | **`100.0%` recuperación exacta, `0.000000` CER, `100.0%` recall doble mojibake, `0.0%` falsas cuarentenas** |
| **Eficiencia en hardware** | Pico RSS, latencia en CPU y huella en disco | Solo CPU local (`paraphrase-multilingual-MiniLM-L12-v2`), `$0.00` coste API | **Latencia cálida híbrida `46.27 ms` p50 (`52.60 ms` p90), pico RSS `1435.9 MB`, índice en disco `16.38 MB` (`18.18x`)** |

---

## Inicio rápido

Requiere Python `3.11–3.13` y [`uv`](https://docs.astral.sh/uv/).

```bash
# Instalar dependencias (Python 3.12 fijado vía .python-version)
uv sync --dev

# Inspeccionar CLI y validar configuración de ejemplo
uv run scriptorium-mcp --help
uv run scriptorium-mcp version
uv run scriptorium-mcp validate-config configs/example.yaml

# Ejecutar el demo bilingüe reproducible de Chéjov y benchmark CPU ($0 coste API)
uv run scriptorium-mcp demo --output-json data/corpora/chekhov_bilingual_v1/benchmark_report.json

# Ejecutar linter y tests unitarios offline
uv run ruff check .
uv run pytest -v
```

### Conectar a un host MCP

Configura tu cliente MCP (Antigravity, Claude Code, Cursor, etc.) para lanzar el servidor `stdio` de solo lectura desde el repositorio clonado:

```json
{
  "mcpServers": {
    "scriptorium": {
      "command": "uv",
      "args": ["--directory", "/ruta/a/scriptorium-mcp", "run", "scriptorium-mcp", "serve"]
    }
  }
}
```

*(Una vez publicado en PyPI, se simplifica a `"command": "uvx", "args": ["scriptorium-mcp", "serve"]`.)*

---

## Hoja de ruta

- [x] **M0 — Andamiaje:** Estructura de paquete, contratos `Citation` y `Chunk`, validación de configuración, esqueleto MCP de solo lectura, `pytest` y CI en GitHub Actions.
- [x] **M0.5 — Alineación narrativa y blueprint M1:** Narrativa en dos capas, contratos de procedencia `Citation`/`CorpusInfo`, seis puertas de ingeniería, [`docs/M1_PLAN.md`](docs/M1_PLAN.md) y CI con Node 24.
- [x] **M1 — Ingestión resiliente:** Conectores `files`, `web` y `wayback`, `ResourceGuard` por RSS de proceso, decodificación estricta + guarda de doble mojibake, conversor HTML→Markdown y benchmark ETL CER.
- [x] **M2 — Indexación y recuperación híbrida:** Chunker jerárquico con offsets exactos (`chunk_id` por hash), contrato duro de embeddings, ChromaDB + `bm25s` con *stopwords*, fusión RRF, detección de anomalías vectoriales y 100% de verificabilidad.
- [x] **M3 — Integración MCP completa:** Ejecución extremo a extremo sobre corpora persistidos + verificación con `SKILL.md`.
- [x] **M4 — Evaluación reproducible y demo:** `scriptorium-mcp demo` (`chekhov_bilingual_v1`), *golden set* monolingüe y cross-lingual de 32 consultas y benchmarks en CPU publicados ([`docs/benchmarks.md`](docs/benchmarks.md)).
- [ ] **M5 — Extensiones Post-MVP:** Conectores genéricos de foros (phpBB/SMF) y blogs, suite opcional de fidelidad LLM-as-a-Judge y protocolo publicado de ahorro de tiempo.

Consulta [`docs/DESIGN.md`](docs/DESIGN.md) para la especificación técnica y [`docs/M1_PLAN.md`](docs/M1_PLAN.md) para el plan de implementación de M1.

---

## Licencia

Licenciado bajo [Apache License 2.0](LICENSE).
