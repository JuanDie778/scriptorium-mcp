"""Unit tests for URL canonicalization, language detection, HTML-to-MD, and frontmatter I/O."""

from __future__ import annotations

import hashlib

from scriptorium.ingest.html_to_md import (
    HTMLToMarkdownNormalizer,
    detect_language,
    normalize_url,
    parse_markdown_file,
)


def test_normalize_url_strips_tracking_fragments_and_normalizes_slashes() -> None:
    url_a = "HTTPS://Example.ORG:443/archive/story/?utm_source=x&b=2&fbclid=abc&a=1#section2"
    url_b = "https://example.org/archive/story?a=1&b=2"
    assert normalize_url(url_a) == url_b
    assert normalize_url("http://example.org:80/") == "http://example.org/"
    assert normalize_url("http://example.org") == "http://example.org/"


def test_detect_language_multilingual_and_short_fallback() -> None:
    en_text = (
        "It was said that a new person had appeared on the sea-front: "
        "a lady with a little dog who walked along the promenade."
    )
    ru_text = (
        "Говорили, что на набережной появилось новое лицо: дама с собачкой. "
        "Дмитрий Дмитрич Гуров прожил в Ялте уже две недели."
    )
    assert detect_language(en_text) == "en"
    assert detect_language(ru_text) == "ru"
    # Short fallback (<20 alpha chars)
    assert detect_language("Привет мир") == "ru"
    assert detect_language("Hello world") == "en"
    assert detect_language("12345") == "und"


def test_html_to_md_strips_wayback_boilerplate_uses_atx_and_extracts_pubdate() -> None:
    html = """<!doctype html>
    <html>
    <head>
      <title>The Lady with the Dog</title>
      <meta property="article:published_time" content="1899-12-01T00:00:00Z">
    </head>
    <body>
      <div id="wm-ipp-base"><div class="wm-nav">Wayback Machine Toolbar Noise</div></div>
      <nav><ul><li>Home</li><li>About</li></ul></nav>
      <script>console.log("ignore me");</script>
      <article>
        <h1>The Lady with the Dog</h1>
        <h2>Chapter I</h2>
        <p>It was said that a new person had appeared on the sea-front: a lady with a little dog.
        Dmitri Dmitritch Gurov, who had by then been a fortnight at Yalta, and so was fairly at
        home there, had begun to take an interest in new arrivals. Sitting in Verney's pavilion,
        he saw, walking on the sea-front, a fair-haired young lady of medium height, wearing a
        beret; a white Pomeranian dog was running behind her.</p>
      </article>
      <footer>Copyright Archive Footer</footer>
    </body>
    </html>"""

    normalizer = HTMLToMarkdownNormalizer(min_words=20)
    doc = normalizer.normalize_html(
        html,
        source_url="https://example.org/stories/lady/?utm_medium=email",
        encoding_detected="utf-8",
        raw_bytes_len=len(html.encode("utf-8")),
    )

    assert doc.normalized_url == "https://example.org/stories/lady"
    assert doc.title == "The Lady with the Dog"
    assert doc.lang == "en"
    assert doc.is_stub is False
    assert doc.date_value == "1899-12-01"
    assert doc.date_source == "published"
    assert "Wayback Machine Toolbar Noise" not in doc.markdown
    assert "console.log" not in doc.markdown
    assert "Copyright Archive Footer" not in doc.markdown
    assert "# The Lady with the Dog" in doc.markdown
    assert "## Chapter I" in doc.markdown
    assert doc.content_hash == hashlib.sha256(doc.markdown.encode("utf-8")).hexdigest()


def test_stub_filtering_flags_short_documents() -> None:
    html = "<html><body><h1>Note</h1><p>Just five words right here.</p></body></html>"
    normalizer = HTMLToMarkdownNormalizer(min_words=50)
    doc = normalizer.normalize_html(
        html,
        source_url="https://example.org/stub",
        encoding_detected="utf-8",
        raw_bytes_len=len(html.encode("utf-8")),
    )
    assert doc.is_stub is True
    assert doc.word_count < 50


def test_markdown_frontmatter_roundtrip_preserves_exact_hash() -> None:
    normalizer = HTMLToMarkdownNormalizer(min_words=5)
    body = "# Заголовок\n\nПервый абзац с кириллицей.\n\n## Раздел 2\n\nВторой абзац."
    doc = normalizer.normalize_text(
        body,
        source_url="https://example.org/ru/story",
        encoding_detected="cp1251",
        raw_bytes_len=len(body.encode("cp1251")),
        title="Заголовок",
        date_value="1899",
        date_source="published",
        technical_format="book",
    )
    rendered = doc.to_markdown_file()
    meta, parsed_body = parse_markdown_file(rendered)
    assert parsed_body == doc.markdown
    assert hashlib.sha256(parsed_body.encode("utf-8")).hexdigest() == doc.content_hash
    assert meta["doc_id"] == doc.doc_id
    assert meta["date_source"] == "published"
    assert meta["date_value"] == "1899"
    assert meta["technical_format"] == "book"


def test_normalize_url_preserves_embedded_wayback_scheme() -> None:
    wb = "https://web.archive.org/web/20050101000000id_/https://example.org/old/?utm_source=x"
    assert normalize_url(wb) == "https://web.archive.org/web/20050101000000id_/https://example.org/old"


def test_html_to_md_preserves_non_wayback_wm_substring_classes_and_escapes_h1() -> None:
    html = """<html><head><title><span>Meta</span> Guide</title></head><body>
    <header><h1>Fixing &lt;meta&gt; and &lt;b&gt;charset&lt;/b&gt; tags</h1></header>
    <main><article class="newm-article">
      <p>This is a long article paragraph explaining HTML charset headers and archival
      normalization across legacy Russian encodings so readability selects this article cleanly.</p>
      <p>Second paragraph confirms elements with class newm-article are not stripped as Wayback
      toolbar wrappers while literal tag strings inside headings remain escaped.</p>
    </article></main></body></html>"""
    normalizer = HTMLToMarkdownNormalizer(min_words=10)
    doc = normalizer.normalize_html(
        html,
        source_url="https://example.org/newm",
        encoding_detected="utf-8",
        raw_bytes_len=len(html.encode("utf-8")),
    )
    assert doc.title == "Meta Guide"
    assert "newm-article are not stripped" in doc.markdown
    assert "# Fixing <meta> and <b>charset</b> tags" in doc.markdown
