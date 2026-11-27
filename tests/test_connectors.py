"""Offline unit/integration tests for files, web, and wayback connectors."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import httpx

from scriptorium.connectors.files import LocalFileConnector
from scriptorium.connectors.wayback import WaybackConnector
from scriptorium.connectors.web import WebConnector
from scriptorium.core.config import ScrapingConfig
from scriptorium.ingest.html_to_md import HTMLToMarkdownNormalizer

RU_PARAGRAPH = (
    "Говорили, что на набережной появилось новое лицо: дама с собачкой. "
    "Дмитрий Дмитрич Гуров, проживший в Ялте уже две недели и привыкший тут, "
    "тоже стал интересоваться новыми лицами. Сидя в павильоне у Верне, он видел, "
    "как по набережной прошла молодая дама, невысокого роста блондинка, в берете; "
    "за нею бежал белый шпиц."
)

EN_PARAGRAPH = (
    "It was said that a new person had appeared on the sea-front: a lady with a little dog. "
    "Dmitri Dmitritch Gurov, who had by then been a fortnight at Yalta, and so was fairly at "
    "home there, had begun to take an interest in new arrivals. Sitting in Verney's pavilion, "
    "he saw walking on the sea-front a fair-haired young lady wearing a beret."
)


def _make_fb2_xml(text: str, encoding_decl: str = "windows-1251") -> str:
    return (
        f'<?xml version="1.0" encoding="{encoding_decl}"?>'
        '<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">'
        "<description><title-info>"
        "<book-title>Дама с собачкой</book-title>"
        '<date value="1899">1899</date>'
        "</title-info></description>"
        "<body><section><title><p>Глава I</p></title>"
        f"<p>{text}</p>"
        "</section></body></FictionBook>"
    )


def _make_epub(path: Path, xhtml_bytes: bytes, title: str = "Chekhov Stories") -> None:
    container_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" '
        'media-type="application/oebps-package+xml"/></rootfiles></container>'
    )
    opf_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"<dc:title>{title}</dc:title><dc:date>1917-01-01</dc:date>"
        "</metadata>"
        "<manifest>"
        '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
        "</manifest>"
        '<spine><itemref idref="ch1"/></spine>'
        "</package>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        zf.writestr("OEBPS/ch1.xhtml", xhtml_bytes)


def test_local_file_connector_handles_html_md_fb2_zip_epub_and_quarantines_mojibake(
    tmp_path: Path,
) -> None:
    # 1. Mislabeled cp1251 HTML
    html = (
        '<html><head><meta charset="utf-8"><title>Чехов HTML</title></head>'
        f"<body><h1>Рассказ</h1><p>{RU_PARAGRAPH}</p></body></html>"
    )
    (tmp_path / "story.html").write_bytes(html.encode("cp1251"))

    # 2. Clean UTF-8 Markdown
    (tmp_path / "notes.md").write_text(f"# Notes\n\n{EN_PARAGRAPH}\n", encoding="utf-8")

    # 3. Clean cp1251 .fb2.zip
    fb2_clean = _make_fb2_xml(RU_PARAGRAPH, encoding_decl="windows-1251").encode("cp1251")
    with zipfile.ZipFile(tmp_path / "clean_book.fb2.zip", "w") as zf:
        zf.writestr("clean_book.fb2", fb2_clean)

    # 4. Double-mojibake corrupted .fb2.zip (must be quarantined by Gate 1)
    corrupted_text = RU_PARAGRAPH.encode("cp1251").decode("utf-8", errors="replace").encode("utf-8")
    double_mojibake = corrupted_text.decode("cp1251")
    fb2_bad = _make_fb2_xml(double_mojibake, encoding_decl="utf-8").encode("utf-8")
    with zipfile.ZipFile(tmp_path / "corrupt_book.fb2.zip", "w") as zf:
        zf.writestr("corrupt_book.fb2", fb2_bad)

    # 5. Clean EPUB
    ch1_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        "<html><body><h2>Chapter One</h2>"
        f"<p>{EN_PARAGRAPH}</p></body></html>"
    ).encode()
    _make_epub(tmp_path / "stories.epub", ch1_xhtml)

    # 6. Corrupted EPUB (must be quarantined)
    bad_xhtml = f"<html><body><p>{double_mojibake}</p></body></html>".encode()
    _make_epub(tmp_path / "corrupt.epub", bad_xhtml, title="Broken Book")

    connector = LocalFileConnector(html_normalizer=HTMLToMarkdownNormalizer(min_words=10))
    outcome = connector.ingest_path(tmp_path)

    assert len(outcome.errors) == 0
    assert len(outcome.quarantined) == 2
    assert len(outcome.documents) == 4

    by_format = {}
    for doc in outcome.documents:
        by_format.setdefault(doc.technical_format, []).append(doc)
    assert len(by_format["book"]) == 2
    assert len(by_format["local_file"]) == 2

    fb2_doc = next(d for d in outcome.documents if d.source_url.endswith("clean_book.fb2.zip"))
    assert fb2_doc.encoding_detected == "cp1251"
    assert fb2_doc.lang == "ru"
    assert fb2_doc.date_value == "1899"
    assert fb2_doc.date_source == "published"
    assert "## Глава I" in fb2_doc.markdown

    epub_doc = next(d for d in outcome.documents if d.source_url.endswith("stories.epub"))
    assert epub_doc.title == "Chekhov Stories"
    assert epub_doc.date_value == "1917-01-01"
    assert epub_doc.date_source == "published"
    assert "## Chapter One" in epub_doc.markdown


def test_web_connector_robots_retries_cache_and_dedup(tmp_path: Path) -> None:
    calls: dict[str, int] = {}
    sleeps: list[float] = []

    ru_html = (
        '<html><head><meta charset="utf-8"><title>Yalta</title></head>'
        f"<body><h1>Дама с собачкой</h1><p>{RU_PARAGRAPH}</p></body></html>"
    ).encode("cp1251")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls[url] = calls.get(url, 0) + 1
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")
        if url.endswith("/story"):
            if calls[url] == 1:
                return httpx.Response(503, text="Temporary Unavailable")
            return httpx.Response(
                200,
                content=ru_html,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        if url.endswith("/mirror"):
            return httpx.Response(
                200,
                content=ru_html,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        return httpx.Response(404, text="Not Found")

    transport = httpx.MockTransport(handler)
    scraping = ScrapingConfig(
        politeness_delay_sec=0.2,
        retry_attempts=2,
        respect_robots_txt=True,
        cache_dir=str(tmp_path / "cache"),
        raw_dir=str(tmp_path / "raw"),
    )

    connector = WebConnector(
        scraping,
        html_normalizer=HTMLToMarkdownNormalizer(min_words=10),
        transport=transport,
        sleep_fn=sleeps.append,
    )
    outcome = connector.ingest_urls(
        [
            "https://example.org/private/secret",
            "https://example.org/story",
            "https://example.org/story?utm_source=newsletter",  # duplicate normalized_url
            "https://example.org/mirror",  # identical content_hash
        ]
    )

    assert outcome.skipped_robots == ["https://example.org/private/secret"]
    assert outcome.duplicate_urls == 1
    assert outcome.duplicate_hashes == 1
    assert len(outcome.documents) == 1
    assert outcome.documents[0].encoding_detected == "cp1251"
    assert outcome.documents[0].lang == "ru"
    assert calls["https://example.org/story"] == 2  # 503 then 200
    assert len(sleeps) >= 1

    # Second run with offline_cache_only=True must succeed with ZERO extra HTTP requests.
    calls_before = dict(calls)
    offline_connector = WebConnector(
        scraping,
        html_normalizer=HTMLToMarkdownNormalizer(min_words=10),
        transport=transport,
        sleep_fn=sleeps.append,
        offline_cache_only=True,
    )
    cached_outcome = offline_connector.ingest_urls(["https://example.org/story"])
    assert len(cached_outcome.documents) == 1
    assert calls == calls_before


def test_wayback_connector_id_modifier_cdx_provenance_and_cache(tmp_path: Path) -> None:
    requested_urls: list[str] = []
    sleeps: list[float] = []
    now_clock = [100.0]

    def fake_monotonic() -> float:
        return now_clock[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now_clock[0] += sec

    page_html = (
        "<html><head><title>Archived Story</title></head>"
        f"<body><h1>Archived Story</h1><p>{EN_PARAGRAPH}</p></body></html>"
    ).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        if "/cdx/search/cdx" in url:
            body = json.dumps(
                [
                    ["urlkey", "timestamp", "original", "mimetype", "statuscode"],
                    [
                        "org,example)/old",
                        "20040615123000",
                        "https://example.org/old",
                        "text/html",
                        "200",
                    ],
                ]
            )
            return httpx.Response(200, text=body, headers={"content-type": "application/json"})
        if "/web/20050101000000id_/https://example.org/old" in url:
            return httpx.Response(200, content=page_html, headers={"content-type": "text/html"})
        return httpx.Response(404, text="Not Found")

    transport = httpx.MockTransport(handler)
    scraping = ScrapingConfig(
        politeness_delay_sec=0.1,  # Wayback must still enforce minimum 1.5s CDX delay
        cache_dir=str(tmp_path / "cache"),
        raw_dir=str(tmp_path / "raw"),
    )

    connector = WaybackConnector(
        scraping,
        html_normalizer=HTMLToMarkdownNormalizer(min_words=10),
        transport=transport,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
    )
    outcome = connector.ingest_urls(
        ["https://web.archive.org/web/20050101000000/https://example.org/old"]
    )

    assert len(outcome.errors) == 0
    assert len(outcome.documents) == 1
    doc = outcome.documents[0]
    assert doc.date_value == "2004-06-15"
    assert doc.date_source == "first_seen_archive"
    assert doc.source_url == "https://web.archive.org/web/20050101000000id_/https://example.org/old"
    assert any("20050101000000id_" in u for u in requested_urls)
    assert any(delay >= 1.5 for delay in sleeps)

    # Second run offline uses CDX & snapshot cache cleanly.
    count_before = len(requested_urls)
    offline = WaybackConnector(
        scraping,
        html_normalizer=HTMLToMarkdownNormalizer(min_words=10),
        transport=transport,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
        offline_cache_only=True,
    )
    outcome_cached = offline.ingest_urls(
        ["https://web.archive.org/web/20050101000000/https://example.org/old"]
    )
    assert len(outcome_cached.documents) == 1
    assert outcome_cached.documents[0].date_value == "2004-06-15"
    assert len(requested_urls) == count_before
