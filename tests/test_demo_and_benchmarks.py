"""Offline unit & E2E tests for M4 demo corpus, boilerplate stripping, and benchmarks."""

from __future__ import annotations

import hashlib
import json
import warnings
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import yaml
from bs4 import XMLParsedAsHTMLWarning
from typer.testing import CliRunner

from scriptorium.cli import app
from scriptorium.core.models import Citation, SearchResult
from scriptorium.evaluate.demo_corpus import (
    ChecksumMismatchError,
    extract_gutenberg_section_html,
    fetch_and_prepare_demo_corpus,
    load_corpus_manifest,
)
from scriptorium.evaluate.retrieval_benchmark import (
    DemoBenchmarkReport,
    GoldenQuery,
    _evaluate_single_query,
    aggregate_subset_metrics,
    load_golden_set,
    matches_passage_anchor,
    run_retrieval_benchmark,
)
from scriptorium.index.embedder import DeterministicHashEmbedder
from scriptorium.ingest.html_to_md import HTMLToMarkdownNormalizer, normalize_markdown_body
from scriptorium.retrieve.hybrid import HybridRetriever, SpanVerificationError

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_committed_manifest_and_golden_set_integrity() -> None:
    manifest = load_corpus_manifest(REPO_ROOT / "corpus" / "manifest.yaml")
    assert manifest.corpus_id == "chekhov_bilingual_v1"
    assert len(manifest.stories) == 16

    by_lang: dict[str, int] = {}
    pairs: dict[str, set[str]] = {}
    for story in manifest.stories:
        by_lang[story.lang] = by_lang.get(story.lang, 0) + 1
        pairs.setdefault(story.pair_id, set()).add(story.lang)

    assert by_lang == {"en": 8, "ru": 8}
    assert len(pairs) == 8
    assert all(langs == {"en", "ru"} for langs in pairs.values())

    # Gutenberg artifacts define mirror failover URLs; Wikisource artifacts pin oldid + sha1.
    for dl in manifest.raw_downloads:
        if dl.artifact_id.startswith("pg"):
            assert len(dl.urls) >= 2
        elif dl.artifact_id.startswith("ru_ws_"):
            assert dl.oldid is not None
            assert dl.revision_sha1 is not None

    queries = load_golden_set(REPO_ROOT / "eval" / "golden_set.jsonl")
    assert len(queries) == 32

    subset_counts: dict[str, int] = {}
    subset_pairs: dict[str, set[str]] = {}
    story_by_slug = {s.slug: s for s in manifest.stories}

    for q in queries:
        subset_counts[q.subset] = subset_counts.get(q.subset, 0) + 1
        subset_pairs.setdefault(q.subset, set()).add(q.pair_id)
        for slug in q.relevant_slugs:
            assert slug in story_by_slug
            assert story_by_slug[slug].lang == q.target_lang
            assert story_by_slug[slug].pair_id == q.pair_id

    assert subset_counts == {
        "monolingual_en": 10,
        "monolingual_ru": 10,
        "cross_lingual_en_ru": 12,
    }
    for subset_name in ("monolingual_en", "monolingual_ru", "cross_lingual_en_ru"):
        assert len(subset_pairs[subset_name]) == 8


def test_html_to_md_strips_gutenberg_and_wikisource_boilerplate_without_xhtml_warning() -> None:
    pg_xhtml = """<?xml version="1.0" encoding="utf-8"?>
    <!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Strict//EN"
      "http://www.w3.org/TR/xhtml1/DTD/xhtml1-strict.dtd">
    <html xmlns="http://www.w3.org/1999/xhtml">
    <head><title>The Lady with the Dog</title></head>
    <body>
      <section class="pg-boilerplate" id="pg-header">
        <p>The Project Gutenberg eBook of The Lady with the Dog</p>
      </section>
      <p>*** START OF THE PROJECT GUTENBERG EBOOK THE LADY WITH THE DOG ***</p>
      <article>
        <h1>The Lady with the Dog</h1>
        <p>It was said that a new person had appeared on the sea-front: a lady with a little dog.
        Dmitri Dmitritch Gurov had been a fortnight at Yalta and watched the fair-haired lady
        wearing a beret with a white Pomeranian running behind her along the promenade.</p>
      </article>
      <p>*** END OF THE PROJECT GUTENBERG EBOOK THE LADY WITH THE DOG ***</p>
      <section class="pg-boilerplate" id="pg-footer">
        <p>END OF PROJECT GUTENBERG LICENSE TERMS</p>
      </section>
    </body>
    </html>"""

    normalizer = HTMLToMarkdownNormalizer(min_words=15)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        doc_en = normalizer.normalize_html(
            pg_xhtml,
            source_url="https://www.gutenberg.org/files/13415/13415-h/13415-h.htm?story=test",
            encoding_detected="utf-8",
            raw_bytes_len=len(pg_xhtml.encode("utf-8")),
        )

    xml_warnings = [w for w in caught if issubclass(w.category, XMLParsedAsHTMLWarning)]
    assert xml_warnings == []
    assert "white Pomeranian" in doc_en.markdown
    assert "PROJECT GUTENBERG" not in doc_en.markdown
    assert "LICENSE TERMS" not in doc_en.markdown

    ws_html = """<!doctype html>
    <html lang="ru"><head><title>Дама с собачкой</title></head>
    <body>
      <div class="ws-noexport">См. также одноимённые страницы.</div>
      <div id="headertemplate">← Новая дача Дама с собачкой В овраге →</div>
      <article>
        <h1>Дама с собачкой</h1>
        <h2>I<span class="mw-editsection">[править]</span></h2>
        <p>Говорили, что на набережной появилось новое лицо:
        дама с собачкой.<sup class="mw-ref">[1]</sup>
        Дмитрий Дмитрич Гуров, проживший в Ялте уже две недели, увидел на набережной молодую
        даму в берете, за которой бежал белый шпиц.<sup class="reference">[2]</sup></p>
        <div class="noprint">Не печатать служебный блок</div>
        <h2>Примечания</h2>
        <div class="references-small">
          <ol class="mw-references"><li>↑ Впервые в журнале Русская мысль, 1899.</li></ol>
        </div>
        <h2>Примечания редакторов Викитеки</h2>
        <p>Редакционный комментарий Викитеки о кондитерской Верне.</p>
      </article>
      <div id="ws-footer">Общественное достояние</div>
    </body></html>"""

    doc_ru = normalizer.normalize_html(
        ws_html,
        source_url="https://ru.wikisource.org/wiki/Test?oldid=1",
        encoding_detected="utf-8",
        raw_bytes_len=len(ws_html.encode("utf-8")),
    )
    assert "белый шпиц" in doc_ru.markdown
    assert "Новая дача" not in doc_ru.markdown
    assert "[править]" not in doc_ru.markdown
    assert "[1]" not in doc_ru.markdown
    assert "Не печатать" not in doc_ru.markdown
    assert "Примечания редакторов Викитеки" not in doc_ru.markdown
    assert "Примечания" not in doc_ru.markdown
    assert "Общественное достояние" not in doc_ru.markdown

    # Classic MediaWiki <ol class="references"> + [↑](#cite_ref-1) links must be stripped.
    classic_mw = """<!doctype html><html lang="ru"><body><article>
      <h1>Рассказ</h1>
      <p>Длинный литературный текст о Ялте и белом шпице на набережной моря.</p>
      <h2>Примечания</h2>
      <ol class="references"><li><a href="#cite_ref-1">↑</a> Впервые в журнале.</li></ol>
    </article></body></html>"""
    doc_classic = normalizer.normalize_html(
        classic_mw,
        source_url="https://ru.wikisource.org/wiki/Classic?oldid=2",
        encoding_detected="utf-8",
        raw_bytes_len=len(classic_mw.encode("utf-8")),
    )
    assert "Примечания" not in doc_classic.markdown
    assert "Впервые в журнале" not in doc_classic.markdown

    # Mid-document prose section titled ## Примечания must be preserved intact.
    mid_prose = (
        "# Заголовок\n\n## Примечания\n\nПодлинный литературный раздел с прозой.\n\n"
        "## Глава II\n\nПродолжение текста."
    )
    mid_out = normalize_markdown_body(mid_prose)
    assert "Подлинный литературный раздел с прозой." in mid_out
    assert "## Глава II" in mid_out

    # Multi-chapter editor-notes section must remove ONLY that section, keeping later chapters.
    multichap = (
        "# Палата № 6\n\n## I\n\nГлава первая.\n\n"
        "## Примечания редакторов Викитеки\n\nЗаметка к главе I.\n\n"
        "### Подзаметка\n\nДетали редактора.\n\n"
        "## II\n\nГлава вторая должна сохраниться."
    )
    mc_out = normalize_markdown_body(multichap)
    assert "Глава первая." in mc_out
    assert "Примечания редакторов Викитеки" not in mc_out
    assert "Детали редактора" not in mc_out
    assert "## II" in mc_out
    assert "Глава вторая должна сохраниться." in mc_out

    # Bold/italic wrapped Gutenberg START/END markers must still be stripped.
    bold_pg = (
        "Preamble\n\n**\\*\\*\\* START OF THE PROJECT GUTENBERG EBOOK TEST \\*\\*\\***\n\n"
        "Actual story text.\n\n"
        "**\\*\\*\\* END OF THE PROJECT GUTENBERG EBOOK TEST \\*\\*\\***\n\nLicense footer."
    )
    assert normalize_markdown_body(bold_pg) == "Actual story text."


def _build_mini_corpus_fixtures() -> tuple[bytes, bytes, bytes, bytes]:
    pg_anthology = b"""<?xml version="1.0" encoding="utf-8"?>
    <html><body>
      <section id="pg-header" class="pg-boilerplate"><p>Header license text</p></section>
      <h1>THE LADY WITH THE DOG AND OTHER STORIES</h1>
      <h2>THE LADY WITH THE DOG</h2>
      <h3>I</h3>
      <p>It was said that a new person had appeared on the sea-front: a lady with a little dog.
      Dmitri Dmitritch Gurov had been a fortnight at Yalta and watched a fair-haired young lady
      in a beret while a white Pomeranian dog ran behind her past Verney's pavilion. He noticed
      her walking quietly along the sunny promenade every afternoon beside the harbor wall.</p>
      <h2>UNRELATED STORY</h2>
      <p>This unrelated story must never leak into the extracted story file.</p>
      <h2>VANKA</h2>
      <p>Vanka Zhukov, a boy of nine apprenticed to Alyahin the shoemaker in Moscow, stayed up on
      Christmas Eve writing a desperate letter to his grandfather Konstantin Makaritch in the
      village and dropped it into a post-box without any proper address. He recalled snowy nights
      in the countryside, the old watchman carrying his lantern, and the little black dog running
      beside the warm kitchen stove at home.</p>
      <section id="pg-footer" class="pg-boilerplate"><p>Footer license text</p></section>
    </body></html>"""

    ws_lady = """<!doctype html><html><body>
      <div id="headertemplate">← Предыдущий | Дама с собачкой | Следующий →</div>
      <div class="text">
        <h2>I</h2>
        <p>Говорили, что на набережной появилось новое лицо: дама с собачкой.
        Дмитрий Дмитрич Гуров, проживший в Ялте уже две недели, видел в павильоне у Верне,
        как по набережной прошла молодая дама в берете, а за нею бежал белый шпиц.
        Он часто встречал её в городском саду и на сквере по нескольку раз в день, замечая,
        как она гуляла одна в том же самом берете и с тем же самым белым шпицем вдоль моря.</p>
      </div>
      <h2>Примечания редакторов Викитеки</h2>
      <p>Служебное примечание.</p>
    </body></html>""".encode()

    ws_vanka_ch1 = """<!doctype html><html><body>
      <div id="headertemplate">Ванька глава 1</div>
      <div class="indent">
        <p>Ванька Жуков, девятилетний мальчик, отданный три месяца тому назад в ученье к
        сапожнику Аляхину в Москве, в ночь под Рождество не ложился спать и писал письмо
        дедушке Константину Макарычу. Дождавшись, когда хозяева и подмастерья ушли к заутрене,
        он достал из хозяйского шкафа пузырек с чернилами и ручку с заржавленным пером.</p>
      </div>
    </body></html>""".encode()

    ws_vanka_ch2 = """<!doctype html><html><body>
      <div id="headertemplate">Ванька глава 2</div>
      <div class="indent">
        <p>Ванька добежал до первого почтового ящика и сунул драгоценное письмо с адресом
        на деревню дедушке в щель, мечтая о возвращении домой из Москвы. Убаюканный сладкими
        надеждами, он час спустя крепко спал, и ему снилась теплая деревенская печка.</p>
      </div>
    </body></html>""".encode()

    return pg_anthology, ws_lady, ws_vanka_ch1, ws_vanka_ch2


def _write_mini_manifest(
    manifest_path: Path,
    pg_bytes: bytes,
    ws_lady_bytes: bytes,
    ws_vanka_1: bytes,
    ws_vanka_2: bytes,
    *,
    ws_lady_sha1: str = "a" * 40,
) -> None:
    manifest_data = {
        "corpus_id": "mini_chekhov_v1",
        "version": "1.0.0",
        "description": "Miniature offline Chekhov bilingual test corpus.",
        "license": "Public Domain",
        "raw_downloads": [
            {
                "artifact_id": "pg_vol",
                "urls": [
                    "https://www.gutenberg.org/files/13415/13415-h/13415-h.htm",
                    "https://www.mirrorservice.org/gutenberg/13415-h.htm",
                ],
                "sha256": hashlib.sha256(pg_bytes).hexdigest(),
                "encoding": "utf-8",
            },
            {
                "artifact_id": "ru_lady_raw",
                "urls": ["https://ru.wikisource.org/w/rest.php/v1/revision/5736015/html"],
                "sha256": hashlib.sha256(ws_lady_bytes).hexdigest(),
                "encoding": "utf-8",
                "oldid": 5736015,
                "revision_sha1": ws_lady_sha1,
            },
            {
                "artifact_id": "ru_vanka_p1",
                "urls": ["https://ru.wikisource.org/w/rest.php/v1/revision/5792319/html"],
                "sha256": hashlib.sha256(ws_vanka_1).hexdigest(),
                "encoding": "utf-8",
                "oldid": 5792319,
                "revision_sha1": "b" * 40,
            },
            {
                "artifact_id": "ru_vanka_p2",
                "urls": ["https://ru.wikisource.org/w/rest.php/v1/revision/5792320/html"],
                "sha256": hashlib.sha256(ws_vanka_2).hexdigest(),
                "encoding": "utf-8",
                "oldid": 5792320,
                "revision_sha1": "c" * 40,
            },
        ],
        "stories": [
            {
                "slug": "en_lady",
                "pair_id": "lady",
                "lang": "en",
                "title": "The Lady with the Dog",
                "published_year": "1899",
                "technical_format": "book",
                "artifact_id": "pg_vol",
                "extract_section_h2": "THE LADY WITH THE DOG",
                "canonical_url": "https://www.gutenberg.org/files/13415/13415-h/13415-h.htm?story=en_lady",
            },
            {
                "slug": "en_vanka",
                "pair_id": "vanka",
                "lang": "en",
                "title": "Vanka",
                "published_year": "1886",
                "technical_format": "book",
                "artifact_id": "pg_vol",
                "extract_section_h2": "VANKA",
                "canonical_url": "https://www.gutenberg.org/files/13415/13415-h/13415-h.htm?story=en_vanka",
            },
            {
                "slug": "ru_lady",
                "pair_id": "lady",
                "lang": "ru",
                "title": "Дама с собачкой",
                "published_year": "1899",
                "technical_format": "static_web",
                "artifact_id": "ru_lady_raw",
                "canonical_url": "https://ru.wikisource.org/wiki/Lady?oldid=5736015",
            },
            {
                "slug": "ru_vanka",
                "pair_id": "vanka",
                "lang": "ru",
                "title": "Ванька",
                "published_year": "1886",
                "technical_format": "static_web",
                "artifact_ids": ["ru_vanka_p1", "ru_vanka_p2"],
                "canonical_url": "https://ru.wikisource.org/wiki/Vanka?oldid=5792319",
            },
        ],
    }
    manifest_path.write_text(
        yaml.safe_dump(manifest_data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def test_fetch_and_prepare_demo_corpus_mirror_failover_and_checksum_enforcement(
    tmp_path: Path,
) -> None:
    pg_bytes, ws_lady, ws_v1, ws_v2 = _build_mini_corpus_fixtures()
    manifest_path = tmp_path / "manifest.yaml"
    _write_mini_manifest(manifest_path, pg_bytes, ws_lady, ws_v1, ws_v2)

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if "gutenberg.org" in url:
            return httpx.Response(503, text="Temporarily down for maintenance")
        if "mirrorservice.org" in url:
            return httpx.Response(200, content=pg_bytes)
        if "5736015" in url:
            return httpx.Response(200, content=ws_lady)
        if "5792319" in url:
            return httpx.Response(200, content=ws_v1)
        if "5792320" in url:
            return httpx.Response(200, content=ws_v2)
        return httpx.Response(404)

    raw_dir = tmp_path / "raw"
    prep = fetch_and_prepare_demo_corpus(
        manifest_path,
        raw_dir,
        politeness_delay_sec=0.0,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )
    assert prep.artifacts_total == 4
    assert prep.artifacts_downloaded == 4
    assert prep.artifacts_cached == 0
    assert prep.stories_prepared == 4
    assert any("gutenberg.org" in u for u in seen_urls)
    assert any("mirrorservice.org" in u for u in seen_urls)

    # Verify extracted story isolation (no cross-story leakage from UNRELATED STORY).
    en_lady_html = Path(prep.story_files["en_lady"]).read_text(encoding="utf-8")
    assert "white Pomeranian" in en_lady_html
    assert "UNRELATED STORY" not in en_lady_html
    assert "Vanka Zhukov" not in en_lady_html

    # Verify multi-chapter assembly for ru_vanka.
    ru_vanka_html = Path(prep.story_files["ru_vanka"]).read_text(encoding="utf-8")
    assert "сапожнику Аляхину" in ru_vanka_html
    assert "на деревню дедушке" in ru_vanka_html

    # Cached offline run must make zero network calls.
    def fail_transport(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Offline mode must never issue network requests")

    prep_offline = fetch_and_prepare_demo_corpus(
        manifest_path,
        raw_dir,
        offline=True,
        transport=httpx.MockTransport(fail_transport),
    )
    assert prep_offline.artifacts_cached == 4
    assert prep_offline.artifacts_downloaded == 0

    # Tampered cached file must fail closed with ChecksumMismatchError.
    (raw_dir / "_downloads" / "pg_vol.html").write_bytes(b"TAMPERED BYTES")
    with pytest.raises(ChecksumMismatchError):
        fetch_and_prepare_demo_corpus(manifest_path, raw_dir, offline=True)

    # Missing cache in offline mode must raise FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        fetch_and_prepare_demo_corpus(manifest_path, tmp_path / "empty_raw", offline=True)

    # Tampered remote response must raise ChecksumMismatchError.
    def tampered_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html><body>corrupted payload</body></html>")

    with pytest.raises(ChecksumMismatchError):
        fetch_and_prepare_demo_corpus(
            manifest_path,
            tmp_path / "tampered_raw",
            politeness_delay_sec=0.0,
            transport=httpx.MockTransport(tampered_handler),
            sleep_fn=lambda _: None,
        )


def _hex_to_base36(hex_str: str) -> str:
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    val = int(hex_str, 16)
    if val == 0:
        return "0"
    chars: list[str] = []
    while val:
        val, rem = divmod(val, 36)
        chars.append(alphabet[rem])
    return "".join(reversed(chars))


def test_wikisource_revision_sha1_fallback_and_h3_extraction(tmp_path: Path) -> None:
    pg_h3 = b"""<html><body>
      <h1>VOLUME</h1>
      <h3>THE DARLING</h3>
      <p>Olenka lived with Kukin at the Tivoli pleasure garden.</p>
      <h3>NEXT STORY</h3>
      <p>Should not be extracted.</p>
    </body></html>"""
    extracted = extract_gutenberg_section_html(pg_h3, "THE DARLING", tag_name="h3")
    assert "Tivoli pleasure garden" in extracted
    assert "Should not be extracted" not in extracted

    # Test verify_revision_fallback=True when Parsoid HTML changes but revision_sha1 matches.
    expected_sha1 = "1234567890abcdef1234567890abcdef12345678"
    expected_b36 = _hex_to_base36(expected_sha1)
    manifest_path = tmp_path / "ws_manifest.yaml"
    manifest_data = {
        "corpus_id": "ws_fallback_test",
        "version": "1.0.0",
        "description": "Test revision fallback.",
        "license": "Public Domain",
        "raw_downloads": [
            {
                "artifact_id": "ru_story",
                "urls": ["https://ru.wikisource.org/w/rest.php/v1/revision/999/html"],
                "sha256": "0" * 64,  # Simulated upstream Parsoid HTML change
                "encoding": "utf-8",
                "oldid": 999,
                "revision_sha1": expected_sha1,
            }
        ],
        "stories": [
            {
                "slug": "ru_story",
                "pair_id": "p1",
                "lang": "ru",
                "title": "Тест",
                "published_year": "1899",
                "technical_format": "static_web",
                "artifact_id": "ru_story",
                "canonical_url": "https://ru.wikisource.org/wiki/Test?oldid=999",
            }
        ],
    }
    manifest_path.write_text(yaml.safe_dump(manifest_data), encoding="utf-8")

    new_parsoid_html = (
        '<!DOCTYPE html><html about="//ru.wikisource.org/wiki/Special:Redirect/revision/999">'
        f'<head><meta charset="utf-8"/><meta property="mw:revisionSHA1" content="{expected_b36}"/>'
        "</head><body><p>"
        + ("Обновлённая разметка Parsoid с текстом рассказа Чехова. " * 10)
        + "</p></body></html>"
    ).encode("utf-8")

    def mw_handler(request: httpx.Request) -> httpx.Response:
        if "w/api.php" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "1": {"revisions": [{"revid": 999, "sha1": expected_sha1}]}
                        }
                    }
                },
            )
        return httpx.Response(200, content=new_parsoid_html)

    raw_fb = tmp_path / "raw_fb"
    prep = fetch_and_prepare_demo_corpus(
        manifest_path,
        raw_fb,
        verify_revision_fallback=True,
        politeness_delay_sec=0.0,
        transport=httpx.MockTransport(mw_handler),
        sleep_fn=lambda _: None,
    )
    assert prep.stories_prepared == 1

    # Tampered local cache MUST NEVER be accepted even when verify_revision_fallback=True!
    (raw_fb / "_downloads" / "ru_story.html").write_bytes(
        b"<html><body>MALICIOUS TAMPERED CACHE</body></html>"
    )
    # Offline + verify_revision_fallback must fail closed.
    with pytest.raises(ChecksumMismatchError):
        fetch_and_prepare_demo_corpus(
            manifest_path,
            raw_fb,
            offline=True,
            verify_revision_fallback=True,
        )
    # Online + verify_revision_fallback must discard tampered cache and re-fetch verified HTML.
    prep_refetch = fetch_and_prepare_demo_corpus(
        manifest_path,
        raw_fb,
        verify_revision_fallback=True,
        politeness_delay_sec=0.0,
        transport=httpx.MockTransport(mw_handler),
        sleep_fn=lambda _: None,
    )
    assert prep_refetch.artifacts_downloaded == 1
    assert "MALICIOUS TAMPERED CACHE" not in Path(prep_refetch.story_files["ru_story"]).read_text(
        encoding="utf-8"
    )

    # Remote spoofed HTML missing matching Parsoid revision metadata must fail closed!
    def spoofed_handler(request: httpx.Request) -> httpx.Response:
        if "w/api.php" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "1": {"revisions": [{"revid": 999, "sha1": expected_sha1}]}
                        }
                    }
                },
            )
        spoof_body = b"<html><body>" + (b"SPOOFED ERROR PAGE " * 20) + b"</body></html>"
        return httpx.Response(200, content=spoof_body)

    with pytest.raises(ChecksumMismatchError):
        fetch_and_prepare_demo_corpus(
            manifest_path,
            tmp_path / "raw_spoof",
            verify_revision_fallback=True,
            politeness_delay_sec=0.0,
            transport=httpx.MockTransport(spoofed_handler),
            sleep_fn=lambda _: None,
        )


def test_demo_cli_and_retrieval_metrics_offline_e2e(tmp_path: Path) -> None:
    pg_bytes, ws_lady, ws_v1, ws_v2 = _build_mini_corpus_fixtures()
    manifest_path = tmp_path / "manifest.yaml"
    _write_mini_manifest(manifest_path, pg_bytes, ws_lady, ws_v1, ws_v2)

    raw_dir = tmp_path / "raw"
    downloads_dir = raw_dir / "_downloads"
    downloads_dir.mkdir(parents=True)
    (downloads_dir / "pg_vol.html").write_bytes(pg_bytes)
    (downloads_dir / "ru_lady_raw.html").write_bytes(ws_lady)
    (downloads_dir / "ru_vanka_p1.html").write_bytes(ws_v1)
    (downloads_dir / "ru_vanka_p2.html").write_bytes(ws_v2)

    golden_path = tmp_path / "golden.jsonl"
    golden_rows = [
        {
            "query_id": "en_1",
            "subset": "monolingual_en",
            "pair_id": "lady",
            "query": "white Pomeranian dog walking on the seafront at Yalta",
            "query_lang": "en",
            "target_lang": "en",
            "relevant_slugs": ["en_lady"],
            "passage_anchors": ["white Pomeranian", "Verney"],
        },
        {
            "query_id": "en_2",
            "subset": "monolingual_en",
            "pair_id": "vanka",
            "query": "shoemaker apprentice writing Christmas Eve letter to grandfather",
            "query_lang": "en",
            "target_lang": "en",
            "relevant_slugs": ["en_vanka"],
            "passage_anchors": ["Alyahin", "Konstantin Makaritch"],
        },
        {
            "query_id": "ru_1",
            "subset": "monolingual_ru",
            "pair_id": "lady",
            "query": "молодая дама в берете и белый шпиц на набережной в Ялте",
            "query_lang": "ru",
            "target_lang": "ru",
            "relevant_slugs": ["ru_lady"],
            "passage_anchors": ["белый шпиц", "набережной"],
        },
        {
            "query_id": "xl_1",
            "subset": "cross_lingual_en_ru",
            "pair_id": "vanka",
            "query": "boy writing letter to grandfather in the village",
            "query_lang": "en",
            "target_lang": "ru",
            "relevant_slugs": ["ru_vanka"],
            "passage_anchors": ["на деревню дедушке", "сапожнику"],
        },
    ]
    golden_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in golden_rows) + "\n",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"

    result = runner.invoke(
        app,
        [
            "demo",
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "--raw-dir",
            str(raw_dir),
            "--golden-set",
            str(golden_path),
            "--embedder-backend",
            "hash",
            "--offline",
            "--output-json",
            str(out_json),
            "--output-markdown",
            str(out_md),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Demo 'mini_chekhov_v1' complete" in result.stdout
    assert out_json.exists()
    assert out_md.exists()

    report = DemoBenchmarkReport.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert report.ingest.docs_clean == 4
    assert report.ingest.languages == {"en": 2, "ru": 2}
    assert report.index.citation_verifiability_rate == 1.0
    assert report.retrieval.corpus_citation_verifiability_rate == 1.0
    assert report.retrieval.disk_footprint.total_index_bytes > 0

    for mode_name in ("lexical", "dense", "hybrid"):
        mode_eval = report.retrieval.modes[mode_name]
        assert mode_eval.hit_verifiability_rate == 1.0
        assert mode_eval.overall.query_count == 4
        assert mode_eval.overall.doc_recall_at_5 <= mode_eval.overall.doc_recall_at_10
        assert 0.0 <= mode_eval.overall.doc_mrr_at_10 <= 1.0
        assert mode_eval.cross_lingual_unfiltered is not None

    # Monolingual EN & RU lexical & hybrid must find exact targets at 100% on this clean fixture.
    assert report.retrieval.modes["hybrid"].by_subset["monolingual_en"].doc_recall_at_5 == 1.0
    assert report.retrieval.modes["hybrid"].by_subset["monolingual_ru"].doc_recall_at_5 == 1.0

    md_text = out_md.read_text(encoding="utf-8")
    assert "# Scriptorium Layer 2 Benchmark Report (`mini_chekhov_v1`)" in md_text
    assert "## 2. Corpus Profile (`mini_chekhov_v1`)" in md_text
    assert "`2` aligned pairs" in md_text
    assert "`1` Project Gutenberg volumes + `3` Wikisource `oldid` pages" in md_text
    assert "Dense-only (`hash-stub`)" in md_text
    assert "offline hash stub" in md_text
    assert "chekhov_bilingual_v1" not in md_text
    assert "`26` Wikisource" not in md_text
    assert "`8` aligned pairs" not in md_text
    assert "## 1. Reproduction Commands & Test Environment" in md_text
    assert "## 3. Retrieval Quality & Latency" in md_text
    assert "## 4. Deterministic Citation Verifiability" in md_text
    assert "## 5. ETL Encoding & Double-Mojibake Resilience" in md_text
    assert "## 6. Hardware & Storage Footprint" in md_text

    # k_eval < 10 must fail closed rather than silently under-evaluating Recall@10/MRR@10.
    corpus_dir = data_dir / "mini_chekhov_v1"
    with pytest.raises(ValueError, match="k_eval must be >= 10"):
        run_retrieval_benchmark(
            corpus_dir,
            golden_path,
            report.prep.story_doc_ids,
            embedder=DeterministicHashEmbedder(),
            k_eval=5,
        )

    # Tampering a single byte in normalized/ must fail closed with SpanVerificationError.
    en_lady_md = corpus_dir / "normalized" / f"{report.prep.story_doc_ids['en_lady']}.md"
    original_md = en_lady_md.read_text(encoding="utf-8")
    en_lady_md.write_text(original_md + "X", encoding="utf-8")
    retriever = HybridRetriever(corpus_dir, embedder=DeterministicHashEmbedder())
    with pytest.raises(SpanVerificationError):
        retriever.search("white Pomeranian dog", k=4, mode="lexical", verify_spans=True)
    en_lady_md.write_text(original_md, encoding="utf-8")

    # --clean flag removes stale marker files inside corpus_dir before clean rebuild.
    stale_dir = tmp_path / "clean_data"
    stale_corpus = stale_dir / "mini_chekhov_v1"
    stale_corpus.mkdir(parents=True)
    stale_marker = stale_corpus / "stale_artifact.txt"
    stale_marker.write_text("stale", encoding="utf-8")
    clean_res = runner.invoke(
        app,
        [
            "demo",
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(stale_dir),
            "--raw-dir",
            str(raw_dir),
            "--golden-set",
            str(golden_path),
            "--embedder-backend",
            "hash",
            "--offline",
            "--clean",
        ],
    )
    assert clean_res.exit_code == 0, clean_res.output
    assert not stale_marker.exists()


def test_ranking_metrics_exact_math_and_anchor_normalization() -> None:
    assert matches_passage_anchor("Чёрный монах прошёл по полю", ["черный монах"]) is True
    assert matches_passage_anchor("A Doctor’s Visit to the factory", ["doctor's visit"]) is True
    assert matches_passage_anchor("Unrelated text", ["черный монах"]) is False

    def _hit(doc_id: str, text: str, idx: int) -> SearchResult:
        return SearchResult(
            chunk_id=f"c{idx}",
            text=text,
            score=1.0 / (idx + 1),
            citation=Citation(
                doc_id=doc_id,
                source_url=f"https://example.org/{doc_id}",
                title=doc_id,
                heading_path=[],
                lang="ru",
                char_start=0,
                char_end=len(text),
                content_hash="a" * 64,
                retrieved_at=datetime.now(UTC),
                encoding_detected="utf-8",
            ),
        )

    q = GoldenQuery(
        query_id="q1",
        subset="monolingual_ru",
        pair_id="p1",
        query="test",
        query_lang="ru",
        target_lang="ru",
        relevant_slugs=["s1"],
        passage_anchors=["белый шпиц"],
    )

    # Doc matches at rank 3 (no anchor), passage matches at rank 7 (doc + anchor).
    hits = [
        _hit("other", "noise", 1),
        _hit("other", "noise", 2),
        _hit("target", "no anchor here", 3),
        _hit("other", "noise", 4),
        _hit("other", "noise", 5),
        _hit("other", "noise", 6),
        _hit("target", "за нею бежал белый шпиц", 7),
    ]
    rec = _evaluate_single_query(q, hits, {"target"}, latency_ms=12.5, effective_lang="ru")
    assert rec.doc_first_rank == 3
    assert rec.doc_recall_at_5 == 1.0
    assert rec.doc_recall_at_10 == 1.0
    assert rec.doc_mrr_at_10 == pytest.approx(1 / 3, abs=1e-4)
    assert rec.passage_first_rank == 7
    assert rec.passage_recall_at_5 == 0.0
    assert rec.passage_recall_at_10 == 1.0
    assert rec.passage_mrr_at_10 == pytest.approx(1 / 7, abs=1e-4)

    # Empty hits -> zero metrics.
    miss = _evaluate_single_query(q, [], {"target"}, latency_ms=2.0, effective_lang="ru")
    assert miss.doc_first_rank is None
    assert miss.doc_recall_at_10 == 0.0
    assert miss.passage_mrr_at_10 == 0.0

    agg = aggregate_subset_metrics([rec, miss])
    assert agg.query_count == 2
    assert agg.doc_recall_at_5 == 0.5
    assert agg.passage_recall_at_10 == 0.5
    assert agg.latency_mean_ms == 7.25
