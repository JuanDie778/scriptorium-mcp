"""Reproducible synthetic ETL encoding & double-mojibake benchmark (M1 evaluation)."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from dataclasses import dataclass
from typing import Any

import chardet

from scriptorium.core.config import HardwareGovernance
from scriptorium.core.resource_guard import ResourceGuard
from scriptorium.ingest.encoding import (
    EncodingNormalizer,
    canonicalize_codec,
    extract_declared_charset,
)

# Public-domain Anton Chekhov excerpts (Wikisource RU / Project Gutenberg EN).
CHEKHOV_RU_LADY = (
    "Говорили, что на набережной появилось новое лицо: дама с собачкой. "
    "Дмитрий Дмитрич Гуров, проживший в Ялте уже две недели и привыкший тут, "
    "тоже стал интересоваться новыми лицами. Сидя в павильоне у Верне, он видел, "
    "как по набережной прошла молодая дама, невысокого роста блондинка, в берете; "
    "за нею бежал белый шпиц."
)

CHEKHOV_RU_WARD6 = (
    "В больничном дворе стоит небольшой флигель, окруженный целым лесом репейника, "
    "крапивы и дикой конопли. Крыша на нем ржавая, труба наполовину обвалилась, "
    "ступеньки у крыльца сгнили и поросли травой, а от штукатурки остались одни "
    "только следы."
)

CHEKHOV_EN_LADY = (
    "It was said that a new person had appeared on the sea-front: a lady with a little dog. "
    "Dmitri Dmitritch Gurov, who had by then been a fortnight at Yalta, and so was fairly at "
    "home there, had begun to take an interest in new arrivals. Sitting in Verney's pavilion, "
    "he saw, walking on the sea-front, a fair-haired young lady of medium height, wearing a "
    "beret; a white Pomeranian dog was running behind her."
)


@dataclass(frozen=True)
class BenchmarkFixture:
    """Single deterministic encoding benchmark test case."""

    fixture_id: str
    category: str
    raw_bytes: bytes
    expected_text: str | None  # None when intentionally corrupted (double-mojibake)
    is_corrupted: bool
    is_fb2_zip: bool = False


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance in O(min(len(a), len(b))) space."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a

    prev_row = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr_row = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr_row.append(
                min(
                    curr_row[j - 1] + 1,  # insertion
                    prev_row[j] + 1,  # deletion
                    prev_row[j - 1] + cost,  # substitution
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def character_error_rate(predicted: str, reference: str) -> float:
    """Character Error Rate (CER) normalized by reference length."""
    if not reference:
        return 0.0 if not predicted else 1.0
    return levenshtein_distance(predicted, reference) / len(reference)


def _wrap_html(body_text: str, meta_charset: str, title: str) -> str:
    return (
        f'<!doctype html><html><head><meta charset="{meta_charset}">'
        f"<title>{title}</title></head>"
        f"<body><article><h1>{title}</h1><p>{body_text}</p></article></body></html>"
    )


def _make_fb2_zip_bytes(inner_xml_bytes: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("story.fb2", inner_xml_bytes)
    return buf.getvalue()


def _extract_payload(fixture: BenchmarkFixture) -> bytes:
    if not fixture.is_fb2_zip:
        return fixture.raw_bytes
    with zipfile.ZipFile(io.BytesIO(fixture.raw_bytes), "r") as zf:
        return zf.read("story.fb2")


def build_synthetic_fixtures() -> list[BenchmarkFixture]:
    """Construct deterministic legacy-encoding, mislabeled-meta, and double-mojibake fixtures."""
    html_ru_lady_u8_meta = _wrap_html(CHEKHOV_RU_LADY, "utf-8", "Дама с собачкой")
    html_ru_ward6_u8_meta = _wrap_html(CHEKHOV_RU_WARD6, "utf-8", "Палата номер 6")
    html_ru_lady_1251_meta = _wrap_html(CHEKHOV_RU_LADY, "windows-1251", "Дама с собачкой")
    html_ru_ward6_1251_meta = _wrap_html(CHEKHOV_RU_WARD6, "windows-1251", "Палата номер 6")
    html_en_lady = _wrap_html(CHEKHOV_EN_LADY, "utf-8", "The Lady with the Dog")

    fb2_clean_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        f"<FictionBook><body><section><p>{CHEKHOV_RU_LADY}</p></section></body></FictionBook>"
    )

    # Synthesize real double-mojibake: cp1251 decoded as utf-8 errors='replace', then re-decoded.
    corrupt_utf8_bytes = (
        CHEKHOV_RU_LADY.encode("cp1251").decode("utf-8", errors="replace").encode("utf-8")
    )
    dm_cp1251_html = _wrap_html(corrupt_utf8_bytes.decode("cp1251"), "utf-8", "Corrupted CP1251")
    dm_latin1_html = _wrap_html(corrupt_utf8_bytes.decode("latin-1"), "utf-8", "Corrupted Latin1")
    dm_koi8r_html = _wrap_html(corrupt_utf8_bytes.decode("koi8-r"), "utf-8", "Corrupted KOI8-R")
    dm_fb2_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        f"<FictionBook><body><section><p>{corrupt_utf8_bytes.decode('cp1251')}</p>"
        "</section></body></FictionBook>"
    )

    return [
        # Recoverable legacy + control fixtures
        BenchmarkFixture(
            fixture_id="cp1251_mislabeled_utf8_lady",
            category="mislabeled_cp1251",
            raw_bytes=html_ru_lady_u8_meta.encode("cp1251"),
            expected_text=html_ru_lady_u8_meta,
            is_corrupted=False,
        ),
        BenchmarkFixture(
            fixture_id="cp1251_mislabeled_utf8_ward6",
            category="mislabeled_cp1251",
            raw_bytes=html_ru_ward6_u8_meta.encode("cp1251"),
            expected_text=html_ru_ward6_u8_meta,
            is_corrupted=False,
        ),
        BenchmarkFixture(
            fixture_id="koi8r_mislabeled_cp1251_lady",
            category="mislabeled_koi8r",
            raw_bytes=html_ru_lady_1251_meta.encode("koi8-r"),
            expected_text=html_ru_lady_1251_meta,
            is_corrupted=False,
        ),
        BenchmarkFixture(
            fixture_id="koi8r_mislabeled_cp1251_ward6",
            category="mislabeled_koi8r",
            raw_bytes=html_ru_ward6_1251_meta.encode("koi8-r"),
            expected_text=html_ru_ward6_1251_meta,
            is_corrupted=False,
        ),
        BenchmarkFixture(
            fixture_id="utf8_clean_en_lady",
            category="clean_utf8",
            raw_bytes=html_en_lady.encode("utf-8"),
            expected_text=html_en_lady,
            is_corrupted=False,
        ),
        BenchmarkFixture(
            fixture_id="utf8_clean_ru_ward6",
            category="clean_utf8",
            raw_bytes=html_ru_ward6_u8_meta.encode("utf-8"),
            expected_text=html_ru_ward6_u8_meta,
            is_corrupted=False,
        ),
        BenchmarkFixture(
            fixture_id="fb2_zip_cp1251_mislabeled_utf8",
            category="fb2_zip_legacy",
            raw_bytes=_make_fb2_zip_bytes(fb2_clean_xml.encode("cp1251")),
            expected_text=fb2_clean_xml,
            is_corrupted=False,
            is_fb2_zip=True,
        ),
        BenchmarkFixture(
            fixture_id="cp1251_unlabeled_plain_ru",
            category="unlabeled_cp1251",
            raw_bytes=CHEKHOV_RU_LADY.encode("cp1251"),
            expected_text=CHEKHOV_RU_LADY,
            is_corrupted=False,
        ),
        # Corrupted double-mojibake fixtures (100% detection recall expected)
        BenchmarkFixture(
            fixture_id="double_mojibake_cp1251_html",
            category="double_mojibake",
            raw_bytes=dm_cp1251_html.encode("utf-8"),
            expected_text=None,
            is_corrupted=True,
        ),
        BenchmarkFixture(
            fixture_id="double_mojibake_latin1_html",
            category="double_mojibake",
            raw_bytes=dm_latin1_html.encode("utf-8"),
            expected_text=None,
            is_corrupted=True,
        ),
        BenchmarkFixture(
            fixture_id="double_mojibake_koi8r_html",
            category="double_mojibake",
            raw_bytes=dm_koi8r_html.encode("utf-8"),
            expected_text=None,
            is_corrupted=True,
        ),
        BenchmarkFixture(
            fixture_id="double_mojibake_fb2_zip",
            category="double_mojibake_fb2_zip",
            raw_bytes=_make_fb2_zip_bytes(dm_fb2_xml.encode("utf-8")),
            expected_text=None,
            is_corrupted=True,
            is_fb2_zip=True,
        ),
    ]


def _decode_baseline_naive_utf8(raw_bytes: bytes) -> tuple[str, bool]:
    """Baseline A: naive UTF-8 decoding with silent errors='replace' and no corruption check."""
    return raw_bytes.decode("utf-8", errors="replace"), False


def _decode_baseline_meta_then_chardet(raw_bytes: bytes) -> tuple[str, bool]:
    """Baseline B: trust declared HTML/XML charset first, else raw chardet (no mojibake guard)."""
    declared = extract_declared_charset(raw_bytes)
    if declared:
        return raw_bytes.decode(declared[0], errors="replace"), False
    det = chardet.detect(raw_bytes)
    codec = canonicalize_codec(det.get("encoding")) or "utf-8"
    return raw_bytes.decode(codec, errors="replace"), False


def run_etl_benchmark() -> dict[str, Any]:
    """Run synthetic ETL encoding benchmark across Baselines A/B and Scriptorium."""
    guard = ResourceGuard(HardwareGovernance())
    guard.check_and_enforce("etl_benchmark_start")

    fixtures = build_synthetic_fixtures()
    normalizer = EncodingNormalizer()

    def _decode_scriptorium(raw_bytes: bytes) -> tuple[str, bool]:
        res = normalizer.decode_bytes(raw_bytes, allow_quarantine=True)
        return res.text, res.is_quarantined

    decoders = {
        "baseline_a_naive_utf8": _decode_baseline_naive_utf8,
        "baseline_b_meta_chardet": _decode_baseline_meta_then_chardet,
        "scriptorium_normalizer": _decode_scriptorium,
    }

    recoverable = [f for f in fixtures if not f.is_corrupted]
    corrupted = [f for f in fixtures if f.is_corrupted]

    results: dict[str, Any] = {}
    for name, decoder_fn in decoders.items():
        exact_matches = 0
        cer_values: list[float] = []
        false_quarantines = 0
        detected_corrupted = 0
        per_fixture: list[dict[str, Any]] = []

        for fixture in fixtures:
            payload = _extract_payload(fixture)
            text, quarantined = decoder_fn(payload)
            guard.check_and_enforce(f"bench:{name}:{fixture.fixture_id}")

            if fixture.is_corrupted:
                if quarantined:
                    detected_corrupted += 1
                per_fixture.append(
                    {
                        "fixture_id": fixture.fixture_id,
                        "category": fixture.category,
                        "is_corrupted": True,
                        "detected_quarantine": quarantined,
                    }
                )
            else:
                assert fixture.expected_text is not None
                exact = (text == fixture.expected_text) and not quarantined
                cer = character_error_rate(text, fixture.expected_text)
                if exact:
                    exact_matches += 1
                if quarantined:
                    false_quarantines += 1
                cer_values.append(cer)
                per_fixture.append(
                    {
                        "fixture_id": fixture.fixture_id,
                        "category": fixture.category,
                        "is_corrupted": False,
                        "exact_match": exact,
                        "cer": round(cer, 6),
                        "false_quarantine": quarantined,
                    }
                )

        results[name] = {
            "exact_match_rate": round(exact_matches / max(len(recoverable), 1), 4),
            "mean_cer": round(sum(cer_values) / max(len(cer_values), 1), 6),
            "double_mojibake_recall": round(detected_corrupted / max(len(corrupted), 1), 4),
            "false_positive_quarantine_rate": round(
                false_quarantines / max(len(recoverable), 1), 4
            ),
            "per_fixture": per_fixture,
        }

    guard.check_and_enforce("etl_benchmark_end")
    return {
        "fixture_counts": {
            "total": len(fixtures),
            "recoverable": len(recoverable),
            "corrupted": len(corrupted),
        },
        "peak_rss_mb": guard.peak_rss_mb,
        "decoders": results,
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    """Format ETL benchmark report as a Markdown comparison table."""
    lines = [
        (
            "| Decoder | Exact Match Rate | Mean CER | "
            "Double-Mojibake Recall | False Quarantine Rate |"
        ),
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "baseline_a_naive_utf8": "Baseline A: Naive UTF-8 (`errors='replace'`)",
        "baseline_b_meta_chardet": "Baseline B: `<meta>` Priority + Raw `chardet`",
        "scriptorium_normalizer": "**Scriptorium `EncodingNormalizer`**",
    }
    for key, label in labels.items():
        metrics = report["decoders"][key]
        lines.append(
            f"| {label} | {metrics['exact_match_rate'] * 100:.1f}% | "
            f"{metrics['mean_cer']:.6f} | {metrics['double_mojibake_recall'] * 100:.1f}% | "
            f"{metrics['false_positive_quarantine_rate'] * 100:.1f}% |"
        )
    lines.append("")
    lines.append(f"_Peak Process RSS: {report['peak_rss_mb']:.2f} MB_")
    return "\n".join(lines)


def main() -> None:
    """Run ETL benchmark and emit Markdown table + JSON summary to stdout."""
    if hasattr(sys.stdout, "buffer") and (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    report = run_etl_benchmark()
    print(format_markdown_table(report))
    print("\n--- JSON ---")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
