"""Unit tests for strict EncodingNormalizer and double-mojibake detection (Gate 1)."""

from __future__ import annotations

import codecs

import pytest

from scriptorium.ingest.encoding import (
    EncodingDecodeError,
    EncodingNormalizer,
    detect_double_mojibake,
)

SAMPLE_RU = (
    "Говорили, что на набережной появилось новое лицо: дама с собачкой. "
    "Дмитрий Дмитрич Гуров, проживший в Ялте уже две недели и привыкший тут, "
    "тоже стал интересоваться новыми лицами."
)

SAMPLE_EN = (
    "It was said that a new person had appeared on the sea-front: a lady with a little dog. "
    "Dmitri Dmitritch Gurov, who had by then been a fortnight at Yalta, had begun to take "
    "an interest in new arrivals."
)


def test_decode_empty_and_ascii_bytes() -> None:
    norm = EncodingNormalizer()
    empty = norm.decode_bytes(b"")
    assert empty.text == ""
    assert empty.encoding_detected == "utf-8"
    assert empty.is_quarantined is False

    ascii_res = norm.decode_bytes(SAMPLE_EN.encode("ascii"))
    assert ascii_res.text == SAMPLE_EN
    assert ascii_res.encoding_detected == "utf-8"
    assert ascii_res.confidence == 1.0


def test_decode_utf8_and_utf16_boms() -> None:
    norm = EncodingNormalizer()
    utf8_bom = codecs.BOM_UTF8 + SAMPLE_RU.encode("utf-8")
    res_u8 = norm.decode_bytes(utf8_bom)
    assert res_u8.text == SAMPLE_RU
    assert res_u8.encoding_detected == "utf-8"

    utf16_bom = SAMPLE_RU.encode("utf-16")
    res_u16 = norm.decode_bytes(utf16_bom)
    assert res_u16.text == SAMPLE_RU
    assert res_u16.encoding_detected == "utf-16"


def test_recovers_cp1251_html_mislabeled_as_utf8() -> None:
    html = (
        '<!doctype html><html><head><meta charset="utf-8"><title>Чехов</title></head>'
        f"<body><h1>Дама с собачкой</h1><p>{SAMPLE_RU}</p></body></html>"
    )
    raw = html.encode("cp1251")
    norm = EncodingNormalizer()
    res = norm.decode_bytes(raw, http_content_type="text/html; charset=utf-8")
    assert res.text == html
    assert res.encoding_detected == "cp1251"
    assert res.is_quarantined is False
    assert res.double_mojibake_hits == 0


def test_recovers_koi8r_html_mislabeled_as_windows_1251() -> None:
    html = (
        '<!doctype html><html><head><meta charset="windows-1251"><title>Рассказ</title></head>'
        f"<body><h1>Дама с собачкой</h1><p>{SAMPLE_RU}</p></body></html>"
    )
    raw = html.encode("koi8-r")
    norm = EncodingNormalizer()
    res = norm.decode_bytes(raw, http_content_type="text/html; charset=windows-1251")
    assert res.text == html
    assert res.encoding_detected == "koi8-r"
    assert res.is_quarantined is False


def test_recovers_cp866_plain_russian() -> None:
    raw = SAMPLE_RU.encode("cp866")
    norm = EncodingNormalizer()
    res = norm.decode_bytes(raw)
    assert res.text == SAMPLE_RU
    assert res.encoding_detected == "cp866"
    assert res.is_quarantined is False


@pytest.mark.parametrize("codepage", ["cp1251", "latin-1", "koi8-r", "cp866"])
def test_detects_double_mojibake_signatures(codepage: str) -> None:
    # Simulate silent utf-8 errors='replace' corruption followed by codepage re-interpretation.
    corrupted_utf8 = SAMPLE_RU.encode("cp1251").decode("utf-8", errors="replace").encode("utf-8")
    double_mojibake_str = corrupted_utf8.decode(codepage)
    assert detect_double_mojibake(double_mojibake_str) >= 10

    norm = EncodingNormalizer()
    payload = double_mojibake_str.encode("utf-8")
    with pytest.raises(EncodingDecodeError):
        norm.decode_bytes(payload)

    quarantined = norm.decode_bytes(payload, allow_quarantine=True)
    assert quarantined.is_quarantined is True
    assert quarantined.double_mojibake_hits >= 10


def test_detects_raw_replacement_chars_in_utf8() -> None:
    corrupted_bytes = SAMPLE_RU.encode("cp1251").decode("utf-8", errors="replace").encode("utf-8")
    norm = EncodingNormalizer()
    with pytest.raises(EncodingDecodeError):
        norm.decode_bytes(corrupted_bytes)

    quarantined = norm.decode_bytes(corrupted_bytes, allow_quarantine=True)
    assert quarantined.is_quarantined is True
    assert quarantined.replacement_char_count >= 10


def test_clean_multilingual_utf8_has_zero_false_positives() -> None:
    mixed = f"{SAMPLE_EN}\n\n{SAMPLE_RU}\n\nEn un lugar de la Mancha, de cuyo nombre no quiero."
    norm = EncodingNormalizer()
    res = norm.decode_bytes(mixed.encode("utf-8"))
    assert res.text == mixed
    assert res.encoding_detected == "utf-8"
    assert res.is_quarantined is False
    assert res.double_mojibake_hits == 0
    assert res.replacement_char_count == 0


def test_raw_fffd_triplets_mixed_with_cp1251_cannot_evade_quarantine() -> None:
    # Mixed valid cp1251 prefix + 20 raw UTF-8 U+FFFD triplets (0xEF 0xBF 0xBD).
    # Previously an unmonitored single-byte codec (e.g. cp874) could score higher and bypass Gate 1.
    mixed_corrupt = "Текст: ".encode("cp1251") + (b"\xef\xbf\xbd" * 20)
    norm = EncodingNormalizer()

    with pytest.raises(EncodingDecodeError):
        norm.decode_bytes(mixed_corrupt)

    quarantined = norm.decode_bytes(mixed_corrupt, allow_quarantine=True)
    assert quarantined.is_quarantined is True
    assert quarantined.double_mojibake_hits >= 20
    assert quarantined.confidence <= 0.35


def test_quarantined_utf8_low_confidence_and_invalid_bom_quarantine() -> None:
    norm = EncodingNormalizer()
    corrupted_u8 = SAMPLE_RU.encode("cp1251").decode("utf-8", errors="replace").encode("utf-8")
    dm_utf8 = corrupted_u8.decode("cp1251").encode("utf-8")

    q = norm.decode_bytes(dm_utf8, allow_quarantine=True)
    assert q.is_quarantined is True
    assert q.confidence <= 0.35

    bad_bom = codecs.BOM_UTF8 + b"\xff\xfe\xfd"
    with pytest.raises(EncodingDecodeError):
        norm.decode_bytes(bad_bom)
    q_bom = norm.decode_bytes(bad_bom, allow_quarantine=True)
    assert q_bom.is_quarantined is True
    assert q_bom.confidence == 0.0


@pytest.mark.parametrize("text", ["Дама с собачкой", "Привет мир", "Палата 6", "Ялта", "Чехов"])
@pytest.mark.parametrize(
    ("actual_enc", "fake_meta"),
    [("cp1251", "utf-8"), ("koi8-r", "windows-1251")],
)
def test_short_mislabeled_cyrillic_html_recovers_exact_case(
    text: str,
    actual_enc: str,
    fake_meta: str,
) -> None:
    html = f'<html><head><meta charset="{fake_meta}"></head><body><p>{text}</p></body></html>'
    norm = EncodingNormalizer()
    res = norm.decode_bytes(html.encode(actual_enc))
    assert res.text == html
    assert res.is_quarantined is False
