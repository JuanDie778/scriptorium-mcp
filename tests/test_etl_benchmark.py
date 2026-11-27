"""Tests for the reproducible synthetic ETL encoding benchmark."""

from __future__ import annotations

from scriptorium.evaluate.etl_benchmark import (
    character_error_rate,
    format_markdown_table,
    run_etl_benchmark,
)


def test_character_error_rate_exact_and_edits() -> None:
    assert character_error_rate("hello", "hello") == 0.0
    assert character_error_rate("hallo", "hello") == 0.2
    assert character_error_rate("", "abcd") == 1.0


def test_etl_benchmark_scriptorium_achieves_perfect_recovery_and_100pct_mojibake_recall() -> None:
    report = run_etl_benchmark()
    assert report["peak_rss_mb"] > 0.0

    scriptorium = report["decoders"]["scriptorium_normalizer"]
    baseline_a = report["decoders"]["baseline_a_naive_utf8"]
    baseline_b = report["decoders"]["baseline_b_meta_chardet"]

    assert scriptorium["exact_match_rate"] == 1.0
    assert scriptorium["mean_cer"] == 0.0
    assert scriptorium["double_mojibake_recall"] == 1.0
    assert scriptorium["false_positive_quarantine_rate"] == 0.0

    # Verify baselines genuinely fail on the adversarial fixtures.
    assert baseline_a["exact_match_rate"] < 1.0
    assert baseline_a["double_mojibake_recall"] == 0.0
    assert baseline_b["exact_match_rate"] < 1.0
    assert baseline_b["double_mojibake_recall"] == 0.0

    md = format_markdown_table(report)
    assert "Scriptorium `EncodingNormalizer`" in md
    assert "100.0%" in md
