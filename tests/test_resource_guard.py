"""Unit tests for process-RSS ResourceGuard."""

from __future__ import annotations

import pytest

from scriptorium.core.config import HardwareGovernance
from scriptorium.core.resource_guard import BYTES_PER_GB, BYTES_PER_MB, ResourceGuard


def test_resource_guard_real_process_rss_positive() -> None:
    guard = ResourceGuard(HardwareGovernance(max_ram_gb=64.0, gc_threshold_gb=32.0))
    rss_gb = guard.check_and_enforce("smoke")
    assert rss_gb > 0.0
    assert guard.peak_rss_mb > 0.0
    assert guard.gc_runs == 0


def test_resource_guard_triggers_gc_and_recovers_below_cap() -> None:
    samples = iter(
        [
            int(7.0 * BYTES_PER_GB),  # above gc_threshold_gb (6.5)
            int(5.2 * BYTES_PER_GB),  # recovered after gc.collect()
        ]
    )
    guard = ResourceGuard(
        HardwareGovernance(max_ram_gb=8.0, gc_threshold_gb=6.5),
        rss_provider=lambda: next(samples),
    )
    rss_gb = guard.check_and_enforce("batch_1")
    assert guard.gc_runs == 1
    assert rss_gb == pytest.approx(5.2, rel=1e-3)
    assert guard.peak_rss_mb == pytest.approx(7.0 * BYTES_PER_GB / BYTES_PER_MB, rel=1e-3)


def test_resource_guard_raises_memory_error_when_cap_exceeded_after_gc() -> None:
    samples = iter(
        [
            int(8.5 * BYTES_PER_GB),
            int(8.2 * BYTES_PER_GB),
        ]
    )
    guard = ResourceGuard(
        HardwareGovernance(max_ram_gb=8.0, gc_threshold_gb=6.5),
        rss_provider=lambda: next(samples),
    )
    with pytest.raises(MemoryError, match="batch_oom"):
        guard.check_and_enforce("batch_oom")
    assert guard.gc_runs == 1


def test_resource_guard_tracks_monotonic_peak_rss_mb() -> None:
    samples = iter([100 * BYTES_PER_MB, 250 * BYTES_PER_MB, 120 * BYTES_PER_MB])
    guard = ResourceGuard(
        HardwareGovernance(max_ram_gb=8.0, gc_threshold_gb=6.5),
        rss_provider=lambda: next(samples),
    )
    guard.check_and_enforce("step_1")
    guard.check_and_enforce("step_2")
    guard.check_and_enforce("step_3")
    assert guard.peak_rss_mb == pytest.approx(250.0, rel=1e-3)
