"""Process-level RSS memory governance for bounded CPU-only execution."""

from __future__ import annotations

import gc
from collections.abc import Callable

import psutil

from scriptorium.core.config import HardwareGovernance

BYTES_PER_MB = 1024 * 1024
BYTES_PER_GB = 1024 * 1024 * 1024


def _default_rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


class ResourceGuard:
    """Monitor current process RSS, trigger GC on soft threshold, fail hard above cap."""

    def __init__(
        self,
        governance: HardwareGovernance,
        *,
        rss_provider: Callable[[], int] | None = None,
    ) -> None:
        self.governance = governance
        self._rss_provider = rss_provider or _default_rss_bytes
        self._peak_rss_bytes: int = 0
        self.gc_runs: int = 0

    def _sample_rss_bytes(self) -> int:
        rss_bytes = int(self._rss_provider())
        if rss_bytes > self._peak_rss_bytes:
            self._peak_rss_bytes = rss_bytes
        return rss_bytes

    @property
    def peak_rss_mb(self) -> float:
        """Peak observed process RSS in MiB."""
        return round(self._peak_rss_bytes / BYTES_PER_MB, 3)

    def current_rss_gb(self) -> float:
        """Return current process RSS in GiB and update peak tracking."""
        return self._sample_rss_bytes() / BYTES_PER_GB

    def check_and_enforce(self, step_name: str = "general") -> float:
        """Sample process RSS, trigger gc.collect() at gc_threshold_gb, fail above max_ram_gb."""
        rss_gb = self.current_rss_gb()
        if rss_gb >= self.governance.gc_threshold_gb or rss_gb > self.governance.max_ram_gb:
            gc.collect()
            self.gc_runs += 1
            rss_gb = self.current_rss_gb()

        if rss_gb > self.governance.max_ram_gb:
            raise MemoryError(
                f"Process RSS ({rss_gb:.3f} GiB) exceeded max_ram_gb "
                f"({self.governance.max_ram_gb:.3f} GiB) during step '{step_name}'."
            )
        return rss_gb
