"""Cold-subprocess regression tests ensuring zero circular import cycles."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "import_stmt",
    [
        "from scriptorium.index.pipeline import IndexReport, run_index; assert callable(run_index)",
        (
            "from scriptorium.evaluate.retrieval_benchmark import "
            "DemoBenchmarkReport, run_demo_benchmark; assert callable(run_demo_benchmark)"
        ),
        (
            "from scriptorium.evaluate import "
            "check_vector_density_anomalies, run_demo_benchmark, run_etl_benchmark; "
            "assert callable(run_demo_benchmark)"
        ),
    ],
)
def test_cold_subprocess_imports_have_no_cycle(import_stmt: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", import_stmt],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Import failed ({import_stmt}):\n{proc.stderr}"
