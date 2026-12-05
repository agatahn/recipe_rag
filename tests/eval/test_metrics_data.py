"""Dev runs counted before the variant freeze (T085, FR-031a)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from recipes_rag.eval.metrics.data import _run_summary, dev_runs_before  # pyright: ignore[reportPrivateUsage]

RUNS = [
    "dev-4c231505-8d2edf7-20261115T103619Z",
    "dev-ee37d755-a413cac-20261115T110544Z",
    "dev-ee37d755-b840380-20261115T160000Z",  # after the freeze
    "dev-nostamp",
]


def test_only_dev_runs_started_before_the_freeze_count() -> None:
    assert dev_runs_before(RUNS, "2026-11-15T14:37:13.150209+00:00") == 2


def test_without_a_freeze_every_dev_run_counts() -> None:
    assert dev_runs_before(RUNS, None) == 4


def test_a_run_started_exactly_at_the_freeze_is_not_before_it() -> None:
    at = datetime(2026, 11, 15, 11, 5, 44, tzinfo=UTC)
    assert dev_runs_before(RUNS, at) == 1


def test_a_repeated_run_id_counts_once() -> None:
    assert dev_runs_before([RUNS[0], RUNS[0]], "2026-11-16T00:00:00+00:00") == 1


def test_a_test_run_without_a_summary_file_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        assert _run_summary(tmp_path, "dev-x") == {}
    assert caplog.text == ""
    with caplog.at_level("WARNING"):
        assert _run_summary(tmp_path, "test-x") == {}
    assert "run_test-x.json" in caplog.text
