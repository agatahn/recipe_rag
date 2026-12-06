"""A resumed run's summary covers the whole run, not only the last session (005-local-reranker)."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from recipes_rag.config import get_settings
from recipes_rag.eval.runs import commands
from recipes_rag.eval.runs.runner import RunSummary

RUN_ID = "dev-aaaa1111-abc1234-20261201T000000Z"
EARLIER = {"model_id": "m", "revision": "r", "max_length": 4096}


class Conn:
    """Answers the two history queries: 7 truncated documents and 0.5 USD in the whole run."""

    def execute(self, query: str, params: Any = None) -> Any:
        assert params == (RUN_ID,)
        value = 7 if "rerank_truncated" in query else 0.5
        return type("Cursor", (), {"fetchone": lambda self: (value,)})()


def finish(monkeypatch: pytest.MonkeyPatch, data_dir: Path, **summary: Any) -> dict[str, Any]:
    monkeypatch.setattr(commands, "connect", lambda settings: nullcontext(Conn()))
    made = RunSummary(RUN_ID, "dev", "f", None, False, **summary)
    assert commands._finish(made, get_settings(env_file=None), data_dir)  # pyright: ignore[reportPrivateUsage]
    path = data_dir / "eval" / "reports" / f"run_{RUN_ID}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_truncation_and_cost_are_read_from_the_whole_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    written = finish(monkeypatch, tmp_path, rerank_truncated=1)
    assert (written["rerank_truncated"], written["cost_usd"], written["reranker"]) == (7, 0.5, None)


def test_a_resume_without_a_reranker_keeps_the_earlier_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert finish(monkeypatch, tmp_path, reranker=dict(EARLIER))["reranker"] == EARLIER
    assert finish(monkeypatch, tmp_path)["reranker"] == EARLIER


def test_a_new_reranker_block_replaces_the_earlier_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    finish(monkeypatch, tmp_path, reranker=dict(EARLIER))
    newer = {**EARLIER, "revision": "r2"}
    assert finish(monkeypatch, tmp_path, reranker=newer)["reranker"] == newer


@pytest.mark.parametrize("name", ["model_id", "revision", "device", "dtype", "max_length"])
def test_a_changed_reranker_is_warned_about_with_both_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, name: str
) -> None:
    finish(monkeypatch, tmp_path, reranker={**EARLIER, name: "before-value"})
    with caplog.at_level("WARNING"):
        finish(monkeypatch, tmp_path, reranker={**EARLIER, name: "now-value"})
    (warning,) = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert "before-value" in warning
    assert "now-value" in warning


def test_the_same_reranker_is_not_warned_about(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    finish(monkeypatch, tmp_path, reranker=dict(EARLIER))
    with caplog.at_level("WARNING"):
        finish(monkeypatch, tmp_path, reranker={**EARLIER, "batch_size": 8})
    assert [r for r in caplog.records if r.levelname == "WARNING"] == []
