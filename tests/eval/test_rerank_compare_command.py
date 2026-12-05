"""`run_rerank_compare` with a fake database and a fake reranker (005-local-reranker)."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recipes_rag.config import Settings, get_settings
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.rerank import RerankerInfo, RerankOutcome, RerankResult
from recipes_rag.errors import RecipesRagError
from recipes_rag.eval.runs import rerank_compare

RUN_ID = "dev-x"


class Conn:
    def __init__(self, rows: list[tuple[str, dict[str, Any]]]) -> None:
        self.rows = rows
        self.statements: list[str] = []

    def execute(self, query: str, params: Any = None) -> Any:
        self.statements.append(query)
        return SimpleNamespace(fetchall=lambda: self.rows)


class Env:
    """The command with the database, the texts, the check and the model replaced."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.data_dir = tmp_path
        trace = {
            "ranking_inputs": {"search_text": "soup"},
            "candidates": [{"recipe_id": 1}, {"recipe_id": 2}],
            "rerank": [{"recipe_id": 1, "score": 0.9}],
        }
        self.conn = Conn([("q1", trace)])
        self.texts = {1: "one", 2: "two"}
        self.top = 1  # the recipe the fake reranker returns
        self.settings: list[Settings] = []
        self.recorders: list[Any] = []
        self.connects = 0

        def connect(settings: Settings) -> Any:
            self.connects += 1
            return nullcontext(self.conn)

        def check(settings: Settings) -> RerankerInfo:
            self.settings.append(settings)
            return RerankerInfo(
                model_id="m", revision="r", device=settings.reranker_device, device_name="d",
                dtype=settings.reranker_dtype, max_length=4096, batch_size=16,
                instruction_version=None, instruction_sha256=None,
            )  # fmt: skip

        def build(settings: Settings, *, recorder: Any) -> Any:
            self.settings.append(settings)
            self.recorders.append(recorder)
            outcome = RerankOutcome((RerankResult(self.top, 0.5),), truncated=0)
            return SimpleNamespace(rerank=lambda *a, **k: outcome)

        monkeypatch.setattr(rerank_compare, "connect", connect)
        monkeypatch.setattr(
            rerank_compare,
            "fetch_texts",
            lambda conn, ids: {i: SimpleNamespace(text=self.texts[i]) for i in ids if i in self.texts},
        )
        monkeypatch.setattr(rerank_compare, "check_local_reranker", check)
        monkeypatch.setattr(rerank_compare, "LocalCrossEncoderReranker", build)

    def write_summary(self, **reranker: Any) -> None:
        reports = self.data_dir / "eval" / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        block = {"model_id": "m", "revision": "r", "max_length": 4096, **reranker}
        (reports / f"run_{RUN_ID}.json").write_text(json.dumps({"reranker": block}), encoding="utf-8")

    def run(self, device: str = "cuda") -> bool:
        args = argparse.Namespace(run_id=RUN_ID, variant="v1", device=device, data_dir=str(self.data_dir))
        return rerank_compare.run_rerank_compare(args, get_settings(env_file=None))


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Env:
    return Env(monkeypatch, tmp_path)


@pytest.mark.parametrize(("device", "dtype"), [("cpu", "float32"), ("cuda", "float16")])
def test_the_device_chooses_the_dtype(env: Env, device: str, dtype: str) -> None:
    env.write_summary()
    assert env.run(device) is True
    assert [(s.reranker_device, s.reranker_dtype) for s in env.settings] == [(device, dtype)] * 2


def test_the_recorder_writes_nothing(env: Env) -> None:
    env.run()
    (recorder,) = env.recorders
    before = (env.connects, list(env.conn.statements))
    recorder(
        ModelCall(
            run_id=RUN_ID,
            query_id="q1",
            variant="v1",
            step="rerank",
            model="m",
            backend="local",
            tokens_in=None,
            tokens_out=None,
            latency_ms=1,
            cost_usd=Decimal(0),
            cost_equivalent_usd=None,
            status="ok",
        )
    )
    assert (env.connects, env.conn.statements) == before


def test_a_differing_set_returns_false(env: Env) -> None:
    env.top = 2
    assert env.run() is False


def test_a_candidate_without_a_text_is_an_error(env: Env) -> None:
    del env.texts[2]
    with pytest.raises(RecipesRagError, match="not in the database"):
        env.run()


def test_a_run_without_reranked_traces_is_an_error(env: Env) -> None:
    env.conn.rows = [("q1", {"rerank": None})]
    with pytest.raises(RecipesRagError, match="no reranked traces"):
        env.run()


@pytest.mark.parametrize(
    ("name", "value"),
    [("model_id", "other"), ("revision", "old"), ("max_length", 512), ("instruction_sha256", "abc")],
)
def test_another_reranker_than_the_runs_is_refused(env: Env, name: str, value: object) -> None:
    env.write_summary(**{name: value})
    with pytest.raises(RecipesRagError, match=rf"{name}: run {value!r}, now "):
        env.run()
    assert env.recorders == []  # refused before the model is loaded


def test_a_missing_summary_only_warns(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        assert env.run() is True
    assert "no reranker recorded" in caplog.text
