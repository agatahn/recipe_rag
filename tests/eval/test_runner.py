"""Planning and executing a run (T050): ids, selection, resumption, failures, expired login."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from recipes_rag.config import get_settings
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.pipeline import PipelineResult, Trace, VariantOutput
from recipes_rag.errors import CredentialsExpiredError, EvalInputError, ModelCallError
from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints
from recipes_rag.eval.runs import runner as runner_module
from recipes_rag.eval.runs.runner import execute, override_for, plan_run, write_summary
from recipes_rag.variants.registry import VARIANTS

FP = "a1b2c3d4e5f60718"
PH = "99887766aabbccdd"
NOW = datetime(2026, 11, 19, 12, 0, 0, tzinfo=UTC)
FREE = ("v0_bge", "v0_titan", "v0_qwen", "v1_no_rerank")


def query(query_id: str, *, status: str = "active", kind: str = "feasible") -> EvalQuery:
    split = query_id.split("-")[0]
    return EvalQuery(
        query_id=query_id,
        text=f"text of {query_id}",
        kind=kind,  # pyright: ignore[reportArgumentType]
        split=split,  # pyright: ignore[reportArgumentType]
        topic_kind="concrete" if kind == "feasible" else None,
        constraints=QueryConstraints(
            topic=None,
            search_text="soup",
            keywords=["soup"],
            diets=[],
            exclude_ingredients=[],
            require_ingredients=[],
        ),
        candidate_count=None if kind == "contradiction" else 10,
        template_id="t",
        status=status,  # pyright: ignore[reportArgumentType]
    )


QUERIES = [
    query("dev-feasible-01"),
    query("dev-feasible-02"),
    query("dev-empty-01", kind="empty"),
    query("test-feasible-01", status="frozen"),
    query("test-empty-01", kind="empty", status="replaced"),
    query("test-empty-02", kind="empty", status="frozen"),
]


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    return get_settings(env_file=None)


def plan(settings, split: str = "dev", variants: tuple[str, ...] = FREE, **kwargs: Any):
    defaults: dict[str, Any] = {
        "queries": QUERIES, "fingerprint": FP, "pipeline_hash": PH, "git_sha": "abc1234def", "now": NOW,
    }  # fmt: skip
    return plan_run(split, variants, settings, **{**defaults, **kwargs})


def test_run_ids(settings) -> None:
    assert plan(settings).run_id == "dev-a1b2c3d4-abc1234-20261119T120000Z"
    assert plan(settings, "test").run_id == "test-a1b2c3d4-99887766"


def test_it_selects_the_active_queries_of_the_split_and_skips_replaced(settings) -> None:
    assert [q.query_id for q in plan(settings).queries] == [
        "dev-empty-01",
        "dev-feasible-01",
        "dev-feasible-02",
    ]
    assert [q.query_id for q in plan(settings, "test").queries] == ["test-empty-02", "test-feasible-01"]


def test_pending_pairs_cover_every_query_and_variant(settings) -> None:
    result = plan(settings, variants=("v0_bge", "v1_no_rerank"))
    assert len(result.pending) == 3 * 2


def test_test_runs_refuse_query_and_concurrency_options(settings) -> None:
    with pytest.raises(EvalInputError, match="one at a time"):
        plan(settings, "test", query_ids=["test-feasible-01"])
    with pytest.raises(EvalInputError, match="one at a time"):
        plan(settings, "test", concurrency=4)
    assert plan(settings, "test").concurrency == 1


def test_dev_runs_can_pick_queries_and_concurrency(settings) -> None:
    result = plan(settings, query_ids=["dev-feasible-02"], concurrency=3)
    assert [q.query_id for q in result.queries] == ["dev-feasible-02"]
    assert result.concurrency == 3
    with pytest.raises(EvalInputError, match="not found"):
        plan(settings, query_ids=["dev-feasible-99"])


def test_reranked_variants_are_refused_with_a_reason_and_the_others_run(settings) -> None:
    result = plan(settings, variants=("v1", "v1_no_rerank", "v0_bge"))
    assert set(result.variants) == {"v1_no_rerank", "v0_bge"}
    assert "reranker" in result.refused["v1"]
    assert plan(settings, variants=("v1",), reranker_available=True).variants == ("v1",)


def test_resume_runs_only_pairs_without_a_stored_result(settings) -> None:
    stored = {("dev-feasible-01", "v0_bge"), ("dev-empty-01", "v0_bge")}
    result = plan(settings, variants=("v0_bge",), resume="dev-old-run", stored=stored)
    assert result.run_id == "dev-old-run"
    assert [q.query_id for q, _ in result.pending] == ["dev-feasible-02"]
    with pytest.raises(EvalInputError, match="not a dev run"):
        plan(settings, resume="test-old-run")


def test_unknown_variants_are_refused(settings) -> None:
    with pytest.raises(EvalInputError, match="unknown variants"):
        plan(settings, variants=("v9",))


def test_only_the_oracle_gets_the_ideal_parse() -> None:
    q = QUERIES[0]
    assert override_for(VARIANTS["v1"], q) is None
    oracle = override_for(VARIANTS["v1_oracle"], q)
    assert isinstance(oracle, ParsedQuery)
    assert oracle.search_text == "soup"


def fake_result(ok: bool = True) -> PipelineResult:
    if ok:
        return PipelineResult(VariantOutput(recipe_ids=[1], answer="a", status="ok"), Trace(variant="x"))
    return PipelineResult(None, Trace(variant="x", error="boom"))


class Calls:
    def __init__(self, fail: set[tuple[str, str]] = frozenset(), expire_after: int | None = None) -> None:  # pyright: ignore[reportArgumentType]
        self.fail, self.expire_after = fail, expire_after
        self.seen: list[tuple[str, str]] = []
        self.stored: list[tuple[str, str, str]] = []
        self.lock = threading.Lock()

    def run_query(self, spec, text, deps, *, run_id, query_id, constraints_override=None):
        with self.lock:
            self.seen.append((query_id, spec.name))
            count = len(self.seen)
        if self.expire_after is not None and count > self.expire_after:
            raise CredentialsExpiredError("expired")
        return fake_result((query_id, spec.name) not in self.fail)

    def sink(self, run_id, query_id, variant, result) -> None:
        with self.lock:
            self.stored.append((run_id, query_id, variant))


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    holder = Calls()
    monkeypatch.setattr(runner_module, "run_query", holder.run_query)
    return holder


DEPS: Any = object()


def test_every_pair_is_run_and_stored_once(settings, calls: Calls) -> None:
    result = plan(settings, variants=("v0_bge", "v1_no_rerank"), concurrency=3)
    summary = execute(result, DEPS, calls.sink)
    assert len(calls.seen) == len(calls.stored) == 6
    assert summary.counts["v0_bge"] == {"ok": 3, "pending": 0}
    assert summary.complete


def test_a_failed_query_is_stored_and_counted(settings, monkeypatch: pytest.MonkeyPatch) -> None:
    holder = Calls(fail={("dev-feasible-01", "v0_bge")})
    monkeypatch.setattr(runner_module, "run_query", holder.run_query)
    summary = execute(plan(settings, variants=("v0_bge",)), DEPS, holder.sink)
    assert len(holder.stored) == 3  # the failed pair is stored too (as a trace with an error)
    assert summary.counts["v0_bge"]["failed"] == 1
    assert summary.failures == [{"query_id": "dev-feasible-01", "variant": "v0_bge", "error": "boom"}]
    assert not summary.complete


def test_an_expired_login_stops_the_run_without_marking_failures(
    settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder = Calls(expire_after=2)
    monkeypatch.setattr(runner_module, "run_query", holder.run_query)
    summary = execute(plan(settings, variants=("v0_bge", "v0_qwen")), DEPS, holder.sink)
    assert summary.stopped is not None
    assert "aws login" in summary.stopped
    assert summary.failures == []
    assert len(holder.stored) == 2
    assert sum(c["pending"] for c in summary.counts.values()) == 4
    assert not summary.complete


def test_the_summary_is_written_with_the_contract_fields(settings, calls: Calls, tmp_path: Path) -> None:
    summary = execute(plan(settings, variants=("v0_bge", "v1")), DEPS, calls.sink)
    path = write_summary(summary, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == f"run_{summary.run_id}.json"
    assert {"counts", "failures", "cost_usd", "duration_s", "fingerprint", "dirty", "complete"} <= set(data)
    assert "v1" in data["refused_variants"]


def test_the_summary_records_the_fingerprint_of_each_variant_that_ran(
    settings, calls: Calls, tmp_path: Path
) -> None:
    own = {"v0_bge": "b" * 64, "v1_no_rerank": "n" * 64, "v0_titan": "t" * 64}
    summary = execute(
        plan(settings, variants=("v0_bge", "v1_no_rerank"), variant_fingerprints=own), DEPS, calls.sink
    )
    data = json.loads(write_summary(summary, tmp_path).read_text(encoding="utf-8"))
    assert data["variant_fingerprints"] == {
        "v0_bge": "b" * 64,
        "v1_no_rerank": "n" * 64,
    }  # only those that ran


def test_modelcallerror_type_is_a_pipeline_concern_not_the_runners() -> None:
    assert issubclass(ModelCallError, Exception)  # failures arrive as error traces, never as exceptions
