"""Planning and executing a run (T050): ids, selection, resumption, failures, expired login."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from reranker_env import fake_reranker_env

from recipes_rag.config import get_settings
from recipes_rag.core.answer import Answer
from recipes_rag.core.embeddings.models import EmbeddingModel
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.pipeline import PipelineDeps, PipelineResult, Trace, VariantOutput
from recipes_rag.core.rerank import RerankerInfo, RerankOutcome, RerankResult
from recipes_rag.core.search import RecipeDoc, SearchHit
from recipes_rag.core.topics import load_topics
from recipes_rag.dictionary import load_dictionary
from recipes_rag.errors import CredentialsExpiredError, EvalInputError, ModelCallError, RerankerError
from recipes_rag.eval import cli
from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints
from recipes_rag.eval.runs import commands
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


# --- the reranker in a run (005-local-reranker) -------------------------------------------------


class _Search:
    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        return [SearchHit(i, i, None, 1 / (60 + i)) for i in (5, 6, 7)]

    def vector_top(self, model: EmbeddingModel, qvec: np.ndarray, k: int) -> list[SearchHit]:
        raise AssertionError("v1 does not use the V0 search")

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]:
        return {i: RecipeDoc(i, f"Title {i}", ("a",), ("b",), f"text {i}") for i in ids}


class _Encoder:
    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        return np.zeros(1024, dtype=np.float32), None


class _Parser:
    def parse(self, query: str, *, run_id: str, query_id: str, variant: str) -> ParsedQuery:
        return ParsedQuery(search_text="soup", keywords=["soup"])


class _Answerer:
    def answer(self, query, recipes, *, run_id, query_id, variant) -> Answer:
        return Answer("Make the first one.", 0, 1)


class _Reranker:
    """Fails on `fail_query`; otherwise keeps the order and reports `truncated` documents cut."""

    def __init__(self, fail_query: str | None = None, truncated: int = 0) -> None:
        self.fail_query, self.truncated = fail_query, truncated
        self.calls: list[str] = []

    def rerank(self, query, docs, top_n, *, run_id, query_id, variant) -> RerankOutcome:
        self.calls.append(query_id)
        if query_id == self.fail_query:
            raise RerankerError("rerank failed: CUDA out of memory")
        results = tuple(RerankResult(i, 1.0 - n / 10) for n, (i, _) in enumerate(docs[:top_n]))
        return RerankOutcome(results, truncated=self.truncated)


def _v1_deps(settings, reranker: _Reranker) -> PipelineDeps:
    return PipelineDeps(
        search=_Search(),
        encoders={"titan": _Encoder()},
        answerer=_Answerer(),
        recorder=lambda call: None,
        settings=settings,
        dictionary=load_dictionary(),
        parser=_Parser(),
        reranker=reranker,
        topics={t.name: t for t in load_topics()},
    )


def test_failed_rerank_query_counted_run_continues(settings) -> None:
    """AC-2.4: a rerank failure on one query records it as failed with the reason; the run goes on,
    counts it, and calls the reranker once per query (no retry on another device)."""
    reranker = _Reranker(fail_query="dev-feasible-01")
    stored: list[str] = []
    run = plan(settings, variants=("v1",), reranker_available=True, concurrency=1)
    summary = execute(run, _v1_deps(settings, reranker), lambda r, q, v, result: stored.append(q))
    assert sorted(reranker.calls) == ["dev-empty-01", "dev-feasible-01", "dev-feasible-02"]
    assert len(stored) == 3
    assert (summary.counts["v1"]["failed"], summary.counts["v1"]["ok"]) == (1, 2)
    (failure,) = summary.failures
    assert (failure["query_id"], failure["variant"]) == ("dev-feasible-01", "v1")
    assert "out of memory" in failure["error"]
    assert summary.refused_variants == {}
    assert not summary.complete


@pytest.mark.parametrize(("variant", "expected"), [("v1", True), ("v1_no_rerank", False)])
def test_summary_has_reranker_info_and_truncation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variant: str, expected: bool
) -> None:
    """AC-1.4, AC-3.2: the summary of a run with a reranked variant names the model, revision, device and
    dtype and sums the truncated documents; a run without one records neither."""
    fake_reranker_env(monkeypatch, usable=True)
    settings = get_settings(env_file=None)
    summaries: list[Any] = []
    monkeypatch.setattr(commands, "_check_queries_loaded", lambda settings, ids: None)
    monkeypatch.setattr(commands, "_sink", lambda settings: lambda r, q, v, result: None)
    monkeypatch.setattr(commands, "_finish", lambda summary, s, d: summaries.append(summary) or True)

    class FakeGit:
        def __call__(self, args: Sequence[str]) -> str:
            return "" if args[0] == "status" else "abc1234\n"

    args = cli.build_parser().parse_args(
        ["--data-dir", str(tmp_path), "run", "--split", "dev", "--variant", variant, "--concurrency", "1"]
    )
    assert commands.run_command(
        args,
        settings,
        build=lambda s, specs: _v1_deps(settings, _Reranker(truncated=2)),
        preflight_fn=lambda s, models: [],
        git=FakeGit(),
    )
    (summary,) = summaries
    data = summary.to_dict()
    if not expected:
        assert data["reranker"] is None
        assert data["rerank_truncated"] == 0
        return
    info = data["reranker"]
    assert info["model_id"] == "cross-encoder/ettin-reranker-150m-v1"
    assert (info["revision"], info["device"], info["device_name"], info["dtype"]) == (
        "abc", "cuda", "Fake GPU", "float16",
    )  # fmt: skip
    # every dev query of the real query file reranked 2 truncated documents each (refused ones count none)
    reranked = data["counts"]["v1"]["ok"]
    assert reranked > 0
    assert data["rerank_truncated"] == 2 * reranked
    assert json.loads(json.dumps(data))["reranker"] == info


@pytest.mark.parametrize(("reranked_done", "recorded"), [(True, False), (False, True)])
def test_the_summary_names_a_reranker_only_when_reranked_pairs_are_pending(
    settings, calls: Calls, reranked_done: bool, recorded: bool
) -> None:
    info = RerankerInfo("m", "r", "cpu", "cpu", "float32", 4096, 16, None, None)
    stored = {(q.query_id, "v1") for q in QUERIES} if reranked_done else set()
    run = plan(
        settings, variants=("v1", "v0_bge"), reranker_available=True, reranker=info,
        resume="dev-old-run", stored=stored,
    )  # fmt: skip
    assert (execute(run, DEPS, calls.sink).reranker is not None) is recorded
