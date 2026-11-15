"""Cost, latency, embedding maintenance and wrongly rejected recipes (T068, FR-038, FR-042)."""

from __future__ import annotations

import pytest
from metrics_fixtures import (
    E1,
    F1,
    F2,
    JUDGED,
    QUERIES,
    QUESTIONS,
    recipes_by_query,
)

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.eval.metrics.costs import (
    RerankerSessionRow,
    cost_by_variant,
    embedding_maintenance,
    latency_stats,
    reranker_hosting,
    vector_search_latency,
    wrongly_rejected,
)
from recipes_rag.eval.metrics.states import returned_states
from recipes_rag.index.job import EmbeddingRun


def test_cost_per_variant_sums_the_calls_and_leaves_the_judges_out() -> None:
    rows = [("v1", 0.25), ("v1", 0.5), ("v0_titan", 0.001), ("judge:llm", 9.0)]
    assert cost_by_variant(rows) == {"v1": pytest.approx(0.75), "v0_titan": pytest.approx(0.001)}


def _trace(total: int, search: int, *, retried: int = 0, **extra: int) -> dict[str, object]:
    return {
        "timings_ms": {"total": total, "search": search, **extra},
        "retried_calls": retried,
        "error": None,
    }


TRACES = {
    ("v0_titan", "q1"): _trace(100, 10, embed=40),
    ("v0_titan", "q2"): _trace(120, 20, embed=50),
    ("v0_titan", "q3"): _trace(140, 30, embed=60, retried=1),
    ("v0_titan", "q4"): _trace(160, 40, embed=70),
    ("v1", "q1"): _trace(900, 12, parse=500, answer=300),
    ("v1", "q2"): _trace(1100, 14, parse=600, answer=400, retried=2),
    ("v0_bge", "q1"): _trace(30, 5),
}


def test_latency_percentiles_per_variant_and_step() -> None:
    stats = latency_stats(TRACES)
    total = stats["v0_titan"].steps["total"]
    assert (total.p50, total.p95, total.n) == (pytest.approx(130.0), pytest.approx(157.0), 4)
    search = stats["v0_titan"].steps["search"]
    assert (search.p50, search.p95) == (pytest.approx(25.0), pytest.approx(38.5))
    assert set(stats["v1"].steps) == {
        "total",
        "search",
        "parse",
        "answer",
    }  # a step a variant never ran is absent


def test_the_retried_calls_are_counted_per_variant() -> None:
    stats = latency_stats(TRACES)
    assert stats["v0_titan"].retried_calls == 1
    assert stats["v1"].retried_calls == 2
    assert stats["v0_bge"].retried_calls == 0


def test_a_failed_query_has_no_timings_to_report() -> None:
    traces = {**TRACES, ("v1", "q3"): {"timings_ms": {"total": 5000}, "retried_calls": 0, "error": "boom"}}
    stats = latency_stats(traces)
    assert stats["v1"].steps["total"].n == 2
    assert stats["v1"].failed == 1


def test_vector_search_latency_is_read_from_the_v0_traces_per_model() -> None:
    per_model = vector_search_latency(latency_stats(TRACES), {"v0_titan": "titan", "v0_bge": "bge"})
    assert per_model["titan"].p50 == pytest.approx(25.0)
    assert per_model["bge"].p50 == pytest.approx(5.0)
    assert "qwen" not in per_model


def _run(model: str, mode: str, *, per_s: float, cost: float | None) -> EmbeddingRun:
    return EmbeddingRun(
        run_id=f"r-{model}-{mode}",
        model_key=model,
        model_id=model,
        model_revision=None,
        mode=mode,
        started_at="2026-11-03T00:00:00+00:00",
        elapsed_s=100.0,
        embedded=1000,
        failed=0,
        skipped_stale=0,
        failures=(),
        recipes_per_s=per_s,
        projected_full_s=None,
        input_tokens=None,
        cost_usd=cost,
        price_per_million_usd=None,
        price_source=None,
        truncated=None,
        truncated_share=None,
        device=None,
    )


def test_embedding_maintenance_joins_storage_with_the_full_run_records() -> None:
    runs = [
        _run("bge", "benchmark", per_s=1.0, cost=None),
        _run("bge", "full", per_s=239.3, cost=None),
        _run("titan", "full", per_s=8.0, cost=1.84),
    ]
    rows = embedding_maintenance({"bge": 51_000_000, "titan": 205_000_000, "qwen": 205_000_000}, runs)
    assert rows["bge"].storage_bytes == 51_000_000
    assert rows["bge"].recipes_per_s == pytest.approx(239.3)  # the full run, not the benchmark
    assert rows["titan"].cost_usd == pytest.approx(1.84)
    assert rows["qwen"].recipes_per_s is None  # no record survived: "not available"
    assert rows["qwen"].storage_bytes == 205_000_000


def test_reranker_hosting_is_an_estimate_with_its_price_source() -> None:
    sessions = [
        RerankerSessionRow("s1", uptime_s=3600, cost_usd=4.75, rerank_calls=200),
        RerankerSessionRow("s2", uptime_s=1800, cost_usd=2.375, rerank_calls=100),
    ]
    hosting = reranker_hosting(
        sessions, reranked_queries=150, price_source="price list", price_date="2026-11-14"
    )
    assert hosting.total_cost_usd == pytest.approx(7.125)
    assert hosting.per_reranked_query_usd == pytest.approx(7.125 / 150)
    assert hosting.estimate is True
    assert (hosting.price_source, hosting.price_date) == ("price list", "2026-11-14")
    assert [s.session_id for s in hosting.sessions] == ["s1", "s2"]


def test_reranker_hosting_without_sessions_or_queries() -> None:
    empty = reranker_hosting([], reranked_queries=0, price_source="x", price_date="y")
    assert empty.total_cost_usd == 0.0
    assert empty.per_reranked_query_usd is None


def _tags(recipe_id: int, *, vegan: bool) -> RecipeTags:
    return RecipeTags(recipe_id, frozenset(), frozenset(), frozenset({Diet.VEGAN}) if vegan else frozenset())


def test_wrongly_rejected_counts_pool_recipes_the_filter_drops_and_the_judge_accepts(
    dictionary: Dictionary,
) -> None:
    pool = {F1: [901, 902, 104, 105, 903], F2: [301, 305], E1: [601]}
    tags = {
        901: _tags(901, vegan=True),  # passes the filter
        902: _tags(902, vegan=False),  # rejected, the judge says satisfies: wrongly rejected
        104: _tags(104, vegan=False),  # rejected, the judge says violates: rightly rejected
        105: _tags(105, vegan=False),  # rejected, unknown: does not count as satisfying
        903: _tags(903, vegan=True),
        301: _tags(301, vegan=False),  # rejected, satisfies
        305: _tags(305, vegan=False),  # rejected, violates
    }
    states = returned_states(recipes_by_query(), QUESTIONS, feasible={F1, F2}, judged=JUDGED)
    result = wrongly_rejected(QUERIES, pool, tags, states, dictionary)
    assert result.per_query[F1].pool == 5
    assert result.per_query[F1].rejected == 3
    assert result.per_query[F1].wrongly_rejected == 1
    assert result.per_query[F1].share == pytest.approx(0.2)
    assert result.per_query[F2].share == pytest.approx(0.5)
    assert E1 not in result.per_query  # only feasible queries
    assert result.mean_share == pytest.approx(0.35)
    assert result.pooled_share == pytest.approx(2 / 7)
