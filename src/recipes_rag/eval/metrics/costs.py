"""Cost, latency, embedding maintenance and wrongly rejected recipes (FR-038, FR-042).

Pure aggregation over rows that `metrics.data` reads from the database: no model call, no randomness, so a
recomputed report is identical (FR-043).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from recipes_rag.dictionary import Dictionary
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.eval.judges.base import LLM_VARIANT
from recipes_rag.eval.metrics.states import NOT_JUDGED, StatesTable
from recipes_rag.eval.queries.checks import to_constraints
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.reference import tags_pass
from recipes_rag.index.job import EmbeddingRun


def cost_by_variant(rows: Iterable[tuple[str, float]]) -> dict[str, float]:
    """Sum of `llm_calls.cost_usd` per variant; the judges' own calls are not a variant's cost."""
    totals: dict[str, float] = defaultdict(float)
    for variant, cost in rows:
        if variant != LLM_VARIANT:
            totals[variant] += float(cost)
    return dict(totals)


@dataclass(frozen=True)
class Percentiles:
    p50: float
    p95: float
    n: int


@dataclass(frozen=True)
class VariantLatency:
    steps: Mapping[str, Percentiles]  # total, embed, parse, search, rerank, answer (those the variant ran)
    retried_calls: int
    queries: int  # traces without an error
    failed: int


def _percentiles(values: Sequence[float]) -> Percentiles:
    p50, p95 = np.percentile(np.asarray(values, dtype=float), [50, 95])
    return Percentiles(float(p50), float(p95), len(values))


def latency_stats(traces: Mapping[tuple[str, str], Mapping[str, Any]]) -> dict[str, VariantLatency]:
    """p50 and p95 per variant and step, and the retried-call count, from the stored traces (R11)."""
    timings: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    retried: dict[str, int] = defaultdict(int)
    ok: dict[str, int] = defaultdict(int)
    failed: dict[str, int] = defaultdict(int)
    for (variant, _), trace in sorted(traces.items()):
        if trace.get("error"):
            failed[variant] += 1
            continue
        ok[variant] += 1
        retried[variant] += int(trace.get("retried_calls") or 0)
        for step, millis in (trace.get("timings_ms") or {}).items():
            timings[variant][step].append(float(millis))
    variants = set(ok) | set(failed)
    return {
        v: VariantLatency(
            steps={step: _percentiles(values) for step, values in timings[v].items()},
            retried_calls=retried[v],
            queries=ok[v],
            failed=failed[v],
        )
        for v in sorted(variants)
    }


def vector_search_latency(
    latency: Mapping[str, VariantLatency], model_of_variant: Mapping[str, str]
) -> dict[str, Percentiles]:
    """The SQL search time of the V0 variants, per embedding model."""
    return {
        model: latency[variant].steps["search"]
        for variant, model in model_of_variant.items()
        if variant in latency and "search" in latency[variant].steps
    }


@dataclass(frozen=True)
class MaintenanceRow:
    storage_bytes: int | None
    recipes_per_s: float | None  # None: no full-run record survived ("not available")
    cost_usd: float | None


def embedding_maintenance(
    storage_bytes: Mapping[str, int], runs: Sequence[EmbeddingRun]
) -> dict[str, MaintenanceRow]:
    """Vector storage per model and the throughput and cost of its latest full embedding run."""
    latest: dict[str, EmbeddingRun] = {}
    for run in sorted(runs, key=lambda r: r.started_at):
        if run.mode == "full":
            latest[run.model_key] = run
    models = sorted(set(storage_bytes) | set(latest))
    return {
        model: MaintenanceRow(
            storage_bytes=storage_bytes.get(model),
            recipes_per_s=latest[model].recipes_per_s if model in latest else None,
            cost_usd=latest[model].cost_usd if model in latest else None,
        )
        for model in models
    }


@dataclass(frozen=True)
class RerankerSessionRow:
    session_id: str
    uptime_s: int | None
    cost_usd: float
    rerank_calls: int


@dataclass(frozen=True)
class RerankerHosting:
    sessions: tuple[RerankerSessionRow, ...]
    total_cost_usd: float
    per_reranked_query_usd: float | None
    estimate: bool  # always True: computed from the configured prices, not the billed amount
    price_source: str
    price_date: str


def reranker_hosting(
    sessions: Sequence[RerankerSessionRow], *, reranked_queries: int, price_source: str, price_date: str
) -> RerankerHosting:
    total = sum(s.cost_usd for s in sessions)
    return RerankerHosting(
        sessions=tuple(sessions),
        total_cost_usd=total,
        per_reranked_query_usd=total / reranked_queries if reranked_queries else None,
        estimate=True,
        price_source=price_source,
        price_date=price_date,
    )


@dataclass(frozen=True)
class RejectedShare:
    pool: int
    rejected: int  # the system filter drops them under the query's ideal constraints
    wrongly_rejected: int  # ... and the constraint judge finds them satisfying

    @property
    def share(self) -> float:
        return self.wrongly_rejected / self.pool if self.pool else 0.0


@dataclass(frozen=True)
class WronglyRejected:
    per_query: Mapping[str, RejectedShare]
    mean_share: float  # mean of the per-query shares
    pooled_share: float  # all wrongly rejected over all pool recipes


def wrongly_rejected(
    queries: Sequence[EvalQuery],
    pool: Mapping[str, Sequence[int]],
    tags: Mapping[int, RecipeTags],
    states: StatesTable,
    dictionary: Dictionary,
) -> WronglyRejected:
    """FR-038: pool recipes the system tags reject under the ideal constraints that the judge accepts.

    The predicate is the one that builds the rejected sample (`eval.reference.tags_pass`). A recipe whose
    state is unknown does not count as satisfying.
    """
    per_query: dict[str, RejectedShare] = {}
    for query in queries:
        if query.kind != "feasible":
            continue
        constraints = to_constraints(query.constraints)
        recipes = pool.get(query.query_id, ())
        if not recipes:
            continue  # no pool, nothing to reject: the query stays out of the mean
        rejected = wrong = 0
        for recipe_id in recipes:
            empty = RecipeTags(recipe_id, frozenset(), frozenset(), frozenset())
            if tags_pass(tags.get(recipe_id) or empty, constraints, dictionary):
                continue
            rejected += 1
            status = states.get((query.query_id, recipe_id), NOT_JUDGED)
            wrong += status.constraint == "satisfies"
        per_query[query.query_id] = RejectedShare(len(recipes), rejected, wrong)
    shares = [r.share for r in per_query.values()]
    total_pool = sum(r.pool for r in per_query.values())
    return WronglyRejected(
        per_query=per_query,
        mean_share=sum(shares) / len(shares) if shares else 0.0,
        pooled_share=sum(r.wrongly_rejected for r in per_query.values()) / total_pool if total_pool else 0.0,
    )
