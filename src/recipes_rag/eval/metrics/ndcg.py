"""nDCG@10, D* and the retrieval gap (FR-037).

Gain is the topic grade times the gate (gated: the recipe satisfies the constraints) or the grade alone
(ungated). An unknown state or grade gives gain 0 and its share is reported. DCG = sum of gain_i / log2(i+1).
The ideal ranking takes the ten highest gains of the query's judged set: its judged pool recipes plus every
recipe the report's runs returned for it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import log2

from recipes_rag.eval.metrics.model import TOP_K, ResultRow
from recipes_rag.eval.metrics.states import NOT_JUDGED, RecipeStatus, StatesTable, is_relevant


def dcg(gains: Sequence[float]) -> float:
    return sum(gain / log2(position + 1) for position, gain in enumerate(gains, start=1))


def judged_set(
    query_id: str, results: Iterable[ResultRow], judged_pool: Mapping[str, Sequence[int]]
) -> list[int]:
    """Judged pool recipes first, then every recipe a run returned for the query, without repeats."""
    ids = list(judged_pool.get(query_id, ()))
    for row in results:
        if row.query_id == query_id:
            ids.extend(row.recipe_ids)
    return list(dict.fromkeys(ids))


def _gated(status: RecipeStatus) -> int:
    return (status.grade or 0) if status.constraint == "satisfies" else 0


def _ungated(status: RecipeStatus) -> int:
    return status.grade or 0


@dataclass(frozen=True)
class RankingMetrics:
    dcg_gated: float
    idcg_gated: float
    ndcg_gated: float | None  # None when no recipe has any gain: undefined, not zero
    dcg_ungated: float
    idcg_ungated: float
    ndcg_ungated: float | None
    d_star: int  # satisfying, relevant recipes of the judged set
    unknown_gains: int  # returned recipes whose gain is 0 only because a state or grade is unknown
    returned_top: int


def _ratio(value: float, ideal: float) -> float | None:
    return value / ideal if ideal > 0 else None


def ranking_metrics(
    row: ResultRow, query_id: str, states: StatesTable, judged_ids: Sequence[int]
) -> RankingMetrics:
    def status(recipe_id: int) -> RecipeStatus:
        return states.get((query_id, recipe_id), NOT_JUDGED)

    returned = [status(r) for r in row.recipe_ids[:TOP_K]]
    pool = [status(r) for r in judged_ids]
    ideal_gated = sorted((_gated(s) for s in pool), reverse=True)[:TOP_K]
    ideal_ungated = sorted((_ungated(s) for s in pool), reverse=True)[:TOP_K]
    dcg_gated, dcg_ungated = dcg([_gated(s) for s in returned]), dcg([_ungated(s) for s in returned])
    idcg_gated, idcg_ungated = dcg(ideal_gated), dcg(ideal_ungated)
    return RankingMetrics(
        dcg_gated=dcg_gated,
        idcg_gated=idcg_gated,
        ndcg_gated=_ratio(dcg_gated, idcg_gated),
        dcg_ungated=dcg_ungated,
        idcg_ungated=idcg_ungated,
        ndcg_ungated=_ratio(dcg_ungated, idcg_ungated),
        d_star=sum(s.constraint == "satisfies" and is_relevant(s) for s in pool),
        unknown_gains=sum(
            s.constraint != "violates" and (s.constraint == "unknown" or s.grade is None) for s in returned
        ),
        returned_top=len(returned),
    )


def retrieval_gap(d_star: int, combined_lo_hits: int) -> float:
    """Achievable precision min(1, D*/10) minus strict combined P@10 at the lower bound."""
    return min(1.0, d_star / TOP_K) - combined_lo_hits / TOP_K
