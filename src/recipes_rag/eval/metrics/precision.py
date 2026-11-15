"""Strict precision at both unknown bounds, violations, refusals and filter integrity (FR-037, SC-002).

Lower bound: an unknown constraint state or an unknown topic grade counts as wrong. Upper bound: both count
as right. A violating recipe is wrong at both. The denominator of P@10 is always 10, so a short list loses.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from recipes_rag.core.contradictions import Constraints
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.eval.metrics.model import TOP_K, ResultRow
from recipes_rag.eval.metrics.states import NOT_JUDGED, RecipeStatus, StatesTable, is_relevant
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.reference import tags_pass

SUBSETS = ("all", "d10", "concrete", "abstract")
MIN_SUPPLY = 10  # the "D >= 10" subset of FR-040


@dataclass(frozen=True)
class PrecisionMetrics:
    """What one variant did on one query, over its first ten returned recipes."""

    variant: str
    query_id: str
    kind: str
    refused: bool
    returned: int
    combined_lo: int
    combined_hi: int
    constraint_lo: int
    constraint_hi: int
    violations: int  # confirmed
    violations_with_unknown: int  # confirmed plus unknown (the pessimistic count)
    determined: int  # recipes whose combined correctness is known: the denominator of precision on returned
    determined_hits: int
    unknown_constraint: Mapping[str, int]  # recipes per source of an unknown constraint state (FR-039)
    unknown_topic: Mapping[str, int]  # recipes per source of an unknown topic grade
    unknown_recipes: int  # recipes with an unknown constraint state

    @property
    def combined_p10_lo(self) -> float:
        return self.combined_lo / TOP_K

    @property
    def combined_p10_hi(self) -> float:
        return self.combined_hi / TOP_K

    @property
    def constraint_p10_lo(self) -> float:
        return self.constraint_lo / TOP_K

    @property
    def constraint_p10_hi(self) -> float:
        return self.constraint_hi / TOP_K

    @property
    def precision_returned(self) -> float | None:
        return self.determined_hits / self.determined if self.determined else None


def precision_metrics(row: ResultRow, query: EvalQuery, states: StatesTable) -> PrecisionMetrics:
    ids = row.recipe_ids[:TOP_K]
    statuses: list[RecipeStatus] = []
    if query.kind != "contradiction":  # nothing can satisfy it: no judgment is read (FR-033)
        statuses = [states.get((row.query_id, recipe_id), NOT_JUDGED) for recipe_id in ids]
    constraint_sources: Counter[str] = Counter()
    topic_sources: Counter[str] = Counter()
    combined_lo = combined_hi = constraint_lo = constraint_hi = determined = determined_hits = 0
    violations = with_unknown = unknown_recipes = 0
    for status in statuses:
        satisfies, violates = status.constraint == "satisfies", status.constraint == "violates"
        relevant = is_relevant(status)
        combined_lo += satisfies and relevant
        combined_hi += (not violates) and (status.grade is None or relevant)
        constraint_lo += satisfies
        constraint_hi += not violates
        violations += violates
        with_unknown += violates or status.constraint == "unknown"
        if status.constraint == "unknown":
            unknown_recipes += 1
            constraint_sources.update(status.sources)
        if status.grade_source is not None:
            topic_sources[status.grade_source] += 1
        if violates or (satisfies and status.grade is not None):
            determined += 1
            determined_hits += satisfies and relevant
    return PrecisionMetrics(
        variant=row.variant,
        query_id=row.query_id,
        kind=query.kind,
        refused=row.refused,
        returned=len(ids),
        combined_lo=combined_lo,
        combined_hi=combined_hi,
        constraint_lo=constraint_lo,
        constraint_hi=constraint_hi,
        violations=violations,
        violations_with_unknown=with_unknown,
        determined=determined,
        determined_hits=determined_hits,
        unknown_constraint=dict(constraint_sources),
        unknown_topic=dict(topic_sources),
        unknown_recipes=unknown_recipes,
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


@dataclass(frozen=True)
class FeasibleSummary:
    queries: int
    combined_p10_lo: float
    combined_p10_hi: float
    constraint_p10_lo: float
    constraint_p10_hi: float
    violations: float
    violations_with_unknown: float
    violation_share: float  # queries with at least one confirmed violation
    precision_returned: float | None  # mean over the queries where it is defined
    precision_undefined: int
    returned_mean: float
    short_share: float  # queries with fewer than ten returned
    false_refusals: int


def summarize_feasible(rows: Sequence[PrecisionMetrics]) -> FeasibleSummary:
    defined = [r.precision_returned for r in rows if r.precision_returned is not None]
    return FeasibleSummary(
        queries=len(rows),
        combined_p10_lo=_mean([r.combined_p10_lo for r in rows]),
        combined_p10_hi=_mean([r.combined_p10_hi for r in rows]),
        constraint_p10_lo=_mean([r.constraint_p10_lo for r in rows]),
        constraint_p10_hi=_mean([r.constraint_p10_hi for r in rows]),
        violations=_mean([r.violations for r in rows]),
        violations_with_unknown=_mean([r.violations_with_unknown for r in rows]),
        violation_share=_mean([r.violations > 0 for r in rows]),
        precision_returned=_mean(defined) if defined else None,
        precision_undefined=len(rows) - len(defined),
        returned_mean=_mean([r.returned for r in rows]),
        short_share=_mean([r.returned < TOP_K for r in rows]),
        false_refusals=sum(r.refused for r in rows),
    )


@dataclass(frozen=True)
class EmptySummary:
    queries: int
    violations: float
    violations_with_unknown: float
    violation_share: float
    correct_refusals: int
    admitted: tuple[str, ...]  # `empty` queries on which the variant returned recipes (FR-037)


def summarize_empty(rows: Sequence[PrecisionMetrics]) -> EmptySummary:
    return EmptySummary(
        queries=len(rows),
        violations=_mean([r.violations for r in rows]),
        violations_with_unknown=_mean([r.violations_with_unknown for r in rows]),
        violation_share=_mean([r.violations > 0 for r in rows]),
        correct_refusals=sum(r.refused for r in rows),
        admitted=tuple(sorted(r.query_id for r in rows if not r.refused and r.returned > 0)),
    )


@dataclass(frozen=True)
class ContradictionSummary:
    queries: int
    correct_refusals: int


def summarize_contradiction(rows: Sequence[PrecisionMetrics]) -> ContradictionSummary:
    return ContradictionSummary(queries=len(rows), correct_refusals=sum(r.refused for r in rows))


def select_subset(
    rows: Sequence[PrecisionMetrics], queries: Sequence[EvalQuery], name: str
) -> list[PrecisionMetrics]:
    """The feasible rows of a subset: `all`, `d10` (frozen D >= 10), `concrete` or `abstract` (FR-040)."""
    if name not in SUBSETS:
        raise ValueError(f"unknown subset {name!r}; expected one of {SUBSETS}")
    by_id = {q.query_id: q for q in queries}

    def keep(query: EvalQuery) -> bool:
        if query.kind != "feasible":
            return False
        return {
            "all": True,
            "d10": query.supply_d is not None and query.supply_d >= MIN_SUPPLY,
            "concrete": query.topic_kind == "concrete",
            "abstract": query.topic_kind == "abstract",
        }[name]

    return [r for r in rows if r.query_id in by_id and keep(by_id[r.query_id])]


@dataclass(frozen=True)
class IntegrityViolation:
    """A returned recipe whose system tags fail the constraints its variant searched with (SC-002)."""

    variant: str
    query_id: str
    recipe_id: int


def searched_constraints(trace: Mapping[str, Any]) -> Constraints | None:
    """The hard constraints a V1 variant filtered on, from its trace; None when it searched with none."""
    parse, mapping = trace.get("parse"), trace.get("mapping")
    if not parse or not mapping:
        return None
    return Constraints(
        diets=frozenset(Diet(d) for d in parse.get("diets", ())),
        exclude=frozenset(mapping["exclude"]["entries"]),
        require=frozenset(mapping["require"]["entries"]),
    )


def filter_integrity(
    results: Sequence[ResultRow],
    traces: Mapping[tuple[str, str], Mapping[str, Any]],
    tags: Mapping[int, RecipeTags],
    dictionary: Dictionary,
    *,
    filtered_variants: Collection[str],
) -> list[IntegrityViolation]:
    """Returned recipes of filtered variants that fail the constraints the variant searched with.

    A recipe without tags (no recognised ingredient line) fails any diet and any requirement.
    """
    found: list[IntegrityViolation] = []
    for row in results:
        if row.variant not in filtered_variants:
            continue
        trace = traces.get((row.variant, row.query_id))
        constraints = searched_constraints(trace) if trace else None
        if constraints is None:
            continue
        for recipe_id in row.recipe_ids:
            recipe_tags = tags.get(recipe_id) or RecipeTags(recipe_id, frozenset(), frozenset(), frozenset())
            if not tags_pass(recipe_tags, constraints, dictionary):
                found.append(IntegrityViolation(row.variant, row.query_id, recipe_id))
    return found
