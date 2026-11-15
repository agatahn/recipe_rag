"""Precision, violations, refusals and filter integrity on the fixture (T064, FR-037, FR-040, SC-002)."""

from __future__ import annotations

import pytest
from metrics_fixtures import (
    C1,
    E1,
    F1,
    F2,
    F3,
    JUDGED,
    QUERIES,
    QUESTIONS,
    RESULTS,
    recipes_by_query,
)

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.eval.metrics.model import ResultRow
from recipes_rag.eval.metrics.precision import (
    PrecisionMetrics,
    filter_integrity,
    precision_metrics,
    select_subset,
    summarize_contradiction,
    summarize_empty,
    summarize_feasible,
)
from recipes_rag.eval.metrics.states import returned_states

STATES = returned_states(recipes_by_query(), QUESTIONS, feasible={F1, F2, F3}, judged=JUDGED)
BY_ID = {q.query_id: q for q in QUERIES}


def _metrics(variant: str, query_id: str) -> PrecisionMetrics:
    row = next(r for r in RESULTS if (r.variant, r.query_id) == (variant, query_id))
    return precision_metrics(row, BY_ID[query_id], STATES)


def _all(variant: str) -> list[PrecisionMetrics]:
    return [_metrics(variant, q) for q in (F1, F2, F3)]


def test_strict_precision_at_both_bounds() -> None:
    v1 = _metrics("v1", F1)
    assert (v1.combined_lo, v1.combined_hi) == (3, 7)
    assert (v1.constraint_lo, v1.constraint_hi) == (6, 9)
    assert v1.combined_p10_lo == pytest.approx(0.3)
    assert v1.combined_p10_hi == pytest.approx(0.7)
    v0 = _metrics("v0_titan", F1)
    assert (v0.combined_lo, v0.combined_hi, v0.constraint_lo, v0.constraint_hi) == (3, 3, 4, 4)
    assert v0.combined_p10_lo == pytest.approx(0.3)  # six returned: the denominator stays 10


def test_unknown_constraint_and_unknown_grade_flip_between_bounds() -> None:
    v0 = _metrics("v0_titan", F2)
    assert (v0.combined_lo, v0.combined_hi) == (8, 9)  # 410 is unknown on the egg question
    gluten = _metrics("v0_titan", F3)
    assert (gluten.combined_lo, gluten.combined_hi) == (1, 2)  # 502 is cannot_tell


def test_violations_confirmed_and_with_unknown() -> None:
    assert (_metrics("v1", F1).violations, _metrics("v1", F1).violations_with_unknown) == (1, 4)
    assert (_metrics("v1", F2).violations, _metrics("v1", F2).violations_with_unknown) == (6, 6)
    assert (_metrics("v0_titan", F2).violations, _metrics("v0_titan", F2).violations_with_unknown) == (1, 2)
    assert (_metrics("v0_titan", F3).violations, _metrics("v0_titan", F3).violations_with_unknown) == (1, 2)


def test_precision_on_returned_leaves_unknown_out_and_counts_undefined_queries() -> None:
    assert _metrics("v1", F1).precision_returned == pytest.approx(0.6)
    assert _metrics("v0_titan", F1).precision_returned == pytest.approx(0.5)
    assert _metrics("v1", F3).precision_returned is None  # refused: nothing returned
    summary = summarize_feasible(_all("v1"))
    assert summary.precision_undefined == 1
    assert summary.precision_returned == pytest.approx((0.6 + 0.4) / 2)  # F2: 4 of 10 known and relevant


def test_feasible_summary_means_and_shares() -> None:
    v1 = summarize_feasible(_all("v1"))
    assert v1.queries == 3
    assert v1.combined_p10_lo == pytest.approx((0.3 + 0.4 + 0.0) / 3)
    assert v1.combined_p10_hi == pytest.approx((0.7 + 0.4 + 0.0) / 3)
    assert v1.violations == pytest.approx((1 + 6 + 0) / 3)
    assert v1.violation_share == pytest.approx(2 / 3)
    assert v1.returned_mean == pytest.approx((10 + 10 + 0) / 3)
    assert v1.short_share == pytest.approx(1 / 3)  # F3 returned nothing
    assert v1.false_refusals == 1
    v0 = summarize_feasible(_all("v0_titan"))
    assert v0.short_share == pytest.approx(2 / 3)  # F1 returned 6, F3 returned 3
    assert v0.false_refusals == 0


def test_empty_queries_count_violations_and_list_the_admitted_ones() -> None:
    v1 = summarize_empty([_metrics("v1", E1)])
    assert v1.violations == pytest.approx(1.0)
    assert v1.correct_refusals == 0
    assert v1.admitted == (E1,)  # returned recipes on an empty query (FR-037)
    v0 = summarize_empty([_metrics("v0_titan", E1)])
    assert v0.violations == pytest.approx(2.0)
    assert v0.admitted == (E1,)


def test_a_refusal_on_an_empty_query_is_a_correct_refusal() -> None:
    refused = precision_metrics(ResultRow("v1", E1, "refused", ()), BY_ID[E1], STATES)
    summary = summarize_empty([refused])
    assert summary.correct_refusals == 1
    assert summary.admitted == ()


def test_contradiction_queries_count_refusals_only() -> None:
    assert summarize_contradiction([_metrics("v1", C1)]).correct_refusals == 1
    missed = summarize_contradiction([_metrics("v0_titan", C1)])
    assert (missed.correct_refusals, missed.queries) == (0, 1)


def test_subsets_report_their_query_counts() -> None:
    rows = _all("v1")
    assert [m.query_id for m in select_subset(rows, QUERIES, "all")] == [F1, F2, F3]
    assert [m.query_id for m in select_subset(rows, QUERIES, "d10")] == [F1, F2]  # F3 has D 4
    assert [m.query_id for m in select_subset(rows, QUERIES, "concrete")] == [F1, F3]
    assert [m.query_id for m in select_subset(rows, QUERIES, "abstract")] == [F2]


def test_filter_integrity_counts_returned_recipes_that_fail_the_searched_constraints(
    dictionary: Dictionary,
) -> None:
    traces = {
        ("v1", F1): {
            "parse": {"diets": ["vegan"]},
            "mapping": {
                "exclude": {"entries": ["egg"], "unmapped": []},
                "require": {"entries": [], "unmapped": []},
            },
        },
        ("v1", F2): {"parse": None, "mapping": None},  # a refusal or an unfiltered trace has no constraints
    }
    clean = RecipeTags(0, frozenset(), frozenset(), frozenset({Diet.VEGAN}))
    tags = {
        rid: RecipeTags(rid, clean.ingredient_terms, clean.all_terms, clean.diets) for rid in range(101, 111)
    }
    tags[102] = RecipeTags(102, frozenset({"egg"}), frozenset({"egg"}), frozenset({Diet.VEGAN}))  # planted
    found = filter_integrity(
        [r for r in RESULTS if r.variant == "v1"], traces, tags, dictionary, filtered_variants={"v1"}
    )
    assert [(f.variant, f.query_id, f.recipe_id) for f in found] == [("v1", F1, 102)]


def test_filter_integrity_ignores_variants_without_a_filter(dictionary: Dictionary) -> None:
    assert filter_integrity(RESULTS, {}, {}, dictionary, filtered_variants=set()) == []
