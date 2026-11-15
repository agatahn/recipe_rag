"""nDCG@10, D* and the retrieval gap on the fixture (T065, FR-037)."""

from __future__ import annotations

from math import log2

import pytest
from metrics_fixtures import F1, F2, F3, JUDGED, JUDGED_POOL, QUESTIONS, RESULTS, recipes_by_query

from recipes_rag.eval.metrics.ndcg import dcg, judged_set, ranking_metrics, retrieval_gap
from recipes_rag.eval.metrics.states import returned_states

STATES = returned_states(recipes_by_query(), QUESTIONS, feasible={F1, F2, F3}, judged=JUDGED)


def _row(variant: str, query_id: str):
    return next(r for r in RESULTS if (r.variant, r.query_id) == (variant, query_id))


def _ranking(variant: str, query_id: str):
    ideal = judged_set(query_id, RESULTS, JUDGED_POOL)
    return ranking_metrics(_row(variant, query_id), query_id, STATES, ideal)


def test_dcg_discounts_by_log2_of_position_plus_one() -> None:
    assert dcg([3, 2, 1]) == pytest.approx(3 / 1 + 2 / log2(3) + 1 / log2(4))
    assert dcg([]) == 0.0


def test_the_judged_set_is_the_judged_pool_plus_every_returned_recipe() -> None:
    ideal = set(judged_set(F1, RESULTS, JUDGED_POOL))
    assert ideal == set(range(101, 111)) | set(range(201, 207)) | {901, 902, 903}
    assert set(judged_set(F3, RESULTS, JUDGED_POOL)) == {501, 502, 503}  # refusals add nothing


def test_gated_ndcg_uses_grade_times_gate_and_the_ideal_of_the_judged_set() -> None:
    v1 = _ranking("v1", F1)
    # gains in rank order: 3 2 1 0 0 0 0 0 0 2 (violating and unknown recipes are gated to 0)
    assert v1.dcg_gated == pytest.approx(5.339989, abs=1e-5)
    # ideal gains: 3 3 3 3 3 2 2 2 2 1
    assert v1.idcg_gated == pytest.approx(11.746513, abs=1e-5)
    assert v1.ndcg_gated == pytest.approx(0.454602, abs=1e-5)


def test_ungated_ndcg_ignores_the_constraints() -> None:
    v1 = _ranking("v1", F1)
    # grades in rank order: 3 2 1 3 3 0 0 2 0 2 (a missing grade is 0); ideal 3 3 3 3 3 3 3 3 2 2
    assert v1.dcg_ungated == pytest.approx(8.423507, abs=1e-5)
    assert v1.idcg_ungated == pytest.approx(13.040583, abs=1e-5)
    assert v1.ndcg_ungated == pytest.approx(0.645946, abs=1e-5)
    v0 = _ranking("v0_titan", F1)
    assert v0.ndcg_gated == pytest.approx(0.477180, abs=1e-5)
    assert v0.ndcg_ungated == pytest.approx(0.610905, abs=1e-5)


def test_unknowns_give_gain_zero_and_their_share_is_reported() -> None:
    v1 = _ranking("v1", F1)
    assert v1.unknown_gains == 5  # 105 uncertain, 106 and 107 without a grade, 108 and 109 without a state
    assert v1.returned_top == 10
    assert _ranking("v0_titan", F1).unknown_gains == 0


def test_d_star_counts_satisfying_relevant_recipes_of_the_judged_set() -> None:
    assert _ranking("v1", F1).d_star == 9  # 101 102 110 201 202 206 901 902 903
    assert _ranking("v1", F3).d_star == 1  # 501; 502 is unknown, 503 violates


def test_the_ideal_is_shared_by_the_variants_of_a_query() -> None:
    assert _ranking("v1", F1).idcg_gated == _ranking("v0_titan", F1).idcg_gated
    assert _ranking("v1", F1).d_star == _ranking("v0_titan", F1).d_star


def test_the_retrieval_gap_is_achievable_precision_minus_strict_precision() -> None:
    assert retrieval_gap(9, 3) == pytest.approx(0.9 - 0.3)
    assert retrieval_gap(14, 3) == pytest.approx(1.0 - 0.3)  # achievable precision is capped at 1
    assert retrieval_gap(0, 0) == 0.0


def test_an_empty_ideal_gives_no_ndcg() -> None:
    row = _row("v1", F3)  # refused: nothing returned, and the judged set holds one satisfying recipe
    refused = ranking_metrics(row, F3, STATES, judged_set(F3, RESULTS, JUDGED_POOL))
    assert refused.dcg_gated == 0.0
    assert refused.ndcg_gated == 0.0  # the ideal is above zero, so a refusal scores zero
    none = ranking_metrics(row, F2, STATES, [])
    assert none.ndcg_gated is None  # no recipe has any gain: undefined, not zero
