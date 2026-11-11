"""Statistics of the stage-1 validation (research R7): Wilson intervals, cluster bootstrap, weights."""

from __future__ import annotations

import statistics

import pytest

from recipes_rag.eval.validation.stats import (
    cluster_bootstrap,
    percentile_interval,
    weighted_accuracy,
    wilson,
)


def test_wilson_matches_known_values() -> None:
    low, high = wilson(8, 10)
    assert low == pytest.approx(0.490, abs=0.001)
    assert high == pytest.approx(0.943, abs=0.001)


def test_wilson_with_no_successes_has_a_lower_bound_of_zero() -> None:
    low, high = wilson(0, 5)
    assert low == 0.0
    assert 0.0 < high < 0.6


def test_wilson_with_all_successes_has_an_upper_bound_of_one() -> None:
    low, high = wilson(5, 5)
    assert high == 1.0
    assert 0.4 < low < 1.0


def test_wilson_with_no_trials_is_the_whole_unit_interval() -> None:
    assert wilson(0, 0) == (0.0, 1.0)


def test_wilson_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError, match="successes"):
        wilson(6, 5)
    with pytest.raises(ValueError, match="successes"):
        wilson(-1, 5)


def test_the_interval_narrows_as_the_sample_grows() -> None:
    narrow = wilson(80, 100)
    wide = wilson(8, 10)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]


def test_weighted_accuracy_uses_inverse_selection_probabilities() -> None:
    # weights 1/p = 2, 4, 1: correct weight 2 + 1 = 3, total weight 7
    items = [(True, 0.5), (False, 0.25), (True, 1.0)]
    assert weighted_accuracy(items) == pytest.approx(3 / 7)


def test_weighted_accuracy_of_equal_probabilities_is_the_plain_share() -> None:
    items = [(True, 0.1), (True, 0.1), (False, 0.1), (True, 0.1)]
    assert weighted_accuracy(items) == pytest.approx(0.75)


def test_weighted_accuracy_needs_valid_probabilities_and_items() -> None:
    with pytest.raises(ValueError, match="probability"):
        weighted_accuracy([(True, 0.0)])
    with pytest.raises(ValueError, match="probability"):
        weighted_accuracy([(True, 1.5)])
    with pytest.raises(ValueError, match="no items"):
        weighted_accuracy([])


def _mean(values: list[float]) -> float:
    return statistics.fmean(values)


def test_the_bootstrap_is_reproducible_for_a_fixed_seed() -> None:
    clusters = [[1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0]]
    first = cluster_bootstrap(clusters, _mean, n_resamples=200, seed=7)
    again = cluster_bootstrap(clusters, _mean, n_resamples=200, seed=7)
    other = cluster_bootstrap(clusters, _mean, n_resamples=200, seed=8)
    assert first == again
    assert first != other
    assert len(first) == 200


def test_the_bootstrap_resamples_recipes_not_labels() -> None:
    # recipe A has two labels that are both 1, recipe B two labels that are both 0:
    # resampling recipes gives only the means 0, 0.5 and 1; resampling labels would also give 0.25 and 0.75
    values = set(cluster_bootstrap([[1.0, 1.0], [0.0, 0.0]], _mean, n_resamples=500, seed=1))
    assert values <= {0.0, 0.5, 1.0}
    assert len(values) == 3


def test_the_percentile_interval_brackets_the_estimate() -> None:
    clusters = [[1.0] if i % 4 else [0.0] for i in range(40)]
    values = cluster_bootstrap(clusters, _mean, n_resamples=500, seed=3)
    low, high = percentile_interval(values, level=0.95)
    assert low < 0.75 < high
    assert 0.0 <= low <= high <= 1.0


def test_the_percentile_interval_rejects_an_empty_sample() -> None:
    with pytest.raises(ValueError, match="no resamples"):
        percentile_interval([], level=0.95)


def test_the_bootstrap_of_no_clusters_is_an_error() -> None:
    with pytest.raises(ValueError, match="no clusters"):
        cluster_bootstrap([], _mean, n_resamples=10, seed=1)
