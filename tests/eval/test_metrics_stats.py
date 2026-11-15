"""Paired bootstrap, Holm and the G1/G2 verdicts (T067, FR-041)."""

from __future__ import annotations

import numpy as np
import pytest

from recipes_rag.eval.metrics.stats import (
    PrimarySpec,
    evaluate_primaries,
    holm,
    paired_bootstrap,
    parse_expected,
)

G1 = PrimarySpec("G1", ("v1", "v0_titan"), "strict combined P@10", "greater")
G2 = PrimarySpec("G2", ("v1", "v1_no_filter"), "violations@10", "less")


def test_the_bootstrap_is_reproducible_for_a_fixed_seed() -> None:
    a = np.array([0.5, 0.4, 0.6, 0.3, 0.7, 0.5])
    b = np.array([0.3, 0.5, 0.3, 0.2, 0.9, 0.1])
    first = paired_bootstrap(a, b)
    assert first == paired_bootstrap(a, b)
    assert first != paired_bootstrap(a, b, seed=1)


def test_the_bootstrap_reports_the_observed_difference_and_the_paired_sd() -> None:
    a = np.array([1.0, 0.0, 1.0, 1.0])
    b = np.array([0.0, 0.0, 1.0, 0.0])
    result = paired_bootstrap(a, b, resamples=2000)
    assert result.n == 4
    assert result.mean_diff == pytest.approx(0.5)
    assert result.sd_paired == pytest.approx(np.std([1.0, 0.0, 0.0, 1.0], ddof=1))
    assert result.ci_low <= result.mean_diff <= result.ci_high


def test_a_difference_that_never_changes_sign_has_p_zero() -> None:
    result = paired_bootstrap(np.ones(8), np.zeros(8))
    assert (result.mean_diff, result.ci_low, result.ci_high, result.p, result.sd_paired) == (
        1.0, 1.0, 1.0, 0.0, 0.0,
    )  # fmt: skip


def test_no_difference_gives_p_one() -> None:
    result = paired_bootstrap(np.full(5, 0.3), np.full(5, 0.3))
    assert result.p == 1.0  # 2 * min(1, 1), capped at 1


def test_holm_adjusts_the_smaller_p_value_first_and_keeps_the_order() -> None:
    assert holm({"G1": 0.01, "G2": 0.04}) == {"G1": pytest.approx(0.02), "G2": pytest.approx(0.04)}
    assert holm({"G1": 0.03, "G2": 0.04}) == {"G1": pytest.approx(0.06), "G2": pytest.approx(0.06)}
    assert holm({"G1": 0.9, "G2": 0.6}) == {"G1": 1.0, "G2": 1.0}  # capped at 1


def test_the_expected_direction_is_read_from_the_freeze_text() -> None:
    assert parse_expected("v1 > v0_titan", ("v1", "v0_titan")) == "greater"
    assert parse_expected("v1 < v1_no_filter", ("v1", "v1_no_filter")) == "less"


def _values(**per_variant: dict[str, float]) -> dict[str, dict[str, dict[str, float]]]:
    return {"lower": per_variant, "upper": per_variant}


QUERIES = [f"q{i}" for i in range(20)]
HIGH = dict.fromkeys(QUERIES, 0.8)
LOW = dict.fromkeys(QUERIES, 0.1)
HIGH_VIOLATIONS = dict.fromkeys(QUERIES, 3.0)
NO_VIOLATIONS = dict.fromkeys(QUERIES, 0.0)


def test_a_g_holds_when_both_bounds_pass_in_the_expected_direction() -> None:
    values = _values(v1=NO_VIOLATIONS, v1_no_filter=HIGH_VIOLATIONS)
    found = {c.id: c for c in evaluate_primaries([G2], values, available={"v1", "v1_no_filter"})}
    assert found["G2"].verdict == "holds"
    assert found["G2"].bounds["lower"].mean_diff == pytest.approx(-3.0)


def test_a_difference_in_the_wrong_direction_does_not_hold() -> None:
    values = _values(v1=LOW, v0_titan=HIGH)
    found = evaluate_primaries([G1], values, available={"v1", "v0_titan"})
    assert found[0].verdict == "does_not_hold"


def test_one_failing_bound_is_enough_to_not_hold() -> None:
    values = {
        "lower": {"v1": LOW, "v0_titan": LOW},  # no difference at the lower bound
        "upper": {"v1": HIGH, "v0_titan": LOW},
    }
    found = evaluate_primaries([G1], values, available={"v1", "v0_titan"})
    assert found[0].verdict == "does_not_hold"
    assert found[0].p_holm["upper"] < 0.05 <= found[0].p_holm["lower"]


def test_a_g_with_a_missing_variant_is_pending() -> None:
    values = _values(v1=HIGH, v0_titan=LOW)
    found = {c.id: c for c in evaluate_primaries([G1, G2], values, available={"v1", "v0_titan"})}
    assert found["G1"].verdict == "holds"
    assert found["G2"].verdict == "pending"
    assert found["G2"].bounds == {}


def test_a_variant_of_another_freeze_never_enters_a_primary_comparison() -> None:
    values = _values(v1=NO_VIOLATIONS, v1_no_filter=HIGH_VIOLATIONS)  # the data exist (a `--with` run) ...
    found = evaluate_primaries([G2], values, available={"v1"})  # ... but the variant is not in the main run
    assert found[0].verdict == "pending"


def test_holm_runs_over_the_g_that_are_computed_together() -> None:
    weak = {q: (0.5 if i % 2 else 0.4) for i, q in enumerate(QUERIES)}
    values = _values(v1=weak, v0_titan=LOW, v1_no_filter=dict.fromkeys(QUERIES, 1.0))
    found = {
        c.id: c for c in evaluate_primaries([G1, G2], values, available={"v1", "v0_titan", "v1_no_filter"})
    }
    for bound in ("lower", "upper"):
        assert found["G1"].p_holm[bound] >= found["G1"].bounds[bound].p
        assert found["G2"].p_holm[bound] >= found["G2"].bounds[bound].p
