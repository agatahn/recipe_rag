"""Thresholds, the per-diet judge choice, the topic judge check and the stage-1 report (T082, T084)."""

from __future__ import annotations

import math
import random
import tomllib

import pytest

from recipes_rag.dictionary import Diet
from recipes_rag.eval.states import Thresholds
from recipes_rag.eval.validation.thresholds import (
    ConstraintLabel,
    Stage1Result,
    choose_judges,
    compute_cuts,
    frame_confidence,
    precision_intervals,
    read_thresholds,
    render_stage1_report,
    satisfied_by_hand,
    topic_agreement,
    write_thresholds,
)

TARGETS = {"satisfies": 0.95, "violates": 0.90, "topic_agreement_lower": 0.70}


def _label(
    recipe_id: int,
    question_id: str,
    hand: str,
    confidence: float | None,
    p: float = 1.0,
    stratum: str = "remainder",
) -> ConstraintLabel:
    return ConstraintLabel(recipe_id, question_id, hand, confidence, p, stratum)


def _cuts(labels: list[ConstraintLabel]):
    return compute_cuts(labels, target_satisfies=0.95, target_violates=0.90)


def test_hand_answers_are_framed_as_satisfied_or_violated() -> None:
    assert satisfied_by_hand("diet:vegan", "yes") is True
    assert satisfied_by_hand("diet:vegan", "no") is False
    assert satisfied_by_hand("contains:egg", "yes") is True  # a required entry that is present
    assert satisfied_by_hand("contains_derived:egg", "no") is True  # an excluded entry that is absent
    assert satisfied_by_hand("contains_derived:egg", "yes") is False
    assert satisfied_by_hand("diet:vegan", "cannot_tell") is None


def test_exclusion_questions_use_the_negated_confidence() -> None:
    assert frame_confidence("diet:vegan", 0.8) == pytest.approx(0.8)
    assert frame_confidence("contains:egg", 0.8) == pytest.approx(0.8)
    assert frame_confidence("contains_derived:egg", 0.8) == pytest.approx(0.2)


def _tiny() -> list[ConstraintLabel]:
    sat = [_label(i, "diet:vegan", "yes", c) for i, c in enumerate((0.9, 0.8, 0.7), start=1)]
    vio = [_label(10 + i, "diet:vegan", "no", c) for i, c in enumerate((0.3, 0.2, 0.1), start=1)]
    return sat + vio


def test_t_hi_is_the_lowest_cut_with_the_target_precision_and_t_lo_the_highest() -> None:
    cuts = _cuts(_tiny())
    # from 0.7 up everything is satisfied (3/3); adding the violated 0.3 gives 3/4 < 0.95
    assert cuts.t_hi == pytest.approx(0.7)
    # up to 0.3 everything is violated (3/3); adding the satisfied 0.7 gives 3/4 < 0.90
    assert cuts.t_lo == pytest.approx(0.3)
    assert cuts.hi_reachable
    assert cuts.lo_reachable
    assert not cuts.overlap
    assert (cuts.n_hi, cuts.n_lo) == (3, 3)
    assert cuts.precision_hi == pytest.approx(1.0)
    assert cuts.precision_lo == pytest.approx(1.0)


def _oracle(
    labels: list[ConstraintLabel], target_hi: float, target_lo: float
) -> tuple[float | None, float | None]:
    points = []
    for label in labels:
        satisfied = satisfied_by_hand(label.question_id, label.hand)
        if satisfied is not None and label.confidence is not None:
            points.append((frame_confidence(label.question_id, label.confidence), satisfied))
    cuts = sorted({p for p, _ in points})
    hi = [c for c in cuts if (sel := [s for p, s in points if p >= c]) and sum(sel) / len(sel) >= target_hi]
    lo = [
        c
        for c in cuts
        if (sel := [s for p, s in points if p <= c]) and (len(sel) - sum(sel)) / len(sel) >= target_lo
    ]
    return (min(hi) if hi else None, max(lo) if lo else None)


@pytest.mark.parametrize("seed", range(8))
def test_cuts_agree_with_a_brute_force_search_over_the_distinct_confidences(seed: int) -> None:
    rng = random.Random(seed)
    labels = []
    for i in range(80):
        question = rng.choice(["diet:vegan", "contains:egg", "contains_derived:egg"])
        hand = rng.choice(["yes", "no", "cannot_tell"])
        labels.append(_label(i, question, hand, round(rng.random(), 2) if rng.random() > 0.05 else None))
    expected_hi, expected_lo = _oracle(labels, 0.95, 0.90)
    cuts = _cuts(labels)
    assert cuts.hi_reachable == (expected_hi is not None)
    assert cuts.lo_reachable == (expected_lo is not None)
    if expected_hi is not None:
        assert cuts.t_hi == pytest.approx(expected_hi)
    if expected_lo is not None and not cuts.overlap:
        assert cuts.t_lo == pytest.approx(expected_lo)


def test_cannot_tell_labels_and_missing_judgments_are_left_out() -> None:
    extra = [_label(900, "diet:vegan", "cannot_tell", 0.99), _label(901, "diet:vegan", "no", None)]
    assert _cuts(_tiny() + extra) == _cuts(_tiny())


def test_exclusion_labels_enter_with_the_negated_confidence() -> None:
    # "contains egg" with P 0.09-0.099 and the hand says no: the exclusion holds, framed confidence 0.901-0.91
    labels = [_label(i, "contains_derived:egg", "no", 0.1 - i / 1000) for i in range(1, 11)]
    labels += [_label(100 + i, "contains_derived:egg", "yes", 0.9 + i / 1000) for i in range(1, 11)]
    cuts = _cuts(labels)
    assert cuts.hi_reachable
    assert cuts.t_hi == pytest.approx(0.901)


def test_an_unreachable_target_leaves_that_side_maximal_and_flags_it() -> None:
    # every confidence value is shared by one satisfied and one violated recipe: no cut is precise
    labels = [_label(i, "diet:vegan", "yes" if i % 2 else "no", 0.5 + (i // 2) / 100) for i in range(40)]
    cuts = _cuts(labels)
    assert not cuts.hi_reachable
    assert not cuts.lo_reachable
    assert math.isinf(cuts.t_hi)
    assert cuts.t_hi > 0  # nothing is ever `satisfies`
    assert math.isinf(cuts.t_lo)
    assert cuts.t_lo < 0  # nothing is ever `violates`
    Thresholds(cuts.t_lo, cuts.t_hi)  # still a valid pair for the state function


def test_overlapping_bands_are_clamped_and_flagged() -> None:
    labels = [_label(i, "diet:vegan", "yes", 0.9) for i in range(200)]
    labels += [_label(1000 + i, "diet:vegan", "no", 0.05) for i in range(100)]
    labels += [_label(2000 + i, "diet:vegan", "no", 0.4) for i in range(8)]
    labels += [_label(3000 + i, "diet:vegan", "yes", 0.6) for i in range(3)]
    cuts = _cuts(labels)
    assert cuts.overlap  # the raw t_lo (0.6) lies above t_hi (0.4)
    assert cuts.t_hi == pytest.approx(0.4)
    assert cuts.t_lo == pytest.approx(0.4)  # clamped
    Thresholds(cuts.t_lo, cuts.t_hi)


def _accuracy_labels(diet: Diet, correct: int, wrong: int) -> list[ConstraintLabel]:
    question = f"diet:{diet.value}"
    labels = [_label(i, question, "yes", 0.9) for i in range(1, correct + 1)]
    labels += [_label(1000 + i, question, "yes", 0.1) for i in range(wrong)]  # the judge answers no: wrong
    return labels


def test_a_diet_moves_to_the_llm_only_when_the_upper_wilson_bound_is_below_eighty_percent() -> None:
    labels = _accuracy_labels(Diet.GLUTEN_FREE, correct=4, wrong=6)  # accuracy 0.4, upper bound below 0.80
    labels += _accuracy_labels(Diet.VEGAN, correct=9, wrong=1)  # accuracy 0.9
    labels += _accuracy_labels(Diet.DAIRY_FREE, correct=7, wrong=3)  # 0.7, but the upper bound is above 0.80
    choices = choose_judges(labels)
    assert choices[Diet.GLUTEN_FREE].judge == "llm"
    assert choices[Diet.VEGAN].judge == "decider"
    assert choices[Diet.DAIRY_FREE].judge == "decider"
    assert choices[Diet.GLUTEN_FREE].high < 0.80 <= choices[Diet.DAIRY_FREE].high
    assert choices[Diet.VEGAN].n == 10
    assert choices[Diet.VEGAN].accuracy == pytest.approx(0.9)


def test_diet_accuracy_counts_one_label_per_recipe_and_skips_cannot_tell() -> None:
    labels = _accuracy_labels(Diet.VEGAN, correct=5, wrong=0)
    labels.append(_label(1, "diet:vegan", "yes", 0.9))  # the same recipe twice counts once
    labels.append(_label(77, "diet:vegan", "cannot_tell", 0.9))
    assert choose_judges(labels)[Diet.VEGAN].n == 5


def test_a_diet_without_labels_stays_with_the_decider() -> None:
    choices = choose_judges([])
    assert all(choice.judge == "decider" and choice.n == 0 for choice in choices.values())


@pytest.mark.parametrize(("agree", "passes"), [(34, True), (30, False)])
def test_the_topic_judge_passes_at_a_lower_wilson_bound_of_seventy_percent(agree: int, passes: bool) -> None:
    pairs = [(3, 3)] * agree + [(3, 0)] * (40 - agree)  # (hand grade, judge grade)
    result = topic_agreement(pairs, bound=0.70)
    assert result.n == 40
    assert result.passed is passes
    assert result.agreement == pytest.approx(agree / 40)
    assert (result.low >= 0.70) is passes


def test_topic_agreement_is_binary_at_grade_two_and_also_reports_exact_and_within_one() -> None:
    pairs = [(3, 2), (2, 3), (1, 0), (0, 1), (3, 0), (2, 2)]
    result = topic_agreement(pairs, bound=0.70)
    assert result.binary_agree == 5  # only (3, 0) disagrees on relevant / not relevant
    assert result.exact == 1
    assert result.within_one == 5


def _result(labels: list[ConstraintLabel], topic) -> Stage1Result:
    return Stage1Result(
        targets=TARGETS,
        cuts=_cuts(labels),
        diet_choices=choose_judges(labels),
        topic=topic,
        labels_fingerprint="sha256:abc",
        computed_at="2026-11-12T10:00:00+00:00",
    )


def test_thresholds_round_trip_through_the_toml_file(tmp_path) -> None:
    path = tmp_path / "thresholds.toml"
    path.write_text("[rephrasing]\npassed = true\n", encoding="utf-8")
    labels = _tiny() + _accuracy_labels(Diet.GLUTEN_FREE, 4, 6)
    result = _result(labels, topic_agreement([(3, 3)] * 36 + [(0, 3)] * 4, bound=0.70))
    write_thresholds(path, result)
    loaded = tomllib.loads(path.read_text(encoding="utf-8"))
    assert loaded["rephrasing"] == {"passed": True}  # other tables survive
    assert loaded["targets"] == TARGETS
    assert loaded["labels_fingerprint"] == "sha256:abc"
    assert loaded["topic_judge"]["pass"] is True
    assert set(loaded["diet_judge"]) == {d.value for d in Diet}
    assert set(loaded["diet_judge"]["vegan"]) >= {"judge", "n", "accuracy", "low", "high"}
    thresholds, judges = read_thresholds(path)
    assert thresholds == Thresholds(result.cuts.t_lo, result.cuts.t_hi)
    assert judges["gluten_free"] == "llm"
    assert judges["vegan"] == "decider"


def test_infinite_cuts_survive_the_round_trip(tmp_path) -> None:
    path = tmp_path / "thresholds.toml"
    labels = [_label(i, "diet:vegan", "yes" if i % 2 else "no", 0.5) for i in range(20)]
    write_thresholds(path, _result(labels, None))
    thresholds, _ = read_thresholds(path)
    assert math.isinf(thresholds.t_hi)
    assert math.isinf(thresholds.t_lo)
    assert tomllib.loads(path.read_text(encoding="utf-8"))["t_hi_reachable"] is False


def _report_inputs():
    labels = _accuracy_labels(Diet.VEGAN, 9, 1) + _accuracy_labels(Diet.GLUTEN_FREE, 4, 6)
    labels += [
        _label(2000, "diet:vegan", "yes", 0.9, 0.5, "hard:soy sauce"),
        _label(2001, "diet:vegan", "no", 0.9, 0.5, "directions"),
        _label(2002, "diet:vegan", "cannot_tell", 0.5),
    ]
    return labels, _result(labels, topic_agreement([(3, 3)] * 30 + [(3, 0)] * 10, bound=0.70))


def test_the_report_has_every_stage_one_figure() -> None:
    labels, result = _report_inputs()
    report = render_stage1_report(labels, result, permanent_failures=3)
    lowered = report.lower()
    assert "weighted" in lowered
    assert "accuracy" in lowered
    for diet in Diet:
        assert diet.value in report
    assert "interval" in lowered  # per-diet intervals over recipes
    assert "hard cases" in lowered
    assert "hard:soy sauce" in lowered
    assert "exact" in lowered
    assert "within one" in lowered
    assert "binary" in lowered
    assert "FAIL" in report  # the topic judge at 30/40 does not pass
    assert "permanent failures: 3" in lowered
    assert "unknown" in lowered
    assert "cannot_tell labels: 1" in lowered
    assert "0.95" in report
    assert "0.90" in report  # the targets
    assert "gluten_free" in report
    assert "llm" in lowered  # the moved diet


def test_the_report_without_topic_labels_says_so() -> None:
    labels, _ = _report_inputs()
    report = render_stage1_report(labels, _result(labels, None), permanent_failures=0)
    assert "no topic labels" in report.lower()


def _noisy_labels() -> list[ConstraintLabel]:
    rng = random.Random(4)
    labels = []
    for recipe in range(1, 61):
        confidence = rng.random()
        satisfied = rng.random() < confidence  # a calibrated judge
        labels.append(_label(recipe, "diet:vegan", "yes" if satisfied else "no", confidence))
    return labels


def test_the_precision_intervals_bracket_the_observed_precision_and_are_reproducible() -> None:
    labels = _noisy_labels()
    cuts = compute_cuts(labels, target_satisfies=0.80, target_violates=0.80)
    first = precision_intervals(labels, cuts, seed=1, n_resamples=300)
    assert first == precision_intervals(labels, cuts, seed=1, n_resamples=300)
    assert cuts.precision_hi is not None
    assert cuts.precision_lo is not None
    assert first.hi is not None
    assert first.lo is not None
    assert first.hi[0] <= cuts.precision_hi <= first.hi[1]
    assert first.lo[0] <= cuts.precision_lo <= first.lo[1]


def test_an_unreachable_side_has_no_interval() -> None:
    labels = [
        _label(i, "diet:vegan", "no", 0.9) for i in range(1, 8)
    ]  # a confident judge that is always wrong
    cuts = _cuts(labels)
    intervals = precision_intervals(labels, cuts, seed=1, n_resamples=50)
    assert not cuts.hi_reachable
    assert intervals.hi is None


def test_the_report_gives_the_bootstrap_intervals_of_the_precisions() -> None:
    labels, result = _report_inputs()
    report = render_stage1_report(labels, result, permanent_failures=0)
    assert "bootstrap" in report.lower()
