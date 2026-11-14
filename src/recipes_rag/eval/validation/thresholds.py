"""Stage-1 thresholds, the per-diet judge choice, the topic judge check and the report (FR-034..FR-036a).

Everything here is computed from the author's hand labels and the raw judge confidences, so new thresholds
are a recomputation. A hand label is framed as "the constraint is satisfied": a diet or a required entry
when the answer is `yes`, an excluded entry (`contains_derived`) when it is `no`. The Decider's confidence
for an excluded entry is negated first (FR-025). `cannot_tell` labels and missing judgments are left out.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipes_rag.dictionary import Diet
from recipes_rag.eval.states import Thresholds
from recipes_rag.eval.toml_io import dump_toml
from recipes_rag.eval.validation.stats import (
    cluster_bootstrap,
    percentile_interval,
    weighted_accuracy,
    wilson,
)

EPSILON = 1e-12  # confidences are stored as float32, so distinct values differ by far more
ROUND_DIGITS = 9  # absorbs the float noise that negating a confidence (1 - p) introduces
MOVE_BELOW = (
    0.80  # a diet moves to the LLM judge when the upper bound of the Decider's accuracy is below this
)
RELEVANT_FROM = 2  # topic grades 2 and 3 are relevant, 0 and 1 are not
HARD_PREFIXES = ("hard:", "directions")
INF = float("inf")


@dataclass(frozen=True)
class ConstraintLabel:
    """A hand-labelled constraint question with the Decider's raw P(yes) and the recipe's selection data."""

    recipe_id: int
    question_id: str
    hand: str  # yes | no | cannot_tell
    confidence: float | None  # None when there is no judgment
    probability: float  # selection probability of the recipe
    stratum: str


@dataclass(frozen=True)
class Cuts:
    t_hi: float
    t_lo: float
    hi_reachable: bool
    lo_reachable: bool
    overlap: bool  # the raw t_lo lay above t_hi and was clamped to it
    precision_hi: float | None
    precision_lo: float | None
    n_hi: int
    n_lo: int
    n_used: int


@dataclass(frozen=True)
class DietChoice:
    diet: Diet
    judge: str  # decider | llm
    n: int  # recipes with a yes / no label
    correct: int
    accuracy: float
    low: float
    high: float


@dataclass(frozen=True)
class TopicResult:
    n: int
    exact: int
    within_one: int
    binary_agree: int
    agreement: float
    low: float
    high: float
    bound: float
    passed: bool


@dataclass(frozen=True)
class Stage1Result:
    targets: Mapping[str, float]
    cuts: Cuts
    diet_choices: Mapping[Diet, DietChoice]
    topic: TopicResult | None
    labels_fingerprint: str
    computed_at: str


def satisfied_by_hand(question_id: str, hand: str) -> bool | None:
    """Whether the hand answer says the constraint holds; None for `cannot_tell`."""
    if hand not in ("yes", "no"):
        return None
    if question_id.startswith("contains_derived:"):
        return hand == "no"
    return hand == "yes"


def frame_confidence(question_id: str, confidence: float) -> float:
    """The confidence that the constraint holds: negated for an excluded entry."""
    value = 1.0 - confidence if question_id.startswith("contains_derived:") else confidence
    return round(value, ROUND_DIGITS)


def _points(labels: Sequence[ConstraintLabel]) -> list[tuple[float, bool]]:
    points = []
    for label in labels:
        satisfied = satisfied_by_hand(label.question_id, label.hand)
        if satisfied is not None and label.confidence is not None:
            points.append((frame_confidence(label.question_id, label.confidence), satisfied))
    return points


def compute_cuts(
    labels: Sequence[ConstraintLabel], *, target_satisfies: float, target_violates: float
) -> Cuts:
    """`t_hi`: the lowest cut where `satisfies` reaches its target precision; `t_lo`: the highest cut where
    `violates` does. An unreachable target leaves that side maximal (nothing is ever satisfied / violated)."""
    points = _points(labels)
    cuts = sorted({p for p, _ in points})
    t_hi = t_lo = None
    precision_hi = precision_lo = None
    n_hi = n_lo = 0
    for cut in cuts:
        selected = [s for p, s in points if p >= cut - EPSILON]
        if selected and sum(selected) / len(selected) >= target_satisfies - EPSILON:
            t_hi, precision_hi, n_hi = cut, sum(selected) / len(selected), len(selected)
            break
    for cut in reversed(cuts):
        selected = [s for p, s in points if p <= cut + EPSILON]
        precision = (len(selected) - sum(selected)) / len(selected) if selected else 0.0
        if selected and precision >= target_violates - EPSILON:
            t_lo, precision_lo, n_lo = cut, precision, len(selected)
            break
    overlap = t_hi is not None and t_lo is not None and t_lo > t_hi
    final_hi = INF if t_hi is None else t_hi
    final_lo = -INF if t_lo is None else min(t_lo, final_hi)
    return Cuts(
        t_hi=final_hi,
        t_lo=final_lo,
        hi_reachable=t_hi is not None,
        lo_reachable=t_lo is not None,
        overlap=overlap,
        precision_hi=precision_hi,
        precision_lo=precision_lo,
        n_hi=n_hi,
        n_lo=n_lo,
        n_used=len(points),
    )


@dataclass(frozen=True)
class PrecisionIntervals:
    """Bootstrap intervals of the precision of `satisfies` at `t_hi` and of `violates` at `t_lo` (FR-034)."""

    hi: tuple[float, float] | None
    lo: tuple[float, float] | None


def precision_intervals(
    labels: Sequence[ConstraintLabel], cuts: Cuts, *, seed: int = 0, n_resamples: int = 1000
) -> PrecisionIntervals:
    """95% percentile intervals over resamples of whole recipes, the cuts held fixed.

    A side whose target is unreachable has no interval. A resample with nothing at or beyond a cut is
    skipped for that side.
    """
    by_recipe: dict[int, list[tuple[float, bool]]] = {}
    for label in labels:
        satisfied = satisfied_by_hand(label.question_id, label.hand)
        if satisfied is not None and label.confidence is not None:
            point = (frame_confidence(label.question_id, label.confidence), satisfied)
            by_recipe.setdefault(label.recipe_id, []).append(point)
    clusters = list(by_recipe.values())
    if not clusters:
        return PrecisionIntervals(None, None)

    def hi_precision(points: list[tuple[float, bool]]) -> float:
        chosen = [s for p, s in points if p >= cuts.t_hi - EPSILON]
        return sum(chosen) / len(chosen) if chosen else math.nan

    def lo_precision(points: list[tuple[float, bool]]) -> float:
        chosen = [s for p, s in points if p <= cuts.t_lo + EPSILON]
        return (len(chosen) - sum(chosen)) / len(chosen) if chosen else math.nan

    def interval(statistic) -> tuple[float, float] | None:
        values = [
            v
            for v in cluster_bootstrap(clusters, statistic, n_resamples=n_resamples, seed=seed)
            if not math.isnan(v)
        ]
        return percentile_interval(values) if values else None

    return PrecisionIntervals(
        hi=interval(hi_precision) if cuts.hi_reachable else None,
        lo=interval(lo_precision) if cuts.lo_reachable else None,
    )


def _diet_correct(labels: Sequence[ConstraintLabel]) -> dict[Diet, dict[int, bool]]:
    """For each diet, one verdict per recipe: did the Decider's raw answer match the hand answer?"""
    verdicts: dict[Diet, dict[int, bool]] = {diet: {} for diet in Diet}
    for label in labels:
        if not label.question_id.startswith("diet:") or label.hand not in ("yes", "no"):
            continue
        if label.confidence is None:
            continue
        diet = Diet(label.question_id.split(":", 1)[1])
        verdicts[diet].setdefault(label.recipe_id, (label.confidence >= 0.5) == (label.hand == "yes"))
    return verdicts


def choose_judges(labels: Sequence[ConstraintLabel]) -> dict[Diet, DietChoice]:
    """A diet moves to the LLM judge only when the upper Wilson bound of the Decider's accuracy over the
    recipes labelled for it is below 0.80; with no labels it stays with the Decider."""
    choices: dict[Diet, DietChoice] = {}
    for diet, by_recipe in _diet_correct(labels).items():
        n, correct = len(by_recipe), sum(by_recipe.values())
        low, high = wilson(correct, n)
        accuracy = correct / n if n else 0.0
        choices[diet] = DietChoice(
            diet, "llm" if n and high < MOVE_BELOW else "decider", n, correct, accuracy, low, high
        )
    return choices


def topic_agreement(pairs: Sequence[tuple[int, int]], bound: float) -> TopicResult:
    """Agreement of the topic judge with the hand grades; `pairs` are (hand grade, judge grade)."""
    n = len(pairs)
    exact = sum(hand == judge for hand, judge in pairs)
    within_one = sum(abs(hand - judge) <= 1 for hand, judge in pairs)
    binary = sum((hand >= RELEVANT_FROM) == (judge >= RELEVANT_FROM) for hand, judge in pairs)
    low, high = wilson(binary, n)
    return TopicResult(
        n, exact, within_one, binary, binary / n if n else 0.0, low, high, bound, n > 0 and low >= bound
    )


def _table(data: Mapping[str, Any]) -> dict[str, Any]:
    return dict(data)


def write_thresholds(path: Path, result: Stage1Result) -> None:
    """Write the stage-1 result into `thresholds.toml`, keeping its other tables (such as `rephrasing`)."""
    data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    cuts = result.cuts
    data.update(
        {
            "t_hi": cuts.t_hi,
            "t_lo": cuts.t_lo,
            "t_hi_reachable": cuts.hi_reachable,
            "t_lo_reachable": cuts.lo_reachable,
            "bands_overlap": cuts.overlap,
            "labels_fingerprint": result.labels_fingerprint,
            "computed_at": result.computed_at,
            "targets": _table(result.targets),
            "diet_judge": {
                diet.value: {
                    "judge": choice.judge,
                    "n": choice.n,
                    "correct": choice.correct,
                    "accuracy": round(choice.accuracy, 4),
                    "low": round(choice.low, 4),
                    "high": round(choice.high, 4),
                }
                for diet, choice in result.diet_choices.items()
            },
        }
    )
    data.pop("topic_judge", None)
    if result.topic is not None:
        topic = result.topic
        data["topic_judge"] = {
            "n": topic.n,
            "agreement": round(topic.agreement, 4),
            "low": round(topic.low, 4),
            "high": round(topic.high, 4),
            "bound": topic.bound,
            "pass": topic.passed,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_toml(data), encoding="utf-8", newline="\n")


def read_thresholds(path: Path) -> tuple[Thresholds, dict[str, str]]:
    """The cuts as a `Thresholds` and the judge of each diet (`decider` or `llm`)."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    judges = {diet: str(entry["judge"]) for diet, entry in data.get("diet_judge", {}).items()}
    return Thresholds(float(data["t_lo"]), float(data["t_hi"])), judges


def _fmt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "n/a"


def _state(p: float, cuts: Cuts) -> str:
    if p >= cuts.t_hi:
        return "satisfies"
    if p <= cuts.t_lo:
        return "violates"
    return "unknown"


def _usable(labels: Sequence[ConstraintLabel]) -> list[ConstraintLabel]:
    return [x for x in labels if x.hand in ("yes", "no") and x.confidence is not None]


def _raw_correct(label: ConstraintLabel) -> bool:
    assert label.confidence is not None
    return (label.confidence >= 0.5) == (label.hand == "yes")


def render_stage1_report(
    labels: Sequence[ConstraintLabel], result: Stage1Result, *, permanent_failures: int
) -> str:
    cuts, usable = result.cuts, _usable(labels)
    lines = ["# Stage-1 validation of the judges", ""]
    targets = result.targets
    lines += [
        "## Targets (fixed before the first label sheet)",
        "",
        f"- precision of `satisfies`: {targets['satisfies']:.2f}",
        f"- precision of `violates`: {targets['violates']:.2f}",
        f"- topic judge agreement, lower Wilson bound: {targets['topic_agreement_lower']:.2f}",
        "",
        "## Shared thresholds",
        "",
    ]
    hi = f"{cuts.t_hi:.3f}" if cuts.hi_reachable else "unreachable (nothing is `satisfies`)"
    lo = f"{cuts.t_lo:.3f}" if cuts.lo_reachable else "unreachable (nothing is `violates`)"
    lines += [f"- t_hi = {hi} (precision {_fmt(cuts.precision_hi)}, n = {cuts.n_hi})"]
    lines += [f"- t_lo = {lo} (precision {_fmt(cuts.precision_lo)}, n = {cuts.n_lo})"]
    intervals = precision_intervals(labels, cuts)
    for name, value in (("satisfies at t_hi", intervals.hi), ("violates at t_lo", intervals.lo)):
        if value is not None:
            lines.append(
                f"- 95% bootstrap interval of the precision of `{name}` (resampling recipes): "
                f"{value[0]:.3f} to {value[1]:.3f}"
            )
    if cuts.overlap:
        lines.append("- the bands overlapped; t_lo was clamped to t_hi")
    lines.append(
        f"- computed over {cuts.n_used} (recipe, question) labels, `cannot_tell` and unjudged pairs left out"
    )
    lines += ["", "## Overall accuracy (weighted by inverse selection probability)", ""]
    if usable:
        accuracy = weighted_accuracy([(_raw_correct(x), x.probability) for x in usable])
        lines.append(
            f"- weighted accuracy of the Decider's raw answers: {accuracy:.3f} over {len(usable)} labels"
        )
    else:
        lines.append("- no usable labels")
    lines += [
        "",
        "## Per diet (accuracy and 95% Wilson interval over recipes)",
        "",
        "| Diet | Recipes | Accuracy | Interval | Judge | Unknown at the thresholds |",
        "|---|---|---|---|---|---|",
    ]
    for diet, choice in result.diet_choices.items():
        probabilities = [
            x.confidence for x in usable if x.question_id == f"diet:{diet.value}" and x.confidence is not None
        ]
        unknown = sum(_state(p, cuts) == "unknown" for p in probabilities)
        share = (
            f"{unknown / len(probabilities):.2f} ({unknown}/{len(probabilities)})" if probabilities else "n/a"
        )
        lines.append(
            f"| {diet.value} | {choice.n} | {choice.accuracy:.2f} | {choice.low:.2f}-{choice.high:.2f} "
            f"| {choice.judge} | {share} |"
        )
    moved = [d.value for d, c in result.diet_choices.items() if c.judge == "llm"]
    lines += ["", f"Diets moved to the LLM judge: {', '.join(moved) if moved else 'none'}."]
    lines += ["", "## Hard cases (reported separately)", ""]
    hard = [x for x in usable if x.stratum.startswith(HARD_PREFIXES)]
    if hard:
        for stratum in sorted({x.stratum for x in hard}):
            group = [x for x in hard if x.stratum == stratum]
            right = sum(_raw_correct(x) for x in group)
            lines.append(f"- {stratum}: {right}/{len(group)} correct")
    else:
        lines.append("- no hard-case labels")
    lines += ["", "## Topic judge", ""]
    topic = result.topic
    if topic is None:
        lines.append("- no topic labels")
    else:
        lines += [
            f"- labelled pairs: {topic.n}",
            f"- exact agreement: {topic.exact}/{topic.n}",
            f"- agreement within one grade: {topic.within_one}/{topic.n}",
            f"- binary agreement (relevant = grade 2 or 3): {topic.binary_agree}/{topic.n} "
            f"= {topic.agreement:.2f}, "
            f"95% Wilson interval {topic.low:.2f}-{topic.high:.2f}",
            f"- outcome: {'pass' if topic.passed else 'FAIL'} (lower bound must reach {topic.bound:.2f})",
        ]
    lines += [
        "",
        "## Counts",
        "",
        f"- permanent failures: {permanent_failures}",
        f"- cannot_tell labels: {sum(x.hand == 'cannot_tell' for x in labels)}",
    ]
    return "\n".join(lines) + "\n"
