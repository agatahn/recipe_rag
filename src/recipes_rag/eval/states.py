"""Constraint states: how raw judgments and thresholds become satisfies / violates / unknown."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from recipes_rag.eval.judges.base import Judgment

State = Literal["satisfies", "violates", "unknown"]


@dataclass(frozen=True)
class Thresholds:
    """Decider confidence cuts: `p >= t_hi` satisfies, `p <= t_lo` violates, in between unknown."""

    t_lo: float
    t_hi: float

    def __post_init__(self) -> None:
        if self.t_lo > self.t_hi:
            raise ValueError(f"t_lo ({self.t_lo}) must not exceed t_hi ({self.t_hi})")


def constraint_state(j: Judgment | None, thresholds: Thresholds, *, negate: bool) -> State:
    """State of one constraint; `negate` is for exclusions (the question asks "contains X?").

    A missing judgment (permanent failure, FR-025a) is `unknown`.
    """
    if j is None:
        return "unknown"
    if j.judge == "decider":
        if j.confidence is None:
            return "unknown"
        p = 1.0 - j.confidence if negate else j.confidence
        if p >= thresholds.t_hi:
            return "satisfies"
        if p <= thresholds.t_lo:
            return "violates"
        return "unknown"
    answer = j.answer
    if negate and answer in ("yes", "no"):
        answer = "no" if answer == "yes" else "yes"
    if answer == "yes":
        return "satisfies"
    if answer == "no":
        return "violates"
    return "unknown"


def pick_version(judgments: Sequence[Judgment], allowed: Sequence[str]) -> Judgment | None:
    """The judgment of the first allowed version that is present (freeze order, FR-022b)."""
    by_version = {j.judge_version: j for j in judgments}
    for version in allowed:
        if version in by_version:
            return by_version[version]
    return None


def recipe_state(states: Iterable[State]) -> State:
    """All constraints satisfied, any violated, otherwise unknown; no constraints means satisfied."""
    collected = tuple(states)
    if "violates" in collected:
        return "violates"
    if all(s == "satisfies" for s in collected):
        return "satisfies"
    return "unknown"
