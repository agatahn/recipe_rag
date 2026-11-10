from __future__ import annotations

import pytest

from recipes_rag.eval.judges.base import Judgment
from recipes_rag.eval.states import Thresholds, constraint_state, pick_version, recipe_state

T = Thresholds(t_lo=0.2, t_hi=0.8)


def _j(
    answer: str, confidence: float | None = None, *, judge: str = "decider", version: str = "v1"
) -> Judgment:
    return Judgment(
        recipe_id=1,
        question_id="diet:vegan",
        judge=judge,
        judge_version=version,
        run_id="r",
        answer=answer,
        confidence=confidence,
    )


@pytest.mark.parametrize(
    ("p", "expected"),
    [(0.95, "satisfies"), (0.8, "satisfies"), (0.5, "unknown"), (0.2, "violates"), (0.01, "violates")],
)
def test_decider_thresholds(p: float, expected: str) -> None:
    assert constraint_state(_j("yes", p), T, negate=False) == expected


def test_decider_negated_for_exclusion() -> None:
    assert constraint_state(_j("yes", 0.95), T, negate=True) == "violates"
    assert constraint_state(_j("no", 0.05), T, negate=True) == "satisfies"
    assert constraint_state(_j("yes", 0.5), T, negate=True) == "unknown"


@pytest.mark.parametrize(
    ("answer", "expected"), [("yes", "satisfies"), ("no", "violates"), ("cannot_tell", "unknown")]
)
def test_llm_answers(answer: str, expected: str) -> None:
    assert constraint_state(_j(answer, judge="llm"), T, negate=False) == expected


def test_llm_negated_swaps_yes_and_no() -> None:
    assert constraint_state(_j("yes", judge="llm"), T, negate=True) == "violates"
    assert constraint_state(_j("no", judge="llm"), T, negate=True) == "satisfies"
    assert constraint_state(_j("cannot_tell", judge="llm"), T, negate=True) == "unknown"


def test_missing_judgment_is_unknown() -> None:
    assert constraint_state(None, T, negate=False) == "unknown"
    assert constraint_state(None, T, negate=True) == "unknown"


def test_pick_version_follows_freeze_order() -> None:
    a = _j("yes", judge="llm", version="primary")
    b = _j("no", judge="llm", version="fallback")
    assert pick_version([b, a], ["primary", "fallback"]) is a
    assert pick_version([b], ["primary", "fallback"]) is b
    assert pick_version([b], ["primary"]) is None
    assert pick_version([], ["primary"]) is None


def test_recipe_state_combines_constraints() -> None:
    assert recipe_state(["satisfies", "satisfies"]) == "satisfies"
    assert recipe_state(["satisfies", "violates", "unknown"]) == "violates"
    assert recipe_state(["satisfies", "unknown"]) == "unknown"
    assert recipe_state([]) == "satisfies"


def test_thresholds_reject_inverted_bounds() -> None:
    with pytest.raises(ValueError, match="t_lo"):
        Thresholds(t_lo=0.9, t_hi=0.1)
