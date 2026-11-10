"""Decider judge tests with a fake engine (research R1, acceptance US4-2, J2, FR-025a)."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping

import pytest

from recipes_rag.errors import JudgeConfigError
from recipes_rag.eval.judges.base import Question, RecipeText
from recipes_rag.eval.judges.decider import (
    BASE_REVISION,
    DECIDER_REPO,
    DECIDER_REVISION,
    WINDOW_TOKENS,
    DeciderJudge,
    load_decider,
)

QUESTIONS = (
    Question("diet:vegan", "Is it vegan?"),
    Question("contains:egg", "Is egg an ingredient?"),
    Question("contains_derived:egg", "Does it contain egg in any form?"),
)


def _recipe(recipe_id: int = 1, ingredients: tuple[str, ...] = ("1 cup flour",)) -> RecipeText:
    return RecipeText(recipe_id, "Cake", ingredients, ("Mix.",))


class FakeEngine:
    """Probabilities by question id; one token per character unless a recipe is marked long."""

    def __init__(self, probabilities: Mapping[str, float], tokens_per_char: int = 1) -> None:
        self.probabilities = dict(probabilities)
        self.tokens_per_char = tokens_per_char
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def count_tokens(self, text: str) -> int:
        return len(text) * self.tokens_per_char

    def ask_noul(self, state: str, questions: Mapping[str, str]) -> dict[str, float]:
        self.calls.append((state, tuple(questions)))
        return {qid: self.probabilities[qid] for qid in questions}


def _judge(engine: FakeEngine) -> DeciderJudge:
    return DeciderJudge(engine, guide_version=1)


def test_all_questions_of_a_recipe_go_into_one_call() -> None:
    engine = FakeEngine({"diet:vegan": 0.9, "contains:egg": 0.1, "contains_derived:egg": 0.2})
    judge = _judge(engine)
    judge.judge(_recipe(1), QUESTIONS, run_id="r1")
    judge.judge(_recipe(2), QUESTIONS, run_id="r1")
    assert len(engine.calls) == 2
    assert all(len(call[1]) == 3 for call in engine.calls)


def test_judgment_stores_the_raw_choice_and_probability() -> None:
    engine = FakeEngine({"diet:vegan": 0.5, "contains:egg": 0.49, "contains_derived:egg": 0.97})
    result = _judge(engine).judge(_recipe(), QUESTIONS, run_id="r9")
    by_id = {j.question_id: j for j in result.judgments}
    assert by_id["diet:vegan"].answer == "yes"  # P >= 0.5 is the model's more likely option
    assert by_id["contains:egg"].answer == "no"
    assert by_id["contains_derived:egg"].answer == "yes"
    assert by_id["contains_derived:egg"].confidence == pytest.approx(0.97)
    assert {j.judge for j in result.judgments} == {"decider"}
    assert {j.run_id for j in result.judgments} == {"r9"}
    assert not result.failures


def test_answers_are_never_thresholded_states() -> None:
    engine = FakeEngine({"diet:vegan": 0.93, "contains:egg": 0.2, "contains_derived:egg": 0.2})
    answers = {j.answer for j in _judge(engine).judge(_recipe(), QUESTIONS, run_id="r").judgments}
    assert answers <= {"yes", "no"}  # satisfies / violates / unknown are computed later


def test_an_input_over_the_window_is_a_permanent_failure_not_a_judgment() -> None:
    engine = FakeEngine({q.question_id: 0.5 for q in QUESTIONS})
    long_recipe = _recipe(5, ingredients=("x" * (WINDOW_TOKENS + 1),))
    result = _judge(engine).judge(long_recipe, QUESTIONS, run_id="r")
    assert result.judgments == []
    assert {f.reason for f in result.failures} == {"too_long"}
    assert all(f.permanent for f in result.failures)
    assert {f.question_id for f in result.failures} == {q.question_id for q in QUESTIONS}
    assert engine.calls == []  # never truncated and never sent


def test_a_recipe_just_inside_the_window_is_judged() -> None:
    engine = FakeEngine({q.question_id: 0.5 for q in QUESTIONS})
    result = _judge(engine).judge(_recipe(ingredients=("x" * 100,)), QUESTIONS, run_id="r")
    assert len(result.judgments) == 3


def test_version_embeds_both_pinned_revisions_and_the_guide() -> None:
    version = _judge(FakeEngine({})).version
    assert version == f"decider|{DECIDER_REPO}@2b52a62|base@b1485b2|q1|guide1"
    assert DECIDER_REVISION.startswith("2b52a62")
    assert BASE_REVISION.startswith("b1485b2")


def test_module_imports_without_strands_decider() -> None:
    code = (
        "import sys; sys.modules['strands_decider'] = None; sys.modules['torch'] = None;"
        "import recipes_rag.eval.judges.decider as d; print(d.DECIDER_REPO)"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert DECIDER_REPO in done.stdout


def test_load_without_strands_decider_raises_a_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "strands_decider", None)
    with pytest.raises(JudgeConfigError, match="judge"):
        load_decider(guide_version=1)
