"""States of recipes from cached judgments only (FR-036, FR-039).

A question is `satisfies`, `violates` or `unknown`; an unknown carries its source: `cannot_tell` (the judge
said so), `uncertain` (the Decider's confidence lies between the frozen thresholds), `failed` (a permanent
judgment failure) or `not_judged`. The recipe state follows `recipe_state`.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from recipes_rag.dictionary import Diet
from recipes_rag.eval.judges.base import Judgment
from recipes_rag.eval.states import State, Thresholds, constraint_state, recipe_state

UnknownSource = Literal["cannot_tell", "uncertain", "failed", "not_judged"]
GradeSource = Literal["failed", "not_judged"]
RELEVANT_GRADE = 2  # topic grade 2 or 3 is relevant (FR-036)
MAX_FAILED_SHARE = 0.01  # SC-005: at most 1% of the pairs may lack a judgment, each with a permanent failure

Pair = tuple[int, str]


@dataclass(frozen=True)
class JudgedData:
    """The cached judgments the states need, read once."""

    confidences: Mapping[Pair, float]  # Decider P(yes) per (recipe, constraint question)
    llm_answers: Mapping[Pair, str]  # LLM answers: the diets moved to it and the topic grades
    failed: frozenset[Pair]  # pairs with a permanent judgment failure
    thresholds: Thresholds
    llm_diets: frozenset[Diet]


@dataclass(frozen=True)
class QuestionState:
    state: State
    source: UnknownSource | None  # set exactly when the state is `unknown`


@dataclass(frozen=True)
class RecipeStatus:
    """The constraint state of a recipe for a query, and its topic grade."""

    constraint: State
    sources: frozenset[UnknownSource]  # sources of the unknown questions; empty unless `unknown`
    grade: int | None
    grade_source: GradeSource | None  # why the grade is missing; None when it is known or not asked


StatesTable = Mapping[tuple[str, int], RecipeStatus]  # (query id, recipe id) -> status

NOT_JUDGED = RecipeStatus("unknown", frozenset({"not_judged"}), None, "not_judged")


def _missing(pair: Pair, judged: JudgedData) -> QuestionState:
    return QuestionState("unknown", "failed" if pair in judged.failed else "not_judged")


def question_state(recipe_id: int, question_id: str, judged: JudgedData) -> QuestionState:
    """State of one constraint question; exclusions negate the `contains_derived` question."""
    pair = (recipe_id, question_id)
    by_llm = question_id.startswith("diet:") and Diet(question_id.split(":", 1)[1]) in judged.llm_diets
    negate = question_id.startswith("contains_derived:")
    judgment: Judgment
    if by_llm:
        answer = judged.llm_answers.get(pair)
        if answer is None:
            return _missing(pair, judged)
        judgment = Judgment(recipe_id, question_id, "llm", "", "", answer, None)
    else:
        confidence = judged.confidences.get(pair)
        if confidence is None:
            return _missing(pair, judged)
        judgment = Judgment(
            recipe_id, question_id, "decider", "", "", "yes" if confidence >= 0.5 else "no", confidence
        )
    state = constraint_state(judgment, judged.thresholds, negate=negate)
    if state != "unknown":
        return QuestionState(state, None)
    return QuestionState("unknown", "cannot_tell" if by_llm else "uncertain")


def topic_grade(recipe_id: int, query_id: str, judged: JudgedData) -> tuple[int | None, GradeSource | None]:
    pair = (recipe_id, f"topic:{query_id}")
    answer = judged.llm_answers.get(pair)
    if answer is not None and answer.isdigit():
        return int(answer), None
    return None, "failed" if pair in judged.failed else "not_judged"


def recipe_status(
    recipe_id: int,
    query_id: str,
    question_ids: Sequence[str],
    judged: JudgedData,
    *,
    with_topic: bool,
) -> RecipeStatus:
    """FR-036: satisfies when every question is satisfied, violates when any is violated, else unknown."""
    questions = [question_state(recipe_id, q, judged) for q in question_ids]
    state = recipe_state(q.state for q in questions)
    sources: frozenset[UnknownSource] = frozenset()
    if state == "unknown":
        sources = frozenset(q.source for q in questions if q.state == "unknown" and q.source is not None)
    grade, grade_source = topic_grade(recipe_id, query_id, judged) if with_topic else (None, None)
    return RecipeStatus(state, sources, grade, grade_source)


def is_relevant(status: RecipeStatus) -> bool:
    return status.grade is not None and status.grade >= RELEVANT_GRADE


def returned_states(
    recipes: Mapping[str, Iterable[int]],
    questions: Mapping[str, Sequence[str]],
    *,
    feasible: Collection[str],
    judged: JudgedData,
) -> StatesTable:
    """The status of every (query, recipe); only `feasible` queries have a topic question (FR-036)."""
    table: dict[tuple[str, int], RecipeStatus] = {}
    for query_id, recipe_ids in recipes.items():
        for recipe_id in recipe_ids:
            table[(query_id, recipe_id)] = recipe_status(
                recipe_id,
                query_id,
                questions.get(query_id, ()),
                judged,
                with_topic=query_id in feasible,
            )
    return table


def has_judgment(
    recipe_id: int, query_id: str, question_ids: Sequence[str], judged: JudgedData, *, with_topic: bool
) -> bool:
    """Whether any question of the query has a cached judgment for the recipe (the judged pool, FR-037)."""
    for question_id in question_ids:
        by_llm = question_id.startswith("diet:") and Diet(question_id.split(":", 1)[1]) in judged.llm_diets
        source = judged.llm_answers if by_llm else judged.confidences
        if (recipe_id, question_id) in source:
            return True
    return with_topic and (recipe_id, f"topic:{query_id}") in judged.llm_answers


@dataclass(frozen=True)
class Coverage:
    """How many (recipe, question) pairs of the returned recipes have a judgment (SC-005)."""

    total: int
    failed: int  # no judgment, a permanent failure recorded
    not_judged: int  # no judgment and no failure

    @property
    def final(self) -> bool:
        """SC-005: nothing unjudged without a failure, and at most 1% of the pairs failed."""
        return self.not_judged == 0 and self.failed <= MAX_FAILED_SHARE * self.total


def judging_coverage(
    recipes: Mapping[str, Iterable[int]],
    questions: Mapping[str, Sequence[str]],
    *,
    feasible: Collection[str],
    judged: JudgedData,
) -> Coverage:
    total = failed = not_judged = 0
    for query_id, recipe_ids in recipes.items():
        ids = [*questions.get(query_id, ())]
        if query_id in feasible:
            ids.append(f"topic:{query_id}")
        for recipe_id in dict.fromkeys(recipe_ids):
            for question_id in ids:
                by_llm = question_id.startswith("topic:") or (
                    question_id.startswith("diet:") and Diet(question_id.split(":", 1)[1]) in judged.llm_diets
                )
                source = judged.llm_answers if by_llm else judged.confidences
                total += 1
                if (recipe_id, question_id) in source:
                    continue
                if (recipe_id, question_id) in judged.failed:
                    failed += 1
                else:
                    not_judged += 1
    return Coverage(total, failed, not_judged)
