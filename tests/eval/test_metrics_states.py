"""Constraint states of returned recipes from cached judgments (T063, FR-036, FR-039)."""

from __future__ import annotations

from dataclasses import replace

from metrics_fixtures import F1, F2, F3, JUDGED, QUESTIONS, THRESHOLDS, recipes_by_query

from recipes_rag.dictionary import Diet
from recipes_rag.eval.metrics.states import (
    RecipeStatus,
    is_relevant,
    question_state,
    recipe_status,
    returned_states,
)


def _status(recipe_id: int, query_id: str) -> RecipeStatus:
    return recipe_status(
        recipe_id, query_id, QUESTIONS[query_id], JUDGED, with_topic=query_id != "test-empty-01"
    )


def test_decider_confidence_is_cut_by_the_frozen_thresholds() -> None:
    assert question_state(101, "diet:vegan", JUDGED).state == "satisfies"
    assert question_state(104, "diet:vegan", JUDGED).state == "violates"
    middle = question_state(105, "diet:vegan", JUDGED)
    assert (middle.state, middle.source) == ("unknown", "uncertain")


def test_an_exclusion_negates_the_derived_question() -> None:
    assert question_state(401, "contains_derived:egg", JUDGED).state == "satisfies"  # P(egg) .05
    assert question_state(409, "contains_derived:egg", JUDGED).state == "violates"  # P(egg) .9
    assert question_state(410, "contains_derived:egg", JUDGED).source == "uncertain"


def test_a_diet_on_the_llm_uses_its_answer() -> None:
    assert question_state(501, "diet:gluten_free", JUDGED).state == "satisfies"
    assert question_state(503, "diet:gluten_free", JUDGED).state == "violates"
    unsure = question_state(502, "diet:gluten_free", JUDGED)
    assert (unsure.state, unsure.source) == ("unknown", "cannot_tell")


def test_the_diet_judge_choice_decides_which_judge_is_read() -> None:
    on_decider = replace(JUDGED, llm_diets=frozenset())
    # no Decider confidence for the gluten_free question: not judged
    assert question_state(501, "diet:gluten_free", on_decider).source == "not_judged"
    assert JUDGED.llm_diets == frozenset({Diet.GLUTEN_FREE})


def test_a_missing_judgment_is_unknown_with_its_source() -> None:
    assert question_state(108, "diet:vegan", JUDGED).source == "not_judged"
    assert question_state(109, "diet:vegan", JUDGED).source == "failed"
    assert question_state(108, "diet:vegan", JUDGED).state == "unknown"


def test_unknown_sources_are_the_four_of_fr_039() -> None:
    sources = {
        question_state(105, "diet:vegan", JUDGED).source,
        question_state(502, "diet:gluten_free", JUDGED).source,
        question_state(109, "diet:vegan", JUDGED).source,
        question_state(108, "diet:vegan", JUDGED).source,
    }
    assert sources == {"uncertain", "cannot_tell", "failed", "not_judged"}


def test_the_recipe_state_follows_fr_036() -> None:
    assert _status(101, F1).constraint == "satisfies"
    assert _status(104, F1).constraint == "violates"
    assert _status(105, F1).constraint == "unknown"
    assert _status(105, F1).sources == frozenset({"uncertain"})
    both = _status(409, F2)  # vegan satisfied, egg violated
    assert both.constraint == "violates"
    assert _status(410, F2).constraint == "unknown"
    assert _status(401, F2).constraint == "satisfies"


def test_a_violation_wins_over_an_unknown_question() -> None:
    mixed = recipe_status(409, F2, ["diet:vegan", "contains_derived:egg"], JUDGED, with_topic=True)
    assert mixed.constraint == "violates"
    assert mixed.sources == frozenset()


def test_topic_grades_and_their_unknown_sources() -> None:
    assert _status(101, F1).grade == 3
    assert _status(103, F1).grade == 1
    not_judged = _status(106, F1)
    assert (not_judged.grade, not_judged.grade_source) == (None, "not_judged")
    failed = _status(107, F1)
    assert (failed.grade, failed.grade_source) == (None, "failed")
    assert _status(701, "test-empty-01").grade is None
    assert _status(701, "test-empty-01").grade_source is None  # an empty query has no topic question


def test_relevance_is_a_grade_of_two_or_three() -> None:
    assert is_relevant(_status(102, F1))
    assert not is_relevant(_status(103, F1))
    assert not is_relevant(_status(106, F1))
    assert is_relevant(
        _status(502, F3)
    )  # relevance is the topic grade alone; the constraint is a separate gate


def test_returned_states_covers_every_recipe_of_every_query() -> None:
    table = returned_states(recipes_by_query(), QUESTIONS, feasible={F1, F2, F3}, judged=JUDGED)
    assert table[(F1, 901)].constraint == "satisfies"
    assert table[(F1, 901)].grade == 3
    assert (F2, 301) in table
    assert (F3, 503) in table
    assert table[("test-empty-01", 601)].constraint == "violates"
    assert THRESHOLDS.t_hi == 0.8
