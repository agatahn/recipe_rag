"""The empty-query review: who the author reads and what a match does (FR-038, T093)."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_guide import _guide_text
from test_judging_plan import _query

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.empty_review import (
    ReviewQueue,
    apply_review,
    build_queue,
    export_review,
    import_review,
    satisfy_probability,
)
from recipes_rag.eval.guide import Guide, load_guide
from recipes_rag.eval.judges.base import RecipeText
from recipes_rag.eval.states import Thresholds
from recipes_rag.eval.supply import SupplyInputs

THRESHOLDS = Thresholds(t_lo=0.38, t_hi=0.45)
VERSION = "decider|test|q1|guide2"


@pytest.fixture
def guide(tmp_path: Path) -> Guide:
    path = tmp_path / "guide.toml"
    path.write_text(_guide_text(groups='[groups.egg]\ndescription = "Hen eggs."\n'), encoding="utf-8")
    return load_guide(path)


def _inputs(pool, confidences=None, llm_answers=None, llm_diets=()) -> SupplyInputs:
    return SupplyInputs(
        pool=pool,
        confidences=confidences or {},
        llm_answers=llm_answers or {},
        grades={},
        thresholds=THRESHOLDS,
        decider_version=VERSION,
        llm_diets=frozenset(llm_diets),
    )


def _empty(query_id: str = "dev-empty-01", **kwargs):
    return _query(query_id, kind="empty", **kwargs)


def test_the_queue_lists_every_satisfying_recipe_and_the_most_likely_unknown_ones(
    guide: Guide, dictionary: Dictionary
) -> None:
    query = _empty(diets=(Diet.VEGAN,))
    confidences = {
        (1, "diet:vegan"): 0.9,  # satisfies
        (2, "diet:vegan"): 0.1,  # violates: not reviewed
        (3, "diet:vegan"): 0.43,  # unknown, likelier
        (4, "diet:vegan"): 0.40,  # unknown
        (5, "diet:vegan"): 0.42,  # unknown
    }
    inputs = _inputs({"dev-empty-01": [1, 2, 3, 4, 5]}, confidences)
    queue = build_queue(query, inputs, dictionary, guide, top_unknown=2)
    assert queue.satisfying == (1,)
    assert queue.unknown == (3, 5)  # highest probability first
    assert queue.unknown_not_reviewed == 1
    assert queue.reviewed == (1, 3, 5)


def test_fewer_unknown_recipes_than_the_limit_are_all_listed(guide: Guide, dictionary: Dictionary) -> None:
    query = _empty(diets=(Diet.VEGAN,))
    inputs = _inputs({"dev-empty-01": [1, 2]}, {(1, "diet:vegan"): 0.42, (2, "diet:vegan"): 0.41})
    queue = build_queue(query, inputs, dictionary, guide)
    assert queue.unknown == (1, 2)
    assert queue.unknown_not_reviewed == 0


def test_the_probability_is_the_product_over_the_constraints(guide: Guide, dictionary: Dictionary) -> None:
    query = _empty(diets=(Diet.VEGAN,), exclude=("egg",))
    inputs = _inputs({"dev-empty-01": [1]}, {(1, "diet:vegan"): 0.8, (1, "contains_derived:egg"): 0.25})
    assert satisfy_probability(query, 1, inputs, dictionary, guide) == pytest.approx(0.8 * 0.75)


def test_llm_answers_count_one_half_or_zero(guide: Guide, dictionary: Dictionary) -> None:
    query = _empty(diets=(Diet.GLUTEN_FREE,))
    inputs = _inputs(
        {"dev-empty-01": [1, 2, 3, 4]},
        llm_answers={
            (1, "diet:gluten_free"): "yes",
            (2, "diet:gluten_free"): "cannot_tell",
            (3, "diet:gluten_free"): "no",
        },
        llm_diets=(Diet.GLUTEN_FREE,),
    )
    probabilities = [satisfy_probability(query, r, inputs, dictionary, guide) for r in (1, 2, 3, 4)]
    assert probabilities == [1.0, 0.5, 0.0, 0.5]  # a missing answer is as unknown as cannot_tell


def test_a_query_without_constraints_questions_has_every_recipe_satisfying(
    guide: Guide, dictionary: Dictionary
) -> None:
    query = _empty(diets=())
    queue = build_queue(query, _inputs({"dev-empty-01": [7, 8]}), dictionary, guide)
    assert queue.satisfying == (7, 8)


def _recipe(recipe_id: int) -> RecipeText:
    return RecipeText(recipe_id, f"Recipe {recipe_id}", ("1 cup rice", "2 eggs"), ("Cook.", "Serve."))


def test_the_sheet_shows_the_recipe_and_the_constraints_and_asks_for_a_match(
    guide: Guide, dictionary: Dictionary, tmp_path: Path
) -> None:
    query = _empty(diets=(Diet.VEGAN,), require=("egg",))
    queue = ReviewQueue("dev-empty-01", satisfying=(1,), unknown=(2,), unknown_not_reviewed=0)
    path = tmp_path / "empty_review.toml"
    export_review(path, [query], [queue], {1: _recipe(1), 2: _recipe(2)}, seed=1)
    text = path.read_text(encoding="utf-8")
    assert 'kind = "empty_review"' in text
    assert "Recipe 1" in text
    assert "2 eggs" in text
    assert 'diets = ["vegan"]' in text
    assert 'match = ""' in text


def _answer(path: Path, value: str, *, only_first: bool = False) -> None:
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('match = ""', f"match = {value}", 1 if only_first else -1), encoding="utf-8")


def test_the_import_reads_the_matches_per_recipe(
    guide: Guide, dictionary: Dictionary, tmp_path: Path
) -> None:
    query = _empty()
    queue = ReviewQueue("dev-empty-01", satisfying=(1, 2), unknown=(), unknown_not_reviewed=0)
    path = tmp_path / "empty_review.toml"
    export_review(path, [query], [queue], {1: _recipe(1), 2: _recipe(2)}, seed=1)
    _answer(path, "true", only_first=True)
    _answer(path, "false")
    outcomes = import_review(path)
    assert sorted(outcomes["dev-empty-01"].values()) == [False, True]
    assert set(outcomes["dev-empty-01"]) == {1, 2}


def test_an_unanswered_item_is_rejected(tmp_path: Path) -> None:
    query = _empty()
    queue = ReviewQueue("dev-empty-01", satisfying=(1,), unknown=(), unknown_not_reviewed=0)
    path = tmp_path / "empty_review.toml"
    export_review(path, [query], [queue], {1: _recipe(1)}, seed=1)
    with pytest.raises(EvalInputError, match="match"):
        import_review(path)


def test_one_match_moves_the_query_out_of_empty_and_others_stay() -> None:
    queries = [_empty("dev-empty-01"), _empty("dev-empty-02")]
    outcomes = {"dev-empty-01": {1: False, 2: True}, "dev-empty-02": {3: False}}
    updated, report = apply_review(queries, outcomes)
    status = {q.query_id: q.status for q in updated}
    assert status == {"dev-empty-01": "replaced"}  # only the changed queries are returned
    assert report.matches == {"dev-empty-01": 1, "dev-empty-02": 0}
    assert report.reviewed == {"dev-empty-01": 2, "dev-empty-02": 1}


def test_a_frozen_query_cannot_be_moved() -> None:
    queries = [_empty("dev-empty-01").model_copy(update={"status": "frozen"})]
    with pytest.raises(EvalInputError, match="frozen"):
        apply_review(queries, {"dev-empty-01": {1: True}})


def test_unanswered_items_are_allowed_once_the_query_has_a_match(tmp_path: Path) -> None:
    query = _empty()
    queue = ReviewQueue("dev-empty-01", satisfying=(1, 2, 3), unknown=(), unknown_not_reviewed=0)
    path = tmp_path / "empty_review.toml"
    export_review(path, [query], [queue], {i: _recipe(i) for i in (1, 2, 3)}, seed=1)
    _answer(path, "true", only_first=True)  # the other two stay empty
    outcomes = import_review(path)
    assert list(outcomes["dev-empty-01"].values()) == [True]
