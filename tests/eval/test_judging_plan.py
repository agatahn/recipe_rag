"""The judging plan: which (recipe, question) pairs a set of pools needs (FR-023, FR-025)."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_guide import _guide_text

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.guide import Guide, load_guide
from recipes_rag.eval.judges.pairs import PoolRow, build_plan
from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints


def _query(
    query_id: str,
    *,
    kind: str = "feasible",
    diets: tuple[Diet, ...] = (Diet.VEGAN,),
    require: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
    search_text: str = "lemon cake",
) -> EvalQuery:
    return EvalQuery(
        query_id=query_id,
        text="free text of the query that a judge must never see",
        kind=kind,  # type: ignore[arg-type]
        split="dev",
        topic_kind="concrete" if kind == "feasible" else None,
        constraints=QueryConstraints(
            topic="cake" if kind == "feasible" else None,
            search_text=search_text,
            keywords=["cake"],
            diets=list(diets),
            exclude_ingredients=list(exclude),
            require_ingredients=list(require),
        ),
        candidate_count=100,
        template_id="feasible-none",
        status="active",
    )


@pytest.fixture
def guide(tmp_path: Path) -> Guide:
    extra = (
        '[groups.egg]\ndescription = "Hen eggs."\n'
        '[groups.dairy]\ndescription = "Milk products such as milk, cheese and butter."\n'
    )
    path = tmp_path / "guide.toml"
    path.write_text(_guide_text(groups=extra), encoding="utf-8")
    return load_guide(path)


def test_a_pool_row_gives_a_topic_pair_and_the_constraint_pairs(guide: Guide, dictionary: Dictionary) -> None:
    query = _query("dev-feasible-01", diets=(Diet.VEGAN, Diet.NUT_FREE), require=("egg",), exclude=("dairy",))
    plan = build_plan([query], [PoolRow("dev-feasible-01", "pool_unfiltered", 10)], dictionary, guide)
    ids = sorted(t.question_id for t in plan.llm_tasks)
    assert ids == [
        "contains:egg",
        "contains_derived:dairy",
        "diet:nut_free",
        "diet:vegan",
        "topic:dev-feasible-01",
    ]
    assert {q.question_id for q in plan.recipe_questions[10]} == set(ids) - {"topic:dev-feasible-01"}


def test_topic_tasks_carry_only_the_search_text(guide: Guide, dictionary: Dictionary) -> None:
    plan = build_plan(
        [_query("dev-feasible-01")], [PoolRow("dev-feasible-01", "reference", 1)], dictionary, guide
    )
    topic = next(t for t in plan.llm_tasks if t.kind == "topic")
    assert topic.search_text == "lemon cake"
    assert topic.question is None
    for task in plan.llm_tasks:
        assert "free text of the query" not in (task.question or "")


def test_exclusion_is_asked_as_contains_derived_never_a_negative_question(
    guide: Guide, dictionary: Dictionary
) -> None:
    query = _query("dev-feasible-01", diets=(Diet.VEGAN,), exclude=("egg",))
    plan = build_plan([query], [PoolRow("dev-feasible-01", "reference", 1)], dictionary, guide)
    texts = {t.question_id: t.question for t in plan.llm_tasks if t.kind == "constraint"}
    assert "contains_derived:egg" in texts
    assert "contains:egg" not in texts
    assert "any form" in (texts["contains_derived:egg"] or "")


def test_the_same_recipe_in_two_queries_shares_questions(guide: Guide, dictionary: Dictionary) -> None:
    queries = [_query("dev-feasible-01"), _query("dev-feasible-02")]
    pool = [PoolRow("dev-feasible-01", "reference", 5), PoolRow("dev-feasible-02", "reference", 5)]
    plan = build_plan(queries, pool, dictionary, guide)
    assert [q.question_id for q in plan.recipe_questions[5]] == ["diet:vegan"]
    assert sorted(t.question_id for t in plan.llm_tasks if t.kind == "topic") == [
        "topic:dev-feasible-01",
        "topic:dev-feasible-02",
    ]


def test_an_empty_control_set_needs_constraint_pairs_only(guide: Guide, dictionary: Dictionary) -> None:
    query = _query("dev-empty-01", kind="empty", require=("egg",))
    plan = build_plan([query], [PoolRow("dev-empty-01", "empty_check", 3)], dictionary, guide)
    assert not [t for t in plan.llm_tasks if t.kind == "topic"]
    assert {t.question_id for t in plan.llm_tasks} == {"diet:vegan", "contains:egg"}


def test_names_outside_the_dictionary_are_soft_and_not_asked(guide: Guide, dictionary: Dictionary) -> None:
    query = _query("dev-feasible-01", require=("unobtainium",))
    plan = build_plan([query], [PoolRow("dev-feasible-01", "reference", 1)], dictionary, guide)
    assert {t.question_id for t in plan.llm_tasks if t.kind == "constraint"} == {"diet:vegan"}


def test_an_entry_without_a_guide_description_is_an_input_error(guide: Guide, dictionary: Dictionary) -> None:
    query = _query("dev-feasible-01", require=("flour",))
    with pytest.raises(EvalInputError, match="flour"):
        build_plan([query], [PoolRow("dev-feasible-01", "reference", 1)], dictionary, guide)


def test_rows_of_unknown_queries_are_ignored_and_an_empty_pool_gives_an_empty_plan(
    guide: Guide, dictionary: Dictionary
) -> None:
    plan = build_plan(
        [_query("dev-feasible-01")], [PoolRow("dev-feasible-99", "reference", 1)], dictionary, guide
    )
    assert plan.llm_tasks == []
    assert plan.recipe_questions == {}
    assert plan.recipe_ids == []
