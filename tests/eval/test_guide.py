"""Annotation guide tests (FR-020, contracts/files.md, acceptance US4-1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from recipes_rag.dictionary import Diet
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.guide import DISPUTED_TOPICS, TOPIC_SCALE_SIZE, Guide, build_questions, load_guide

DISPUTED = ("plain flour", "beer", "broth", "soy sauce", "oats", "honey", "gelatin", "worcestershire sauce")


def _guide_text(**overrides: str) -> str:
    diets = "\n".join(
        f'[diets.{d.value}]\ndefinition = "Definition of {d.value}."\n'
        f'source = "Public source for {d.value}."\n'
        for d in Diet
    )
    disputed = "\n".join(
        f'[[disputed_cases]]\ningredient = "{name}"\ndecision = "Decided in advance: {name}."\n'
        for name in DISPUTED
    )
    parts = {
        "head": 'version = 2\ngeneral_rules = ["Directions rule (D5): only added ingredients count.",'
        ' "Use cannot_tell when the text does not decide it."]\n',
        "diets": diets,
        "disputed": disputed,
        "groups": '[groups.dairy]\ndescription = "Milk products such as milk, cheese and butter."\n',
        "questions": (
            "[questions]\n"
            'diet = "Using this definition: {definition} Does this recipe satisfy the diet?"\n'
            'contains = "Is {ingredient} ({description}) an ingredient of this dish?"\n'
            'contains_derived = "Does this dish contain {ingredient} in any form ({description})?"\n'
        ),
        "topic": (
            "[topic]\n"
            'instructions = "Grade how well the recipe fits the request."\n'
            'scale = ["0: unrelated", "1: related", "2: relevant", "3: exactly"]\n'
        ),
    }
    parts.update(overrides)
    return "\n".join(parts.values())


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "guide.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_guide_loads(tmp_path: Path) -> None:
    guide = load_guide(_write(tmp_path, _guide_text()))
    assert guide.version == 2
    assert set(guide.diets) == {d.value for d in Diet}
    assert len(guide.topic.scale) == TOPIC_SCALE_SIZE
    assert {c.ingredient for c in guide.disputed_cases} >= set(DISPUTED)


def test_missing_file_is_an_input_error(tmp_path: Path) -> None:
    with pytest.raises(EvalInputError, match="guide"):
        load_guide(tmp_path / "missing.toml")


def test_version_must_be_an_integer(tmp_path: Path) -> None:
    text = _guide_text(head='version = "two"\ngeneral_rules = ["D5 directions", "cannot_tell"]\n')
    with pytest.raises(EvalInputError, match="version"):
        load_guide(_write(tmp_path, text))


def test_every_diet_needs_a_definition_and_a_source(tmp_path: Path) -> None:
    text = _guide_text().replace('source = "Public source for vegan."', 'source = ""')
    with pytest.raises(EvalInputError, match="vegan"):
        load_guide(_write(tmp_path, text))


def test_a_missing_diet_is_rejected(tmp_path: Path) -> None:
    text = _guide_text().replace("[diets.nut_free]", "[diets.nuts]")
    with pytest.raises(EvalInputError, match="nut_free"):
        load_guide(_write(tmp_path, text))


def test_templates_must_have_exactly_their_slots(tmp_path: Path) -> None:
    bad = _guide_text().replace("Is {ingredient} ({description})", "Is {ingredient} ({desc})")
    with pytest.raises(EvalInputError, match="contains"):
        load_guide(_write(tmp_path, bad))
    missing = _guide_text().replace("Using this definition: {definition} ", "Using this definition: ")
    with pytest.raises(EvalInputError, match="diet"):
        load_guide(_write(tmp_path, missing))


def test_disputed_cases_must_cover_the_eight_ingredients(tmp_path: Path) -> None:
    text = _guide_text(disputed="")
    with pytest.raises(EvalInputError, match="disputed"):
        load_guide(_write(tmp_path, text))


def test_general_rules_need_cannot_tell_and_the_directions_rule(tmp_path: Path) -> None:
    text = _guide_text(head='version = 2\ngeneral_rules = ["Only one rule."]\n')
    with pytest.raises(EvalInputError, match="general_rules"):
        load_guide(_write(tmp_path, text))


def test_topic_scale_has_four_items(tmp_path: Path) -> None:
    text = _guide_text().replace(', "3: exactly"', "")
    with pytest.raises(EvalInputError, match="scale"):
        load_guide(_write(tmp_path, text))


def test_the_real_guide_loads_when_present() -> None:
    from recipes_rag.eval.paths import GUIDE_PATH

    if not GUIDE_PATH.is_file():
        pytest.skip("annotation_guide.toml is written in T061")
    guide = load_guide(GUIDE_PATH)
    assert guide.version >= 1


def _guide(tmp_path: Path) -> Guide:
    return load_guide(_write(tmp_path, _guide_text()))


def test_diet_questions_are_one_per_diet_and_verbatim(tmp_path: Path) -> None:
    guide = _guide(tmp_path)
    questions = {
        q.question_id: q.text for q in build_questions(guide, None) if q.question_id.startswith("diet:")
    }
    assert set(questions) == {f"diet:{d.value}" for d in Diet}
    assert questions["diet:vegan"] == (
        "Using this definition: Definition of vegan. Does this recipe satisfy the diet?"
    )


def test_ingredient_questions_use_the_group_description(tmp_path: Path) -> None:
    guide = _guide(tmp_path)
    questions = {q.question_id: q.text for q in build_questions(guide, None, entries=["dairy"])}
    assert questions["contains:dairy"] == (
        "Is dairy (Milk products such as milk, cheese and butter.) an ingredient of this dish?"
    )
    assert questions["contains_derived:dairy"].startswith("Does this dish contain dairy in any form")


def test_an_entry_without_a_description_is_rejected(tmp_path: Path) -> None:
    guide = _guide(tmp_path)
    with pytest.raises(EvalInputError, match="egg"):
        build_questions(guide, None, entries=["egg"])


def test_disputed_topics_constant_lists_the_eight() -> None:
    assert set(DISPUTED_TOPICS) == set(DISPUTED)


def test_topic_question_is_added_for_a_query(tmp_path: Path) -> None:
    from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints

    query = EvalQuery(
        query_id="dev-feasible-01",
        text="vegan rolls",
        kind="feasible",
        split="dev",
        topic_kind="concrete",
        constraints=QueryConstraints(
            topic="rolls",
            search_text="rolls",
            keywords=["rolls"],
            diets=[Diet.VEGAN],
            exclude_ingredients=[],
            require_ingredients=[],
        ),
        candidate_count=100,
        template_id="feasible-none",
        status="active",
    )
    questions = {q.question_id: q.text for q in build_questions(_guide(tmp_path), query)}
    assert questions["topic:dev-feasible-01"] == "Grade how well the recipe fits the request."


def test_the_real_guide_describes_every_entry_of_the_judged_queries(dictionary) -> None:
    from recipes_rag.dictionary import resolve_name
    from recipes_rag.eval.paths import GUIDE_PATH, QUERIES_PATH
    from recipes_rag.eval.queries.files import read_queries_file

    if not (GUIDE_PATH.is_file() and QUERIES_PATH.is_file()):
        pytest.skip("the guide or the query file is not there yet")
    guide = load_guide(GUIDE_PATH)
    _, queries = read_queries_file(QUERIES_PATH)
    needed = {
        entry
        for query in queries
        if query.kind != "contradiction"  # contradictions are refused before search and never judged
        for name in [*query.constraints.require_ingredients, *query.constraints.exclude_ingredients]
        if (entry := resolve_name(name, dictionary)) is not None
    }
    assert needed
    assert not needed - set(guide.groups), sorted(needed - set(guide.groups))
