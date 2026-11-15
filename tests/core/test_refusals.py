"""Refusal texts (T031): templated, built from the conflicts or the constraints, no model call."""

from __future__ import annotations

from recipes_rag.core.answer import refusal_text
from recipes_rag.core.contradictions import Constraints, find_conflicts
from recipes_rag.dictionary import Dictionary, Diet


def test_a_contradiction_names_every_conflict(dictionary: Dictionary) -> None:
    constraints = Constraints(
        diets=frozenset({Diet.VEGAN}), require=frozenset({"egg", "chicken"}), exclude=frozenset({"egg"})
    )
    conflicts = find_conflicts(constraints, dictionary)
    text = refusal_text(conflicts, constraints)
    for conflict in conflicts:
        assert conflict.explanation in text
    assert "vegan excludes egg" in text
    assert "contradict" in text


def test_an_empty_filter_names_diets_and_ingredients() -> None:
    constraints = Constraints(
        diets=frozenset({Diet.GLUTEN_FREE, Diet.VEGAN}),
        require=frozenset({"tofu"}),
        exclude=frozenset({"peanut"}),
    )
    text = refusal_text([], constraints)
    assert "gluten free" in text
    assert "vegan" in text
    assert "with tofu" in text
    assert "without peanut" in text
    assert "No recipe" in text


def test_no_constraints_still_gives_a_sentence() -> None:
    assert refusal_text(None, None).startswith("No recipe")
