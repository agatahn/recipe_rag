"""Property tests for the tagging invariants (spec 001, research R10)."""

from __future__ import annotations

from hypothesis import assume, given
from hypothesis import strategies as st

from recipes_rag.dictionary import Diet, load_dictionary
from recipes_rag.dictionary.normalize import normalize_line
from recipes_rag.dictionary.tagging import tag_recipe

DICTIONARY = load_dictionary()
SURFACES = [" ".join(tokens) for tokens in DICTIONARY.surface_index]
FILLER = [
    "or",
    "and",
    "chopped",
    "gluten-free",
    "dairy-free",
    "vegan",
    "2",
    "1/2 cup",
    "dragon",
    "fruit",
    "/",
]

lines = st.lists(st.sampled_from([*SURFACES, *FILLER]), min_size=1, max_size=6).map(" ".join)
recipes = st.lists(lines, max_size=8)


@given(recipes)
def test_ingredient_terms_are_a_subset_of_all_terms(recipe: list[str]) -> None:
    tags = tag_recipe(1, recipe, DICTIONARY)
    assert tags.ingredient_terms <= tags.all_terms


@given(recipes)
def test_vegan_implies_vegetarian_and_dairy_free(recipe: list[str]) -> None:
    diets = tag_recipe(1, recipe, DICTIONARY).diets
    if Diet.VEGAN in diets:
        assert {Diet.VEGETARIAN, Diet.DAIRY_FREE} <= diets


@given(recipes, lines)
def test_adding_a_line_never_adds_a_diet(recipe: list[str], extra: str) -> None:
    before = tag_recipe(1, recipe, DICTIONARY)
    assume(before.ingredient_terms)  # a recipe with nothing recognised has no diets yet
    after = tag_recipe(1, [*recipe, extra], DICTIONARY).diets
    assert after <= before.diets


@given(recipes)
def test_a_recipe_has_diets_only_when_something_was_recognised(recipe: list[str]) -> None:
    tags = tag_recipe(1, recipe, DICTIONARY)
    if not tags.ingredient_terms:
        assert tags.diets == frozenset()


@given(recipes)
def test_tagging_is_deterministic(recipe: list[str]) -> None:
    assert tag_recipe(1, recipe, DICTIONARY) == tag_recipe(1, list(recipe), DICTIONARY)


@given(recipes)
def test_every_matched_ancestor_is_in_the_terms(recipe: list[str]) -> None:
    tags = tag_recipe(1, recipe, DICTIONARY)
    for term in tags.ingredient_terms:
        assert DICTIONARY.entries[term].ancestors <= tags.ingredient_terms


def test_packaged_dictionary_has_no_surface_collisions() -> None:
    names = set(DICTIONARY.surface_index.values())
    assert names <= set(DICTIONARY.entries)
    for entry in DICTIONARY.entries.values():
        assert DICTIONARY.surface_index[normalize_line(entry.name)] == entry.name


def test_effective_violations_never_shrink_below_an_ancestor() -> None:
    for entry in DICTIONARY.entries.values():
        for ancestor in entry.ancestors:
            assert DICTIONARY.entries[ancestor].effective_violations <= entry.effective_violations
