"""Story 1 acceptance scenarios against the packaged dictionary."""

from __future__ import annotations

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.dictionary.model import ALL_DIETS
from recipes_rag.dictionary.tagging import tag_recipe


def tags(lines: list[str], dictionary: Dictionary):
    return tag_recipe(1, lines, dictionary)


def test_eggplant_is_not_egg_and_the_recipe_is_fully_compliant(packaged_dictionary: Dictionary) -> None:
    result = tags(["2 eggplants, diced", "1 tbsp olive oil"], packaged_dictionary)
    assert "eggplant" in result.ingredient_terms
    assert "egg" not in result.all_terms
    assert result.diets == ALL_DIETS


def test_almond_milk_is_nuts_but_not_dairy(packaged_dictionary: Dictionary) -> None:
    result = tags(["1 cup almond milk"], packaged_dictionary)
    assert Diet.NUT_FREE not in result.diets
    assert Diet.DAIRY_FREE in result.diets


def test_soy_sauce_is_gluten(packaged_dictionary: Dictionary) -> None:
    assert Diet.GLUTEN_FREE not in tags(["2 tbsp soy sauce"], packaged_dictionary).diets


def test_gluten_free_flour_keeps_the_tag(packaged_dictionary: Dictionary) -> None:
    assert Diet.GLUTEN_FREE in tags(["2 cups gluten-free flour"], packaged_dictionary).diets


def test_vegan_implies_vegetarian_and_dairy_free(packaged_dictionary: Dictionary) -> None:
    result = tags(["1 cup rice", "2 tbsp olive oil", "1 onion"], packaged_dictionary)
    assert {Diet.VEGAN, Diet.VEGETARIAN, Diet.DAIRY_FREE} <= result.diets


def test_walnut_brings_every_group_above_it(packaged_dictionary: Dictionary) -> None:
    result = tags(["1/2 cup chopped walnuts"], packaged_dictionary)
    assert {"walnut", "tree nuts", "nuts"} <= result.ingredient_terms


def test_onion_powder_is_not_onion_for_requirements(packaged_dictionary: Dictionary) -> None:
    result = tags(["1 tsp onion powder"], packaged_dictionary)
    assert "onion powder" in result.ingredient_terms
    assert "onion" not in result.ingredient_terms
    assert {"onion powder", "onion"} <= result.all_terms


def test_chicken_broth_breaks_vegetarian_and_adds_chicken_to_all_terms_only(
    packaged_dictionary: Dictionary,
) -> None:
    result = tags(["4 cups chicken broth"], packaged_dictionary)
    assert Diet.VEGETARIAN not in result.diets
    assert Diet.VEGAN not in result.diets
    assert "chicken" not in result.ingredient_terms
    assert {"chicken", "poultry", "meat"} <= result.all_terms


def test_alternatives_keep_a_tag_when_one_option_complies(packaged_dictionary: Dictionary) -> None:
    result = tags(["1 cup milk or almond milk"], packaged_dictionary)
    assert {Diet.DAIRY_FREE, Diet.NUT_FREE} <= result.diets
    assert {"milk", "almond milk"} <= result.ingredient_terms


def test_butter_or_margarine_is_not_dairy_free(packaged_dictionary: Dictionary) -> None:
    assert Diet.DAIRY_FREE not in tags(["1/2 cup butter or margarine"], packaged_dictionary).diets


def test_all_terms_contains_ingredient_terms(packaged_dictionary: Dictionary) -> None:
    result = tags(["1 tsp onion powder", "2 cups flour"], packaged_dictionary)
    assert result.ingredient_terms <= result.all_terms


def test_recipe_without_recognised_lines_gets_no_diet(packaged_dictionary: Dictionary) -> None:
    result = tags(["1 dragon fruit"], packaged_dictionary)
    assert result.ingredient_terms == frozenset()
    assert result.diets == frozenset()


def test_a_recipe_whose_only_line_is_a_header_is_unknown(packaged_dictionary: Dictionary) -> None:
    assert tags(["Topping"], packaged_dictionary).diets == frozenset()


def test_headers_are_ignored(packaged_dictionary: Dictionary) -> None:
    result = tags(["Frosting:", "For the sauce", "1 cup sugar"], packaged_dictionary)
    assert result.ingredient_terms == {"sugar"}
    assert result.diets == ALL_DIETS


def test_recipe_id_is_kept(packaged_dictionary: Dictionary) -> None:
    assert tag_recipe(42, ["1 egg"], packaged_dictionary).recipe_id == 42
