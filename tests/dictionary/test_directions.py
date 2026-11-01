"""Story 3: ingredient mentions in direction steps, with roles (packaged dictionary)."""

from __future__ import annotations

import pytest

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.dictionary.directions import direction_mentions, recipe_role
from recipes_rag.dictionary.model import DirectionMention, DirectionNote

GF = frozenset({Diet.GLUTEN_FREE})
DF = frozenset({Diet.DAIRY_FREE})
NF = frozenset({Diet.NUT_FREE})


def mentions(steps: list[str], diets: frozenset[Diet], dictionary: Dictionary) -> list[DirectionMention]:
    return direction_mentions(7, steps, diets, dictionary)


def test_serving_suggestion_is_a_variant_with_its_cue(packaged_dictionary: Dictionary) -> None:
    (mention,) = mentions(["Serve with crackers."], GF, packaged_dictionary)
    assert mention == DirectionMention(
        recipe_id=7,
        diet=Diet.GLUTEN_FREE,
        step_index=0,
        line="Serve with crackers.",
        role="serving_or_variant",
        cue="serve with",
    )
    assert DirectionNote.from_mention(mention) == DirectionNote(7, Diet.GLUTEN_FREE, "Serve with crackers.")


def test_missing_ingredient_is_a_main_mention(packaged_dictionary: Dictionary) -> None:
    (mention,) = mentions(["Add 1 stick butter and stir."], DF, packaged_dictionary)
    assert (mention.role, mention.cue) == ("main", None)


def test_cream_as_a_verb_is_not_dairy(packaged_dictionary: Dictionary) -> None:
    assert mentions(["Cream shortening and sugar."], DF, packaged_dictionary) == []


def test_other_matches_after_a_leading_verb_still_count(packaged_dictionary: Dictionary) -> None:
    (mention,) = mentions(["Cream butter and sugar."], DF, packaged_dictionary)
    assert mention.role == "main"


def test_buttering_a_pan_is_pan_preparation(packaged_dictionary: Dictionary) -> None:
    (mention,) = mentions(["Butter a baking dish."], DF, packaged_dictionary)
    assert (mention.role, mention.cue) == ("serving_or_variant", "butter a")


def test_grease_and_flour_is_pan_preparation(packaged_dictionary: Dictionary) -> None:
    (mention,) = mentions(["Grease and flour a 9x13 pan."], GF, packaged_dictionary)
    assert (mention.role, mention.cue) == ("serving_or_variant", "grease and flour")


def test_optional_variant_is_detected(packaged_dictionary: Dictionary) -> None:
    (may_add,) = mentions(["May add slivered almonds."], NF, packaged_dictionary)
    assert (may_add.role, may_add.cue) == ("serving_or_variant", "may add")


def test_cue_inside_a_parenthetical_counts(packaged_dictionary: Dictionary) -> None:
    (mention,) = mentions(["Stir in walnuts (optional)."], NF, packaged_dictionary)
    assert (mention.role, mention.cue) == ("serving_or_variant", "optional")


def test_verbs_and_equipment_are_not_ingredients(packaged_dictionary: Dictionary) -> None:
    step = "Roll dough into balls and place on a cookie sheet."
    assert mentions([step], GF, packaged_dictionary) == []


def test_walnut_sized_is_not_a_nut(packaged_dictionary: Dictionary) -> None:
    assert mentions(["Form walnut-sized balls."], NF, packaged_dictionary) == []


def test_only_diets_the_recipe_carries_are_measured(packaged_dictionary: Dictionary) -> None:
    assert mentions(["Serve with crackers."], frozenset({Diet.VEGAN}), packaged_dictionary) == []
    assert mentions(["Serve with crackers."], frozenset(), packaged_dictionary) == []


def test_alternatives_with_a_compliant_option_do_not_count(packaged_dictionary: Dictionary) -> None:
    both = frozenset({Diet.DAIRY_FREE, Diet.NUT_FREE})
    assert mentions(["Add milk or almond milk."], both, packaged_dictionary) == []


def test_one_mention_per_violated_diet_in_diet_order(packaged_dictionary: Dictionary) -> None:
    diets = frozenset({Diet.VEGAN, Diet.DAIRY_FREE, Diet.VEGETARIAN})
    found = mentions(["Add butter."], diets, packaged_dictionary)
    assert [m.diet for m in found] == [Diet.DAIRY_FREE, Diet.VEGAN]


def test_steps_are_split_into_sentences_and_indexed(packaged_dictionary: Dictionary) -> None:
    steps = ["Mix well.", "Beat until smooth. Serve with crackers."]
    (mention,) = mentions(steps, GF, packaged_dictionary)
    assert mention.step_index == 1
    assert mention.line == "Serve with crackers."


def test_recipe_role(packaged_dictionary: Dictionary) -> None:
    found = mentions(["Butter a dish.", "Stir in butter."], DF, packaged_dictionary)
    assert recipe_role(found) == "main"
    assert recipe_role(found[:1]) == "serving_or_variant"
    assert recipe_role([]) is None


@pytest.mark.parametrize("steps", [[], [""], ["   "], ["1."]])
def test_empty_steps_have_no_mentions(steps: list[str], packaged_dictionary: Dictionary) -> None:
    assert mentions(steps, DF, packaged_dictionary) == []


# The cue label is the normalised tokens, and "can" is a unit word that normalisation drops.
@pytest.mark.parametrize(
    ("step", "diets", "cue"),
    [
        ("Serve in shells with lettuce and cheese.", DF, "serve in"),
        ("Use buttered bread crumbs and toasted almonds on top.", NF, "on top"),
        ("Top each serving with sour cream.", DF, "top each"),
        ("If you have no brandy rye would do.", GF, "if you"),
        ("Can be used as a dressing or pour over chicken.", frozenset({Diet.VEGETARIAN}), "be used"),
        ("You can add peanut butter for a nuttier taste.", NF, "you add"),
        ("I've used lemon and almond and they taste great.", NF, "ive used"),
    ],
)
def test_suggestion_phrases_mark_variants(
    step: str, diets: frozenset[Diet], cue: str, packaged_dictionary: Dictionary
) -> None:
    mention = mentions([step], diets, packaged_dictionary)[0]
    assert (mention.role, mention.cue) == ("serving_or_variant", cue)
