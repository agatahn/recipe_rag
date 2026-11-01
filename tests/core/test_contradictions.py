"""Story 2: contradiction detection is pure, offline and fast."""

from __future__ import annotations

import time

from recipes_rag.core import Conflict, Constraints, find_conflicts
from recipes_rag.dictionary import Dictionary, Diet


def constraints(
    diets: set[Diet] | None = None, exclude: set[str] | None = None, require: set[str] | None = None
) -> Constraints:
    return Constraints(
        diets=frozenset(diets or ()), exclude=frozenset(exclude or ()), require=frozenset(require or ())
    )


def explanations(found: list[Conflict]) -> list[str]:
    return [c.explanation for c in found]


def test_vegan_conflicts_with_a_required_egg(dictionary: Dictionary) -> None:
    (conflict,) = find_conflicts(constraints({Diet.VEGAN}, require={"egg"}), dictionary)
    assert conflict == Conflict(
        kind="diet_requirement",
        ingredient="egg",
        diet=Diet.VEGAN,
        excluded=None,
        explanation="vegan excludes egg",
    )


def test_gluten_free_conflicts_with_required_flour(dictionary: Dictionary) -> None:
    found = find_conflicts(constraints({Diet.GLUTEN_FREE}, require={"flour"}), dictionary)
    assert explanations(found) == ["gluten_free excludes flour"]


def test_same_ingredient_required_and_excluded(dictionary: Dictionary) -> None:
    (conflict,) = find_conflicts(constraints(exclude={"onion"}, require={"onion"}), dictionary)
    assert conflict.kind == "require_exclude"
    assert conflict.ingredient == "onion"
    assert conflict.excluded == "onion"
    assert conflict.diet is None
    assert conflict.explanation == "onion is both required and excluded"


def test_diet_pairs_never_conflict(dictionary: Dictionary) -> None:
    diets = {Diet.VEGAN, Diet.NUT_FREE, Diet.GLUTEN_FREE}
    assert find_conflicts(constraints(diets), dictionary) == []


def test_unknown_ingredients_are_soft_constraints(dictionary: Dictionary) -> None:
    assert find_conflicts(constraints({Diet.VEGAN}, require={"dragon fruit"}), dictionary) == []
    assert find_conflicts(constraints(exclude={"dragon fruit"}, require={"dragon fruit"}), dictionary) == []


def test_synonyms_resolve_to_the_canonical_entry(dictionary: Dictionary) -> None:
    (conflict,) = find_conflicts(constraints({Diet.VEGAN}, require={"eggs"}), dictionary)
    assert conflict.ingredient == "egg"
    assert find_conflicts(constraints(exclude={"Onions"}, require={"onion"}), dictionary)


def test_required_member_of_an_excluded_group_conflicts(dictionary: Dictionary) -> None:
    found = find_conflicts(constraints(exclude={"nuts"}, require={"almond"}), dictionary)
    assert explanations(found) == ["almond is required but nuts is excluded"]
    assert found[0].excluded == "nuts"


def test_required_group_with_an_excluded_member_is_fine(dictionary: Dictionary) -> None:
    assert find_conflicts(constraints(exclude={"almond"}, require={"nuts"}), dictionary) == []


def test_required_derived_product_conflicts_with_its_excluded_base(dictionary: Dictionary) -> None:
    found = find_conflicts(constraints(exclude={"onion"}, require={"onion powder"}), dictionary)
    assert explanations(found) == ["onion powder is required but onion is excluded"]


def test_derived_product_conflicts_with_an_excluded_group_of_its_base(dictionary: Dictionary) -> None:
    found = find_conflicts(constraints(exclude={"poultry"}, require={"chicken broth"}), dictionary)
    assert explanations(found) == ["chicken broth is required but poultry is excluded"]


def test_base_is_not_a_conflict_when_only_the_derived_product_is_excluded(dictionary: Dictionary) -> None:
    assert find_conflicts(constraints(exclude={"onion powder"}, require={"onion"}), dictionary) == []


def test_required_group_that_violates_a_diet_conflicts(dictionary: Dictionary) -> None:
    found = find_conflicts(constraints({Diet.VEGAN}, require={"dairy"}), dictionary)
    assert explanations(found) == ["vegan excludes dairy"]


def test_neutral_look_alikes_do_not_conflict(dictionary: Dictionary) -> None:
    diets = {Diet.VEGAN, Diet.NUT_FREE, Diet.DAIRY_FREE}
    require = {"eggplant", "coconut milk", "cream of tartar", "butternut squash"}
    assert find_conflicts(constraints(diets, require=require), dictionary) == []


def test_only_requested_diets_are_checked(dictionary: Dictionary) -> None:
    found = find_conflicts(constraints({Diet.VEGAN, Diet.GLUTEN_FREE}, require={"flour"}), dictionary)
    assert explanations(found) == ["gluten_free excludes flour"]


def test_conflicts_are_ordered_deterministically(dictionary: Dictionary) -> None:
    found = find_conflicts(
        constraints({Diet.VEGAN, Diet.DAIRY_FREE}, exclude={"cheese"}, require={"egg", "cheddar"}), dictionary
    )
    assert explanations(found) == [
        "dairy_free excludes cheddar",
        "vegan excludes cheddar",
        "vegan excludes egg",
        "cheddar is required but cheese is excluded",
    ]
    assert found == find_conflicts(
        constraints({Diet.DAIRY_FREE, Diet.VEGAN}, exclude={"cheese"}, require={"cheddar", "egg"}), dictionary
    )


def test_empty_constraints_have_no_conflicts(dictionary: Dictionary) -> None:
    assert find_conflicts(Constraints(), dictionary) == []


def test_each_call_takes_under_ten_milliseconds(dictionary: Dictionary) -> None:
    case = constraints(
        {Diet.VEGAN, Diet.GLUTEN_FREE}, exclude={"nuts", "onion"}, require={"egg", "flour", "almond"}
    )
    started = time.perf_counter()
    for _ in range(1000):
        find_conflicts(case, dictionary)
    assert (time.perf_counter() - started) / 1000 < 0.010
