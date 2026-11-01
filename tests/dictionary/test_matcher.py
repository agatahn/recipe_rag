"""Matcher mechanics against the small dictionary; the edge-case table lives in test_edge_cases.py."""

from __future__ import annotations

from recipes_rag.dictionary import Dictionary, Diet, match_line, resolve_name


def entries(line: str, dictionary: Dictionary) -> list[str]:
    return [m.entry for m in match_line(line, dictionary).matches]


def test_longest_match_beats_a_shorter_one(small_dictionary: Dictionary) -> None:
    assert entries("1 cup almond milk", small_dictionary) == ["almond milk"]
    assert entries("2 tbsp peanut butter", small_dictionary) == ["peanut butter"]
    assert entries("2 tbsp butter", small_dictionary) == ["butter"]


def test_matching_restarts_after_a_span(small_dictionary: Dictionary) -> None:
    assert entries("milk and cheddar cheese", small_dictionary) == ["milk", "cheddar"]


def test_token_boundaries_prevent_partial_matches(small_dictionary: Dictionary) -> None:
    assert entries("2 eggplants, diced", small_dictionary) == ["eggplant"]


def test_match_carries_token_offsets_and_violations(small_dictionary: Dictionary) -> None:
    result = match_line("1 cup almond milk", small_dictionary)
    assert result.tokens == ("almond", "milk")
    (match,) = result.matches
    assert (match.start, match.end, match.segment) == (0, 2, 0)
    assert match.violations == {Diet.NUT_FREE}
    assert result.violations == {Diet.NUT_FREE}


def test_residual_tokens_are_those_outside_every_match(small_dictionary: Dictionary) -> None:
    result = match_line("2 cups chopped almond milk", small_dictionary)
    assert result.residual_tokens() == ("chopped",)


def test_qualifier_neutralises_the_next_match(small_dictionary: Dictionary) -> None:
    assert match_line("2 cups gluten-free all purpose flour", small_dictionary).violations == frozenset()
    assert match_line("1 cup gluten free sifted flour", small_dictionary).violations == frozenset()


def test_qualifier_applies_to_one_match_only(small_dictionary: Dictionary) -> None:
    result = match_line("gluten-free flour with flour", small_dictionary)
    assert [m.violations for m in result.matches] == [frozenset(), {Diet.GLUTEN_FREE}]
    assert result.violations == {Diet.GLUTEN_FREE}


def test_qualifier_neutralises_only_its_own_diet(small_dictionary: Dictionary) -> None:
    assert match_line("dairy-free cheddar cheese", small_dictionary).violations == {Diet.VEGAN}
    assert match_line("vegan butter", small_dictionary).violations == frozenset()


def test_qualifier_does_not_cross_an_alternative(small_dictionary: Dictionary) -> None:
    result = match_line("gluten-free or flour", small_dictionary)
    assert result.violations == {Diet.GLUTEN_FREE}


def test_alternatives_violate_only_if_every_alternative_does(small_dictionary: Dictionary) -> None:
    assert match_line("1 cup milk or almond milk", small_dictionary).violations == frozenset()
    assert match_line("1/2 cup butter or margarine", small_dictionary).violations == {
        Diet.DAIRY_FREE,
        Diet.VEGAN,
    }


def test_segments_without_a_recognised_entry_are_ignored(small_dictionary: Dictionary) -> None:
    result = match_line("milk or more to taste", small_dictionary)
    assert result.violations == {Diet.DAIRY_FREE, Diet.VEGAN}
    assert [m.segment for m in result.matches] == [0]


def test_all_alternatives_are_matched(small_dictionary: Dictionary) -> None:
    result = match_line("milk or almond milk", small_dictionary)
    assert [(m.entry, m.segment) for m in result.matches] == [("milk", 0), ("almond milk", 1)]


def test_header_has_no_matches(small_dictionary: Dictionary) -> None:
    result = match_line("Frosting:", small_dictionary)
    assert result.is_header
    assert result.matches == ()
    assert result.violations == frozenset()


def test_line_without_tokens_counts_as_non_ingredient(small_dictionary: Dictionary) -> None:
    assert match_line("1 cup", small_dictionary).is_header


def test_unrecognised_line_has_no_violations(small_dictionary: Dictionary) -> None:
    result = match_line("1 dragon fruit", small_dictionary)
    assert not result.is_header
    assert result.matches == ()
    assert result.violations == frozenset()


def test_resolve_name(small_dictionary: Dictionary) -> None:
    assert resolve_name("Eggs", small_dictionary) == "egg"
    assert resolve_name("EGGPLANTS", small_dictionary) == "eggplant"
    assert resolve_name("cheddar cheese", small_dictionary) == "cheddar"
    assert resolve_name("dragon fruit", small_dictionary) is None
    assert resolve_name("", small_dictionary) is None
