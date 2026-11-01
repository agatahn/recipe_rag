from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from recipes_rag.dictionary import Dictionary, Diet, load_dictionary
from recipes_rag.errors import DictionaryError, RecipesRagError

Writer = Callable[[str], Path]


def test_dictionary_error_is_a_project_error() -> None:
    assert issubclass(DictionaryError, RecipesRagError)


def test_packaged_dictionary_loads(packaged_dictionary: Dictionary) -> None:
    assert packaged_dictionary.entries


def test_ancestors_are_the_transitive_closure(small_dictionary: Dictionary) -> None:
    assert small_dictionary.entries["almond"].ancestors == {"tree nuts", "nuts"}
    assert small_dictionary.entries["almond milk"].ancestors == {"almond", "tree nuts", "nuts"}
    assert small_dictionary.entries["onion"].ancestors == frozenset()


def test_effective_violations_inherit_from_ancestors_and_base(small_dictionary: Dictionary) -> None:
    entries = small_dictionary.entries
    assert entries["cheddar"].effective_violations == {Diet.DAIRY_FREE, Diet.VEGAN}
    assert entries["almond milk"].effective_violations == {Diet.NUT_FREE}
    assert entries["chicken broth"].effective_violations == {Diet.VEGETARIAN, Diet.VEGAN}
    assert entries["onion powder"].effective_violations == frozenset()


def test_effective_violations_never_shrink_below_an_ancestor(small_dictionary: Dictionary) -> None:
    for entry in small_dictionary.entries.values():
        for ancestor in entry.ancestors:
            assert small_dictionary.entries[ancestor].effective_violations <= entry.effective_violations


def test_base_terms_cover_base_and_its_groups(small_dictionary: Dictionary) -> None:
    assert small_dictionary.entries["chicken broth"].base_terms == {"chicken", "meat"}
    assert small_dictionary.entries["onion powder"].base_terms == {"onion"}
    assert small_dictionary.entries["onion"].base_terms == frozenset()


def test_surface_index_covers_names_synonyms_plurals_and_irregulars(small_dictionary: Dictionary) -> None:
    index = small_dictionary.surface_index
    assert index[("egg",)] == "egg"
    assert index[("eggs",)] == "egg"
    assert index[("aubergines",)] == "eggplant"
    assert index[("cheddar", "cheeses")] == "cheddar"
    assert index[("all", "purpose", "flour")] == "flour"
    assert index[("leaves",)] == "leaf"


def test_trie_is_built_and_ignored_by_equality(write_dictionary: Writer, small_toml: str) -> None:
    first = load_dictionary(write_dictionary(small_toml))
    second = load_dictionary(write_dictionary(small_toml))
    assert first.trie is not second.trie
    assert first == second


def test_qualifiers_and_directions_are_loaded(small_dictionary: Dictionary) -> None:
    assert small_dictionary.qualifiers["vegan"].neutralises == {
        Diet.VEGAN,
        Diet.VEGETARIAN,
        Diet.DAIRY_FREE,
    }
    assert ("serve", "with") in small_dictionary.role_cues
    assert small_dictionary.verb_tokens == {"cream"}


def test_generated_plural_yields_to_an_explicit_form_of_another_entry(
    write_dictionary: Writer, small_toml: str
) -> None:
    text = small_toml.replace("[qualifiers]", '[entries.eggs]\nviolates = ["vegan"]\n\n[qualifiers]')
    dictionary = load_dictionary(write_dictionary(text))
    assert dictionary.surface_index[("eggs",)] == "eggs"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('parents = ["cheese"]', 'parents = ["nonexistent"]', "cheddar"),
        ('derived_from = "onion"', 'derived_from = "nonexistent"', "onion powder"),
        ('derived_from = "onion"', 'derived_from = "onion powder"', "onion powder"),
        (
            '[entries.cheese]\ngroup = true\nparents = ["dairy"]',
            '[entries.cheese]\ngroup = true\nparents = ["cheddar"]',
            "cycle",
        ),
        ('synonyms = ["aubergine"]', 'synonyms = ["egg"]', "egg"),
        (
            'violates = ["vegan"]\n\n[entries.eggplant]',
            'violates = ["pescatarian"]\n\n[entries.eggplant]',
            "egg",
        ),
        ('vegan = ["vegan", "vegetarian", "dairy_free"]', "vegan = []", "vegan"),
        ('vegan = ["vegan", "vegetarian", "dairy_free"]', 'vegan = ["keto"]', "keto"),
        ('synonyms = ["aubergine"]', 'synonyms = ["aubergine"]\ncolour = "purple"', "colour"),
        ('synonyms = ["aubergine"]', 'synonyms = ["salt or pepper"]', "eggplant"),
        (
            'violates = ["vegan"]\n\n[entries.eggplant]',
            'violates = ["vegetarian"]\n\n[entries.eggplant]',
            "stricter",
        ),
        ("schema_version = 1", "schema_version = 2", "schema_version"),
        ('verb_tokens = ["cream"]', "verb_tokens = []", "verb_tokens"),
        ('role_cues = ["serve with", "butter a", "optional"]', 'role_cues = "serve with"', "role_cues"),
    ],
)
def test_invalid_dictionaries_raise_with_context(
    write_dictionary: Writer, small_toml: str, old: str, new: str, message: str
) -> None:
    assert old in small_toml
    with pytest.raises(DictionaryError, match=message):
        load_dictionary(write_dictionary(small_toml.replace(old, new)))


def test_missing_directions_table_is_rejected(write_dictionary: Writer, small_toml: str) -> None:
    text = small_toml.split("[directions]")[0]
    with pytest.raises(DictionaryError, match="directions"):
        load_dictionary(write_dictionary(text))


def test_empty_entry_name_is_rejected(write_dictionary: Writer, small_toml: str) -> None:
    text = small_toml.replace("[qualifiers]", '[entries.""]\n\n[qualifiers]')
    with pytest.raises(DictionaryError, match="name"):
        load_dictionary(write_dictionary(text))


def test_two_entries_claiming_one_surface_form_are_rejected(
    write_dictionary: Writer, small_toml: str
) -> None:
    text = small_toml.replace("[qualifiers]", '[entries.ei]\nsynonyms = ["egg"]\n\n[qualifiers]')
    with pytest.raises(DictionaryError, match="egg"):
        load_dictionary(write_dictionary(text))


def test_invalid_toml_syntax_is_a_dictionary_error(write_dictionary: Writer) -> None:
    with pytest.raises(DictionaryError):
        load_dictionary(write_dictionary("this is = = not toml"))


def test_missing_file_is_a_dictionary_error(tmp_path: Path) -> None:
    with pytest.raises(DictionaryError):
        load_dictionary(tmp_path / "missing.toml")
