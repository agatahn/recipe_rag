"""Shared fixtures: a small hand-written dictionary and the packaged one."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from recipes_rag.dictionary import Dictionary, load_dictionary

SMALL_TOML = """
schema_version = 1

[entries.dairy]
group = true
violates = ["dairy_free", "vegan"]

[entries.cheese]
group = true
parents = ["dairy"]

[entries.cheddar]
parents = ["cheese"]
synonyms = ["cheddar cheese"]

[entries.milk]
parents = ["dairy"]

[entries.butter]
parents = ["dairy"]

[entries.nuts]
group = true
violates = ["nut_free"]

[entries."tree nuts"]
group = true
parents = ["nuts"]

[entries.almond]
parents = ["tree nuts"]

[entries."almond milk"]
parents = ["almond"]

[entries.peanut]
parents = ["nuts"]

[entries."peanut butter"]
parents = ["peanut"]

[entries.meat]
group = true
violates = ["vegetarian", "vegan"]

[entries.chicken]
parents = ["meat"]

[entries."chicken broth"]
derived_from = "chicken"
synonyms = ["chicken stock"]

[entries.gluten]
group = true
violates = ["gluten_free"]

[entries.flour]
parents = ["gluten"]
synonyms = ["all purpose flour"]

[entries.egg]
violates = ["vegan"]

[entries.eggplant]
synonyms = ["aubergine"]

[entries.onion]

[entries."onion powder"]
derived_from = "onion"

[entries.margarine]
violates = ["dairy_free", "vegan"]

[entries.leaf]
irregular_plurals = ["leaves"]

[qualifiers]
gluten_free = ["gluten_free"]
dairy_free = ["dairy_free"]
vegan = ["vegan", "vegetarian", "dairy_free"]

[directions]
role_cues = ["serve with", "butter a", "optional"]
verb_tokens = ["cream"]
"""


@pytest.fixture
def small_toml() -> str:
    return SMALL_TOML


@pytest.fixture
def write_dictionary(tmp_path: Path) -> Callable[[str], Path]:
    def write(text: str) -> Path:
        path = tmp_path / "dictionary.toml"
        path.write_text(text, encoding="utf-8")
        return path

    return write


@pytest.fixture
def small_dictionary(write_dictionary: Callable[[str], Path]) -> Dictionary:
    return load_dictionary(write_dictionary(SMALL_TOML))


@pytest.fixture(scope="session")
def packaged_dictionary() -> Dictionary:
    return load_dictionary()
