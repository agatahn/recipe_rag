from __future__ import annotations

import pytest

from recipes_rag.dictionary.normalize import is_header, normalize_line, plural_forms, split_sentences


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1 (8 oz.) pkg. cream cheese", ("cream", "cheese")),
        ("2 Tbsp. Olive Oil, divided", ("olive", "oil", "divided")),
        ("1/2 cup chopped walnuts", ("chopped", "walnuts")),
        ("½ c. sugar", ("sugar",)),
        ("1 1/2 c flour", ("flour",)),
        ("2 cups gluten-free flour", ("gluten_free", "flour")),
        ("Non-dairy creamer", ("non_dairy", "creamer")),
        ("1 cup dairy free milk", ("dairy_free", "milk")),
        ("egg-washed", ("egg", "washed")),
        ("milk/cream", ("milk", "or", "cream")),
        ("l/2kg leg of lamb", ("leg", "of", "lamb")),
        ("w/ cheese", ("w", "cheese")),
        ("1 cup confectioners' sugar", ("confectioners", "sugar")),
        ("1 jalapeño", ("jalapeno",)),
        ("3 large eggs", ("eggs",)),
        ("salt (to taste", ("salt", "to", "taste")),
        ("", ()),
        ("2", ()),
    ],
)
def test_normalize_line(text: str, expected: tuple[str, ...]) -> None:
    assert normalize_line(text) == expected


def test_normalize_can_keep_parentheticals() -> None:
    assert normalize_line("Add nuts (optional).", keep_parentheticals=True) == ("add", "nuts", "optional")
    assert normalize_line("Add nuts (optional).") == ("add", "nuts")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Frosting:", True),
        ("FROSTING FOR THE CAKE:", True),
        ("For the sauce", True),
        ("for the 2 eggs", False),
        ("Salt: 1 tsp", False),
        ("2 eggs", False),
    ],
)
def test_is_header(text: str, expected: bool) -> None:
    assert is_header(text) is expected


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("egg", ("eggs",)),
        ("peach", ("peaches",)),
        ("box", ("boxes",)),
        ("berry", ("berries",)),
        ("key", ("keys",)),
        ("cheddar cheese", ("cheddar cheeses",)),
    ],
)
def test_plural_forms(surface: str, expected: tuple[str, ...]) -> None:
    assert plural_forms(surface) == expected


def test_split_sentences() -> None:
    assert split_sentences("Mix well. Add 1.5 cups sugar! Stir") == [
        "Mix well.",
        "Add 1.5 cups sugar!",
        "Stir",
    ]


def test_split_sentences_keeps_abbreviations_together() -> None:
    assert split_sentences("Add 8 oz. butter. Stir.") == ["Add 8 oz. butter.", "Stir."]


def test_split_sentences_of_empty_text() -> None:
    assert split_sentences("   ") == []
