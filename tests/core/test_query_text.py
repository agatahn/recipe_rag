"""Phrase mapping, stripping and ranking inputs (T026, T027)."""

from __future__ import annotations

import pytest

from recipes_rag.core.contradictions import find_conflicts
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.query_text import (
    DIET_NAMES,
    hard_constraints,
    map_phrases,
    ranking_inputs,
    strip_terms,
)
from recipes_rag.core.topics import load_topics
from recipes_rag.dictionary import Dictionary, Diet


@pytest.mark.parametrize(
    ("phrase", "entries"),
    [
        ("peanuts", {"peanut"}),
        ("any nuts", {"nuts"}),
        ("unsweetened almond milk", {"almond milk"}),
        ("nuts and sesame seeds", {"nuts", "sesame seed"}),
        ("gluten-free flour", {"flour"}),
    ],
)
def test_phrases_map_to_dictionary_entries(dictionary: Dictionary, phrase: str, entries: set[str]) -> None:
    mapping = map_phrases([phrase], dictionary)
    assert entries <= mapping.entries
    assert mapping.unmapped == ()


def test_unknown_and_alternative_phrases_are_unmapped(dictionary: Dictionary) -> None:
    mapping = map_phrases(["gochujang", "peanuts or walnuts"], dictionary)
    assert mapping.entries == frozenset()
    assert mapping.unmapped == ("gochujang", "peanuts or walnuts")


def test_required_gluten_free_flour_conflicts_with_the_diet(dictionary: Dictionary) -> None:
    parsed = ParsedQuery(
        search_text="bread", diets=[Diet.GLUTEN_FREE], require_ingredients=["gluten-free flour"]
    )
    constraints, _ = hard_constraints(parsed, dictionary)
    assert [c.kind for c in find_conflicts(constraints, dictionary)] == ["diet_requirement"]


def excluded_of(dictionary: Dictionary, *phrases: str) -> frozenset[str]:
    return map_phrases(list(phrases), dictionary).entries


def test_an_excluded_entry_is_removed_with_its_negator(dictionary: Dictionary) -> None:
    text, removed = strip_terms("curry without peanuts", excluded_of(dictionary, "peanuts"), dictionary)
    assert text == "curry"
    assert removed == ("peanuts",)


def test_a_group_member_and_a_derived_product_are_removed(dictionary: Dictionary) -> None:
    excluded = excluded_of(dictionary, "nuts")
    text, removed = strip_terms("almond milk pudding with walnuts and peanut butter", excluded, dictionary)
    for word in ("almond", "walnut", "peanut"):
        assert word not in text
    assert len(removed) >= 3


@pytest.mark.parametrize(
    "phrase",
    [form for forms in DIET_NAMES.values() for form in forms],
)
def test_every_diet_name_is_removed(dictionary: Dictionary, phrase: str) -> None:
    text, removed = strip_terms(f"noodle soup {phrase}", frozenset(), dictionary)
    assert text == "noodle soup"
    assert removed


def test_text_without_constraints_is_unchanged(dictionary: Dictionary) -> None:
    text, removed = strip_terms("  quick spicy noodle dish ", frozenset(), dictionary)
    assert (text, removed) == ("quick spicy noodle dish", ())


def test_a_dangling_connector_is_dropped(dictionary: Dictionary) -> None:
    text, _ = strip_terms("curry with peanuts and walnuts", excluded_of(dictionary, "nuts"), dictionary)
    assert text == "curry"


@pytest.fixture(scope="module")
def topics():
    return {t.name: t for t in load_topics()}


def test_ranking_inputs_strip_both_fields(dictionary: Dictionary, topics) -> None:
    parsed = ParsedQuery(
        topic="noodles",
        search_text="vegan noodle dish without peanuts",
        keywords=["noodles", "peanuts", "vegan"],
        diets=[Diet.VEGAN],
        exclude_ingredients=["peanuts"],
    )
    result = ranking_inputs(parsed, excluded_of(dictionary, "peanuts"), dictionary, topics=topics)
    assert result.search_text == "noodle dish"
    assert result.keywords == ("noodles",)
    assert {"vegan", "peanuts"} <= set(result.removed)


def test_an_empty_search_text_falls_back_to_the_topic_phrase(dictionary: Dictionary, topics) -> None:
    parsed = ParsedQuery(topic="soup", search_text="vegan", diets=[Diet.VEGAN])
    result = ranking_inputs(parsed, frozenset(), dictionary, query="vegan soup", topics=topics)
    assert result.search_text == topics["soup"].search_phrase


def test_without_a_topic_the_stripped_raw_query_is_used(dictionary: Dictionary, topics) -> None:
    parsed = ParsedQuery(search_text="no peanuts", exclude_ingredients=["peanuts"])
    result = ranking_inputs(
        parsed, excluded_of(dictionary, "peanuts"), dictionary, query="vegan stew no peanuts", topics=topics
    )
    assert result.search_text == "stew"
