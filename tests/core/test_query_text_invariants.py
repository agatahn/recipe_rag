"""Invariants of stripping and keyword sanitizing (T028)."""

from __future__ import annotations

import re

from hypothesis import given, settings
from hypothesis import strategies as st

from recipes_rag.core.query_text import DIET_NAMES, UNIT, sanitize_keywords, strip_terms
from recipes_rag.dictionary import Dictionary, load_dictionary, match_line

DICTIONARY = load_dictionary()
EXCLUDABLE = sorted(e for e, info in DICTIONARY.entries.items() if len(e.split()) <= 3)[:400]
WORDS = ["curry", "soup", "spicy", "with", "without", "no", "and", "or", "quick", "vegan", "gluten", "free"]

text_parts = st.lists(
    st.sampled_from([*WORDS, *EXCLUDABLE[:80], "peanuts", "almond milk"]), min_size=0, max_size=9
).map(" ".join)
excluded_sets = st.frozensets(st.sampled_from(EXCLUDABLE), max_size=3)


@settings(max_examples=150, deadline=None)
@given(text=text_parts, excluded=excluded_sets)
def test_nothing_excluded_or_diet_named_survives(text: str, excluded: frozenset[str]) -> None:
    stripped, _ = strip_terms(text, excluded, DICTIONARY)
    entries = {m.entry for m in match_line(stripped, DICTIONARY).matches}
    for entry in entries:
        info = DICTIONARY.entries[entry]
        assert not ({entry} | info.ancestors | info.base_terms) & excluded
    words = [w.lower() for w in UNIT.findall(stripped)]
    joined = " ".join(words)
    for forms in DIET_NAMES.values():
        for form in forms:
            assert not re.search(rf"\b{re.escape(form.replace('-', ' '))}\b", joined)


@settings(max_examples=150, deadline=None)
@given(text=text_parts, excluded=excluded_sets)
def test_stripping_is_idempotent(text: str, excluded: frozenset[str]) -> None:
    once, _ = strip_terms(text, excluded, DICTIONARY)
    twice, removed = strip_terms(once, excluded, DICTIONARY)
    assert twice == once
    assert removed == ()


keyword_items = st.lists(st.text(max_size=18), max_size=10)


@given(keywords=keyword_items)
def test_sanitized_keywords_are_quoted_or_joined(keywords: list[str]) -> None:
    query = sanitize_keywords(keywords)
    if not query:
        return
    items = query.split(" OR ")
    assert all(len(i) >= 3 and i[0] == '"' and i[-1] == '"' for i in items)
    inner = [i[1:-1] for i in items]
    assert all('"' not in x and not x.startswith("-") and x == x.strip() and x for x in inner)
    assert len(set(inner)) == len(inner)


def test_no_keywords_give_an_empty_query() -> None:
    assert sanitize_keywords([]) == ""
    assert sanitize_keywords(["", "  ", '""']) == ""
    assert sanitize_keywords(["-air fryer", 'Air  "Fryer"', "wings"]) == '"air fryer" OR "wings"'


def test_dictionary_fixture_matches_module_level_load(dictionary: Dictionary) -> None:
    assert dictionary.entries.keys() == DICTIONARY.entries.keys()
