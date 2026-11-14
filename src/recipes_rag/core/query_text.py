"""Query-side text handling for V1: phrase mapping, stripping of ranking inputs, keyword sanitizing.

Pure code over the dictionary (constitution II, III): no model call and no database. The ranking
channels receive the query without hard constraints, so excluded ingredients and diet names that the
parser let through are removed here, deterministically (DP-006, R3).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from recipes_rag.core.contradictions import Constraints
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.topics import Topic
from recipes_rag.dictionary import Dictionary, Diet, match_line
from recipes_rag.dictionary.normalize import normalize_line

log = logging.getLogger(__name__)

# Surface forms of the diets in a query; the dictionary holds tag rules, not query wording (R3).
DIET_NAMES: Mapping[Diet, tuple[str, ...]] = {
    Diet.VEGAN: ("vegan",),
    Diet.VEGETARIAN: ("vegetarian",),
    Diet.GLUTEN_FREE: ("gluten free", "gluten-free", "without gluten", "no gluten"),
    Diet.DAIRY_FREE: ("dairy free", "dairy-free", "without dairy", "no dairy"),
    Diet.NUT_FREE: ("nut free", "nut-free", "without nuts", "no nuts", "without nut", "no nut"),
}

UNIT = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
MAX_PHRASE_UNITS = 5
NEGATORS = frozenset({"without", "no", "not", "excluding", "except", "minus", "hold", "avoid"})
CONNECTORS = frozenset({"and", "or", "with", "but", "plus", "also", "nor"})
_DIET_UNIT_FORMS = tuple(
    sorted(
        {tuple(form.replace("-", " ").split()) for forms in DIET_NAMES.values() for form in forms},
        key=len,
        reverse=True,
    )
)
_QUOTE_OR_DASH = re.compile(r'["“”]')


@dataclass(frozen=True)
class PhraseMapping:
    entries: frozenset[str]  # canonical dictionary entries from all matches
    unmapped: tuple[str, ...]  # phrases with no match: kept as soft signals (FR-013a)


@dataclass(frozen=True)
class RankingInputs:
    search_text: str
    keywords: tuple[str, ...]
    removed: tuple[str, ...]  # what stripping took out, for the trace


def map_phrases(phrases: Sequence[str], dictionary: Dictionary) -> PhraseMapping:
    """Map ingredient phrases with the tagging matcher, so a query and an ingredient line read alike."""
    entries: set[str] = set()
    unmapped: list[str] = []
    for phrase in phrases:
        matches = match_line(phrase, dictionary).matches
        if not matches or " or " in f" {phrase.lower()} ":  # alternatives are a soft signal
            unmapped.append(phrase)
            continue
        entries.update(m.entry for m in matches)
    if unmapped:
        log.info("ingredient phrases without a dictionary entry (soft): %s", unmapped)
    return PhraseMapping(frozenset(entries), tuple(unmapped))


def hard_constraints(
    parsed: ParsedQuery, dictionary: Dictionary
) -> tuple[Constraints, dict[str, PhraseMapping]]:
    exclude = map_phrases(parsed.exclude_ingredients, dictionary)
    require = map_phrases(parsed.require_ingredients, dictionary)
    constraints = Constraints(diets=frozenset(parsed.diets), exclude=exclude.entries, require=require.entries)
    return constraints, {"exclude": exclude, "require": require}


def _covered(entry: str, excluded: frozenset[str], dictionary: Dictionary) -> bool:
    """An entry is excluded when it, a group of it or its base product is (the `all_terms` semantics)."""
    info = dictionary.entries[entry]
    return bool(({entry} | info.ancestors | info.base_terms) & excluded)


def _units(text: str) -> list[re.Match[str]]:
    return list(UNIT.finditer(text))


def _lower_units(matches: Sequence[re.Match[str]]) -> list[str]:
    return [m.group().lower() for m in matches]


def _mark_diet_names(words: list[str], marked: list[bool], removed: list[str]) -> None:
    i = 0
    while i < len(words):
        for form in _DIET_UNIT_FORMS:
            end = i + len(form)
            if tuple(words[i:end]) == form and not any(marked[i:end]):
                removed.append(" ".join(words[i:end]))
                marked[i:end] = [True] * len(form)
                i = end - 1
                break
        i += 1


def _mark_excluded(
    texts: list[str], marked: list[bool], removed: list[str], excluded: frozenset[str], dictionary: Dictionary
) -> None:
    i = 0
    while i < len(texts):
        if marked[i]:
            i += 1
            continue
        for size in range(min(MAX_PHRASE_UNITS, len(texts) - i), 0, -1):
            if any(marked[i : i + size]):
                continue
            entry = dictionary.surface_index.get(normalize_line(" ".join(texts[i : i + size])))
            if entry is not None and _covered(entry, excluded, dictionary):
                removed.append(" ".join(texts[i : i + size]))
                marked[i : i + size] = [True] * size
                i += size - 1
                break
        i += 1


def _mark_leftovers(words: list[str], marked: list[bool]) -> None:
    """Take the negator before a removed run ("without peanuts") and connectors it leaves dangling."""
    n = len(words)
    for i in range(n):
        if marked[i] or words[i] not in NEGATORS or i + 1 >= n or not marked[i + 1]:
            continue
        marked[i] = True
    changed = True
    while changed:  # dropping one connector can leave another dangling
        changed = False
        for i in range(n):
            if marked[i] or words[i] not in CONNECTORS:
                continue
            before = marked[i - 1] if i > 0 else True
            after = marked[i + 1] if i + 1 < n else True
            trailing = i > 0 and after and all(marked[i + 1 :])  # only removed words follow
            leading = i + 1 < n and before and all(marked[:i])  # only removed words precede
            if (before and after) or trailing or leading:
                marked[i] = True
                changed = True


def strip_terms(text: str, excluded: frozenset[str], dictionary: Dictionary) -> tuple[str, tuple[str, ...]]:
    """Remove excluded ingredients and diet names from ranking text; returns the text and the removals."""
    removed: list[str] = []
    current = text
    while True:
        found = _units(current)
        words = _lower_units(found)
        marked = [False] * len(words)
        step_removed: list[str] = []
        _mark_diet_names(words, marked, step_removed)
        _mark_excluded(words, marked, step_removed, excluded, dictionary)
        if not step_removed:
            break
        removed.extend(step_removed)
        _mark_leftovers(words, marked)
        current = " ".join(m.group() for m, drop in zip(found, marked, strict=True) if not drop)
    if removed:
        log.info("removed from ranking input: %s", removed)
    return (current if removed else text.strip()), tuple(removed)


def sanitize_keywords(keywords: Sequence[str]) -> str:
    """`"air fryer" OR "wings"` for `websearch_to_tsquery`, or "" when no keyword is left."""
    seen: list[str] = []
    for keyword in keywords:
        cleaned = _QUOTE_OR_DASH.sub("", keyword).strip().lstrip("-").strip().lower()
        cleaned = " ".join(cleaned.split())
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return " OR ".join(f'"{item}"' for item in seen)


def ranking_inputs(
    parsed: ParsedQuery,
    excluded: frozenset[str],
    dictionary: Dictionary,
    *,
    query: str = "",
    topics: Mapping[str, Topic] | None = None,
) -> RankingInputs:
    """The text the ranking channels see: `search_text` and `keywords` without hard constraints."""
    removed: list[str] = []
    search_text, taken = strip_terms(parsed.search_text, excluded, dictionary)
    removed.extend(taken)
    keywords: list[str] = []
    for keyword in parsed.keywords:
        kept, taken = strip_terms(keyword, excluded, dictionary)
        removed.extend(taken)
        if kept:
            keywords.append(kept)
    if not search_text:
        topic = (topics or {}).get(parsed.topic or "")
        if topic is not None:
            search_text = topic.search_phrase
        else:
            search_text, taken = strip_terms(query, excluded, dictionary)
            removed.extend(taken)
    return RankingInputs(search_text, tuple(keywords), tuple(removed))
