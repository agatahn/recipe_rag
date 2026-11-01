"""Recipe tags from ingredient lines only (constitution principle I: the NER column is never read)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from recipes_rag.dictionary.matcher import match_line
from recipes_rag.dictionary.model import ALL_DIETS, Dictionary, Diet, LineResult, RecipeTags


def tag_lines(recipe_id: int, results: Iterable[LineResult], dictionary: Dictionary) -> RecipeTags:
    """Combine per-line match results into the three tag sets of one recipe.

    A recipe with no recognised ingredient line has no diet tags: nothing was checked, so the "no
    violating ingredient detected" statement would say nothing (the diet tags mean "checked and clean").
    """
    terms: set[str] = set()
    base_terms: set[str] = set()
    violated: set[Diet] = set()
    for result in results:
        if result.is_header:
            continue
        violated |= result.violations
        for match in result.matches:
            entry = dictionary.entries[match.entry]
            terms.add(entry.name)
            terms |= entry.ancestors
            base_terms |= entry.base_terms
    return RecipeTags(
        recipe_id=recipe_id,
        ingredient_terms=frozenset(terms),
        all_terms=frozenset(terms | base_terms),
        diets=ALL_DIETS - violated if terms else frozenset(),
    )


def tag_recipe(recipe_id: int, ingredient_lines: Sequence[str], dictionary: Dictionary) -> RecipeTags:
    """Tag one recipe from its raw ingredient lines."""
    return tag_lines(recipe_id, [match_line(line, dictionary) for line in ingredient_lines], dictionary)
