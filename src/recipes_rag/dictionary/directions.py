"""Ingredient mentions in direction steps, with the role of each mention (spec 001, Story 3).

Direction mentions are measured and attached as notes; they never change recipe tags (FR-024).
"""

from __future__ import annotations

from collections.abc import Sequence

from recipes_rag.dictionary.matcher import match_tokens
from recipes_rag.dictionary.model import Dictionary, Diet, DirectionMention, Role
from recipes_rag.dictionary.normalize import normalize_line, split_sentences


def direction_mentions(
    recipe_id: int,
    directions: Sequence[str],
    diets: frozenset[Diet],
    dictionary: Dictionary,
) -> list[DirectionMention]:
    """Mentions of ingredients that violate a diet the recipe carries, one per sentence and diet."""
    if not diets:
        return []
    found: list[DirectionMention] = []
    for step_index, step in enumerate(directions):
        for sentence in split_sentences(str(step)):
            tokens = normalize_line(sentence)
            if not tokens:
                continue
            result = match_tokens(tokens, dictionary, skip_leading=dictionary.verb_tokens)
            violated = result.violations & diets
            if not violated:
                continue
            cue = _find_cue(sentence, dictionary)
            role: Role = "main" if cue is None else "serving_or_variant"
            found.extend(
                DirectionMention(recipe_id, diet, step_index, sentence, role, cue)
                for diet in sorted(violated)
            )
    return found


def recipe_role(mentions: Sequence[DirectionMention]) -> Role | None:
    """`main` if any mention is a main ingredient, `serving_or_variant` if all are, None without mentions."""
    if not mentions:
        return None
    return "main" if any(m.role == "main" for m in mentions) else "serving_or_variant"


def _find_cue(sentence: str, dictionary: Dictionary) -> str | None:
    """First role cue (in dictionary order) occurring as a contiguous token run; parentheticals count."""
    tokens = normalize_line(sentence, keep_parentheticals=True)
    for cue in dictionary.role_cues:
        width = len(cue)
        if any(tokens[i : i + width] == cue for i in range(len(tokens) - width + 1)):
            return " ".join(cue)
    return None
