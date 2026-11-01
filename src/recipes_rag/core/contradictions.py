"""Contradiction detection between requested diets and ingredient constraints.

Pure over the dictionary: no model call, no database, no network (constitution principle II).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from recipes_rag.dictionary import Dictionary, Diet, resolve_name

ConflictKind = Literal["diet_requirement", "require_exclude"]

DIET_EXPLANATION = "{diet} excludes {ingredient}"
SAME_EXPLANATION = "{ingredient} is both required and excluded"
MEMBER_EXPLANATION = "{ingredient} is required but {excluded} is excluded"


@dataclass(frozen=True)
class Constraints:
    """Hard constraints of one query; ingredient names are raw and resolved through the dictionary."""

    diets: frozenset[Diet] = frozenset()
    exclude: frozenset[str] = frozenset()
    require: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Conflict:
    kind: ConflictKind
    ingredient: str
    diet: Diet | None
    excluded: str | None
    explanation: str


def _resolve_all(names: frozenset[str], dictionary: Dictionary) -> frozenset[str]:
    """Canonical entries of the known names; unknown names are soft constraints and dropped."""
    resolved = (resolve_name(name, dictionary) for name in names)
    return frozenset(entry for entry in resolved if entry is not None)


def find_conflicts(constraints: Constraints, dictionary: Dictionary) -> list[Conflict]:
    """Return every contradiction in `constraints`; an empty list means none."""
    required = _resolve_all(constraints.require, dictionary)
    excluded = _resolve_all(constraints.exclude, dictionary)
    found: list[Conflict] = []

    for ingredient in sorted(required):
        entry = dictionary.entries[ingredient]
        for diet in sorted(constraints.diets & entry.effective_violations):
            found.append(
                Conflict(
                    kind="diet_requirement",
                    ingredient=ingredient,
                    diet=diet,
                    excluded=None,
                    explanation=DIET_EXPLANATION.format(diet=diet, ingredient=ingredient),
                )
            )

    for ingredient in sorted(required):
        entry = dictionary.entries[ingredient]
        # Exclusion works on all_terms: the entry itself, its groups, and the base of a derived product.
        covered = {ingredient} | entry.ancestors | entry.base_terms
        for other in sorted(excluded & covered):
            template = SAME_EXPLANATION if other == ingredient else MEMBER_EXPLANATION
            found.append(
                Conflict(
                    kind="require_exclude",
                    ingredient=ingredient,
                    diet=None,
                    excluded=other,
                    explanation=template.format(ingredient=ingredient, excluded=other),
                )
            )
    return found
