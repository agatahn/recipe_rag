"""Immutable value types of the ingredient dictionary (data-model.md of spec 001)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal


class Diet(StrEnum):
    VEGAN = "vegan"
    VEGETARIAN = "vegetarian"
    GLUTEN_FREE = "gluten_free"
    DAIRY_FREE = "dairy_free"
    NUT_FREE = "nut_free"


ALL_DIETS: frozenset[Diet] = frozenset(Diet)

Role = Literal["main", "serving_or_variant"]


@dataclass(frozen=True)
class Entry:
    name: str
    synonyms: tuple[str, ...] = ()
    irregular_plurals: tuple[str, ...] = ()
    parents: tuple[str, ...] = ()
    derived_from: str | None = None
    violates: frozenset[Diet] = frozenset()
    is_group: bool = False
    # Derived at load time.
    ancestors: frozenset[str] = frozenset()
    effective_violations: frozenset[Diet] = frozenset()
    base_terms: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Qualifier:
    token: str
    neutralises: frozenset[Diet]


class TrieNode:
    """Mutable only while the loader builds it; the matcher treats it as read-only."""

    __slots__ = ("children", "entry")

    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.entry: str | None = None


@dataclass(frozen=True)
class Dictionary:
    entries: Mapping[str, Entry]
    surface_index: Mapping[tuple[str, ...], str]
    qualifiers: Mapping[str, Qualifier]
    role_cues: tuple[tuple[str, ...], ...]
    verb_tokens: frozenset[str]
    trie: TrieNode = field(compare=False, hash=False, repr=False, default_factory=TrieNode)


@dataclass(frozen=True)
class Match:
    entry: str
    start: int
    end: int
    violations: frozenset[Diet]
    segment: int


@dataclass(frozen=True)
class LineResult:
    tokens: tuple[str, ...]
    matches: tuple[Match, ...]
    is_header: bool
    violations: frozenset[Diet]

    def residual_tokens(self) -> tuple[str, ...]:
        """Tokens outside every match."""
        covered = {i for m in self.matches for i in range(m.start, m.end)}
        return tuple(t for i, t in enumerate(self.tokens) if i not in covered)


@dataclass(frozen=True)
class RecipeTags:
    recipe_id: int
    ingredient_terms: frozenset[str]
    all_terms: frozenset[str]
    diets: frozenset[Diet]


@dataclass(frozen=True)
class DirectionMention:
    recipe_id: int
    diet: Diet
    step_index: int
    line: str
    role: Role
    cue: str | None


@dataclass(frozen=True)
class DirectionNote:
    recipe_id: int
    diet: Diet
    line: str

    @classmethod
    def from_mention(cls, mention: DirectionMention) -> DirectionNote:
        return cls(mention.recipe_id, mention.diet, mention.line)
