"""The project's own ingredient dictionary and everything computed from it."""

from recipes_rag.dictionary.directions import direction_mentions, recipe_role
from recipes_rag.dictionary.loader import load_dictionary
from recipes_rag.dictionary.matcher import match_line, resolve_name
from recipes_rag.dictionary.model import (
    Dictionary,
    Diet,
    Entry,
    LineResult,
    Match,
)
from recipes_rag.dictionary.tagging import tag_recipe

__all__ = [
    "Dictionary",
    "Diet",
    "Entry",
    "LineResult",
    "Match",
    "direction_mentions",
    "load_dictionary",
    "match_line",
    "recipe_role",
    "resolve_name",
    "tag_recipe",
]
