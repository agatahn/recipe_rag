"""The project's own ingredient dictionary and everything computed from it."""

from recipes_rag.dictionary.loader import load_dictionary
from recipes_rag.dictionary.matcher import match_line, resolve_name
from recipes_rag.dictionary.model import (
    Dictionary,
    Diet,
    Entry,
    LineResult,
    Match,
)

__all__ = [
    "Dictionary",
    "Diet",
    "Entry",
    "LineResult",
    "Match",
    "load_dictionary",
    "match_line",
    "resolve_name",
]
