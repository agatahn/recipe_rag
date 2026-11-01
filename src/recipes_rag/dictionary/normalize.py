"""Pure text normalisation shared by the loader, the matcher and the directions measurement."""

from __future__ import annotations

import re
import unicodedata

UNITS: frozenset[str] = frozenset(
    """
    c cup cups tbsp tbs tablespoon tablespoons tsp teaspoon teaspoons oz ounce ounces lb lbs pound pounds
    g gram grams kg ml l liter liters litre litres pkg pkgs package packages can cans jar jars stick sticks
    pinch pinches dash dashes large small medium qt quart quarts pt pint pints gal gallon gallons dozen
    x
    """.split()
)

# Tokens that are never ingredients; they only add noise to residual-token statistics.
STOPWORDS: frozenset[str] = frozenset(
    "a an and or the of to for in into as at on with from plus more about each if needed taste".split()
)

_ABBREVIATIONS = ("oz", "lb", "lbs", "tbsp", "tsp", "pkg", "min", "approx", "temp", "c", "sec", "hr")

_PARENTHETICAL = re.compile(r"\([^)]*\)")
_UNICODE_FRACTION = re.compile(r"[¼-¾⅐-⅞]")
_NUMBER = re.compile(r"\d+(?:[./]\d+)*")
_FREE_QUALIFIER = re.compile(r"\b([a-z]+)[- ]free\b")
_NON_DAIRY = re.compile(r"\bnon[- ]dairy\b")
_PLANT_BASED = re.compile(r"\bplant[- ]based\b")
_SLASH = re.compile(r"(?<=[a-z]{2})\s*/\s*(?=[a-z]{2})")
_APOSTROPHE = re.compile(r"['’]")  # noqa: RUF001
_TOKEN = re.compile(r"[^\W\d]+")
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
_ENDS_WITH_ABBREVIATION = re.compile(rf"\b(?:{'|'.join(_ABBREVIATIONS)})\.$", re.IGNORECASE)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_line(text: str, *, keep_parentheticals: bool = False) -> tuple[str, ...]:
    """Lowercase word tokens of an ingredient line or direction sentence.

    Drops parentheticals (unless kept), numbers, fractions and units; folds free-from qualifiers into
    single tokens (`gluten-free` -> `gluten_free`); turns `/` between words of two or more letters into `or`
    (so a typo such as `l/2kg` is not an alternative).
    """
    s = text.lower()
    s = _UNICODE_FRACTION.sub(" ", s)
    s = _strip_accents(s)
    if keep_parentheticals:
        s = s.replace("(", " ").replace(")", " ")
    else:
        s = _PARENTHETICAL.sub(" ", s)
        s = s.replace("(", " ").replace(")", " ")
    s = _APOSTROPHE.sub("", s)
    s = _SLASH.sub(" or ", s)
    s = _NUMBER.sub(" ", s)
    s = _NON_DAIRY.sub("non_dairy", s)
    s = _PLANT_BASED.sub("plant_based", s)
    s = _FREE_QUALIFIER.sub(r"\1_free", s)
    s = _SLASH.sub(" or ", s)
    return tuple(t for t in _TOKEN.findall(s) if t not in UNITS)


def is_header(text: str) -> bool:
    """Section headers ("Frosting:", "For the sauce") carry no ingredient and no digits."""
    stripped = text.strip()
    if not stripped or any(ch.isdigit() for ch in stripped):
        return False
    return stripped.endswith(":") or stripped.lower().startswith("for the ")


def plural_forms(surface: str) -> tuple[str, ...]:
    """Regular English plural of the last word of `surface`; irregular forms are listed in the dictionary."""
    if surface.endswith(("s", "x", "z", "ch", "sh")):
        return (f"{surface}es",)
    if surface.endswith("y") and len(surface) > 1 and surface[-2] not in "aeiou":
        return (f"{surface[:-1]}ies",)
    return (f"{surface}s",)


def split_sentences(step: str) -> list[str]:
    """Split a direction step into sentences without breaking after unit abbreviations ("8 oz. butter")."""
    parts = _SENTENCE_END.split(step.strip())
    sentences: list[str] = []
    for part in parts:
        if not part:
            continue
        if sentences and _ENDS_WITH_ABBREVIATION.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences
