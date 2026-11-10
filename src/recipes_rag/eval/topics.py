"""Title word frequencies that help the author choose the topic list (the list itself is in `core/`)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise

from recipes_rag.dictionary.normalize import STOPWORDS

TOP_DEFAULT = 200
TITLE_STOPWORDS = STOPWORDS | frozenset(
    "my your our by i it is no best easy quick style recipe homemade old fashioned".split()
)
_WORD = re.compile(r"[a-z]+")
_SPLIT = re.compile(r"[^a-z0-9]+")


def _runs(title: str) -> list[list[str]]:
    """Maximal runs of adjacent content words; a stopword or a number breaks the run."""
    runs: list[list[str]] = [[]]
    for token in _SPLIT.split(title.lower()):
        if not token:
            continue
        if token in TITLE_STOPWORDS or not _WORD.fullmatch(token):
            runs.append([])
        else:
            runs[-1].append(token)
    return [r for r in runs if r]


def title_ngrams(titles: Iterable[str], *, top: int = TOP_DEFAULT) -> dict[int, tuple[tuple[str, int], ...]]:
    """Number of titles containing each 1- and 2-word n-gram, ranked by count and then alphabetically."""
    counters = {1: Counter[str](), 2: Counter[str]()}
    for title in titles:
        found: dict[int, set[str]] = {1: set(), 2: set()}
        for run in _runs(title):
            found[1].update(run)
            found[2].update(" ".join(pair) for pair in pairwise(run))
        for n, grams in found.items():
            counters[n].update(grams)
    return {
        n: tuple(sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:top])
        for n, counter in counters.items()
    }


def render_title_report(ngrams: dict[int, tuple[tuple[str, int], ...]]) -> str:
    """Markdown with words and counts only; never a title."""
    lines = ["# Title word frequencies", "", "Number of sample titles containing each word or word pair."]
    for n, title in ((1, "Single words"), (2, "Word pairs")):
        lines += ["", f"## {title}", "", "| words | titles |", "|---|---|"]
        lines += [f"| {gram} | {count} |" for gram, count in ngrams.get(n, ())]
    return "\n".join(lines) + "\n"
