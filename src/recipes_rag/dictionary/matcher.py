"""Greedy longest-match over a token trie, with free-from qualifiers and "or" alternatives."""

from __future__ import annotations

from collections.abc import Sequence

from recipes_rag.dictionary.model import Dictionary, Diet, LineResult, Match, TrieNode
from recipes_rag.dictionary.normalize import is_header, normalize_line

ALTERNATIVE_TOKEN = "or"
# A qualifier applies to the next match when at most this many tokens separate them
# ("gluten-free sifted flour").
_QUALIFIER_REACH = 3


def match_line(text: str, dictionary: Dictionary) -> LineResult:
    """Match one ingredient line; headers and lines without word tokens carry no ingredient."""
    tokens = () if is_header(text) else normalize_line(text)
    if not tokens:
        return LineResult(tokens=(), matches=(), is_header=True, violations=frozenset())
    return match_tokens(tokens, dictionary)


def match_tokens(
    tokens: Sequence[str], dictionary: Dictionary, *, skip_leading: frozenset[str] = frozenset()
) -> LineResult:
    """Match normalised tokens. A first token in `skip_leading` (a verb such as "cream") is never matched."""
    root = dictionary.trie
    matches: list[Match] = []
    segment = 0
    pending: tuple[frozenset[Diet], int] | None = None
    i = 1 if tokens and tokens[0] in skip_leading else 0
    while i < len(tokens):
        token = tokens[i]
        if token == ALTERNATIVE_TOKEN:
            segment += 1
            pending = None
            i += 1
            continue
        end = _longest_match(tokens, i, root)
        if end is None:
            qualifier = dictionary.qualifiers.get(token)
            if qualifier is not None:
                pending = (qualifier.neutralises, i)
            i += 1
            continue
        name = dictionary.surface_index[tuple(tokens[i:end])]
        violations = dictionary.entries[name].effective_violations
        if pending is not None and i - pending[1] <= _QUALIFIER_REACH:
            violations = violations - pending[0]
        pending = None
        matches.append(Match(entry=name, start=i, end=end, violations=violations, segment=segment))
        i = end
    return LineResult(
        tokens=tuple(tokens),
        matches=tuple(matches),
        is_header=False,
        violations=combine_violations(matches),
    )


def combine_violations(matches: Sequence[Match]) -> frozenset[Diet]:
    """A diet is violated only if every recognised alternative segment violates it."""
    by_segment: dict[int, set[Diet]] = {}
    for m in matches:
        by_segment.setdefault(m.segment, set()).update(m.violations)
    if not by_segment:
        return frozenset()
    return frozenset(set.intersection(*by_segment.values()))


def resolve_name(name: str, dictionary: Dictionary) -> str | None:
    """Canonical entry for a user-facing name (synonym, plural, any case), or None when unknown."""
    tokens = normalize_line(name)
    return dictionary.surface_index.get(tokens) if tokens else None


def _longest_match(tokens: Sequence[str], start: int, root: TrieNode) -> int | None:
    """End offset (exclusive) of the longest surface form starting at `start`, or None."""
    node = root
    best: int | None = None
    for j in range(start, len(tokens)):
        child = node.children.get(tokens[j])
        if child is None:
            break
        node = child
        if node.entry is not None:
            best = j + 1
    return best
