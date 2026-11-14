"""The auxiliary ground truth: RecipeNLG NER names read through the project dictionary (research R4).

This is the only module that reads the NER column's content, and only for evaluation (constitution I).
NER names lose modifiers and alternatives, so a diet or term that the whole ingredient line contradicts
is recorded as *undecidable* instead of violated; the record only ever moves recipes towards `unknown`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from recipes_rag.core.contradictions import Constraints
from recipes_rag.dictionary import Dictionary, Diet, resolve_name
from recipes_rag.dictionary.matcher import match_line
from recipes_rag.dictionary.model import ALL_DIETS, LineResult
from recipes_rag.dictionary.normalize import normalize_line
from recipes_rag.dictionary.tagging import tag_lines
from recipes_rag.eval.states import State


@dataclass(frozen=True)
class GroundTruthRecord:
    recipe_id: int
    ner: tuple[str, ...]
    ingredient_terms: frozenset[str]  # required semantics: entries plus ancestor groups
    all_terms: frozenset[str]  # excluded semantics: plus base entries of derived products
    diets: frozenset[Diet]
    diets_unknown: frozenset[Diet]  # undecidable from NER
    terms_unknown: frozenset[str]  # contested terms
    unaligned_names: int


def _align(name_tokens: tuple[str, ...], lines: Sequence[tuple[str, ...]]) -> int | None:
    """Index of the first line whose tokens contain `name_tokens` as a contiguous run."""
    width = len(name_tokens)
    for index, tokens in enumerate(lines):
        for start in range(len(tokens) - width + 1):
            if tokens[start : start + width] == name_tokens:
                return index
    return None


def _all_terms_of(result: LineResult, dictionary: Dictionary) -> frozenset[str]:
    terms: set[str] = set()
    for match in result.matches:
        entry = dictionary.entries[match.entry]
        terms.add(entry.name)
        terms |= entry.ancestors | entry.base_terms
    return frozenset(terms)


def build_record(
    recipe_id: int, ner: Sequence[str], raw_lines: Sequence[str], dictionary: Dictionary
) -> GroundTruthRecord:
    """Ground truth of one recipe from its NER names, using its raw ingredient lines to spot lost context."""
    line_tokens = [normalize_line(line) for line in raw_lines]
    name_results: list[LineResult] = []
    clean: set[Diet] = set()
    conflicted: set[Diet] = set()
    line_terms_of_name: list[frozenset[str]] = []
    unaligned = 0
    for name in ner:
        result = match_line(name, dictionary)
        name_results.append(result)
        tokens = normalize_line(name)
        index = _align(tokens, line_tokens) if tokens else None
        if tokens and index is None:
            unaligned += 1
        line_result = match_line(raw_lines[index], dictionary) if index is not None else result
        line_terms_of_name.append(_all_terms_of(line_result, dictionary))
        for diet in result.violations:
            (clean if diet in line_result.violations else conflicted).add(diet)

    tags = tag_lines(recipe_id, name_results, dictionary)
    recognised = bool(tags.all_terms)
    undecidable = frozenset(conflicted - clean) if recognised else frozenset()
    diets = frozenset(ALL_DIETS - clean - undecidable) if recognised else frozenset()

    contested = {
        term
        for term in tags.all_terms
        if not any(
            term in line_terms
            for result, line_terms in zip(name_results, line_terms_of_name, strict=True)
            if term in _all_terms_of(result, dictionary)
        )
    }
    return GroundTruthRecord(
        recipe_id=recipe_id,
        ner=tuple(ner),
        ingredient_terms=tags.ingredient_terms,
        all_terms=tags.all_terms,
        diets=diets,
        diets_unknown=undecidable,
        terms_unknown=frozenset(contested),
        unaligned_names=unaligned,
    )


def _resolved(names: frozenset[str], dictionary: Dictionary) -> frozenset[str]:
    """Dictionary entries of the known names; names outside the dictionary are soft and dropped."""
    resolved = (resolve_name(name, dictionary) for name in names)
    return frozenset(entry for entry in resolved if entry is not None)


def gt_state_resolved(
    record: GroundTruthRecord,
    diets: Iterable[Diet],
    required: Iterable[str],
    excluded: Iterable[str],
) -> State:
    """`gt_state` for constraints whose ingredient names are already dictionary entries."""
    unknown = False
    for diet in diets:
        if diet in record.diets:
            continue
        if diet not in record.diets_unknown:
            return "violates"
        unknown = True
    for entry in required:
        if entry not in record.ingredient_terms:
            return "violates"
        unknown = unknown or entry in record.terms_unknown
    for entry in excluded:
        if entry in record.all_terms:
            if entry not in record.terms_unknown:
                return "violates"
            unknown = True
    return "unknown" if unknown else "satisfies"


def resolve_constraints(
    constraints: Constraints, dictionary: Dictionary
) -> tuple[frozenset[Diet], frozenset[str], frozenset[str]]:
    """Diets plus required and excluded dictionary entries; unknown names are soft and dropped."""
    return (
        constraints.diets,
        _resolved(constraints.require, dictionary),
        _resolved(constraints.exclude, dictionary),
    )


def gt_state(record: GroundTruthRecord, constraints: Constraints, dictionary: Dictionary) -> State:
    """`satisfies`, `violates` or `unknown` for the hard constraints of a query (never used for judging)."""
    return gt_state_resolved(record, *resolve_constraints(constraints, dictionary))
