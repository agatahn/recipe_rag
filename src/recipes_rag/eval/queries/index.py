"""Counts over the ground truth that the generator and the checks need (topic ignored)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Protocol

from recipes_rag.core.contradictions import Constraints
from recipes_rag.dictionary import Dictionary
from recipes_rag.eval.ground_truth import GroundTruthRecord, gt_state_resolved, resolve_constraints


class GroundTruthIndex(Protocol):
    def satisfying(self, constraints: Constraints) -> int:
        """Recipes whose ground-truth state is `satisfies`."""
        ...

    def possible(self, constraints: Constraints) -> int:
        """Recipes whose state is `satisfies` or `unknown` (the emptiness pre-check)."""
        ...

    def term_counts(self) -> Mapping[str, int]:
        """Recipes per dictionary term in `ingredient_terms`."""
        ...


class MemoryIndex:
    """The index over records held in memory: for tests and small data; the database serves the real run."""

    def __init__(self, records: Iterable[GroundTruthRecord], dictionary: Dictionary) -> None:
        self._records = tuple(records)
        self._dictionary = dictionary
        self._counts = Counter(term for r in self._records for term in r.ingredient_terms)

    def _states(self, constraints: Constraints) -> Counter[str]:
        diets, required, excluded = resolve_constraints(constraints, self._dictionary)
        return Counter(gt_state_resolved(r, diets, required, excluded) for r in self._records)

    def satisfying(self, constraints: Constraints) -> int:
        return self._states(constraints)["satisfies"]

    def possible(self, constraints: Constraints) -> int:
        states = self._states(constraints)
        return states["satisfies"] + states["unknown"]

    def term_counts(self) -> Mapping[str, int]:
        return self._counts
