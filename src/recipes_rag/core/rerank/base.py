"""The reranker interface, independent of where the model runs (FR-020)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RerankResult:
    recipe_id: int
    score: float  # relevance, higher is better


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        docs: Sequence[tuple[int, str]],
        top_n: int,
        *,
        run_id: str,
        query_id: str,
        variant: str,
    ) -> list[RerankResult]:
        """Order `docs` (recipe id, full text) by relevance to `query`; best first, at most `top_n`."""
        ...
