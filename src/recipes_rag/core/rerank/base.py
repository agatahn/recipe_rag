"""The reranker interface, independent of where the model runs (FR-020)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

INSTRUCTION_MODELS = frozenset({"Qwen/Qwen3-Reranker-0.6B"})  # rerankers that take an instruction


@dataclass(frozen=True)
class RerankResult:
    recipe_id: int
    score: float  # relevance, higher is better


@dataclass(frozen=True)
class RerankOutcome:
    """Reranked results plus how many docs exceeded the tokenizer max length."""

    results: tuple[RerankResult, ...]
    truncated: int  # docs whose tokenizer length exceeds the configured max length


@dataclass(frozen=True)
class RerankerInfo:
    """What a reranker ran with; recorded in run records and the variant fingerprint."""

    model_id: str
    revision: str | None
    device: str  # "cuda" or "cpu"
    device_name: str  # GPU name or "cpu"
    dtype: str
    max_length: int
    batch_size: int
    instruction_version: int | None  # None for models without an instruction
    instruction_sha256: str | None  # None for models without an instruction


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
    ) -> RerankOutcome:
        """Order `docs` (recipe id, full text) by relevance to `query`; best first, at most `top_n`.

        Contract (AC-1.5): `docs` arrive in fused (RRF) order, and docs with exactly equal
        scores keep that order.
        """
        ...
