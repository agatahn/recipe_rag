"""The shared pipeline behind every variant (constitution IV, D8).

`run_query` (added with V0 and V1) turns one query into a `PipelineResult`: the variant contract
`{recipe_ids, answer, status}` plus a `Trace` with what each step did. The trace is the system's own
record; the evaluation runner stores it, and system code never reads it back (FR-002).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MAX_IDS = 10
TIMING_KEYS = frozenset({"total", "embed", "parse", "search", "rerank", "answer"})


class VariantOutput(BaseModel):
    """What every variant returns (constitution IV). Mirrors `eval.results.VariantOutput`, which
    validates again before writing; system code cannot import the eval side."""

    recipe_ids: list[int] = Field(max_length=MAX_IDS)
    answer: str
    status: Literal["ok", "refused"]

    @field_validator("recipe_ids")
    @classmethod
    def _distinct(cls, ids: list[int]) -> list[int]:
        if len(set(ids)) != len(ids):
            raise ValueError("recipe ids must be distinct")
        return ids


@dataclass(frozen=True)
class RecipeDoc:
    """A recipe as the answer step and the reranker see it."""

    id: int
    title: str
    ingredients: tuple[str, ...]
    directions: tuple[str, ...]
    text: str  # the embedding and reranking input (build_text)


@dataclass(frozen=True)
class Trace:
    """What one variant did for one query; JSON-serialisable for `eval.result_traces`."""

    variant: str
    parse: Mapping[str, Any] | None = None  # parser output, or the v1_oracle override
    mapping: Mapping[str, Any] | None = None  # phrase -> entries, unmapped phrases
    ranking_inputs: Mapping[str, Any] | None = None  # stripped search_text, keywords, removed terms
    conflicts: tuple[str, ...] = ()
    refusal: Literal["contradiction", "empty_filter"] | None = None
    candidates: tuple[Mapping[str, Any], ...] = ()  # search hits in fused (or V0) order
    rerank: tuple[Mapping[str, Any], ...] | None = None  # reranker order and scores
    timings_ms: Mapping[str, int] = field(default_factory=dict)
    retried_calls: int = 0
    error: str | None = None  # the query failed after retries; no output is stored

    def __post_init__(self) -> None:
        unknown = set(self.timings_ms) - TIMING_KEYS
        if unknown:
            raise ValueError(f"unknown timing keys {sorted(unknown)}; allowed: {sorted(TIMING_KEYS)}")
        object.__setattr__(self, "timings_ms", MappingProxyType(dict(self.timings_ms)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "parse": _plain(self.parse),
            "mapping": _plain(self.mapping),
            "ranking_inputs": _plain(self.ranking_inputs),
            "conflicts": list(self.conflicts),
            "refusal": self.refusal,
            "candidates": [_plain(c) for c in self.candidates],
            "rerank": None if self.rerank is None else [_plain(r) for r in self.rerank],
            "timings_ms": dict(self.timings_ms),
            "retried_calls": self.retried_calls,
            "error": self.error,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _plain(value: Any) -> Any:
    """Mappings and sequences as plain dicts and lists for JSON."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType]
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return [_plain(v) for v in value]  # pyright: ignore[reportUnknownVariableType]
    return value


@dataclass(frozen=True)
class PipelineResult:
    """An output, or a trace with an error (the query failed for this variant), never both."""

    output: VariantOutput | None
    trace: Trace

    def __post_init__(self) -> None:
        if (self.output is None) == (self.trace.error is None):
            raise ValueError("a pipeline result has an output or a trace error, never both or neither")
