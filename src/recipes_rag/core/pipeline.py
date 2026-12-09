"""The shared pipeline behind every variant (constitution IV, D8).

`run_query` (added with V0 and V1) turns one query into a `PipelineResult`: the variant contract
`{recipe_ids, answer, status}` plus a `Trace` with what each step did. The trace is the system's own
record; the evaluation runner stores it, and system code never reads it back (FR-002).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field, field_validator

from recipes_rag.config import Settings
from recipes_rag.core.answer import Answerer
from recipes_rag.core.llm_calls import CallRecorder
from recipes_rag.core.parser import ParsedQuery, QueryParser
from recipes_rag.core.rerank import Reranker
from recipes_rag.core.retrieval import (
    RetrievalDeps,
    RetrievalSwitches,
    record_embed,
    retrieve,
)
from recipes_rag.core.search import SearchBackend
from recipes_rag.core.topics import Topic
from recipes_rag.dictionary import Dictionary
from recipes_rag.errors import ModelCallError, ParserError, RerankerError, RerankerUnavailableError

if TYPE_CHECKING:  # the pipeline reads a spec's switches; it does not depend on the registry module
    from recipes_rag.variants.registry import VariantSpec

log = logging.getLogger(__name__)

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
    rerank_truncated: int | None = None  # documents cut to fit the reranker input; None if not reranked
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
            "rerank_truncated": self.rerank_truncated,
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


class QueryEncoder(Protocol):
    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]: ...


@dataclass(frozen=True)
class PipelineDeps:
    """Everything `run_query` calls out to. Steps depend on these protocols, not on AWS or the
    database, so tests use fakes and the variants share one implementation (constitution IV)."""

    search: SearchBackend
    encoders: Mapping[str, QueryEncoder]  # key: bge | titan | qwen; built lazily by variants.deps
    answerer: Answerer
    recorder: CallRecorder
    settings: Settings
    closers: tuple[Callable[[], None], ...] = ()
    # V1 only
    dictionary: Dictionary | None = None
    parser: QueryParser | None = None
    reranker: Reranker | None = None
    topics: Mapping[str, Topic] | None = None

    def close(self) -> None:
        for closer in self.closers:
            closer()


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def run_query(
    spec: VariantSpec,
    query: str,
    deps: PipelineDeps,
    *,
    run_id: str,
    query_id: str,
    constraints_override: ParsedQuery | None = None,
) -> PipelineResult:
    """One query through one variant. A query that fails after retries returns an error trace.

    `constraints_override` is the ideal parse for `v1_oracle`, and only for it.
    """
    if (constraints_override is not None) != spec.needs_override:
        raise ValueError(f"{spec.name}: constraints_override is required exactly for the oracle variant")
    if spec.family == "v0":
        return _run_v0(spec, query, deps, run_id=run_id, query_id=query_id)
    return _run_v1(spec, query, deps, constraints_override, run_id=run_id, query_id=query_id)


def _run_v0(
    spec: VariantSpec, query: str, deps: PipelineDeps, *, run_id: str, query_id: str
) -> PipelineResult:
    """V0: embed the raw query, rank by cosine, answer. No parser, constraints or reranker."""
    started = time.perf_counter()
    timings: dict[str, int] = {}
    retried = 0
    candidates: tuple[Mapping[str, Any], ...] = ()
    try:
        vector = _embed(deps, spec, query, run_id, query_id, timings)

        step = time.perf_counter()
        hits = deps.search.vector_top(spec.embedding, vector, deps.settings.final_k)
        timings["search"] = _ms(step)
        candidates = tuple({"recipe_id": h.recipe_id, "vec_rank": h.vec_rank, "score": h.score} for h in hits)

        ids = [h.recipe_id for h in hits]
        step = time.perf_counter()
        if ids:
            docs = deps.search.fetch_texts(ids)
            answer = deps.answerer.answer(
                query, [docs[i] for i in ids], run_id=run_id, query_id=query_id, variant=spec.name
            )
            text, retried = answer.text, answer.retries
        else:
            text = "No recipes were found for this request."
        timings["answer"] = _ms(step)
    except ModelCallError as exc:
        log.warning("%s failed for %s: %s", spec.name, query_id, exc)
        timings["total"] = _ms(started)
        trace = Trace(variant=spec.name, candidates=candidates, timings_ms=timings, error=str(exc))
        return PipelineResult(output=None, trace=trace)
    timings["total"] = _ms(started)
    trace = Trace(variant=spec.name, candidates=candidates, timings_ms=timings, retried_calls=retried)
    return PipelineResult(output=VariantOutput(recipe_ids=ids, answer=text, status="ok"), trace=trace)


def _embed(
    deps: PipelineDeps,
    spec: VariantSpec,
    text: str,
    run_id: str,
    query_id: str,
    timings: dict[str, int],
) -> np.ndarray:
    started = time.perf_counter()
    vector, tokens = deps.encoders[spec.embedding.key].encode_query_with_tokens(text)
    timings["embed"] = _ms(started)
    record_embed(deps.recorder, spec.name, spec.embedding, run_id, query_id, tokens, timings["embed"])
    return vector


def _refusal(
    trace: dict[str, Any], kind: Literal["contradiction", "empty_filter"], text: str, started: float
) -> PipelineResult:
    trace["timings_ms"]["total"] = _ms(started)
    return PipelineResult(
        output=VariantOutput(recipe_ids=[], answer=text, status="refused"),
        trace=Trace(refusal=kind, **trace),
    )


def _run_v1(
    spec: VariantSpec,
    query: str,
    deps: PipelineDeps,
    override: ParsedQuery | None,
    *,
    run_id: str,
    query_id: str,
) -> PipelineResult:
    """V1 and its controls: parse, map, check, strip, filter, fuse, rerank, answer (one code path)."""
    if deps.dictionary is None or deps.topics is None:
        raise ValueError("V1 needs the dictionary and the topic list in PipelineDeps")
    started = time.perf_counter()
    trace: dict[str, Any] = {"variant": spec.name, "timings_ms": {}}
    timings: dict[str, int] = trace["timings_ms"]
    retried = 0
    try:
        step = time.perf_counter()
        if override is not None:
            parsed = override
        else:
            if deps.parser is None:
                raise ValueError(f"{spec.name} needs a parser in PipelineDeps")
            parsed = deps.parser.parse(query, run_id=run_id, query_id=query_id, variant=spec.name)
        timings["parse"] = _ms(step)
        trace["parse"] = parsed.model_dump(mode="json")

        retrieval = retrieve(
            parsed,
            query,
            RetrievalDeps(
                search=deps.search,
                encoders=deps.encoders,
                recorder=deps.recorder,
                settings=deps.settings,
                dictionary=deps.dictionary,
                topics=deps.topics,
                reranker=deps.reranker,
            ),
            RetrievalSwitches(embedding=spec.embedding, filter=spec.filter, fts=spec.fts, rerank=spec.rerank),
            trace,
            run_id=run_id,
            query_id=query_id,
            variant=spec.name,
        )
        if retrieval.refusal is not None and retrieval.refusal_text is not None:
            return _refusal(trace, retrieval.refusal, retrieval.refusal_text, started)
        final_ids = list(retrieval.ids)
        if not final_ids:
            timings["total"] = _ms(started)
            output = VariantOutput(
                recipe_ids=[], answer="No recipes were found for this request.", status="ok"
            )
            return PipelineResult(output=output, trace=Trace(**trace))

        step = time.perf_counter()
        answer = deps.answerer.answer(
            query, [retrieval.docs[i] for i in final_ids], run_id=run_id, query_id=query_id, variant=spec.name
        )
        timings["answer"] = _ms(step)
        retried = answer.retries
    except RerankerUnavailableError:
        raise
    except (ModelCallError, ParserError, RerankerError) as exc:
        log.warning("%s failed for %s: %s", spec.name, query_id, exc)
        timings["total"] = _ms(started)
        return PipelineResult(output=None, trace=Trace(error=str(exc), **trace))
    timings["total"] = _ms(started)
    output = VariantOutput(recipe_ids=final_ids, answer=answer.text, status="ok")
    return PipelineResult(output=output, trace=Trace(retried_calls=retried, **trace))
