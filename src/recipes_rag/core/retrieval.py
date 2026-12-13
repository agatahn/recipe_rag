"""The V1 retrieval steps shared by the variants and the MCP server (006 WP-01, D-18).

`retrieve` runs map, contradiction check, stripping, embed, hybrid search, fetch and rerank. It fills
the caller's mutable trace dict in place, step by step, so a failure leaves the partially filled trace
with the caller. Parsing and the answer step stay with the caller.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal, Protocol

import numpy as np

from recipes_rag.config import Settings
from recipes_rag.core.answer import refusal_text
from recipes_rag.core.contradictions import Constraints, find_conflicts
from recipes_rag.core.embeddings.models import EmbeddingModel
from recipes_rag.core.embeddings.titan import cost_usd as titan_cost_usd
from recipes_rag.core.llm_calls import CallRecorder, ModelCall
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.query_text import hard_constraints, ranking_inputs, sanitize_keywords
from recipes_rag.core.rerank import Reranker
from recipes_rag.core.search import RecipeDoc, SearchBackend
from recipes_rag.core.topics import Topic
from recipes_rag.dictionary import Dictionary
from recipes_rag.errors import EmptyRankingTextError, RerankerUnavailableError

log = logging.getLogger(__name__)

RECHECK_DEPTH = 10


class QueryEncoder(Protocol):
    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]: ...


@dataclass(frozen=True)
class RetrievalDeps:
    search: SearchBackend
    encoders: Mapping[str, QueryEncoder]  # resolved by key only at the embed step
    recorder: CallRecorder
    settings: Settings
    dictionary: Dictionary
    topics: Mapping[str, Topic]
    reranker: Reranker | None = None


@dataclass(frozen=True)
class RetrievalSwitches:
    embedding: EmbeddingModel
    filter: bool
    fts: bool
    rerank: bool


@dataclass(frozen=True)
class Retrieval:
    """The outcome: a refusal, or the final ids (in order) with their recipe text."""

    refusal: Literal["contradiction", "empty_filter"] | None = None
    refusal_text: str | None = None
    ids: tuple[int, ...] = ()
    docs: Mapping[int, RecipeDoc] = field(default_factory=dict)
    all_left_out: bool = False
    not_enforced: tuple[str, ...] = ()


def elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def record_embed(
    recorder: CallRecorder,
    variant: str,
    model: EmbeddingModel,
    run_id: str,
    query_id: str,
    tokens: int | None,
    latency_ms: int,
) -> None:
    titan = tokens is not None
    cost = Decimal(str(titan_cost_usd(tokens))).quantize(Decimal("0.000001")) if titan else Decimal(0)
    recorder(
        ModelCall(
            run_id=run_id,
            query_id=query_id,
            variant=variant,
            step="embed",
            model=model.model_id,
            backend="bedrock" if titan else "local",
            tokens_in=tokens,
            tokens_out=None,
            latency_ms=latency_ms,
            cost_usd=cost,
            cost_equivalent_usd=None,
            status="ok",
        )
    )


def _candidate(hit: Any) -> dict[str, Any]:
    return {
        "recipe_id": hit.recipe_id,
        "vec_rank": hit.vec_rank,
        "fts_rank": hit.fts_rank,
        "score": hit.score,
    }


def retrieve(
    parsed: ParsedQuery,
    query: str,
    deps: RetrievalDeps,
    switches: RetrievalSwitches,
    trace: dict[str, Any],
    *,
    exclude_ids: tuple[int, ...] = (),
    require_ranking_text: bool = False,
    run_id: str,
    query_id: str,
    variant: str,
) -> Retrieval:
    """The V1 steps up to the reranker; fills `trace` and `trace["timings_ms"]` in place."""
    timings: dict[str, int] = trace["timings_ms"]
    constraints, mappings = hard_constraints(parsed, deps.dictionary)
    trace["mapping"] = {
        kind: {"entries": sorted(m.entries), "unmapped": list(m.unmapped)} for kind, m in mappings.items()
    }
    not_enforced = (*mappings["require"].unmapped, *mappings["exclude"].unmapped)
    conflicts = find_conflicts(constraints, deps.dictionary)
    trace["conflicts"] = tuple(c.explanation for c in conflicts)
    if conflicts:
        text = refusal_text(conflicts, constraints)
        return Retrieval(refusal="contradiction", refusal_text=text, not_enforced=not_enforced)

    if require_ranking_text:  # no fallback to the topic or the query: a dish description is needed
        bare = ranking_inputs(parsed, constraints.exclude, deps.dictionary, query="", topics=None)
        if not bare.search_text:
            raise EmptyRankingTextError("the ranking text is empty after removing constraints")
    inputs = ranking_inputs(parsed, constraints.exclude, deps.dictionary, query=query, topics=deps.topics)
    keywords_query = sanitize_keywords(inputs.keywords)
    trace["ranking_inputs"] = {
        "search_text": inputs.search_text,
        "keywords": list(inputs.keywords),
        "keywords_query": keywords_query,
        "removed": list(inputs.removed),
    }

    started = time.perf_counter()
    vector, tokens = deps.encoders[switches.embedding.key].encode_query_with_tokens(inputs.search_text)
    timings["embed"] = elapsed_ms(started)
    record_embed(deps.recorder, variant, switches.embedding, run_id, query_id, tokens, timings["embed"])

    settings = deps.settings
    active = constraints if switches.filter else None
    search_args: dict[str, Any] = {
        "model": switches.embedding,
        "qvec": vector,
        "keywords_query": keywords_query,
        "constraints": active,
        "use_fts": switches.fts,
        "depth": settings.channel_depth,
        "rrf_k": settings.rrf_k,
        "fused": settings.fused_depth,
    }
    if exclude_ids:
        search_args["exclude_ids"] = exclude_ids
    step = time.perf_counter()
    hits = deps.search.hybrid_search(**search_args)
    timings["search"] = elapsed_ms(step)
    trace["candidates"] = tuple(_candidate(h) for h in hits)
    if not hits:
        return _no_hits(deps, switches, search_args, constraints, timings, step, not_enforced, exclude_ids)

    fused_ids = [h.recipe_id for h in hits]
    docs = deps.search.fetch_texts(fused_ids)
    if not switches.rerank:
        return Retrieval(ids=tuple(fused_ids[: settings.final_k]), docs=docs, not_enforced=not_enforced)
    if deps.reranker is None:
        raise RerankerUnavailableError(f"{variant} needs a reranker, none is available")
    step = time.perf_counter()
    outcome = deps.reranker.rerank(
        inputs.search_text,
        [(i, docs[i].text) for i in fused_ids],
        settings.final_k,
        run_id=run_id,
        query_id=query_id,
        variant=variant,
    )
    timings["rerank"] = elapsed_ms(step)
    trace["rerank_truncated"] = outcome.truncated
    trace["rerank"] = tuple({"recipe_id": r.recipe_id, "score": r.score} for r in outcome.results)
    ids = tuple(r.recipe_id for r in outcome.results)
    return Retrieval(ids=ids, docs=docs, not_enforced=not_enforced)


def _no_hits(
    deps: RetrievalDeps,
    switches: RetrievalSwitches,
    search_args: dict[str, Any],
    constraints: Constraints,
    timings: dict[str, int],
    search_started: float,
    not_enforced: tuple[str, ...],
    exclude_ids: tuple[int, ...],
) -> Retrieval:
    """Nothing came back: all left out by id (ok), an empty filter (refusal), or an empty result.

    Cost: when `exclude_ids` is given, this runs a second vector scan over the whole filtered set
    (without the id exclusion, `RECHECK_DEPTH` rows) to tell "all left out" from "filter matches
    nothing". It only runs when the first search returned nothing; `timings["search"]` then covers
    both scans.
    """
    if exclude_ids:
        recheck = {k: v for k, v in search_args.items() if k != "exclude_ids"}
        recheck.update(depth=RECHECK_DEPTH, fused=RECHECK_DEPTH, keywords_query="")
        found = bool(deps.search.hybrid_search(**recheck))
        timings["search"] = elapsed_ms(search_started)
        if found:
            return Retrieval(all_left_out=True, not_enforced=not_enforced)
    if switches.filter and (constraints.diets or constraints.exclude or constraints.require):
        text = refusal_text(None, constraints)
        return Retrieval(refusal="empty_filter", refusal_text=text, not_enforced=not_enforced)
    return Retrieval(not_enforced=not_enforced)
