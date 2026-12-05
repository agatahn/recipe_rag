"""`recipes-eval rerank-compare`: rerank a run's stored candidates again and compare (AC-1.8, AC-5.3).

The reference is the stored reranker order of the run. The criterion is the same set of recipes per
query; a different order is only reported (D-16). Offline, no model call is recorded, 0 USD.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from psycopg import Connection

from recipes_rag.config import Settings
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.rerank import (
    LocalCrossEncoderReranker,
    Reranker,
    RerankResult,
    check_local_reranker,
)
from recipes_rag.core.search import fetch_texts
from recipes_rag.db import connect
from recipes_rag.errors import EvalInputError
from recipes_rag.variants.registry import VARIANTS

log = logging.getLogger(__name__)

DEVICE_DTYPES = {"cpu": "float32", "cuda": "float16"}  # D-16

SELECT_TRACES = (
    "SELECT query_id, trace FROM eval.result_traces WHERE run_id = %s AND variant = %s ORDER BY query_id"
)


@dataclass(frozen=True)
class RankingComparison:
    same_set: bool
    same_order: bool
    only_reference: tuple[int, ...]  # recipe ids, in reference order
    only_other: tuple[int, ...]  # recipe ids, in the other ranking's order


@dataclass(frozen=True)
class QueryComparison(RankingComparison):
    query_id: str


def compare_rankings(reference: Sequence[RerankResult], other: Sequence[RerankResult]) -> RankingComparison:
    """Compare two rankings by recipe id; scores are not compared (D-16)."""
    reference_ids = [r.recipe_id for r in reference]
    other_ids = [r.recipe_id for r in other]
    only_reference = tuple(i for i in reference_ids if i not in set(other_ids))
    only_other = tuple(i for i in other_ids if i not in set(reference_ids))
    return RankingComparison(
        same_set=not only_reference and not only_other,
        same_order=reference_ids == other_ids,
        only_reference=only_reference,
        only_other=only_other,
    )


def compare_run(
    traces: Mapping[str, Mapping[str, Any]],
    texts: Mapping[int, str],
    reranker: Reranker,
    *,
    final_k: int,
    run_id: str = "rerank-compare",
    variant: str = "v1",
) -> list[QueryComparison]:
    """Rerank each reranked trace's stored candidates, in fused order, and compare with the stored order."""
    found: list[QueryComparison] = []
    for query_id, trace in traces.items():
        if trace.get("rerank") is None:
            continue
        docs = [(c["recipe_id"], texts[c["recipe_id"]]) for c in trace["candidates"]]
        outcome = reranker.rerank(
            trace["ranking_inputs"]["search_text"],
            docs,
            final_k,
            run_id=run_id,
            query_id=query_id,
            variant=variant,
        )
        reference = [RerankResult(r["recipe_id"], r["score"]) for r in trace["rerank"]]
        compared = compare_rankings(reference, outcome.results)
        found.append(QueryComparison(query_id=query_id, **asdict(compared)))
    return found


def _load_traces(conn: Connection, run_id: str, variant: str) -> dict[str, Mapping[str, Any]]:
    """The reranked traces of one variant in one run, by query id."""
    rows = conn.execute(SELECT_TRACES, (run_id, variant)).fetchall()
    traces = {row[0]: row[1] for row in rows if row[1].get("rerank") is not None}
    if not traces:
        raise EvalInputError(f"run {run_id} has no reranked traces for variant {variant}")
    return traces


def _load_texts(conn: Connection, traces: Mapping[str, Mapping[str, Any]]) -> dict[int, str]:
    ids = sorted({c["recipe_id"] for trace in traces.values() for c in trace["candidates"]})
    texts = {i: doc.text for i, doc in fetch_texts(conn, ids).items()}
    missing = [i for i in ids if i not in texts]
    if missing:
        raise EvalInputError(f"{len(missing)} stored candidates are not in the database ({missing[:3]}...)")
    return texts


def _discard(call: ModelCall) -> None:
    """Record nothing: these calls must not be added to the original run's `llm_calls`."""


def _build_reranker(settings: Settings, device: str) -> Reranker:
    chosen = settings.model_copy(update={"reranker_device": device, "reranker_dtype": DEVICE_DTYPES[device]})
    info = check_local_reranker(chosen)
    log.info("reranking with %s on %s (%s)", info.model_id, info.device_name, info.dtype)
    return LocalCrossEncoderReranker(chosen, recorder=_discard)


def _log_comparisons(found: Sequence[QueryComparison], run_id: str, variant: str) -> bool:
    """One line per query and a summary; True when every query has the same set."""
    for c in found:
        log.info(
            "run_id=%s variant=%s query_id=%s same_set=%s same_order=%s only_stored=%s only_now=%s",
            run_id, variant, c.query_id, c.same_set, c.same_order, c.only_reference, c.only_other,
        )  # fmt: skip
    different = sum(not c.same_set for c in found)
    reordered = sum(c.same_set and not c.same_order for c in found)
    log.info(
        "%d queries compared: %d with a different set, %d with only a different order",
        len(found), different, reordered,
    )  # fmt: skip
    return different == 0


def run_rerank_compare(args: argparse.Namespace, settings: Settings) -> bool:
    with connect(settings) as conn:
        traces = _load_traces(conn, args.run_id, args.variant)
        texts = _load_texts(conn, traces)
    reranker = _build_reranker(settings, args.device)
    found = compare_run(
        traces, texts, reranker, final_k=settings.final_k, run_id=args.run_id, variant=args.variant
    )
    return _log_comparisons(found, args.run_id, args.variant)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    parser = subparsers.add_parser(
        "rerank-compare", help="rerank a run's stored candidates again and compare the top 10 (offline)"
    )
    parser.add_argument("--run", dest="run_id", required=True, metavar="RUN_ID", help="the stored run")
    reranked = sorted(name for name, spec in VARIANTS.items() if spec.requires_reranker)
    parser.add_argument("--variant", required=True, choices=reranked, help="a reranked variant of that run")
    parser.add_argument(
        "--device", required=True, choices=sorted(DEVICE_DTYPES), help="cpu runs float32, cuda float16"
    )
    parser.set_defaults(run=run_rerank_compare)
