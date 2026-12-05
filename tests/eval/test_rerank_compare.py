"""`recipes-eval rerank-compare`: stored candidates reranked again and compared (005-local-reranker)."""

from __future__ import annotations

from typing import Any

from recipes_rag.eval.runs.rerank_compare import compare_rankings, compare_run

from recipes_rag.core.rerank import RerankOutcome, RerankResult
from recipes_rag.eval import cli


def ranking(*ids: int) -> tuple[RerankResult, ...]:
    return tuple(RerankResult(i, 1.0 - n / 100) for n, i in enumerate(ids))


def trace(candidates: list[int], reranked: list[int] | None, search_text: str = "soup") -> dict[str, Any]:
    return {
        "ranking_inputs": {"search_text": search_text},
        "candidates": [{"recipe_id": i} for i in candidates],
        "rerank": None
        if reranked is None
        else [{"recipe_id": i, "score": 1.0 - n / 100} for n, i in enumerate(reranked)],
    }


class Reranker:
    """Orders by a fixed table; records what it was asked."""

    def __init__(self, order: dict[str, list[int]]) -> None:
        self.order = order
        self.calls: list[tuple[str, list[tuple[int, str]], int]] = []

    def rerank(self, query, docs, top_n, *, run_id, query_id, variant) -> RerankOutcome:
        self.calls.append((query, list(docs), top_n))
        return RerankOutcome(ranking(*self.order[query_id][:top_n]), truncated=0)


def test_compare_same_set_order_tolerance() -> None:
    """AC-1.8 (relaxed by D-16): the same set of recipes passes; a different order is reported, not
    failed."""
    same = compare_rankings(ranking(1, 2, 3), ranking(1, 2, 3))
    assert (same.same_set, same.same_order) == (True, True)
    swapped = compare_rankings(ranking(1, 2, 3), ranking(2, 1, 3))
    assert (swapped.same_set, swapped.same_order) == (True, False)
    assert (swapped.only_reference, swapped.only_other) == ((), ())


def test_compare_reports_differences() -> None:
    """AC-5.3, AC-1.8: per query, a recipe in only one ranking is named; the reranker gets the stored
    search text and candidates in fused order; unreranked traces are skipped."""
    reranker = Reranker({"q1": [3, 2, 1], "q2": [9, 4]})
    traces = {
        "q1": trace([1, 2, 3], [3, 2, 1], "tomato soup"),
        "q2": trace([4, 8, 9], [9, 8]),
        "q3": trace([5], None),
    }
    texts = {i: f"text {i}" for i in range(1, 10)}
    found = {c.query_id: c for c in compare_run(traces, texts, reranker, final_k=10)}
    assert set(found) == {"q1", "q2"}
    assert (found["q1"].same_set, found["q1"].same_order) == (True, True)
    assert found["q2"].same_set is False
    assert (found["q2"].only_reference, found["q2"].only_other) == ((8,), (4,))
    query, docs, top_n = reranker.calls[0]
    assert (query, docs, top_n) == ("tomato soup", [(1, "text 1"), (2, "text 2"), (3, "text 3")], 10)


def test_rerank_compare_arguments() -> None:
    """AC-1.8: `recipes-eval rerank-compare --run RUN_ID --variant v1 --device cpu`."""
    args = cli.build_parser().parse_args(
        ["rerank-compare", "--run", "dev-x", "--variant", "v1", "--device", "cpu"]
    )
    assert (args.run_id, args.variant, args.device) == ("dev-x", "v1", "cpu")
