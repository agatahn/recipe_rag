"""`ReportInputs` built from the hand-computed metrics fixture (T069)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from metrics_fixtures import (
    F1,
    F2,
    F3,
    JUDGED,
    JUDGED_POOL,
    QUERIES,
    QUESTIONS,
    RESULTS,
)

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.eval.metrics.costs import RerankerSessionRow
from recipes_rag.eval.metrics.report import ReportInputs
from recipes_rag.eval.metrics.stats import PrimarySpec

PRIMARIES = (
    PrimarySpec("G1", ("v1", "v0_titan"), "strict combined P@10", "greater"),
    PrimarySpec("G2", ("v1", "v1_no_filter"), "violations@10", "less"),
)

TITLES = {101: "Lemon Soup of the Evening", 102: "Hidden Tofu Curry"}


def _trace(total: int, search: int, **extra: Any) -> dict[str, Any]:
    return {
        "parse": None,
        "mapping": None,
        "refusal": None,
        "timings_ms": {"total": total, "search": search},
        "retried_calls": 0,
        "error": None,
        **extra,
    }


def _v1_trace(total: int, *, entries: list[str]) -> dict[str, Any]:
    return _trace(
        total,
        12,
        parse={"diets": ["vegan"], "topic": None, "search_text": "soup", "keywords": ["soup"]},
        mapping={
            "exclude": {"entries": entries, "unmapped": []},
            "require": {"entries": [], "unmapped": []},
        },
    )


def traces() -> dict[tuple[str, str], dict[str, Any]]:
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for row in RESULTS:
        found[(row.variant, row.query_id)] = (
            _v1_trace(900, entries=[]) if row.variant == "v1" else _trace(120, 20)
        )
    return found


def tags_for_everything() -> dict[int, RecipeTags]:
    ids = {r for row in RESULTS for r in row.recipe_ids} | {r for ids in JUDGED_POOL.values() for r in ids}
    return {i: RecipeTags(i, frozenset(), frozenset(), frozenset({Diet.VEGAN})) for i in ids}


def report_inputs(dictionary: Dictionary, **overrides: Any) -> ReportInputs:
    inputs = ReportInputs(
        run_ids=("test-aaaa1111-bbbb2222",),
        split="test",
        queries=QUERIES,
        results=RESULTS,
        traces=traces(),
        judged=JUDGED,
        questions=QUESTIONS,
        pool={F1: [901, 902, 903], F2: [301, 305], F3: [501]},
        tags=tags_for_everything(),
        dictionary=dictionary,
        primaries=PRIMARIES,
        llm_cost_rows=[("v1", 0.2), ("v0_titan", 0.001)],
        sessions=[RerankerSessionRow("s1", uptime_s=3600, cost_usd=4.75, rerank_calls=50)],
        storage_bytes={"titan": 205_000_000, "bge": 51_000_000},
        embedding_runs=(),
        fingerprint="sha256:abc",
        eval_freeze="eval-freeze-1",
        variant_freeze="variants-freeze-1",
        dev_run_count=7,
        environment="the author's laptop: local database, bge and Qwen on its GPU, cloud calls to eu-north-1",
        price_source="price list",
        price_date="2026-11-14",
        titles=TITLES,
    )
    return replace(inputs, **overrides)
