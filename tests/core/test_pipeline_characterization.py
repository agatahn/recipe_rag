"""Characterization of `run_query` (006 WP-01, AC-4.1): outputs and traces before the V1 extraction.

The snapshot file was written once from the code before `core/retrieval.py` existed and is never
regenerated: a difference means the extraction changed variant behaviour. Timings are masked to
their keys, the only non-deterministic part of a trace.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pipeline_fakes import PARSED, Rig

from recipes_rag.core.answer import Answer
from recipes_rag.core.embeddings.models import EmbeddingModel
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.pipeline import PipelineDeps, QueryEncoder, run_query
from recipes_rag.core.search import SearchHit
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.errors import ConfigError, ModelCallError, ParserError, RerankerError
from recipes_rag.variants.registry import VARIANTS

SNAPSHOTS = Path(__file__).parent / "data" / "pipeline_snapshots.json"
QUERY = "vegan curry without peanuts"
IDS = list(range(100, 160))


class FailingEncoder:
    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        raise ModelCallError("titan throttled after retries")


class FailingReranker:
    def rerank(self, query, docs, top_n, *, run_id, query_id, variant):
        raise RerankerError("rerank timed out")


class ExplodingEncoders(Mapping[str, QueryEncoder]):
    """An encoder mapping whose access fails, as a Titan encoder without AWS credentials would."""

    def __getitem__(self, key: str) -> QueryEncoder:
        raise ConfigError("no AWS credentials resolve")

    def __iter__(self) -> Iterator[str]:
        return iter(["titan"])

    def __len__(self) -> int:
        return 1


class VectorSearch:
    """V0 search: cosine order over fixed ids."""

    def __init__(self, ids: Sequence[int]) -> None:
        self.ids = list(ids)

    def vector_top(self, model: EmbeddingModel, qvec: np.ndarray, k: int) -> list[SearchHit]:
        return [SearchHit(i, rank, None, 1.0 - rank / 100) for rank, i in enumerate(self.ids[:k], 1)]

    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        raise AssertionError("V0 never uses the hybrid search")

    def fetch_texts(self, ids: Sequence[int]):
        from recipes_rag.core.search import RecipeDoc

        return {i: RecipeDoc(i, f"R{i}", ("x",), ("y",), f"text {i}") for i in ids}


class PlainAnswerer:
    def answer(self, query, recipes, *, run_id, query_id, variant) -> Answer:
        return Answer("Try these.", 0, 3)


def _with(rig: Rig, **changes: Any) -> PipelineDeps:
    fields = {name: getattr(rig.deps, name) for name in PipelineDeps.__dataclass_fields__}
    fields.update(changes)
    return PipelineDeps(**fields)


def _run(variant: str, deps: PipelineDeps, override: ParsedQuery | None = None) -> dict[str, Any]:
    try:
        result = run_query(
            VARIANTS[variant], QUERY, deps, run_id="r", query_id="q", constraints_override=override
        )
    except Exception as exc:  # the cases that raise are part of the behaviour
        return {"raised": type(exc).__name__, "message": str(exc)}
    trace = result.trace.to_dict()
    trace["timings_ms"] = sorted(trace["timings_ms"])
    output = None if result.output is None else result.output.model_dump(mode="json")
    return json.loads(json.dumps({"output": output, "trace": trace}))


def _cases(dictionary: Dictionary) -> dict[str, Callable[[], dict[str, Any]]]:
    def rig(ids: Sequence[int] = IDS, parsed: ParsedQuery | Exception = PARSED) -> Rig:
        return Rig(dictionary, parsed, ids)

    contradiction = ParsedQuery(
        search_text="omelette", diets=[Diet.VEGAN], require_ingredients=["eggs"], exclude_ingredients=[]
    )
    v0 = rig()
    v0_deps = _with(v0, search=VectorSearch(IDS), answerer=PlainAnswerer())
    return {
        "v0_titan_ok": lambda: _run("v0_titan", v0_deps),
        "v0_titan_embed_failure": lambda: _run(
            "v0_titan", _with(v0, search=VectorSearch(IDS), encoders={"titan": FailingEncoder()})
        ),
        "v1_ok": lambda: _run("v1", rig().deps),
        "v1_oracle_ok": lambda: _run("v1_oracle", rig().deps, PARSED),
        "v1_no_filter_ok": lambda: _run("v1_no_filter", rig().deps),
        "v1_no_fts_ok": lambda: _run("v1_no_fts", rig().deps),
        "v1_no_rerank_ok": lambda: _run("v1_no_rerank", rig().deps),
        "v1_fewer_than_ten": lambda: _run("v1", rig([7, 5, 9]).deps),
        "v1_embed_failure": lambda: _run("v1", _with(rig(), encoders={"titan": FailingEncoder()})),
        "v1_rerank_failure": lambda: _run("v1", _with(rig(), reranker=FailingReranker())),
        "v1_reranker_missing": lambda: _run("v1", _with(rig(), reranker=None)),
        "v1_parser_error": lambda: _run("v1", rig(parsed=ParserError("bad json")).deps),
        "v1_contradiction_without_credentials": lambda: _run(
            "v1", _with(rig(parsed=contradiction), encoders=ExplodingEncoders())
        ),
        "v1_empty_filter": lambda: _run("v1", rig([]).deps),
        "v1_no_filter_empty_result": lambda: _run("v1_no_filter", rig([]).deps),
        "v1_topic_fallback": lambda: _run(
            "v1", rig(parsed=ParsedQuery(topic="soup", search_text="vegan", diets=[Diet.VEGAN])).deps
        ),
    }


CASE_NAMES = (
    "v0_titan_ok",
    "v0_titan_embed_failure",
    "v1_ok",
    "v1_oracle_ok",
    "v1_no_filter_ok",
    "v1_no_fts_ok",
    "v1_no_rerank_ok",
    "v1_fewer_than_ten",
    "v1_embed_failure",
    "v1_rerank_failure",
    "v1_reranker_missing",
    "v1_parser_error",
    "v1_contradiction_without_credentials",
    "v1_empty_filter",
    "v1_no_filter_empty_result",
    "v1_topic_fallback",
)


def record_snapshots(dictionary: Dictionary, path: Path = SNAPSHOTS) -> None:
    """Write the snapshot file. Run once, on the code before the extraction; never from a test."""
    cases = _cases(dictionary)
    data = {name: cases[name]() for name in CASE_NAMES}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


@pytest.mark.parametrize("name", CASE_NAMES)
def test_run_query_matches_snapshot(dictionary: Dictionary, name: str) -> None:
    """AC-4.1: every variant family, including the error paths, returns exactly what it returned
    before the V1 steps moved into `core/retrieval.py`."""
    expected = json.loads(SNAPSHOTS.read_text(encoding="utf-8"))
    assert set(expected) == set(CASE_NAMES)
    assert _cases(dictionary)[name]() == expected[name]
