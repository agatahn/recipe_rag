"""The V1 path of `run_query` (T033): parse, map, check, strip, filter, fuse, rerank, answer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from recipes_rag.config import get_settings
from recipes_rag.core.answer import Answer
from recipes_rag.core.embeddings.models import EmbeddingModel
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.pipeline import PipelineDeps, run_query
from recipes_rag.core.rerank import RerankResult
from recipes_rag.core.search import RecipeDoc, SearchHit
from recipes_rag.core.topics import load_topics
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.errors import ParserError, RerankerUnavailableError
from recipes_rag.variants.registry import VARIANTS


class Encoder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        self.seen.append(query)
        return np.zeros(1024, dtype=np.float32), 6


class Search:
    def __init__(self, ids: Sequence[int]) -> None:
        self.ids = list(ids)
        self.hybrid_calls: list[dict[str, Any]] = []
        self.order: list[str] = []

    def vector_top(self, model: EmbeddingModel, qvec: np.ndarray, k: int) -> list[SearchHit]:
        raise AssertionError("V1 never uses the V0 search")

    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        self.order.append("search")
        self.hybrid_calls.append(kwargs)
        return [SearchHit(i, rank, None, 1 / (60 + rank)) for rank, i in enumerate(self.ids, 1)]

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]:
        return {i: RecipeDoc(i, f"R{i}", ("x",), ("y",), f"text {i}") for i in ids}


class Parser:
    def __init__(self, parsed: ParsedQuery | Exception) -> None:
        self.parsed = parsed
        self.calls = 0

    def parse(self, query: str, *, run_id: str, query_id: str, variant: str) -> ParsedQuery:
        self.calls += 1
        if isinstance(self.parsed, Exception):
            raise self.parsed
        return self.parsed


class Reranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[int], int]] = []

    def rerank(self, query, docs, top_n, *, run_id, query_id, variant) -> list[RerankResult]:
        self.calls.append((query, [i for i, _ in docs], top_n))
        ranked = sorted(docs, key=lambda d: d[0])  # a visible reordering: ascending id
        return [RerankResult(i, 1 - n / 100) for n, (i, _) in enumerate(ranked[:top_n])]


class Answerer:
    def __init__(self) -> None:
        self.received: list[tuple[str, list[int]]] = []

    def answer(self, query, recipes, *, run_id, query_id, variant) -> Answer:
        self.received.append((query, [r.id for r in recipes]))
        return Answer("Try these.", 0, 3)


PARSED = ParsedQuery(
    topic="curry",
    search_text="vegan curry without peanuts",
    keywords=["curry", "peanuts"],
    diets=[Diet.VEGAN],
    exclude_ingredients=["peanuts"],
)


class Rig:
    def __init__(self, dictionary: Dictionary, parsed: ParsedQuery | Exception, ids: Sequence[int]) -> None:
        self.encoder = Encoder()
        self.search = Search(ids)
        self.parser = Parser(parsed)
        self.reranker = Reranker()
        self.answerer = Answerer()
        self.calls: list[ModelCall] = []
        self.deps = PipelineDeps(
            search=self.search,
            encoders={"titan": self.encoder},
            answerer=self.answerer,
            recorder=self.calls.append,
            settings=get_settings(env_file=None),
            dictionary=dictionary,
            parser=self.parser,
            reranker=self.reranker,
            topics={t.name: t for t in load_topics()},
        )


@pytest.fixture
def rig(dictionary: Dictionary) -> Rig:
    return Rig(dictionary, PARSED, list(range(100, 160)))


def test_the_full_order_ends_in_the_reranked_top_ten(rig: Rig) -> None:
    result = run_query(VARIANTS["v1"], "vegan curry without peanuts", rig.deps, run_id="r", query_id="q")
    assert result.output is not None
    fused_ids = list(range(100, 160))
    assert result.output.recipe_ids == sorted(fused_ids)[:10]  # reranker order, not fusion order
    assert result.output.status == "ok"
    # ranking inputs are stripped: no diet word, no excluded ingredient, no negator
    assert rig.encoder.seen == ["curry"]
    (call,) = rig.search.hybrid_calls
    assert call["keywords_query"] == '"curry"'
    assert call["constraints"].diets == frozenset({Diet.VEGAN})
    assert call["constraints"].exclude == frozenset({"peanut"})
    assert (call["use_fts"], call["depth"], call["rrf_k"], call["fused"]) == (True, 50, 60, 50)
    query, doc_ids, top_n = rig.reranker.calls[0]
    assert (query, doc_ids[:2], top_n) == ("curry", [100, 101], 10)
    assert rig.answerer.received[0][0] == "vegan curry without peanuts"  # the answer sees the raw query


def test_steps_are_recorded_in_the_trace_and_calls(rig: Rig) -> None:
    result = run_query(VARIANTS["v1"], "vegan curry without peanuts", rig.deps, run_id="r", query_id="q")
    trace = result.trace
    assert trace.parse is not None
    assert trace.parse["diets"] == ["vegan"]
    assert trace.mapping is not None
    assert trace.mapping["exclude"]["entries"] == ["peanut"]
    assert trace.ranking_inputs is not None
    assert {"vegan", "peanuts"} <= set(trace.ranking_inputs["removed"])
    assert trace.conflicts == ()
    assert trace.refusal is None
    assert trace.rerank is not None
    assert len(trace.rerank) == 10
    assert {"total", "parse", "embed", "search", "rerank", "answer"} == set(trace.timings_ms)
    assert [c.step for c in rig.calls] == [
        "embed"
    ]  # parse, rerank and answer calls come from their own steps


def test_a_contradiction_refuses_without_search_or_answer(dictionary: Dictionary) -> None:
    parsed = ParsedQuery(
        search_text="omelette", diets=[Diet.VEGAN], require_ingredients=["eggs"], exclude_ingredients=[]
    )
    rig = Rig(dictionary, parsed, [1, 2, 3])
    result = run_query(VARIANTS["v1"], "vegan omelette with eggs", rig.deps, run_id="r", query_id="q")
    assert result.output is not None
    assert (result.output.status, result.output.recipe_ids) == ("refused", [])
    assert "vegan excludes egg" in result.output.answer
    assert result.trace.refusal == "contradiction"
    assert result.trace.conflicts
    assert rig.search.hybrid_calls == []
    assert rig.encoder.seen == []
    assert rig.answerer.received == []


def test_an_empty_filter_refuses_with_the_constraints_named(dictionary: Dictionary) -> None:
    rig = Rig(dictionary, PARSED, [])
    result = run_query(VARIANTS["v1"], "vegan curry without peanuts", rig.deps, run_id="r", query_id="q")
    assert result.output is not None
    assert (result.output.status, result.output.recipe_ids) == ("refused", [])
    assert "vegan" in result.output.answer
    assert "peanut" in result.output.answer
    assert result.trace.refusal == "empty_filter"
    assert rig.reranker.calls == []
    assert rig.answerer.received == []


def test_fewer_than_ten_candidates_are_returned_without_padding(dictionary: Dictionary) -> None:
    rig = Rig(dictionary, PARSED, [7, 5, 9])
    result = run_query(VARIANTS["v1"], "vegan curry without peanuts", rig.deps, run_id="r", query_id="q")
    assert result.output is not None
    assert result.output.recipe_ids == [5, 7, 9]  # the reranker's order
    assert result.output.status == "ok"


def test_a_parser_error_is_an_error_trace_without_output(dictionary: Dictionary) -> None:
    rig = Rig(dictionary, ParserError("bad json"), [1])
    result = run_query(VARIANTS["v1"], "q", rig.deps, run_id="r", query_id="q")
    assert result.output is None
    assert result.trace.error is not None
    assert "bad json" in result.trace.error
    assert rig.search.hybrid_calls == []


def test_an_empty_search_text_falls_back_to_the_topic_phrase(dictionary: Dictionary) -> None:
    parsed = ParsedQuery(topic="soup", search_text="vegan", diets=[Diet.VEGAN])
    rig = Rig(dictionary, parsed, [1, 2])
    run_query(VARIANTS["v1"], "vegan soup", rig.deps, run_id="r", query_id="q")
    assert rig.encoder.seen == ["soup"]


def test_the_oracle_override_is_required_exactly_for_the_oracle(dictionary: Dictionary) -> None:
    rig = Rig(dictionary, PARSED, [1, 2])
    with pytest.raises(ValueError, match="override"):
        run_query(VARIANTS["v1_oracle"], "q", rig.deps, run_id="r", query_id="q")
    with pytest.raises(ValueError, match="override"):
        run_query(VARIANTS["v1"], "q", rig.deps, run_id="r", query_id="q", constraints_override=PARSED)


def test_the_reranker_is_required_for_a_reranked_variant(dictionary: Dictionary) -> None:
    rig = Rig(dictionary, PARSED, [1, 2])
    deps = replace(rig.deps, reranker=None)
    with pytest.raises(RerankerUnavailableError):
        run_query(VARIANTS["v1"], "q", deps, run_id="r", query_id="q")
