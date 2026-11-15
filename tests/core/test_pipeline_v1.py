"""The V1 path of `run_query` (T033): parse, map, check, strip, filter, fuse, rerank, answer."""

from __future__ import annotations

from dataclasses import replace

import pytest
from pipeline_fakes import PARSED, Rig

from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.pipeline import run_query
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.errors import ParserError, RerankerUnavailableError
from recipes_rag.variants.registry import VARIANTS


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
