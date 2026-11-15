"""The control variants (T041): flags over the V1 code, each differing in exactly one step."""

from __future__ import annotations

from typing import Any

import pytest
from pipeline_fakes import PARSED, Rig

from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.pipeline import run_query
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.variants.registry import VARIANTS

QUERY = "vegan curry without peanuts"
IDS = list(range(100, 160))


def run(name: str, rig: Rig, **kwargs: Any):
    return run_query(VARIANTS[name], QUERY, rig.deps, run_id="r", query_id="q", **kwargs)


def search_args(rig: Rig) -> dict[str, Any]:
    (call,) = rig.search.hybrid_calls
    return call


@pytest.fixture
def rig(dictionary: Dictionary) -> Rig:
    return Rig(dictionary, PARSED, IDS)


def test_no_rerank_returns_the_fusion_order_without_a_reranker_call(rig: Rig) -> None:
    result = run(
        "v1_no_rerank",
        rig,
    )
    assert result.output is not None
    assert result.output.recipe_ids == IDS[:10]
    assert rig.reranker.calls == []
    assert result.trace.rerank is None
    assert "rerank" not in result.trace.timings_ms


def test_no_fts_turns_the_full_text_channel_off_and_still_reranks(rig: Rig) -> None:
    result = run("v1_no_fts", rig)
    assert search_args(rig)["use_fts"] is False
    assert len(rig.reranker.calls) == 1
    assert result.trace.rerank is not None


def test_no_filter_searches_without_constraints(rig: Rig) -> None:
    result = run("v1_no_filter", rig)
    assert search_args(rig)["constraints"] is None
    assert result.output is not None
    assert result.output.status == "ok"
    # the ranking inputs are still stripped: the parse is the same
    assert rig.encoder.seen == ["curry"]


def test_no_filter_still_refuses_a_contradiction(dictionary: Dictionary) -> None:
    parsed = ParsedQuery(search_text="omelette", diets=[Diet.VEGAN], require_ingredients=["eggs"])
    rig = Rig(dictionary, parsed, IDS)
    result = run("v1_no_filter", rig)
    assert result.output is not None
    assert (result.output.status, result.trace.refusal) == ("refused", "contradiction")
    assert rig.search.hybrid_calls == []


def test_no_filter_never_refuses_for_an_empty_result(dictionary: Dictionary) -> None:
    rig = Rig(dictionary, PARSED, [])
    result = run("v1_no_filter", rig)
    assert result.output is not None
    assert (result.output.status, result.trace.refusal) == ("ok", None)
    assert result.output.recipe_ids == []


def test_oracle_needs_the_override_and_makes_no_parse_call(rig: Rig) -> None:
    with pytest.raises(ValueError, match="override"):
        run("v1_oracle", rig)
    for name in ("v1", "v1_no_rerank", "v1_no_fts", "v1_no_filter"):
        with pytest.raises(ValueError, match="override"):
            run(name, rig, constraints_override=PARSED)
    result = run("v1_oracle", rig, constraints_override=PARSED)
    assert result.output is not None
    assert rig.parser.calls == 0
    assert result.trace.parse == PARSED.model_dump(mode="json")


def test_every_control_shares_the_unchanged_steps_with_v1(dictionary: Dictionary) -> None:
    reference = Rig(dictionary, PARSED, IDS)
    base = run("v1", reference)
    base_args = search_args(reference)

    expectations = {
        "v1_no_rerank": {},
        "v1_oracle": {},
        "v1_no_fts": {"use_fts": False},
        "v1_no_filter": {"constraints": None},
    }
    for name, changed in expectations.items():
        rig = Rig(dictionary, PARSED, IDS)
        override = PARSED if name == "v1_oracle" else None
        result = run(name, rig, constraints_override=override)
        args = search_args(rig)
        assert {k: v for k, v in args.items() if k not in changed and k != "qvec"} == {
            k: v for k, v in base_args.items() if k not in changed and k != "qvec"
        }, name
        for key, value in changed.items():
            assert args[key] == value, name
        assert result.trace.candidates == base.trace.candidates, name  # same fake search, same fusion
        assert result.trace.mapping == base.trace.mapping, name
        assert result.trace.ranking_inputs == base.trace.ranking_inputs, name
        assert rig.encoder.seen == reference.encoder.seen, name
