"""The V0 path of `run_query` (T018): raw query, one embedding, cosine order, no constraint logic."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

import numpy as np
import pytest

from recipes_rag.config import get_settings
from recipes_rag.core.answer import Answer
from recipes_rag.core.embeddings.models import BGE, QWEN, TITAN, EmbeddingModel
from recipes_rag.core.embeddings.titan import cost_usd
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.pipeline import PipelineDeps, run_query
from recipes_rag.core.search import RecipeDoc, SearchHit
from recipes_rag.errors import ModelCallError
from recipes_rag.variants.registry import VARIANTS


class FakeEncoder:
    def __init__(self, model: EmbeddingModel, tokens: int | None) -> None:
        self.model, self.tokens = model, tokens
        self.seen: list[str] = []

    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        self.seen.append(self.model.query_prefix + query)
        return np.zeros(self.model.dimension, dtype=np.float32), self.tokens


class FakeSearch:
    def __init__(self, ids: Sequence[int]) -> None:
        self.ids = list(ids)
        self.calls: list[tuple[str, int]] = []

    def vector_top(self, model: EmbeddingModel, qvec: np.ndarray, k: int) -> list[SearchHit]:
        self.calls.append((model.key, k))
        return [SearchHit(i, rank, None, 1.0 - rank / 100) for rank, i in enumerate(self.ids[:k], 1)]

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]:
        return {i: RecipeDoc(i, f"R{i}", ("x",), ("y",), "t") for i in ids}


class FakeAnswerer:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.received: list[tuple[str, list[int]]] = []

    def answer(self, query, recipes, *, run_id, query_id, variant) -> Answer:
        if self.error:
            raise self.error
        self.received.append((query, [r.id for r in recipes]))
        return Answer(text="Here you go.", retries=1, latency_ms=5)


def deps_for(
    model: EmbeddingModel, tokens: int | None, search: FakeSearch, answerer: FakeAnswerer | None = None
) -> tuple[PipelineDeps, FakeEncoder, list[ModelCall], FakeAnswerer]:
    calls: list[ModelCall] = []
    encoder = FakeEncoder(model, tokens)
    fake_answerer = answerer or FakeAnswerer()
    deps = PipelineDeps(
        search=search,
        encoders={model.key: encoder},
        answerer=fake_answerer,
        recorder=calls.append,
        settings=get_settings(env_file=None),
    )
    return deps, encoder, calls, fake_answerer


IDS = [40, 30, 20, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]


def test_v0_returns_the_search_order_with_status_ok() -> None:
    search = FakeSearch(IDS)
    deps, encoder, _, answerer = deps_for(TITAN, 12, search)
    result = run_query(VARIANTS["v0_titan"], "vegan curry no peanuts", deps, run_id="r", query_id="q")
    assert result.output is not None
    assert result.output.recipe_ids == IDS[:10]
    assert (result.output.status, result.output.answer) == ("ok", "Here you go.")
    assert encoder.seen == ["vegan curry no peanuts"]  # the raw query, negation and all
    assert search.calls == [("titan", 10)]
    assert answerer.received[0] == ("vegan curry no peanuts", IDS[:10])
    trace = result.trace
    assert set(trace.timings_ms) == {"total", "embed", "search", "answer"}
    assert [c["recipe_id"] for c in trace.candidates] == IDS[:10]
    assert trace.refusal is None
    assert trace.parse is None
    assert trace.rerank is None
    assert trace.retried_calls == 1


@pytest.mark.parametrize(
    ("variant", "model"),
    [("v0_bge", BGE), ("v0_qwen", QWEN)],
)
def test_query_prefix_is_the_registered_one(variant: str, model: EmbeddingModel) -> None:
    deps, encoder, _, _ = deps_for(model, None, FakeSearch(IDS))
    run_query(VARIANTS[variant], "soup", deps, run_id="r", query_id="q")
    assert model.query_prefix
    assert encoder.seen == [model.query_prefix + "soup"]


def test_titan_embedding_is_recorded_with_tokens_and_cost() -> None:
    deps, _, calls, _ = deps_for(TITAN, 12, FakeSearch(IDS))
    run_query(VARIANTS["v0_titan"], "soup", deps, run_id="r", query_id="q")
    (embed,) = [c for c in calls if c.step == "embed"]
    assert (embed.backend, embed.tokens_in, embed.variant) == ("bedrock", 12, "v0_titan")
    assert embed.model == TITAN.model_id
    assert embed.cost_usd == Decimal(str(cost_usd(12))).quantize(Decimal("0.000001"))


@pytest.mark.parametrize(("variant", "model"), [("v0_bge", BGE), ("v0_qwen", QWEN)])
def test_local_embedding_is_recorded_as_free(variant: str, model: EmbeddingModel) -> None:
    deps, _, calls, _ = deps_for(model, None, FakeSearch(IDS))
    run_query(VARIANTS[variant], "soup", deps, run_id="r", query_id="q")
    (embed,) = [c for c in calls if c.step == "embed"]
    assert (embed.backend, embed.cost_usd, embed.tokens_in) == ("local", Decimal(0), None)
    assert embed.latency_ms is not None


def test_no_hits_still_answers_ok_without_calling_the_model() -> None:
    deps, _, _, answerer = deps_for(TITAN, 3, FakeSearch([]))
    result = run_query(VARIANTS["v0_titan"], "soup", deps, run_id="r", query_id="q")
    assert result.output is not None
    assert (result.output.recipe_ids, result.output.status) == ([], "ok")
    assert answerer.received == []


def test_a_failed_answer_is_an_error_trace_not_an_output() -> None:
    deps, _, _, _ = deps_for(TITAN, 3, FakeSearch(IDS), FakeAnswerer(ModelCallError("answer: boom")))
    result = run_query(VARIANTS["v0_titan"], "soup", deps, run_id="r", query_id="q")
    assert result.output is None
    assert result.trace.error is not None
    assert "boom" in result.trace.error


def test_a_v1_variant_is_not_run_by_the_v0_path() -> None:
    deps, _, _, _ = deps_for(TITAN, 3, FakeSearch(IDS))
    with pytest.raises(NotImplementedError):
        run_query(VARIANTS["v1"], "soup", deps, run_id="r", query_id="q")
