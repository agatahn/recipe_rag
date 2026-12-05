"""`recipes-search` with a reranked variant (005-local-reranker)."""

from __future__ import annotations

import json
import logging
import sys
import types
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from recipes_rag.config import Settings, get_settings
from recipes_rag.core.answer import Answer
from recipes_rag.core.embeddings.models import EmbeddingModel
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.pipeline import PipelineDeps
from recipes_rag.core.rerank import RerankOutcome, RerankResult
from recipes_rag.core.search import RecipeDoc, SearchHit
from recipes_rag.core.topics import load_topics
from recipes_rag.dictionary import load_dictionary
from recipes_rag.variants.cli import main, parse_args


def _fake_modules(monkeypatch: pytest.MonkeyPatch, *, cached: bool) -> None:
    hub = types.ModuleType("huggingface_hub")
    path = "/cache/m/snapshots/abc/config.json" if cached else None
    hub.try_to_load_from_cache = lambda *a, **k: path  # pyright: ignore[reportAttributeAccessIssue]
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(  # pyright: ignore[reportAttributeAccessIssue]
        is_available=lambda: True, get_device_name=lambda index=0: "Fake GPU"
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "torch", torch)


@pytest.fixture(autouse=True)
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr("recipes_rag.variants.cli.get_settings", lambda: get_settings(env_file=None))


class Search:
    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        return [SearchHit(i, i, None, 1 / (60 + i)) for i in (5, 6, 7)]

    def vector_top(self, model: EmbeddingModel, qvec: np.ndarray, k: int) -> list[SearchHit]:
        raise AssertionError("v1 does not use the V0 search")

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]:
        return {i: RecipeDoc(i, f"Title {i}", ("a",), ("b",), f"text {i}") for i in ids}


class Encoder:
    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        return np.zeros(1024, dtype=np.float32), None


class Parser:
    def parse(self, query: str, *, run_id: str, query_id: str, variant: str) -> ParsedQuery:
        return ParsedQuery(search_text="curry", keywords=["curry"])


class Reranker:
    def rerank(self, query, docs, top_n, *, run_id, query_id, variant) -> RerankOutcome:
        ranked = sorted(docs, key=lambda d: -d[0])
        return RerankOutcome(tuple(RerankResult(i, i / 10) for i, _ in ranked[:top_n]), truncated=1)


class Answerer:
    def answer(self, query, recipes, *, run_id, query_id, variant) -> Answer:
        return Answer("Make the first one.", 0, 1)


def fake_build(settings: Settings, specs, **_kwargs) -> PipelineDeps:
    return PipelineDeps(
        search=Search(),
        encoders={"titan": Encoder()},
        answerer=Answerer(),
        recorder=lambda call: None,
        settings=settings,
        dictionary=load_dictionary(),
        parser=Parser(),
        reranker=Reranker(),
        topics={t.name: t for t in load_topics()},
    )


def test_search_reranked_variant_failing_check_exit_1(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC-2.5: an unusable reranker ends `recipes-search` with exit 1 and one line naming the reason,
    before any dependency is built."""
    _fake_modules(monkeypatch, cached=False)

    def no_build(*args: Any, **kwargs: Any) -> PipelineDeps:
        raise AssertionError("nothing may be built when the check fails")

    with caplog.at_level(logging.ERROR):
        assert main(["vegan curry", "--variant", "v1"], build=no_build) == 1
    (record,) = [r for r in caplog.records if r.levelno >= logging.ERROR]
    message = record.getMessage()
    assert "\n" not in message
    assert "ettin" in message
    assert record.exc_info is None
    assert "Traceback" not in capsys.readouterr().err


def test_search_json_has_scores_and_truncated(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC-1.1, AC-1.4: `--json` shows the reranker scores and the truncation count."""
    _fake_modules(monkeypatch, cached=True)
    assert main(["vegan curry", "--variant", "v1", "--json"], build=fake_build) == 0
    trace = json.loads(capsys.readouterr().out)["trace"]
    assert [(r["recipe_id"], r["score"]) for r in trace["rerank"]] == [(7, 0.7), (6, 0.6), (5, 0.5)]
    assert trace["rerank_truncated"] == 1


def test_no_reranker_endpoint_option() -> None:
    """AC-4.1: the SageMaker endpoint option is gone."""
    with pytest.raises(SystemExit) as info:
        parse_args(["q", "--reranker-endpoint", "x"])
    assert info.value.code == 2
