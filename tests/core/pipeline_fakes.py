"""Fakes for the V1 pipeline tests: encoder, search, parser, reranker, answerer and a rig wiring them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from recipes_rag.config import get_settings
from recipes_rag.core.answer import Answer
from recipes_rag.core.embeddings.models import EmbeddingModel
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.pipeline import PipelineDeps
from recipes_rag.core.rerank import RerankOutcome, RerankResult
from recipes_rag.core.search import RecipeDoc, SearchHit
from recipes_rag.core.topics import load_topics
from recipes_rag.dictionary import Dictionary, Diet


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

    def rerank(self, query, docs, top_n, *, run_id, query_id, variant) -> RerankOutcome:
        self.calls.append((query, [i for i, _ in docs], top_n))
        ranked = sorted(docs, key=lambda d: d[0])  # a visible reordering: ascending id
        results = tuple(RerankResult(i, 1 - n / 100) for n, (i, _) in enumerate(ranked[:top_n]))
        return RerankOutcome(results=results, truncated=0)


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
