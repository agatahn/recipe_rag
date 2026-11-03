"""The three embedding models (DP-001), their fixed prefixes, and the values encoders exchange.

Prefixes are constants so the index jobs and the variants embed documents and queries identically
(constitution IV); the README lists the same values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class EmbeddingModel:
    key: str
    model_id: str
    column: str
    dimension: int
    max_input_tokens: int
    document_prefix: str
    query_prefix: str


TITAN = EmbeddingModel(
    key="titan",
    model_id="amazon.titan-embed-text-v2:0",
    column="emb_titan",
    dimension=1024,
    max_input_tokens=8192,
    document_prefix="",
    query_prefix="",
)
BGE = EmbeddingModel(
    key="bge",
    model_id="BAAI/bge-small-en-v1.5",
    column="emb_bge",
    dimension=384,
    max_input_tokens=512,
    document_prefix="",
    query_prefix="Represent this sentence for searching relevant passages: ",
)
QWEN = EmbeddingModel(
    key="qwen",
    model_id="Qwen/Qwen3-Embedding-0.6B",
    column="emb_qwen",
    dimension=1024,
    max_input_tokens=32768,
    document_prefix="",
    query_prefix="Instruct: Given a recipe search request, retrieve recipes that satisfy it\nQuery: ",
)

MODELS: Mapping[str, EmbeddingModel] = MappingProxyType({m.key: m for m in (TITAN, BGE, QWEN)})


@dataclass(frozen=True)
class PendingRecipe:
    """A recipe that lacks a vector for some model; `text_md5` guards the later write."""

    id: int
    text: str
    text_md5: str


@dataclass(frozen=True)
class EmbeddingFailure:
    recipe_id: int
    reason: str


@dataclass(frozen=True)
class EncodedBatch:
    """Vectors for the recipes that succeeded, aligned by position; failures listed separately."""

    ids: tuple[int, ...]
    vectors: tuple[np.ndarray, ...]
    tokens: tuple[int | None, ...]
    failures: tuple[EmbeddingFailure, ...]
    text_md5s: tuple[str, ...]


class DocumentEncoder(Protocol):
    @property
    def model(self) -> EmbeddingModel: ...

    @property
    def revision(self) -> str | None: ...

    @property
    def device(self) -> str: ...

    def encode_documents(self, recipes: Sequence[PendingRecipe]) -> EncodedBatch: ...


class QueryEncoder(Protocol):
    @property
    def model(self) -> EmbeddingModel: ...

    def encode_query(self, query: str) -> np.ndarray: ...
