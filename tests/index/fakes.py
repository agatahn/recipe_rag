"""In-memory stand-ins for the vector store and an encoder, shared by job and CLI tests."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from recipes_rag.core.embeddings import EmbeddingFailure, EmbeddingModel, EncodedBatch, PendingRecipe


def fake_vector(text: str, dimension: int) -> np.ndarray:
    seed = zlib.crc32(text.encode("utf-8"))
    return np.random.default_rng(seed).standard_normal(dimension).astype(np.float32)


@dataclass
class InMemoryStore:
    """Rows are (id, text); `stale_ids` simulate a text change between fetch and write."""

    texts: dict[int, str]
    vectors: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)
    stale_ids: frozenset[int] = frozenset()
    writes: int = 0
    tokens: dict[int, int] = field(default_factory=dict)

    def _column(self, model: EmbeddingModel) -> dict[int, np.ndarray]:
        return self.vectors.setdefault(model.column, {})

    def count_total(self) -> int:
        return len(self.texts)

    def count_pending(self, model: EmbeddingModel) -> int:
        return len(self.texts) - len(self._column(model))

    def fetch_pending(
        self, model: EmbeddingModel, limit: int, after_id: int | None = None
    ) -> tuple[PendingRecipe, ...]:
        done = self._column(model)
        ids = [i for i in sorted(self.texts) if i not in done and (after_id is None or i > after_id)]
        return tuple(PendingRecipe(i, self.texts[i], f"md5-{i}") for i in ids[:limit])

    def fetch_sample(self, n: int) -> tuple[PendingRecipe, ...]:
        ids = sorted(self.texts, key=lambda i: zlib.crc32(str(i).encode()))[:n]
        return tuple(PendingRecipe(i, self.texts[i], f"md5-{i}") for i in ids)

    def all_texts(self) -> tuple[str, ...]:
        return tuple(self.texts[i] for i in sorted(self.texts))

    def sum_titan_tokens(self) -> int:
        return sum(self.tokens.values())

    def write_vectors(self, model: EmbeddingModel, batch: EncodedBatch) -> int:
        self.writes += 1
        column = self._column(model)
        written = 0
        for recipe_id, vector, tokens in zip(batch.ids, batch.vectors, batch.tokens, strict=True):
            if recipe_id in self.stale_ids:
                continue
            column[recipe_id] = vector
            if model.key == "titan" and tokens is not None:
                self.tokens[recipe_id] = tokens
            written += 1
        return written


@dataclass
class FakeEncoder:
    """Embeds deterministically; `fail_ids` fail permanently, `explode_on_call` raises mid-run."""

    model: EmbeddingModel
    fail_ids: frozenset[int] = frozenset()
    explode_on_call: int | None = None
    calls: list[tuple[int, ...]] = field(default_factory=list)

    @property
    def revision(self) -> str | None:
        return "fake-rev"

    @property
    def device(self) -> str:
        return "cpu"

    def encode_documents(self, recipes: Sequence[PendingRecipe]) -> EncodedBatch:
        self.calls.append(tuple(r.id for r in recipes))
        if self.explode_on_call is not None and len(self.calls) == self.explode_on_call:
            raise KeyboardInterrupt
        ok = [r for r in recipes if r.id not in self.fail_ids]
        return EncodedBatch(
            ids=tuple(r.id for r in ok),
            vectors=tuple(fake_vector(r.text, self.model.dimension) for r in ok),
            tokens=tuple(len(r.text.split()) for r in ok),
            failures=tuple(
                EmbeddingFailure(r.id, "ValidationException: too long")
                for r in recipes
                if r.id in self.fail_ids
            ),
            text_md5s=tuple(r.text_md5 for r in ok),
        )
