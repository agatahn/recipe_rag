"""Where embedding jobs read pending recipes and write vectors.

Column names come only from the `MODELS` registry and are composed with `sql.Identifier`. A write
succeeds only while `text_md5` still matches the text the vector was computed from (data-model I2).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from psycopg import Connection, sql

from recipes_rag.core.embeddings import MODELS, EmbeddingModel, EncodedBatch, PendingRecipe


class VectorStore(Protocol):
    def count_total(self) -> int: ...

    def count_pending(self, model: EmbeddingModel) -> int: ...

    def fetch_pending(
        self, model: EmbeddingModel, limit: int, after_id: int | None = None
    ) -> tuple[PendingRecipe, ...]: ...

    def fetch_sample(self, n: int) -> tuple[PendingRecipe, ...]: ...

    def all_texts(self) -> tuple[str, ...]: ...

    def sum_titan_tokens(self) -> int: ...

    def write_vectors(self, model: EmbeddingModel, batch: EncodedBatch) -> int: ...


def _column(model: EmbeddingModel) -> sql.Identifier:
    if MODELS.get(model.key) != model:
        raise ValueError(f"unknown embedding model {model.key!r}")
    return sql.Identifier(model.column)


class PostgresVectorStore:
    """`VectorStore` over the `recipes` table; the connection must have pgvector types registered."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def count_total(self) -> int:
        return self._scalar(sql.SQL("SELECT count(*) FROM recipes"))

    def count_pending(self, model: EmbeddingModel) -> int:
        query = sql.SQL("SELECT count(*) FROM recipes WHERE {} IS NULL").format(_column(model))
        return self._scalar(query)

    def fetch_pending(
        self, model: EmbeddingModel, limit: int, after_id: int | None = None
    ) -> tuple[PendingRecipe, ...]:
        query = sql.SQL(
            "SELECT id, text, text_md5 FROM recipes WHERE {} IS NULL AND id > %s ORDER BY id LIMIT %s"
        ).format(_column(model))
        return self._fetch(query, (-1 if after_id is None else after_id, limit))

    def fetch_sample(self, n: int) -> tuple[PendingRecipe, ...]:
        """A fixed pseudo-random sample, representative of text lengths, for benchmarks."""
        query = sql.SQL("SELECT id, text, text_md5 FROM recipes ORDER BY md5(id::text) LIMIT %s")
        return self._fetch(query, (n,))

    def all_texts(self) -> tuple[str, ...]:
        rows = self._conn.execute("SELECT text FROM recipes ORDER BY id").fetchall()
        self._conn.commit()
        return tuple(str(r[0]) for r in rows)

    def sum_titan_tokens(self) -> int:
        return self._scalar(sql.SQL("SELECT coalesce(sum(emb_titan_tokens), 0) FROM recipes"))

    def write_vectors(self, model: EmbeddingModel, batch: EncodedBatch) -> int:
        """Store a batch in one transaction; returns rows written (stale rows are skipped)."""
        if not batch.ids:
            return 0
        rows = [
            (np.asarray(vector, dtype=np.float32), tokens, recipe_id, md5)
            for recipe_id, vector, tokens, md5 in zip(
                batch.ids, batch.vectors, batch.tokens, batch.text_md5s, strict=True
            )
        ]
        column = _column(model)
        if model.key == "titan":
            query = sql.SQL(
                "UPDATE recipes SET {} = %s, emb_titan_tokens = %s WHERE id = %s AND text_md5 = %s"
            ).format(column)
            params = rows
        else:
            query = sql.SQL("UPDATE recipes SET {} = %s WHERE id = %s AND text_md5 = %s").format(column)
            params = [(vector, recipe_id, md5) for vector, _, recipe_id, md5 in rows]
        written = 0
        with self._conn.transaction(), self._conn.cursor() as cur:
            for row in params:
                cur.execute(query, row)
                written += cur.rowcount
        return written

    def _scalar(self, query: sql.SQL | sql.Composed) -> int:
        row = self._conn.execute(query).fetchone()
        self._conn.commit()
        return int(row[0]) if row else 0

    def _fetch(self, query: sql.SQL | sql.Composed, params: tuple[int, ...]) -> tuple[PendingRecipe, ...]:
        rows = self._conn.execute(query, params).fetchall()
        self._conn.commit()
        return tuple(PendingRecipe(int(r[0]), str(r[1]), str(r[2])) for r in rows)
