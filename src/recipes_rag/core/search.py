"""Search over the recipes table: the V0 vector baseline (US1); hybrid search arrives with V1.

The SQL is part of what the project demonstrates, so it is written out. The embedding column comes
only from the model registry, never from a caller's string (constitution IV).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from psycopg import Connection, sql

from recipes_rag.core.embeddings.models import MODELS, EmbeddingModel

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool


@dataclass(frozen=True)
class RecipeDoc:
    """A recipe as the answer step and the reranker see it."""

    id: int
    title: str
    ingredients: tuple[str, ...]
    directions: tuple[str, ...]
    text: str  # the embedding and reranking input (build_text)


@dataclass(frozen=True)
class SearchHit:
    recipe_id: int
    vec_rank: int | None  # 1-based rank in the vector channel
    fts_rank: int | None  # 1-based rank in the full-text channel (None for V0)
    score: float  # cosine similarity for the vector channel (higher is closer)


class SearchBackend(Protocol):
    """What the pipeline needs from the database; `PostgresSearch` is the real one."""

    def vector_top(self, model: EmbeddingModel, qvec: np.ndarray, k: int) -> list[SearchHit]: ...

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]: ...


def vector_sql(model: EmbeddingModel) -> sql.Composed:
    """Exact cosine order on the model's column; ties by id; deliberately no WHERE (V0 has no filter)."""
    if MODELS.get(model.key) != model:
        raise ValueError(f"unknown embedding model {model.key!r}")
    column = sql.Identifier(model.column)
    return sql.SQL(
        "SELECT id, 1 - ({column} <=> %s) AS score FROM recipes ORDER BY {column} <=> %s, id LIMIT %s"
    ).format(column=column)


def vector_top(conn: Connection, model: EmbeddingModel, qvec: np.ndarray, k: int) -> list[SearchHit]:
    query = vector_sql(model)
    rows = conn.execute(query, (qvec, qvec, k)).fetchall()
    # recipes without a vector sort last with a NULL score; they are not results
    return [
        SearchHit(recipe_id=int(row[0]), vec_rank=rank, fts_rank=None, score=float(row[1]))
        for rank, row in enumerate((r for r in rows if r[1] is not None), 1)
    ]


FETCH_TEXTS = sql.SQL("SELECT id, title, ingredients, directions, text FROM recipes WHERE id = ANY(%s)")


def fetch_texts(conn: Connection, ids: Sequence[int]) -> dict[int, RecipeDoc]:
    if not ids:
        return {}
    rows = conn.execute(FETCH_TEXTS, (list(ids),)).fetchall()
    return {int(r[0]): RecipeDoc(int(r[0]), r[1], tuple(r[2]), tuple(r[3]), r[4]) for r in rows}


@dataclass(frozen=True)
class PostgresSearch:
    pool: ConnectionPool[Connection]

    def vector_top(self, model: EmbeddingModel, qvec: np.ndarray, k: int) -> list[SearchHit]:
        with self.pool.connection() as conn:
            return vector_top(conn, model, qvec, k)

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]:
        with self.pool.connection() as conn:
            return fetch_texts(conn, ids)
