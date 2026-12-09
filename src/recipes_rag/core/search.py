"""Search over the recipes table: the V0 vector baseline (US1); hybrid search arrives with V1.

The SQL is part of what the project demonstrates, so it is written out. The embedding column comes
only from the model registry, never from a caller's string (constitution IV).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from psycopg import Connection, sql

from recipes_rag.core.contradictions import Constraints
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

    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]: ...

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


def _filter_clauses(constraints: Constraints | None) -> list[sql.SQL]:
    """The hard constraints as WHERE conditions on the system tags (constitution III)."""
    if constraints is None:
        return []
    clauses: list[sql.SQL] = []
    if constraints.diets:
        clauses.append(sql.SQL("diets @> %(diets)s::text[]"))
    if constraints.exclude:
        clauses.append(sql.SQL("NOT (all_terms && %(exclude)s::text[])"))
    if constraints.require:
        clauses.append(sql.SQL("ingredient_terms @> %(require)s::text[]"))
    return clauses


def hybrid_sql(
    model: EmbeddingModel, *, constraints: Constraints | None, use_fts: bool, exclude: bool = False
) -> sql.Composed:
    """One statement: the filter first, then both channels over the filtered set, fused by RRF.

    The vector channel is an exact scan of the filtered set, so the result is deterministic. The
    full-text channel is left out when `use_fts` is false (the caller passes no keywords then).
    With `exclude`, recipes whose id is in the `skip_ids` parameter are left out of the filtered set.
    """
    if MODELS.get(model.key) != model:
        raise ValueError(f"unknown embedding model {model.key!r}")
    column = sql.Identifier(model.column)
    clauses = _filter_clauses(constraints)
    if exclude:
        clauses.append(sql.SQL("id <> ALL(%(skip_ids)s::bigint[])"))
    where = sql.SQL(" WHERE ") + sql.SQL(" AND ").join(clauses) if clauses else sql.SQL("")
    parts: list[sql.Composable] = [
        sql.SQL("filtered AS (SELECT id FROM recipes{where})").format(where=where),
        sql.SQL(
            "vec AS (SELECT r.id, row_number() OVER (ORDER BY r.{col} <=> %(qvec)s, r.id) AS rnk"
            " FROM recipes r JOIN filtered f ON f.id = r.id"
            " ORDER BY r.{col} <=> %(qvec)s, r.id LIMIT %(depth)s)"
        ).format(col=column),
    ]
    union = [sql.SQL("SELECT id, rnk, 'v' AS channel FROM vec")]
    if use_fts:
        parts.append(
            sql.SQL(
                "txt AS (SELECT r.id, row_number() OVER"
                " (ORDER BY ts_rank_cd(r.fts, q.query) DESC, r.id) AS rnk"
                " FROM recipes r JOIN filtered f ON f.id = r.id,"
                " websearch_to_tsquery('english', %(keywords)s) AS q(query)"
                " WHERE r.fts @@ q.query"
                " ORDER BY ts_rank_cd(r.fts, q.query) DESC, r.id LIMIT %(depth)s)"
            )
        )
        union.append(sql.SQL("SELECT id, rnk, 't' AS channel FROM txt"))
    return sql.SQL(
        "WITH {ctes}, ranked AS ({union})"
        " SELECT id, sum(1.0 / (%(rrf_k)s + rnk))::float8 AS score,"
        " min(rnk) FILTER (WHERE channel = 'v') AS vec_rank,"
        " min(rnk) FILTER (WHERE channel = 't') AS fts_rank"
        " FROM ranked GROUP BY id ORDER BY score DESC, id LIMIT %(fused)s"
    ).format(ctes=sql.SQL(", ").join(parts), union=sql.SQL(" UNION ALL ").join(union))


def hybrid_search(
    conn: Connection,
    *,
    model: EmbeddingModel,
    qvec: np.ndarray,
    keywords_query: str,
    constraints: Constraints | None,
    use_fts: bool,
    depth: int,
    rrf_k: int,
    fused: int,
    exclude_ids: Sequence[int] = (),
) -> list[SearchHit]:
    """Filtered vector + full-text search fused with RRF; an empty list means nothing passed.

    `exclude_ids` are recipe ids left out of both channels, before fusion.
    """
    use_text = use_fts and bool(keywords_query.strip())
    query = hybrid_sql(model, constraints=constraints, use_fts=use_text, exclude=bool(exclude_ids))
    params: dict[str, Any] = {"qvec": qvec, "depth": depth, "rrf_k": rrf_k, "fused": fused}
    if exclude_ids:
        params["skip_ids"] = [int(i) for i in exclude_ids]
    if use_text:
        params["keywords"] = keywords_query
    if constraints is not None:
        params["diets"] = sorted(str(d) for d in constraints.diets)
        params["exclude"] = sorted(constraints.exclude)
        params["require"] = sorted(constraints.require)
    rows = conn.execute(query, params).fetchall()
    return [
        SearchHit(
            recipe_id=int(r[0]),
            vec_rank=None if r[2] is None else int(r[2]),
            fts_rank=None if r[3] is None else int(r[3]),
            score=float(r[1]),
        )
        for r in rows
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

    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        with self.pool.connection() as conn:
            return hybrid_search(conn, **kwargs)

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]:
        with self.pool.connection() as conn:
            return fetch_texts(conn, ids)
