"""Reference lists: what a query's pool holds, built with no constraint in the search (research R6).

Four channels per query, each without any `WHERE` on tags, diets or terms: exact vector search over
the three embeddings and full-text search over the keywords. Their union is `pool_unfiltered`, ranked
by the best rank over channels (ties by recipe id, so ranks are unique). `rejected` holds the pool
members that fail the system tags for the query's constraints, nearest by Titan distance first.
`empty_check` is the unfiltered union plus every recipe that the ground truth excludes only through a
contested term. Ranking channels get `search_text` and `keywords`, never the constraints (constitution
III); membership never depends on tags.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from psycopg import Connection, sql

from recipes_rag.core.contradictions import Constraints
from recipes_rag.core.embeddings import MODELS, EmbeddingModel
from recipes_rag.dictionary import Dictionary, resolve_name
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.queries.checks import to_constraints
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.store import unknown_recipe_ids

log = logging.getLogger(__name__)

POOL_DEPTH = 100
REJECTED_LIMIT = 10
CHANNEL_ORDER = ("titan", "bge", "qwen", "fts")
VECTOR_CHANNELS = ("titan", "bge", "qwen")
CONTESTED = "contested"
SOURCES: tuple[str, ...] = ("pool_unfiltered", "rejected", "empty_check")

FTS_SQL = sql.SQL(
    """
    SELECT r.id FROM recipes r, websearch_to_tsquery('english', %(query)s) AS q
    WHERE r.fts @@ q
    ORDER BY ts_rank_cd(r.fts, q) DESC, r.id
    LIMIT %(k)s
    """
)
MEMBERS_SQL = sql.SQL(
    "SELECT id, ingredient_terms, all_terms, diets, emb_titan <=> %(vec)s::vector"
    " FROM recipes WHERE id = ANY(%(ids)s)"
)


@dataclass(frozen=True)
class PoolEntry:
    recipe_id: int
    rank: int  # unique position in the pool: best channel rank first, ties by recipe id
    channels: tuple[str, ...]
    best_rank: int | None = None  # best rank over the channels; None when not found by a search


@dataclass(frozen=True)
class Member:
    """A pool member with what `select_rejected` needs: its tags and its Titan distance to the query."""

    recipe_id: int
    distance: float
    tags: RecipeTags
    channels: tuple[str, ...]
    best_rank: int | None = None


class QueryEncoder(Protocol):
    """An embedding encoder; `encode_query` already applies the model's registry query prefix."""

    def encode_query(self, query: str) -> np.ndarray: ...


@dataclass(frozen=True)
class ReferenceSummary:
    queries: int
    rows: dict[str, int]  # rows written per source


def fts_query(keywords: Sequence[str]) -> str:
    """`websearch_to_tsquery` text: the keywords joined with OR; empty when there are none."""
    return " OR ".join(keywords)


def merge_channels(lists: Mapping[str, Sequence[int]]) -> list[PoolEntry]:
    """The deduplicated union of the channel lists, ranked by best rank over channels, ties by id."""
    best: dict[int, int] = {}
    found_in: dict[int, set[str]] = {}
    for channel, ids in lists.items():
        for position, recipe_id in enumerate(ids, start=1):
            best[recipe_id] = min(best.get(recipe_id, position), position)
            found_in.setdefault(recipe_id, set()).add(channel)
    order = sorted(best, key=lambda recipe_id: (best[recipe_id], recipe_id))
    return [
        PoolEntry(
            recipe_id,
            rank,
            tuple(c for c in CHANNEL_ORDER if c in found_in[recipe_id]),
            best[recipe_id],
        )
        for rank, recipe_id in enumerate(order, start=1)
    ]


def _entries(names: Iterable[str], dictionary: Dictionary) -> frozenset[str]:
    """Dictionary entries for the names; a name outside the dictionary is a soft signal and is dropped."""
    return frozenset(e for e in (resolve_name(n, dictionary) for n in names) if e is not None)


def tags_pass(tags: RecipeTags, constraints: Constraints, dictionary: Dictionary) -> bool:
    """The system tag predicate: the diets, every required entry, and no excluded entry."""
    required = _entries(constraints.require, dictionary)
    excluded = _entries(constraints.exclude, dictionary)
    return (
        constraints.diets <= tags.diets
        and required <= tags.ingredient_terms
        and not (excluded & tags.all_terms)
    )


def select_rejected(
    members: Sequence[Member], constraints: Constraints, dictionary: Dictionary, limit: int = REJECTED_LIMIT
) -> list[PoolEntry]:
    """Members that fail the tags for the constraints, nearest by Titan distance, at most `limit`."""
    failing = [m for m in members if not tags_pass(m.tags, constraints, dictionary)]
    failing.sort(key=lambda m: (m.distance, m.recipe_id))
    return [
        PoolEntry(m.recipe_id, rank, m.channels, m.best_rank)
        for rank, m in enumerate(failing[:limit], start=1)
    ]


def empty_control_set(union: Sequence[PoolEntry], contested_ids: Iterable[int]) -> list[PoolEntry]:
    """The unfiltered union plus the recipes excluded by the ground truth only through a contested term."""
    present = {e.recipe_id for e in union}
    extra = sorted({r for r in contested_ids if r not in present})
    control = list(union)
    control.extend(
        PoolEntry(recipe_id, rank, (CONTESTED,), None)
        for rank, recipe_id in enumerate(extra, start=len(union) + 1)
    )
    return control


def channel_sql(model: EmbeddingModel) -> sql.Composed:
    """Exact nearest-neighbour SQL for one embedding; there is no WHERE clause at all."""
    if MODELS.get(model.key) != model:
        raise ValueError(f"unknown embedding model {model.key!r}")
    column = sql.Identifier(model.column)
    return sql.SQL("SELECT id FROM recipes ORDER BY {col} <=> %(vec)s::vector, id LIMIT %(k)s").format(
        col=column
    )


def channel_top(
    conn: Connection, model: EmbeddingModel, query_vec: np.ndarray, k: int = POOL_DEPTH
) -> list[int]:
    rows = conn.execute(channel_sql(model), {"vec": query_vec, "k": k}).fetchall()
    return [row[0] for row in rows]


def fts_top(conn: Connection, keywords: Sequence[str], k: int = POOL_DEPTH) -> list[int]:
    text = fts_query(keywords)
    if not text:
        return []
    return [row[0] for row in conn.execute(FTS_SQL, {"query": text, "k": k}).fetchall()]


def check_embedding_coverage(conn: Connection) -> None:
    """Refuse to build unless every recipe has a vector in every channel (FR-030)."""
    total = int(conn.execute("SELECT count(*) FROM recipes").fetchone()[0])  # type: ignore[index]
    for key in VECTOR_CHANNELS:
        column = sql.Identifier(MODELS[key].column)
        missing = conn.execute(
            sql.SQL("SELECT count(*) FROM recipes WHERE {col} IS NULL").format(col=column)
        ).fetchone()
        count = int(missing[0]) if missing else 0
        if count:
            raise EvalInputError(
                f"channel {key}: {count} of {total} recipes have no vector; "
                f"run `embed-recipes --model {key}` first (FR-030)"
            )


def _fetch_members(conn: Connection, entries: Sequence[PoolEntry], titan_vec: np.ndarray) -> list[Member]:
    from recipes_rag.dictionary import Diet

    by_id = {e.recipe_id: e for e in entries}
    rows = conn.execute(MEMBERS_SQL, {"vec": titan_vec, "ids": list(by_id)}).fetchall()
    return [
        Member(
            recipe_id=row[0],
            distance=float(row[4]),
            tags=RecipeTags(row[0], frozenset(row[1]), frozenset(row[2]), frozenset(Diet(d) for d in row[3])),
            channels=by_id[row[0]].channels,
            best_rank=by_id[row[0]].best_rank,
        )
        for row in rows
    ]


def _write(conn: Connection, query_id: str, source: str, entries: Sequence[PoolEntry]) -> None:
    conn.execute("DELETE FROM eval.reference WHERE query_id = %s AND source = %s", (query_id, source))
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO eval.reference (query_id, source, rank, recipe_id, channels, best_rank)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            [(query_id, source, e.rank, e.recipe_id, list(e.channels), e.best_rank) for e in entries],
        )


def build_reference(
    conn: Connection,
    queries: Sequence[EvalQuery],
    encoders: Mapping[str, QueryEncoder],
    dictionary: Dictionary,
    *,
    depth: int = POOL_DEPTH,
) -> ReferenceSummary:
    """(Re)build the lists of every active query; the caller commits. Contradictions have no pool."""
    check_embedding_coverage(conn)
    rows: dict[str, int] = dict.fromkeys(SOURCES, 0)
    built = 0
    for query in queries:
        if query.status == "replaced" or query.kind == "contradiction":
            continue
        constraints = query.constraints
        vectors = {
            key: np.asarray(encoders[key].encode_query(constraints.search_text)) for key in VECTOR_CHANNELS
        }
        lists: dict[str, list[int]] = {
            key: channel_top(conn, MODELS[key], vectors[key], depth) for key in VECTOR_CHANNELS
        }
        lists["fts"] = fts_top(conn, constraints.keywords, depth)
        union = merge_channels(lists)
        hard = to_constraints(constraints)
        if query.kind == "feasible":
            rejected = select_rejected(_fetch_members(conn, union, vectors["titan"]), hard, dictionary)
            outputs: dict[str, list[PoolEntry]] = {"pool_unfiltered": union, "rejected": rejected}
        else:
            outputs = {"empty_check": empty_control_set(union, unknown_recipe_ids(conn, hard, dictionary))}
        for source, entries in outputs.items():
            _write(conn, query.query_id, source, entries)
            rows[source] += len(entries)
        built += 1
        log.info("reference lists for %s: %s", query.query_id, {s: len(e) for s, e in outputs.items()})
    return ReferenceSummary(queries=built, rows=rows)
