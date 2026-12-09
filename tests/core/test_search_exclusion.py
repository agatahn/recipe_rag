"""Id exclusion in the hybrid search statement (006 WP-01): optional, and invisible when unused."""

from __future__ import annotations

from recipes_rag.core.contradictions import Constraints
from recipes_rag.core.embeddings.models import TITAN
from recipes_rag.core.search import hybrid_sql
from recipes_rag.dictionary import Diet

FILTERED = Constraints(
    diets=frozenset({Diet.VEGAN}), exclude=frozenset({"peanut"}), require=frozenset({"tofu"})
)

# Recorded from `hybrid_sql` before the exclusion existed (2026-12-09, main 6462a4b).
BEFORE_FILTERED = (
    "WITH filtered AS (SELECT id FROM recipes WHERE diets @> %(diets)s::text[] AND NOT (all_terms && "
    "%(exclude)s::text[]) AND ingredient_terms @> %(require)s::text[]), vec AS (SELECT r.id, row_number() "
    'OVER (ORDER BY r."emb_titan" <=> %(qvec)s, r.id) AS rnk FROM recipes r JOIN filtered f ON f.id = r.id '
    'ORDER BY r."emb_titan" <=> %(qvec)s, r.id LIMIT %(depth)s), txt AS (SELECT r.id, row_number() OVER '
    "(ORDER BY ts_rank_cd(r.fts, q.query) DESC, r.id) AS rnk FROM recipes r JOIN filtered f ON f.id = r.id, "
    "websearch_to_tsquery('english', %(keywords)s) AS q(query) WHERE r.fts @@ q.query ORDER BY "
    "ts_rank_cd(r.fts, q.query) DESC, r.id LIMIT %(depth)s), ranked AS (SELECT id, rnk, 'v' AS channel FROM "
    "vec UNION ALL SELECT id, rnk, 't' AS channel FROM txt) SELECT id, sum(1.0 / (%(rrf_k)s + rnk))::float8 "
    "AS score, min(rnk) FILTER (WHERE channel = 'v') AS vec_rank, min(rnk) FILTER (WHERE channel = 't') AS "
    "fts_rank FROM ranked GROUP BY id ORDER BY score DESC, id LIMIT %(fused)s"
)
BEFORE_UNFILTERED = (
    "WITH filtered AS (SELECT id FROM recipes), vec AS (SELECT r.id, row_number() OVER (ORDER BY "
    'r."emb_titan" <=> %(qvec)s, r.id) AS rnk FROM recipes r JOIN filtered f ON f.id = r.id ORDER BY '
    'r."emb_titan" <=> %(qvec)s, r.id LIMIT %(depth)s), ranked AS (SELECT id, rnk, '
    "'v' AS channel FROM vec) "
    "SELECT id, sum(1.0 / (%(rrf_k)s + rnk))::float8 AS score, min(rnk) FILTER (WHERE channel = 'v') AS "
    "vec_rank, min(rnk) FILTER (WHERE channel = 't') AS fts_rank FROM ranked GROUP BY id "
    "ORDER BY score DESC, id LIMIT %(fused)s"
)
EXCLUSION = "id <> ALL(%(skip_ids)s::bigint[])"


def test_statement_without_exclusion_is_unchanged() -> None:
    """AC-4.3: with no ids to leave out, the statement is byte-identical to the one before the change."""
    assert hybrid_sql(TITAN, constraints=FILTERED, use_fts=True).as_string(None) == BEFORE_FILTERED
    assert hybrid_sql(TITAN, constraints=None, use_fts=False).as_string(None) == BEFORE_UNFILTERED


def test_statement_with_exclusion_filters_ids() -> None:
    """AC-1.8: the exclusion sits in the `filtered` CTE, before both channels, with or without
    other constraints."""
    for constraints in (FILTERED, None):
        statement = hybrid_sql(TITAN, constraints=constraints, use_fts=True, exclude=True).as_string(None)
        filtered = statement.split("), vec AS")[0]
        assert EXCLUSION in filtered
        assert statement.count(EXCLUSION) == 1
