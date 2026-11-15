"""Hybrid search (T030): the filter runs before both channels; RRF fuses what is left."""

from __future__ import annotations

import psycopg
import pytest
from search_fixtures import FixtureRecipe, insert_recipes, query_vector

from recipes_rag.core.contradictions import Constraints
from recipes_rag.core.embeddings.models import TITAN
from recipes_rag.core.search import hybrid_search, hybrid_sql
from recipes_rag.dictionary import Diet

pytestmark = pytest.mark.integration

RECIPES = (
    FixtureRecipe(
        1,
        "Peanut noodles",
        5.0,
        ingredient_terms=("peanut", "noodle"),
        all_terms=("peanut", "noodle", "nuts"),
    ),
    FixtureRecipe(
        2,
        "Vegan curry",
        10.0,
        ingredient_terms=("curry paste",),
        all_terms=("curry paste",),
        diets=("vegan", "vegetarian"),
    ),
    FixtureRecipe(
        3,
        "Almond milk curry",
        20.0,
        ingredient_terms=("almond milk",),
        all_terms=("almond milk", "almond", "nuts"),
        diets=("vegan",),
    ),
    FixtureRecipe(
        4, "Chicken curry", 30.0, ingredient_terms=("chicken", "meat"), all_terms=("chicken", "meat")
    ),
    FixtureRecipe(
        5,
        "Tofu stir fry with gochujang",
        40.0,
        ingredient_terms=("tofu",),
        all_terms=("tofu",),
        diets=("vegan",),
    ),
    FixtureRecipe(6, "Plain rice", 80.0, ingredient_terms=("rice",), all_terms=("rice",), diets=("vegan",)),
)


@pytest.fixture
def conn(pg_conn: psycopg.Connection) -> psycopg.Connection:
    insert_recipes(pg_conn, RECIPES)
    return pg_conn


def search(conn: psycopg.Connection, **overrides):
    args = {
        "model": TITAN,
        "qvec": query_vector(TITAN),
        "keywords_query": "",
        "constraints": None,
        "use_fts": True,
        "depth": 50,
        "rrf_k": 60,
        "fused": 50,
    }
    args.update(overrides)
    return hybrid_search(conn, **args)


def ids(hits) -> list[int]:
    return [h.recipe_id for h in hits]


def test_without_constraints_or_keywords_it_is_the_vector_order(conn: psycopg.Connection) -> None:
    assert ids(search(conn)) == [1, 2, 3, 4, 5, 6]


def test_diets_restrict_before_ranking(conn: psycopg.Connection) -> None:
    hits = search(conn, constraints=Constraints(diets=frozenset({Diet.VEGAN})))
    assert ids(hits) == [2, 3, 5, 6]


def test_an_excluded_group_removes_derived_products_through_all_terms(conn: psycopg.Connection) -> None:
    hits = search(conn, constraints=Constraints(exclude=frozenset({"nuts"})))
    assert ids(hits) == [2, 4, 5, 6]  # 1 has peanut, 3 has almond milk (base almond, group nuts)


def test_required_ingredients_use_containment(conn: psycopg.Connection) -> None:
    assert ids(search(conn, constraints=Constraints(require=frozenset({"tofu"})))) == [5]
    both = Constraints(diets=frozenset({Diet.VEGAN}), require=frozenset({"curry paste"}))
    assert ids(search(conn, constraints=both)) == [2]


def test_a_filter_that_admits_nothing_returns_an_empty_list(conn: psycopg.Connection) -> None:
    impossible = Constraints(diets=frozenset({Diet.VEGAN}), require=frozenset({"chicken"}))
    assert search(conn, constraints=impossible, keywords_query='"curry"') == []


def test_no_constraints_means_no_where_clause() -> None:
    for constraints in (None, Constraints()):
        assert "WHERE diets" not in hybrid_sql(TITAN, constraints=constraints, use_fts=False).as_string(None)
        assert "all_terms" not in hybrid_sql(TITAN, constraints=constraints, use_fts=False).as_string(None)


def test_full_text_channel_joins_the_fusion(conn: psycopg.Connection) -> None:
    hits = search(conn, keywords_query='"gochujang"')
    by_id = {h.recipe_id: h for h in hits}
    assert by_id[5].fts_rank == 1
    assert by_id[2].fts_rank is None
    assert hits[0].recipe_id == 5  # two channels outweigh the closest vector alone
    assert hits[1].recipe_id == 1
    expected = 1 / (60 + 1) + 1 / (60 + by_id[5].vec_rank)  # type: ignore[operator]
    assert by_id[5].score == pytest.approx(expected)


def test_fusion_score_is_the_sum_over_channels_and_ties_go_by_id(conn: psycopg.Connection) -> None:
    hits = search(conn, keywords_query='"curry"')
    for hit in hits:
        parts = [1 / (60 + r) for r in (hit.vec_rank, hit.fts_rank) if r is not None]
        assert hit.score == pytest.approx(sum(parts))
    ordered = [(-h.score, h.recipe_id) for h in hits]
    assert ordered == sorted(ordered)


@pytest.mark.parametrize("kwargs", [{"use_fts": False}, {"keywords_query": ""}])
def test_the_full_text_channel_can_be_off(conn: psycopg.Connection, kwargs: dict[str, object]) -> None:
    args = {"keywords_query": '"gochujang"', **kwargs}
    assert all(h.fts_rank is None for h in search(conn, **args))


def test_depth_and_fused_limit_the_lists(conn: psycopg.Connection) -> None:
    assert len(search(conn, depth=3, fused=50)) == 3
    assert len(search(conn, depth=50, fused=2)) == 2


@pytest.mark.parametrize("keywords", ['"unterminated', "OR OR", '-"x"', "'; DROP TABLE recipes; --", '"" ""'])
def test_a_malformed_keyword_query_never_raises(conn: psycopg.Connection, keywords: str) -> None:
    assert search(conn, keywords_query=keywords)
