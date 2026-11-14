"""V0 search SQL (T016): exact cosine order on the model's column, ties by id, no WHERE clause."""

from __future__ import annotations

import psycopg
import pytest
from search_fixtures import FixtureRecipe, insert_recipes, plane_vector, query_vector

from recipes_rag.core.embeddings.models import BGE, QWEN, TITAN, EmbeddingModel
from recipes_rag.core.search import fetch_texts, vector_sql, vector_top

pytestmark = pytest.mark.integration

RECIPES = (
    FixtureRecipe(1, "Far", 80.0),
    FixtureRecipe(2, "Closest", 5.0, diets=("vegan",)),
    FixtureRecipe(3, "Tie b", 30.0, ingredients=("1 egg", "2 cups flour"), directions=("Beat.", "Bake.")),
    FixtureRecipe(4, "Tie a", 30.0),
    FixtureRecipe(5, "Middle", 50.0, all_terms=("peanut",)),
)


@pytest.fixture
def conn(pg_conn: psycopg.Connection) -> psycopg.Connection:
    insert_recipes(pg_conn, RECIPES)
    return pg_conn


@pytest.mark.parametrize("model", [TITAN, BGE, QWEN])
def test_order_is_by_cosine_with_ties_by_id(conn: psycopg.Connection, model: EmbeddingModel) -> None:
    hits = vector_top(conn, model, query_vector(model), k=5)
    assert [h.recipe_id for h in hits] == [2, 3, 4, 5, 1]
    assert [h.vec_rank for h in hits] == [1, 2, 3, 4, 5]
    assert all(h.fts_rank is None for h in hits)
    assert hits[0].score > hits[-1].score  # cosine similarity, higher is closer


def test_k_limits_the_list(conn: psycopg.Connection) -> None:
    assert [h.recipe_id for h in vector_top(conn, TITAN, query_vector(TITAN), k=2)] == [2, 3]


def test_no_constraint_applies(conn: psycopg.Connection) -> None:
    """V0 applies no constraint: recipes with any tags are ranked by similarity alone (FR-008)."""
    near_peanut = plane_vector(TITAN, 50.0)
    assert vector_top(conn, TITAN, near_peanut, k=1)[0].recipe_id == 5


def test_sql_has_no_where_clause() -> None:
    text = vector_sql(TITAN).as_string(None)
    assert "WHERE" not in text.upper()
    assert '"emb_titan"' in text


def test_unknown_model_is_refused() -> None:
    fake = EmbeddingModel("fake", "x", "emb_fake", 3, 10, "", "")
    with pytest.raises(ValueError, match="unknown embedding model"):
        vector_sql(fake)


def test_fetch_texts_returns_the_recipe_documents(conn: psycopg.Connection) -> None:
    docs = fetch_texts(conn, [3, 99])
    assert set(docs) == {3}
    doc = docs[3]
    assert (doc.title, doc.ingredients, doc.directions) == (
        "Tie b",
        ("1 egg", "2 cups flour"),
        ("Beat.", "Bake."),
    )
    assert doc.text.startswith("Tie b")
    assert fetch_texts(conn, []) == {}
