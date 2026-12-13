"""The MCP server's tools against real PostgreSQL + pgvector (006 WP-02), fake encoder and reranker."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import psycopg
import pytest
from search_fixtures import FixtureRecipe, insert_recipes, query_vector

from mcp_fakes import FakeReranker, call_tool
from recipes_rag.config import get_settings
from recipes_rag.core.embeddings.models import TITAN
from recipes_rag.core.search import RecipeDoc, SearchHit, fetch_texts, hybrid_search
from recipes_rag.mcp_server import Factories, Resources, build_server

pytestmark = pytest.mark.integration

VEGAN = tuple(
    FixtureRecipe(
        i,
        f"Vegan oat bowl {i}",
        float(i),
        ingredients=(f"{i} cups oats", "1 cup soy milk"),
        directions=("Soak the oats.", "Serve cold."),
        ingredient_terms=("oat",),
        all_terms=("oat",),
        diets=("vegan",),
    )
    for i in range(1, 13)
)
CHICKEN = FixtureRecipe(
    13, "Chicken oat bake", 13.0, ingredient_terms=("chicken", "meat"), all_terms=("chicken", "meat")
)


class ConnSearch:
    """The real SQL behind the search protocol, over one test connection."""

    def __init__(self, conn: psycopg.Connection) -> None:
        self.conn = conn

    def vector_top(self, model: Any, qvec: np.ndarray, k: int) -> list[SearchHit]:  # pragma: no cover
        raise AssertionError("the server never runs the V0 search")

    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        return hybrid_search(self.conn, **kwargs)

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]:
        return fetch_texts(self.conn, ids)


class FixedEncoder:
    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        return query_vector(TITAN), 3


@pytest.fixture
def server(pg_conn: psycopg.Connection) -> Any:
    insert_recipes(pg_conn, (*VEGAN, CHICKEN))

    def search(settings: Any) -> tuple[ConnSearch, Callable[[], None]]:
        return ConnSearch(pg_conn), lambda: None

    factories = Factories(search, lambda settings: FixedEncoder(), lambda settings: FakeReranker())
    return build_server(Resources(get_settings(env_file=None), factories))


def test_get_recipe_and_search_against_postgres(server: Any) -> None:
    """AC-1.1, AC-2.1: `get_recipe` returns the stored text; `search_recipes` returns only recipes
    that pass the diet filter, without the ids left out."""
    detail = call_tool(server, "get_recipe", {"recipe_id": 3}).structured_content
    assert detail == {
        "id": 3,
        "title": "Vegan oat bowl 3",
        "ingredients": ["3 cups oats", "1 cup soy milk"],
        "directions": ["Soak the oats.", "Serve cold."],
    }
    result = call_tool(
        server,
        "search_recipes",
        {"diets": ["vegan"], "ranking_text": "oat bowl", "keywords": ["oat"], "exclude_ids": [12, 11]},
    )
    assert not result.is_error
    response = result.structured_content
    assert response is not None
    ids = [r["id"] for r in response["results"]]
    assert ids == list(range(10, 0, -1))  # the fake reranker orders by descending id
    assert 13 not in ids
