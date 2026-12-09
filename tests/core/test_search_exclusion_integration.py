"""Id exclusion against real PostgreSQL + pgvector (006 WP-01)."""

from __future__ import annotations

import numpy as np
import psycopg
import pytest
from search_fixtures import FixtureRecipe, insert_recipes, query_vector

from recipes_rag.config import get_settings
from recipes_rag.core.contradictions import Constraints
from recipes_rag.core.embeddings.models import TITAN
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.retrieval import RetrievalDeps, RetrievalSwitches, retrieve
from recipes_rag.core.search import RecipeDoc, SearchHit, fetch_texts, hybrid_search
from recipes_rag.core.topics import load_topics
from recipes_rag.dictionary import Dictionary, Diet

pytestmark = pytest.mark.integration

VEGAN = tuple(
    FixtureRecipe(
        i, f"Vegan dish {i}", float(i), ingredient_terms=("rice",), all_terms=("rice",), diets=("vegan",)
    )
    for i in range(1, 16)
)
CHICKEN = FixtureRecipe(
    16, "Chicken rice", 16.0, ingredient_terms=("chicken", "meat"), all_terms=("chicken", "meat")
)
RECIPES = (*VEGAN, CHICKEN)


@pytest.fixture
def conn(pg_conn: psycopg.Connection) -> psycopg.Connection:
    insert_recipes(pg_conn, RECIPES)
    return pg_conn


def _search(conn: psycopg.Connection, **overrides) -> list[SearchHit]:
    args = {
        "model": TITAN,
        "qvec": query_vector(TITAN),
        "keywords_query": "",
        "constraints": Constraints(diets=frozenset({Diet.VEGAN})),
        "use_fts": True,
        "depth": 50,
        "rrf_k": 60,
        "fused": 50,
    }
    args.update(overrides)
    return hybrid_search(conn, **args)


class ConnSearch:
    """The real SQL behind the `SearchBackend` protocol, over one test connection."""

    def __init__(self, conn: psycopg.Connection) -> None:
        self.conn = conn

    def vector_top(self, model, qvec, k):  # pragma: no cover - V0 only
        raise AssertionError

    def hybrid_search(self, **kwargs) -> list[SearchHit]:
        return hybrid_search(self.conn, **kwargs)

    def fetch_texts(self, ids) -> dict[int, RecipeDoc]:
        return fetch_texts(self.conn, ids)


class ZeroEncoder:
    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        return query_vector(TITAN), 3


def test_excluded_ids_never_returned_and_n_reached(conn: psycopg.Connection) -> None:
    """AC-1.8: excluded ids never come back, and ten results still come when enough recipes pass."""
    skipped = [1, 2, 3, 4, 5]
    hits = _search(conn, exclude_ids=skipped, fused=10)
    returned = [h.recipe_id for h in hits]
    assert not set(returned) & set(skipped)
    assert len(returned) == 10
    assert 16 not in returned  # the diet filter still applies


def test_all_matches_excluded_is_all_left_out(conn: psycopg.Connection, dictionary: Dictionary) -> None:
    """AC-1.11: a filter that admits recipes, all of them left out by id, is "all left out", not an
    empty-filter refusal."""
    deps = RetrievalDeps(
        search=ConnSearch(conn),
        encoders={"titan": ZeroEncoder()},
        recorder=lambda call: None,
        settings=get_settings(env_file=None),
        dictionary=dictionary,
        topics={t.name: t for t in load_topics()},
        reranker=None,
    )
    switches = RetrievalSwitches(embedding=TITAN, filter=True, fts=True, rerank=False)
    parsed = ParsedQuery(search_text="rice dish", keywords=["rice"], diets=[Diet.VEGAN])
    trace: dict = {"variant": "mcp", "timings_ms": {}}
    outcome = retrieve(
        parsed,
        "rice dish",
        deps,
        switches,
        trace,
        exclude_ids=tuple(range(1, 16)),
        require_ranking_text=True,
        run_id="r",
        query_id="q",
        variant="mcp",
    )
    assert outcome.refusal is None
    assert outcome.all_left_out is True
    assert outcome.ids == ()
