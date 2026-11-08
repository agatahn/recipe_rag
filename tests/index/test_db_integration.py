"""Database behaviour against real PostgreSQL + pgvector (Docker); deselected by default."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import psycopg
import pytest
from fakes import FakeEncoder
from loader_data import FakeRecipe, write_both

from recipes_rag.core.embeddings import MODELS, build_text
from recipes_rag.db import apply_schema
from recipes_rag.index.job import embed_pending
from recipes_rag.index.loader import LoadResult, load_index
from recipes_rag.index.store import PostgresVectorStore

pytestmark = pytest.mark.integration

RECIPES = (
    FakeRecipe(
        1,
        "Grilled Chicken",
        ("1 chicken breast", "1 tbsp olive oil"),
        ("Season.", "Cook on high heat."),
        ingredient_terms=("chicken", "poultry", "meat", "olive oil"),
        all_terms=("chicken", "poultry", "meat", "olive oil"),
        diets=("gluten_free", "dairy_free", "nut_free"),
    ),
    FakeRecipe(
        2,
        "Chicken Dinner",
        ("1 chicken breast",),
        ("Season.", "Put on the grill and cook until grilled through."),
        ingredient_terms=("chicken", "poultry", "meat"),
        all_terms=("chicken", "poultry", "meat"),
        diets=("gluten_free", "dairy_free", "nut_free"),
    ),
    FakeRecipe(
        3,
        "Vegan Salad",
        ("1 lettuce", "2 tbsp almonds"),
        ("Toss.",),
        ingredient_terms=("lettuce", "almond", "tree nuts", "nuts"),
        all_terms=("lettuce", "almond", "tree nuts", "nuts"),
        diets=("vegan", "vegetarian", "gluten_free", "dairy_free"),
    ),
    FakeRecipe(
        4,
        "Egg Noodles",
        ("8 oz egg noodles", "1 tbsp butter"),
        ("Boil.",),
        ingredient_terms=("egg noodles", "pasta", "butter", "dairy"),
        all_terms=("egg noodles", "pasta", "egg", "butter", "dairy"),
        diets=("vegetarian", "nut_free"),
    ),
    *(
        FakeRecipe(
            i,
            f"Soup {i}",
            ("1 onion", "4 cups water"),
            ("Simmer.",),
            ingredient_terms=("onion",),
            all_terms=("onion",),
            diets=("vegan", "vegetarian", "gluten_free", "dairy_free", "nut_free"),
        )
        for i in range(5, 21)
    ),
)


def ids(conn: psycopg.Connection, where: str, params: tuple[object, ...]) -> set[int]:
    return {row[0] for row in conn.execute(f"SELECT id FROM recipes WHERE {where}", params).fetchall()}  # pyright: ignore[reportArgumentType]


@pytest.fixture
def loaded(pg_conn: psycopg.Connection, tmp_path: Path) -> tuple[psycopg.Connection, Path, Path]:
    sample, tags = write_both(tmp_path, RECIPES)
    load_index(pg_conn, sample, tags)
    return pg_conn, sample, tags


def test_schema_applies_twice_without_data_loss(loaded: tuple[psycopg.Connection, Path, Path]) -> None:
    conn = loaded[0]
    apply_schema(conn)
    apply_schema(conn)
    assert conn.execute("SELECT count(*) FROM recipes").fetchone() == (len(RECIPES),)


def test_no_ner_column(pg_conn: psycopg.Connection) -> None:
    columns = {
        row[0]
        for row in pg_conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'recipes'"
        ).fetchall()
    }
    assert "ner" not in columns
    assert {"text", "text_md5", "fts", "emb_titan", "emb_titan_tokens", "emb_bge", "emb_qwen"} <= columns


def test_title_match_outranks_directions_only_match(loaded: tuple[psycopg.Connection, Path, Path]) -> None:
    conn = loaded[0]
    rows = conn.execute(
        "SELECT id, ts_rank_cd(fts, q) AS rank FROM recipes, to_tsquery('english', 'grilled') q "
        "WHERE fts @@ q ORDER BY rank DESC"
    ).fetchall()
    assert [row[0] for row in rows] == [1, 2]
    assert rows[0][1] > rows[1][1]


@pytest.mark.parametrize(
    ("where", "params", "expected"),
    [
        ("diets @> %s::text[]", (["vegan"],), {r.id for r in RECIPES if "vegan" in r.diets}),
        (
            "diets @> %s::text[]",
            (["vegetarian", "nut_free"],),
            {r.id for r in RECIPES if {"vegetarian", "nut_free"} <= set(r.diets)},
        ),
        ("NOT (all_terms && %s::text[])", (["egg"],), {r.id for r in RECIPES if "egg" not in r.all_terms}),
        ("NOT (all_terms && %s::text[])", (["nuts", "meat"],), set(range(4, 21))),
        ("ingredient_terms @> %s::text[]", (["chicken"],), {1, 2}),
        ("ingredient_terms @> %s::text[]", (["egg"],), set()),  # egg noodles derive from egg
    ],
)
def test_hard_constraint_predicates(
    loaded: tuple[psycopg.Connection, Path, Path], where: str, params: tuple[object, ...], expected: set[int]
) -> None:
    assert ids(loaded[0], where, params) == expected


def test_reload_is_idempotent(loaded: tuple[psycopg.Connection, Path, Path]) -> None:
    conn, sample, tags = loaded
    assert load_index(conn, sample, tags) == LoadResult(inserted=0, updated=0, unchanged=len(RECIPES))


def test_fresh_load_counts_inserts(pg_conn: psycopg.Connection, tmp_path: Path) -> None:
    sample, tags = write_both(tmp_path, RECIPES)
    assert load_index(pg_conn, sample, tags) == LoadResult(inserted=len(RECIPES), updated=0, unchanged=0)


def test_text_change_nulls_vectors_of_that_row_only(
    loaded: tuple[psycopg.Connection, Path, Path], tmp_path: Path
) -> None:
    conn = loaded[0]
    vector = np.ones(384, dtype=np.float32)
    conn.execute(
        "UPDATE recipes SET emb_bge = %s, emb_titan = %s, emb_titan_tokens = 10", (vector, np.ones(1024))
    )
    conn.commit()

    changed = tuple(replace(r, title="Grilled Chicken Deluxe") if r.id == 1 else r for r in RECIPES)
    (tmp_path / "v2").mkdir()
    sample, tags = write_both(tmp_path / "v2", changed)
    assert load_index(conn, sample, tags) == LoadResult(inserted=0, updated=1, unchanged=len(RECIPES) - 1)

    nulled = ids(conn, "emb_bge IS NULL AND emb_titan IS NULL AND emb_titan_tokens IS NULL", ())
    assert nulled == {1}


def test_tag_change_keeps_vectors(loaded: tuple[psycopg.Connection, Path, Path], tmp_path: Path) -> None:
    conn = loaded[0]
    conn.execute("UPDATE recipes SET emb_bge = %s", (np.ones(384, dtype=np.float32),))
    conn.commit()
    changed = tuple(replace(r, diets=()) if r.id == 3 else r for r in RECIPES)
    (tmp_path / "v2").mkdir()
    sample, tags = write_both(tmp_path / "v2", changed)
    assert load_index(conn, sample, tags).updated == 1
    assert ids(conn, "emb_bge IS NULL", ()) == set()
    assert ids(conn, "diets = '{}'", ()) == {3}


def test_titan_tokens_require_a_vector(loaded: tuple[psycopg.Connection, Path, Path]) -> None:
    conn = loaded[0]
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("UPDATE recipes SET emb_titan_tokens = 5 WHERE id = 1")
    conn.rollback()


def test_job_resumes_on_postgres(pg_conn: psycopg.Connection, tmp_path: Path) -> None:
    recipes = tuple(FakeRecipe(i, f"Recipe {i}") for i in range(1, 31))
    load_index(pg_conn, *write_both(tmp_path, recipes))
    store = PostgresVectorStore(pg_conn)
    bge = MODELS["bge"]

    first = FakeEncoder(bge, explode_on_call=2)
    with pytest.raises(KeyboardInterrupt):
        embed_pending(store, first, chunk_size=10)
    pg_conn.rollback()
    assert store.count_pending(bge) == 20

    second = FakeEncoder(bge)
    run = embed_pending(store, second, chunk_size=10)
    assert run.embedded == 20
    assert second.calls[0][0] == 11  # the first chunk was not encoded again
    assert store.count_pending(bge) == 0
    stored = pg_conn.execute("SELECT emb_bge FROM recipes WHERE id = 1").fetchone()
    assert stored is not None
    assert stored[0].to_numpy().shape == (384,)


def test_titan_write_stores_tokens(pg_conn: psycopg.Connection, tmp_path: Path) -> None:
    load_index(pg_conn, *write_both(tmp_path, (FakeRecipe(1, "Tea"),)))
    store = PostgresVectorStore(pg_conn)
    run = embed_pending(store, FakeEncoder(MODELS["titan"]), chunk_size=10)
    assert run.embedded == 1
    text = build_text("Tea", ["1 cup water"], ["Boil."])
    assert pg_conn.execute("SELECT emb_titan_tokens FROM recipes").fetchone() == (len(text.split()),)


def test_write_after_text_change_is_rejected(pg_conn: psycopg.Connection, tmp_path: Path) -> None:
    load_index(pg_conn, *write_both(tmp_path, (FakeRecipe(1, "Tea"), FakeRecipe(2, "Coffee"))))
    store = PostgresVectorStore(pg_conn)
    bge = MODELS["bge"]
    pending = store.fetch_pending(bge, 10)
    pg_conn.execute("UPDATE recipes SET text = text || ' changed' WHERE id = 2")
    pg_conn.commit()
    written = store.write_vectors(bge, FakeEncoder(bge).encode_documents(pending))
    assert written == 1
    assert store.count_pending(bge) == 1
