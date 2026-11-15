"""`read_result_rows` against the real tables (T059)."""

from __future__ import annotations

import psycopg
import pytest

from recipes_rag.eval.judges.pairs import PoolRow, read_result_rows

pytestmark = pytest.mark.integration


@pytest.fixture
def conn(pg_conn: psycopg.Connection) -> psycopg.Connection:
    pg_conn.execute("TRUNCATE eval.queries CASCADE")
    for query_id in ("dev-feasible-01", "dev-feasible-02"):
        pg_conn.execute(
            "INSERT INTO eval.queries (query_id, text, kind, split, topic_kind, constraints, candidate_count,"
            " template_id, status)"
            " VALUES (%s, 'soup', 'feasible', 'dev', 'concrete', '{}', 5, 't', 'active')",
            (query_id,),
        )
    rows = [
        ("run-a", "dev-feasible-01", "v0_bge", [3, 1, 2]),
        ("run-a", "dev-feasible-01", "v0_titan", [1, 5]),
        ("run-a", "dev-feasible-02", "v0_bge", []),
        ("run-b", "dev-feasible-02", "v1", [9]),
    ]
    for run_id, query_id, variant, ids in rows:
        pg_conn.execute(
            "INSERT INTO eval.results (run_id, query_id, variant, status, recipe_ids, answer)"
            " VALUES (%s, %s, %s, 'ok', %s, '')",
            (run_id, query_id, variant, ids),
        )
    pg_conn.commit()
    return pg_conn


def test_every_returned_recipe_appears_once_per_query(conn: psycopg.Connection) -> None:
    rows = read_result_rows(conn, ["run-a"])
    assert rows == [PoolRow("dev-feasible-01", "results", r) for r in (3, 1, 2, 5)]


def test_several_runs_are_combined_and_unknown_runs_give_nothing(conn: psycopg.Connection) -> None:
    both = read_result_rows(conn, ["run-a", "run-b"])
    assert {(r.query_id, r.recipe_id) for r in both} == {
        ("dev-feasible-01", 3), ("dev-feasible-01", 1), ("dev-feasible-01", 2),
        ("dev-feasible-01", 5), ("dev-feasible-02", 9),
    }  # fmt: skip
    assert read_result_rows(conn, ["nope"]) == []
