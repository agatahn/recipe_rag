"""Block 5 schema (T005): reranker sessions (system) and result traces (evaluation), idempotent."""

from __future__ import annotations

import psycopg
import pytest

from recipes_rag.db import apply_schema

pytestmark = pytest.mark.integration


def _columns(conn: psycopg.Connection, schema: str, table: str) -> dict[str, str]:
    rows = conn.execute(
        "SELECT column_name, is_nullable FROM information_schema.columns"
        " WHERE table_schema = %s AND table_name = %s",
        (schema, table),
    ).fetchall()
    return dict(rows)


def _insert_session(conn: psycopg.Connection, session_id: str, **overrides: object) -> None:
    values: dict[str, object] = {
        "session_id": session_id,
        "endpoint_name": f"recipes-rag-rerank-{session_id}",
        "instance_type": "ml.g5.xlarge",
        "model_package_arn": "arn:aws:sagemaker:eu-north-1:000000000000:model-package/cohere-rerank",
        "state": "creating",
        "owner": "host:1",
    }
    values.update(overrides)
    columns = ", ".join(values)
    placeholders = ", ".join(["%s"] * len(values))
    conn.execute(
        f"INSERT INTO reranker_sessions ({columns}) VALUES ({placeholders})",  # pyright: ignore[reportArgumentType]
        tuple(values.values()),
    )


def test_tables_exist_with_contract_columns(pg_conn: psycopg.Connection) -> None:
    sessions = _columns(pg_conn, "public", "reranker_sessions")
    expected_sessions = {
        "session_id", "endpoint_name", "instance_type", "model_package_arn", "state", "closed_by",
        "owner", "created_at", "in_service_at", "heartbeat_at", "last_call_at", "deleted_at",
        "uptime_s", "cost_usd", "rerank_calls", "run_ids",
    }  # fmt: skip
    assert expected_sessions <= set(sessions)
    assert sessions["owner"] == "NO"
    traces = _columns(pg_conn, "eval", "result_traces")
    assert {"run_id", "query_id", "variant", "trace", "timings_ms", "error", "created_at"} <= set(traces)
    assert traces["error"] == "YES"


def test_schema_is_idempotent_and_keeps_rows(pg_conn: psycopg.Connection) -> None:
    pg_conn.execute("DELETE FROM reranker_sessions")
    _insert_session(pg_conn, "s-idem")
    pg_conn.commit()
    apply_schema(pg_conn)
    apply_schema(pg_conn)
    count = pg_conn.execute("SELECT count(*) FROM reranker_sessions WHERE session_id = 's-idem'").fetchone()
    assert count is not None
    assert count[0] == 1
    pg_conn.execute("DELETE FROM reranker_sessions")
    pg_conn.commit()


@pytest.mark.parametrize(
    "overrides",
    [
        {"state": "running"},
        {"closed_by": "manual"},
        {"state": "deleted"},  # deleted without deleted_at
    ],
)
def test_session_checks(pg_conn: psycopg.Connection, overrides: dict[str, object]) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        _insert_session(pg_conn, "s-bad", **overrides)
    pg_conn.rollback()


def test_deleted_session_needs_deleted_at(pg_conn: psycopg.Connection) -> None:
    pg_conn.execute("DELETE FROM reranker_sessions")
    _insert_session(
        pg_conn, "s-done", state="deleted", deleted_at="2026-11-14T12:00:00+00:00", closed_by="session"
    )
    pg_conn.commit()
    pg_conn.execute("DELETE FROM reranker_sessions")
    pg_conn.commit()


def test_result_traces_key_is_run_query_variant(pg_conn: psycopg.Connection) -> None:
    rows = pg_conn.execute(
        "SELECT a.attname FROM pg_index i JOIN pg_attribute a"
        " ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)"
        " WHERE i.indrelid = 'eval.result_traces'::regclass AND i.indisprimary"
    ).fetchall()
    assert {row[0] for row in rows} == {"run_id", "query_id", "variant"}
