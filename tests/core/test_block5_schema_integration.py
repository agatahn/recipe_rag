"""Block 5 schema: result traces (evaluation), idempotent; the SageMaker session table is dropped (005)."""

from __future__ import annotations

import psycopg
import pytest

from recipes_rag.db import apply_schema

pytestmark = pytest.mark.integration

# The table as block 5 (specs/004) created it, so the drop is tested on a database that has it.
OLD_SESSIONS_TABLE = """
CREATE TABLE IF NOT EXISTS reranker_sessions (
    session_id        text PRIMARY KEY,
    endpoint_name     text NOT NULL,
    instance_type     text NOT NULL,
    model_package_arn text NOT NULL,
    state             text NOT NULL,
    owner             text NOT NULL,
    created_at        timestamptz NOT NULL DEFAULT now()
)
"""


def _columns(conn: psycopg.Connection, schema: str, table: str) -> dict[str, str]:
    rows = conn.execute(
        "SELECT column_name, is_nullable FROM information_schema.columns"
        " WHERE table_schema = %s AND table_name = %s",
        (schema, table),
    ).fetchall()
    return dict(rows)


def _has_sessions_table(conn: psycopg.Connection) -> bool:
    row = conn.execute("SELECT to_regclass('public.reranker_sessions') IS NOT NULL").fetchone()
    assert row is not None
    return bool(row[0])


def test_schema_drops_reranker_sessions(pg_conn: psycopg.Connection) -> None:
    """AC-4.2: the schema drops `reranker_sessions` (rows discarded) on a database that has it, and
    applies cleanly on one that does not."""
    pg_conn.execute(OLD_SESSIONS_TABLE)  # pyright: ignore[reportArgumentType]
    pg_conn.execute(
        "INSERT INTO reranker_sessions (session_id, endpoint_name, instance_type, model_package_arn,"
        " state, owner) VALUES ('s-old', 'e', 'ml.g5.xlarge', 'arn', 'deleted', 'host:1')"
    )
    pg_conn.commit()
    assert _has_sessions_table(pg_conn)

    apply_schema(pg_conn)
    assert not _has_sessions_table(pg_conn)

    apply_schema(pg_conn)  # a database without the table: the guarded drop is a no-op
    assert not _has_sessions_table(pg_conn)


def test_result_traces_have_contract_columns(pg_conn: psycopg.Connection) -> None:
    traces = _columns(pg_conn, "eval", "result_traces")
    assert {"run_id", "query_id", "variant", "trace", "timings_ms", "error", "created_at"} <= set(traces)
    assert traces["error"] == "YES"


def test_result_traces_key_is_run_query_variant(pg_conn: psycopg.Connection) -> None:
    rows = pg_conn.execute(
        "SELECT a.attname FROM pg_index i JOIN pg_attribute a"
        " ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)"
        " WHERE i.indrelid = 'eval.result_traces'::regclass AND i.indisprimary"
    ).fetchall()
    assert {row[0] for row in rows} == {"run_id", "query_id", "variant"}
