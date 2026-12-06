"""Storing a run: a result and its trace in one transaction, and what a resume needs to know."""

from __future__ import annotations

from psycopg import Connection
from psycopg.types.json import Jsonb

from recipes_rag.core.pipeline import PipelineResult
from recipes_rag.eval.results import VariantOutput, record_result

UPSERT_TRACE = (
    "INSERT INTO eval.result_traces (run_id, query_id, variant, trace, timings_ms, error)"
    " VALUES (%s, %s, %s, %s, %s, %s)"
    " ON CONFLICT (run_id, query_id, variant) DO UPDATE SET trace = EXCLUDED.trace,"
    " timings_ms = EXCLUDED.timings_ms, error = EXCLUDED.error, created_at = now()"
)
STORED = "SELECT query_id, variant FROM eval.results WHERE run_id = %s"
TRUNCATED = (
    "SELECT coalesce(sum((trace->>'rerank_truncated')::int), 0) FROM eval.result_traces WHERE run_id = %s"
)
DELETE_RESULT = "DELETE FROM eval.results WHERE run_id = %s AND query_id = %s AND variant = %s"


def record_pair(conn: Connection, run_id: str, query_id: str, variant: str, result: PipelineResult) -> None:
    """Write the result (if the query succeeded) and the trace together; overwrites an earlier attempt.

    A failed query stores only its trace with the error, so a resume can tell it from a finished one.
    """
    trace = result.trace.to_dict()
    with conn.transaction():
        if result.output is None:
            conn.execute(DELETE_RESULT, (run_id, query_id, variant))
        else:
            record_result(
                conn, run_id, query_id, variant, VariantOutput.model_validate(result.output.model_dump()),
                replace=True,
            )  # fmt: skip
        conn.execute(
            UPSERT_TRACE,
            (run_id, query_id, variant, Jsonb(trace), Jsonb(trace["timings_ms"]), trace["error"]),
        )


def stored_pairs(conn: Connection, run_id: str) -> set[tuple[str, str]]:
    """(query id, variant) pairs of the run that have a stored result."""
    return {(row[0], row[1]) for row in conn.execute(STORED, (run_id,)).fetchall()}


def run_rerank_truncated(conn: Connection, run_id: str) -> int:
    """Documents the reranker cut, over every stored trace of the run; unreranked traces hold null."""
    row = conn.execute(TRUNCATED, (run_id,))
    return int(row.fetchone()[0])  # pyright: ignore[reportOptionalSubscript]


def run_cost_usd(conn: Connection, run_id: str) -> float:
    row = conn.execute("SELECT coalesce(sum(cost_usd), 0) FROM llm_calls WHERE run_id = %s", (run_id,))
    return float(row.fetchone()[0])  # pyright: ignore[reportOptionalSubscript]
