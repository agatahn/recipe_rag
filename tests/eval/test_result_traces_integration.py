"""Results and traces in one transaction (T051)."""

from __future__ import annotations

import psycopg
import pytest

from recipes_rag.core.pipeline import PipelineResult, Trace, VariantOutput
from recipes_rag.eval.runs.store import record_pair, run_cost_usd, run_rerank_truncated, stored_pairs

pytestmark = pytest.mark.integration


@pytest.fixture
def conn(pg_conn: psycopg.Connection) -> psycopg.Connection:
    pg_conn.execute("TRUNCATE eval.queries CASCADE")  # also clears what refers to it, left by other tests
    pg_conn.execute("DELETE FROM llm_calls")
    pg_conn.execute(
        "INSERT INTO eval.queries (query_id, text, kind, split, topic_kind, constraints, candidate_count,"
        " template_id, status) VALUES ('dev-feasible-01', 'soup', 'feasible', 'dev', 'concrete', '{}', 5,"
        " 't', 'active')"
    )
    pg_conn.commit()
    return pg_conn


def ok_result() -> PipelineResult:
    trace = Trace(variant="v0_bge", timings_ms={"total": 5, "embed": 2})
    return PipelineResult(VariantOutput(recipe_ids=[1, 2], answer="a", status="ok"), trace)


def failed_result() -> PipelineResult:
    return PipelineResult(None, Trace(variant="v0_bge", error="boom"))


def counts(conn: psycopg.Connection) -> tuple[int, int]:
    results = conn.execute("SELECT count(*) FROM eval.results").fetchone()
    traces = conn.execute("SELECT count(*) FROM eval.result_traces").fetchone()
    assert results is not None
    assert traces is not None
    return results[0], traces[0]


def test_a_result_and_its_trace_are_written_together(conn: psycopg.Connection) -> None:
    record_pair(conn, "r1", "dev-feasible-01", "v0_bge", ok_result())
    conn.commit()
    assert counts(conn) == (1, 1)
    assert stored_pairs(conn, "r1") == {("dev-feasible-01", "v0_bge")}
    row = conn.execute("SELECT timings_ms, error FROM eval.result_traces").fetchone()
    assert row is not None
    assert row[0] == {"total": 5, "embed": 2}
    assert row[1] is None


def test_a_failed_pair_writes_only_the_trace(conn: psycopg.Connection) -> None:
    record_pair(conn, "r1", "dev-feasible-01", "v0_bge", failed_result())
    conn.commit()
    assert counts(conn) == (0, 1)
    assert stored_pairs(conn, "r1") == set()  # a resume will run it again
    error = conn.execute("SELECT error FROM eval.result_traces").fetchone()
    assert error is not None
    assert error[0] == "boom"


def test_a_resume_overwrites_the_failed_attempt(conn: psycopg.Connection) -> None:
    record_pair(conn, "r1", "dev-feasible-01", "v0_bge", failed_result())
    record_pair(conn, "r1", "dev-feasible-01", "v0_bge", ok_result())
    conn.commit()
    assert counts(conn) == (1, 1)
    error = conn.execute("SELECT error FROM eval.result_traces").fetchone()
    assert error is not None
    assert error[0] is None


def test_an_invalid_result_rolls_the_trace_back(conn: psycopg.Connection) -> None:
    bad = PipelineResult(
        VariantOutput.model_construct(recipe_ids=[1, 1], answer="a", status="ok"), Trace(variant="v0_bge")
    )
    with pytest.raises(Exception, match="duplicate"):
        record_pair(conn, "r1", "dev-feasible-01", "v0_bge", bad)
    conn.rollback()
    assert counts(conn) == (0, 0)


def test_run_cost_sums_the_llm_calls_of_the_run(conn: psycopg.Connection) -> None:
    for cost in (0.25, 0.5):
        conn.execute(
            "INSERT INTO llm_calls (run_id, query_id, variant, step, model, backend, cost_usd)"
            " VALUES ('r1', 'q', 'v', 'answer', 'm', 'bedrock', %s)",
            (cost,),
        )
    conn.commit()
    assert run_cost_usd(conn, "r1") == pytest.approx(0.75)
    assert run_cost_usd(conn, "other") == 0


def test_truncated_documents_are_summed_over_the_traces_of_the_run(conn: psycopg.Connection) -> None:
    for variant, truncated in (("v1", 2), ("v1_no_fts", 3), ("v0_bge", None)):
        trace = Trace(variant=variant, rerank_truncated=truncated, error="boom")
        record_pair(conn, "r1", "dev-feasible-01", variant, PipelineResult(None, trace))
    conn.commit()
    assert run_rerank_truncated(conn, "r1") == 5
    assert run_rerank_truncated(conn, "other") == 0
