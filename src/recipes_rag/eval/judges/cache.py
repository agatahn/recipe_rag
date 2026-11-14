"""The judgment cache: one raw answer per recipe, question, judge and judge version (FR-024, J1-J3).

Failed attempts never become judgments: they are rows in `eval.judgment_failures`. A pair stays
pending after a transient failure and leaves the queue only for a permanent one (`too_long`, or an
invalid reply on three different runs, FR-025a). The caller owns the transaction.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace

from psycopg import Connection

from recipes_rag.eval.judges.base import Judgment, JudgmentFailure

INVALID_REPLY_RUNS_FOR_PERMANENT = 3

PENDING = """
    SELECT p.recipe_id, p.question_id
    FROM unnest(%(recipes)s::bigint[], %(questions)s::text[])
        WITH ORDINALITY AS p(recipe_id, question_id, ord)
    WHERE NOT EXISTS (
        SELECT 1 FROM eval.judgments j
        WHERE j.recipe_id = p.recipe_id AND j.question_id = p.question_id
          AND j.judge = %(judge)s AND j.judge_version = %(version)s
    ) AND NOT EXISTS (
        SELECT 1 FROM eval.judgment_failures f
        WHERE f.recipe_id = p.recipe_id AND f.question_id = p.question_id
          AND f.judge = %(judge)s AND f.judge_version = %(version)s AND f.permanent
    )
    ORDER BY p.ord
"""

STORE = """
    INSERT INTO eval.judgments (recipe_id, question_id, judge, judge_version, run_id, answer, confidence)
    SELECT * FROM unnest(
        %(recipes)s::bigint[], %(questions)s::text[], %(judges)s::text[], %(versions)s::text[],
        %(runs)s::text[], %(answers)s::text[], %(confidences)s::real[]
    )
    ON CONFLICT (recipe_id, question_id, judge, judge_version) DO NOTHING
    RETURNING 1
"""

PRIOR_INVALID_RUNS = """
    SELECT count(DISTINCT run_id) FROM eval.judgment_failures
    WHERE recipe_id = %s AND question_id = %s AND judge = %s AND judge_version = %s
      AND reason = 'invalid_reply' AND run_id <> %s
"""

INSERT_FAILURE = """
    INSERT INTO eval.judgment_failures
        (recipe_id, question_id, judge, judge_version, run_id, reason, permanent, raw)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""


def pending_pairs(
    conn: Connection, judge: str, judge_version: str, pairs: Iterable[tuple[int, str]]
) -> list[tuple[int, str]]:
    """The pairs still to judge, in input order, without repeats: not judged and not a permanent failure."""
    unique = list(dict.fromkeys(pairs))
    if not unique:
        return []
    rows = conn.execute(
        PENDING,
        {
            "recipes": [recipe_id for recipe_id, _ in unique],
            "questions": [question_id for _, question_id in unique],
            "judge": judge,
            "version": judge_version,
        },
    ).fetchall()
    return [(row[0], row[1]) for row in rows]


def store(conn: Connection, judgments: Sequence[Judgment]) -> int:
    """Insert raw judgments; an existing pair keeps its first answer and run. Returns the number inserted."""
    if not judgments:
        return 0
    rows = conn.execute(
        STORE,
        {
            "recipes": [j.recipe_id for j in judgments],
            "questions": [j.question_id for j in judgments],
            "judges": [j.judge for j in judgments],
            "versions": [j.judge_version for j in judgments],
            "runs": [j.run_id for j in judgments],
            "answers": [j.answer for j in judgments],
            "confidences": [j.confidence for j in judgments],
        },
    ).fetchall()
    return len(rows)


def _with_permanence(conn: Connection, failure: JudgmentFailure) -> JudgmentFailure:
    if failure.permanent or failure.reason != "invalid_reply":
        return failure
    row = conn.execute(
        PRIOR_INVALID_RUNS,
        (failure.recipe_id, failure.question_id, failure.judge, failure.judge_version, failure.run_id),
    ).fetchone()
    earlier_runs = int(row[0]) if row else 0
    return replace(failure, permanent=earlier_runs + 1 >= INVALID_REPLY_RUNS_FOR_PERMANENT)


def store_failures(conn: Connection, failures: Sequence[JudgmentFailure]) -> int:
    """Record failed attempts; `too_long` and the third invalid reply (on three runs) are permanent.

    Returns how many of the failures were stored as permanent.
    """
    permanent = 0
    for failure in failures:
        stored = _with_permanence(conn, failure)
        conn.execute(
            INSERT_FAILURE,
            (
                stored.recipe_id,
                stored.question_id,
                stored.judge,
                stored.judge_version,
                stored.run_id,
                stored.reason,
                stored.permanent,
                stored.raw,
            ),
        )
        permanent += int(stored.permanent)
    return permanent


def read_confidences(
    conn: Connection, judge: str, judge_version: str, pairs: Iterable[tuple[int, str]]
) -> dict[tuple[int, str], float]:
    """The stored confidence (P(yes)) of each judged pair; pairs without a judgment are absent."""
    unique = list(dict.fromkeys(pairs))
    if not unique:
        return {}
    rows = conn.execute(
        "SELECT j.recipe_id, j.question_id, j.confidence"
        " FROM unnest(%(recipes)s::bigint[], %(questions)s::text[]) AS p(recipe_id, question_id)"
        " JOIN eval.judgments j ON j.recipe_id = p.recipe_id AND j.question_id = p.question_id"
        " WHERE j.judge = %(judge)s AND j.judge_version = %(version)s AND j.confidence IS NOT NULL",
        {
            "recipes": [recipe_id for recipe_id, _ in unique],
            "questions": [question_id for _, question_id in unique],
            "judge": judge,
            "version": judge_version,
        },
    ).fetchall()
    return {(row[0], row[1]): float(row[2]) for row in rows}


def read_answers(
    conn: Connection, judge: str, judge_version: str, pairs: Iterable[tuple[int, str]]
) -> dict[tuple[int, str], str]:
    """The stored raw answer of each judged pair (for example a topic grade `0`-`3`)."""
    unique = list(dict.fromkeys(pairs))
    if not unique:
        return {}
    rows = conn.execute(
        "SELECT j.recipe_id, j.question_id, j.answer"
        " FROM unnest(%(recipes)s::bigint[], %(questions)s::text[]) AS p(recipe_id, question_id)"
        " JOIN eval.judgments j ON j.recipe_id = p.recipe_id AND j.question_id = p.question_id"
        " WHERE j.judge = %(judge)s AND j.judge_version = %(version)s",
        {
            "recipes": [recipe_id for recipe_id, _ in unique],
            "questions": [question_id for _, question_id in unique],
            "judge": judge,
            "version": judge_version,
        },
    ).fetchall()
    return {(row[0], row[1]): str(row[2]) for row in rows}


def discard_run(conn: Connection, run_id: str) -> int:
    """Delete every judgment written under `run_id` (after a context leak, FR-022a); returns the count."""
    cursor = conn.execute("DELETE FROM eval.judgments WHERE run_id = %s", (run_id,))
    return cursor.rowcount


class PostgresJudgmentCache:
    """The runners' cache protocol over one connection; every write is committed at once so that
    work survives a usage-limit stop or a crash."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def pending(
        self, judge: str, judge_version: str, pairs: Iterable[tuple[int, str]]
    ) -> list[tuple[int, str]]:
        return pending_pairs(self._conn, judge, judge_version, pairs)

    def store(self, judgments: Sequence[Judgment]) -> int:
        inserted = store(self._conn, judgments)
        self._conn.commit()
        return inserted

    def store_failures(self, failures: Sequence[JudgmentFailure]) -> int:
        count = store_failures(self._conn, failures)
        self._conn.commit()
        return count

    def discard_run(self, run_id: str) -> int:
        count = discard_run(self._conn, run_id)
        self._conn.commit()
        return count
