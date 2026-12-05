"""Reads everything the results report needs from the database and the frozen files.

Reading only: stored results, traces, judgments, tags, costs and the frozen inputs. The judge versions,
thresholds and per-diet judge choice are the frozen ones (FR-036); the caller checks the freeze first.
"""

from __future__ import annotations

import logging
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from psycopg import Connection, sql

from recipes_rag.config import Settings
from recipes_rag.core.embeddings import MODELS
from recipes_rag.db import connect
from recipes_rag.dictionary import Diet, load_dictionary
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import paths
from recipes_rag.eval.guide import load_guide
from recipes_rag.eval.judges.cache import read_answers, read_confidences
from recipes_rag.eval.judges.pairs import constraint_question_ids, read_pool
from recipes_rag.eval.metrics.model import ResultRow
from recipes_rag.eval.metrics.report import ReportInputs
from recipes_rag.eval.metrics.states import JudgedData
from recipes_rag.eval.metrics.stats import PrimarySpec, parse_expected
from recipes_rag.eval.queries import files
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.reference import POOL_DEPTH
from recipes_rag.eval.runs import freeze as variant_freeze
from recipes_rag.eval.runs.runner import read_summary
from recipes_rag.eval.store import read_system_tags
from recipes_rag.eval.validation.thresholds import read_thresholds
from recipes_rag.index.runs import load_runs

log = logging.getLogger(__name__)

ENVIRONMENT = (
    "the author's laptop: local PostgreSQL, the bge and Qwen query embeddings on its GPU, "
    "cloud calls from there to eu-north-1"
)
RESULTS_SQL = (
    "SELECT variant, query_id, status, recipe_ids FROM eval.results WHERE run_id = ANY(%s)"
    " ORDER BY query_id, variant"
)
TRACES_SQL = "SELECT variant, query_id, trace FROM eval.result_traces WHERE run_id = ANY(%s)"
COSTS_SQL = (
    "SELECT variant, coalesce(sum(cost_usd), 0) FROM llm_calls WHERE run_id = ANY(%s) GROUP BY variant"
)
FAILED_SQL = """
    SELECT f.recipe_id, f.question_id
    FROM unnest(%(recipes)s::bigint[], %(questions)s::text[]) AS p(recipe_id, question_id)
    JOIN eval.judgment_failures f ON f.recipe_id = p.recipe_id AND f.question_id = p.question_id
    WHERE f.permanent AND f.judge = %(judge)s AND f.judge_version = ANY(%(versions)s)
"""


def run_split(run_id: str) -> str:
    """`dev` or `test`: the first part of a run id (R8)."""
    split = run_id.split("-", 1)[0]
    if split not in ("dev", "test"):
        raise EvalInputError(f"cannot read the split from run id {run_id!r}")
    return split


RUN_STAMP = re.compile(r"(\d{8}T\d{6})Z$")


def dev_runs_before(run_ids: Iterable[str], freeze_created_at: str | datetime | None) -> int:
    """How many dev runs were made before the variant freeze (FR-031a); all of them without a freeze.

    A dev run id ends in its UTC start time (`...-20261115T103619Z`). An id without one cannot be placed
    in time and does not count as made before the freeze.
    """
    if freeze_created_at is None:
        return len(set(run_ids))
    frozen_at = (
        freeze_created_at
        if isinstance(freeze_created_at, datetime)
        else datetime.fromisoformat(freeze_created_at)
    )
    count = 0
    for run_id in set(run_ids):
        match = RUN_STAMP.search(run_id)
        if match and datetime.strptime(match.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=UTC) < frozen_at:
            count += 1
    return count


def read_results(conn: Connection, run_ids: Sequence[str]) -> list[ResultRow]:
    rows = conn.execute(RESULTS_SQL, (list(run_ids),)).fetchall()
    return [ResultRow(r[0], r[1], r[2], tuple(r[3])) for r in rows]


def read_traces(conn: Connection, run_ids: Sequence[str]) -> dict[tuple[str, str], Mapping[str, Any]]:
    return {(r[0], r[1]): r[2] for r in conn.execute(TRACES_SQL, (list(run_ids),)).fetchall()}


def _read_failed(
    conn: Connection, judge: str, versions: Sequence[str], pairs: Sequence[tuple[int, str]]
) -> set[tuple[int, str]]:
    if not pairs or not versions:
        return set()
    rows = conn.execute(
        FAILED_SQL,
        {
            "recipes": [r for r, _ in pairs],
            "questions": [q for _, q in pairs],
            "judge": judge,
            "versions": list(versions),
        },
    ).fetchall()
    return {(r[0], r[1]) for r in rows}


def read_judged(
    conn: Connection,
    recipes: Mapping[str, Sequence[int]],
    questions: Mapping[str, Sequence[str]],
    feasible: set[str],
    frozen: Mapping[str, Any],
    thresholds_path: Path,
) -> JudgedData:
    """The cached judgments of the frozen judge versions for every (recipe, question) the report needs."""
    thresholds, diet_judges = read_thresholds(thresholds_path)
    llm_diets = frozenset(Diet(d) for d, judge in diet_judges.items() if judge == "llm")
    decider_versions: list[str] = list(frozen["judge_versions"]["decider"])
    llm_versions: list[str] = list(frozen["judge_versions"]["llm"])
    constraint_pairs = [
        (r, q) for query, ids in recipes.items() for r in ids for q in questions.get(query, ())
    ]
    topic_pairs = [(r, f"topic:{query}") for query in feasible for r in recipes.get(query, ())]
    confidences: dict[tuple[int, str], float] = {}
    for version in decider_versions:
        for key, value in read_confidences(conn, "decider", version, constraint_pairs).items():
            confidences.setdefault(key, value)
    llm_answers: dict[tuple[int, str], str] = {}
    for version in llm_versions:
        for key, answer in read_answers(conn, "llm", version, [*topic_pairs, *constraint_pairs]).items():
            llm_answers.setdefault(key, answer)
    failed = _read_failed(conn, "decider", decider_versions, constraint_pairs)
    failed |= _read_failed(conn, "llm", llm_versions, [*topic_pairs, *constraint_pairs])
    return JudgedData(confidences, llm_answers, frozenset(failed), thresholds, llm_diets)


def _primaries(frozen: Mapping[str, Any]) -> list[PrimarySpec]:
    specs: list[PrimarySpec] = []
    for item in frozen.get("primary_comparisons", ()):
        variants = (str(item["variants"][0]), str(item["variants"][1]))
        specs.append(
            PrimarySpec(
                str(item["id"]), variants, str(item["metric"]), parse_expected(item["expected"], variants)
            )
        )
    return specs


def _storage(conn: Connection) -> dict[str, int]:
    found: dict[str, int] = {}
    for key, model in MODELS.items():
        query = sql.SQL("SELECT sum(pg_column_size({})) FROM recipes").format(sql.Identifier(model.column))
        row = conn.execute(query).fetchone()
        if row is not None and row[0] is not None:
            found[key] = int(row[0])
    return found


def _run_summary(reports_dir: Path, run_id: str) -> Mapping[str, Any]:
    """The summary file the runner wrote for the run; empty when there is none."""
    summary = read_summary(reports_dir, run_id)
    if summary is not None:
        return summary
    if run_split(run_id) == "test":
        log.warning(
            "no run_%s.json in %s: the report will lack the fingerprint and the reranker", run_id, reports_dir
        )
    return {}


def load_inputs(
    settings: Settings,
    run_id: str,
    with_run_ids: Sequence[str],
    *,
    data_dir: Path,
    allow_incomplete: bool,
) -> ReportInputs:
    split = run_split(run_id)
    dictionary = load_dictionary()
    guide = load_guide(paths.GUIDE_PATH)
    frozen = tomllib.loads(paths.FREEZE_PATH.read_text(encoding="utf-8"))
    _, all_queries = files.read_queries_file(paths.QUERIES_PATH)
    queries: list[EvalQuery] = [q for q in all_queries if q.split == split and q.status != "replaced"]
    feasible = {q.query_id for q in queries if q.kind == "feasible"}
    questions = {
        q.query_id: constraint_question_ids(q, dictionary, guide)
        for q in queries
        if q.kind != "contradiction"
    }
    all_runs = [run_id, *with_run_ids]
    with connect(settings) as conn:
        results = read_results(conn, [run_id])
        with_results = read_results(conn, list(with_run_ids)) if with_run_ids else []
        traces = read_traces(conn, [run_id])
        pool_rows = read_pool(conn, splits=[split], sources=["pool_unfiltered"], depth=POOL_DEPTH)
        pool: dict[str, list[int]] = {}
        for row in pool_rows:
            pool.setdefault(row.query_id, []).append(row.recipe_id)
        needed: dict[str, list[int]] = {}
        for row in [*results, *with_results]:
            needed.setdefault(row.query_id, []).extend(row.recipe_ids)
        for query_id, ids in pool.items():
            needed.setdefault(query_id, []).extend(ids)
        needed = {q: list(dict.fromkeys(ids)) for q, ids in needed.items() if q in questions}
        judged = read_judged(conn, needed, questions, feasible, frozen, paths.THRESHOLDS_PATH)
        returned_ids = sorted({r for row in results for r in row.recipe_ids})
        title_rows = conn.execute(
            "SELECT id, title FROM recipes WHERE id = ANY(%s)", (returned_ids,)
        ).fetchall()
        cost_rows = [(r[0], float(r[1])) for r in conn.execute(COSTS_SQL, (all_runs,)).fetchall()]
        # SC-008 is about this run alone, never the `--with` runs
        run_cost = sum(float(r[1]) for r in conn.execute(COSTS_SQL, ([run_id],)).fetchall())
        dev_run_ids = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT run_id FROM eval.results WHERE run_id LIKE 'dev-%'"
            ).fetchall()
        ]
        tags = read_system_tags(conn)
        storage = _storage(conn)
    freeze = variant_freeze.read_variant_freeze()
    record = freeze if split == "test" else None
    run_summary = _run_summary(paths.reports_dir(data_dir), run_id)
    return ReportInputs(
        run_ids=(run_id,),
        with_run_ids=tuple(with_run_ids),
        split=split,
        queries=queries,
        results=results,
        with_results=with_results,
        traces=traces,
        judged=judged,
        questions=questions,
        pool=pool,
        tags=tags,
        dictionary=dictionary,
        primaries=_primaries(frozen),
        llm_cost_rows=cost_rows,
        storage_bytes=storage,
        embedding_runs=load_runs(data_dir),
        fingerprint=run_summary.get("fingerprint"),
        reranker=run_summary.get("reranker"),
        run_cost_usd=run_cost,
        eval_freeze=str(frozen.get("git_tag", "eval-freeze")),
        variant_freeze=f"variants-freeze-{record['number']}" if record else None,
        dev_run_count=dev_runs_before(dev_run_ids, freeze["created_at"] if freeze else None),
        environment=ENVIRONMENT,
        titles={int(r[0]): str(r[1]) for r in title_rows},
        judge_versions={k: list(v) for k, v in frozen["judge_versions"].items()},
        allow_incomplete=allow_incomplete,
    )
