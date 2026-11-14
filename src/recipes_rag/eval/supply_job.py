"""`recipes-eval supply`: supply D per `feasible` query, the low-supply report and the replacement sheet.

Reads the judgments of the unfiltered pools, never `eval.ground_truth` for judging (FR-007); the ground
truth index is only used to propose replacement queries, the same way `queries propose` does.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from recipes_rag.config import Settings
from recipes_rag.core.topics import load_topics
from recipes_rag.db import connect
from recipes_rag.dictionary import Diet, load_dictionary
from recipes_rag.eval import paths
from recipes_rag.eval.guide import load_guide
from recipes_rag.eval.judges.base import decider_version
from recipes_rag.eval.judges.cache import read_answers, read_confidences
from recipes_rag.eval.judges.commands import _llm_version
from recipes_rag.eval.judges.decider import (
    BASE_REVISION,
    DECIDER_REPO,
    DECIDER_REVISION,
    QUESTION_TEMPLATE_VERSION,
)
from recipes_rag.eval.judges.pairs import constraint_question_ids, read_pool
from recipes_rag.eval.queries import files
from recipes_rag.eval.queries.commands import DEFAULT_TOPICS_PATH, export_proposals, open_session
from recipes_rag.eval.queries.model import EvalQuery, load_templates
from recipes_rag.eval.reference import POOL_DEPTH
from recipes_rag.eval.supply import (
    MIN_SUPPLY,
    SupplyInputs,
    compute_supply,
    low_supply,
    propose_replacements,
    replacements_per_template,
)
from recipes_rag.eval.validation.thresholds import read_thresholds

log = logging.getLogger(__name__)

POOL_SOURCE = "pool_unfiltered"
BACKENDS = ("claude_code", "bedrock")


def read_inputs(
    settings: Settings,
    queries: Sequence[EvalQuery],
    guide,
    dictionary,
    thresholds_path: str | Path,
    *,
    source: str = POOL_SOURCE,
) -> SupplyInputs:
    """Pool rows of `source` for the queries, with the judgments the states and D need."""
    thresholds, diet_judges = read_thresholds(Path(thresholds_path))
    llm_diets = frozenset(Diet(name) for name, judge in diet_judges.items() if judge == "llm")
    version = decider_version(
        repo=DECIDER_REPO,
        revision=DECIDER_REVISION,
        base_revision=BASE_REVISION,
        question_template_version=QUESTION_TEMPLATE_VERSION,
        guide_version=guide.version,
    )
    feasible = list(queries)
    with connect(settings) as conn:
        rows = read_pool(conn, splits=["dev", "test"], sources=[source], depth=POOL_DEPTH)
        pool: dict[str, list[int]] = {}
        for row in rows:
            pool.setdefault(row.query_id, []).append(row.recipe_id)
        constraint_pairs = [
            (recipe_id, question_id)
            for q in feasible
            for question_id in constraint_question_ids(q, dictionary, guide)
            for recipe_id in pool.get(q.query_id, ())
        ]
        topic_pairs = [(r, f"topic:{q.query_id}") for q in feasible for r in pool.get(q.query_id, ())]
        confidences = read_confidences(conn, "decider", version, constraint_pairs)
        llm_answers: dict[tuple[int, str], str] = {}
        grades: dict[tuple[int, str], str] = {}
        for backend in BACKENDS:
            llm = _llm_version(settings, backend, guide.version)
            for key, answer in read_answers(conn, "llm", llm, topic_pairs).items():
                grades.setdefault(key, answer)
            if llm_diets:
                for key, answer in read_answers(conn, "llm", llm, constraint_pairs).items():
                    llm_answers.setdefault(key, answer)
    return SupplyInputs(pool, confidences, llm_answers, grades, thresholds, version, llm_diets)


def render_report(queries: Sequence[EvalQuery], supply: dict[str, int], pool_sizes: dict[str, int]) -> str:
    live = [q for q in queries if q.kind == "feasible" and q.status in ("active", "frozen")]
    lines = [
        "# Supply D of the feasible queries",
        "",
        "D counts pooled recipes that satisfy the query and have topic grade 2 or 3; "
        f"the minimum is {MIN_SUPPLY} (FR-037). `unknown` and unjudged recipes do not count.",
        "",
        "| query | split | status | template | topic kind | text | pool | D |",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for q in sorted(live, key=lambda q: q.query_id):
        d = supply.get(q.query_id)
        flag = " (low supply)" if d is not None and d < MIN_SUPPLY else ""
        lines.append(
            f"| {q.query_id} | {q.split} | {q.status} | {q.template_id} | {q.topic_kind} | {q.text} "
            f"| {pool_sizes.get(q.query_id, 0)} | {d}{flag} |"
        )
    low = low_supply({q.query_id: supply[q.query_id] for q in live if q.query_id in supply})
    replaced = {q.replaces for q in queries if q.replaces}
    per_template = replacements_per_template(queries, replaced)
    lines += [
        "",
        f"Queries below the minimum: {len(low)} ({', '.join(low) or 'none'}).",
        "",
        "Replacements per template: "
        + (", ".join(f"{t} {n}" for t, n in per_template.items()) if per_template else "none")
        + ".",
        "",
    ]
    return "\n".join(lines)


def run_supply(args: argparse.Namespace, settings: Settings) -> bool:
    dictionary = load_dictionary()
    guide = load_guide(Path(args.guide))
    with open_session(settings, dictionary, Path(args.data_dir)) as session:
        queries = session.store.read_queries()
        inputs = read_inputs(
            settings, [q for q in queries if q.kind == "feasible"], guide, dictionary, args.thresholds
        )
        supply = compute_supply(queries, inputs, dictionary, guide)
        updated = [
            q.model_copy(update={"supply_d": supply[q.query_id]}) for q in queries if q.query_id in supply
        ]
        session.store.write_queries([q for q in updated if q.supply_d != _old(queries, q.query_id)])
        everything = session.store.read_queries()
        queries_file = Path(args.queries_file)
        previous, _ = files.read_queries_file(queries_file) if queries_file.is_file() else ({}, [])
        files.write_queries_file(queries_file, previous, everything)
        report_path = paths.reports_dir(args.data_dir) / "supply.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            render_report(everything, supply, {k: len(v) for k, v in inputs.pool.items()}), encoding="utf-8"
        )
        low_ids = low_supply({q.query_id: supply[q.query_id] for q in everything if q.query_id in supply})
        low_test = [
            q for q in everything if q.query_id in low_ids and q.split == "test" and q.status == "active"
        ]
        log.info(
            "supply written to %s; %d queries below %d (%d in test)",
            report_path,
            len(low_ids),
            MIN_SUPPLY,
            len(low_test),
        )
        if not low_test or not args.propose_replacements:
            return True
        proposed, notes = propose_replacements(
            low_test,
            existing=everything,
            seed=args.seed,
            topics=load_topics(Path(args.topics)),
            templates=load_templates(Path(args.templates)),
            dictionary=dictionary,
            index=session.index,
            support=session.support,
            per_query=args.per_query,
            attempts=args.attempts,
        )
    sheet = paths.sheets_dir(args.data_dir) / f"queries_test_replace_{args.seed}.toml"
    sheet.parent.mkdir(parents=True, exist_ok=True)
    export_proposals(
        sheet,
        [p.proposal for p in proposed],
        seed=args.seed,
        created_at=datetime.now(UTC).isoformat(),
        replaces=[p.replaces for p in proposed],
    )
    counts = Counter(p.replaces for p in proposed)
    log.info("replacement sheet %s: %s", sheet, ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for note in notes:
        log.warning("%s", note)
    return False


def _old(queries: Sequence[EvalQuery], query_id: str) -> int | None:
    return next(q.supply_d for q in queries if q.query_id == query_id)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    parser = subparsers.add_parser(
        "supply", help="compute supply D and propose replacements for test queries below the minimum"
    )
    parser.add_argument(
        "--propose-replacements",
        action="store_true",
        help="also write a sheet of replacement candidates for the test queries below the minimum",
    )
    parser.add_argument("--seed", type=int, default=1, help="seed of the replacement proposals")
    parser.add_argument("--per-query", type=int, default=3, help="candidates proposed for each query")
    parser.add_argument("--attempts", type=int, default=300)
    parser.add_argument("--guide", default=str(paths.GUIDE_PATH))
    parser.add_argument("--thresholds", default=str(paths.THRESHOLDS_PATH))
    parser.add_argument("--topics", default=str(DEFAULT_TOPICS_PATH))
    parser.add_argument("--templates", default=str(paths.TEMPLATES_PATH))
    parser.add_argument("--queries-file", default=str(paths.QUERIES_PATH))
    parser.set_defaults(run=run_supply)
