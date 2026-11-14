"""`recipes-eval empty-review export|import`: the author's manual check of the `empty` queries (FR-038)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from recipes_rag.config import Settings
from recipes_rag.db import connect
from recipes_rag.dictionary import load_dictionary
from recipes_rag.eval import paths
from recipes_rag.eval.empty_review import (
    TOP_UNKNOWN,
    ReviewQueue,
    apply_review,
    build_queue,
    export_review,
    import_review,
)
from recipes_rag.eval.guide import load_guide
from recipes_rag.eval.queries import files
from recipes_rag.eval.queries.commands import DEFAULT_TOPICS_PATH, open_session
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.store import fetch_recipe_texts, write_empty_review
from recipes_rag.eval.supply_job import read_inputs

log = logging.getLogger(__name__)

CONTROL_SOURCE = "empty_check"


def _write_queries_file(queries_file: Path, everything: list[EvalQuery]) -> None:
    previous, _ = files.read_queries_file(queries_file) if queries_file.is_file() else ({}, [])
    files.write_queries_file(queries_file, previous, everything)


def run_export(args: argparse.Namespace, settings: Settings) -> bool:
    dictionary = load_dictionary()
    guide = load_guide(Path(args.guide))
    with open_session(settings, dictionary, Path(args.data_dir)) as session:
        queries = session.store.read_queries()
    empties = [q for q in queries if q.kind == "empty" and q.status == "active" and q.split == args.split]
    inputs = read_inputs(settings, empties, guide, dictionary, args.thresholds, source=CONTROL_SOURCE)
    queues: list[ReviewQueue] = [build_queue(q, inputs, dictionary, guide) for q in empties]
    with connect(settings) as conn:
        recipes = fetch_recipe_texts(conn, sorted({r for q in queues for r in q.reviewed}))
    sheet = paths.sheets_dir(args.data_dir) / f"empty_review_{args.split}.toml"
    export_review(sheet, empties, queues, recipes, seed=args.seed)
    for queue in queues:
        log.info(
            "%s: %d satisfying and %d unknown recipes to read (%d unknown not reviewed)",
            queue.query_id,
            len(queue.satisfying),
            len(queue.unknown),
            queue.unknown_not_reviewed,
        )
    log.info("sheet %s: %d recipes to read", sheet, sum(len(q.reviewed) for q in queues))
    return True


def run_import(args: argparse.Namespace, settings: Settings) -> bool:
    dictionary = load_dictionary()
    outcomes = import_review(Path(args.sheet))
    with open_session(settings, dictionary, Path(args.data_dir)) as session:
        changed, report = apply_review(session.store.read_queries(), outcomes)
        session.store.write_queries(changed)
        stored = write_empty_review(session.conn, outcomes, sheet=Path(args.sheet).stem)
        log.info("%d review answers stored in eval.empty_review", stored)
        _write_queries_file(Path(args.queries_file), session.store.read_queries())
    lines = [
        "# Review of the empty queries",
        "",
        "Emptiness is confirmed for the control set the author read, not for the whole corpus. "
        f"Unknown recipes beyond the {TOP_UNKNOWN} most likely ones per query were not reviewed.",
        "",
        "| query | recipes read | confirmed matches | outcome |",
        "|---|---:|---:|---|",
    ]
    for query_id in sorted(report.reviewed):
        matches = report.matches[query_id]
        outcome = "replace the query" if matches else "empty confirmed"
        lines.append(f"| {query_id} | {report.reviewed[query_id]} | {matches} | {outcome} |")
    path = paths.reports_dir(args.data_dir) / "empty_review.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    moved = [q.query_id for q in changed]
    log.info("review recorded in %s; %d queries moved out of empty: %s", path, len(moved), moved or "none")
    if moved and args.propose_replacements:
        _propose(args, settings, dictionary, changed)
    return not moved


def _propose(args: argparse.Namespace, settings: Settings, dictionary, moved: list[EvalQuery]) -> None:
    from datetime import UTC, datetime

    from recipes_rag.core.topics import load_topics
    from recipes_rag.eval.queries.commands import export_proposals
    from recipes_rag.eval.queries.model import load_templates
    from recipes_rag.eval.supply import propose_replacements

    with open_session(settings, dictionary, Path(args.data_dir)) as session:
        found, notes = propose_replacements(
            moved,
            existing=session.store.read_queries(),
            seed=args.seed,
            topics=load_topics(Path(args.topics)),
            templates=load_templates(Path(args.templates)),
            dictionary=dictionary,
            index=session.index,
            support=session.support,
            per_query=args.per_query,
            attempts=args.attempts,
        )
    sheet = paths.sheets_dir(args.data_dir) / f"queries_test_replace_empty_{args.seed}.toml"
    export_proposals(
        sheet,
        [p.proposal for p in found],
        seed=args.seed,
        created_at=datetime.now(UTC).isoformat(),
        replaces=[p.replaces for p in found],
    )
    log.info("replacement sheet %s: %d candidates", sheet, len(found))
    for note in notes:
        log.warning("%s", note)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    parser = subparsers.add_parser("empty-review", help="read the control sets of the empty queries")
    sub = parser.add_subparsers(dest="action", required=True, metavar="ACTION")
    export = sub.add_parser("export", help="write the sheet of recipes to read")
    export.add_argument("--split", choices=["dev", "test"], default="test")
    export.add_argument("--seed", type=int, default=1)
    export.add_argument("--guide", default=str(paths.GUIDE_PATH))
    export.add_argument("--thresholds", default=str(paths.THRESHOLDS_PATH))
    export.set_defaults(run=run_export)
    imp = sub.add_parser("import", help="record the answers of a filled sheet")
    imp.add_argument("sheet")
    imp.add_argument("--queries-file", default=str(paths.QUERIES_PATH))
    imp.add_argument(
        "--propose-replacements",
        action="store_true",
        help="write a sheet of candidates that replace the queries the review moved out of empty",
    )
    imp.add_argument("--seed", type=int, default=1, help="seed of the replacement proposals")
    imp.add_argument("--per-query", type=int, default=3)
    imp.add_argument("--attempts", type=int, default=300)
    imp.add_argument("--topics", default=str(DEFAULT_TOPICS_PATH))
    imp.add_argument("--templates", default=str(paths.TEMPLATES_PATH))
    imp.set_defaults(run=run_import)
