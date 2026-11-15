"""`recipes-eval report`: the set report `data/eval/reports/set.md` (FR-040), and `report results`."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from recipes_rag.config import Settings
from recipes_rag.dictionary import load_dictionary
from recipes_rag.eval import paths
from recipes_rag.eval.freeze_job import reviewed_empty
from recipes_rag.eval.queries.commands import open_session
from recipes_rag.eval.report import render_set_report

log = logging.getLogger(__name__)


def run_report(args: argparse.Namespace, settings: Settings) -> bool:
    with open_session(settings, load_dictionary(), Path(args.data_dir)) as session:
        queries = session.store.read_queries()
    reports = paths.reports_dir(args.data_dir)
    review = dict.fromkeys(reviewed_empty(reports / "empty_review.md"), "empty confirmed")
    target = reports / "set.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_set_report(queries, review=review), encoding="utf-8")
    log.info("set report written to %s (%d queries)", target, len(queries))
    return True


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    parser = subparsers.add_parser("report", help="write the set report (all queries and summary counts)")
    parser.set_defaults(run=run_report)
    sub = parser.add_subparsers(
        dest="report_command", metavar="WHAT"
    )  # optional: no WHAT writes the set report
    from recipes_rag.eval.metrics.commands import register_results

    register_results(sub)
