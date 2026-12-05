"""`recipes-eval report results`: the `--run`, `--with`, `--allow-incomplete` and `--supersedes` options."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from recipes_rag.config import Settings
from recipes_rag.eval import paths
from recipes_rag.eval.freeze import assert_frozen
from recipes_rag.eval.metrics import data
from recipes_rag.eval.metrics.report import (
    ReportInputs,
    ReportTextError,
    ResultsReport,
    check_splits,
    compute_report,
    write_reports,
)

log = logging.getLogger(__name__)

SUMMARY_DIR = Path(__file__).resolve().parents[4] / "results"

type Loader = Callable[..., ReportInputs]


def results_command(
    args: argparse.Namespace,
    settings: Settings,
    *,
    load: Loader | None = None,
    summary_dir: Path | None = None,
) -> bool:
    """Compute the report and write the full report and the committed summary; False means exit 1."""
    split = data.run_split(args.run_id)
    check_splits(split, {run_id: data.run_split(run_id) for run_id in args.with_runs})  # before any read
    if args.supersedes is not None:
        data.run_split(args.supersedes)  # it goes into the committed summary, so it must look like a run id
    assert_frozen(settings)  # the thresholds, judge versions and diet choice are the frozen ones (FR-036)
    inputs = (load or data.load_inputs)(
        settings,
        args.run_id,
        args.with_runs,
        data_dir=Path(args.data_dir),
        allow_incomplete=args.allow_incomplete,
    )
    report: ResultsReport = compute_report(replace(inputs, supersedes=args.supersedes))
    texts = {q.text for q in inputs.queries}
    try:
        full, md, js = write_reports(
            report,
            run_id=args.run_id,
            full_dir=paths.reports_dir(args.data_dir),
            summary_dir=summary_dir or SUMMARY_DIR,
            titles=inputs.titles.values(),
            allowed_texts=texts,
        )
    except ReportTextError as exc:
        log.error("%s", exc)
        return False
    state = "PRELIMINARY" if report.summary["preliminary"] else "final"
    log.info("results report (%s): full %s; summary %s and %s", state, full, md, js)
    for comparison in report.summary["comparisons"]:
        if not comparison["exploratory"]:
            log.info("%s: %s", comparison["id"], comparison["verdict"])
    return True


def register_results(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    parser = subparsers.add_parser(
        "results", help="metrics of a run: full local report and committed summary"
    )
    parser.add_argument(
        "--run",
        dest="run_id",
        required=True,
        metavar="RUN_ID",
        help="the run to report on (G1 and G2 come only from it)",
    )
    parser.add_argument(
        "--with",
        dest="with_runs",
        action="append",
        default=[],
        metavar="RUN_ID",
        help="another run of the same split, for exploratory comparisons only (repeatable)",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="report although some (query, variant) pairs have no result",
    )
    parser.add_argument(
        "--supersedes",
        metavar="RUN_ID",
        help="note that the numbers of this earlier run were preliminary and are superseded",
    )
    parser.set_defaults(run=results_command)
