"""`recipes-eval freeze --reason TEXT` and `freeze --check`: write and verify the test-set freeze (FR-039)."""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

from recipes_rag.config import Settings
from recipes_rag.core.topics import DEFAULT_TOPICS_PATH
from recipes_rag.db import connect
from recipes_rag.dictionary import load_dictionary
from recipes_rag.eval import paths
from recipes_rag.eval.freeze import (
    FreezeInputs,
    FreezePaths,
    check_freeze,
    eligibility_problems,
    next_number,
    read_freeze,
    write_freeze,
)
from recipes_rag.eval.guide import load_guide
from recipes_rag.eval.judges.base import decider_version
from recipes_rag.eval.judges.commands import _llm_version
from recipes_rag.eval.judges.decider import (
    BASE_REVISION,
    DECIDER_REPO,
    DECIDER_REVISION,
    QUESTION_TEMPLATE_VERSION,
)
from recipes_rag.eval.queries import files
from recipes_rag.eval.queries.checks import check_split_counts
from recipes_rag.eval.queries.commands import open_session
from recipes_rag.eval.store import ground_truth_fingerprint
from recipes_rag.eval.validation.thresholds import read_thresholds

log = logging.getLogger(__name__)

REVIEW_ROW = re.compile(
    r"^\|\s*(test-empty-\d+)\s*\|\s*\d+\s*\|\s*0\s*\|\s*empty confirmed\s*\|", re.MULTILINE
)
BACKENDS = ("claude_code", "bedrock")  # the primary backend first (FR-022b)


def default_paths() -> FreezePaths:
    return FreezePaths(
        queries=paths.QUERIES_PATH,
        guide=paths.GUIDE_PATH,
        thresholds=paths.THRESHOLDS_PATH,
        topics=DEFAULT_TOPICS_PATH,
        templates=paths.TEMPLATES_PATH,
        dictionary=paths.DICTIONARY_PATH,
    )


def current_inputs(settings: Settings, freeze_paths: FreezePaths | None = None) -> FreezeInputs:
    """The inputs of the freeze as they are now."""
    where = freeze_paths or default_paths()
    guide = load_guide(where.guide)
    _, diet_judges = read_thresholds(where.thresholds)
    with connect(settings) as conn:
        ground_truth = ground_truth_fingerprint(conn)
    return FreezeInputs(
        paths=where,
        ground_truth=ground_truth,
        judge_versions={
            "decider": [
                decider_version(
                    repo=DECIDER_REPO,
                    revision=DECIDER_REVISION,
                    base_revision=BASE_REVISION,
                    question_template_version=QUESTION_TEMPLATE_VERSION,
                    guide_version=guide.version,
                )
            ],
            "llm": [_llm_version(settings, backend, guide.version) for backend in BACKENDS],
        },
        diet_judge=diet_judges,
    )


def reviewed_empty(report: Path) -> set[str]:
    """The `empty` queries the review confirmed as having no match."""
    if not report.is_file():
        return set()
    return set(REVIEW_ROW.findall(report.read_text(encoding="utf-8")))


def run_freeze(args: argparse.Namespace, settings: Settings) -> bool:
    record_path = Path(args.freeze_file)
    if args.check:
        if not record_path.is_file():
            log.error("no freeze record at %s", record_path)
            return False
        record = read_freeze(record_path)
        problems = check_freeze(record, current_inputs(settings))
        for problem in problems:
            log.error("%s", problem)
        if not problems:
            log.info("freeze %s holds: nothing changed", record["number"])
        return not problems
    dictionary = load_dictionary()
    with open_session(settings, dictionary, Path(args.data_dir)) as session:
        queries = session.store.read_queries()
        problems = [
            *check_split_counts(queries, "test"),
            *eligibility_problems(
                queries, reviewed_empty(paths.reports_dir(args.data_dir) / "empty_review.md")
            ),
        ]
        if problems:
            for problem in problems:
                log.error("cannot freeze: %s", problem)
            return False
        frozen = [
            q.model_copy(update={"status": "frozen"})
            for q in queries
            if q.split == "test" and q.status == "active"
        ]
        session.store.write_queries(frozen)
        previous, _ = files.read_queries_file(paths.QUERIES_PATH)
        files.write_queries_file(paths.QUERIES_PATH, previous, session.store.read_queries())
    number = next_number(record_path)
    write_freeze(record_path, current_inputs(settings), reason=args.reason, number=number)
    log.info(
        "freeze %d written to %s; commit queries.json, thresholds.toml and freeze.toml, "
        "then `git tag eval-freeze-%d`",
        number,
        record_path,
        number,
    )
    return True


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    parser = subparsers.add_parser("freeze", help="freeze the test set, or check that it is still frozen")
    parser.add_argument("--reason", default="", help="why the test set is frozen (required unless --check)")
    parser.add_argument(
        "--check", action="store_true", help="verify the freeze record and exit 1 on a change"
    )
    parser.add_argument("--freeze-file", default=str(paths.FREEZE_PATH))
    parser.set_defaults(run=_run)


def _run(args: argparse.Namespace, settings: Settings) -> bool:
    if not args.check and not args.reason.strip():
        log.error("a freeze needs a reason: freeze --reason TEXT")
        return False
    return run_freeze(args, settings)
