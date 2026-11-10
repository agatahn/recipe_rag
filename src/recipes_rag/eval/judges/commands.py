"""`recipes-eval judge check|run` (contracts/cli.md).

`judge check` proves that each judge can run: the Decider loads at the pinned revisions, Claude Code
answers a calibration call and reports its input baseline, and with `--backend bedrock` one Bedrock
answer arrives. `judge run` judges the pending pairs of the reference pools with one judge. A pair that
is already judged under the same judge version is skipped, so a repeat run makes no model call.
"""

from __future__ import annotations

import argparse
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from recipes_rag.config import Settings
from recipes_rag.core.llm_calls import ModelCall, record_call
from recipes_rag.db import apply_schema, connect
from recipes_rag.dictionary import load_dictionary
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import paths
from recipes_rag.eval.guide import load_guide
from recipes_rag.eval.judges.base import ConstraintJudge, LlmBackend, check_judge_model
from recipes_rag.eval.judges.bedrock import BedrockBackend
from recipes_rag.eval.judges.cache import PostgresJudgmentCache
from recipes_rag.eval.judges.claude_code import ClaudeCodeBackend
from recipes_rag.eval.judges.llm import reply_schema
from recipes_rag.eval.judges.pairs import build_plan, read_pool
from recipes_rag.eval.judges.runner import RunSummary, judge_pairs, judge_with_decider, project_cost
from recipes_rag.eval.store import fetch_recipe_texts, read_queries

log = logging.getLogger(__name__)

SOURCES = ("pool_unfiltered", "reference", "rejected", "empty_check")
DEFAULT_DEPTH = 100
CHECK_SYSTEM = "Reply with JSON only."
CHECK_USER = 'Question: Is water wet? Reply with {"answer": "yes"}.'


class CheckedBackend(LlmBackend, Protocol):
    """A backend that can measure its baseline and release its working directory."""

    def calibrate(self) -> int: ...

    def close(self) -> None: ...


def _load_decider(settings: Settings, guide_version: int) -> ConstraintJudge:
    from recipes_rag.eval.judges.decider import load_decider

    return load_decider(guide_version=guide_version)


@dataclass(frozen=True)
class Factories:
    """How the judges are built; replaced by fakes in tests."""

    decider: Callable[[Settings, int], ConstraintJudge]
    claude: Callable[[Settings], CheckedBackend]
    bedrock: Callable[[Settings], LlmBackend]


FACTORIES = Factories(
    decider=_load_decider,
    claude=lambda settings: ClaudeCodeBackend(settings),
    bedrock=lambda settings: BedrockBackend(settings),
)


def run_check(args: argparse.Namespace, settings: Settings) -> bool:
    guide = load_guide(Path(args.guide))
    check_judge_model(settings)
    decider = FACTORIES.decider(settings, guide.version)
    log.info("Decider ready: %s", decider.version)
    claude = FACTORIES.claude(settings)
    try:
        baseline = claude.calibrate()
    finally:
        claude.close()
    log.info("Claude Code ready: baseline %s input tokens", baseline)
    if args.backend == "bedrock":
        reply = FACTORIES.bedrock(settings).complete(CHECK_SYSTEM, CHECK_USER, reply_schema("constraint"))
        log.info(
            "Bedrock ready: %s answered %s (%s tokens in, %s out, %s USD)",
            reply.model,
            dict(reply.content),
            reply.tokens_in,
            reply.tokens_out,
            reply.cost_usd,
        )
    return True


def _log_summary(summary: RunSummary) -> None:
    log.info(
        "judge run %s: %s pairs, %s already done, %s judged, %s calls, failures %s, %s remaining; "
        "tokens %s in / %s out, billed %s USD, list-price equivalent %s USD",
        summary.run_id,
        summary.requested,
        summary.cached,
        summary.judged,
        summary.calls,
        summary.failures or "none",
        summary.remaining,
        summary.tokens_in,
        summary.tokens_out,
        summary.cost_usd,
        summary.cost_equivalent_usd,
    )
    if summary.stopped == "usage_limit":
        log.warning("stopped at the usage limit; %s pairs remain, rerun to resume", summary.remaining)
    if summary.stopped == "context_leak":
        log.error("stopped on a context leak; %s judgments of this run were discarded", summary.discarded)


def run_judging(args: argparse.Namespace, settings: Settings) -> bool:
    guide = load_guide(Path(args.guide))
    dictionary = load_dictionary()
    splits = [args.split] if args.split else ["dev", "test"]
    sources = args.source or list(SOURCES)
    with connect(settings) as conn:
        apply_schema(conn)
        queries = [q for q in read_queries(conn) if q.split in splits]
        pool = read_pool(conn, splits=splits, sources=sources, depth=args.depth)
        plan = build_plan(queries, pool, dictionary, guide)
        if not plan.llm_tasks:
            log.info(
                "no pairs to judge: eval.reference has no rows for splits %s and sources %s "
                "(run `reference build` first)",
                splits,
                sources,
            )
            return True
        recipes = fetch_recipe_texts(conn, plan.recipe_ids)
        missing = sorted(set(plan.recipe_ids) - set(recipes))
        if missing:
            raise EvalInputError(f"recipes missing from the recipes table: {missing[:10]}")
        cache = PostgresJudgmentCache(conn)
        run_id = uuid.uuid4().hex[:12]
        if args.judge == "decider":
            items = [(recipes[rid], plan.recipe_questions[rid]) for rid in sorted(plan.recipe_questions)]
            summary = judge_with_decider(
                items, judge=FACTORIES.decider(settings, guide.version), cache=cache, run_id=run_id
            )
        else:
            summary = _run_llm(args, settings, conn, plan.llm_tasks, recipes, guide, cache, run_id)
        _log_summary(summary)
    return summary.stopped != "context_leak"


def _run_llm(args, settings, conn, tasks, recipes, guide, cache, run_id) -> RunSummary:
    check_judge_model(settings)
    backend_name = args.backend or settings.llm_judge_backend
    backend = FACTORIES.claude(settings) if backend_name == "claude_code" else FACTORIES.bedrock(settings)

    def record(call: ModelCall) -> None:
        record_call(conn, call)
        conn.commit()

    chosen = tasks
    if args.measure_one:
        first = tasks[0].query_id
        chosen = [t for t in tasks if t.query_id == first]
        log.info("measuring one query (%s): %s of %s pairs", first, len(chosen), len(tasks))
    try:
        summary = judge_pairs(
            chosen,
            recipes=recipes,
            backend=backend,
            guide=guide,
            cache=cache,
            record=record,
            run_id=run_id,
            concurrency=settings.llm_judge_concurrency,
            model=settings.llm_judge_model,
        )
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            close()
    if args.measure_one:
        _log_projection(summary, len(tasks))
    return summary


def _log_projection(summary: RunSummary, pairs: int) -> None:
    if summary.judged == 0:
        log.info("nothing was judged, so there is nothing to project (the pairs may already be cached)")
        return
    projection = project_cost(summary, pairs)
    log.info(
        "projection for %s pairs: %s calls, %s input and %s output tokens, billed %s USD, "
        "list-price equivalent %s USD",
        pairs,
        projection.calls,
        projection.tokens_in,
        projection.tokens_out,
        projection.cost_usd,
        projection.cost_equivalent_usd,
    )


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    judge = subparsers.add_parser("judge", help="check and run the judges")
    judge.add_argument(
        "--guide", default=str(paths.GUIDE_PATH), help="annotation guide (default: the committed one)"
    )
    commands = judge.add_subparsers(dest="judge_command", required=True, metavar="ACTION")

    check = commands.add_parser("check", help="prove that the judges can run")
    check.add_argument("--backend", choices=["claude_code", "bedrock"], default=None)
    check.set_defaults(run=run_check)

    run = commands.add_parser("run", help="judge the pending pairs of the reference pools")
    run.add_argument("--judge", choices=["decider", "llm"], required=True)
    run.add_argument("--backend", choices=["claude_code", "bedrock"], default=None)
    run.add_argument("--measure-one", action="store_true", help="judge one query and print the projection")
    run.add_argument(
        "--source", action="append", choices=SOURCES, help="pool source (repeatable; default all)"
    )
    run.add_argument("--split", choices=["dev", "test"], default=None)
    run.add_argument(
        "--depth", type=int, default=DEFAULT_DEPTH, help="ranks taken from each pool (default 100)"
    )
    run.set_defaults(run=run_judging)
