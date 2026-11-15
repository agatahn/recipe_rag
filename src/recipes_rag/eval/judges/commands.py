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
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Protocol

from recipes_rag.config import Settings
from recipes_rag.core.llm_calls import ModelCall, record_call
from recipes_rag.db import apply_schema, connect
from recipes_rag.dictionary import Diet, load_dictionary
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import paths
from recipes_rag.eval.guide import load_guide
from recipes_rag.eval.judges.base import (
    ConstraintJudge,
    LlmBackend,
    check_judge_model,
    decider_version,
    llm_version,
)
from recipes_rag.eval.judges.bedrock import BedrockBackend
from recipes_rag.eval.judges.cache import PostgresJudgmentCache, read_answers, read_confidences
from recipes_rag.eval.judges.claude_code import ClaudeCodeBackend
from recipes_rag.eval.judges.decider import (
    BASE_REVISION,
    DECIDER_REPO,
    DECIDER_REVISION,
    QUESTION_TEMPLATE_VERSION,
)
from recipes_rag.eval.judges.llm import PROMPT_VERSION, reply_schema
from recipes_rag.eval.judges.pairs import (
    build_plan,
    drop_violators,
    read_pool,
    read_result_rows,
    without_contradictions,
)
from recipes_rag.eval.judges.runner import (
    LlmTask,
    RunSummary,
    judge_pairs,
    judge_with_decider,
    project_cost,
)
from recipes_rag.eval.store import fetch_recipe_texts, read_queries
from recipes_rag.eval.validation.thresholds import read_thresholds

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
        "judge run %s: %s pairs (depth %s), %s already done, %s judged, %s calls in %.1f s, "
        "failures %s (%s permanent), %s remaining; "
        "tokens %s in / %s out, billed %s USD, list-price equivalent %s USD",
        summary.run_id,
        summary.requested,
        summary.depth,
        summary.cached,
        summary.judged,
        summary.calls,
        summary.elapsed_s,
        summary.failures or "none",
        summary.permanent,
        summary.remaining,
        summary.tokens_in,
        summary.tokens_out,
        summary.cost_usd,
        summary.cost_equivalent_usd,
    )
    if summary.stopped == "usage_limit":
        log.warning("stopped at the usage limit; %s pairs remain, rerun to resume", summary.remaining)
    if summary.stopped == "budget":
        log.warning("stopped at the cost budget; %s pairs remain", summary.remaining)
    if summary.stopped == "context_leak":
        log.error("stopped on a context leak; %s judgments of this run were discarded", summary.discarded)


def _check_results_options(args: argparse.Namespace) -> None:
    if args.source or args.depth != DEFAULT_DEPTH or args.skip_violators or args.query or args.split:
        raise EvalInputError(
            "--results cannot be combined with --source, --depth, --skip-violators, --query or --split"
        )


def run_judging(args: argparse.Namespace, settings: Settings) -> bool:
    if args.results:
        _check_results_options(args)
        from recipes_rag.eval.freeze import assert_frozen

        assert_frozen(settings)  # the judges and the diet choice are the frozen ones (FR-034)
    guide = load_guide(Path(args.guide))
    dictionary = load_dictionary()
    splits = [args.split] if args.split else ["dev", "test"]
    sources = args.source or list(SOURCES)
    llm_diets = [Diet(value) for value in args.llm_diet or []]
    if args.results:
        _, diet_judges = read_thresholds(Path(args.thresholds))
        llm_diets = [Diet(d) for d, judge in diet_judges.items() if judge == "llm"]
    with connect(settings) as conn:
        apply_schema(conn)
        queries = [q for q in read_queries(conn) if q.split in splits]
        if args.results:
            pool, skipped = without_contradictions(read_result_rows(conn, args.results), queries)
            if skipped:
                log.info(
                    "skipped %d returned recipes of contradiction queries: only a refusal is correct", skipped
                )
            if not pool:
                raise EvalInputError(f"no returned recipes found for runs {args.results}")
        else:
            pool = read_pool(
                conn, splits=splits, sources=sources, depth=args.depth, query_ids=args.query or None
            )
        plan = build_plan(queries, pool, dictionary, guide, llm_diets=llm_diets)
        has_work = bool(plan.recipe_questions) if args.judge == "decider" else bool(plan.llm_tasks)
        if not has_work and args.results:
            log.info("no pairs to judge: the runs return no recipes for queries with questions")
            return True
        if not has_work:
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
            tasks = plan.llm_tasks
            if args.skip_violators:
                tasks = _without_violators(
                    args, settings, conn, tasks, queries, plan, dictionary, guide, llm_diets
                )
                if not tasks:
                    log.info("no topic pairs left to judge after skipping the violators")
                    return True
            summary = _run_llm(args, settings, conn, tasks, recipes, guide, cache, run_id)
        summary = replace(summary, depth=args.depth)
        _log_summary(summary)
    return summary.stopped not in {"context_leak", "budget"}


def _without_violators(
    args,
    settings: Settings,
    conn,
    tasks,
    queries,
    plan,
    dictionary,
    guide,
    llm_diets,
):
    """Keep the topic pairs of recipes that do not already violate their query (DP-019)."""
    path = Path(args.thresholds)
    if not path.is_file():
        raise EvalInputError(
            f"--skip-violators needs the stage-1 thresholds in {path}; run `validate thresholds`"
        )
    thresholds, diet_judges = read_thresholds(path)
    moved = {Diet(name) for name, judge in diet_judges.items() if judge == "llm"} | set(llm_diets)
    version = decider_version(
        repo=DECIDER_REPO,
        revision=DECIDER_REVISION,
        base_revision=BASE_REVISION,
        question_template_version=QUESTION_TEMPLATE_VERSION,
        guide_version=guide.version,
    )
    pairs = [(rid, q.question_id) for rid, questions in plan.recipe_questions.items() for q in questions]
    confidences = read_confidences(conn, "decider", version, pairs)
    llm_answers: dict[tuple[int, str], str] = {}
    if moved:
        for backend in ("claude_code", "bedrock"):
            llm_answers.update(
                read_answers(conn, "llm", _llm_version(settings, backend, guide.version), pairs)
            )
    kept, dropped = drop_violators(
        tasks,
        {q.query_id: q for q in queries},
        dictionary,
        guide,
        confidences=confidences,
        thresholds=thresholds,
        decider_version=version,
        llm_diets=moved,
        llm_answers=llm_answers,
    )
    log.info(
        "skipping the topic of %s recipes that already violate their query: %s of %s pairs left",
        dropped,
        len(kept),
        len(tasks),
    )
    return kept


def _llm_version(settings: Settings, backend: str, guide_version: int) -> str:
    return llm_version(
        model=settings.llm_judge_model,
        backend=backend,
        prompt_version=PROMPT_VERSION,
        guide_version=guide_version,
    )


def _run_llm(args, settings, conn, tasks, recipes, guide, cache, run_id) -> RunSummary:
    check_judge_model(settings)
    backend_name = args.backend or settings.llm_judge_backend
    backend = FACTORIES.claude(settings) if backend_name == "claude_code" else FACTORIES.bedrock(settings)
    budget = Decimal(str(settings.judge_budget_usd))

    def record(call: ModelCall) -> None:
        record_call(conn, call)
        conn.commit()

    def judge(chosen: list[LlmTask], run: str) -> RunSummary:
        return judge_pairs(
            chosen,
            recipes=recipes,
            backend=backend,
            guide=guide,
            cache=cache,
            record=record,
            run_id=run,
            concurrency=settings.llm_judge_concurrency,
            model=settings.llm_judge_model,
            budget_usd=budget,
        )

    first = tasks[0].query_id
    sample = [t for t in tasks if t.query_id == first]
    try:
        if args.measure_one:
            log.info("measuring one query (%s): %s of %s pairs", first, len(sample), len(tasks))
            summary = judge(sample, run_id)
            _log_projection(summary, len(tasks))
            return summary
        if backend_name == "bedrock":
            measured = judge(sample, run_id)
            pending = len(tasks) - measured.cached - measured.judged
            if measured.stopped is not None or pending <= 0:
                return measured
            if measured.judged:
                projection = project_cost(measured, pending)
                _log_projection(measured, pending)
                if projection.cost_usd > budget:
                    log.error(
                        "the projected cost %.2f USD for %s pairs is above the budget of %s USD; "
                        "nothing more was judged (raise RECIPES_RAG_JUDGE_BUDGET_USD or lower --depth)",
                        projection.cost_usd,
                        pending,
                        budget,
                    )
                    return replace(measured, stopped="budget")
            return _merge(measured, judge(tasks, run_id))
        return judge(tasks, run_id)
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            close()


def _merge(first: RunSummary, second: RunSummary) -> RunSummary:
    """One summary for a measuring pass followed by the full pass over the same pairs."""
    failures = dict(first.failures)
    for reason, count in second.failures.items():
        failures[reason] = failures.get(reason, 0) + count
    return replace(
        second,
        cached=second.cached - first.judged,
        judged=first.judged + second.judged,
        calls=first.calls + second.calls,
        failures=failures,
        tokens_in=first.tokens_in + second.tokens_in,
        tokens_out=first.tokens_out + second.tokens_out,
        cost_usd=first.cost_usd + second.cost_usd,
        cost_equivalent_usd=first.cost_equivalent_usd + second.cost_equivalent_usd,
        permanent=first.permanent + second.permanent,
        elapsed_s=first.elapsed_s + second.elapsed_s,
    )


def _log_projection(summary: RunSummary, pairs: int) -> None:
    if summary.judged == 0:
        log.info("nothing was judged, so there is nothing to project (the pairs may already be cached)")
        return
    projection = project_cost(summary, pairs)
    log.info(
        "projection for %s pairs: %s calls, %s input and %s output tokens, about %.0f s, billed %s USD, "
        "list-price equivalent %s USD",
        pairs,
        projection.calls,
        projection.tokens_in,
        projection.tokens_out,
        projection.seconds,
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
        "--query", action="append", help="judge only this query's pools (repeatable; default all)"
    )
    run.add_argument(
        "--depth", type=int, default=DEFAULT_DEPTH, help="ranks taken from each pool (default 100)"
    )
    run.add_argument(
        "--llm-diet",
        action="append",
        choices=[d.value for d in Diet],
        help="a diet the LLM judges instead of the Decider (repeatable; default none)",
    )
    run.add_argument(
        "--skip-violators",
        action="store_true",
        help="grade the topic only of recipes that do not already violate their query (needs the thresholds)",
    )
    run.add_argument("--thresholds", default=str(paths.THRESHOLDS_PATH), help="stage-1 thresholds file")
    run.add_argument(
        "--results",
        action="append",
        metavar="RUN_ID",
        help="judge every recipe the run returned (repeatable); uses the frozen judges (DP-024)",
    )
    run.set_defaults(run=run_judging)
