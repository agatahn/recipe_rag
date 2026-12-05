"""`recipes-eval run` and `recipes-eval variants freeze` (contracts/cli.md)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from recipes_rag.config import Settings
from recipes_rag.core.pipeline import PipelineDeps, PipelineResult
from recipes_rag.core.rerank import RerankerInfo, check_local_reranker
from recipes_rag.db import connect
from recipes_rag.errors import EvalInputError, RerankerUnavailableError
from recipes_rag.eval import paths
from recipes_rag.eval.freeze import assert_frozen
from recipes_rag.eval.queries import files
from recipes_rag.eval.runs import freeze as variant_freeze
from recipes_rag.eval.runs.preflight import preflight, required_models
from recipes_rag.eval.runs.runner import (
    RunPlan,
    RunSummary,
    execute,
    plan_run,
    read_summary,
    write_summary,
)
from recipes_rag.eval.runs.store import record_pair, run_cost_usd, run_rerank_truncated, stored_pairs
from recipes_rag.variants.deps import build_deps
from recipes_rag.variants.registry import VARIANTS, VariantSpec

log = logging.getLogger(__name__)

RERANKER_IDENTITY = ("model_id", "revision", "device", "dtype", "max_length")

type Builder = Callable[..., PipelineDeps]
# (the passed reranker check, why the reranker is unusable) -> plan
type Planner = Callable[[RerankerInfo | None, str | None], RunPlan]


def _models_for(settings: Settings, specs: Sequence[VariantSpec]) -> list[str]:
    return required_models(
        settings,
        parser=any(s.parse for s in specs),
        answer=bool(specs),
        titan=any(s.embedding.key == "titan" for s in specs),
    )


def _check_queries_loaded(settings: Settings, query_ids: Sequence[str]) -> None:
    with connect(settings) as conn:
        known = {r[0] for r in conn.execute("SELECT query_id FROM eval.queries").fetchall()}
    missing = sorted(set(query_ids) - known)
    if missing:
        raise EvalInputError(
            f"queries missing from the database ({missing[:3]}...): run `recipes-eval queries load`"
        )


def _sink(settings: Settings) -> Callable[[str, str, str, PipelineResult], None]:
    def sink(run_id: str, query_id: str, variant: str, result: PipelineResult) -> None:
        with connect(settings) as conn:
            record_pair(conn, run_id, query_id, variant, result)

    return sink


def _default_variants(args: argparse.Namespace) -> tuple[str, ...]:
    """The variants named with `--variant`; otherwise the frozen ones for a test run, all for a dev run.

    A test run covers exactly the variants of the variant freeze, so the gate never refuses a default.
    """
    if args.variant:
        return tuple(args.variant)
    if args.split == "test":
        record = variant_freeze.read_variant_freeze()
        if record is not None:
            return tuple(record["variants"])
    return tuple(VARIANTS)


def _check_reranker(settings: Settings, names: Sequence[str]) -> tuple[RerankerInfo | None, str | None]:
    """The passed check, or why the reranker cannot be used; both None when no selected variant needs it."""
    if not any(n in VARIANTS and VARIANTS[n].requires_reranker for n in names):
        return None, None
    try:
        return check_local_reranker(settings), None
    except RerankerUnavailableError as exc:
        return None, str(exc)


def _planner(
    args: argparse.Namespace, settings: Settings, names: Sequence[str], git: variant_freeze.GitFn
) -> Planner:
    """Everything the plan depends on, read once, so a dev run can be re-planned without the reranker."""
    _, queries = files.read_queries_file(paths.QUERIES_PATH)
    fingerprint = variant_freeze.current_fingerprint(settings)
    tree = variant_freeze.pipeline_hash(git)
    dirty = bool(variant_freeze.dirty_paths(git))
    git_sha = git(["rev-parse", "--short", "HEAD"]).strip()
    stored: set[tuple[str, str]] = set()
    if args.resume:
        with connect(settings) as conn:
            stored = stored_pairs(conn, args.resume)
    variant_fingerprints = variant_freeze.current_variant_fingerprints(settings, names)

    def plan(reranker: RerankerInfo | None, reranker_problem: str | None) -> RunPlan:
        return plan_run(
            args.split, names, settings, queries=queries, fingerprint=fingerprint, pipeline_hash=tree,
            git_sha=git_sha, dirty=dirty, resume=args.resume, stored=stored, query_ids=args.query or (),
            concurrency=args.concurrency, variant_fingerprints=variant_fingerprints,
            reranker_available=reranker_problem is None, reranker_problem=reranker_problem,
            reranker=reranker,
        )  # fmt: skip

    return plan


def _log_refused(plan: RunPlan) -> None:
    for name, reason in plan.refused.items():
        log.warning("%s is refused: %s", name, reason)


def _without_work(plan: RunPlan) -> bool:
    """The result of a plan with no pending pair: a failure when any variant is refused."""
    if not plan.variants:
        log.error("every selected variant is refused: nothing to run")
        return False
    if plan.refused:
        reasons = "; ".join(f"{name}: {why}" for name, why in plan.refused.items())
        log.error("nothing to run, but some selected variants are refused: %s", reasons)
        return False
    log.info("nothing to run: every selected pair has a stored result")
    return True


def _build_deps_for(
    plan: RunPlan, replan: Planner, settings: Settings, build: Builder
) -> tuple[RunPlan, PipelineDeps | None]:
    """The dependencies of the plan; a dev run drops the reranked variants if the model does not load.

    A test run covers all frozen variants, so there the load error propagates (D-17). The returned
    dependencies are None when the re-plan leaves nothing to run.
    """
    try:
        return plan, build(settings, [VARIANTS[n] for n in plan.pending_variants])
    except RerankerUnavailableError as exc:
        if plan.split == "test":
            raise
        plan = replan(None, str(exc))
    _log_refused(plan)
    if not plan.pending:
        return plan, None
    return plan, build(settings, [VARIANTS[n] for n in plan.pending_variants])


def _require_reranker(plan: RunPlan, deps: PipelineDeps) -> None:
    """Refuse a test run whose reranked variants got no reranker, before any query (D-17).

    `build_deps` returns no reranker when its own check fails.
    """
    reranked = any(VARIANTS[n].requires_reranker for n in plan.pending_variants)
    if plan.split == "test" and reranked and deps.reranker is None:
        raise RerankerUnavailableError("the test run is refused: no reranker was built")


def run_command(
    args: argparse.Namespace,
    settings: Settings,
    *,
    build: Builder = build_deps,
    preflight_fn: Callable[..., list[str]] = preflight,
    git: variant_freeze.GitFn = variant_freeze.default_git,
) -> bool:
    names = _default_variants(args)
    if args.split == "test":
        # before any model call or endpoint (R8)
        variant_freeze.assert_test_gate(settings, names, assert_eval_frozen=assert_frozen, git=git)
    replan = _planner(args, settings, names, git)
    reranker, problem = _check_reranker(settings, names)
    plan = replan(reranker, problem)
    if args.split == "test" and plan.refused:
        raise RerankerUnavailableError(f"the test run is refused: {problem}")
    _log_refused(plan)
    if not plan.pending:
        return _without_work(plan)
    _check_queries_loaded(settings, [q.query_id for q in plan.queries])
    preflight_fn(settings, _models_for(settings, [VARIANTS[n] for n in plan.variants]))
    plan, deps = _build_deps_for(plan, replan, settings, build)
    if deps is None:
        return _without_work(plan)
    try:
        _require_reranker(plan, deps)
        log.info(
            "run %s: %d pairs, %d at a time%s", plan.run_id, len(plan.pending), plan.concurrency,
            " (dirty tree)" if plan.dirty else "",
        )  # fmt: skip
        summary = execute(plan, deps, _sink(settings))
    finally:
        deps.close()
    return _finish(summary, settings, Path(args.data_dir))


def _add_run_history(summary: RunSummary, settings: Settings, reports_dir: Path) -> None:
    """Make the summary cover the whole run, not only this session: a resume must not lose data."""
    with connect(settings) as conn:
        summary.cost_usd = round(run_cost_usd(conn, summary.run_id), 6)
        summary.rerank_truncated = run_rerank_truncated(conn, summary.run_id)
    earlier = read_summary(reports_dir, summary.run_id)
    before = None if earlier is None else earlier.get("reranker")
    if summary.reranker is None:  # this session reranked nothing
        summary.reranker = before
    elif before is not None:
        _warn_if_reranker_changed(summary.run_id, before, summary.reranker)


def _warn_if_reranker_changed(run_id: str, before: Mapping[str, Any], now: Mapping[str, Any]) -> None:
    old = {name: before.get(name) for name in RERANKER_IDENTITY}
    new = {name: now.get(name) for name in RERANKER_IDENTITY}
    if old != new:
        log.warning("run %s: reranker changed from %s to %s; the new one is stored", run_id, old, new)


def _finish(summary: RunSummary, settings: Settings, data_dir: Path) -> bool:
    reports_dir = paths.reports_dir(data_dir)
    _add_run_history(summary, settings, reports_dir)
    path = write_summary(summary, reports_dir)
    for variant, counts in summary.counts.items():
        log.info("%-14s %s", variant, counts)
    log.info("cost %.4f USD, %.1f s; summary %s", summary.cost_usd, summary.duration_s, path)
    for failure in summary.failures:
        log.error("failed: %(query_id)s on %(variant)s: %(error)s", failure)
    if summary.stopped:
        log.error("%s (run %s)", summary.stopped, summary.run_id)
    if not summary.complete:
        log.error(
            "incomplete: resume with `recipes-eval run --split %s --resume %s`", summary.split, summary.run_id
        )
    return summary.complete


def freeze_command(args: argparse.Namespace, settings: Settings) -> bool:
    if args.check:
        record = variant_freeze.read_variant_freeze()
        if record is None:
            log.error("no variant freeze record at %s", variant_freeze.VARIANT_FREEZE_PATH)
            return False
        problems = variant_freeze.differences(record, settings)
        for problem in problems:
            log.error("%s", problem)
        if not problems:
            log.info("variant freeze %s holds: nothing changed", record["number"])
        return not problems
    _, queries = files.read_queries_file(paths.QUERIES_PATH)
    expected = sum(1 for q in queries if q.split == "dev" and q.status != "replaced")
    path = variant_freeze.write_variant_freeze(
        settings, args.reason, expected_queries=expected, reports_dir=paths.reports_dir(args.data_dir)
    )
    record = variant_freeze.read_variant_freeze(path)
    number = record["number"] if record else "?"
    log.info(
        "variant freeze %s written to %s; commit it, then `git tag variants-freeze-%s`", number, path, number
    )
    return True


def _run(args: argparse.Namespace, settings: Settings) -> bool:
    return run_command(args, settings)


def _freeze(args: argparse.Namespace, settings: Settings) -> bool:
    if not args.check and not (args.reason or "").strip():
        log.error("a variant freeze needs a reason: variants freeze --reason TEXT")
        return False
    return freeze_command(args, settings)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    run = subparsers.add_parser("run", help="run variants over the dev or the frozen test split")
    run.add_argument("--split", choices=("dev", "test"), required=True)
    run.add_argument("--variant", action="append", choices=sorted(VARIANTS), help="repeatable; default all")
    run.add_argument("--query", action="append", help="repeatable query id (dev only)")
    run.add_argument("--concurrency", type=int, help="parallel queries (dev only)")
    run.add_argument("--resume", metavar="RUN_ID", help="run only the pairs without a stored result")
    run.set_defaults(run=_run)

    variants = subparsers.add_parser("variants", help="the variant freeze")
    sub = variants.add_subparsers(dest="variants_command", required=True, metavar="ACTION")
    freeze = sub.add_parser("freeze", help="freeze the variant configuration, or check the freeze")
    freeze.add_argument("--reason", default="", help="why the variants are frozen (required unless --check)")
    freeze.add_argument(
        "--check", action="store_true", help="exit 1 when the pipeline differs from the record"
    )
    freeze.set_defaults(run=_freeze)
