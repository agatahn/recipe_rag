"""`recipes-eval run` and `recipes-eval variants freeze` (contracts/cli.md)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from recipes_rag.config import Settings
from recipes_rag.core.pipeline import PipelineDeps, PipelineResult
from recipes_rag.db import connect
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import paths
from recipes_rag.eval.freeze import assert_frozen
from recipes_rag.eval.queries import files
from recipes_rag.eval.runs import freeze as variant_freeze
from recipes_rag.eval.runs.preflight import preflight, required_models
from recipes_rag.eval.runs.runner import RunSummary, execute, plan_run, write_summary
from recipes_rag.eval.runs.store import record_pair, run_cost_usd, stored_pairs
from recipes_rag.variants.deps import build_deps
from recipes_rag.variants.registry import VARIANTS, VariantSpec

log = logging.getLogger(__name__)

type Builder = Callable[..., PipelineDeps]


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


def run_command(
    args: argparse.Namespace,
    settings: Settings,
    *,
    build: Builder = build_deps,
    preflight_fn: Callable[..., list[str]] = preflight,
    git: variant_freeze.GitFn = variant_freeze.default_git,
) -> bool:
    _, queries = files.read_queries_file(paths.QUERIES_PATH)
    names = _default_variants(args)
    fingerprint = variant_freeze.current_fingerprint(settings)
    tree = variant_freeze.pipeline_hash(git)
    dirty = bool(variant_freeze.dirty_paths(git))
    if args.split == "test":
        # before any model call or endpoint (R8)
        variant_freeze.assert_test_gate(settings, names, assert_eval_frozen=assert_frozen, git=git)
    stored: set[tuple[str, str]] = set()
    if args.resume:
        with connect(settings) as conn:
            stored = stored_pairs(conn, args.resume)
    plan = plan_run(
        args.split, names, settings, queries=queries, fingerprint=fingerprint, pipeline_hash=tree,
        git_sha=git(["rev-parse", "--short", "HEAD"]).strip(), dirty=dirty, resume=args.resume,
        stored=stored, query_ids=args.query or (), concurrency=args.concurrency,
        variant_fingerprints=variant_freeze.current_variant_fingerprints(settings, names),
    )  # fmt: skip
    for name, reason in plan.refused.items():
        log.warning("%s is refused: %s", name, reason)
    if not plan.pending:
        log.info("nothing to run: every selected pair has a stored result")
        return True
    specs = [VARIANTS[n] for n in plan.variants]
    _check_queries_loaded(settings, [q.query_id for q in plan.queries])
    preflight_fn(settings, _models_for(settings, specs))
    log.info(
        "run %s: %d pairs, %d at a time%s", plan.run_id, len(plan.pending), plan.concurrency,
        " (dirty tree)" if dirty else "",
    )  # fmt: skip
    deps = build(settings, specs)
    try:
        summary = execute(plan, deps, _sink(settings))
    finally:
        deps.close()
    return _finish(summary, settings, Path(args.data_dir))


def _finish(summary: RunSummary, settings: Settings, data_dir: Path) -> bool:
    with connect(settings) as conn:
        summary.cost_usd = round(run_cost_usd(conn, summary.run_id), 6)
    path = write_summary(summary, paths.reports_dir(data_dir))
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
