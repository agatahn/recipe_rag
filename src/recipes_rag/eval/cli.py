"""`recipes-eval`: one console script, one subcommand per evaluation step (contracts/cli.md).

Later modules add their subcommands by appending a `register(subparsers)` function to `REGISTRARS`.
A subcommand's `run(args, settings)` returns `False` for "a check failed" (exit 1); a
`RecipesRagError` becomes exit 2 with a one-line message. Logging is configured only in `main`.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence

from recipes_rag.config import get_settings
from recipes_rag.errors import RecipesRagError

log = logging.getLogger(__name__)

Registrar = Callable[["argparse._SubParsersAction[argparse.ArgumentParser]"], None]  # pyright: ignore[reportPrivateUsage]

REGISTRARS: list[Registrar] = []


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recipes-eval", description="Evaluation set and judges")
    parser.add_argument("--data-dir", default="data", help="data folder (default: data)")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for register in REGISTRARS:
        register(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        settings = get_settings()
        ok = args.run(args, settings)
    except RecipesRagError as exc:
        log.error("%s", exc)
        return 2
    return 0 if ok is None or ok else 1


def _register_builtin_commands() -> None:
    from recipes_rag.eval import (
        empty_review_job,
        freeze_job,
        ground_truth_job,
        reference_job,
        report_job,
        supply_job,
    )
    from recipes_rag.eval.judges import commands as judge_commands
    from recipes_rag.eval.queries import commands as query_commands
    from recipes_rag.eval.runs import commands as run_commands
    from recipes_rag.eval.runs import mcp_latency, rerank_compare
    from recipes_rag.eval.validation import commands as validation_commands

    REGISTRARS.extend(
        [
            ground_truth_job.register,
            query_commands.register,
            reference_job.register,
            judge_commands.register,
            validation_commands.register,
            supply_job.register,
            empty_review_job.register,
            freeze_job.register,
            report_job.register,
            run_commands.register,
            rerank_compare.register,
            mcp_latency.register,
        ]
    )


_register_builtin_commands()
