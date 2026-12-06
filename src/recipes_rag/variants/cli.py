"""`recipes-search`: send one query through one variant and print the result (contracts/cli.md)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence

from recipes_rag.config import get_settings
from recipes_rag.core.pipeline import PipelineDeps, run_query
from recipes_rag.core.rerank import check_local_reranker
from recipes_rag.errors import RecipesRagError, RerankerUnavailableError
from recipes_rag.variants.deps import build_deps
from recipes_rag.variants.registry import VARIANTS

log = logging.getLogger(__name__)

EXIT_QUERY_FAILED = 1
EXIT_ERROR = 2

type DepsBuilder = Callable[..., PipelineDeps]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="recipes-search", description="Run one query through one variant and print the result."
    )
    parser.add_argument("query", help="the request in plain English")
    parser.add_argument("--variant", default="v1", help=f"one of: {', '.join(VARIANTS)} (default v1)")
    parser.add_argument("--json", action="store_true", help="print the output contract and the trace")
    args = parser.parse_args(argv)
    if args.variant not in VARIANTS:
        parser.error(f"unknown variant {args.variant!r}; choose one of: {', '.join(VARIANTS)}")
    if VARIANTS[args.variant].needs_override:
        parser.error(
            f"{args.variant} takes its constraints from evaluation input (the ideal parse of a "
            "benchmark query); run it through `recipes-eval run`"
        )
    return args


def main(argv: Sequence[str] | None = None, *, build: DepsBuilder = build_deps) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    spec = VARIANTS[args.variant]
    try:
        settings = get_settings()
        if spec.rerank:  # checked before anything is built: no pool, no paid call
            try:
                check_local_reranker(settings)
            except RerankerUnavailableError as exc:
                log.error("%s cannot run: %s", spec.name, exc)
                return EXIT_QUERY_FAILED
        deps = build(settings, [spec])
        try:
            run_id = f"adhoc-{time.strftime('%Y%m%d-%H%M%S')}"
            result = run_query(spec, args.query, deps, run_id=run_id, query_id="adhoc")
            titles = (
                {}
                if result.output is None
                else {i: d.title for i, d in deps.search.fetch_texts(result.output.recipe_ids).items()}
            )
        finally:
            deps.close()
    except RecipesRagError as exc:
        log.error("%s", exc)
        return EXIT_ERROR
    if args.json:
        payload = {
            "output": None if result.output is None else result.output.model_dump(),
            "trace": result.trace.to_dict(),
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    elif result.output is None:
        log.error("the query failed: %s", result.trace.error)
    else:
        lines = [f"{rank}. [{i}] {titles.get(i, '?')}" for rank, i in enumerate(result.output.recipe_ids, 1)]
        sys.stdout.write(
            "\n".join([*lines, f"status: {result.output.status}", "", result.output.answer]) + "\n"
        )
    return EXIT_QUERY_FAILED if result.output is None else 0


if __name__ == "__main__":
    sys.exit(main())
