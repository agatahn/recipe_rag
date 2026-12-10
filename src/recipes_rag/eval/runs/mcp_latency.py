"""`recipes-eval mcp-latency`: wall times of `search_recipes` through the MCP server (AC-5.1, D-13).

The command exits non-zero when any call failed; failed calls stay out of the percentiles.

The dev queries that reach search (active, not contradictions) are sent with their oracle
constraints mapped to the tool fields (`search_text` becomes `ranking_text`), n = 10 and no ids
left out. Calls go through the in-process MCP client, so the time covers the whole tool path.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mcp import Client, MCPError

from recipes_rag.config import Settings
from recipes_rag.eval.paths import QUERIES_PATH
from recipes_rag.eval.queries.files import read_queries_file
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.mcp_server import Resources, build_server

log = logging.getLogger(__name__)

LIMIT = 10
DEFAULT_REPEAT = 3

Request = tuple[str, dict[str, Any]]


def latency_requests(queries: Sequence[EvalQuery]) -> list[Request]:
    """Tool arguments of every active dev query that is not a contradiction, in file order."""
    requests: list[Request] = []
    for q in queries:
        if q.split != "dev" or q.status != "active" or q.kind == "contradiction":
            continue
        c = q.constraints
        args: dict[str, Any] = {
            "diets": [str(d) for d in c.diets],
            "require_ingredients": c.require_ingredients,
            "exclude_ingredients": c.exclude_ingredients,
            "ranking_text": c.search_text,
            "keywords": c.keywords,
            "limit": LIMIT,
        }
        requests.append((q.query_id, args))
    return requests


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile: the value at rank ceil(q * n) of the sorted values (0 if empty)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[rank - 1]


async def _time_calls(server: Any, requests: Sequence[Request], repeat: int) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    async with Client(server) as client:
        for query_id, args in requests:
            for attempt in range(1, repeat + 1):
                status: str | None = None
                is_error = False
                started = time.perf_counter()
                try:
                    result = await client.call_tool("search_recipes", args)
                except MCPError:
                    is_error = True
                else:
                    is_error = bool(result.is_error)
                    if not is_error and isinstance(result.structured_content, dict):
                        raw = result.structured_content.get("status")
                        status = raw if isinstance(raw, str) else None
                wall_ms = (time.perf_counter() - started) * 1000
                calls.append(
                    {
                        "query_id": query_id,
                        "attempt": attempt,
                        "wall_ms": wall_ms,
                        "is_error": is_error,
                        "status": status,
                    }
                )
    return calls


def run_latency(server: Any, requests: Sequence[Request], *, repeat: int, out: Path) -> dict[str, Any]:
    """Run every request `repeat` times, write the summary to `out` as JSON and return it.

    p50 and p95 use the nearest-rank method over the wall times of the successful calls, leaving out
    the very first call overall (it loads the model, D-13). Calls that ended in an error are recorded
    and counted in `n_errors` but not in the percentiles.
    """
    calls = asyncio.run(_time_calls(server, requests, repeat))
    times = [c["wall_ms"] for c in calls[1:] if not c["is_error"]]
    summary: dict[str, Any] = {
        "n_queries": len(requests),
        "repeat": repeat,
        "calls": calls,
        "first_call_excluded": True,
        "n_errors": sum(1 for c in calls if c["is_error"]),
        "p50_ms": percentile(times, 0.50),
        "p95_ms": percentile(times, 0.95),
        "max_ms": max(times, default=0.0),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_mcp_latency(args: argparse.Namespace, settings: Settings) -> bool:
    _, queries = read_queries_file(QUERIES_PATH)
    requests = latency_requests(queries)
    resources = Resources(settings)
    try:
        summary = run_latency(build_server(resources), requests, repeat=args.repeat, out=args.out)
    finally:
        resources.close()
    log.info(
        "mcp-latency: N=%d queries x %d, p50 %.0f ms, p95 %.0f ms, %d errors -> %s",
        summary["n_queries"],
        summary["repeat"],
        summary["p50_ms"],
        summary["p95_ms"],
        summary["n_errors"],
        args.out,
    )
    if summary["n_errors"]:
        log.error("mcp-latency: %d of %d calls failed", summary["n_errors"], len(summary["calls"]))
        return False
    return True


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    parser = subparsers.add_parser(
        "mcp-latency", help="wall times of search_recipes through the in-process MCP client (AC-5.1)"
    )
    parser.add_argument(
        "--repeat", type=_positive_int, default=DEFAULT_REPEAT, help="calls per query (default: 3)"
    )
    parser.add_argument("--out", required=True, type=Path, help="the evidence file (JSON)")
    parser.set_defaults(run=run_mcp_latency)
