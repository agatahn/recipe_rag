"""`recipes-eval mcp-latency` (006 WP-02, AC-5.1 command): wall times of server searches."""

from __future__ import annotations

import json
from pathlib import Path

from recipes_rag.eval.runs.mcp_latency import latency_requests, run_latency

from mcp_fakes import Rig
from recipes_rag.eval.cli import build_parser
from recipes_rag.eval.paths import QUERIES_PATH
from recipes_rag.eval.queries.files import read_queries_file


def test_latency_command_writes_times(tmp_path: Path) -> None:
    """AC-5.1: the dev queries that reach search (no contradictions) become tool calls with their
    oracle constraints, n = 10 and no ids left out; each runs `repeat` times; the file holds every
    wall time, N, and p50 and p95 without the first call."""
    _, queries = read_queries_file(QUERIES_PATH)
    expected = [q for q in queries if q.split == "dev" and q.status == "active" and q.kind != "contradiction"]
    requests = latency_requests(queries)
    assert [query_id for query_id, _ in requests] == [q.query_id for q in expected]
    first = expected[0].constraints
    assert requests[0][1] == {
        "diets": [str(d) for d in first.diets],
        "require_ingredients": first.require_ingredients,
        "exclude_ingredients": first.exclude_ingredients,
        "ranking_text": first.search_text,
        "keywords": first.keywords,
        "limit": 10,
    }

    out = tmp_path / "latency.json"
    rig = Rig()
    picked = [(query_id, {**args, "ranking_text": "oat porridge"}) for query_id, args in requests[:2]]
    summary = run_latency(rig.server, picked, repeat=3, out=out)
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == summary
    assert written["n_queries"] == 2
    assert written["repeat"] == 3
    assert len(written["calls"]) == 6
    assert {c["query_id"] for c in written["calls"]} == {query_id for query_id, _ in picked}
    assert all(c["wall_ms"] >= 0 for c in written["calls"])
    assert written["first_call_excluded"] is True
    assert 0 <= written["p50_ms"] <= written["p95_ms"]

    args = build_parser().parse_args(["mcp-latency", "--out", str(out)])
    assert (args.repeat, Path(args.out)) == (3, out)
