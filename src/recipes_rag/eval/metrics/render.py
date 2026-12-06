"""Markdown for the results report: the committed summary (no recipe text) and the full local report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from recipes_rag.eval.metrics import render_help as help_text
from recipes_rag.eval.metrics.precision import SUBSETS

if TYPE_CHECKING:
    from recipes_rag.eval.metrics.report import ResultsReport


def _num(value: object, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pair(low: object, high: object) -> str:
    return f"{_num(low)} to {_num(high)}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(str(c) for c in row) + " |" for row in rows)
    return [*lines, ""]


def _metric_rows(summary: Mapping[str, Any], subset: str) -> list[list[object]]:
    rows: list[list[object]] = []
    for variant, block in summary["variants"].items():
        m = block[subset]
        rows.append(
            [
                variant,
                m["queries"],
                _pair(m["combined_p10_lo"], m["combined_p10_hi"]),
                _pair(m["constraint_p10_lo"], m["constraint_p10_hi"]),
                f"{_num(m['violations'])} / {_num(m['violations_with_unknown'])}",
                _num(m["precision_returned"]),
                _pair(m["ndcg_gated"], m["ndcg_ungated"]),
                _num(m["retrieval_gap"]),
                _num(m["returned_mean"], 1),
                _num(m["short_share"]),
                m["false_refusals"],
            ]
        )
    return rows


METRIC_HEADERS = (
    "variant", "queries", "combined P@10 (lower to upper bound)", "constraint P@10 (lower to upper bound)",
    "violations@10 (confirmed / with unknown)", "precision on returned", "nDCG@10 (gated, ungated)",
    "retrieval gap", "returned (mean)", "short list share", "false refusals",
)  # fmt: skip


def render_summary(summary: Mapping[str, Any]) -> str:
    runs = ", ".join(summary["run_ids"])
    lines = [f"# Results of {runs}", ""]
    lines.append(
        f"Split: {summary['split']}. Evaluation freeze: {summary['eval_freeze']}. "
        f"Variant freeze: {summary['variant_freeze'] or 'none'}. "
        f"Fingerprint: {summary['fingerprint'] or 'n/a'}."
    )
    lines.append("")
    if summary["preliminary"]:
        lines += ["**PRELIMINARY**: judging is incomplete or pairs are missing.", ""]
    lines += [summary["judges"]["note"], ""]
    lines += [f"- {note}" for note in summary["notes"]]
    lines.append("")
    counts = summary["subsets"]
    lines += [f"## {help_text.GLOSSARY_TITLE}", "", *help_text.GLOSSARY, ""]
    lines += ["## Query counts", "", help_text.QUERY_COUNTS, ""]
    kinds = [name for name in (*SUBSETS, "empty", "contradiction") if name in counts]
    lines += _table(kinds, [[counts[name] for name in kinds]])
    for subset in SUBSETS:
        lines += [f"## Metrics: {subset} ({counts[subset]} queries)", "", help_text.METRICS_SUBSET, ""]
        lines += _table(METRIC_HEADERS, _metric_rows(summary, subset))
    lines += ["## Comparisons", "", help_text.COMPARISONS, ""]
    rows = []
    for c in summary["comparisons"]:
        for bound, b in c["bounds"].items():
            rows.append(
                [
                    c["id"],
                    bound,
                    c.get("verdict", "exploratory"),
                    _num(b["mean_diff"]),
                    _pair(*b["ci95"]),
                    _num(b.get("p")),
                    _num(c.get("p_holm", {}).get(bound)),
                    _num(b["sd_paired"]),
                ]
            )
        if not c["bounds"]:
            rows.append([c["id"], "-", c["verdict"], "n/a", "n/a", "n/a", "n/a", "n/a"])
    lines += _table(
        ("comparison", "bound", "verdict", "mean diff", "95% interval", "p", "p Holm", "SD paired"), rows
    )
    lines += ["## Unknown shares (returned recipes)", "", help_text.UNKNOWN_SHARES, ""]
    rows = []
    for variant, blocks in summary["unknown_shares"].items():
        for scope, b in blocks.items():
            sources = ", ".join(f"{s} {_num(v)}" for s, v in b["constraint_sources"].items()) or "none"
            topic = ", ".join(f"{s} {_num(v)}" for s, v in b["topic_unknown_sources"].items()) or "none"
            rows.append([variant, scope, b["returned"], _num(b["constraint_unknown"]), sources, topic])
    lines += _table(
        ("variant", "scope", "returned", "constraint unknown", "constraint sources", "topic sources"), rows
    )
    lines += ["## Refusals and filter integrity", "", help_text.REFUSALS, ""]
    rows = [
        [v, r["false_refusals"], r["empty_correct"], ", ".join(r["empty_admitted"]) or "none",
         r["contradiction_correct"], r["contradiction_missed"], summary["filter_integrity"].get(v, "n/a")]
        for v, r in summary["refusals"].items()
    ]  # fmt: skip
    lines += _table(
        ("variant", "false refusals", "empty refused", "empty with returned recipes", "contradiction refused",
         "contradiction missed", "filter integrity violations"),
        rows,
    )  # fmt: skip
    lines += ["## Parser agreement", "", help_text.PARSER_AGREEMENT, ""]
    rows = []
    for v, a in summary["parser_agreement"].items():
        for kind, s in a["constraints"].items():
            rows.append(
                [
                    v,
                    kind,
                    _num(a["exact_match_share"]),
                    _num(s["precision"]),
                    _num(s["recall"]),
                    a["unmapped_phrases"],
                ]
            )
    lines += _table(
        ("variant", "constraint", "exact match share", "precision", "recall", "unmapped phrases"), rows
    )
    wr = summary["wrongly_rejected"]
    lines += [
        "## Wrongly rejected",
        "",
        help_text.WRONGLY_REJECTED,
        "",
        f"Mean share per query {_num(wr['mean_share'])}; pooled share {_num(wr['pooled_share'])}.",
        "",
        "## Cost (USD)",
        "",
        help_text.COST,
        "",
    ]
    lines += _table(("variant", "cost"), [[v, _num(c, 4)] for v, c in summary["cost"].items()])
    sc008 = summary.get("sc008")
    if sc008:
        lines += [
            f"SC-008 (≤ {sc008['limit_usd']:g} USD): {sc008['verdict']} "
            f"(this run alone: {_num(sc008['cost_usd'], 4)} USD).",
            "",
        ]
    lines += ["## Latency (ms)", "", help_text.LATENCY, ""]
    reranker = summary.get("reranker")
    if reranker:
        lines += [
            f"In this run the reranker runs locally on {reranker.get('device_name', 'n/a')}: model "
            f"`{reranker.get('model_id', 'n/a')}`, revision {reranker.get('revision') or 'n/a'}, "
            f"{reranker.get('dtype', 'n/a')}.",
            "",
        ]
    rows = [
        [v, step, _num(p["p50"], 0), _num(p["p95"], 0), p["n"], d["retried_calls"]]
        for v, d in summary["latency"]["variants"].items()
        for step, p in d["steps"].items()
    ]
    lines += _table(("variant", "step", "p50", "p95", "n", "retried calls"), rows)
    vec = summary["latency"]["vector_search"]
    lines += _table(
        ("model", "search p50", "search p95"),
        [[m, _num(p["p50"], 1), _num(p["p95"], 1)] for m, p in vec.items()],
    )
    lines += ["## Embedding maintenance", "", help_text.EMBEDDING_MAINTENANCE, ""]
    lines += _table(
        ("model", "vector storage (bytes)", "documents/s", "cost (USD)"),
        [[m, _num(r["storage_bytes"]), _num(r["recipes_per_s"], 1), _num(r["cost_usd"], 2)]
         for m, r in summary["embedding_maintenance"].items()],
    )  # fmt: skip
    if summary.get("missing_pairs"):
        lines += ["## Missing pairs", ""]
        lines += [f"- {p['variant']} on {p['query_id']}" for p in summary["missing_pairs"]]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_full(report: ResultsReport) -> str:
    """The summary plus per-query tables and the returned recipes with their titles (local only)."""
    lines = [render_summary(report.summary).rstrip(), "", "## Per query", ""]
    variants = list(report.summary["variants"])
    headers = ["query", "kind", "D", *(f"{v} P@10 / viol" for v in variants)]
    rows = []
    for q in report.per_query:
        cells = [q["query_id"], q["kind"], _num(q["D"])]
        for v in variants:
            m = q.get(v)
            cells.append(
                "-"
                if m is None
                else f"{_pair(m['combined_p10_lo'], m['combined_p10_hi'])} / {m['violations']}"
            )
        rows.append(cells)
    lines += _table(headers, rows)
    lines += ["## Returned recipes", ""]
    for entry in report.returned:
        lines.append(f"### {entry['variant']} on {entry['query_id']} ({entry['status']})")
        lines.append("")
        for r in entry["recipes"]:
            title = report.titles.get(r["recipe_id"], "")
            sources = f" ({', '.join(r['sources'])})" if r["sources"] else ""
            lines.append(
                f"{r['rank']}. {r['recipe_id']} {title} | {r['state']}{sources}, grade {_num(r['grade'])}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
