"""The set report: every query with its columns and summary counts, no recipe text (FR-040)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from recipes_rag.eval.queries.checks import LIVE_STATUSES
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.supply import MIN_SUPPLY


def _constraints(query: EvalQuery) -> str:
    c = query.constraints
    parts = [", ".join(d.value for d in c.diets) or "no diet"]
    if c.exclude_ingredients:
        parts.append("exclude: " + ", ".join(c.exclude_ingredients))
    if c.require_ingredients:
        parts.append("require: " + ", ".join(c.require_ingredients))
    return "; ".join(parts)


def _condition(query: EvalQuery) -> str:
    c = query.constraints
    if query.kind == "contradiction":
        return query.template_id
    if c.exclude_ingredients:
        return "exclude"
    if c.require_ingredients:
        return "require"
    return "none"


def _cell(value: object) -> str:
    return "" if value is None else str(value)


def _counts(label: str, counter: Counter[str]) -> str:
    return f"- {label}: " + (", ".join(f"{k} {v}" for k, v in sorted(counter.items())) or "none")


def render_set_report(queries: Sequence[EvalQuery], *, review: Mapping[str, str]) -> str:
    """Markdown of the whole set; `review` maps an `empty` query id to its review outcome."""
    live = sorted((q for q in queries if q.status in LIVE_STATUSES), key=lambda q: q.query_id)
    replaced = sorted((q for q in queries if q.status == "replaced"), key=lambda q: q.query_id)
    replacement_of = {q.replaces: q.query_id for q in queries if q.replaces}
    feasible = [q for q in live if q.kind == "feasible"]
    lines = [
        "# Evaluation set report",
        "",
        "| query | kind | split | topic kind | text | constraints | candidates | D |",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for q in live:
        lines.append(
            f"| {q.query_id} | {q.kind} | {q.split} | {_cell(q.topic_kind)} | {q.text} | {_constraints(q)} "
            f"| {_cell(q.candidate_count)} | {_cell(q.supply_d)} |"
        )
    for split in ("dev", "test"):
        in_split = [q for q in live if q.split == split]
        if not in_split:
            continue
        lines += [
            "",
            f"## Summary: {split}",
            "",
            _counts("Kinds", Counter(q.kind for q in in_split)),
            _counts("Topic kinds", Counter(q.topic_kind for q in in_split if q.topic_kind)),
            _counts(
                "Diets",
                Counter(d.value for q in in_split if q.kind == "feasible" for d in q.constraints.diets),
            ),
            _counts("Conditions", Counter(_condition(q) for q in in_split)),
            _counts(
                "Review outcomes",
                Counter(review[q.query_id] for q in in_split if q.kind == "empty" and q.query_id in review),
            ),
        ]
    low = [q for q in feasible if q.supply_d is not None and q.supply_d < MIN_SUPPLY]
    lines += [
        "",
        f"Replacements: {sum(1 for q in queries if q.replaces)}.",
        f"Low supply (D below {MIN_SUPPLY}): {len(low)}"
        + (f" ({', '.join(q.query_id for q in low)})" if low else "")
        + ".",
        "",
        "Emptiness is confirmed for the control set the author reviewed, not for the whole corpus.",
        "",
        "## Replaced queries",
        "",
    ]
    for q in replaced:
        successor = replacement_of.get(q.query_id)
        outcome = f"replaced by {successor}" if successor else "moved out of its kind, not replaced"
        lines.append(f"- {q.query_id}: {q.text} ({outcome})")
    if not replaced:
        lines.append("None.")
    return "\n".join(lines) + "\n"
