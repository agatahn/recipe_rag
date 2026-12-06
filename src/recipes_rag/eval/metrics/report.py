"""The results report: every metric of FR-037 to FR-042 for the variants of a run (FR-043, FR-043a).

`compute_report` is pure: it reads only the inputs (stored results, traces, judgments, frozen files) and
makes no model call, so recomputing gives identical numbers. `write_reports` writes the full local report
(it may quote recipe titles for error analysis) and the committed summary (metrics and ids only, checked
for recipe text before anything is written).
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from recipes_rag.core.rerank import RerankerInfo
from recipes_rag.dictionary import Dictionary
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.errors import EvalInputError, RecipesRagError
from recipes_rag.eval.metrics import costs as cost_metrics
from recipes_rag.eval.metrics.model import ResultRow
from recipes_rag.eval.metrics.ndcg import RankingMetrics, judged_set, ranking_metrics, retrieval_gap
from recipes_rag.eval.metrics.parser_agreement import VariantAgreement, parser_agreement
from recipes_rag.eval.metrics.precision import (
    MIN_SUPPLY,
    SUBSETS,
    PrecisionMetrics,
    filter_integrity,
    precision_metrics,
    select_subset,
    summarize_contradiction,
    summarize_empty,
    summarize_feasible,
)
from recipes_rag.eval.metrics.states import (
    JudgedData,
    StatesTable,
    has_judgment,
    judging_coverage,
    returned_states,
)
from recipes_rag.eval.metrics.stats import (
    BOUNDS,
    BootstrapResult,
    Comparison,
    PrimarySpec,
    evaluate_primaries,
    paired_bootstrap,
)
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.index.job import EmbeddingRun
from recipes_rag.variants.registry import VARIANTS

DECIMALS = 6
SC008_LIMIT_USD = 10.0  # cost ceiling of one test run (AC-9.2)
JUDGES_NOTE = (
    "Constraint and topic judgments come from judges validated on stage 1 (about 40 recipes). "
    "An unknown judgment counts as wrong at the lower bound and as right at the upper bound."
)
ALLOWED_STRING_KEYS = frozenset(
    {
        "run_ids", "with_run_ids", "split", "fingerprint", "eval_freeze", "variant_freeze", "note", "notes",
        "constraint_judge", "topic_judge", "decider", "llm", "variant", "variants", "query_id", "query_ids",
        "kind", "id",
        "metric", "expected", "verdict", "population", "source", "step", "model", "price_source",
        "price_date", "low_supply_queries", "admitted", "empty_admitted", "diets", "exclude", "require",
        "session_id", "text", "environment", "direction", "label", "constraint", "subset",
        "model_id", "revision", "device", "device_name", "dtype", "instruction_sha256",
    }
)  # fmt: skip


class ReportTextError(RecipesRagError):
    """The summary would contain recipe text; nothing is written (FR-043a)."""


@dataclass(frozen=True)
class ReportInputs:
    """Everything the report reads; the loader in `metrics.data` fills it from the database and the files."""

    run_ids: tuple[str, ...]
    split: str
    queries: Sequence[EvalQuery]
    results: Sequence[ResultRow]
    traces: Mapping[tuple[str, str], Mapping[str, Any]]
    judged: JudgedData
    questions: Mapping[str, Sequence[str]]
    pool: Mapping[str, Sequence[int]]  # unfiltered pool per query
    tags: Mapping[int, RecipeTags]
    dictionary: Dictionary
    primaries: Sequence[PrimarySpec]
    llm_cost_rows: Sequence[tuple[str, float]]
    storage_bytes: Mapping[str, int]
    embedding_runs: Sequence[EmbeddingRun]
    fingerprint: str | None
    eval_freeze: str
    variant_freeze: str | None
    dev_run_count: int
    environment: str
    titles: Mapping[int, str] = field(default_factory=dict)
    with_run_ids: tuple[str, ...] = ()
    with_results: Sequence[ResultRow] = ()
    judge_versions: Mapping[str, Sequence[str]] = field(default_factory=dict)
    allow_incomplete: bool = False
    reranker: Mapping[str, Any] | None = None  # `RerankerInfo` as stored in the run summary file
    supersedes: str | None = None  # an earlier run whose preliminary numbers this report replaces
    run_cost_usd: float | None = None  # cost of the report's own run; None: all cost rows are its own


@dataclass(frozen=True)
class ResultsReport:
    summary: dict[str, Any]  # the committed, metrics-only view
    per_query: list[dict[str, Any]]  # D, D* and the numbers per query and variant (full report only)
    returned: list[dict[str, Any]]  # returned recipes with their states (full report only)
    titles: Mapping[int, str]


def check_splits(split: str, with_splits: Mapping[str, str]) -> None:
    """A report never mixes splits: a `--with` run of another split is a usage error (FR-031)."""
    for run_id, other in with_splits.items():
        if other != split:
            raise EvalInputError(f"run {run_id} is a {other} run, the report is for the {split} split")


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, DECIMALS)
    if isinstance(value, Mapping):
        return {str(k): _round(v) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType]
    if isinstance(value, (list, tuple)):
        return [_round(v) for v in value]  # pyright: ignore[reportUnknownVariableType]
    return value


def _mean(values: Iterable[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) / len(known) if known else None


def _variant_order(names: Iterable[str]) -> list[str]:
    order = list(VARIANTS)
    return sorted(set(names), key=lambda n: (order.index(n) if n in order else len(order), n))


def _subset_block(
    rows: Sequence[PrecisionMetrics], ranks: Mapping[tuple[str, str], RankingMetrics]
) -> dict[str, Any]:
    feasible = summarize_feasible(rows)
    ranked = [ranks[(r.variant, r.query_id)] for r in rows if (r.variant, r.query_id) in ranks]
    gaps = [retrieval_gap(k.d_star, r.combined_lo) for r, k in zip(rows, ranked, strict=False)]
    top = sum(k.returned_top for k in ranked)
    return {
        "queries": feasible.queries,
        "combined_p10_lo": feasible.combined_p10_lo,
        "combined_p10_hi": feasible.combined_p10_hi,
        "constraint_p10_lo": feasible.constraint_p10_lo,
        "constraint_p10_hi": feasible.constraint_p10_hi,
        "violations": feasible.violations,
        "violations_with_unknown": feasible.violations_with_unknown,
        "violation_share": feasible.violation_share,
        "precision_returned": feasible.precision_returned,
        "precision_returned_undefined": feasible.precision_undefined,
        "ndcg_gated": _mean(k.ndcg_gated for k in ranked),
        "ndcg_ungated": _mean(k.ndcg_ungated for k in ranked),
        "ndcg_gain_unknown_share": sum(k.unknown_gains for k in ranked) / top if top else None,
        "d_star_mean": _mean(float(k.d_star) for k in ranked),
        "retrieval_gap": _mean(gaps),
        "returned_mean": feasible.returned_mean,
        "short_share": feasible.short_share,
        "false_refusals": feasible.false_refusals,
    }


def _unknown_block(rows: Sequence[PrecisionMetrics]) -> dict[str, Any]:
    returned = sum(r.returned for r in rows)
    constraint: dict[str, int] = {}
    topic: dict[str, int] = {}
    for r in rows:
        for source, n in r.unknown_constraint.items():
            constraint[source] = constraint.get(source, 0) + n
        for source, n in r.unknown_topic.items():
            topic[source] = topic.get(source, 0) + n

    def share(n: int) -> float | None:
        return n / returned if returned else None

    return {
        "returned": returned,
        "constraint_unknown": share(sum(r.unknown_recipes for r in rows)),
        "constraint_sources": {s: share(n) for s, n in sorted(constraint.items())},
        "topic_unknown_sources": {s: share(n) for s, n in sorted(topic.items())},
    }


def _primary_values(
    spec: PrimarySpec, prec: Mapping[tuple[str, str], PrecisionMetrics], feasible: Collection[str]
) -> dict[str, dict[str, dict[str, float]]]:
    """Per-query values at the lower and upper bound; violations count unknowns as violations at the lower."""
    violations = "violations" in spec.metric
    values: dict[str, dict[str, dict[str, float]]] = {b: {} for b in BOUNDS}
    for (variant, query_id), m in prec.items():
        if query_id not in feasible:
            continue
        lower = float(m.violations_with_unknown) if violations else m.combined_p10_lo
        upper = float(m.violations) if violations else m.combined_p10_hi
        values["lower"].setdefault(variant, {})[query_id] = lower
        values["upper"].setdefault(variant, {})[query_id] = upper
    return values


def _bootstrap_dict(result: BootstrapResult) -> dict[str, Any]:
    return {
        "n": result.n,
        "mean_diff": result.mean_diff,
        "ci95": [result.ci_low, result.ci_high],
        "p": result.p,
        "sd_paired": result.sd_paired,
    }


def _comparison_dict(c: Comparison) -> dict[str, Any]:
    return {
        "id": c.id,
        "variants": list(c.variants),
        "metric": c.metric,
        "expected": c.expected,
        "population": "test split, feasible",
        "verdict": c.verdict,
        "exploratory": False,
        "bounds": {b: _bootstrap_dict(r) for b, r in c.bounds.items()},
        "p_holm": dict(c.p_holm),
    }


def _exploratory(
    base: str,
    prec: Mapping[tuple[str, str], PrecisionMetrics],
    others: Iterable[str],
    cross_freeze: Collection[str],
) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for other in others:
        bounds: dict[str, Any] = {}
        for bound, attr in (("lower", "combined_p10_lo"), ("upper", "combined_p10_hi")):
            a = {q: getattr(m, attr) for (v, q), m in prec.items() if v == base and m.kind == "feasible"}
            b = {q: getattr(m, attr) for (v, q), m in prec.items() if v == other and m.kind == "feasible"}
            common = sorted(set(a) & set(b))
            if common:
                bounds[bound] = _bootstrap_dict(
                    paired_bootstrap(np.array([a[q] for q in common]), np.array([b[q] for q in common]))
                )
        if bounds:
            found.append(
                {
                    "id": f"exploratory:{base}-vs-{other}",
                    "variants": [base, other],
                    "metric": "strict combined P@10",
                    "exploratory": True,
                    "cross_freeze": other in cross_freeze,
                    "bounds": {b: {k: v for k, v in r.items() if k != "p"} for b, r in bounds.items()},
                }
            )
    return found


def _agreement_dict(found: Mapping[str, VariantAgreement]) -> dict[str, Any]:
    def scores(items: Mapping[str, Any]) -> dict[str, Any]:
        return {
            k: {
                "true_positives": s.true_positives,
                "false_positives": s.false_positives,
                "false_negatives": s.false_negatives,
                "precision": s.precision,
                "recall": s.recall,
            }
            for k, s in items.items()
        }

    return {
        variant: {
            "queries": a.queries,
            "failed": a.failed,
            "exact_match_share": a.exact_share,
            "constraints": scores(a.overall),
            "by_kind": {
                kind: {
                    "queries": k.queries,
                    "exact_match_share": k.exact_share,
                    "constraints": scores(k.constraints),
                }
                for kind, k in a.by_kind.items()
            },
            "unmapped_phrases": a.unmapped_phrases,
            "refusal_errors": [
                {
                    "query_id": e.query_id,
                    "kind": e.kind,
                    "diets": list(e.parse.get("diets", ())),
                    "exclude": list(e.parse.get("exclude_ingredients", ())),
                    "require": list(e.parse.get("require_ingredients", ())),
                }
                for e in a.refusal_errors
            ],
        }
        for variant, a in found.items()
    }


def _latency_dict(
    latency: Mapping[str, cost_metrics.VariantLatency], vector: Mapping[str, cost_metrics.Percentiles]
) -> dict[str, Any]:
    return {
        "variants": {
            v: {
                "steps": {s: {"p50": p.p50, "p95": p.p95, "n": p.n} for s, p in sorted(lat.steps.items())},
                "retried_calls": lat.retried_calls,
                "queries": lat.queries,
                "failed": lat.failed,
            }
            for v, lat in latency.items()
        },
        "vector_search": {m: {"p50": p.p50, "p95": p.p95, "n": p.n} for m, p in sorted(vector.items())},
    }


def _notes(inputs: ReportInputs, low_supply: Sequence[str], preliminary: bool) -> list[str]:
    notes = [
        "The test split has only three `empty` queries, so counts and shares on them are coarse.",
        "Queries with supply D below "
        f"{MIN_SUPPLY} (low supply): {', '.join(low_supply) if low_supply else 'none'}.",
        "Tuning on the dev split changed only V1 parts (parser prompt, answer prompt, fusion constant, "
        f"channel depth, fused depth, and the choice of the reranker model); only V1 has tunable parts, "
        f"V0 has none. {inputs.dev_run_count} dev runs were made before the variant freeze.",
        f"Latency was measured on {inputs.environment}; retried calls are included.",
        "A report is a snapshot: later runs do not change it.",
    ]
    if inputs.split == "dev":
        notes.append(
            "This is a dev run: several queries ran at once, so its latency is not comparable between "
            "variants, and the numbers are not the pre-registered test result."
        )
    if inputs.supersedes is not None:
        notes.append(f"The numbers of run {inputs.supersedes} were preliminary; this report supersedes them.")
    if preliminary:
        notes.append("PRELIMINARY: judging is incomplete or pairs are missing; the numbers can still change.")
    return notes


def _reranker_dict(info: Mapping[str, Any]) -> dict[str, Any]:
    """Only the known `RerankerInfo` fields reach the committed summary."""
    return {f.name: info[f.name] for f in fields(RerankerInfo) if f.name in info}


def _sc008_dict(inputs: ReportInputs) -> dict[str, Any]:
    cost = inputs.run_cost_usd
    if cost is None:
        cost = sum(usd for _, usd in inputs.llm_cost_rows)
    verdict = "pass" if cost <= SC008_LIMIT_USD else "fail"
    return {"limit_usd": SC008_LIMIT_USD, "cost_usd": cost, "verdict": verdict}


def compute_report(inputs: ReportInputs) -> ResultsReport:
    queries = [q for q in inputs.queries if q.status != "replaced"]
    by_id = {q.query_id: q for q in queries}
    results = [r for r in inputs.results if r.query_id in by_id]
    variants = _variant_order(r.variant for r in results)
    stored = {(r.variant, r.query_id) for r in results}
    missing = sorted((v, q) for v in variants for q in by_id if (v, q) not in stored)
    if missing and not inputs.allow_incomplete:
        shown = ", ".join(f"{v} on {q}" for v, q in missing[:5])
        raise EvalInputError(
            f"{len(missing)} pairs have no result ({shown}); rerun, or pass --allow-incomplete to name them"
        )

    feasible = {q.query_id for q in queries if q.kind == "feasible"}
    with_results = [r for r in inputs.with_results if r.query_id in by_id]
    recipes: dict[str, list[int]] = {}
    for row in [*results, *with_results]:
        if by_id[row.query_id].kind != "contradiction":
            recipes.setdefault(row.query_id, []).extend(row.recipe_ids)
    returned_only = {q: list(dict.fromkeys(ids)) for q, ids in recipes.items()}
    for query_id, ids in inputs.pool.items():
        if query_id in by_id and by_id[query_id].kind != "contradiction":
            recipes.setdefault(query_id, []).extend(ids)
    recipes = {q: list(dict.fromkeys(ids)) for q, ids in recipes.items()}
    states: StatesTable = returned_states(recipes, inputs.questions, feasible=feasible, judged=inputs.judged)
    coverage = judging_coverage(returned_only, inputs.questions, feasible=feasible, judged=inputs.judged)
    preliminary = bool(missing) or not coverage.final

    judged_pool = {
        q: [
            r
            for r in inputs.pool.get(q, ())
            if has_judgment(r, q, inputs.questions.get(q, ()), inputs.judged, with_topic=q in feasible)
        ]
        for q in feasible
    }
    prec = {(r.variant, r.query_id): precision_metrics(r, by_id[r.query_id], states) for r in results}
    ideal = {q: judged_set(q, [*results, *with_results], judged_pool) for q in feasible}
    ranks = {
        (r.variant, r.query_id): ranking_metrics(r, r.query_id, states, ideal[r.query_id])
        for r in results
        if r.query_id in feasible
    }

    low_supply = sorted(
        q.query_id
        for q in queries
        if q.kind == "feasible" and q.supply_d is not None and q.supply_d < MIN_SUPPLY
    )
    variant_blocks: dict[str, Any] = {}
    unknown_shares: dict[str, Any] = {}
    refusals: dict[str, Any] = {}
    for variant in variants:
        rows = [m for (v, _), m in sorted(prec.items()) if v == variant]
        block = {name: _subset_block(select_subset(rows, queries, name), ranks) for name in SUBSETS}
        empty = summarize_empty([m for m in rows if m.kind == "empty"])
        contradiction = summarize_contradiction([m for m in rows if m.kind == "contradiction"])
        block["empty"] = {
            "queries": empty.queries,
            "violations": empty.violations,
            "violations_with_unknown": empty.violations_with_unknown,
            "violation_share": empty.violation_share,
        }
        block["contradiction"] = {"queries": contradiction.queries}
        variant_blocks[variant] = block
        feasible_rows = select_subset(rows, queries, "all")
        unknown_shares[variant] = {
            "all": _unknown_block(feasible_rows),
            "low_supply": _unknown_block([m for m in feasible_rows if m.query_id in low_supply]),
            "empty": _unknown_block([m for m in rows if m.kind == "empty"]),
        }
        refusals[variant] = {
            "false_refusals": sum(m.refused for m in feasible_rows),
            "empty_correct": empty.correct_refusals,
            "empty_admitted": list(empty.admitted),
            "contradiction_correct": contradiction.correct_refusals,
            "contradiction_missed": contradiction.queries - contradiction.correct_refusals,
        }

    comparisons = _holm_across(inputs.primaries, prec, feasible, variants)

    with_variants = _variant_order(r.variant for r in with_results)
    cross = [v for v in with_variants if v not in variants]
    if "v1" in variants:
        prec_all = dict(prec)
        for row in with_results:
            prec_all[(row.variant, row.query_id)] = precision_metrics(row, by_id[row.query_id], states)
        others = [v for v in _variant_order([*variants, *with_variants]) if v != "v1"]
        comparisons.extend(_exploratory("v1", prec_all, others, cross))

    parser = parser_agreement(inputs.traces, queries, inputs.dictionary)
    filtered = {v for v in variants if v in VARIANTS and VARIANTS[v].filter}
    integrity = filter_integrity(
        results, inputs.traces, inputs.tags, inputs.dictionary, filtered_variants=filtered
    )
    latency = cost_metrics.latency_stats({k: t for k, t in inputs.traces.items() if k[0] in variants})
    model_of = {
        v: VARIANTS[v].embedding.key for v in variants if v in VARIANTS and VARIANTS[v].family == "v0"
    }
    rejected = cost_metrics.wrongly_rejected(queries, inputs.pool, inputs.tags, states, inputs.dictionary)
    maintenance = cost_metrics.embedding_maintenance(inputs.storage_bytes, inputs.embedding_runs)

    summary: dict[str, Any] = {
        "run_ids": list(inputs.run_ids),
        "with_run_ids": list(inputs.with_run_ids),
        "split": inputs.split,
        "fingerprint": inputs.fingerprint,
        "eval_freeze": inputs.eval_freeze,
        "variant_freeze": inputs.variant_freeze,
        "preliminary": preliminary,
        "judges": {"note": JUDGES_NOTE, **{k: list(v) for k, v in inputs.judge_versions.items()}},
        "judging_coverage": {
            "pairs": coverage.total,
            "failed": coverage.failed,
            "not_judged": coverage.not_judged,
            "final": coverage.final,
        },
        "subsets": {
            "all": sum(q.kind == "feasible" for q in queries),
            "d10": sum(1 for q in queries if q.kind == "feasible" and (q.supply_d or 0) >= MIN_SUPPLY),
            "concrete": sum(q.topic_kind == "concrete" for q in queries),
            "abstract": sum(q.topic_kind == "abstract" for q in queries),
            "empty": sum(q.kind == "empty" for q in queries),
            "contradiction": sum(q.kind == "contradiction" for q in queries),
        },
        "variants": variant_blocks,
        "comparisons": comparisons,
        "unknown_shares": unknown_shares,
        "parser_agreement": _agreement_dict(parser),
        "refusals": refusals,
        "filter_integrity": {
            v: sum(1 for i in integrity if i.variant == v) for v in variants if v in filtered
        },
        "wrongly_rejected": {
            "mean_share": rejected.mean_share,
            "pooled_share": rejected.pooled_share,
            "per_query": {
                q: {
                    "pool": s.pool,
                    "rejected": s.rejected,
                    "wrongly_rejected": s.wrongly_rejected,
                    "share": s.share,
                }
                for q, s in sorted(rejected.per_query.items())
            },
        },
        "cost": cost_metrics.cost_by_variant(inputs.llm_cost_rows),
        "latency": _latency_dict(latency, cost_metrics.vector_search_latency(latency, model_of)),
        "embedding_maintenance": {
            m: {"storage_bytes": r.storage_bytes, "recipes_per_s": r.recipes_per_s, "cost_usd": r.cost_usd}
            for m, r in maintenance.items()
        },
        "low_supply_queries": low_supply,
        "notes": _notes(inputs, low_supply, preliminary),
    }
    if inputs.reranker:
        summary["reranker"] = _reranker_dict(inputs.reranker)
    if inputs.split == "test":
        summary["sc008"] = _sc008_dict(inputs)
    if missing:
        summary["missing_pairs"] = [{"variant": v, "query_id": q} for v, q in missing]
    per_query = _per_query_rows(queries, variants, prec, ranks, ideal)
    returned = _returned_rows(results, states)
    return ResultsReport(_round(summary), _round(per_query), returned, dict(inputs.titles))


def _holm_across(
    primaries: Sequence[PrimarySpec],
    prec: Mapping[tuple[str, str], PrecisionMetrics],
    feasible: Collection[str],
    variants: Sequence[str],
) -> list[dict[str, Any]]:
    """G1 and G2 are tested with their own metric, Holm-corrected over both (FR-041)."""
    values: dict[str, dict[str, dict[str, float]]] = {b: {} for b in BOUNDS}
    keyed: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for spec in primaries:
        own = _primary_values(spec, prec, feasible)
        keyed[spec.id] = own
    # evaluate each spec on its own values but correct jointly: give the evaluator namespaced variants
    namespaced: list[PrimarySpec] = []
    for spec in primaries:
        first, second = (f"{spec.id}:{v}" for v in spec.variants)
        namespaced.append(PrimarySpec(spec.id, (first, second), spec.metric, spec.expected))
        for bound in BOUNDS:
            for v, label in zip(spec.variants, (first, second), strict=True):
                if v in keyed[spec.id][bound]:
                    values[bound][label] = keyed[spec.id][bound][v]
    available = {f"{spec.id}:{v}" for spec in primaries for v in spec.variants if v in variants}
    found = evaluate_primaries(namespaced, values, available=available)
    out: list[dict[str, Any]] = []
    for spec, comparison in zip(primaries, found, strict=True):
        entry = _comparison_dict(comparison)
        entry["variants"] = list(spec.variants)
        out.append(entry)
    return out


def _per_query_rows(
    queries: Sequence[EvalQuery],
    variants: Sequence[str],
    prec: Mapping[tuple[str, str], PrecisionMetrics],
    ranks: Mapping[tuple[str, str], RankingMetrics],
    ideal: Mapping[str, Sequence[int]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for q in sorted(queries, key=lambda q: q.query_id):
        row: dict[str, Any] = {
            "query_id": q.query_id,
            "kind": q.kind,
            "D": q.supply_d,
            "judged_set": len(ideal.get(q.query_id, ())),
        }
        for v in variants:
            m, k = prec.get((v, q.query_id)), ranks.get((v, q.query_id))
            if m is None:
                continue
            row[v] = {
                "returned": m.returned,
                "refused": m.refused,
                "combined_p10_lo": m.combined_p10_lo,
                "combined_p10_hi": m.combined_p10_hi,
                "violations": m.violations,
                "d_star": k.d_star if k else None,
                "ndcg_gated": k.ndcg_gated if k else None,
            }
        rows.append(row)
    return rows


def _returned_rows(results: Sequence[ResultRow], states: StatesTable) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in results:
        recipes = []
        for rank, recipe_id in enumerate(r.recipe_ids, start=1):
            s = states.get((r.query_id, recipe_id))
            recipes.append(
                {
                    "rank": rank,
                    "recipe_id": recipe_id,
                    "state": s.constraint if s else None,
                    "sources": sorted(s.sources) if s else [],
                    "grade": s.grade if s else None,
                }
            )
        rows.append({"variant": r.variant, "query_id": r.query_id, "status": r.status, "recipes": recipes})
    return rows


def summary_has_no_recipe_text(
    summary: Mapping[str, object], titles: Iterable[str], *, allowed_texts: Collection[str] = ()
) -> list[str]:
    """Problems that would put recipe text into the committed summary (FR-043a); empty when it is clean.

    A string is allowed only under a whitelisted key, and no returned recipe title may appear inside any
    string (a string equal to an allowed text, such as a query text, is exempt from the title check).
    """
    wanted = [(t, t.lower()) for t in titles if t]
    problems: list[str] = []

    def walk(value: object, key: str, path: str) -> None:
        if isinstance(value, Mapping):
            for k, v in value.items():  # pyright: ignore[reportUnknownVariableType]
                walk(v, str(k), f"{path}.{k}")  # pyright: ignore[reportUnknownArgumentType]
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):  # pyright: ignore[reportUnknownVariableType]
                walk(item, key, f"{path}[{i}]")
        elif isinstance(value, str):
            if key not in ALLOWED_STRING_KEYS:
                problems.append(f"{path}: a string under the key {key!r} is not allowed in the summary")
            if value not in allowed_texts:
                lowered = value.lower()
                problems.extend(
                    f"{path}: contains the recipe title {t!r}" for t, low in wanted if low in lowered
                )

    walk(summary, "", "summary")
    return problems


def _summary_md(summary: Mapping[str, Any]) -> str:
    from recipes_rag.eval.metrics.render import render_summary

    return render_summary(summary)


def write_reports(
    report: ResultsReport,
    *,
    run_id: str,
    full_dir: Path,
    summary_dir: Path,
    titles: Iterable[str],
    allowed_texts: Collection[str],
) -> tuple[Path, Path, Path]:
    """Write the full report, then the summary (`.md` and `.json`); nothing is written on a text hit."""
    from recipes_rag.eval.metrics.render import render_full

    problems = summary_has_no_recipe_text(report.summary, list(titles), allowed_texts=allowed_texts)
    if problems:
        raise ReportTextError("the summary would contain recipe text: " + "; ".join(problems[:3]))
    markdown = _summary_md(report.summary)
    if any(t.lower() in markdown.lower() for t in report.titles.values() if t):
        raise ReportTextError("the rendered summary contains a recipe title")
    full_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    full = full_dir / f"results_{run_id}.md"
    md = summary_dir / f"{run_id}.md"
    js = summary_dir / f"{run_id}.json"
    full.write_text(render_full(report), encoding="utf-8", newline="\n")
    md.write_text(markdown, encoding="utf-8", newline="\n")
    js.write_text(json.dumps(report.summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return full, md, js
