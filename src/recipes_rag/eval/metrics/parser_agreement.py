"""Agreement of the parser's mapped hard constraints with the query's ideal constraints (FR-037a).

The unit of comparison is the canonical dictionary entry (ideal names are canonicalised with `resolve_name`)
and the diet value. Unmapped phrases are not constraints and are counted apart. Topic, `search_text` and
`keywords` are not compared. Evaluation code only: system code never sees the ideal constraints.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from recipes_rag.dictionary import Dictionary, resolve_name
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.variants.registry import VARIANTS

KINDS = ("diets", "exclude", "require")
QUERY_KINDS = ("feasible", "empty", "contradiction")


@dataclass(frozen=True)
class Score:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> float | None:
        found = self.true_positives + self.false_positives
        return self.true_positives / found if found else None

    @property
    def recall(self) -> float | None:
        wanted = self.true_positives + self.false_negatives
        return self.true_positives / wanted if wanted else None

    def plus(self, ideal: frozenset[str], parsed: frozenset[str]) -> Score:
        return Score(
            self.true_positives + len(ideal & parsed),
            self.false_positives + len(parsed - ideal),
            self.false_negatives + len(ideal - parsed),
        )


@dataclass(frozen=True)
class KindAgreement:
    queries: int
    exact: int
    constraints: Mapping[str, Score]

    @property
    def exact_share(self) -> float | None:
        return self.exact / self.queries if self.queries else None


@dataclass(frozen=True)
class RefusalError:
    """A refusal the parser got wrong, with its parse for the error analysis."""

    query_id: str
    kind: Literal["false", "missed"]
    parse: Mapping[str, Any]


@dataclass(frozen=True)
class VariantAgreement:
    queries: int
    failed: int  # queries that failed after retries: not compared
    exact: int
    overall: Mapping[str, Score]
    by_kind: Mapping[str, KindAgreement]
    unmapped_phrases: int
    refusal_errors: tuple[RefusalError, ...]

    @property
    def exact_share(self) -> float | None:
        return self.exact / self.queries if self.queries else None


def _ideal(query: EvalQuery, dictionary: Dictionary) -> dict[str, frozenset[str]]:
    def entries(names: Sequence[str]) -> frozenset[str]:
        return frozenset(e for e in (resolve_name(n, dictionary) for n in names) if e is not None)

    constraints = query.constraints
    return {
        "diets": frozenset(d.value for d in constraints.diets),
        "exclude": entries(constraints.exclude_ingredients),
        "require": entries(constraints.require_ingredients),
    }


def _parsed(trace: Mapping[str, Any]) -> dict[str, frozenset[str]]:
    mapping = trace["mapping"]
    return {
        "diets": frozenset(trace["parse"].get("diets", ())),
        "exclude": frozenset(mapping["exclude"]["entries"]),
        "require": frozenset(mapping["require"]["entries"]),
    }


def _runs_the_parser(variant: str, traces: Sequence[Mapping[str, Any]]) -> bool:
    spec = VARIANTS.get(variant)
    if spec is not None:
        return spec.parse  # v1_oracle gets the ideal constraints as its parse: nothing to compare
    return any(t.get("parse") for t in traces)


def parser_agreement(
    traces: Mapping[tuple[str, str], Mapping[str, Any]],
    queries: Sequence[EvalQuery],
    dictionary: Dictionary,
) -> dict[str, VariantAgreement]:
    """Agreement per variant that runs the parser, over the queries it has a trace for."""
    by_id = {q.query_id: q for q in queries}
    variants = sorted({variant for variant, _ in traces})
    found: dict[str, VariantAgreement] = {}
    for variant in variants:
        own = {query_id: t for (v, query_id), t in traces.items() if v == variant and query_id in by_id}
        if not _runs_the_parser(variant, list(own.values())):
            continue
        overall = {k: Score() for k in KINDS}
        per_kind = {k: {c: Score() for c in KINDS} for k in QUERY_KINDS}
        counts = {k: [0, 0] for k in QUERY_KINDS}  # queries, exact
        failed = unmapped = 0
        errors: list[RefusalError] = []
        for query_id in sorted(own):
            trace, query = own[query_id], by_id[query_id]
            if trace.get("error") or not trace.get("parse"):
                failed += 1
                continue
            ideal, parsed = _ideal(query, dictionary), _parsed(trace)
            for kind in KINDS:
                overall[kind] = overall[kind].plus(ideal[kind], parsed[kind])
                per_kind[query.kind][kind] = per_kind[query.kind][kind].plus(ideal[kind], parsed[kind])
            counts[query.kind][0] += 1
            counts[query.kind][1] += ideal == parsed
            unmapped += sum(len(trace["mapping"][k]["unmapped"]) for k in ("exclude", "require"))
            refused = trace.get("refusal") is not None
            if query.kind == "feasible" and refused:
                errors.append(RefusalError(query_id, "false", trace["parse"]))
            elif query.kind == "contradiction" and not refused:
                errors.append(RefusalError(query_id, "missed", trace["parse"]))
        found[variant] = VariantAgreement(
            queries=sum(c[0] for c in counts.values()),
            failed=failed,
            exact=sum(c[1] for c in counts.values()),
            overall=overall,
            by_kind={k: KindAgreement(counts[k][0], counts[k][1], per_kind[k]) for k in QUERY_KINDS},
            unmapped_phrases=unmapped,
            refusal_errors=tuple(errors),
        )
    return found
