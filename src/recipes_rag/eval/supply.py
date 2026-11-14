"""Supply D of a `feasible` query: pooled recipes that satisfy it and are on topic (FR-037).

D counts the recipes of the unfiltered pool whose constraint state is `satisfies` under the per-diet judge
choice and the stage-1 thresholds and whose topic grade is at least 2. `unknown` counts as not satisfying.
Judge-side code: it never reads `eval.ground_truth` (FR-007).
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

from recipes_rag.core.topics import Topic
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.guide import Guide
from recipes_rag.eval.judges.pairs import constraint_question_ids, judgment_state
from recipes_rag.eval.queries.checks import SupportFunction, check_coverage, check_split_counts
from recipes_rag.eval.queries.generator import generate
from recipes_rag.eval.queries.index import GroundTruthIndex
from recipes_rag.eval.queries.model import EvalQuery, Proposal, Template
from recipes_rag.eval.states import State, Thresholds, recipe_state

log = logging.getLogger(__name__)

MIN_SUPPLY = 10  # a frozen test query needs at least this many relevant satisfying recipes
RELEVANT_GRADE = 2  # topic grade 2 or 3 is relevant, 0 or 1 is not (spec 003, FR-037)


@dataclass(frozen=True)
class SupplyInputs:
    """Everything D needs, read once from the judgments."""

    pool: Mapping[str, Sequence[int]]  # query_id -> recipe ids of the unfiltered pool
    confidences: Mapping[tuple[int, str], float]  # Decider P(yes) per (recipe, constraint question)
    llm_answers: Mapping[tuple[int, str], str]  # LLM yes/no per (recipe, constraint question)
    grades: Mapping[tuple[int, str], str]  # topic grade per (recipe, `topic:<query_id>`)
    thresholds: Thresholds
    decider_version: str
    llm_diets: Collection[Diet]


def _relevant(grades: Mapping[tuple[int, str], str], recipe_id: int, query_id: str) -> bool:
    grade = grades.get((recipe_id, f"topic:{query_id}"))
    return grade is not None and grade.isdigit() and int(grade) >= RELEVANT_GRADE


def compute_supply(
    queries: Iterable[EvalQuery], inputs: SupplyInputs, dictionary: Dictionary, guide: Guide
) -> dict[str, int]:
    """D per `feasible` query; other kinds have no supply."""
    result: dict[str, int] = {}
    for query in queries:
        if query.kind != "feasible":
            continue
        question_ids = constraint_question_ids(query, dictionary, guide)
        count = 0
        for recipe_id in inputs.pool.get(query.query_id, ()):
            if not _relevant(inputs.grades, recipe_id, query.query_id):
                continue
            states: list[State] = [
                judgment_state(
                    recipe_id,
                    question_id,
                    confidences=inputs.confidences,
                    thresholds=inputs.thresholds,
                    decider_version=inputs.decider_version,
                    llm_diets=inputs.llm_diets,
                    llm_answers=inputs.llm_answers,
                )
                for question_id in question_ids
            ]
            count += recipe_state(states) == "satisfies"
        result[query.query_id] = count
    return result


def low_supply(supply: Mapping[str, int], minimum: int = MIN_SUPPLY) -> list[str]:
    """The queries below the minimum supply, sorted by id."""
    return sorted(query_id for query_id, d in supply.items() if d < minimum)


def replacements_per_template(queries: Iterable[EvalQuery], replaced: Collection[str]) -> dict[str, int]:
    """How many of the replaced queries came from each template."""
    counts = Counter(q.template_id for q in queries if q.query_id in replaced)
    return dict(sorted(counts.items()))


@dataclass(frozen=True)
class Replacement:
    """An approved new query and the low-supply query it replaces."""

    replaces: str
    query: EvalQuery


def _rules_failing(
    queries: Sequence[EvalQuery], split: str, dictionary: Dictionary, support: SupportFunction
) -> set[str]:
    """The failing coverage rules of a split, with the counts blanked: a rule that already failed and still
    fails with another count is not new."""
    problems = (*check_split_counts(queries, split), *check_coverage(queries, split, dictionary, support))
    return {re.sub(r"\d+", "#", problem) for problem in problems}


def apply_replacements(
    existing: Sequence[EvalQuery],
    replacements: Sequence[Replacement],
    dictionary: Dictionary,
    support: SupportFunction,
) -> list[EvalQuery]:
    """The stored queries after the replacements: old ones `replaced`, new ones linked by `replaces`.

    Rejected with `EvalInputError`: an unknown, frozen or twice replaced query (one the empty review already
    marked `replaced` can still get its replacement), a new query from another
    template or split, and a replacement that makes the coverage rules of its split fail where they held
    before (FR-037). Returns the changed old queries and the new ones only.
    """
    by_id = {q.query_id: q for q in existing}
    seen: set[str] = set()
    changed: dict[str, EvalQuery] = {}
    added: list[EvalQuery] = []
    for item in replacements:
        old = by_id.get(item.replaces)
        if old is None:
            raise EvalInputError(f"{item.replaces}: no such query to replace")
        if item.replaces in seen:
            raise EvalInputError(f"{item.replaces} is replaced twice")
        seen.add(item.replaces)
        if old.status == "frozen":
            raise EvalInputError(f"{item.replaces} is frozen and cannot be replaced")
        if old.status == "replaced" and any(q.replaces == old.query_id for q in existing):
            raise EvalInputError(f"{item.replaces} is already replaced by another query")
        if old.status not in ("active", "replaced"):
            raise EvalInputError(f"{item.replaces} is {old.status}, only an active query can be replaced")
        new = item.query
        if (old.kind, old.split, old.template_id) != (new.kind, new.split, new.template_id):
            raise EvalInputError(
                f"{new.query_id} must come from the same template and split as {item.replaces}"
                f" ({old.template_id}, {old.split})"
            )
        changed[old.query_id] = old.model_copy(update={"status": "replaced"})
        added.append(new.model_copy(update={"replaces": old.query_id}))
    after = [changed.get(q.query_id, q) for q in existing] + added
    for split in sorted({q.split for q in added}):
        before = _rules_failing(existing, split, dictionary, support)
        broken = _rules_failing(after, split, dictionary, support) - before
        if broken:
            raise EvalInputError(
                f"the replacements break the {split} coverage rules: " + "; ".join(sorted(broken))
            )
    return [*changed.values(), *added]


@dataclass(frozen=True)
class ProposedReplacement:
    """A candidate for the review sheet: a new proposal and the query it would replace."""

    replaces: str
    proposal: Proposal


def _as_query(proposal: Proposal) -> EvalQuery:
    """The proposal as a stored query under a throw-away id, to test the coverage it would leave."""
    return EvalQuery(
        query_id=f"{proposal.split}-{proposal.kind}-98",
        text=proposal.text,
        kind=proposal.kind,
        split=proposal.split,
        topic_kind=proposal.topic_kind,
        constraints=proposal.constraints,
        candidate_count=proposal.candidate_count,
        template_id=proposal.template_id,
        status="active",
    )


def propose_replacements(
    low: Sequence[EvalQuery],
    *,
    existing: Sequence[EvalQuery],
    seed: int,
    topics: Sequence[Topic],
    templates: Sequence[Template],
    dictionary: Dictionary,
    index: GroundTruthIndex,
    support: SupportFunction,
    per_query: int = 3,
    attempts: int = 300,
) -> tuple[list[ProposedReplacement], list[str]]:
    """Up to `per_query` candidates for each low-supply query, from its own template and topic kind.

    Every candidate passed `check_query` (the generator guarantees it), is not a duplicate of a stored or
    already proposed query, and leaves the coverage rules of its split as they were (FR-037). Queries
    without a candidate are named in the second result.
    """
    by_template = {t.id: t for t in templates}
    groups: dict[tuple[str, str | None, str], list[EvalQuery]] = {}
    for query in sorted(low, key=lambda q: q.query_id):
        groups.setdefault((query.template_id, query.topic_kind, query.split), []).append(query)
    found: list[ProposedReplacement] = []
    notes: list[str] = []
    taken: list[object] = list(existing)
    for (template_id, topic_kind, split), olds in groups.items():
        template = by_template.get(template_id)
        if template is None:
            notes.extend(f"{q.query_id}: template {template_id} is not in the templates file" for q in olds)
            continue
        result = generate(
            split=split,  # pyright: ignore[reportArgumentType]
            seed=seed,
            topics=topics,
            templates=[template],
            dictionary=dictionary,
            index=index,
            existing=taken,  # pyright: ignore[reportArgumentType]
            per_template=per_query * len(olds),
            attempts=attempts,
        )
        candidates = [p for p in result.proposals if p.topic_kind == topic_kind]
        for position, proposal in enumerate(candidates):
            old = olds[position % len(olds)]
            try:
                apply_replacements(
                    existing, [Replacement(old.query_id, _as_query(proposal))], dictionary, support
                )
            except EvalInputError as exc:
                log.info("candidate %r for %s dropped: %s", proposal.text, old.query_id, exc)
                continue
            found.append(ProposedReplacement(old.query_id, proposal))
            taken.append(proposal)
        for old in olds:
            if not any(r.replaces == old.query_id for r in found):
                notes.append(
                    f"{old.query_id}: no candidate from template {template_id} within the attempt budget"
                )
    return found, notes
