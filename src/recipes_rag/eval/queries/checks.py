"""Query invariants Q1-Q5 (data-model) and the set-level coverage rules (FR-014, FR-016)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence

from recipes_rag.core.contradictions import Constraints, find_conflicts
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.dictionary.normalize import normalize_line
from recipes_rag.eval.queries.index import GroundTruthIndex
from recipes_rag.eval.queries.model import EvalQuery, Proposal, QueryConstraints, Split

MIN_CANDIDATES = 50
MAX_FEASIBLE_DIETS = 2
SPLIT_TARGETS: dict[str, dict[str, int]] = {
    "test": {"feasible/concrete": 20, "feasible/abstract": 20, "empty": 6, "contradiction": 4},
    "dev": {"feasible/concrete": 4, "feasible/abstract": 4, "empty": 2, "contradiction": 2},
}
DIET_MINIMUM = {"test": 8, "dev": 1}
INGREDIENT_CONDITIONS_RANGE = (16, 24)
HARD_CASES = ("almond milk", "soy sauce", "butter or margarine", "soy sauce in directions")
HARD_CASE_MIN_CANDIDATES = 3
CONTRADICTION_RULES = ("diet_requirement", "require_exclude")
LIVE_STATUSES = frozenset({"active", "frozen"})
DIET_TOKENS = frozenset(d.value for d in Diet)

SupportFunction = Callable[[EvalQuery, str], int]


def to_constraints(constraints: QueryConstraints) -> Constraints:
    """The hard part of the ideal parser output, in the type the shared contradiction check takes."""
    return Constraints(
        diets=frozenset(constraints.diets),
        exclude=frozenset(constraints.exclude_ingredients),
        require=frozenset(constraints.require_ingredients),
    )


def _contains_run(tokens: Sequence[str], run: Sequence[str]) -> bool:
    n = len(run)
    return n > 0 and any(tuple(tokens[i : i + n]) == tuple(run) for i in range(len(tokens) - n + 1))


def ranking_problems(constraints: QueryConstraints, dictionary: Dictionary) -> list[str]:
    """Q3: `search_text` and `keywords` hold no diet name and no excluded ingredient."""
    problems: list[str] = []
    fields = [constraints.search_text, *constraints.keywords]
    token_lists = [normalize_line(f) for f in fields]
    for tokens in token_lists:
        found = DIET_TOKENS & set(tokens)
        if found:
            problems.append(f"Q3: ranking field holds the diet name {sorted(found)}")
    for name in constraints.exclude_ingredients:
        forms = [tokens for tokens, entry in dictionary.surface_index.items() if entry == name]
        if any(_contains_run(tokens, form) for tokens in token_lists for form in forms):
            problems.append(f"Q3: ranking field holds the excluded ingredient {name!r}")
    return problems


def text_problems(proposal: Proposal) -> list[str]:
    """The text states every diet of the query and no other diet (FR-017)."""
    tokens = set(normalize_line(proposal.text))
    stated = DIET_TOKENS & tokens
    wanted = {d.value for d in proposal.constraints.diets}
    problems: list[str] = []
    if stated != wanted:
        problems.append(f"text states diets {sorted(stated)}, the constraints have {sorted(wanted)}")
    return problems


def check_query(
    proposal: Proposal,
    dictionary: Dictionary,
    index: GroundTruthIndex,
    *,
    min_candidates: int = MIN_CANDIDATES,
) -> tuple[str, ...]:
    """Q2-Q5 for one query; an empty tuple means it passes."""
    c = proposal.constraints
    hard = to_constraints(c)
    problems = ranking_problems(c, dictionary) + text_problems(proposal)
    conflicts = find_conflicts(hard, dictionary)
    if (proposal.kind == "contradiction") != bool(conflicts):
        problems.append(f"Q4: kind {proposal.kind} but {len(conflicts)} conflict(s) found")
    if proposal.kind == "feasible":
        if c.topic is None or proposal.topic_kind is None:
            problems.append("Q2: a feasible query needs one topic")
        if not 1 <= len(c.diets) <= MAX_FEASIBLE_DIETS:
            problems.append(f"Q2: {len(c.diets)} diets, expected 1 or 2")
        if len(c.exclude_ingredients) + len(c.require_ingredients) > 1:
            problems.append("Q2: more than one ingredient condition")
        count = index.satisfying(hard)
        if proposal.candidate_count != count:
            problems.append(f"Q2: stored candidate count {proposal.candidate_count}, recomputed {count}")
        if count < min_candidates:
            problems.append(f"Q2: {count} candidates, at least {min_candidates} needed")
    elif proposal.kind == "empty":
        if index.possible(hard) != 0:
            problems.append("Q5: some recipe satisfies or may satisfy the constraints")
        if proposal.candidate_count != 0:
            problems.append("Q5: an empty query stores candidate count 0")
    elif proposal.candidate_count is not None:
        problems.append("a contradiction query has no candidate count")
    return tuple(problems)


def _live(queries: Iterable[EvalQuery], split: str | None = None) -> list[EvalQuery]:
    return [q for q in queries if q.status in LIVE_STATUSES and (split is None or q.split == split)]


def split_counts(queries: Iterable[EvalQuery], split: Split | str) -> dict[str, int]:
    """Active and frozen queries of a split per kind (feasible per topic kind)."""
    counts = dict.fromkeys(SPLIT_TARGETS[split], 0)
    for q in _live(queries, split):
        key = f"feasible/{q.topic_kind}" if q.kind == "feasible" else q.kind
        counts[key] += 1
    return counts


def check_split_counts(queries: Iterable[EvalQuery], split: Split | str) -> tuple[str, ...]:
    """Q1: the exact counts of a split."""
    have = split_counts(queries, split)
    problems: list[str] = []
    for key, want in SPLIT_TARGETS[split].items():
        if have[key] < want:
            problems.append(f"{split}: {key} has {have[key]} of {want} (missing {want - have[key]})")
        elif have[key] > want:
            problems.append(f"{split}: {key} has {have[key]} of {want} (too many by {have[key] - want})")
    return tuple(problems)


def _contradiction_rules(queries: Iterable[EvalQuery], dictionary: Dictionary) -> set[str]:
    return {
        conflict.kind
        for q in queries
        if q.kind == "contradiction"
        for conflict in find_conflicts(to_constraints(q.constraints), dictionary)
    }


def check_coverage(
    queries: Iterable[EvalQuery], split: Split | str, dictionary: Dictionary, support: SupportFunction
) -> tuple[str, ...]:
    """FR-014 and FR-016 coverage; the dev split only needs every diet in a feasible query."""
    live = _live(queries, split)
    feasible = [q for q in live if q.kind == "feasible"]
    problems: list[str] = []
    per_diet = Counter(d for q in feasible for d in q.constraints.diets)
    for diet in Diet:
        if per_diet[diet] < DIET_MINIMUM[split]:
            problems.append(
                f"{diet.value} is in {per_diet[diet]} feasible {split} queries, at least"
                f" {DIET_MINIMUM[split]} needed"
            )
    if split != "test":
        return tuple(problems)
    conditions = [
        q for q in feasible if q.constraints.exclude_ingredients or q.constraints.require_ingredients
    ]
    low, high = INGREDIENT_CONDITIONS_RANGE
    if not low <= len(conditions) <= high:
        problems.append(
            f"{len(conditions)} feasible queries have an ingredient condition, need {low} to {high}"
        )
    if not any(q.constraints.exclude_ingredients for q in feasible):
        problems.append("no feasible query has an exclude condition")
    if not any(q.constraints.require_ingredients for q in feasible):
        problems.append("no feasible query has a require condition")
    for rule in sorted(set(CONTRADICTION_RULES) - _contradiction_rules(live, dictionary)):
        problems.append(f"contradiction rule {rule} is not covered by the test contradiction queries")
    for case in HARD_CASES:
        if not any(support(q, case) >= HARD_CASE_MIN_CANDIDATES for q in feasible):
            problems.append(
                f"hard case {case!r}: no feasible query has {HARD_CASE_MIN_CANDIDATES} candidates with it"
            )
    return tuple(problems)


def _constraint_key(q: EvalQuery) -> tuple[object, ...]:
    c = q.constraints
    return (
        c.topic,
        frozenset(c.diets),
        frozenset(c.exclude_ingredients),
        frozenset(c.require_ingredients),
    )


def check_splits_disjoint(queries: Iterable[EvalQuery]) -> tuple[str, ...]:
    """No query text and no constraint set is shared between the dev and test splits."""
    live = _live(queries)
    problems: list[str] = []
    for kind, key in (("text", lambda q: q.text.strip().lower()), ("constraint set", _constraint_key)):
        seen: dict[object, str] = {}
        for q in live:
            marker = key(q)
            earlier = seen.get(marker)
            if earlier is not None and earlier != q.split:
                problems.append(f"{kind} shared between the dev and test splits: {q.query_id}")
            seen.setdefault(marker, q.split)
    return tuple(problems)
