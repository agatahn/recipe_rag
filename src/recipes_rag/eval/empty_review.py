"""The empty-query review: the recipes the author reads before an `empty` query is frozen (FR-038).

For each `empty` query the queue lists every control-set recipe the judges consider satisfying and the
`TOP_UNKNOWN` most likely satisfying `unknown` ones. The author answers `match = true|false` per recipe;
one true match moves the query out of `empty`. Emptiness is confirmed for the control set only, never for
the whole corpus. Judge-side module: it never reads `eval.ground_truth` (FR-007).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from recipes_rag.dictionary import Dictionary
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.guide import Guide
from recipes_rag.eval.judges.base import RecipeText
from recipes_rag.eval.judges.pairs import constraint_question_ids, judgment_state
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.sheets import SheetItem, export_sheet, import_sheet
from recipes_rag.eval.states import State, recipe_state
from recipes_rag.eval.supply import SupplyInputs

TOP_UNKNOWN = 10
ITEM_ID = "e-{:03d}"
LLM_PROBABILITY = {"yes": 1.0, "cannot_tell": 0.5, "no": 0.0}


@dataclass(frozen=True)
class ReviewQueue:
    query_id: str
    satisfying: tuple[int, ...]
    unknown: tuple[int, ...]
    unknown_not_reviewed: int

    @property
    def reviewed(self) -> tuple[int, ...]:
        return tuple(sorted({*self.satisfying, *self.unknown}))


@dataclass(frozen=True)
class ReviewReport:
    reviewed: Mapping[str, int] = field(default_factory=dict)
    matches: Mapping[str, int] = field(default_factory=dict)


def _probability(question_id: str, recipe_id: int, inputs: SupplyInputs) -> float:
    """P(a recipe satisfies one constraint): the LLM's answer, or the Decider's p (1 - p for exclusions)."""
    key = (recipe_id, question_id)
    answer = inputs.llm_answers.get(key)
    if answer is not None:
        return LLM_PROBABILITY.get(answer, 0.5)
    p = inputs.confidences.get(key)
    if p is None:
        return 0.5
    return 1.0 - p if question_id.startswith("contains_derived:") else p


def satisfy_probability(
    query: EvalQuery, recipe_id: int, inputs: SupplyInputs, dictionary: Dictionary, guide: Guide
) -> float:
    """Product over the query's constraints of the probability that the recipe satisfies each."""
    return math.prod(
        _probability(question_id, recipe_id, inputs)
        for question_id in constraint_question_ids(query, dictionary, guide)
    )


def build_queue(
    query: EvalQuery,
    inputs: SupplyInputs,
    dictionary: Dictionary,
    guide: Guide,
    *,
    top_unknown: int = TOP_UNKNOWN,
) -> ReviewQueue:
    question_ids = constraint_question_ids(query, dictionary, guide)
    satisfying: list[int] = []
    unknown: list[int] = []
    for recipe_id in inputs.pool.get(query.query_id, ()):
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
        state = recipe_state(states)
        if state == "satisfies":
            satisfying.append(recipe_id)
        elif state == "unknown":
            unknown.append(recipe_id)
    ranked = sorted(unknown, key=lambda r: (-satisfy_probability(query, r, inputs, dictionary, guide), r))
    return ReviewQueue(
        query.query_id,
        satisfying=tuple(sorted(satisfying)),
        unknown=tuple(ranked[:top_unknown]),
        unknown_not_reviewed=max(len(ranked) - top_unknown, 0),
    )


# --- the sheet ------------------------------------------------------------------------------------------


def export_review(
    path: Path,
    queries: Sequence[EvalQuery],
    queues: Sequence[ReviewQueue],
    recipes: Mapping[int, RecipeText],
    *,
    seed: int,
    created_at: str | None = None,
) -> None:
    """One item per (query, recipe) to read: the query's constraints and the recipe's full text."""
    by_id = {q.query_id: q for q in queries}
    items: list[SheetItem] = []
    for queue in queues:
        query = by_id[queue.query_id]
        c = query.constraints
        for recipe_id in queue.reviewed:
            recipe = recipes[recipe_id]
            items.append(
                SheetItem(
                    ITEM_ID.format(len(items) + 1),
                    {
                        "query_id": query.query_id,
                        "query_text": query.text,
                        "diets": [d.value for d in c.diets],
                        "exclude_ingredients": list(c.exclude_ingredients),
                        "require_ingredients": list(c.require_ingredients),
                        "recipe_id": recipe_id,
                        "title": recipe.title,
                        "ingredients": list(recipe.ingredients),
                        "directions": list(recipe.directions),
                    },
                    {"match": ""},
                )
            )
    export_sheet(path, "empty_review", seed, items, created_at=created_at)


def _sheet_ids(path: Path) -> set[str]:
    import tomllib

    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise EvalInputError(f"cannot read sheet {path}: {exc}") from exc
    return {str(item.get("id", "")) for item in data.get("item", [])}


def import_review(path: Path) -> dict[str, dict[int, bool]]:
    """`{query_id: {recipe_id: match}}`.

    Every item must be answered, except the rest of a query's list once it has one true match: that query
    leaves `empty` anyway, so its unanswered items are skipped.
    """
    items = import_sheet(path, "empty_review", known_ids=_sheet_ids(path), allowed={"match": {True, False}})
    outcomes: dict[str, dict[int, bool]] = {}
    unanswered: dict[str, str] = {}
    for item in items:
        query_id = str(item.readonly["query_id"])
        match = item.editable.get("match")
        if isinstance(match, bool):
            outcomes.setdefault(query_id, {})[int(item.readonly["recipe_id"])] = match
        else:
            unanswered.setdefault(query_id, item.item_id)
    for query_id, item_id in sorted(unanswered.items()):
        if not any(outcomes.get(query_id, {}).values()):
            raise EvalInputError(
                f"{item_id}: match is not answered (true or false); {query_id} has no true match yet"
            )
    return outcomes


def apply_review(
    queries: Sequence[EvalQuery], outcomes: Mapping[str, Mapping[int, bool]]
) -> tuple[list[EvalQuery], ReviewReport]:
    """Queries with one true match become `replaced`; the rest are unchanged. Returns the changed ones."""
    by_id = {q.query_id: q for q in queries}
    changed: list[EvalQuery] = []
    reviewed: dict[str, int] = {}
    matches: dict[str, int] = {}
    for query_id, answers in sorted(outcomes.items()):
        query = by_id.get(query_id)
        if query is None or query.kind != "empty":
            raise EvalInputError(f"{query_id}: no such empty query")
        if query.status == "frozen":
            raise EvalInputError(f"{query_id} is frozen and cannot be moved out of empty")
        reviewed[query_id] = len(answers)
        matches[query_id] = sum(answers.values())
        if matches[query_id]:
            changed.append(query.model_copy(update={"status": "replaced"}))
    return changed, ReviewReport(reviewed, matches)
