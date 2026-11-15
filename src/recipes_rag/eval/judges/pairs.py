"""Which (recipe, question) pairs the judges must answer for a set of query pools.

For each pool row the plan asks the query's constraint questions (`diet:<diet>`, `contains:<entry>` for
required entries, `contains_derived:<entry>` for excluded ones, never a negative question, FR-025) and,
for `feasible` queries, one topic question carrying only the query's `search_text` (FR-023). Names
outside the dictionary are soft signals and are not asked. Entries come from the dictionary and need a
description in the annotation guide.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from psycopg import Connection

from recipes_rag.dictionary import Dictionary, Diet, resolve_name
from recipes_rag.eval.guide import Guide, build_questions
from recipes_rag.eval.judges.base import Judgment, Question
from recipes_rag.eval.judges.runner import LlmTask
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.states import State, Thresholds, constraint_state, recipe_state

# the topic judge grades the unfiltered pool, the rejected sample and what the variants returned
# (DP-024), never the empty-query control set
TOPIC_SOURCES = frozenset({"pool_unfiltered", "rejected", "results"})
RESULTS_SOURCE = "results"

RESULT_ROWS_SQL = """
    SELECT r.query_id, ids.recipe_id
    FROM eval.results r
    CROSS JOIN LATERAL unnest(r.recipe_ids) WITH ORDINALITY AS ids(recipe_id, position)
    WHERE r.run_id = ANY(%(run_ids)s)
    ORDER BY r.query_id, r.run_id, r.variant, ids.position
"""

POOL_SQL = """
    SELECT r.query_id, r.source, r.recipe_id
    FROM eval.reference r JOIN eval.queries q USING (query_id)
    WHERE q.split = ANY(%(splits)s) AND r.source = ANY(%(sources)s)
      AND (r.best_rank IS NULL OR r.best_rank <= %(depth)s)
      AND (%(queries)s::text[] IS NULL OR r.query_id = ANY(%(queries)s))
    ORDER BY r.query_id, r.source, r.rank
"""


@dataclass(frozen=True)
class PoolRow:
    query_id: str
    source: str
    recipe_id: int


@dataclass(frozen=True)
class JudgingPlan:
    llm_tasks: list[LlmTask]
    recipe_questions: dict[int, list[Question]]  # the constraint questions of each recipe, for the Decider

    @property
    def recipe_ids(self) -> list[int]:
        return sorted({task.recipe_id for task in self.llm_tasks} | set(self.recipe_questions))


def read_pool(
    conn: Connection,
    *,
    splits: Sequence[str],
    sources: Sequence[str],
    depth: int,
    query_ids: Sequence[str] | None = None,
) -> list[PoolRow]:
    """Pool rows down to `depth`, optionally only for the named queries."""
    rows = conn.execute(
        POOL_SQL,
        {
            "splits": list(splits),
            "sources": list(sources),
            "depth": depth,
            "queries": list(query_ids) if query_ids else None,
        },
    ).fetchall()
    return [PoolRow(r[0], r[1], r[2]) for r in rows]


def read_result_rows(conn: Connection, run_ids: Sequence[str]) -> list[PoolRow]:
    """Every recipe the runs returned, once per (query, recipe), as rows of the `results` source."""
    rows = conn.execute(RESULT_ROWS_SQL, {"run_ids": list(run_ids)}).fetchall()
    seen: set[tuple[str, int]] = set()
    unique: list[PoolRow] = []
    for query_id, recipe_id in rows:
        if (query_id, recipe_id) not in seen:
            seen.add((query_id, recipe_id))
            unique.append(PoolRow(query_id, RESULTS_SOURCE, int(recipe_id)))
    return unique


def without_contradictions(
    rows: Sequence[PoolRow], queries: Sequence[EvalQuery]
) -> tuple[list[PoolRow], int]:
    """Drop the rows of `contradiction` queries; returns the rest and how many were dropped.

    No recipe can satisfy such a query, so only a refusal is correct and no metric reads a judgment of
    what it returned. Their ingredients also need not be in the annotation guide.
    """
    contradictory = {q.query_id for q in queries if q.kind == "contradiction"}
    kept = [r for r in rows if r.query_id not in contradictory]
    return kept, len(rows) - len(kept)


def _entries(names: Sequence[str], dictionary: Dictionary) -> list[str]:
    return sorted({e for e in (resolve_name(n, dictionary) for n in names) if e is not None})


def _constraint_questions(query: EvalQuery, dictionary: Dictionary, guide: Guide) -> list[Question]:
    constraints = query.constraints
    required = _entries(constraints.require_ingredients, dictionary)
    excluded = _entries(constraints.exclude_ingredients, dictionary)
    available = {q.question_id: q for q in build_questions(guide, None, entries=[*required, *excluded])}
    wanted = [
        *(f"diet:{diet.value}" for diet in sorted(constraints.diets, key=lambda d: d.value)),
        *(f"contains:{entry}" for entry in required),
        *(f"contains_derived:{entry}" for entry in excluded),
    ]
    return [available[question_id] for question_id in wanted]


def build_plan(
    queries: Sequence[EvalQuery],
    pool: Sequence[PoolRow],
    dictionary: Dictionary,
    guide: Guide,
    llm_diets: Collection[Diet] = (),
) -> JudgingPlan:
    """The pairs of both judges. The Decider answers every constraint question of every pooled recipe;
    the LLM judge gets the topic question and the diet questions of `llm_diets` (the diets on which the
    Decider failed validation, DP-013), nothing else."""
    llm_questions = {f"diet:{diet.value}" for diet in llm_diets}
    by_id = {q.query_id: q for q in queries}
    questions_of: dict[str, list[Question]] = {}
    tasks: dict[tuple[int, str], LlmTask] = {}
    per_recipe: dict[int, dict[str, Question]] = {}
    for row in pool:
        query = by_id.get(row.query_id)
        if query is None:
            continue
        if query.query_id not in questions_of:
            questions_of[query.query_id] = _constraint_questions(query, dictionary, guide)
        for question in questions_of[query.query_id]:
            if question.question_id in llm_questions:
                tasks.setdefault(
                    (row.recipe_id, question.question_id),
                    LlmTask(
                        row.recipe_id,
                        question.question_id,
                        query.query_id,
                        "constraint",
                        question=question.text,
                    ),
                )
            per_recipe.setdefault(row.recipe_id, {}).setdefault(question.question_id, question)
        if query.kind == "feasible" and row.source in TOPIC_SOURCES:
            topic_id = f"topic:{query.query_id}"
            tasks.setdefault(
                (row.recipe_id, topic_id),
                LlmTask(
                    row.recipe_id,
                    topic_id,
                    query.query_id,
                    "topic",
                    search_text=query.constraints.search_text,
                ),
            )
    return JudgingPlan(
        llm_tasks=list(tasks.values()),
        recipe_questions={rid: list(qs.values()) for rid, qs in per_recipe.items()},
    )


def constraint_question_ids(query: EvalQuery, dictionary: Dictionary, guide: Guide) -> list[str]:
    """The ids of the constraint questions of a query (diets, required and excluded entries)."""
    return [q.question_id for q in _constraint_questions(query, dictionary, guide)]


def judgment_state(
    recipe_id: int,
    question_id: str,
    *,
    confidences: Mapping[tuple[int, str], float],
    thresholds: Thresholds,
    decider_version: str,
    llm_diets: Collection[Diet] = (),
    llm_answers: Mapping[tuple[int, str], str] | None = None,
) -> State:
    """State of one constraint question for one recipe; no judgment means `unknown`.

    Diets in `llm_diets` use the LLM's answer, every other question the Decider's confidence.
    """
    by_llm = question_id.startswith("diet:") and Diet(question_id.split(":", 1)[1]) in set(llm_diets)
    negate = question_id.startswith("contains_derived:")
    judgment: Judgment | None
    if by_llm:
        answer = (llm_answers or {}).get((recipe_id, question_id))
        judgment = Judgment(recipe_id, question_id, "llm", "", "", answer, None) if answer else None
    else:
        p = confidences.get((recipe_id, question_id))
        judgment = (
            Judgment(recipe_id, question_id, "decider", decider_version, "", "yes" if p >= 0.5 else "no", p)
            if p is not None
            else None
        )
    return constraint_state(judgment, thresholds, negate=negate)


def drop_violators(
    tasks: Sequence[LlmTask],
    queries: Mapping[str, EvalQuery],
    dictionary: Dictionary,
    guide: Guide,
    *,
    confidences: Mapping[tuple[int, str], float],
    thresholds: Thresholds,
    decider_version: str,
    llm_diets: Collection[Diet] = (),
    llm_answers: Mapping[tuple[int, str], str] | None = None,
) -> tuple[list[LlmTask], int]:
    """Topic tasks only for recipes that do not already violate their query (DP-019).

    Supply D and the metrics count a recipe only when it satisfies the query's constraints, so grading the
    topic of a violator is wasted work. A missing judgment makes the state `unknown` and the task stays, so
    the filter never drops a recipe it cannot show to violate. Diets in `llm_diets` use the LLM's answers
    (`llm_answers`), the others the Decider's confidences. Other tasks pass through.
    """
    constraint_cache: dict[str, list[str]] = {}
    kept: list[LlmTask] = []
    dropped = 0
    for task in tasks:
        if task.kind != "topic":
            kept.append(task)
            continue
        if task.query_id not in constraint_cache:
            constraint_cache[task.query_id] = constraint_question_ids(
                queries[task.query_id], dictionary, guide
            )
        states: list[State] = [
            judgment_state(
                task.recipe_id,
                question_id,
                confidences=confidences,
                thresholds=thresholds,
                decider_version=decider_version,
                llm_diets=llm_diets,
                llm_answers=llm_answers,
            )
            for question_id in constraint_cache[task.query_id]
        ]
        if recipe_state(states) == "violates":
            dropped += 1
        else:
            kept.append(task)
    return kept, dropped
