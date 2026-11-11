"""Which (recipe, question) pairs the judges must answer for a set of query pools.

For each pool row the plan asks the query's constraint questions (`diet:<diet>`, `contains:<entry>` for
required entries, `contains_derived:<entry>` for excluded ones, never a negative question, FR-025) and,
for `feasible` queries, one topic question carrying only the query's `search_text` (FR-023). Names
outside the dictionary are soft signals and are not asked. Entries come from the dictionary and need a
description in the annotation guide.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from psycopg import Connection

from recipes_rag.dictionary import Dictionary, Diet, resolve_name
from recipes_rag.eval.guide import Guide, build_questions
from recipes_rag.eval.judges.base import Question
from recipes_rag.eval.judges.runner import LlmTask
from recipes_rag.eval.queries.model import EvalQuery

# the topic judge grades the unfiltered pool and the rejected sample, never the empty-query control set
TOPIC_SOURCES = frozenset({"pool_unfiltered", "rejected"})

POOL_SQL = """
    SELECT r.query_id, r.source, r.recipe_id
    FROM eval.reference r JOIN eval.queries q USING (query_id)
    WHERE q.split = ANY(%(splits)s) AND r.source = ANY(%(sources)s)
      AND (r.best_rank IS NULL OR r.best_rank <= %(depth)s)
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
    conn: Connection, *, splits: Sequence[str], sources: Sequence[str], depth: int
) -> list[PoolRow]:
    rows = conn.execute(
        POOL_SQL, {"splits": list(splits), "sources": list(sources), "depth": depth}
    ).fetchall()
    return [PoolRow(r[0], r[1], r[2]) for r in rows]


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
