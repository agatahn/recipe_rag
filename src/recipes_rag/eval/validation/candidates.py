"""Candidates for the stage-1 sample, read from the database (FR-032).

Dev-pool recipes are the candidates; recipes outside every pool are the fallback for a diet the dev pools
cannot supply. A recipe is expected to violate a diet when the system tags or the ground truth say so.
A recipe with no recognised ingredient has no tags at all, which is "nothing checked" and not a violation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from psycopg import Connection, sql

from recipes_rag.dictionary import Diet
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.dictionary.sample_io import read_sample_columns
from recipes_rag.eval.judges.pairs import PoolRow, read_pool
from recipes_rag.eval.queries.hard_cases import CASE_PREDICATES
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.store import GroundTruthDiets
from recipes_rag.eval.validation.sampling import HARD_CASES, Candidate

POOL_SOURCES = ("pool_unfiltered", "rejected", "empty_check")
BIG_DEPTH = 1_000_000


def expected_violations(tags: RecipeTags | None, truth: GroundTruthDiets | None) -> frozenset[Diet]:
    """Diets the system tags or the ground truth say the recipe violates."""
    violated: set[Diet] = set()
    for diet in Diet:
        by_tags = tags is not None and bool(tags.ingredient_terms) and diet not in tags.diets
        by_truth = truth is not None and diet not in truth.diets and diet not in truth.unknown
        if by_tags or by_truth:
            violated.add(diet)
    return frozenset(violated)


def drawing_queries(pool: Sequence[PoolRow], queries: Mapping[str, EvalQuery]) -> dict[int, str]:
    """The query a pooled recipe is labelled with: a feasible one when possible (it has a topic), else the
    first by id."""
    by_recipe: dict[int, list[str]] = {}
    for row in pool:
        by_recipe.setdefault(row.recipe_id, []).append(row.query_id)
    chosen: dict[int, str] = {}
    for recipe_id, ids in by_recipe.items():
        ordered = sorted(set(ids))
        feasible = [q for q in ordered if queries[q].kind == "feasible"]
        chosen[recipe_id] = (feasible or ordered)[0]
    return chosen


def hard_case_ids(conn: Connection, recipe_ids: Sequence[int]) -> dict[int, frozenset[str]]:
    """Which of the hard cases (tagged or in the raw lines) each recipe carries."""
    found: dict[int, set[str]] = {}
    for case in HARD_CASES:
        statement = sql.SQL("SELECT id FROM recipes WHERE id = ANY(%(ids)s) AND {case}").format(
            case=CASE_PREDICATES[case]
        )
        for row in conn.execute(statement, {"ids": list(recipe_ids)}).fetchall():
            found.setdefault(row[0], set()).add(case)
    return {recipe_id: frozenset(cases) for recipe_id, cases in found.items()}


def directions_mention_ids(notes_path: Path) -> frozenset[int]:
    """Recipes with a DP-010 directions mention (a diet-violating ingredient named only in the directions)."""
    notes = read_sample_columns(notes_path, ("recipe_id",), what="direction notes")
    return frozenset(int(i) for i in notes["recipe_id"])


def build_candidates(
    conn: Connection,
    queries: Sequence[EvalQuery],
    tags: Mapping[int, RecipeTags],
    truth: Mapping[int, GroundTruthDiets],
    notes_path: Path,
) -> tuple[list[Candidate], list[Candidate]]:
    """(dev candidates, fallback candidates)."""
    by_id = {q.query_id: q for q in queries}
    dev_rows = read_pool(conn, splits=["dev"], sources=POOL_SOURCES, depth=BIG_DEPTH)
    test_rows = read_pool(conn, splits=["test"], sources=POOL_SOURCES, depth=BIG_DEPTH)
    dev_query = drawing_queries(dev_rows, by_id)
    pooled = set(dev_query) | {row.recipe_id for row in test_rows}
    hard = hard_case_ids(conn, sorted(dev_query))
    mentions = directions_mention_ids(notes_path)
    dev = [
        Candidate(
            recipe_id,
            query_id,
            hard.get(recipe_id, frozenset()),
            recipe_id in mentions,
            expected_violations(tags.get(recipe_id), truth.get(recipe_id)),
        )
        for recipe_id, query_id in sorted(dev_query.items())
    ]
    dev_queries = sorted(q.query_id for q in queries if q.split == "dev" and q.kind == "feasible")
    fallback = [
        Candidate(
            recipe_id,
            dev_queries[recipe_id % len(dev_queries)],
            frozenset(),
            False,
            expected_violations(tags.get(recipe_id), truth.get(recipe_id)),
        )
        for recipe_id in sorted(set(tags) - pooled)
        if dev_queries and expected_violations(tags.get(recipe_id), truth.get(recipe_id))
    ]
    return dev, fallback
