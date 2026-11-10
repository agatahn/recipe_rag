"""Hard-case support: how many candidates of a query carry a known tagging difficulty (FR-014).

Candidates are the recipes whose system tags satisfy the query's hard constraints; the hard case itself
is read from the tags (`almond milk`, `soy sauce`), the raw ingredient lines (`butter or margarine`) or
the directions notes of DP-010 (`soy sauce` only in the directions).
"""

from __future__ import annotations

from pathlib import Path

from psycopg import Connection, sql

from recipes_rag.dictionary import Dictionary, resolve_name
from recipes_rag.dictionary.sample_io import read_sample_columns
from recipes_rag.eval.queries.model import EvalQuery

BUTTER_OR_MARGARINE = r"\m(butter|margarine)\s*(or|/)\s*(butter|margarine)\M"
NOTES_COLUMNS = ("recipe_id", "diet", "line")

CASE_PREDICATES: dict[str, sql.SQL | sql.Composed] = {
    "almond milk": sql.SQL("ingredient_terms @> ARRAY['almond milk']"),
    "soy sauce": sql.SQL("ingredient_terms @> ARRAY['soy sauce']"),
    "butter or margarine": sql.SQL(
        "EXISTS (SELECT 1 FROM unnest(ingredients) AS line WHERE line ~* {pattern})"
    ).format(pattern=sql.Literal(BUTTER_OR_MARGARINE)),
    "soy sauce in directions": sql.SQL(
        "id = ANY(%(note_ids)s) AND NOT ingredient_terms @> ARRAY['soy sauce']"
    ),
}


def _note_ids(notes_path: Path) -> list[int]:
    """Recipes whose directions mention soy sauce for the gluten-free diet (DP-010 notes)."""
    notes = read_sample_columns(notes_path, NOTES_COLUMNS, what="direction notes")
    mask = (notes["diet"] == "gluten_free") & notes["line"].str.lower().str.contains("soy sauce")
    return sorted({int(i) for i in notes.loc[mask, "recipe_id"]})


class HardCaseSupport:
    """Callable `(query, case) -> number of candidates with the case`, by SQL over the system tags."""

    def __init__(self, conn: Connection, dictionary: Dictionary, notes_path: Path) -> None:
        self._conn = conn
        self._dictionary = dictionary
        self._notes_path = notes_path
        self._note_ids: list[int] | None = None

    def __call__(self, query: EvalQuery, case: str) -> int:
        c = query.constraints

        def resolve(names: list[str]) -> list[str]:
            return sorted({e for e in (resolve_name(n, self._dictionary) for n in names) if e})

        if self._note_ids is None:
            self._note_ids = _note_ids(self._notes_path)
        statement = sql.SQL(
            "SELECT count(*) FROM recipes WHERE diets @> %(diets)s::text[]"
            " AND ingredient_terms @> %(required)s::text[] AND NOT (all_terms && %(excluded)s::text[])"
            " AND {case}"
        ).format(case=CASE_PREDICATES[case])
        row = self._conn.execute(
            statement,
            {
                "diets": sorted(d.value for d in c.diets),
                "required": resolve(c.require_ingredients),
                "excluded": resolve(c.exclude_ingredients),
                "note_ids": self._note_ids,
            },
        ).fetchone()
        return int(row[0]) if row else 0
