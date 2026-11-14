"""Evaluation-side storage: raw parameterized SQL over the `eval` schema (never used by system code)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import batched

from psycopg import Connection, sql
from psycopg.types.json import Jsonb

from recipes_rag.core.contradictions import Constraints
from recipes_rag.dictionary import Dictionary, Diet, resolve_name
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.fingerprints import canonical_json
from recipes_rag.eval.ground_truth import GroundTruthRecord
from recipes_rag.eval.judges.base import RecipeText
from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints

WRITE_BATCH = 5000
MISMATCH_SHOWN = 10

UPSERT_GROUND_TRUTH = sql.SQL(
    """
    INSERT INTO eval.ground_truth
        (recipe_id, ner, ingredient_terms, all_terms, diets, diets_unknown, terms_unknown, unaligned_names)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (recipe_id) DO UPDATE SET
        ner = EXCLUDED.ner,
        ingredient_terms = EXCLUDED.ingredient_terms,
        all_terms = EXCLUDED.all_terms,
        diets = EXCLUDED.diets,
        diets_unknown = EXCLUDED.diets_unknown,
        terms_unknown = EXCLUDED.terms_unknown,
        unaligned_names = EXCLUDED.unaligned_names
    """
)

COUNT_CANDIDATES = sql.SQL(
    """
    SELECT count(*) FROM eval.ground_truth
    WHERE diets @> %(diets)s::text[]
      AND ingredient_terms @> %(required)s::text[]
      AND NOT (terms_unknown && %(required)s::text[])
      AND NOT (all_terms && %(excluded)s::text[])
    """
)

COUNT_POSSIBLE = sql.SQL(
    """
    SELECT count(*) FROM eval.ground_truth
    WHERE (diets || diets_unknown) @> %(diets)s::text[]
      AND ingredient_terms @> %(required)s::text[]
      AND NOT EXISTS (
          SELECT 1 FROM unnest(%(excluded)s::text[]) AS e
          WHERE e = ANY(all_terms) AND NOT e = ANY(terms_unknown)
      )
    """
)

UNKNOWN_IDS = sql.SQL(
    """
    SELECT recipe_id FROM eval.ground_truth
    WHERE (diets || diets_unknown) @> %(diets)s::text[]
      AND ingredient_terms @> %(required)s::text[]
      AND NOT EXISTS (
          SELECT 1 FROM unnest(%(excluded)s::text[]) AS e
          WHERE e = ANY(all_terms) AND NOT e = ANY(terms_unknown)
      )
      AND NOT (
          diets @> %(diets)s::text[]
          AND NOT (terms_unknown && %(required)s::text[])
          AND NOT (all_terms && %(excluded)s::text[])
      )
    ORDER BY recipe_id
    """
)

UPSERT_QUERY = sql.SQL(
    """
    INSERT INTO eval.queries (query_id, text, kind, split, topic_kind, constraints, candidate_count,
                              template_id, status, supply_d, replaces)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (query_id) DO UPDATE SET
        text = EXCLUDED.text, kind = EXCLUDED.kind, split = EXCLUDED.split,
        topic_kind = EXCLUDED.topic_kind, constraints = EXCLUDED.constraints,
        candidate_count = EXCLUDED.candidate_count, template_id = EXCLUDED.template_id,
        status = EXCLUDED.status, supply_d = EXCLUDED.supply_d, replaces = EXCLUDED.replaces
    """
)


def check_same_ids(conn: Connection, sample_ids: Iterable[int]) -> None:
    """The sample and `recipes` must hold exactly the same ids (FR-005)."""
    sample = set(sample_ids)
    stored = {row[0] for row in conn.execute("SELECT id FROM recipes").fetchall()}
    only_sample = sorted(sample - stored)[:MISMATCH_SHOWN]
    only_stored = sorted(stored - sample)[:MISMATCH_SHOWN]
    if only_sample or only_stored:
        raise EvalInputError(
            f"sample and recipes disagree on ids: missing from recipes {only_sample}; "
            f"missing from the sample {only_stored} (first {MISMATCH_SHOWN} shown)"
        )


def write_ground_truth(conn: Connection, records: Sequence[GroundTruthRecord]) -> int:
    """Upsert by `recipe_id`; the caller commits. Returns the number of records written."""
    rows = [
        (
            r.recipe_id,
            list(r.ner),
            sorted(r.ingredient_terms),
            sorted(r.all_terms),
            sorted(d.value for d in r.diets),
            sorted(d.value for d in r.diets_unknown),
            sorted(r.terms_unknown),
            r.unaligned_names,
        )
        for r in records
    ]
    with conn.cursor() as cur:
        for chunk in batched(rows, WRITE_BATCH):
            cur.executemany(UPSERT_GROUND_TRUTH, chunk)
    return len(rows)


def read_system_tags(conn: Connection) -> dict[int, RecipeTags]:
    rows = conn.execute("SELECT id, ingredient_terms, all_terms, diets FROM recipes").fetchall()
    return {
        row[0]: RecipeTags(row[0], frozenset(row[1]), frozenset(row[2]), frozenset(Diet(d) for d in row[3]))
        for row in rows
    }


@dataclass(frozen=True)
class GroundTruthDiets:
    """The diets the ground truth decides: `diets` hold, `unknown` are undecidable."""

    diets: frozenset[Diet]
    unknown: frozenset[Diet]


def read_ground_truth_diets(conn: Connection) -> dict[int, GroundTruthDiets]:
    rows = conn.execute("SELECT recipe_id, diets, diets_unknown FROM eval.ground_truth").fetchall()
    return {
        r[0]: GroundTruthDiets(frozenset(Diet(d) for d in r[1]), frozenset(Diet(d) for d in r[2]))
        for r in rows
    }


def count_candidates(conn: Connection, constraints: Constraints, dictionary: Dictionary) -> int:
    """Recipes whose `gt_state` is `satisfies` for the hard constraints (the topic is ignored)."""
    row = conn.execute(COUNT_CANDIDATES, _constraint_params(constraints, dictionary)).fetchone()
    return int(row[0]) if row else 0


def _resolved_names(names: frozenset[str], dictionary: Dictionary) -> list[str]:
    return sorted({e for e in (resolve_name(n, dictionary) for n in names) if e is not None})


def _constraint_params(constraints: Constraints, dictionary: Dictionary) -> dict[str, list[str]]:
    return {
        "diets": sorted(d.value for d in constraints.diets),
        "required": _resolved_names(constraints.require, dictionary),
        "excluded": _resolved_names(constraints.exclude, dictionary),
    }


def count_possible(conn: Connection, constraints: Constraints, dictionary: Dictionary) -> int:
    """Recipes whose `gt_state` is `satisfies` or `unknown` (the emptiness pre-check)."""
    row = conn.execute(COUNT_POSSIBLE, _constraint_params(constraints, dictionary)).fetchone()
    return int(row[0]) if row else 0


def unknown_recipe_ids(conn: Connection, constraints: Constraints, dictionary: Dictionary) -> list[int]:
    """Recipes whose `gt_state` is `unknown`: possible, but not certain, because of an undecidable diet or a
    contested term. They complete the `empty_check` control set."""
    rows = conn.execute(UNKNOWN_IDS, _constraint_params(constraints, dictionary)).fetchall()
    return [row[0] for row in rows]


def term_counts(conn: Connection) -> dict[str, int]:
    rows = conn.execute(
        "SELECT term, count(*) FROM eval.ground_truth, unnest(ingredient_terms) AS term GROUP BY term"
    ).fetchall()
    return {row[0]: int(row[1]) for row in rows}


def ground_truth_fingerprint(conn: Connection) -> str:
    """SHA-256 over the canonical JSON of every ground-truth row, sorted by recipe id."""
    digest = hashlib.sha256()
    with conn.cursor(name="gt_fingerprint") as cur:
        cur.execute(
            "SELECT recipe_id, ner, ingredient_terms, all_terms, diets, diets_unknown, terms_unknown,"
            " unaligned_names FROM eval.ground_truth ORDER BY recipe_id"
        )
        for row in cur:
            digest.update(canonical_json(list(row)))
    return f"sha256:{digest.hexdigest()}"


def write_queries(conn: Connection, queries: Sequence[EvalQuery]) -> int:
    """Upsert by `query_id`; the caller commits."""
    with conn.cursor() as cur:
        for q in sorted(queries, key=lambda q: q.query_id):
            cur.execute(
                UPSERT_QUERY,
                (
                    q.query_id,
                    q.text,
                    q.kind,
                    q.split,
                    q.topic_kind,
                    Jsonb(q.constraints.model_dump(mode="json")),
                    q.candidate_count,
                    q.template_id,
                    q.status,
                    q.supply_d,
                    q.replaces,
                ),
            )
    return len(queries)


def write_empty_review(conn: Connection, outcomes: Mapping[str, Mapping[int, bool]], *, sheet: str) -> int:
    """Store the empty-review answer of each (query, recipe); a later answer replaces an earlier one."""
    rows = [
        (q, r, match, sheet)
        for q, answers in sorted(outcomes.items())
        for r, match in sorted(answers.items())
    ]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO eval.empty_review (query_id, recipe_id, match, sheet) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (query_id, recipe_id) DO UPDATE SET match = EXCLUDED.match, sheet = EXCLUDED.sheet,"
            " created_at = now()",
            rows,
        )
    return len(rows)


def read_queries(conn: Connection) -> list[EvalQuery]:
    rows = conn.execute(
        "SELECT query_id, text, kind, split, topic_kind, constraints, candidate_count, template_id, status,"
        " supply_d, replaces FROM eval.queries ORDER BY query_id"
    ).fetchall()
    return [
        EvalQuery(
            query_id=r[0],
            text=r[1],
            kind=r[2],
            split=r[3],
            topic_kind=r[4],
            constraints=QueryConstraints.model_validate(r[5]),
            candidate_count=r[6],
            template_id=r[7],
            status=r[8],
            supply_d=r[9],
            replaces=r[10],
        )
        for r in rows
    ]


def fetch_recipe_texts(conn: Connection, ids: Sequence[int]) -> dict[int, RecipeText]:
    """Title, ingredient lines and directions from `recipes` only: what a judge may read (FR-023)."""
    if not ids:
        return {}
    rows = conn.execute(
        "SELECT id, title, ingredients, directions FROM recipes WHERE id = ANY(%s)", (list(ids),)
    ).fetchall()
    return {r[0]: RecipeText(r[0], r[1], tuple(r[2]), tuple(r[3])) for r in rows}


class PostgresGroundTruthIndex:
    """Candidate counts by SQL over `eval.ground_truth` (GIN-indexed arrays)."""

    def __init__(self, conn: Connection, dictionary: Dictionary) -> None:
        self._conn = conn
        self._dictionary = dictionary
        self._term_counts: Mapping[str, int] | None = None

    def satisfying(self, constraints: Constraints) -> int:
        return count_candidates(self._conn, constraints, self._dictionary)

    def possible(self, constraints: Constraints) -> int:
        return count_possible(self._conn, constraints, self._dictionary)

    def term_counts(self) -> Mapping[str, int]:
        if self._term_counts is None:
            self._term_counts = term_counts(self._conn)
        return self._term_counts


class PostgresEvalStore:
    """The ground-truth store protocol over one open connection."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def check_same_ids(self, sample_ids: Iterable[int]) -> None:
        check_same_ids(self._conn, sample_ids)

    def write_ground_truth(self, records: Sequence[GroundTruthRecord]) -> int:
        return write_ground_truth(self._conn, records)

    def read_system_tags(self) -> dict[int, RecipeTags]:
        return read_system_tags(self._conn)

    def read_queries(self) -> list[EvalQuery]:
        return read_queries(self._conn)

    def write_queries(self, queries: Sequence[EvalQuery]) -> int:
        return write_queries(self._conn, queries)
