"""Evaluation schema and storage against real PostgreSQL + pgvector (Docker); deselected by default."""

from __future__ import annotations

import psycopg
import pytest
from psycopg.types.json import Jsonb

from recipes_rag.core.contradictions import Constraints
from recipes_rag.db import apply_schema
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import store
from recipes_rag.eval.ground_truth import GroundTruthRecord, build_record, gt_state

pytestmark = pytest.mark.integration

EVAL_TABLES = (
    "eval.ground_truth",
    "eval.queries",
    "eval.reference",
    "eval.judgments",
    "eval.judgment_failures",
    "eval.labels",
    "eval.results",
)


def insert_query(
    conn: psycopg.Connection,
    query_id: str = "dev-feasible-01",
    *,
    kind: str = "feasible",
    topic_kind: str | None = "concrete",
    candidate_count: int | None = 60,
    status: str = "active",
    split: str = "dev",
) -> None:
    conn.execute(
        "INSERT INTO eval.queries (query_id, text, kind, split, topic_kind, constraints, candidate_count,"
        " template_id, status) VALUES (%s, 'q', %s, %s, %s, %s, %s, 't', %s)",
        (query_id, kind, split, topic_kind, Jsonb({}), candidate_count, status),
    )


@pytest.fixture
def eval_conn(pg_conn: psycopg.Connection) -> psycopg.Connection:
    for table in reversed(EVAL_TABLES):
        pg_conn.execute(f"TRUNCATE {table} CASCADE")
    pg_conn.execute("TRUNCATE llm_calls")
    pg_conn.commit()
    return pg_conn


def _columns(conn: psycopg.Connection, table: str) -> list[tuple[str, str]]:
    rows = conn.execute(
        "SELECT column_name, data_type FROM information_schema.columns"
        " WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position",
        (table,),
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


def test_apply_schema_twice_keeps_rows_and_recipes_columns(eval_conn: psycopg.Connection) -> None:
    before = _columns(eval_conn, "recipes")
    insert_query(eval_conn)
    eval_conn.execute(
        "INSERT INTO eval.ground_truth (recipe_id, ner, ingredient_terms, all_terms, diets, diets_unknown,"
        " terms_unknown) VALUES (1, '{}', '{}', '{}', '{vegan}', '{}', '{}')"
    )
    eval_conn.execute(
        "INSERT INTO llm_calls (run_id, query_id, variant, step, model, backend)"
        " VALUES ('r', 'q', 'judge:llm', 'judge_topic', 'm', 'claude_code')"
    )
    eval_conn.commit()
    apply_schema(eval_conn)
    apply_schema(eval_conn)
    for table in ("eval.queries", "eval.ground_truth", "llm_calls"):
        count = eval_conn.execute(f"SELECT count(*) FROM {table}").fetchone()
        assert count is not None
        assert count[0] == 1, table
    assert _columns(eval_conn, "recipes") == before


def test_ground_truth_rejects_overlapping_diets(eval_conn: psycopg.Connection) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        eval_conn.execute(
            "INSERT INTO eval.ground_truth (recipe_id, ner, ingredient_terms, all_terms, diets,"
            " diets_unknown, terms_unknown) VALUES (1, '{}', '{}', '{}', '{vegan}', '{vegan}', '{}')"
        )


@pytest.mark.parametrize(
    ("kwargs"),
    [
        {"kind": "feasible", "topic_kind": None},
        {"kind": "empty", "topic_kind": "concrete"},
        {"kind": "contradiction", "topic_kind": None, "candidate_count": 5},
        {"kind": "empty", "topic_kind": None, "candidate_count": None},
        {"kind": "feasible", "status": "deleted"},
        {"kind": "bogus", "topic_kind": None},
    ],
)
def test_queries_reject_invalid_rows(eval_conn: psycopg.Connection, kwargs: dict) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        insert_query(eval_conn, **kwargs)


def test_queries_accept_valid_kinds(eval_conn: psycopg.Connection) -> None:
    insert_query(eval_conn, "dev-feasible-01")
    insert_query(eval_conn, "dev-empty-01", kind="empty", topic_kind=None, candidate_count=0)
    insert_query(
        eval_conn, "dev-contradiction-01", kind="contradiction", topic_kind=None, candidate_count=None
    )


def test_failures_reject_unknown_reason(eval_conn: psycopg.Connection) -> None:
    sql = (
        "INSERT INTO eval.judgment_failures (recipe_id, question_id, judge, judge_version, run_id, reason)"
        " VALUES (1, 'diet:vegan', 'llm', 'v', 'r', %s)"
    )
    for reason in ("timeout", "throttled", "invalid_reply", "context_leak", "too_long"):
        eval_conn.execute(sql, (reason,))
    with pytest.raises(psycopg.errors.CheckViolation):
        eval_conn.execute(sql, ("exploded",))


def test_results_reject_too_many_ids_and_bad_status(eval_conn: psycopg.Connection) -> None:
    insert_query(eval_conn)
    sql = (
        "INSERT INTO eval.results (run_id, query_id, variant, status, recipe_ids, answer)"
        " VALUES ('r', 'dev-feasible-01', %s, %s, %s, 'a')"
    )
    eval_conn.execute(sql, ("v0", "ok", list(range(10))))
    with pytest.raises(psycopg.errors.CheckViolation):
        eval_conn.execute(sql, ("v1", "ok", list(range(11))))
    eval_conn.rollback()
    insert_query(eval_conn)
    with pytest.raises(psycopg.errors.CheckViolation):
        eval_conn.execute(sql, ("v2", "failed", []))


@pytest.mark.parametrize("probability", [0, 1.5, -0.1])
def test_labels_reject_bad_selection_probability(eval_conn: psycopg.Connection, probability: float) -> None:
    insert_query(eval_conn)
    with pytest.raises(psycopg.errors.CheckViolation):
        eval_conn.execute(
            "INSERT INTO eval.labels (recipe_id, question_id, answer, labeller, guide_version, stage,"
            " query_id, stratum, selection_probability, sheet)"
            " VALUES (1, 'diet:vegan', 'yes', 'a', 1, 'stage1', 'dev-feasible-01', 's', %s, 'sheet')",
            (probability,),
        )


def test_judgments_reject_unknown_judge(eval_conn: psycopg.Connection) -> None:
    sql = (
        "INSERT INTO eval.judgments (recipe_id, question_id, judge, judge_version, run_id, answer)"
        " VALUES (1, 'diet:vegan', %s, 'v', 'r', 'yes')"
    )
    eval_conn.execute(sql, ("decider",))
    eval_conn.execute(sql.replace("'v', 'r'", "'v2', 'r'"), ("llm",))
    with pytest.raises(psycopg.errors.CheckViolation):
        eval_conn.execute(sql, ("human",))


def test_llm_calls_reject_unknown_status(eval_conn: psycopg.Connection) -> None:
    sql = (
        "INSERT INTO llm_calls (run_id, query_id, variant, step, model, backend, status)"
        " VALUES ('r', 'q', 'v', 's', 'm', 'local', %s)"
    )
    eval_conn.execute(sql, ("ok",))
    eval_conn.execute(sql, ("error",))
    with pytest.raises(psycopg.errors.CheckViolation):
        eval_conn.execute(sql, ("maybe",))


# --- US1: ground truth storage ----------------------------------------------------------------------


GT_RECIPES = (
    (["butter", "flour"], ["1 cup butter", "2 cups flour"]),
    (["milk"], ["1 cup almond milk"]),
    (["rice", "tomato"], ["1 cup rice", "2 tomato"]),
    (["egg", "sugar"], ["2 eggs", "1 cup sugar"]),
    (["soy sauce", "rice"], ["1 tbsp soy sauce", "1 cup rice"]),
    ([], ["1 cup water"]),
    (["butter"], ["1 cup butter or olive oil"]),
)


def gt_records(dictionary: Dictionary, n: int = 20) -> list[GroundTruthRecord]:
    return [
        build_record(
            i + 1, GT_RECIPES[i % len(GT_RECIPES)][0], GT_RECIPES[i % len(GT_RECIPES)][1], dictionary
        )
        for i in range(n)
    ]


def insert_recipes(conn: psycopg.Connection, ids: range) -> None:
    for recipe_id in ids:
        conn.execute(
            "INSERT INTO recipes (id, title, ingredients, directions, text, ingredient_terms, all_terms,"
            " diets) VALUES (%s, 't', '{}', '{}', 'text', '{}', '{}', '{}')",
            (recipe_id,),
        )
    conn.commit()


def test_write_ground_truth_one_row_per_id_and_idempotent(
    eval_conn: psycopg.Connection, dictionary: Dictionary
) -> None:
    records = gt_records(dictionary)
    assert store.write_ground_truth(eval_conn, records) == 20
    eval_conn.commit()
    query = "SELECT * FROM eval.ground_truth ORDER BY recipe_id"
    first = eval_conn.execute(query).fetchall()
    assert len(first) == 20
    store.write_ground_truth(eval_conn, records)
    eval_conn.commit()
    assert eval_conn.execute(query).fetchall() == first


def test_check_same_ids_reports_first_mismatches(eval_conn: psycopg.Connection) -> None:
    insert_recipes(eval_conn, range(1, 21))
    store.check_same_ids(eval_conn, range(1, 21))
    with pytest.raises(EvalInputError, match=r"21.*22|22.*21"):
        store.check_same_ids(eval_conn, range(1, 23))
    with pytest.raises(EvalInputError, match="19"):
        store.check_same_ids(eval_conn, [i for i in range(1, 21) if i != 19])


QUERIES = (
    Constraints(diets=frozenset({Diet.VEGAN})),
    Constraints(require=frozenset({"rice"})),
    Constraints(exclude=frozenset({"dairy"})),
    Constraints(diets=frozenset({Diet.VEGAN}), exclude=frozenset({"egg"})),
    Constraints(require=frozenset({"flour"}), exclude=frozenset({"milk"})),
    Constraints(diets=frozenset({Diet.DAIRY_FREE}), require=frozenset({"butter"})),
    Constraints(diets=frozenset({Diet.DAIRY_FREE}), exclude=frozenset({"milk"})),
)


@pytest.mark.parametrize("constraints", QUERIES)
def test_count_candidates_matches_gt_state(
    eval_conn: psycopg.Connection, dictionary: Dictionary, constraints: Constraints
) -> None:
    records = gt_records(dictionary)
    store.write_ground_truth(eval_conn, records)
    eval_conn.commit()
    expected = sum(gt_state(r, constraints, dictionary) == "satisfies" for r in records)
    assert store.count_candidates(eval_conn, constraints, dictionary) == expected


# --- US2: model calls and variant results -----------------------------------------------------------


def test_record_call_writes_a_row(eval_conn: psycopg.Connection) -> None:
    from decimal import Decimal

    from recipes_rag.core.llm_calls import ModelCall, record_call

    call = ModelCall(
        "r1",
        "q1",
        "judge:llm",
        "judge_topic",
        "m",
        "claude_code",
        100,
        5,
        900,
        Decimal("0"),
        Decimal("0.01"),
        "ok",
    )
    record_call(eval_conn, call)
    row = eval_conn.execute(
        "SELECT run_id, variant, step, backend, tokens_in, latency_ms, cost_usd, cost_equivalent_usd, status"
        " FROM llm_calls"
    ).fetchone()
    assert row == (
        "r1",
        "judge:llm",
        "judge_topic",
        "claude_code",
        100,
        900,
        Decimal("0"),
        Decimal("0.01"),
        "ok",
    )


def test_contract_query_gives_cost_and_latency_per_variant(eval_conn: psycopg.Connection) -> None:
    from decimal import Decimal

    from recipes_rag.core.llm_calls import ModelCall, record_call

    for variant, latency, cost in (
        ("v0", 100, "0.01"),
        ("v0", 300, "0.02"),
        ("v1", 50, "0.5"),
        ("v1", 70, "0.5"),
    ):
        call = ModelCall(
            "run", "q", variant, "parse", "m", "bedrock", 1, 1, latency, Decimal(cost), None, "ok"
        )
        record_call(eval_conn, call)
    rows = eval_conn.execute(
        "SELECT variant, sum(cost_usd) AS cost,"
        " percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50,"
        " percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95"
        " FROM llm_calls WHERE run_id = %s GROUP BY variant ORDER BY variant",
        ("run",),
    ).fetchall()
    assert [(r[0], r[1], r[2]) for r in rows] == [
        ("v0", Decimal("0.03"), 200.0),
        ("v1", Decimal("1.0"), 60.0),
    ]
    assert rows[0][3] == pytest.approx(290.0)


def test_record_result_rejects_duplicates_unless_replacing(eval_conn: psycopg.Connection) -> None:
    from recipes_rag.errors import ResultError
    from recipes_rag.eval.results import VariantOutput, record_result

    insert_query(eval_conn)
    first = VariantOutput(recipe_ids=[1, 2], answer="a", status="ok")
    record_result(eval_conn, "run", "dev-feasible-01", "v0", first)
    with pytest.raises(ResultError, match="already"):
        record_result(eval_conn, "run", "dev-feasible-01", "v0", first)
    eval_conn.rollback()
    insert_query(eval_conn)
    record_result(eval_conn, "run", "dev-feasible-01", "v0", first)
    second = VariantOutput(recipe_ids=[3], answer="b", status="ok")
    record_result(eval_conn, "run", "dev-feasible-01", "v0", second, replace=True)
    row = eval_conn.execute("SELECT recipe_ids, answer FROM eval.results").fetchone()
    assert row == ([3], "b")


# --- US3: query storage, import and the database index ---------------------------------------------------


def _seed_ground_truth(conn: psycopg.Connection):
    from query_fixtures import synthetic_records

    records = synthetic_records()
    store.write_ground_truth(conn, records)
    conn.commit()
    return records


def test_postgres_index_matches_the_memory_index(
    eval_conn: psycopg.Connection, dictionary: Dictionary
) -> None:
    from recipes_rag.eval.queries.index import MemoryIndex

    records = _seed_ground_truth(eval_conn)
    memory = MemoryIndex(records, dictionary)
    postgres = store.PostgresGroundTruthIndex(eval_conn, dictionary)
    for constraints in (*QUERIES, Constraints(require=frozenset({"tofu"})), Constraints()):
        assert postgres.satisfying(constraints) == memory.satisfying(constraints)
        assert postgres.possible(constraints) == memory.possible(constraints)
    assert dict(postgres.term_counts()) == dict(memory.term_counts())


def _sheet_with(tmp_path, proposals, *, approve: int | None = None, reject: int = 0):
    from recipes_rag.eval.queries import commands

    path = tmp_path / "queries_dev_1.toml"
    commands.export_proposals(path, proposals, seed=1, created_at="2026-11-08T10:00:00+00:00")
    text = path.read_text(encoding="utf-8")
    total = len(proposals)
    approve = total if approve is None else approve
    text = text.replace('approved = ""', "approved = true", approve)
    if reject:
        text = text.replace('approved = ""', "approved = false", reject)
    path.write_text(text, encoding="utf-8")
    return path


def _import(conn, dictionary, sheet, queries_file):
    from recipes_rag.eval.queries import commands

    return commands.import_queries(
        sheet,
        index=store.PostgresGroundTruthIndex(conn, dictionary),
        store=store.PostgresEvalStore(conn),
        dictionary=dictionary,
        support=lambda query, case: 5,
        queries_file=queries_file,
        fingerprints={"topics": "sha256:t"},
    )


def test_import_writes_the_file_and_the_table(
    eval_conn: psycopg.Connection, dictionary: Dictionary, tmp_path
) -> None:
    from query_fixtures import complete_dev_proposals

    from recipes_rag.eval.fingerprints import sha256_file
    from recipes_rag.eval.queries import files

    records = _seed_ground_truth(eval_conn)
    from recipes_rag.eval.queries.index import MemoryIndex

    proposals = complete_dev_proposals(MemoryIndex(records, dictionary))
    sheet = _sheet_with(tmp_path, proposals)
    queries_file = tmp_path / "queries.json"
    report = _import(eval_conn, dictionary, sheet, queries_file)
    eval_conn.commit()
    assert report.problems == ()
    assert len(report.imported) == 12
    rows = eval_conn.execute("SELECT query_id, status FROM eval.queries ORDER BY query_id").fetchall()
    assert len(rows) == 12
    assert {status for _, status in rows} == {"active"}
    inputs, from_file = files.read_queries_file(queries_file)
    assert inputs["fingerprints"] == {"topics": "sha256:t"}
    assert sorted(q.query_id for q in from_file) == [r[0] for r in rows]
    # reload without regenerating: same rows, same file
    before = sha256_file(queries_file)
    eval_conn.execute("TRUNCATE eval.queries CASCADE")
    eval_conn.commit()
    from recipes_rag.eval.queries import commands

    assert commands.load_queries(queries_file, store.PostgresEvalStore(eval_conn)) == 12
    eval_conn.commit()
    assert store.read_queries(eval_conn) == sorted(from_file, key=lambda q: q.query_id)
    assert sha256_file(queries_file) == before


def test_only_approved_rows_enter(eval_conn: psycopg.Connection, dictionary: Dictionary, tmp_path) -> None:
    from query_fixtures import complete_dev_proposals

    from recipes_rag.eval.queries.index import MemoryIndex

    records = _seed_ground_truth(eval_conn)
    proposals = complete_dev_proposals(MemoryIndex(records, dictionary))
    sheet = _sheet_with(tmp_path, proposals, approve=10, reject=1)  # one row stays undecided
    report = _import(eval_conn, dictionary, sheet, tmp_path / "queries.json")
    assert len(report.imported) == 10
    count = eval_conn.execute("SELECT count(*) FROM eval.queries").fetchone()
    assert count is not None
    assert count[0] == 10
    assert report.problems  # the split is incomplete: the missing counts are reported


def test_a_second_sheet_appends_without_renumbering(
    eval_conn: psycopg.Connection, dictionary: Dictionary, tmp_path
) -> None:
    from query_fixtures import complete_dev_proposals

    from recipes_rag.eval.queries.index import MemoryIndex

    records = _seed_ground_truth(eval_conn)
    proposals = complete_dev_proposals(MemoryIndex(records, dictionary))
    queries_file = tmp_path / "queries.json"
    first = _import(eval_conn, dictionary, _sheet_with(tmp_path, proposals[:6]), queries_file)
    first_ids = {q.query_id: q.text for q in first.imported}
    (tmp_path / "queries_dev_1.toml").unlink()
    second = _import(eval_conn, dictionary, _sheet_with(tmp_path, proposals[6:]), queries_file)
    stored = {q.query_id: q.text for q in store.read_queries(eval_conn)}
    assert all(stored[query_id] == text for query_id, text in first_ids.items())
    assert len(stored) == 12
    assert not set(first_ids) & {q.query_id for q in second.imported}
    assert not second.problems


def test_import_rejects_a_stale_candidate_count(
    eval_conn: psycopg.Connection, dictionary: Dictionary, tmp_path
) -> None:
    from query_fixtures import complete_dev_proposals

    from recipes_rag.eval.queries.index import MemoryIndex

    records = _seed_ground_truth(eval_conn)
    proposals = complete_dev_proposals(MemoryIndex(records, dictionary))
    eval_conn.execute("DELETE FROM eval.ground_truth WHERE recipe_id <= 300")  # the ground truth changed
    eval_conn.commit()
    with pytest.raises(EvalInputError, match="candidate"):
        _import(eval_conn, dictionary, _sheet_with(tmp_path, proposals), tmp_path / "queries.json")
