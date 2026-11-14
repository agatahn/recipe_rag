"""Evaluation schema and storage against real PostgreSQL + pgvector (Docker); deselected by default."""

from __future__ import annotations

import psycopg
import pytest
from psycopg import sql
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


# --- judgment cache (T057) -------------------------------------------------------------------------


def _judgment(
    recipe_id: int, question_id: str, *, judge: str = "llm", version: str = "v1", run_id: str = "r1"
):
    from recipes_rag.eval.judges.base import Judgment

    return Judgment(recipe_id, question_id, judge, version, run_id, "yes", None if judge == "llm" else 0.9)


def _failure(
    recipe_id: int,
    reason: str,
    *,
    run_id: str = "r1",
    permanent: bool = False,
    question_id: str = "diet:vegan",
):
    from recipes_rag.eval.judges.base import JudgmentFailure

    return JudgmentFailure(recipe_id, question_id, "llm", "v1", run_id, reason, "raw text", permanent)  # type: ignore[arg-type]


def test_pending_pairs_excludes_judged_pairs_for_the_same_judge_and_version(
    eval_conn: psycopg.Connection,
) -> None:
    from recipes_rag.eval.judges import cache

    pairs = [(1, "diet:vegan"), (2, "diet:vegan"), (1, "contains:egg"), (1, "diet:vegan")]
    assert cache.pending_pairs(eval_conn, "llm", "v1", pairs) == [
        (1, "diet:vegan"),
        (2, "diet:vegan"),
        (1, "contains:egg"),
    ]
    cache.store(eval_conn, [_judgment(1, "diet:vegan")])
    assert cache.pending_pairs(eval_conn, "llm", "v1", pairs) == [(2, "diet:vegan"), (1, "contains:egg")]
    assert len(cache.pending_pairs(eval_conn, "llm", "v2", pairs)) == 3  # another version is another cache
    assert len(cache.pending_pairs(eval_conn, "decider", "v1", pairs)) == 3  # and so is another judge


def test_store_inserts_once_and_keeps_the_first_run_id(eval_conn: psycopg.Connection) -> None:
    from recipes_rag.eval.judges import cache

    first = [_judgment(1, "diet:vegan"), _judgment(2, "diet:vegan")]
    assert cache.store(eval_conn, first) == 2
    again = [_judgment(1, "diet:vegan", run_id="r2"), _judgment(3, "diet:vegan", run_id="r2")]
    assert cache.store(eval_conn, again) == 1
    rows = dict(eval_conn.execute("SELECT recipe_id, run_id FROM eval.judgments").fetchall())
    assert rows == {1: "r1", 2: "r1", 3: "r2"}
    assert cache.store(eval_conn, []) == 0


def test_store_keeps_raw_answers_without_thresholds(eval_conn: psycopg.Connection) -> None:
    from recipes_rag.eval.judges import cache

    cache.store(eval_conn, [_judgment(1, "diet:vegan", judge="decider", version="d1")])
    row = eval_conn.execute("SELECT answer, confidence FROM eval.judgments").fetchone()
    assert row is not None
    assert row[0] == "yes"
    assert row[1] == pytest.approx(0.9)


def test_transient_failures_stay_pending(eval_conn: psycopg.Connection) -> None:
    from recipes_rag.eval.judges import cache

    for reason in ("timeout", "throttled", "context_leak"):
        cache.store_failures(eval_conn, [_failure(1, reason)])
    assert cache.pending_pairs(eval_conn, "llm", "v1", [(1, "diet:vegan")]) == [(1, "diet:vegan")]
    reasons = {r[0] for r in eval_conn.execute("SELECT reason FROM eval.judgment_failures").fetchall()}
    assert reasons == {"timeout", "throttled", "context_leak"}
    assert not eval_conn.execute("SELECT 1 FROM eval.judgment_failures WHERE permanent").fetchall()


def test_too_long_is_permanent_and_never_queued_again(eval_conn: psycopg.Connection) -> None:
    from recipes_rag.eval.judges import cache

    cache.store_failures(eval_conn, [_failure(1, "too_long", permanent=True)])
    assert cache.pending_pairs(eval_conn, "llm", "v1", [(1, "diet:vegan"), (2, "diet:vegan")]) == [
        (2, "diet:vegan")
    ]


def test_the_third_invalid_reply_on_three_runs_is_permanent(eval_conn: psycopg.Connection) -> None:
    from recipes_rag.eval.judges import cache

    pair = [(1, "diet:vegan")]
    cache.store_failures(eval_conn, [_failure(1, "invalid_reply", run_id="r1")])
    cache.store_failures(eval_conn, [_failure(1, "invalid_reply", run_id="r1")])  # same run: not a new run
    cache.store_failures(eval_conn, [_failure(1, "invalid_reply", run_id="r2")])
    assert cache.pending_pairs(eval_conn, "llm", "v1", pair) == pair
    cache.store_failures(eval_conn, [_failure(1, "invalid_reply", run_id="r3")])
    assert cache.pending_pairs(eval_conn, "llm", "v1", pair) == []
    permanent = eval_conn.execute("SELECT run_id FROM eval.judgment_failures WHERE permanent").fetchall()
    assert [r[0] for r in permanent] == ["r3"]


def test_permanent_failures_are_per_judge_version(eval_conn: psycopg.Connection) -> None:
    from recipes_rag.eval.judges import cache

    cache.store_failures(eval_conn, [_failure(1, "too_long", permanent=True)])
    assert cache.pending_pairs(eval_conn, "llm", "v2", [(1, "diet:vegan")]) == [(1, "diet:vegan")]


def test_discard_run_deletes_exactly_that_runs_judgments(eval_conn: psycopg.Connection) -> None:
    from recipes_rag.eval.judges import cache

    cache.store(eval_conn, [_judgment(1, "diet:vegan", run_id="r1"), _judgment(2, "diet:vegan", run_id="r1")])
    cache.store(eval_conn, [_judgment(3, "diet:vegan", run_id="r2")])
    assert cache.discard_run(eval_conn, "r1") == 2
    remaining = [r[0] for r in eval_conn.execute("SELECT recipe_id FROM eval.judgments").fetchall()]
    assert remaining == [3]
    assert cache.pending_pairs(eval_conn, "llm", "v1", [(1, "diet:vegan")]) == [(1, "diet:vegan")]
    assert cache.discard_run(eval_conn, "unknown") == 0


def test_fetch_recipe_texts_reads_recipes_only(eval_conn: psycopg.Connection) -> None:
    eval_conn.execute(
        "INSERT INTO recipes (id, title, ingredients, directions, text, ingredient_terms, all_terms, diets)"
        " VALUES (7, 'Tea', ARRAY['water', 'tea bag'], ARRAY['Boil.', 'Steep.'], 'Tea',"
        " '{}', '{}', '{vegan}')"
    )
    texts = store.fetch_recipe_texts(eval_conn, [7, 8])
    assert set(texts) == {7}
    assert texts[7].title == "Tea"
    assert texts[7].ingredients == ("water", "tea bag")
    assert texts[7].directions == ("Boil.", "Steep.")
    assert store.fetch_recipe_texts(eval_conn, []) == {}


def test_postgres_cache_commits_every_write(eval_conn: psycopg.Connection, pg_url: str) -> None:
    from recipes_rag.eval.judges.cache import PostgresJudgmentCache

    cache = PostgresJudgmentCache(eval_conn)
    assert cache.store([_judgment(1, "diet:vegan", run_id="rx")]) == 1
    cache.store_failures([_failure(2, "too_long", permanent=True)])
    with psycopg.connect(pg_url) as other:  # a second connection sees the committed rows
        assert other.execute("SELECT count(*) FROM eval.judgments").fetchone() == (1,)
        assert other.execute("SELECT count(*) FROM eval.judgment_failures").fetchone() == (1,)
    assert cache.pending("llm", "v1", [(1, "diet:vegan"), (2, "diet:vegan"), (3, "diet:vegan")]) == [
        (3, "diet:vegan")
    ]
    assert cache.discard_run("rx") == 1


# --- reference lists (T073) ----------------------------------------------------------------

DIMENSIONS = {"titan": 1024, "bge": 384, "qwen": 1024}
N_FIXTURE = 300


def _fake_vector(text: str, dimension: int):
    import zlib

    import numpy as np

    seed = zlib.crc32(text.encode("utf-8"))
    return np.random.default_rng(seed).standard_normal(dimension).astype(np.float32)


class _FakeEncoder:
    def __init__(self, key: str) -> None:
        self.key = key
        self.queries: list[str] = []

    def encode_query(self, query: str):
        self.queries.append(query)
        return _fake_vector(f"query:{query}", DIMENSIONS[self.key])


@pytest.fixture
def pool_db(eval_conn: psycopg.Connection):
    """300 recipes with fake vectors in all three columns, tags and a matching ground truth."""
    for recipe_id in range(1, N_FIXTURE + 1):
        lemon = recipe_id % 4 == 0
        terms = ["egg"] if recipe_id % 2 == 0 else ["rice"]
        diets = ["vegetarian"] if recipe_id % 3 else ["vegan", "vegetarian"]
        eval_conn.execute(
            "INSERT INTO recipes (id, title, ingredients, directions, text, ingredient_terms,"
            " all_terms, diets, emb_titan, emb_titan_tokens, emb_bge, emb_qwen)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 10, %s, %s)",
            (
                recipe_id,
                "Lemon Cake" if lemon else f"Dish {recipe_id}",
                ["1 cup flour"],
                ["Mix."],
                f"recipe {recipe_id}",
                terms,
                terms,
                diets,
                _fake_vector(f"titan:{recipe_id}", 1024),
                _fake_vector(f"bge:{recipe_id}", 384),
                _fake_vector(f"qwen:{recipe_id}", 1024),
            ),
        )
        eval_conn.execute(
            "INSERT INTO eval.ground_truth (recipe_id, ner, ingredient_terms, all_terms, diets,"
            " diets_unknown, terms_unknown) VALUES (%s, '{}', %s, %s, %s, '{}', %s)",
            (recipe_id, terms, terms, diets, ["egg"] if recipe_id in (10, 20, 30) else []),
        )
    eval_conn.commit()
    return eval_conn


def _reference_query(query_id: str, kind: str, **constraints):
    from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints

    base = {
        "topic": "cake" if kind == "feasible" else None,
        "search_text": "lemon cake",
        "keywords": ["lemon", "cake"],
        "diets": ["vegan"],
        "exclude_ingredients": [],
        "require_ingredients": [],
    }
    base.update(constraints)
    return EvalQuery(
        query_id=query_id,
        text="free text",
        kind=kind,  # type: ignore[arg-type]
        split="dev",
        topic_kind="concrete" if kind == "feasible" else None,
        constraints=QueryConstraints.model_validate(base),
        candidate_count=None if kind == "contradiction" else 60,
        template_id="t",
        status="active",
    )


def _encoders():
    return {key: _FakeEncoder(key) for key in DIMENSIONS}


def _rows(conn: psycopg.Connection, query_id: str, source: str) -> list[tuple[int, int]]:
    return conn.execute(
        "SELECT rank, recipe_id FROM eval.reference WHERE query_id = %s AND source = %s ORDER BY rank",
        (query_id, source),
    ).fetchall()


def test_channel_sql_has_no_where_and_never_mentions_tags(pool_db: psycopg.Connection) -> None:
    from recipes_rag.core.embeddings import MODELS
    from recipes_rag.eval import reference

    for key in DIMENSIONS:
        text = reference.channel_sql(MODELS[key]).as_string(pool_db).lower()
        assert "where" not in text
        assert not any(word in text for word in ("diets", "terms", "ground_truth"))
    fts = reference.FTS_SQL.as_string(pool_db).lower()
    assert not any(word in fts for word in ("diets", "terms", "ground_truth"))


def test_exact_vector_search_returns_the_true_nearest_neighbours(pool_db: psycopg.Connection) -> None:
    import numpy as np

    from recipes_rag.core.embeddings import MODELS
    from recipes_rag.eval import reference

    query = _fake_vector("query:lemon cake", 384)
    found = reference.channel_top(pool_db, MODELS["bge"], query, k=25)
    vectors = np.stack([_fake_vector(f"bge:{i}", 384) for i in range(1, N_FIXTURE + 1)])
    cosine = 1 - (vectors @ query) / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query))
    expected = [int(i) + 1 for i in np.argsort(cosine, kind="stable")[:25]]
    assert found == expected


def test_membership_does_not_depend_on_tags(pool_db: psycopg.Connection) -> None:
    import random

    from recipes_rag.dictionary import load_dictionary
    from recipes_rag.eval import reference, store

    dictionary = load_dictionary()
    query = _reference_query("dev-feasible-01", "feasible", require_ingredients=["egg"])
    store.write_queries(pool_db, [query])
    reference.build_reference(pool_db, [query], _encoders(), dictionary)
    before = _rows(pool_db, "dev-feasible-01", "pool_unfiltered")
    assert before
    rng = random.Random(7)
    for recipe_id in range(1, N_FIXTURE + 1):
        pool_db.execute(
            "UPDATE recipes SET diets = %s, ingredient_terms = %s, all_terms = %s WHERE id = %s",
            (
                rng.sample(["vegan", "vegetarian", "gluten_free"], rng.randint(0, 3)),
                rng.sample(["egg", "rice", "milk"], rng.randint(0, 3)),
                rng.sample(["egg", "rice", "milk", "dairy"], rng.randint(0, 4)),
                recipe_id,
            ),
        )
    reference.build_reference(pool_db, [query], _encoders(), dictionary)
    assert _rows(pool_db, "dev-feasible-01", "pool_unfiltered") == before


def test_a_feasible_query_gets_a_pool_and_rejected_and_a_rebuild_replaces_them(
    pool_db: psycopg.Connection,
) -> None:
    from recipes_rag.dictionary import load_dictionary
    from recipes_rag.eval import reference, store

    dictionary = load_dictionary()
    query = _reference_query("dev-feasible-01", "feasible", require_ingredients=["egg"])
    store.write_queries(pool_db, [query])
    summary = reference.build_reference(pool_db, [query], _encoders(), dictionary)
    pool = _rows(pool_db, "dev-feasible-01", "pool_unfiltered")
    rejected = _rows(pool_db, "dev-feasible-01", "rejected")
    assert summary.queries == 1
    assert summary.rows == {"pool_unfiltered": len(pool), "rejected": len(rejected), "empty_check": 0}
    assert 0 < len(pool) <= 400
    assert [r for r, _ in pool] == list(range(1, len(pool) + 1))
    assert 0 < len(rejected) <= 10
    assert {recipe for _, recipe in rejected} <= {recipe for _, recipe in pool}
    tags = store.read_system_tags(pool_db)
    for _, recipe in rejected:  # each rejected recipe fails the tags: no vegan diet or no egg
        assert not ("egg" in tags[recipe].ingredient_terms and Diet.VEGAN in tags[recipe].diets)
    channels = pool_db.execute(
        "SELECT channels FROM eval.reference"
        " WHERE query_id = 'dev-feasible-01' AND source = 'pool_unfiltered'"
    ).fetchall()
    assert all(set(c[0]) <= {"titan", "bge", "qwen", "fts"} and c[0] for c in channels)
    reference.build_reference(pool_db, [query], _encoders(), dictionary)
    assert _rows(pool_db, "dev-feasible-01", "pool_unfiltered") == pool  # replaced, not appended
    assert not _rows(pool_db, "dev-feasible-01", "empty_check")


def test_an_empty_query_gets_an_empty_check_with_contested_recipes(pool_db: psycopg.Connection) -> None:
    from recipes_rag.dictionary import load_dictionary
    from recipes_rag.eval import reference, store

    query = _reference_query("dev-empty-01", "empty", require_ingredients=["egg"])
    store.write_queries(pool_db, [query])
    reference.build_reference(pool_db, [query], _encoders(), load_dictionary())
    control = {recipe for _, recipe in _rows(pool_db, "dev-empty-01", "empty_check")}
    assert {10, 20, 30} <= control  # the contested-term recipes are in the set whatever the search found
    assert not _rows(pool_db, "dev-empty-01", "pool_unfiltered")
    assert not _rows(pool_db, "dev-empty-01", "rejected")


def test_contradictions_and_replaced_queries_get_no_lists(pool_db: psycopg.Connection) -> None:
    from recipes_rag.dictionary import load_dictionary
    from recipes_rag.eval import reference, store

    contradiction = _reference_query("dev-contradiction-01", "contradiction", require_ingredients=["egg"])
    replaced = _reference_query("dev-feasible-02", "feasible").model_copy(update={"status": "replaced"})
    store.write_queries(pool_db, [contradiction, replaced])
    summary = reference.build_reference(pool_db, [contradiction, replaced], _encoders(), load_dictionary())
    assert summary.queries == 0
    assert pool_db.execute("SELECT count(*) FROM eval.reference").fetchone() == (0,)


def test_the_encoders_receive_the_search_text_not_the_constraints(pool_db: psycopg.Connection) -> None:
    from recipes_rag.dictionary import load_dictionary
    from recipes_rag.eval import reference, store

    query = _reference_query("dev-feasible-01", "feasible", require_ingredients=["egg"])
    store.write_queries(pool_db, [query])
    encoders = _encoders()
    reference.build_reference(pool_db, [query], encoders, load_dictionary())
    assert all(encoder.queries == ["lemon cake"] for encoder in encoders.values())


@pytest.mark.parametrize("channel", ["titan", "bge", "qwen"])
def test_build_refuses_when_an_embedding_column_has_nulls(pool_db: psycopg.Connection, channel: str) -> None:
    from recipes_rag.dictionary import load_dictionary
    from recipes_rag.eval import reference

    nulling = {
        "titan": sql.SQL("emb_titan = NULL, emb_titan_tokens = NULL"),
        "bge": sql.SQL("emb_bge = NULL"),
        "qwen": sql.SQL("emb_qwen = NULL"),
    }[channel]
    pool_db.execute(sql.SQL("UPDATE recipes SET {} WHERE id = 5").format(nulling))
    pool_db.commit()
    queries = [_reference_query("dev-feasible-01", "feasible")]
    with pytest.raises(EvalInputError, match=channel):
        reference.build_reference(pool_db, queries, _encoders(), load_dictionary())


# --- judge run end to end (T069, T074) -----------------------------------------------------


class _FakeLlm:
    """A backend that answers every question and counts its calls."""

    def __init__(self, name: str = "claude_code", cost: str = "0") -> None:
        from decimal import Decimal

        self.name = name
        self.cost = Decimal(cost)
        self.calls = 0

    def complete(self, system, user, schema):
        from decimal import Decimal

        from recipes_rag.eval.judges.base import LlmReply

        self.calls += 1
        content = {"grade": 3} if "grade" in schema["properties"] else {"answer": "yes"}
        return LlmReply(
            content, "raw", "claude-sonnet-4-6", self.name, 900, 10, 5, self.cost, Decimal("0.004")
        )

    def close(self) -> None:
        pass

    def calibrate(self) -> int:
        return 845


class _FakeDecider:
    # the real version string, as the commands compute it
    version = "decider|StrandsAgents/strands-decider-2B-hobson-v21@2b52a62|base@b1485b2|q1|guide2"

    def __init__(self) -> None:
        self.recipes: list[int] = []

    def judge(self, recipe, questions, *, run_id):
        from recipes_rag.eval.judges.base import JudgeResult, Judgment

        self.recipes.append(recipe.recipe_id)
        return JudgeResult(
            [
                Judgment(recipe.recipe_id, q.question_id, "decider", self.version, run_id, "yes", 0.9)
                for q in questions
            ],
            [],
        )


def _judge_setup(
    eval_conn: psycopg.Connection,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    pg_url: str,
    *,
    n_queries: int = 1,
    bedrock_cost: str = "0",
):
    from test_guide import _guide_text

    from recipes_rag.eval.judges import commands
    from recipes_rag.eval.queries.model import QueryConstraints

    guide = tmp_path / "guide.toml"
    guide.write_text(_guide_text(), encoding="utf-8")
    monkeypatch.setenv("RECIPES_RAG_DATABASE_URL", pg_url)
    llm = _FakeLlm()
    bedrock = _FakeLlm("bedrock", bedrock_cost)
    decider = _FakeDecider()
    monkeypatch.setattr(
        commands,
        "FACTORIES",
        commands.Factories(
            decider=lambda settings, version: decider,
            claude=lambda settings: llm,
            bedrock=lambda settings: bedrock,
        ),
    )
    constraints = QueryConstraints(
        topic="cake",
        search_text="lemon cake",
        keywords=["cake"],
        diets=["vegan"],  # type: ignore[list-item]
        exclude_ingredients=[],
        require_ingredients=[],
    )
    for number in range(1, n_queries + 1):
        eval_conn.execute(
            "INSERT INTO eval.queries (query_id, text, kind, split, topic_kind, constraints,"
            " candidate_count, template_id, status)"
            " VALUES (%s, 'q', 'feasible', 'dev', 'concrete', %s, 60, 't', 'active')",
            (f"dev-feasible-{number:02d}", Jsonb(constraints.model_dump(mode="json"))),
        )
    for recipe_id in (1, 2):
        eval_conn.execute(
            "INSERT INTO recipes (id, title, ingredients, directions, text, ingredient_terms,"
            " all_terms, diets)"
            " VALUES (%s, 'Cake', ARRAY['flour'], ARRAY['Bake.'], 'Cake', '{}', '{}', '{}')",
            (recipe_id,),
        )
        for number in range(1, n_queries + 1):
            eval_conn.execute(
                "INSERT INTO eval.reference (query_id, source, rank, recipe_id, best_rank)"
                " VALUES (%s, 'pool_unfiltered', %s, %s, %s)",
                (f"dev-feasible-{number:02d}", recipe_id, recipe_id, recipe_id),
            )
    eval_conn.commit()
    return str(guide), llm, bedrock, decider


def _judge(guide: str, *args: str) -> int:
    from recipes_rag.eval import cli

    return cli.main(["judge", "--guide", guide, "run", *args])


def test_judge_run_with_an_empty_reference_reports_zero_pairs(
    eval_conn: psycopg.Connection,
    pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    guide, llm, _, decider = _judge_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    eval_conn.execute("TRUNCATE eval.reference")
    eval_conn.commit()
    with caplog.at_level(logging.INFO):
        assert _judge(guide, "--judge", "llm") == 0
        assert _judge(guide, "--judge", "decider") == 0
    assert llm.calls == 0
    assert decider.recipes == []
    assert sum("no pairs to judge" in r.getMessage() for r in caplog.records) == 2


def test_the_llm_judges_topics_by_default_and_the_assigned_diets_on_request(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, llm, _, _ = _judge_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    assert _judge(guide, "--judge", "llm") == 0
    assert llm.calls == 2  # two recipes x the topic question only
    assert _judge(guide, "--judge", "llm", "--llm-diet", "vegan") == 0
    assert llm.calls == 4  # the topic pairs are cached, only the two diet pairs were new
    answers = eval_conn.execute(
        "SELECT question_id, answer, judge FROM eval.judgments ORDER BY recipe_id, question_id"
    ).fetchall()
    assert [tuple(a) for a in answers][:2] == [
        ("diet:vegan", "yes", "llm"),
        ("topic:dev-feasible-01", "3", "llm"),
    ]


def test_judge_run_llm_records_every_call_and_a_rerun_makes_none(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, llm, _, _ = _judge_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    assert _judge(guide, "--judge", "llm", "--llm-diet", "vegan") == 0
    assert llm.calls == 4
    versions = {r[0] for r in eval_conn.execute("SELECT judge_version FROM eval.judgments").fetchall()}
    assert versions == {"llm|claude-sonnet-4-6|claude_code|p1|guide2"}
    calls = eval_conn.execute("SELECT variant, step, backend, status FROM llm_calls ORDER BY id").fetchall()
    assert len(calls) == 4
    assert {(c[0], c[2], c[3]) for c in calls} == {("judge:llm", "claude_code", "ok")}
    assert sorted({c[1] for c in calls}) == ["judge_constraint", "judge_topic"]
    assert _judge(guide, "--judge", "llm", "--llm-diet", "vegan") == 0
    assert llm.calls == 4  # the second run asked nothing


def test_the_decider_answers_every_constraint_question_once(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, llm, _, decider = _judge_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    assert _judge(guide, "--judge", "decider") == 0
    assert sorted(decider.recipes) == [1, 2]  # one model call per recipe
    rows = eval_conn.execute(
        "SELECT recipe_id, question_id, judge, confidence FROM eval.judgments"
    ).fetchall()
    assert sorted((r[0], r[1], r[2]) for r in rows) == [
        (1, "diet:vegan", "decider"),
        (2, "diet:vegan", "decider"),
    ]
    assert all(r[3] == pytest.approx(0.9) for r in rows)
    assert llm.calls == 0
    assert _judge(guide, "--judge", "decider") == 0
    assert sorted(decider.recipes) == [1, 2]  # nothing was asked again


def test_depth_filters_by_best_channel_rank_not_by_unique_position(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from recipes_rag.eval.judges.pairs import read_pool

    _judge_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    eval_conn.execute("UPDATE eval.reference SET rank = rank + 100, best_rank = 1 WHERE recipe_id = 2")
    eval_conn.execute(
        "INSERT INTO eval.reference (query_id, source, rank, recipe_id, best_rank)"
        " VALUES ('dev-feasible-01', 'empty_check', 1, 1, NULL)"
    )
    eval_conn.commit()
    rows = read_pool(eval_conn, splits=["dev"], sources=["pool_unfiltered", "empty_check"], depth=1)
    assert {(r.source, r.recipe_id) for r in rows} == {
        ("pool_unfiltered", 1),
        ("pool_unfiltered", 2),
        ("empty_check", 1),
    }
    assert len(read_pool(eval_conn, splits=["dev"], sources=["pool_unfiltered"], depth=0)) == 0
    assert not any(r.recipe_id == 2 and r.source == "empty_check" for r in rows)


def test_read_pool_can_be_limited_to_named_queries(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from recipes_rag.eval.judges.pairs import read_pool

    _judge_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    everything = read_pool(eval_conn, splits=["dev"], sources=["pool_unfiltered"], depth=100)
    assert {r.query_id for r in everything} == {"dev-feasible-01"}
    none = read_pool(
        eval_conn, splits=["dev"], sources=["pool_unfiltered"], depth=100, query_ids=["dev-feasible-02"]
    )
    assert none == []
    named = read_pool(
        eval_conn, splits=["dev"], sources=["pool_unfiltered"], depth=100, query_ids=["dev-feasible-01"]
    )
    assert named == everything


def test_depth_limits_the_pools_and_is_recorded_in_the_summary(
    eval_conn: psycopg.Connection,
    pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    guide, llm, _, _ = _judge_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    with caplog.at_level(logging.INFO):
        assert _judge(guide, "--judge", "llm", "--depth", "1") == 0
    assert llm.calls == 1  # only the recipe at rank 1
    assert any("(depth 1)" in r.getMessage() for r in caplog.records)


def test_measure_one_prints_calls_tokens_time_and_the_projection(
    eval_conn: psycopg.Connection,
    pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    guide, llm, _, _ = _judge_setup(eval_conn, tmp_path, monkeypatch, pg_url, n_queries=3)
    with caplog.at_level(logging.INFO):
        assert _judge(guide, "--judge", "llm", "--measure-one") == 0
    assert llm.calls == 2  # the first query only
    message = next(r.getMessage() for r in caplog.records if "projection for" in r.getMessage())
    assert "projection for 6 pairs: 6 calls, 5400 input and 60 output tokens" in message
    assert " s," in message


def test_a_bedrock_projection_above_the_budget_stops_before_the_full_pass(
    eval_conn: psycopg.Connection,
    pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    monkeypatch.setenv("RECIPES_RAG_JUDGE_BUDGET_USD", "0.0012")
    guide, _, bedrock, _ = _judge_setup(
        eval_conn, tmp_path, monkeypatch, pg_url, n_queries=3, bedrock_cost="0.0005"
    )
    with caplog.at_level(logging.INFO):
        assert _judge(guide, "--judge", "llm", "--backend", "bedrock") == 1
    assert bedrock.calls == 2  # only the measured query; the other four pairs were not asked
    assert any("above the budget" in r.getMessage() for r in caplog.records)
    assert eval_conn.execute("SELECT count(*) FROM eval.judgments").fetchone() == (2,)


def test_a_bedrock_run_stops_once_the_recorded_cost_reaches_the_budget(
    eval_conn: psycopg.Connection,
    pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    monkeypatch.setenv("RECIPES_RAG_JUDGE_BUDGET_USD", "0.0007")
    guide, _, bedrock, _ = _judge_setup(
        eval_conn, tmp_path, monkeypatch, pg_url, n_queries=1, bedrock_cost="0.0005"
    )
    with caplog.at_level(logging.INFO):
        assert _judge(guide, "--judge", "llm", "--backend", "bedrock") == 1
    assert bedrock.calls == 2  # 0.0005 < 0.0007 <= 0.0010, so the budget stops the pass after two calls
    assert any("stopped at the cost budget" in r.getMessage() for r in caplog.records)


def test_reference_build_writes_the_lists_and_refuses_without_vectors(
    pool_db: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipes_rag.eval import cli, reference_job, store

    monkeypatch.setenv("RECIPES_RAG_DATABASE_URL", pg_url)
    query = _reference_query("dev-feasible-01", "feasible", require_ingredients=["egg"])
    store.write_queries(pool_db, [query])
    pool_db.commit()
    fakes = {key: _FakeEncoder(key) for key in DIMENSIONS}
    monkeypatch.setattr(
        reference_job,
        "ENCODERS",
        reference_job.EncoderFactories(
            titan=lambda settings: fakes["titan"],
            bge=lambda settings: fakes["bge"],
            qwen=lambda settings: fakes["qwen"],
        ),
    )
    assert cli.main(["reference", "build"]) == 0
    assert _rows(pool_db, "dev-feasible-01", "pool_unfiltered")
    assert _rows(pool_db, "dev-feasible-01", "rejected")
    pool_db.execute("UPDATE recipes SET emb_bge = NULL WHERE id = 5")
    pool_db.commit()
    assert cli.main(["reference", "build"]) == 2


# --- validate rephrasing (T085) ------------------------------------------------------------

# Four archetypes of satisfied diets that together give contrast recipes for all five pairs.
ARCHETYPES = (
    ("gluten_free", "nut_free", "dairy_free"),
    ("vegan", "vegetarian"),
    ("nut_free",),
    ("dairy_free",),
)


class _TitleDecider:
    """Answers P(yes) = 0.9 for a diet named in the recipe title and 0.1 otherwise (inverted on request)."""

    def __init__(self, invert: bool = False) -> None:
        self.invert = invert
        self.version = "decider|test@0000000|base@0000000|q1|guide2"

    def judge(self, recipe, questions, *, run_id):
        from recipes_rag.eval.judges.base import JudgeResult, Judgment

        named = set(recipe.title.split()[1:])
        judgments = []
        for q in questions:
            holds = q.question_id.split(":", 1)[1] in named
            p = 0.9 if holds != self.invert else 0.1
            judgments.append(
                Judgment(recipe.recipe_id, q.question_id, "decider", self.version, run_id, "yes", p)
            )
        return JudgeResult(judgments, [])


def _rephrasing_setup(
    eval_conn: psycopg.Connection,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    pg_url: str,
    *,
    invert: bool = False,
):
    from test_guide import _guide_text

    from recipes_rag.eval.judges import commands

    guide = tmp_path / "guide.toml"
    guide.write_text(_guide_text(), encoding="utf-8")
    monkeypatch.setenv("RECIPES_RAG_DATABASE_URL", pg_url)
    decider = _TitleDecider(invert)
    monkeypatch.setattr(
        commands,
        "FACTORIES",
        commands.Factories(
            decider=lambda settings, version: decider,
            claude=lambda settings: pytest.fail("no LLM here"),
            bedrock=lambda settings: pytest.fail("no LLM here"),
        ),
    )
    recipe_id = 0
    for diets in ARCHETYPES:
        for _ in range(15):
            recipe_id += 1
            eval_conn.execute(
                "INSERT INTO recipes (id, title, ingredients, directions, text, ingredient_terms,"
                " all_terms, diets) VALUES (%s, %s, ARRAY['x'], ARRAY['y'], 'x', '{}', '{}', %s)",
                (recipe_id, "R " + " ".join(diets), list(diets)),
            )
            eval_conn.execute(
                "INSERT INTO eval.ground_truth (recipe_id, ner, ingredient_terms, all_terms, diets,"
                " diets_unknown, terms_unknown) VALUES (%s, '{}', '{}', '{}', %s, '{}', '{}')",
                (recipe_id, list(diets)),
            )
    eval_conn.commit()
    return str(guide), decider


def _validate(tmp_path, guide: str, *args: str) -> int:
    from recipes_rag.eval import cli

    thresholds = tmp_path / "thresholds.toml"
    return cli.main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "validate",
            "--guide",
            guide,
            "--thresholds",
            str(thresholds),
            *args,
        ]
    )


def test_rephrasing_passes_for_a_judge_that_tells_the_diets_apart(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import tomllib

    guide, _ = _rephrasing_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    assert _validate(tmp_path, guide, "rephrasing", "--seed", "1") == 0
    report = (tmp_path / "data" / "eval" / "reports" / "rephrasing.md").read_text(encoding="utf-8")
    assert "passes the rephrasing test" in report
    table = tomllib.loads((tmp_path / "thresholds.toml").read_text(encoding="utf-8"))["rephrasing"]
    assert table["passed"] is True
    assert table["bound"] == 0.8
    assert table["seed"] == 1
    assert set(table["pairs"]) == {
        "gluten_free+vegan",
        "gluten_free+vegetarian",
        "vegan+nut_free",
        "dairy_free+vegetarian",
        "nut_free+dairy_free",
    }
    expected_n = {
        "gluten_free+vegan": 30,
        "gluten_free+vegetarian": 30,
        "vegan+nut_free": 45,  # the nut_free-only and gluten_free/nut_free/dairy_free recipes both contrast
        "dairy_free+vegetarian": 45,
        "nut_free+dairy_free": 30,
    }
    assert {name: p["n"] for name, p in table["pairs"].items()} == expected_n
    assert all(p["share"] == 1.0 and p["passed"] for p in table["pairs"].values())


def test_rephrasing_fails_for_a_judge_that_gets_the_diets_backwards(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import tomllib

    guide, _ = _rephrasing_setup(eval_conn, tmp_path, monkeypatch, pg_url, invert=True)
    assert _validate(tmp_path, guide, "rephrasing") == 1
    table = tomllib.loads((tmp_path / "thresholds.toml").read_text(encoding="utf-8"))["rephrasing"]
    assert table["passed"] is False
    assert (tmp_path / "data" / "eval" / "reports" / "rephrasing.md").is_file()


def test_rephrasing_reuses_cached_judgments_and_keeps_other_threshold_keys(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, decider = _rephrasing_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    (tmp_path / "thresholds.toml").write_text("t_hi = 0.9\n[targets]\nsatisfies = 0.95\n", encoding="utf-8")
    assert _validate(tmp_path, guide, "rephrasing") == 0
    calls: list[int] = []
    original = decider.judge

    def counting(recipe, questions, *, run_id):
        calls.append(recipe.recipe_id)
        return original(recipe, questions, run_id=run_id)

    monkeypatch.setattr(decider, "judge", counting)
    assert _validate(tmp_path, guide, "rephrasing") == 0
    assert calls == []  # the second run asked nothing
    import tomllib

    loaded = tomllib.loads((tmp_path / "thresholds.toml").read_text(encoding="utf-8"))
    assert loaded["t_hi"] == 0.9
    assert loaded["targets"] == {"satisfies": 0.95}
    assert "rephrasing" in loaded


# --- validate sample (T086) ----------------------------------------------------------------

ALL_DIETS = ("vegan", "vegetarian", "gluten_free", "dairy_free", "nut_free")
# a recipe lacks (violates) a diet when its id is a multiple of the number
LACKING = {"vegan": 3, "gluten_free": 5, "nut_free": 7, "dairy_free": 11, "vegetarian": 13}


def _sample_setup(eval_conn: psycopg.Connection, tmp_path, monkeypatch: pytest.MonkeyPatch, pg_url: str):
    import pandas as pd
    from test_guide import _guide_text

    from recipes_rag.config import Settings
    from recipes_rag.eval.queries.model import QueryConstraints
    from recipes_rag.eval.toml_io import update_table
    from recipes_rag.eval.validation.sampling import targets_table

    guide = tmp_path / "guide.toml"
    guide.write_text(_guide_text(), encoding="utf-8")
    update_table(tmp_path / "thresholds.toml", "targets", targets_table(Settings()))
    monkeypatch.setenv("RECIPES_RAG_DATABASE_URL", pg_url)
    constraints = QueryConstraints(
        topic="cake",
        search_text="lemon cake",
        keywords=["cake"],
        diets=["vegan"],  # type: ignore[list-item]
        exclude_ingredients=[],
        require_ingredients=[],
    )
    for query_id, split in (("dev-feasible-01", "dev"), ("test-feasible-01", "test")):
        eval_conn.execute(
            "INSERT INTO eval.queries (query_id, text, kind, split, topic_kind, constraints,"
            " candidate_count, template_id, status)"
            " VALUES (%s, 'q', 'feasible', %s, 'concrete', %s, 60, 't', 'active')",
            (query_id, split, Jsonb(constraints.model_dump(mode="json"))),
        )
    for i in range(1, 151):
        diets = [d for d in ALL_DIETS if i % LACKING[d] != 0]
        terms = ["rice"] + (["soy sauce"] if i in (20, 21) else []) + (["almond milk"] if i == 30 else [])
        lines = ["1 cup butter or margarine"] if i in (40, 41) else ["1 cup rice"]
        eval_conn.execute(
            "INSERT INTO recipes (id, title, ingredients, directions, text, ingredient_terms,"
            " all_terms, diets) VALUES (%s, %s, %s, ARRAY['Cook.'], 'x', %s, %s, %s)",
            (i, f"Recipe {i}", lines, terms, terms, diets),
        )
        eval_conn.execute(
            "INSERT INTO eval.ground_truth (recipe_id, ner, ingredient_terms, all_terms, diets,"
            " diets_unknown, terms_unknown) VALUES (%s, '{}', %s, %s, %s, '{}', '{}')",
            (i, terms, terms, diets),
        )
    pools = [("dev-feasible-01", range(1, 101)), ("test-feasible-01", range(101, 121))]
    for query_id, recipe_ids in pools:
        for rank, recipe_id in enumerate(recipe_ids, start=1):
            eval_conn.execute(
                "INSERT INTO eval.reference (query_id, source, rank, recipe_id, best_rank)"
                " VALUES (%s, 'pool_unfiltered', %s, %s, 1)",
                (query_id, rank, recipe_id),
            )
    eval_conn.commit()
    notes = tmp_path / "direction_notes.parquet"
    pd.DataFrame(
        {"recipe_id": [50, 51], "diet": ["gluten_free"] * 2, "line": ["add soy sauce"] * 2}
    ).to_parquet(notes, index=False)
    return str(guide), str(notes)


def test_validate_sample_draws_from_the_dev_pools_and_writes_sheet_and_sidecar(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import json
    import tomllib

    guide, notes = _sample_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    assert _validate(tmp_path, guide, "sample", "--n", "30", "--seed", "3", "--notes", notes) == 0
    sheet = tmp_path / "data" / "eval" / "sheets" / "labels_stage1.toml"
    meta = json.loads(sheet.with_suffix(".meta.json").read_text(encoding="utf-8"))
    ids = {int(name.split("-")[1]) for name in meta["items"]}
    assert not ids & set(range(101, 121))  # nothing from the test pools
    assert ids >= {20, 30, 40, 50} or len(ids & {20, 21}) >= 1  # the hard cases are in
    strata = set(meta["strata"])
    assert {"hard:almond milk", "hard:soy sauce", "hard:butter or margarine", "directions"} <= strata
    assert meta["targets"] == {"satisfies": 0.95, "violates": 0.90, "topic_agreement_lower": 0.70}
    assert all(0 < v["selection_probability"] <= 1 for v in meta["items"].values())
    # the dev pools hold 7 vegetarian violators, so one comes from outside every pool
    assert meta["shortfalls"] == {"vegetarian": 1}
    fallback = [v for v in meta["items"].values() if v["stratum"] == "fallback:vegetarian"]
    assert len(fallback) == 1
    assert fallback[0]["recipe_id"] in {130, 143}
    text = sheet.read_text(encoding="utf-8")
    assert "stratum" not in text.lower()
    assert tomllib.loads(text)["kind"] == "labels"
    assert text.count("[[item]]") == len(meta["items"])


def test_validate_sample_is_deterministic_and_refuses_overridden_targets(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, notes = _sample_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    sheet = tmp_path / "data" / "eval" / "sheets" / "labels_stage1.toml"
    assert _validate(tmp_path, guide, "sample", "--seed", "3", "--notes", notes) == 0
    first = sheet.read_bytes()
    assert _validate(tmp_path, guide, "sample", "--seed", "3", "--notes", notes) == 0
    assert (
        sheet.read_bytes().replace(b"\r\n", b"\n").split(b"created_at")[0]
        == first.replace(b"\r\n", b"\n").split(b"created_at")[0]
    )
    monkeypatch.setenv("RECIPES_RAG_THRESHOLD_TARGET_SATISFIES", "0.9")
    assert _validate(tmp_path, guide, "sample", "--seed", "3", "--notes", notes) == 2


def test_validate_sample_refuses_until_the_targets_are_committed_in_the_thresholds_file(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, notes = _sample_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    (tmp_path / "thresholds.toml").write_text("# no targets yet" + chr(10), encoding="utf-8")
    assert _validate(tmp_path, guide, "sample", "--seed", "3", "--notes", notes) == 2
    assert not (tmp_path / "data" / "eval" / "sheets" / "labels_stage1.toml").exists()


# --- label import and thresholds (T083, T088) ----------------------------------------------


class _RuleDecider:
    """P(yes) = 0.9 when the recipe really satisfies the diet and 0.1 when not; wrong on `bad_diet`."""

    def __init__(self, bad_diet: str | None = None) -> None:
        from recipes_rag.eval.judges.base import decider_version
        from recipes_rag.eval.judges.decider import (
            BASE_REVISION,
            DECIDER_REPO,
            DECIDER_REVISION,
            QUESTION_TEMPLATE_VERSION,
        )

        self.bad_diet = bad_diet
        self.version = decider_version(
            repo=DECIDER_REPO,
            revision=DECIDER_REVISION,
            base_revision=BASE_REVISION,
            question_template_version=QUESTION_TEMPLATE_VERSION,
            guide_version=2,
        )

    def judge(self, recipe, questions, *, run_id):
        from recipes_rag.eval.judges.base import JudgeResult, Judgment

        judgments = []
        for q in questions:
            diet = q.question_id.split(":", 1)[1]
            holds = recipe.recipe_id % LACKING[diet] != 0 if diet in LACKING else True
            p = 0.9 if holds != (diet == self.bad_diet) else 0.1
            judgments.append(
                Judgment(recipe.recipe_id, q.question_id, "decider", self.version, run_id, "yes", p)
            )
        return JudgeResult(judgments, [])


def _fill_sheet(sheet) -> int:
    """Answer every question as the truth is (the fixture's diets), grade every topic 3; returns the count."""
    import re
    import tomllib

    text = sheet.read_text(encoding="utf-8")
    items = tomllib.loads(text)["item"]
    lines = text.splitlines()
    index = 0
    answered = 0
    for number, line in enumerate(lines):
        if not line.startswith("answers = "):
            continue
        item = items[index]
        index += 1
        recipe_id = int(item["title"].split()[1])
        parts = []
        for question_id in item["answers"]:
            if question_id.startswith("topic:"):
                value = "3"
            else:
                diet = question_id.split(":", 1)[1]
                value = "yes" if recipe_id % LACKING[diet] != 0 else "no"
            parts.append(f'"{question_id}" = "{value}"')
            answered += 1
        lines[number] = "answers = { " + ", ".join(parts) + " }"
    assert index == len(items)
    sheet.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert re.search(r'= ""', sheet.read_text(encoding="utf-8")) is None
    return answered


def _label_flow(eval_conn, tmp_path, monkeypatch, pg_url, *, bad_diet: str | None = None):
    from recipes_rag.eval.judges import commands

    guide, notes = _sample_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    llm = _FakeLlm()
    decider = _RuleDecider(bad_diet)
    monkeypatch.setattr(
        commands,
        "FACTORIES",
        commands.Factories(
            decider=lambda settings, version: decider,
            claude=lambda settings: llm,
            bedrock=lambda settings: pytest.fail("no Bedrock here"),
        ),
    )
    assert _validate(tmp_path, guide, "sample", "--n", "30", "--seed", "3", "--notes", notes) == 0
    sheet = tmp_path / "data" / "eval" / "sheets" / "labels_stage1.toml"
    return guide, sheet, llm


def _label_count(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT count(*) FROM eval.labels").fetchone()
    return int(row[0]) if row else 0


def test_label_import_stores_each_answer_with_its_stratum_and_probability_and_is_idempotent(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, sheet, _ = _label_flow(eval_conn, tmp_path, monkeypatch, pg_url)
    answered = _fill_sheet(sheet)
    assert _validate(tmp_path, guide, "import", "--labeller", "ada") == 0
    assert _label_count(eval_conn) == answered
    row = eval_conn.execute(
        "SELECT labeller, guide_version, stage, query_id, stratum, selection_probability, sheet"
        " FROM eval.labels LIMIT 1"
    ).fetchone()
    assert row is not None
    assert row[0] == "ada"
    assert (row[1], row[2], row[3]) == (2, "stage1", "dev-feasible-01")
    assert row[4]
    assert 0 < row[5] <= 1
    assert row[6] == "labels_stage1.toml"
    assert _validate(tmp_path, guide, "import", "--labeller", "ada") == 0
    assert _label_count(eval_conn) == answered  # a second import changes nothing


def test_a_half_labelled_sheet_imports_only_the_answered_questions(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, _sheet, _ = _label_flow(eval_conn, tmp_path, monkeypatch, pg_url)
    assert _validate(tmp_path, guide, "import") == 0
    assert _label_count(eval_conn) == 0  # nothing answered yet


def test_a_bad_answer_is_rejected_naming_the_item_and_the_field(
    eval_conn: psycopg.Connection,
    pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    guide, sheet, _ = _label_flow(eval_conn, tmp_path, monkeypatch, pg_url)
    text = sheet.read_text(encoding="utf-8")
    sheet.write_text(text.replace('"diet:vegan" = ""', '"diet:vegan" = "maybe"', 1), encoding="utf-8")
    with caplog.at_level(logging.ERROR):
        assert _validate(tmp_path, guide, "import") == 2
    message = " ".join(r.getMessage() for r in caplog.records)
    assert "answers" in message
    assert "diet:vegan" in message
    assert "maybe" in message
    assert _label_count(eval_conn) == 0


def test_a_topic_grade_outside_zero_to_three_and_a_diet_grade_are_rejected(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, sheet, _ = _label_flow(eval_conn, tmp_path, monkeypatch, pg_url)
    original = sheet.read_text(encoding="utf-8")
    sheet.write_text(
        original.replace('"topic:dev-feasible-01" = ""', '"topic:dev-feasible-01" = "yes"', 1),
        encoding="utf-8",
    )
    assert _validate(tmp_path, guide, "import") == 2
    sheet.write_text(original.replace('"diet:vegan" = ""', '"diet:vegan" = "3"', 1), encoding="utf-8")
    assert _validate(tmp_path, guide, "import") == 2


def test_edited_read_only_text_is_rejected(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, sheet, _ = _label_flow(eval_conn, tmp_path, monkeypatch, pg_url)
    sheet.write_text(sheet.read_text(encoding="utf-8").replace("Recipe ", "Edited ", 1), encoding="utf-8")
    assert _validate(tmp_path, guide, "import") == 2


def test_a_sheet_built_for_another_guide_version_is_rejected(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import json

    guide, sheet, _ = _label_flow(eval_conn, tmp_path, monkeypatch, pg_url)
    _fill_sheet(sheet)
    meta_path = sheet.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["guide_version"] = 99
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert _validate(tmp_path, guide, "import") == 2
    assert _label_count(eval_conn) == 0


def test_thresholds_for_a_judge_that_agrees_with_the_author(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import tomllib

    guide, sheet, _ = _label_flow(eval_conn, tmp_path, monkeypatch, pg_url)
    _fill_sheet(sheet)
    assert _validate(tmp_path, guide, "import") == 0
    assert _validate(tmp_path, guide, "judge-labels") == 0
    assert _validate(tmp_path, guide, "thresholds") == 0
    loaded = tomllib.loads((tmp_path / "thresholds.toml").read_text(encoding="utf-8"))
    assert loaded["t_hi"] == pytest.approx(0.9)
    assert loaded["t_lo"] == pytest.approx(0.1)
    assert loaded["targets"] == {"satisfies": 0.95, "violates": 0.9, "topic_agreement_lower": 0.7}
    assert {d["judge"] for d in loaded["diet_judge"].values()} == {"decider"}
    assert loaded["topic_judge"]["pass"] is True
    assert loaded["labels_fingerprint"].startswith("sha256:")
    report = (tmp_path / "data" / "eval" / "reports" / "stage1.md").read_text(encoding="utf-8")
    assert "Stage-1 validation" in report
    assert "pass" in report.lower()


def test_a_diet_the_decider_gets_wrong_moves_to_the_llm(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import tomllib

    guide, sheet, _ = _label_flow(eval_conn, tmp_path, monkeypatch, pg_url, bad_diet="gluten_free")
    _fill_sheet(sheet)
    assert _validate(tmp_path, guide, "import") == 0
    assert _validate(tmp_path, guide, "judge-labels") == 0
    assert _validate(tmp_path, guide, "thresholds") == 0
    judges = tomllib.loads((tmp_path / "thresholds.toml").read_text(encoding="utf-8"))["diet_judge"]
    assert judges["gluten_free"]["judge"] == "llm"
    assert judges["vegan"]["judge"] == "decider"


def test_thresholds_exit_one_when_the_topic_judge_fails_and_two_without_labels(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, sheet, _llm = _label_flow(eval_conn, tmp_path, monkeypatch, pg_url)
    assert _validate(tmp_path, guide, "thresholds") == 2  # nothing imported yet
    answered = _fill_sheet(sheet)
    text = sheet.read_text(encoding="utf-8").replace(
        '"topic:dev-feasible-01" = "3"', '"topic:dev-feasible-01" = "0"'
    )
    sheet.write_text(text, encoding="utf-8")
    assert answered > 0
    assert _validate(tmp_path, guide, "import") == 0
    assert _validate(tmp_path, guide, "judge-labels") == 0
    assert _validate(tmp_path, guide, "thresholds") == 1  # the hand grades 0 against the judge's 3


def test_skip_violators_leaves_the_topic_of_violating_recipes_ungraded(
    eval_conn: psycopg.Connection,
    pg_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from recipes_rag.eval.toml_io import dump_toml

    guide, llm, _, _ = _judge_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    thresholds = tmp_path / "thresholds.toml"
    thresholds.write_text(dump_toml({"t_hi": 0.45, "t_lo": 0.38}), encoding="utf-8")
    assert _judge(guide, "--judge", "decider") == 0  # the fake Decider says P(yes) = 0.9 for every diet
    eval_conn.execute(
        "UPDATE eval.judgments SET confidence = 0.05 WHERE recipe_id = 2 AND question_id = 'diet:vegan'"
    )
    eval_conn.commit()
    with caplog.at_level(logging.INFO):
        assert _judge(guide, "--judge", "llm", "--skip-violators", "--thresholds", str(thresholds)) == 0
    assert llm.calls == 1  # recipe 2 violates the query, so its topic is not graded
    topics = eval_conn.execute("SELECT recipe_id FROM eval.judgments WHERE judge = 'llm'").fetchall()
    assert [r[0] for r in topics] == [1]
    assert any("skipping the topic of 1 recipes" in r.getMessage() for r in caplog.records)


def test_skip_violators_needs_the_thresholds_file(
    eval_conn: psycopg.Connection, pg_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    guide, llm, _, _ = _judge_setup(eval_conn, tmp_path, monkeypatch, pg_url)
    missing = tmp_path / "no-thresholds.toml"
    assert _judge(guide, "--judge", "llm", "--skip-violators", "--thresholds", str(missing)) == 2
    assert llm.calls == 0


def _replacement_sheet(tmp_path, proposals, replaces):
    from recipes_rag.eval.queries import commands

    path = tmp_path / "queries_dev_replace.toml"
    commands.export_proposals(
        path, proposals, seed=2, created_at="2026-11-14T10:00:00+00:00", replaces=replaces
    )
    path.write_text(
        path.read_text(encoding="utf-8").replace('approved = ""', "approved = true"), encoding="utf-8"
    )
    return path


def test_an_approved_replacement_marks_the_old_query_replaced(
    eval_conn: psycopg.Connection, dictionary: Dictionary, tmp_path
) -> None:
    from query_fixtures import complete_dev_proposals, make_proposal

    from recipes_rag.eval.queries.index import MemoryIndex

    records = _seed_ground_truth(eval_conn)
    index = MemoryIndex(records, dictionary)
    first = _import(
        eval_conn, dictionary, _sheet_with(tmp_path, complete_dev_proposals(index)), tmp_path / "q.json"
    )
    eval_conn.commit()
    assert first.problems == ()
    old = next(q for q in first.imported if q.constraints.topic == "dish a")
    new = make_proposal(index, "feasible", topic_kind="concrete", diets=(Diet.VEGAN,), topic="dish z")
    sheet = _replacement_sheet(tmp_path, [new], [old.query_id])
    second = _import(eval_conn, dictionary, sheet, tmp_path / "q.json")
    eval_conn.commit()
    assert [q.replaces for q in second.imported] == [old.query_id]
    rows = dict(eval_conn.execute("SELECT query_id, status FROM eval.queries").fetchall())
    assert rows[old.query_id] == "replaced"
    assert rows[second.imported[0].query_id] == "active"
    replaces = eval_conn.execute(
        "SELECT replaces FROM eval.queries WHERE query_id = %s", (second.imported[0].query_id,)
    ).fetchone()
    assert replaces == (old.query_id,)


def test_a_replacement_that_breaks_the_coverage_is_rejected_and_stores_nothing(
    eval_conn: psycopg.Connection, dictionary: Dictionary, tmp_path
) -> None:
    from query_fixtures import complete_dev_proposals, make_proposal

    from recipes_rag.errors import EvalInputError
    from recipes_rag.eval.queries.index import MemoryIndex

    records = _seed_ground_truth(eval_conn)
    index = MemoryIndex(records, dictionary)
    first = _import(
        eval_conn, dictionary, _sheet_with(tmp_path, complete_dev_proposals(index)), tmp_path / "q.json"
    )
    eval_conn.commit()
    only_dairy_free = next(q for q in first.imported if q.constraints.topic == "dish d")
    new = make_proposal(index, "feasible", topic_kind="concrete", diets=(Diet.VEGAN,), topic="dish z")
    sheet = _replacement_sheet(tmp_path, [new], [only_dairy_free.query_id])
    with pytest.raises(EvalInputError, match="dairy_free"):
        _import(eval_conn, dictionary, sheet, tmp_path / "q.json")
    eval_conn.rollback()
    statuses = {r[0] for r in eval_conn.execute("SELECT status FROM eval.queries").fetchall()}
    assert statuses == {"active"}
    assert eval_conn.execute("SELECT count(*) FROM eval.queries").fetchone() == (12,)


def test_the_empty_review_outcome_is_stored_per_recipe_and_is_idempotent(
    eval_conn: psycopg.Connection, dictionary: Dictionary, tmp_path
) -> None:
    from query_fixtures import complete_dev_proposals

    from recipes_rag.eval.queries.index import MemoryIndex

    records = _seed_ground_truth(eval_conn)
    imported = _import(
        eval_conn,
        dictionary,
        _sheet_with(tmp_path, complete_dev_proposals(MemoryIndex(records, dictionary))),
        tmp_path / "q.json",
    ).imported
    query_id = next(q.query_id for q in imported if q.kind == "empty")
    outcomes = {query_id: {1: False, 2: True}}
    assert store.write_empty_review(eval_conn, outcomes, sheet="empty_review_dev") == 2
    assert (
        store.write_empty_review(eval_conn, {query_id: {1: False, 2: False}}, sheet="empty_review_dev") == 2
    )
    eval_conn.commit()
    rows = eval_conn.execute(
        "SELECT recipe_id, match, sheet FROM eval.empty_review WHERE query_id = %s ORDER BY recipe_id",
        (query_id,),
    ).fetchall()
    assert rows == [(1, False, "empty_review_dev"), (2, False, "empty_review_dev")]  # the later answer wins
