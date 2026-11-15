"""Judging what the variants returned (T059): rows of the `results` source and the command's rules."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
from test_guide import _guide_text
from test_judging_plan import _query

from recipes_rag.config import get_settings
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import cli
from recipes_rag.eval.guide import Guide, load_guide
from recipes_rag.eval.judges import commands
from recipes_rag.eval.judges.pairs import TOPIC_SOURCES, PoolRow, build_plan, without_contradictions


@pytest.fixture
def guide(tmp_path: Path) -> Guide:
    path = tmp_path / "guide.toml"
    path.write_text(_guide_text(), encoding="utf-8")
    return load_guide(path)


def test_results_are_a_topic_source() -> None:
    assert "results" in TOPIC_SOURCES


def test_a_returned_recipe_gets_the_constraint_questions_and_a_topic_task(
    guide: Guide, dictionary: Dictionary
) -> None:
    query = _query("dev-feasible-01", diets=(Diet.VEGAN,))
    plan = build_plan([query], [PoolRow("dev-feasible-01", "results", 42)], dictionary, guide)
    assert {q.question_id for q in plan.recipe_questions[42]} == {"diet:vegan"}
    assert [(t.recipe_id, t.kind, t.query_id) for t in plan.llm_tasks] == [(42, "topic", "dev-feasible-01")]


def test_no_topic_task_for_empty_or_contradiction_queries(guide: Guide, dictionary: Dictionary) -> None:
    query = _query("dev-empty-01", kind="empty")
    plan = build_plan([query], [PoolRow("dev-empty-01", "results", 7)], dictionary, guide)
    assert plan.llm_tasks == []
    assert plan.recipe_questions[7]


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr("recipes_rag.eval.cli.get_settings", lambda: get_settings(env_file=None))


@pytest.mark.parametrize(
    "extra",
    [
        ["--source", "reference"],
        ["--depth", "50"],
        ["--skip-violators"],
        ["--query", "dev-feasible-01"],
        ["--split", "dev"],
    ],
)
def test_results_cannot_be_combined_with_pool_options(
    env: None, extra: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("ERROR"):
        code = cli.main(["judge", "run", "--judge", "decider", "--results", "dev-x", *extra])
    assert code == 2
    assert "--results cannot be combined" in caplog.text


def test_the_command_checks_the_freeze_before_anything_else(
    env: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def not_frozen(settings: object) -> None:
        raise EvalInputError("the test set is not frozen")

    monkeypatch.setattr("recipes_rag.eval.freeze.assert_frozen", not_frozen)
    monkeypatch.setattr(commands, "connect", lambda s: pytest.fail("the database must not be touched"))
    with caplog.at_level("ERROR"):
        assert cli.main(["judge", "run", "--judge", "decider", "--results", "dev-x"]) == 2
    assert "not frozen" in caplog.text


def test_the_results_option_is_repeatable() -> None:
    args = cli.build_parser().parse_args(
        ["judge", "run", "--judge", "llm", "--results", "dev-a", "--results", "dev-b"]
    )
    assert isinstance(args, argparse.Namespace)
    assert args.results == ["dev-a", "dev-b"]


def test_returned_recipes_of_contradiction_queries_are_not_judged() -> None:
    queries = [
        _query("dev-feasible-01"),
        _query("dev-feasible-09").model_copy(
            update={
                "query_id": "dev-contradiction-01",
                "kind": "contradiction",
                "candidate_count": None,
                "topic_kind": None,
            }
        ),
        _query("dev-empty-01", kind="empty"),
    ]
    rows = [PoolRow(q.query_id, "results", n) for n, q in enumerate(queries, 1)]
    kept, skipped = without_contradictions(rows, queries)
    assert [r.query_id for r in kept] == ["dev-feasible-01", "dev-empty-01"]
    assert skipped == 1
