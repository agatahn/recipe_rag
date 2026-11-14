"""The freeze record: fingerprints, numbering, the check and who may run on the test split (T094)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from test_judging_plan import _query

from recipes_rag.errors import EvalInputError
from recipes_rag.eval.freeze import (
    PRIMARY_COMPARISONS,
    FreezeInputs,
    FreezePaths,
    check_freeze,
    eligibility_problems,
    next_number,
    read_freeze,
    write_freeze,
)

FILES = ("queries.json", "guide.toml", "thresholds.toml", "topics.toml", "templates.toml", "dictionary.toml")


@pytest.fixture
def paths(tmp_path: Path) -> FreezePaths:
    for name in FILES:
        (tmp_path / name).write_text(f"content of {name}\n", encoding="utf-8")
    return FreezePaths(*(tmp_path / name for name in FILES))


def _inputs(paths: FreezePaths, **overrides) -> FreezeInputs:
    values = {
        "paths": paths,
        "ground_truth": "sha256:gt",
        "judge_versions": {"decider": ["decider|a"], "llm": ["llm|claude_code", "llm|bedrock"]},
        "diet_judge": {"vegan": "decider", "gluten_free": "decider"},
    }
    return FreezeInputs(**{**values, **overrides})


def test_the_record_holds_every_fingerprint_the_versions_and_both_comparisons(
    paths: FreezePaths, tmp_path: Path
) -> None:
    target = tmp_path / "freeze.toml"
    write_freeze(
        target, _inputs(paths), reason="initial freeze", number=1, created_at="2026-11-14T12:00:00+00:00"
    )
    data = tomllib.loads(target.read_text(encoding="utf-8"))
    assert data["number"] == 1
    assert data["reason"] == "initial freeze"
    assert data["git_tag"] == "eval-freeze-1"
    assert set(data["fingerprints"]) == {
        "queries",
        "guide",
        "thresholds",
        "topics",
        "templates",
        "dictionary",
        "ground_truth",
    }
    assert data["fingerprints"]["ground_truth"] == "sha256:gt"
    assert data["judge_versions"]["llm"] == ["llm|claude_code", "llm|bedrock"]
    assert data["diet_judge"]["vegan"] == "decider"
    assert [c["id"] for c in data["primary_comparisons"]] == ["G1", "G2"]


def test_the_primary_comparisons_are_g1_and_g2_of_dp_015() -> None:
    g1, g2 = PRIMARY_COMPARISONS
    assert (g1["variants"], g1["expected"]) == (["v1", "v0_titan"], "v1 > v0_titan")
    assert "P@10" in g1["metric"]
    assert (g2["variants"], g2["expected"]) == (["v1", "v1_no_filter"], "v1 < v1_no_filter")
    assert "violations@10" in g2["metric"]
    assert g1["population"] == g2["population"] == "test split, feasible"


def test_check_passes_on_unchanged_inputs(paths: FreezePaths, tmp_path: Path) -> None:
    target = tmp_path / "freeze.toml"
    write_freeze(target, _inputs(paths), reason="r", number=1)
    assert check_freeze(read_freeze(target), _inputs(paths)) == []


@pytest.mark.parametrize("name", ["queries", "guide", "thresholds", "topics", "templates", "dictionary"])
def test_editing_any_one_file_fails_the_check_and_names_it(
    paths: FreezePaths, tmp_path: Path, name: str
) -> None:
    target = tmp_path / "freeze.toml"
    write_freeze(target, _inputs(paths), reason="r", number=1)
    file = {
        "queries": "queries.json",
        "guide": "guide.toml",
        "thresholds": "thresholds.toml",
        "topics": "topics.toml",
        "templates": "templates.toml",
        "dictionary": "dictionary.toml",
    }[name]
    (tmp_path / file).write_text("edited\n", encoding="utf-8")
    problems = check_freeze(read_freeze(target), _inputs(paths))
    assert len(problems) == 1
    assert name in problems[0]


def test_a_changed_ground_truth_row_a_judge_version_or_a_diet_judge_fails_the_check(
    paths: FreezePaths, tmp_path: Path
) -> None:
    target = tmp_path / "freeze.toml"
    write_freeze(target, _inputs(paths), reason="r", number=1)
    record = read_freeze(target)
    assert "ground_truth" in "".join(check_freeze(record, _inputs(paths, ground_truth="sha256:other")))
    versions = {"decider": ["decider|b"], "llm": ["llm|claude_code", "llm|bedrock"]}
    assert "judge version" in "".join(check_freeze(record, _inputs(paths, judge_versions=versions)))
    assert "diet judge" in "".join(
        check_freeze(record, _inputs(paths, diet_judge={"vegan": "llm", "gluten_free": "decider"}))
    )


def test_line_endings_do_not_change_a_file_fingerprint(paths: FreezePaths, tmp_path: Path) -> None:
    target = tmp_path / "freeze.toml"
    write_freeze(target, _inputs(paths), reason="r", number=1)
    (tmp_path / "queries.json").write_bytes(b"content of queries.json\r\n")
    assert check_freeze(read_freeze(target), _inputs(paths)) == []


def test_numbers_count_up_from_one(paths: FreezePaths, tmp_path: Path) -> None:
    target = tmp_path / "freeze.toml"
    assert next_number(target) == 1
    write_freeze(target, _inputs(paths), reason="first", number=next_number(target))
    assert next_number(target) == 2
    write_freeze(target, _inputs(paths), reason="second", number=next_number(target))
    assert read_freeze(target)["git_tag"] == "eval-freeze-2"


def test_a_reason_is_required(paths: FreezePaths, tmp_path: Path) -> None:
    with pytest.raises(EvalInputError, match="reason"):
        write_freeze(tmp_path / "freeze.toml", _inputs(paths), reason="  ", number=1)


# --- who may be frozen ----------------------------------------------------------------------------------


def _test_query(number: int, kind: str = "feasible", **kwargs):
    query = _query(f"dev-{kind}-{number:02d}", kind=kind).model_copy(update={"split": "test"})
    return query.model_copy(update={"query_id": f"test-{kind}-{number:02d}", **kwargs})


def test_a_feasible_query_without_supply_or_an_unreviewed_empty_query_blocks_the_freeze() -> None:
    queries = [
        _test_query(1, supply_d=12),
        _test_query(2, supply_d=None),
        _test_query(1, kind="empty"),
        _test_query(2, kind="empty"),
    ]
    problems = eligibility_problems(queries, reviewed_empty={"test-empty-01"})
    assert [p for p in problems if "test-feasible-02" in p]
    assert [p for p in problems if "test-empty-02" in p]
    assert not [p for p in problems if "test-feasible-01" in p or "test-empty-01" in p]


def test_low_supply_does_not_block_the_freeze() -> None:
    assert eligibility_problems([_test_query(1, supply_d=2)], reviewed_empty=set()) == []


def test_replaced_queries_and_the_dev_split_are_not_checked() -> None:
    queries = [
        _test_query(1, supply_d=None, status="replaced"),
        _query("dev-feasible-01").model_copy(update={"supply_d": None}),
    ]
    assert eligibility_problems(queries, reviewed_empty=set()) == []
