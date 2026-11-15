"""`recipes-eval report results`: arguments, split rule, exit codes and what gets written (T073)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from report_fixtures import report_inputs

from recipes_rag.config import get_settings
from recipes_rag.dictionary import Dictionary
from recipes_rag.eval import cli
from recipes_rag.eval.metrics import commands


@pytest.fixture(autouse=True)
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr("recipes_rag.eval.cli.get_settings", lambda: get_settings(env_file=None))
    monkeypatch.setattr(commands, "assert_frozen", lambda settings: None)


def parse(argv: list[str]) -> argparse.Namespace:
    return cli.build_parser().parse_args(argv)


def test_the_report_command_takes_a_run_and_repeatable_with_runs() -> None:
    args = parse(
        ["report", "results", "--run", "test-a", "--with", "test-b", "--with", "test-c", "--allow-incomplete"]
    )
    assert (args.run_id, args.with_runs, args.allow_incomplete) == ("test-a", ["test-b", "test-c"], True)
    assert args.run is commands.results_command


def test_the_set_report_still_runs_without_a_subcommand() -> None:
    args = parse(["report"])
    assert args.run.__name__ == "run_report"


def test_a_run_is_required() -> None:
    with pytest.raises(SystemExit) as info:
        parse(["report", "results"])
    assert info.value.code == 2


def test_a_with_run_of_another_split_exits_two_before_reading_anything(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(commands.data, "load_inputs", lambda *a, **k: pytest.fail("nothing may be read"))
    with caplog.at_level("ERROR"):
        code = cli.main(["report", "results", "--run", "test-a", "--with", "dev-b"])
    assert code == 2
    assert "split" in caplog.text


def test_a_run_id_without_a_split_prefix_exits_two(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("ERROR"):
        assert cli.main(["report", "results", "--run", "nonsense"]) == 2


def _fake_loader(dictionary: Dictionary, **overrides: Any) -> Any:
    def load(*args: Any, **kwargs: Any) -> Any:
        return report_inputs(dictionary, **overrides)

    return load


def test_a_clean_run_writes_the_full_report_and_the_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dictionary: Dictionary
) -> None:
    monkeypatch.setattr(commands.data, "load_inputs", _fake_loader(dictionary))
    monkeypatch.setattr(commands, "SUMMARY_DIR", tmp_path / "results")
    code = cli.main(
        ["--data-dir", str(tmp_path / "data"), "report", "results", "--run", "test-aaaa1111-bbbb2222"]
    )
    assert code == 0
    assert (tmp_path / "results" / "test-aaaa1111-bbbb2222.json").is_file()
    assert (tmp_path / "results" / "test-aaaa1111-bbbb2222.md").is_file()
    assert list((tmp_path / "data").rglob("results_test-aaaa1111-bbbb2222.md"))


def test_a_title_in_the_summary_aborts_with_exit_one_and_writes_no_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dictionary: Dictionary, caplog: pytest.LogCaptureFixture
) -> None:
    leaking = report_inputs(dictionary)
    leaking = replace(leaking, titles={**leaking.titles, 999: "dev runs"})  # a note says "dev runs"
    monkeypatch.setattr(commands.data, "load_inputs", lambda *a, **k: leaking)
    monkeypatch.setattr(commands, "SUMMARY_DIR", tmp_path / "results")
    with caplog.at_level("ERROR"):
        code = cli.main(
            ["--data-dir", str(tmp_path / "data"), "report", "results", "--run", "test-aaaa1111-bbbb2222"]
        )
    assert code == 1
    assert not (tmp_path / "results").exists()
    assert "recipe" in caplog.text
