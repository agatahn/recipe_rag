"""`recipes-eval run` and `variants freeze` (T052): arguments, the test gate and exit codes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

import pytest

from recipes_rag.config import get_settings
from recipes_rag.eval import cli
from recipes_rag.eval.runs import commands, freeze


class FakeGit:
    def __call__(self, args: Sequence[str]) -> str:
        if args[0] == "status":
            return ""
        return "abc1234\n"


@pytest.fixture(autouse=True)
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr("recipes_rag.eval.cli.get_settings", lambda: get_settings(env_file=None))


def parse(argv: list[str]) -> argparse.Namespace:
    return cli.build_parser().parse_args(argv)


def test_run_arguments() -> None:
    args = parse(["run", "--split", "dev", "--variant", "v0_bge", "--variant", "v1_no_rerank", "--query",
                  "dev-feasible-01", "--concurrency", "2", "--resume", "dev-x"])  # fmt: skip
    assert (args.split, args.variant, args.query, args.concurrency, args.resume) == (
        "dev", ["v0_bge", "v1_no_rerank"], ["dev-feasible-01"], 2, "dev-x",
    )  # fmt: skip


def test_run_needs_a_split_and_a_known_variant() -> None:
    for argv in (["run"], ["run", "--split", "dev", "--variant", "v9"], ["run", "--split", "prod"]):
        with pytest.raises(SystemExit) as info:
            parse(argv)
        assert info.value.code == 2


def test_variants_freeze_arguments() -> None:
    assert parse(["variants", "freeze", "--reason", "first"]).reason == "first"
    assert parse(["variants", "freeze", "--check"]).check is True


def test_a_freeze_without_a_reason_exits_one() -> None:
    assert cli.main(["variants", "freeze"]) == 1


def test_the_test_gate_refuses_before_any_call_with_exit_two(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    called: list[str] = []
    monkeypatch.setattr(commands, "assert_frozen", lambda settings: None)
    monkeypatch.setattr(freeze, "default_git", FakeGit())
    monkeypatch.setattr(freeze, "VARIANT_FREEZE_PATH", freeze.VARIANT_FREEZE_PATH.with_name("none.toml"))
    monkeypatch.setattr(
        freeze, "read_variant_freeze", lambda *a, **k: None
    )  # the repository has a record now
    monkeypatch.setattr(commands.variant_freeze, "default_git", FakeGit())

    def fail(*args: Any, **kwargs: Any) -> None:
        called.append("called")

    monkeypatch.setattr(commands, "preflight", fail)
    monkeypatch.setattr(commands, "build_deps", fail)
    with caplog.at_level("ERROR"):
        code = cli.main(["run", "--split", "test"])
    assert code == 2
    assert called == []
    assert "not frozen" in caplog.text


def test_test_runs_reject_query_and_concurrency_with_exit_two(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(commands.variant_freeze, "default_git", FakeGit())
    monkeypatch.setattr(commands, "assert_frozen", lambda settings: None)
    monkeypatch.setattr(commands.variant_freeze, "assert_test_gate", lambda *a, **k: {"number": 1})
    assert cli.main(["run", "--split", "test", "--concurrency", "2"]) == 2


def test_the_freeze_check_without_a_record_exits_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(commands.variant_freeze, "read_variant_freeze", lambda *a, **k: None)
    assert cli.main(["variants", "freeze", "--check"]) == 1


def test_a_test_run_defaults_to_the_frozen_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    record = {"variants": ["v0_bge", "v1_no_rerank"]}
    monkeypatch.setattr(commands.variant_freeze, "read_variant_freeze", lambda *a, **k: record)
    args = parse(["run", "--split", "test"])
    assert commands._default_variants(args) == ("v0_bge", "v1_no_rerank")  # pyright: ignore[reportPrivateUsage]
    explicit = parse(["run", "--split", "test", "--variant", "v0_titan"])
    assert commands._default_variants(explicit) == ("v0_titan",)  # pyright: ignore[reportPrivateUsage]


def test_a_dev_run_still_defaults_to_every_variant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        commands.variant_freeze, "read_variant_freeze", lambda *a, **k: {"variants": ["v0_bge"]}
    )
    names = commands._default_variants(parse(["run", "--split", "dev"]))  # pyright: ignore[reportPrivateUsage]
    assert len(names) == 8
