"""`recipes-eval run` and `variants freeze` (T052): arguments, the test gate and exit codes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from reranker_env import fake_reranker_env

from recipes_rag.config import get_settings
from recipes_rag.errors import RecipesRagError, RerankerUnavailableError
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


RERANKED = ("v1", "v1_no_fts", "v1_no_filter", "v1_oracle")


class RunHarness:
    """`run_command` with the database, the models and the execution replaced; records what it asks for."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, load_fails: bool = False) -> None:
        self.built: list[tuple[str, ...]] = []
        self.plans: list[Any] = []
        self.preflights = 0
        self.load_fails = load_fails
        self.data_dir = tmp_path / "data"
        monkeypatch.setattr(commands, "assert_frozen", lambda settings: None)
        monkeypatch.setattr(commands.variant_freeze, "assert_test_gate", lambda *a, **k: {"number": 1})
        monkeypatch.setattr(commands, "_check_queries_loaded", lambda settings, ids: None)
        monkeypatch.setattr(commands, "_finish", lambda summary, settings, data_dir: True)

        def execute(plan: Any, deps: Any, sink: Any) -> Any:
            self.plans.append(plan)
            return None

        monkeypatch.setattr(commands, "execute", execute)

    def build(self, settings: Any, specs: Sequence[Any]) -> Any:
        self.built.append(tuple(s.name for s in specs))
        if self.load_fails and any(s.rerank for s in specs):
            raise RerankerUnavailableError("cannot load the reranker model: weights are missing")
        return SimpleNamespace(close=lambda: None, reranker_info=None, reranker=object())

    def preflight(self, settings: Any, models: Any) -> list[str]:
        self.preflights += 1
        return []

    def run(self, *argv: str) -> bool:
        args = parse(["--data-dir", str(self.data_dir), "run", *argv])
        return commands.run_command(
            args, get_settings(env_file=None), build=self.build, preflight_fn=self.preflight, git=FakeGit()
        )


def test_reranked_refused_when_check_fails_others_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC-2.1: a failing pre-flight refuses the reranked variants with its reason before any model is
    built; the other variants run. A passing check runs them."""
    fake_reranker_env(monkeypatch, usable=False)
    failing = RunHarness(monkeypatch, tmp_path)
    assert failing.run("--split", "dev", "--variant", "v1", "--variant", "v1_no_rerank")
    (plan,) = failing.plans
    assert plan.variants == ("v1_no_rerank",)
    assert "cuda" in plan.refused["v1"].lower()
    assert failing.built == [("v1_no_rerank",)]

    fake_reranker_env(monkeypatch, usable=True)
    passing = RunHarness(monkeypatch, tmp_path)
    assert passing.run("--split", "dev", "--variant", "v1", "--variant", "v1_no_rerank")
    assert passing.plans[0].variants == ("v1", "v1_no_rerank")
    assert dict(passing.plans[0].refused) == {}


def test_dev_run_all_refused_exits_nonzero_no_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """AC-2.2: a dev run whose every variant is refused fails with the reasons, builds nothing and
    writes nothing."""
    fake_reranker_env(monkeypatch, usable=False)
    harness = RunHarness(monkeypatch, tmp_path)
    with caplog.at_level("WARNING"):
        ok = harness.run("--split", "dev", "--variant", "v1", "--variant", "v1_oracle")
    assert ok is False
    assert "cuda" in caplog.text.lower()
    assert (harness.built, harness.plans, harness.preflights) == ([], [], 0)
    assert not harness.data_dir.exists()


def test_test_run_refused_before_model_call_when_check_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC-2.3: a test run with a failing pre-flight is refused as a whole before any model call."""
    fake_reranker_env(monkeypatch, usable=False)
    harness = RunHarness(monkeypatch, tmp_path)
    with pytest.raises(RecipesRagError, match=r"(?i)cuda"):
        harness.run("--split", "test", "--variant", "v1", "--variant", "v0_bge")
    assert (harness.built, harness.plans, harness.preflights) == ([], [], 0)


def test_load_failure_refuses_reranked_on_dev_and_whole_test_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC-2.7 (D-17): the check passes but the model does not load: dev refuses only the reranked
    variants with that reason; a test run is refused as a whole."""
    fake_reranker_env(monkeypatch, usable=True)
    dev = RunHarness(monkeypatch, tmp_path, load_fails=True)
    assert dev.run("--split", "dev", "--variant", "v1", "--variant", "v1_no_rerank")
    (plan,) = dev.plans
    assert plan.variants == ("v1_no_rerank",)
    assert "weights are missing" in plan.refused["v1"]

    test_run = RunHarness(monkeypatch, tmp_path, load_fails=True)
    with pytest.raises(RecipesRagError, match="weights are missing"):
        test_run.run("--split", "test", "--variant", "v1", "--variant", "v0_bge")
    assert test_run.plans == []


def test_a_resume_with_nothing_pending_and_refused_variants_fails_with_the_reasons(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake_reranker_env(monkeypatch, usable=False)
    harness = RunHarness(monkeypatch, tmp_path)
    _, queries = commands.files.read_queries_file(commands.paths.QUERIES_PATH)
    done = {(q.query_id, "v1_no_rerank") for q in queries if q.split == "dev"}
    monkeypatch.setattr(commands, "connect", lambda settings: nullcontext())
    monkeypatch.setattr(commands, "stored_pairs", lambda conn, run_id: done)
    with caplog.at_level("INFO"):
        ok = harness.run(
            "--split", "dev", "--variant", "v1", "--variant", "v1_no_rerank", "--resume", "dev-x"
        )
    assert ok is False
    assert "every selected pair has a stored result" not in caplog.text
    (error,) = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert "v1: " in error
    assert "cuda" in error.lower()
    assert (harness.built, harness.plans) == ([], [])


def test_a_test_run_without_a_built_reranker_is_refused_before_any_query(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """D-17: the check passed, but the dependencies came without a reranker."""
    fake_reranker_env(monkeypatch, usable=True)
    harness = RunHarness(monkeypatch, tmp_path)
    closed: list[bool] = []
    monkeypatch.setattr(
        harness, "build", lambda s, specs: SimpleNamespace(close=lambda: closed.append(True), reranker=None)
    )
    with pytest.raises(RerankerUnavailableError, match="no reranker was built"):
        harness.run("--split", "test", "--variant", "v1", "--variant", "v0_bge")
    assert harness.plans == []
    assert closed == [True]


def _store(monkeypatch: pytest.MonkeyPatch, split: str, *variants: str) -> None:
    """Every pair of `split` for `variants` already has a stored result."""
    _, queries = commands.files.read_queries_file(commands.paths.QUERIES_PATH)
    done = {(q.query_id, v) for q in queries if q.split == split for v in variants}
    monkeypatch.setattr(commands, "connect", lambda settings: nullcontext())
    monkeypatch.setattr(commands, "stored_pairs", lambda conn, run_id: done)


def test_a_resume_with_every_pair_stored_succeeds_without_a_usable_reranker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_reranker_env(monkeypatch, usable=False)
    harness = RunHarness(monkeypatch, tmp_path)
    _store(monkeypatch, "dev", "v1", "v1_no_rerank")
    assert harness.run("--split", "dev", "--variant", "v1", "--variant", "v1_no_rerank", "--resume", "dev-x")
    assert harness.run("--split", "dev", "--variant", "v1", "--resume", "dev-x")
    assert (harness.built, harness.plans) == ([], [])


@pytest.mark.parametrize("split", ["dev", "test"])
@pytest.mark.parametrize("usable", [False, True])
def test_a_resume_with_stored_reranked_pairs_runs_the_rest_without_the_reranker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, split: str, usable: bool
) -> None:
    fake_reranker_env(monkeypatch, usable=usable)
    harness = RunHarness(monkeypatch, tmp_path, load_fails=True)
    _store(monkeypatch, split, "v1")
    assert harness.run("--split", split, "--variant", "v1", "--variant", "v0_bge", "--resume", f"{split}-x")
    (plan,) = harness.plans
    assert dict(plan.refused) == {}
    assert plan.pending_variants == ("v0_bge",)
    assert harness.built == [("v0_bge",)]
