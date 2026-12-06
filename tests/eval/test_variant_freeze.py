"""The variant freeze and the test gate (T047, T048)."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from reranker_env import fake_reranker_env

from recipes_rag.config import Settings, get_settings
from recipes_rag.errors import EvalInputError, VariantConfigError
from recipes_rag.eval.runs import freeze as freeze_module
from recipes_rag.eval.runs.freeze import (
    PIPELINE_PATHS,
    assert_test_gate,
    available_variants,
    current_fingerprint,
    current_variant_fingerprints,
    differences,
    dirty_paths,
    find_dev_runs,
    pipeline_hash,
    write_variant_freeze,
)
from recipes_rag.variants import config as variant_config_module
from recipes_rag.variants.registry import VARIANTS

FREE = ["v0_bge", "v0_titan", "v0_qwen", "v1_no_rerank"]


class FakeGit:
    def __init__(self) -> None:
        self.trees = {p: f"tree-{i}" for i, p in enumerate(PIPELINE_PATHS)}
        self.dirty: list[str] = []

    def __call__(self, args: Sequence[str]) -> str:
        if args[0] == "rev-parse" and args[1] == "--short":
            return "abc1234\n"
        if args[0] == "rev-parse":
            return self.trees[args[1].removeprefix("HEAD:")] + "\n"
        if args[0] == "status":
            return "".join(f" M {p}\n" for p in self.dirty)
        raise AssertionError(args)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr(variant_config_module, "cached_revision", lambda model_id: "rev")
    fake_reranker_env(monkeypatch, usable=False)  # the freeze tests never depend on a real GPU
    return get_settings(env_file=None)


def write_dev_run(
    reports: Path,
    fingerprint: str,
    stamp: str,
    variants: Sequence[str],
    *,
    failed: int = 0,
    pending: int = 0,
    variant_fingerprints: dict[str, str] | None = None,
) -> str:
    run_id = f"dev-{fingerprint[:8]}-abc1234-{stamp}"
    counts = {v: {"ok": 12 - failed - pending, "failed": failed, "pending": pending} for v in variants}
    body: dict[str, object] = {"run_id": run_id, "split": "dev", "fingerprint": fingerprint, "counts": counts}
    if variant_fingerprints is not None:
        body["variant_fingerprints"] = variant_fingerprints
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"run_{run_id}.json").write_text(json.dumps(body), encoding="utf-8")
    return run_id


def test_the_pipeline_hash_follows_the_committed_trees() -> None:
    git = FakeGit()
    first = pipeline_hash(git)
    assert first == pipeline_hash(git)
    git.trees["sql"] = "changed"
    assert pipeline_hash(git) != first


def test_dirty_paths_are_listed() -> None:
    git = FakeGit()
    assert dirty_paths(git) == []
    git.dirty = ["src/recipes_rag/core/pipeline.py"]
    assert dirty_paths(git) == ["src/recipes_rag/core/pipeline.py"]


def test_available_variants_from_local_check(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-4.3: reranked variants are available exactly when the local reranker passes its pre-flight."""
    assert available_variants(settings) == tuple(FREE)  # the fixture's check fails
    fake_reranker_env(monkeypatch, usable=True)
    assert available_variants(settings) == tuple(VARIANTS)


def test_find_dev_runs_takes_the_latest_complete_run_under_the_fingerprint(tmp_path: Path) -> None:
    write_dev_run(tmp_path, "f" * 64, "20261119T100000Z", FREE)
    latest = write_dev_run(tmp_path, "f" * 64, "20261119T110000Z", FREE)
    write_dev_run(tmp_path, "e" * 64, "20261119T120000Z", FREE)  # another configuration
    write_dev_run(tmp_path, "f" * 64, "20261119T130000Z", ["v0_bge"], failed=1)  # incomplete
    found = find_dev_runs(tmp_path, "f" * 64, FREE, expected_pairs=12)
    assert found["v0_titan"] == latest
    assert found["v0_bge"] == latest  # the later failed run does not replace a complete one


def freeze_args(settings: Settings, tmp_path: Path, git: FakeGit) -> dict[str, object]:
    return {
        "expected_queries": 12, "reports_dir": tmp_path / "reports", "path": tmp_path / "vf.toml", "git": git,
        "now": datetime(2026, 11, 20, 10, 0, tzinfo=UTC),
    }  # fmt: skip


def test_freeze_refuses_without_complete_dev_runs(settings: Settings, tmp_path: Path) -> None:
    write_dev_run(tmp_path / "reports", current_fingerprint(settings), "20261119T100000Z", FREE[:2])
    with pytest.raises(VariantConfigError, match="v0_qwen"):
        write_variant_freeze(settings, "first", **freeze_args(settings, tmp_path, FakeGit()))  # pyright: ignore[reportArgumentType]


def test_freeze_refuses_dirty_paths_and_missing_reason(settings: Settings, tmp_path: Path) -> None:
    git = FakeGit()
    git.dirty = ["sql/schema.sql"]
    with pytest.raises(VariantConfigError, match="uncommitted"):
        write_variant_freeze(settings, "first", **freeze_args(settings, tmp_path, git))  # pyright: ignore[reportArgumentType]
    with pytest.raises(VariantConfigError, match="reason"):
        write_variant_freeze(settings, " ", **freeze_args(settings, tmp_path, FakeGit()))  # pyright: ignore[reportArgumentType]


def make_freeze(settings: Settings, tmp_path: Path, git: FakeGit) -> dict[str, object]:
    runs = write_dev_run(tmp_path / "reports", current_fingerprint(settings), "20261119T100000Z", FREE)
    path = write_variant_freeze(settings, "first variant freeze", **freeze_args(settings, tmp_path, git))  # pyright: ignore[reportArgumentType]
    record = tomllib.loads(path.read_text(encoding="utf-8"))
    record["_run"] = runs
    return record


def test_the_record_has_the_contract_fields(settings: Settings, tmp_path: Path) -> None:
    record = make_freeze(settings, tmp_path, FakeGit())
    assert record["number"] == 1
    assert record["git_tag"] == "variants-freeze-1"
    assert record["git_sha"] == "abc1234"
    assert record["fingerprint"] == current_fingerprint(settings)
    assert record["variants"] == FREE
    assert set(record["dev_runs"]) == set(FREE)  # pyright: ignore[reportArgumentType]
    assert "answer_model_id" in record["config"]  # pyright: ignore[reportOperatorIssue]
    assert record["created_at"].startswith("2026-11-20")  # pyright: ignore[reportAttributeAccessIssue]


def test_a_second_freeze_gets_the_next_number(settings: Settings, tmp_path: Path) -> None:
    make_freeze(settings, tmp_path, FakeGit())
    path = write_variant_freeze(settings, "second", **freeze_args(settings, tmp_path, FakeGit()))  # pyright: ignore[reportArgumentType]
    assert tomllib.loads(path.read_text(encoding="utf-8"))["number"] == 2


def gate(settings: Settings, tmp_path: Path, git: FakeGit, variants: Sequence[str] = ("v0_bge",), **kwargs):
    return assert_test_gate(
        settings, variants, assert_eval_frozen=kwargs.pop("frozen", lambda s: None),
        path=tmp_path / "vf.toml", git=git, **kwargs,
    )  # fmt: skip


def test_the_gate_passes_when_everything_matches(settings: Settings, tmp_path: Path) -> None:
    git = FakeGit()
    make_freeze(settings, tmp_path, git)
    assert gate(settings, tmp_path, git)["number"] == 1


def test_the_gate_passes_when_only_eval_or_docs_changed(settings: Settings, tmp_path: Path) -> None:
    git = FakeGit()
    make_freeze(settings, tmp_path, git)
    git.dirty = []  # eval/ and docs/ are outside the pipeline paths, so git reports nothing for them
    assert gate(settings, tmp_path, git)


def test_the_gate_refuses_an_unfrozen_test_set(settings: Settings, tmp_path: Path) -> None:
    def not_frozen(_: Settings) -> None:
        raise EvalInputError("the test set is not frozen")

    with pytest.raises(EvalInputError):
        gate(settings, tmp_path, FakeGit(), frozen=not_frozen)


def test_the_gate_refuses_a_missing_record(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(VariantConfigError, match="not frozen"):
        gate(settings, tmp_path, FakeGit())


@pytest.mark.parametrize("what", ["fingerprint", "dirty", "hash", "variant"])
def test_the_gate_refuses_a_changed_pipeline(settings: Settings, tmp_path: Path, what: str) -> None:
    git = FakeGit()
    make_freeze(settings, tmp_path, git)
    current = settings
    variants: Sequence[str] = ("v0_bge",)
    if what == "fingerprint":
        current = settings.model_copy(update={"rrf_k": 61})
    elif what == "dirty":
        git.dirty = ["src/recipes_rag/variants/cli.py"]
    elif what == "hash":
        git.trees["src/recipes_rag/core"] = "other"
    else:
        variants = ("v1",)
    with pytest.raises(VariantConfigError):
        gate(current, tmp_path, git, variants)


def test_differences_names_each_change(settings: Settings, tmp_path: Path) -> None:
    git = FakeGit()
    record = make_freeze(settings, tmp_path, git)
    assert differences(record, settings, git) == []
    git.trees["sql"] = "other"
    assert any("pipeline hash" in d for d in differences(record, settings, git))


def test_module_exposes_the_default_record_location() -> None:
    assert freeze_module.VARIANT_FREEZE_PATH.name == "variant_freeze.toml"


def test_a_dev_run_counts_for_a_variant_when_that_variants_fingerprint_matches(tmp_path: Path) -> None:
    wanted = {"v0_bge": "b" * 64, "v0_titan": "t" * 64}
    run = write_dev_run(
        tmp_path, "e" * 64, "20261119T100000Z", ["v0_bge", "v0_titan"],
        variant_fingerprints={"v0_bge": "b" * 64, "v0_titan": "x" * 64},
    )  # fmt: skip
    found = find_dev_runs(
        tmp_path, "f" * 64, ["v0_bge", "v0_titan"], expected_pairs=12, variant_fingerprints=wanted
    )
    assert found == {"v0_bge": run}  # the global fingerprint differs, v0_titan's own fingerprint too


def test_a_summary_without_variant_fingerprints_falls_back_to_the_global_one(tmp_path: Path) -> None:
    run = write_dev_run(tmp_path, "f" * 64, "20261119T100000Z", ["v0_bge"])
    found = find_dev_runs(
        tmp_path, "f" * 64, ["v0_bge"], expected_pairs=12, variant_fingerprints={"v0_bge": "b" * 64}
    )
    assert found == {"v0_bge": run}
    other = find_dev_runs(
        tmp_path, "e" * 64, ["v0_bge"], expected_pairs=12, variant_fingerprints={"v0_bge": "b" * 64}
    )
    assert other == {}


def test_a_freeze_accepts_a_v0_run_made_before_a_parser_only_change(
    settings: Settings, tmp_path: Path
) -> None:
    reports = tmp_path / "reports"
    own = current_variant_fingerprints(settings, FREE)
    old = write_dev_run(
        reports, "e" * 64, "20261119T100000Z", FREE[:3], variant_fingerprints={v: own[v] for v in FREE[:3]}
    )  # a run under an older global fingerprint
    new = write_dev_run(reports, current_fingerprint(settings), "20261119T110000Z", ["v1_no_rerank"])
    path = write_variant_freeze(settings, "first", **freeze_args(settings, tmp_path, FakeGit()))  # pyright: ignore[reportArgumentType]
    record = tomllib.loads(path.read_text(encoding="utf-8"))
    assert record["dev_runs"] == {"v0_bge": old, "v0_titan": old, "v0_qwen": old, "v1_no_rerank": new}
    assert record["variant_fingerprints"] == own


def test_a_freeze_refuses_a_v1_run_made_before_a_parser_change(settings: Settings, tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    own = current_variant_fingerprints(settings, FREE)
    write_dev_run(
        reports, "e" * 64, "20261119T100000Z", FREE[:3], variant_fingerprints={v: own[v] for v in FREE[:3]}
    )
    write_dev_run(
        reports,
        "e" * 64,
        "20261119T110000Z",
        ["v1_no_rerank"],
        variant_fingerprints={"v1_no_rerank": "0" * 64},
    )
    with pytest.raises(VariantConfigError, match="v1_no_rerank"):
        write_variant_freeze(settings, "first", **freeze_args(settings, tmp_path, FakeGit()))  # pyright: ignore[reportArgumentType]


def test_a_failing_reranker_check_is_a_warning(settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        available_variants(settings)
    (record,) = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "reranked variants are not included" in record.getMessage()
