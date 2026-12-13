"""The effective configuration and its fingerprint (T023): any relevant change must change it."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from recipes_rag.config import Settings, get_settings
from recipes_rag.core import prompts
from recipes_rag.variants import config as variant_config_module
from recipes_rag.variants.config import (
    config_as_dict,
    config_fingerprint,
    variant_config,
    variant_fingerprint,
)
from recipes_rag.variants.registry import VARIANTS


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr(variant_config_module, "cached_revision", lambda model_id: "rev-" + model_id[-3:])
    return get_settings(env_file=None)


def test_same_settings_same_fingerprint(settings: Settings) -> None:
    first = config_fingerprint(variant_config(settings))
    assert first == config_fingerprint(variant_config(settings))
    assert len(first) == 64


@pytest.mark.parametrize(
    "change",
    [
        {"rrf_k": 61},
        {"channel_depth": 60},
        {"answer_max_tokens": 400},
        {"answer_directions_chars": 500},
        {"answer_model_id": "eu.anthropic.claude-sonnet-4-6"},
        {"parser_model_id": "eu.anthropic.claude-sonnet-4-6"},
        {"reranker_model_id": "Qwen/Qwen3-Reranker-0.6B"},
        {"reranker_dtype": "float32"},
    ],
)
def test_a_setting_change_changes_the_fingerprint(settings: Settings, change: dict[str, object]) -> None:
    changed = settings.model_copy(update=change)
    assert config_fingerprint(variant_config(changed)) != config_fingerprint(variant_config(settings))


def test_a_prompt_byte_changes_the_fingerprint(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    before = config_fingerprint(variant_config(settings))
    real = prompts.load_prompt

    def edited(name: str) -> prompts.Prompt:
        prompt = real(name)
        return prompts.Prompt(prompt.name, prompt.version, prompt.text + " ", "0" * 64)

    monkeypatch.setattr(variant_config_module, "load_prompt", edited)
    assert config_fingerprint(variant_config(settings)) != before


def test_a_model_revision_change_changes_the_fingerprint(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = config_fingerprint(variant_config(settings))
    monkeypatch.setattr(variant_config_module, "cached_revision", lambda model_id: "other")
    assert config_fingerprint(variant_config(settings)) != before


def _per_variant(settings: Settings) -> dict[str, str]:
    config = variant_config(settings)
    return {name: variant_fingerprint(config, spec) for name, spec in VARIANTS.items()}


def _edit_prompt(monkeypatch: pytest.MonkeyPatch, only: str) -> None:
    real = prompts.load_prompt

    def edited(name: str) -> prompts.Prompt:
        prompt = real(name)
        if name != only:
            return prompt
        return prompts.Prompt(prompt.name, prompt.version, prompt.text + " ", "0" * 64)

    monkeypatch.setattr(variant_config_module, "load_prompt", edited)


def test_every_variant_has_its_own_fingerprint(settings: Settings) -> None:
    found = _per_variant(settings)
    assert len(set(found.values())) == len(VARIANTS)  # the variant name is part of the hash
    assert found == _per_variant(settings)


def test_a_parser_prompt_change_leaves_the_variants_that_never_parse_alone(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _per_variant(settings)
    _edit_prompt(monkeypatch, "parser")
    after = _per_variant(settings)
    changed = {name for name in VARIANTS if before[name] != after[name]}
    assert changed == {"v1", "v1_no_rerank", "v1_no_fts", "v1_no_filter"}  # not V0, not the oracle


def test_an_answer_prompt_change_changes_every_variant(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _per_variant(settings)
    _edit_prompt(monkeypatch, "answer")
    assert all(before[name] != _per_variant(settings)[name] for name in VARIANTS)


def test_search_constants_matter_only_to_v1(settings: Settings) -> None:
    before = _per_variant(settings)
    after = _per_variant(settings.model_copy(update={"rrf_k": 61}))
    assert {n for n in VARIANTS if before[n] != after[n]} == {n for n in VARIANTS if n.startswith("v1")}


def test_an_embedding_model_matters_only_to_the_variants_that_use_it(settings: Settings) -> None:
    before = _per_variant(settings)
    after = _per_variant(settings.model_copy(update={"titan_model_id": "amazon.titan-embed-text-v3"}))
    changed = {n for n in VARIANTS if before[n] != after[n]}
    assert changed == {n for n, s in VARIANTS.items() if s.embedding.key == "titan"}
    assert "v0_bge" not in changed
    assert "v0_qwen" not in changed


QWEN_RERANKER = "Qwen/Qwen3-Reranker-0.6B"
FREEZE_1 = Path(__file__).resolve().parents[2] / "src/recipes_rag/eval/data/variant_freeze.toml"
UNRERANKED = ("v0_bge", "v0_titan", "v0_qwen", "v1_no_rerank")


def _reranked() -> set[str]:
    return {n for n, s in VARIANTS.items() if s.rerank}


@pytest.mark.parametrize(
    "change",
    [
        {"reranker_model_id": QWEN_RERANKER},
        {"reranker_revision": "0123456789abcdef"},
        {"reranker_device": "cpu"},
        {"reranker_dtype": "float32"},
        {"reranker_max_length": 1024},
        {"reranker_batch_size": 4},
    ],
)
def test_reranker_fields_move_only_reranked_fingerprints(
    settings: Settings, change: dict[str, object]
) -> None:
    """AC-3.1: a reranker setting changes every reranked variant's fingerprint and no other."""
    before = _per_variant(settings)
    after = _per_variant(settings.model_copy(update=change))
    assert {n for n in VARIANTS if before[n] != after[n]} == _reranked()


def test_rerank_instruction_moves_only_reranked_fingerprints(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-3.1: editing the Qwen3 instruction file changes only the reranked variants."""
    qwen = settings.model_copy(update={"reranker_model_id": QWEN_RERANKER})
    before = _per_variant(qwen)
    _edit_prompt(monkeypatch, "rerank_instruction")
    after = _per_variant(qwen)
    assert {n for n in VARIANTS if before[n] != after[n]} == _reranked()


def test_unreranked_fingerprints_match_freeze_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-3.1: the per-variant fingerprints of v0_* and v1_no_rerank stay byte-identical to freeze 1,
    so their dev runs stay reusable as the E-01 baseline."""
    frozen = tomllib.loads(FREEZE_1.read_text(encoding="utf-8"))
    revisions = {e["model_id"]: e.get("revision") for e in frozen["config"]["embeddings"].values()}
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr(variant_config_module, "cached_revision", lambda model_id: revisions.get(model_id))
    found = _per_variant(get_settings(env_file=None))
    assert {n: found[n] for n in UNRERANKED} == {n: frozen["variant_fingerprints"][n] for n in UNRERANKED}


def test_instruction_empty_for_models_without_one(settings: Settings) -> None:
    """AC-1.7: Ettin takes no instruction, so the configuration's instruction field is empty; Qwen3
    records the instruction file's version and hash."""
    assert settings.reranker_model_id == "cross-encoder/ettin-reranker-150m-v1"
    assert config_as_dict(variant_config(settings))["reranker_instruction"] is None
    qwen = config_as_dict(variant_config(settings.model_copy(update={"reranker_model_id": QWEN_RERANKER})))
    prompt = prompts.load_prompt("rerank_instruction")
    assert qwen["reranker_instruction"] == {"version": prompt.version, "sha256": prompt.sha256}


def test_fingerprints_equal_freeze_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-4.2 (006): the V1 extraction leaves every variant's configuration fingerprint equal to the
    record of `variants-freeze-2` (offline: revisions come from the record, not the cache)."""
    frozen = tomllib.loads(FREEZE_1.read_text(encoding="utf-8"))  # the record file now holds freeze 2
    assert frozen["number"] == 2
    revisions = {e["model_id"]: e.get("revision") for e in frozen["config"]["embeddings"].values()}
    revisions[frozen["config"]["reranker_model_id"]] = frozen["config"]["reranker_revision"]
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr(variant_config_module, "cached_revision", lambda model_id: revisions.get(model_id))
    assert _per_variant(get_settings(env_file=None)) == frozen["variant_fingerprints"]
