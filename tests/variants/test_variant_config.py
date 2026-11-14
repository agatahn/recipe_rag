"""The effective configuration and its fingerprint (T023): any relevant change must change it."""

from __future__ import annotations

import pytest

from recipes_rag.config import Settings, get_settings
from recipes_rag.core import prompts
from recipes_rag.variants import config as variant_config_module
from recipes_rag.variants.config import config_fingerprint, variant_config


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
        {"reranker_model_package_arn": "arn:aws:sagemaker:eu-north-1:1:model-package/x"},
        {"reranker_instance_type": "ml.g6.xlarge"},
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
