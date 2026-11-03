from __future__ import annotations

import pytest

from recipes_rag.config import Settings, get_settings
from recipes_rag.errors import ConfigError

ENV_VARS = (
    "RECIPES_RAG_DATABASE_URL",
    "RECIPES_RAG_AWS_REGION",
    "RECIPES_RAG_AWS_PROFILE",
    "RECIPES_RAG_TITAN_MODEL_ID",
    "RECIPES_RAG_TITAN_CONCURRENCY",
    "RECIPES_RAG_EMBED_CHUNK_SIZE",
    "RECIPES_RAG_BGE_BATCH_SIZE",
    "RECIPES_RAG_QWEN_BATCH_SIZE",
    "RECIPES_RAG_LOCAL_DEVICE",
    "AWS_REGION",
    "AWS_PROFILE",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults() -> None:
    settings = get_settings(env_file=None)
    assert settings.database_url == "postgresql://recipes:recipes@127.0.0.1:5432/recipes"
    assert settings.aws_region == "eu-central-1"
    assert settings.aws_profile is None
    assert settings.titan_model_id == "amazon.titan-embed-text-v2:0"
    assert settings.titan_concurrency == 8
    assert settings.embed_chunk_size == 512
    assert settings.bge_batch_size == 64
    assert settings.qwen_batch_size == 16
    assert settings.local_device == "auto"


def test_project_settings_use_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPES_RAG_DATABASE_URL", "postgresql://u:p@db:5433/x")
    monkeypatch.setenv("RECIPES_RAG_TITAN_CONCURRENCY", "16")
    settings = get_settings(env_file=None)
    assert settings.database_url == "postgresql://u:p@db:5433/x"
    assert settings.titan_concurrency == 16


def test_aws_settings_use_standard_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_PROFILE", "research")
    settings = get_settings(env_file=None)
    assert settings.aws_region == "us-east-1"
    assert settings.aws_profile == "research"


@pytest.mark.parametrize(
    ("variable", "value", "field"),
    [
        ("RECIPES_RAG_TITAN_CONCURRENCY", "0", "titan_concurrency"),
        ("RECIPES_RAG_TITAN_CONCURRENCY", "65", "titan_concurrency"),
        ("RECIPES_RAG_EMBED_CHUNK_SIZE", "0", "embed_chunk_size"),
        ("RECIPES_RAG_BGE_BATCH_SIZE", "-1", "bge_batch_size"),
        ("RECIPES_RAG_QWEN_BATCH_SIZE", "many", "qwen_batch_size"),
        ("RECIPES_RAG_LOCAL_DEVICE", "tpu", "local_device"),
    ],
)
def test_invalid_value_names_the_field(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str, field: str
) -> None:
    monkeypatch.setenv(variable, value)
    with pytest.raises(ConfigError, match=field):
        get_settings(env_file=None)


def test_env_file_is_read(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("RECIPES_RAG_EMBED_CHUNK_SIZE=128\nKAGGLE_KEY=ignored\n", encoding="utf-8")
    settings = get_settings(env_file=env_file)
    assert settings.embed_chunk_size == 128


def test_settings_are_frozen() -> None:
    settings = get_settings(env_file=None)
    assert isinstance(settings, Settings)
    with pytest.raises(ValueError, match="frozen"):
        settings.embed_chunk_size = 1
