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
    "RECIPES_RAG_LLM_JUDGE_MODEL",
    "RECIPES_RAG_BEDROCK_JUDGE_MODEL_ID",
    "RECIPES_RAG_LLM_JUDGE_BACKEND",
    "RECIPES_RAG_CLAUDE_CODE_PATH",
    "RECIPES_RAG_LLM_JUDGE_CONCURRENCY",
    "RECIPES_RAG_JUDGE_TIMEOUT_S",
    "RECIPES_RAG_JUDGE_BUDGET_USD",
    "RECIPES_RAG_THRESHOLD_TARGET_SATISFIES",
    "RECIPES_RAG_THRESHOLD_TARGET_VIOLATES",
    "RECIPES_RAG_REPHRASING_BOUND",
    "RECIPES_RAG_TOPIC_AGREEMENT_BOUND",
    "RECIPES_RAG_JUDGE_MAX_ATTEMPTS",
    "RECIPES_RAG_JUDGE_BACKOFF_CAP_S",
    "RECIPES_RAG_PARSER_MODEL_ID",
    "RECIPES_RAG_ANSWER_MODEL_ID",
    "RECIPES_RAG_RRF_K",
    "RECIPES_RAG_CHANNEL_DEPTH",
    "RECIPES_RAG_FUSED_DEPTH",
    "RECIPES_RAG_FINAL_K",
    "RECIPES_RAG_ANSWER_MAX_TOKENS",
    "RECIPES_RAG_ANSWER_DIRECTIONS_CHARS",
    "RECIPES_RAG_LLM_PRICE_IN_PER_M_USD",
    "RECIPES_RAG_LLM_PRICE_OUT_PER_M_USD",
    "RECIPES_RAG_LLM_PRICE_SOURCE",
    "RECIPES_RAG_RERANKER_BACKEND",
    "RECIPES_RAG_RERANKER_MODEL_PACKAGE_ARN",
    "RECIPES_RAG_RERANKER_EXECUTION_ROLE_ARN",
    "RECIPES_RAG_RERANKER_INSTANCE_TYPE",
    "RECIPES_RAG_RERANKER_ENDPOINT_PREFIX",
    "RECIPES_RAG_RERANKER_READY_TIMEOUT_S",
    "RECIPES_RAG_RERANKER_MAX_SESSION_S",
    "RECIPES_RAG_RERANKER_IDLE_S",
    "RECIPES_RAG_RERANKER_HEARTBEAT_S",
    "RECIPES_RAG_RERANKER_LEFTOVER_AFTER_S",
    "RECIPES_RAG_RERANKER_INSTANCE_PRICE_USD_H",
    "RECIPES_RAG_RERANKER_SOFTWARE_PRICE_USD_H",
    "RECIPES_RAG_RERANKER_PRICE_SOURCE",
    "RECIPES_RAG_BLOCK_BUDGET_USD",
    "RECIPES_RAG_BLOCK_STARTED_AT",
    "RECIPES_RAG_DEV_CONCURRENCY",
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
    assert settings.aws_region == "eu-north-1"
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
    monkeypatch.setenv("AWS_REGION", "eu-north-1")
    monkeypatch.setenv("AWS_PROFILE", "research")
    settings = get_settings(env_file=None)
    assert settings.aws_region == "eu-north-1"
    assert settings.aws_profile == "research"


@pytest.mark.parametrize("region", ["us-east-1", "eu-central-1", "us-west-2"])
def test_region_other_than_the_project_region_is_refused(
    monkeypatch: pytest.MonkeyPatch, region: str
) -> None:
    """Every client takes its Region from this one setting, so refusing it here keeps every call in
    eu-north-1 (FR-005)."""
    monkeypatch.setenv("AWS_REGION", region)
    with pytest.raises(ConfigError, match=r"(?i)aws_region.*eu-north-1"):
        get_settings(env_file=None)


@pytest.mark.parametrize(
    ("variable", "value", "field"),
    [
        ("RECIPES_RAG_TITAN_CONCURRENCY", "0", "titan_concurrency"),
        ("RECIPES_RAG_TITAN_CONCURRENCY", "65", "titan_concurrency"),
        ("RECIPES_RAG_EMBED_CHUNK_SIZE", "0", "embed_chunk_size"),
        ("RECIPES_RAG_BGE_BATCH_SIZE", "-1", "bge_batch_size"),
        ("RECIPES_RAG_QWEN_BATCH_SIZE", "many", "qwen_batch_size"),
        ("RECIPES_RAG_LOCAL_DEVICE", "tpu", "local_device"),
        ("RECIPES_RAG_LLM_JUDGE_BACKEND", "openai", "llm_judge_backend"),
        ("RECIPES_RAG_LLM_JUDGE_CONCURRENCY", "0", "llm_judge_concurrency"),
        ("RECIPES_RAG_LLM_JUDGE_CONCURRENCY", "17", "llm_judge_concurrency"),
        ("RECIPES_RAG_JUDGE_TIMEOUT_S", "0", "judge_timeout_s"),
        ("RECIPES_RAG_JUDGE_BUDGET_USD", "0", "judge_budget_usd"),
        ("RECIPES_RAG_THRESHOLD_TARGET_SATISFIES", "0", "threshold_target_satisfies"),
        ("RECIPES_RAG_THRESHOLD_TARGET_SATISFIES", "1", "threshold_target_satisfies"),
        ("RECIPES_RAG_THRESHOLD_TARGET_VIOLATES", "1.5", "threshold_target_violates"),
        ("RECIPES_RAG_REPHRASING_BOUND", "0", "rephrasing_bound"),
        ("RECIPES_RAG_TOPIC_AGREEMENT_BOUND", "1", "topic_agreement_bound"),
        ("RECIPES_RAG_JUDGE_MAX_ATTEMPTS", "0", "judge_max_attempts"),
        ("RECIPES_RAG_JUDGE_BACKOFF_CAP_S", "0", "judge_backoff_cap_s"),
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


def test_evaluation_defaults() -> None:
    settings = get_settings(env_file=None)
    assert settings.llm_judge_model == "claude-sonnet-4-6"
    assert settings.bedrock_judge_model_id == "eu.anthropic.claude-sonnet-4-6"
    assert settings.llm_judge_backend == "claude_code"
    assert settings.claude_code_path == "claude"
    assert settings.llm_judge_concurrency == 4
    assert settings.judge_timeout_s == 120
    assert settings.judge_budget_usd == 40
    assert settings.threshold_target_satisfies == 0.95
    assert settings.threshold_target_violates == 0.90
    assert settings.rephrasing_bound == 0.80
    assert settings.topic_agreement_bound == 0.70
    assert settings.judge_max_attempts == 5
    assert settings.judge_backoff_cap_s == 60
    haiku = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert settings.parser_model_id == haiku
    assert settings.answer_model_id == haiku


def test_block5_defaults() -> None:
    settings = get_settings(env_file=None)
    assert (settings.rrf_k, settings.channel_depth, settings.fused_depth, settings.final_k) == (
        60,
        50,
        50,
        10,
    )
    assert settings.answer_max_tokens == 500
    assert settings.answer_directions_chars == 600
    assert settings.reranker_backend == "cohere_sagemaker"
    assert settings.reranker_model_package_arn is None
    assert settings.reranker_execution_role_arn is None
    assert settings.reranker_instance_type == "ml.g5.xlarge"
    assert settings.reranker_endpoint_prefix == "recipes-rag-rerank-"
    assert settings.reranker_ready_timeout_s == 1200
    assert settings.reranker_max_session_s == 3 * 3600
    assert settings.reranker_idle_s == 30 * 60
    assert settings.reranker_heartbeat_s == 60
    assert settings.reranker_leftover_after_s == 10 * 60
    assert settings.reranker_software_price_usd_h == 3.50
    assert settings.block_budget_usd == 30
    assert settings.dev_concurrency == 4


def test_final_k_is_fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Final k is not a tuning parameter (FR-031a): every variant returns at most 10."""
    monkeypatch.setenv("RECIPES_RAG_FINAL_K", "20")
    with pytest.raises(ConfigError, match="final_k"):
        get_settings(env_file=None)


@pytest.mark.parametrize(
    ("variable", "value", "field"),
    [
        ("RECIPES_RAG_RRF_K", "0", "rrf_k"),
        ("RECIPES_RAG_CHANNEL_DEPTH", "5", "channel_depth"),
        ("RECIPES_RAG_FUSED_DEPTH", "5", "fused_depth"),
        ("RECIPES_RAG_RERANKER_BACKEND", "local", "reranker_backend"),
        ("RECIPES_RAG_RERANKER_HEARTBEAT_S", "0", "reranker_heartbeat_s"),
        ("RECIPES_RAG_BLOCK_BUDGET_USD", "0", "block_budget_usd"),
        ("RECIPES_RAG_DEV_CONCURRENCY", "0", "dev_concurrency"),
    ],
)
def test_invalid_block5_value_names_the_field(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str, field: str
) -> None:
    monkeypatch.setenv(variable, value)
    with pytest.raises(ConfigError, match=field):
        get_settings(env_file=None)


def test_leftover_age_must_exceed_the_heartbeat(monkeypatch: pytest.MonkeyPatch) -> None:
    """A live session must never look stale between two heartbeats (DP-026)."""
    monkeypatch.setenv("RECIPES_RAG_RERANKER_HEARTBEAT_S", "120")
    monkeypatch.setenv("RECIPES_RAG_RERANKER_LEFTOVER_AFTER_S", "120")
    with pytest.raises(ConfigError, match="leftover"):
        get_settings(env_file=None)


def test_evaluation_settings_use_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPES_RAG_LLM_JUDGE_BACKEND", "bedrock")
    monkeypatch.setenv("RECIPES_RAG_LLM_JUDGE_CONCURRENCY", "16")
    settings = get_settings(env_file=None)
    assert settings.llm_judge_backend == "bedrock"
    assert settings.llm_judge_concurrency == 16
