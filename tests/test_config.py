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
    "RECIPES_RAG_RERANKER_MODEL_ID",
    "RECIPES_RAG_RERANKER_REVISION",
    "RECIPES_RAG_RERANKER_DEVICE",
    "RECIPES_RAG_RERANKER_DTYPE",
    "RECIPES_RAG_RERANKER_MAX_LENGTH",
    "RECIPES_RAG_RERANKER_BATCH_SIZE",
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
        ("RECIPES_RAG_DEV_CONCURRENCY", "0", "dev_concurrency"),
    ],
)
def test_invalid_block5_value_names_the_field(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str, field: str
) -> None:
    monkeypatch.setenv(variable, value)
    with pytest.raises(ConfigError, match=field):
        get_settings(env_file=None)


def test_evaluation_settings_use_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPES_RAG_LLM_JUDGE_BACKEND", "bedrock")
    monkeypatch.setenv("RECIPES_RAG_LLM_JUDGE_CONCURRENCY", "16")
    settings = get_settings(env_file=None)
    assert settings.llm_judge_backend == "bedrock"
    assert settings.llm_judge_concurrency == 16


SAGEMAKER_SETTINGS = (
    "reranker_model_package_arn",
    "reranker_execution_role_arn",
    "reranker_instance_type",
    "reranker_endpoint_prefix",
    "reranker_ready_timeout_s",
    "reranker_max_session_s",
    "reranker_idle_s",
    "reranker_heartbeat_s",
    "reranker_leftover_after_s",
    "reranker_instance_price_usd_h",
    "reranker_software_price_usd_h",
    "reranker_price_source",
    "block_budget_usd",
    "block_started_at",
)


def test_reranker_settings_defaults_and_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-2.1 (device values), D-05, D-16: the local reranker runs on `cuda` by default with fp16
    weights; `cpu` with fp32 is accepted; `auto` is not a device (no hidden fallback, D-06)."""
    settings = get_settings(env_file=None)
    assert settings.reranker_backend == "local"
    assert settings.reranker_model_id == "cross-encoder/ettin-reranker-150m-v1"
    assert settings.reranker_revision is None  # the cached snapshot
    assert settings.reranker_device == "cuda"
    assert settings.reranker_dtype == "float16"
    assert settings.reranker_max_length == 4096  # covers the longest stored recipe (spike T-01)
    assert settings.reranker_batch_size == 16

    monkeypatch.setenv("RECIPES_RAG_RERANKER_MODEL_ID", "Qwen/Qwen3-Reranker-0.6B")
    monkeypatch.setenv("RECIPES_RAG_RERANKER_REVISION", "e61197ed45024b0ed8a2d74b80b4d909f1255473")
    monkeypatch.setenv("RECIPES_RAG_RERANKER_DEVICE", "cpu")
    monkeypatch.setenv("RECIPES_RAG_RERANKER_DTYPE", "float32")
    monkeypatch.setenv("RECIPES_RAG_RERANKER_MAX_LENGTH", "1024")
    monkeypatch.setenv("RECIPES_RAG_RERANKER_BATCH_SIZE", "4")
    changed = get_settings(env_file=None)
    assert changed.reranker_model_id == "Qwen/Qwen3-Reranker-0.6B"
    assert changed.reranker_revision == "e61197ed45024b0ed8a2d74b80b4d909f1255473"
    assert (changed.reranker_device, changed.reranker_dtype) == ("cpu", "float32")
    assert (changed.reranker_max_length, changed.reranker_batch_size) == (1024, 4)


@pytest.mark.parametrize(
    ("variable", "value", "field"),
    [
        ("RECIPES_RAG_RERANKER_BACKEND", "cohere_sagemaker", "reranker_backend"),
        ("RECIPES_RAG_RERANKER_DEVICE", "auto", "reranker_device"),
        ("RECIPES_RAG_RERANKER_DEVICE", "mps", "reranker_device"),
        ("RECIPES_RAG_RERANKER_DTYPE", "bfloat16", "reranker_dtype"),
        ("RECIPES_RAG_RERANKER_MAX_LENGTH", "0", "reranker_max_length"),
        ("RECIPES_RAG_RERANKER_BATCH_SIZE", "0", "reranker_batch_size"),
    ],
)
def test_invalid_reranker_value_names_the_field(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str, field: str
) -> None:
    """AC-2.1, D-05, D-06: only `cuda` and `cpu` are devices; only the local backend exists."""
    monkeypatch.setenv(variable, value)
    with pytest.raises(ConfigError, match=field):
        get_settings(env_file=None)


def test_sagemaker_settings_removed() -> None:
    """AC-4.1, D-09: the SageMaker settings and the block budget are gone."""
    present = set(Settings.model_fields)
    assert present.isdisjoint(SAGEMAKER_SETTINGS)
    assert not [name for name in present if "sagemaker" in name or "package_arn" in name]


def test_cpu_with_float16_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-2.6, D-16: fp16 weights are for the GPU; `cpu` needs `float32` set explicitly, so no
    configuration silently runs half precision on the CPU."""
    monkeypatch.setenv("RECIPES_RAG_RERANKER_DEVICE", "cpu")
    with pytest.raises(ConfigError, match="reranker_dtype"):
        get_settings(env_file=None)
    monkeypatch.setenv("RECIPES_RAG_RERANKER_DTYPE", "float32")
    assert get_settings(env_file=None).reranker_device == "cpu"
