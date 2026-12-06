"""Project settings, validated once at startup by each entry point.

Project settings use the `RECIPES_RAG_` prefix; AWS settings keep their standard names. Credentials
are never settings: boto3 resolves them from the environment or the named profile.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import AliasChoices, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from recipes_rag.errors import ConfigError

DEFAULT_ENV_FILE = Path(".env")
# The project's only Region (new AWS experience): every client takes it from `aws_region` (FR-005).
PROJECT_REGION = "eu-north-1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RECIPES_RAG_", env_file=DEFAULT_ENV_FILE, extra="ignore", frozen=True
    )

    database_url: str = "postgresql://recipes:recipes@127.0.0.1:5432/recipes"
    aws_region: str = Field(
        default="eu-north-1", validation_alias=AliasChoices("RECIPES_RAG_AWS_REGION", "AWS_REGION")
    )
    aws_profile: str | None = Field(
        default=None, validation_alias=AliasChoices("RECIPES_RAG_AWS_PROFILE", "AWS_PROFILE")
    )
    titan_model_id: str = "amazon.titan-embed-text-v2:0"
    titan_concurrency: int = Field(default=8, ge=1, le=64)
    embed_chunk_size: int = Field(default=512, gt=0)
    bge_batch_size: int = Field(default=64, gt=0)
    qwen_batch_size: int = Field(default=16, gt=0)
    local_device: Literal["auto", "cpu", "cuda"] = "auto"

    # Evaluation (block 4): the LLM judge, its limits and the shared validation targets.
    llm_judge_model: str = "claude-sonnet-4-6"
    bedrock_judge_model_id: str = "eu.anthropic.claude-sonnet-4-6"
    llm_judge_backend: Literal["claude_code", "bedrock"] = "claude_code"
    claude_code_path: str = "claude"
    llm_judge_concurrency: int = Field(default=4, ge=1, le=16)
    judge_timeout_s: int = Field(default=120, gt=0)
    judge_budget_usd: float = Field(default=40, gt=0)
    threshold_target_satisfies: float = Field(default=0.95, gt=0, lt=1)
    threshold_target_violates: float = Field(default=0.90, gt=0, lt=1)
    rephrasing_bound: float = Field(default=0.80, gt=0, lt=1)
    topic_agreement_bound: float = Field(default=0.70, gt=0, lt=1)
    judge_max_attempts: int = Field(default=5, ge=1)
    judge_backoff_cap_s: int = Field(default=60, gt=0)
    # Block 5 system models, declared now so that FR-002 (judge differs from the system) is checkable.
    parser_model_id: str = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"
    answer_model_id: str = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"

    # Block 5 search (plan section 6, FR-017): tunable on dev except final_k (FR-031a).
    rrf_k: int = Field(default=60, ge=1, le=1000)
    channel_depth: int = Field(default=50, ge=10, le=200)
    fused_depth: int = Field(default=50, ge=10, le=200)
    final_k: int = Field(default=10, ge=10, le=10)
    answer_max_tokens: int = Field(default=500, ge=50, le=2000)
    answer_directions_chars: int = Field(default=600, ge=0, le=5000)
    # Haiku 4.5 per-token prices for cost_usd; confirm the eu. profile price in the AWS Price List (R1).
    llm_price_in_per_m_usd: float = Field(default=1.0, ge=0)
    llm_price_out_per_m_usd: float = Field(default=5.0, ge=0)
    llm_price_source: str = "Anthropic list price for Claude Haiku 4.5; eu. profile price to confirm"

    # Block 5 local reranker (005-local-reranker, D-05, D-12, D-16).
    reranker_backend: Literal["local"] = "local"
    reranker_model_id: str = "cross-encoder/ettin-reranker-150m-v1"
    reranker_revision: str | None = None  # None = the cached snapshot
    reranker_device: Literal["cuda", "cpu"] = "cuda"  # no auto: a fallback would hide the device (D-06)
    reranker_dtype: Literal["float32", "float16"] = "float16"  # weights; cpu needs float32 (D-16)
    reranker_max_length: int = Field(default=4096, gt=0)  # covers the longest stored recipe (spike T-01)
    reranker_batch_size: int = Field(default=16, gt=0)
    dev_concurrency: int = Field(default=4, ge=1, le=16)

    @field_validator("aws_region")
    @classmethod
    def _project_region(cls, value: str) -> str:
        if value != PROJECT_REGION:
            raise ValueError(f"must be {PROJECT_REGION} (the project Region); got {value!r}")
        return value

    @model_validator(mode="after")
    def _cpu_needs_float32(self) -> Self:
        if self.reranker_device == "cpu" and self.reranker_dtype == "float16":
            raise ValueError(
                "reranker_dtype must be float32 when reranker_device is cpu "
                "(fp16 weights are for the GPU only; set RECIPES_RAG_RERANKER_DTYPE=float32, D-16)"
            )
        return self


def get_settings(env_file: Path | None = DEFAULT_ENV_FILE) -> Settings:
    """Build the settings; `env_file=None` ignores `.env` (tests). Raises `ConfigError` naming the field."""
    try:
        return Settings(_env_file=env_file)  # pyright: ignore[reportCallIssue]
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
        )
        raise ConfigError(f"invalid settings: {problems}") from exc
