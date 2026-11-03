"""Project settings, validated once at startup by each entry point.

Project settings use the `RECIPES_RAG_` prefix; AWS settings keep their standard names. Credentials
are never settings: boto3 resolves them from the environment or the named profile.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from recipes_rag.errors import ConfigError

DEFAULT_ENV_FILE = Path(".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RECIPES_RAG_", env_file=DEFAULT_ENV_FILE, extra="ignore", frozen=True
    )

    database_url: str = "postgresql://recipes:recipes@127.0.0.1:5432/recipes"
    aws_region: str = Field(
        default="eu-central-1", validation_alias=AliasChoices("RECIPES_RAG_AWS_REGION", "AWS_REGION")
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


def get_settings(env_file: Path | None = DEFAULT_ENV_FILE) -> Settings:
    """Build the settings; `env_file=None` ignores `.env` (tests). Raises `ConfigError` naming the field."""
    try:
        return Settings(_env_file=env_file)  # pyright: ignore[reportCallIssue]
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
        )
        raise ConfigError(f"invalid settings: {problems}") from exc
