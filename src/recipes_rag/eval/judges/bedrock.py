"""LLM judge fallback backend: Claude Sonnet 4.6 through the Bedrock Converse API (research R3).

It sends the same system and user text as the Claude Code backend and asks for a JSON-only reply.
Throttling, service errors and network failures are retried; validation errors are not, and an
access error is a configuration problem. Cost is tokens times the price constants below.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, ProfileNotFound
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_random_exponential
from tenacity.wait import wait_base

from recipes_rag.config import Settings
from recipes_rag.errors import ConfigError, JudgeCallError, JudgeConfigError
from recipes_rag.eval.judges.base import LlmReply

if TYPE_CHECKING:
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient

log = logging.getLogger(__name__)

BACKEND_NAME = "bedrock"
# Anthropic list price for Claude Sonnet 4.6 (research R3). NOT yet checked against the AWS Price List
# for eu-north-1 (the session was not signed in when this was written); verify in T070 and update both
# the constants and this comment with the date, as DP-016 did for Titan.
INPUT_PER_MILLION_USD = Decimal("3")
OUTPUT_PER_MILLION_USD = Decimal("15")
PRICE_SOURCE = "Anthropic list price (research R3), unverified against the AWS Price List"
CONNECT_TIMEOUT_S = 5
SDK_RETRIES = {"mode": "adaptive", "max_attempts": 3}
MAX_OUTPUT_TOKENS = 64
RETRYABLE_CODES = frozenset(
    {
        "ThrottlingException",
        "ServiceUnavailableException",
        "ModelTimeoutException",
        "ModelNotReadyException",
        "InternalServerException",
    }
)
JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
MILLION = Decimal(1_000_000)


class _TransientError(Exception):
    """A call worth retrying; carries the reason reported if retries run out."""


def make_client(settings: Settings) -> BedrockRuntimeClient:
    """A `bedrock-runtime` client in the project's Region with explicit timeouts and adaptive retries."""
    import boto3

    try:
        session = boto3.Session(profile_name=settings.aws_profile, region_name=settings.aws_region)
    except ProfileNotFound as exc:
        raise ConfigError(f"AWS profile {settings.aws_profile!r} not found: {exc}") from exc
    if session.get_credentials() is None:
        raise JudgeConfigError("no AWS credentials found for the Bedrock judge: sign in with `aws login`")
    config = Config(
        connect_timeout=CONNECT_TIMEOUT_S,
        read_timeout=settings.judge_timeout_s,
        retries=SDK_RETRIES,  # pyright: ignore[reportArgumentType]
    )
    return session.client("bedrock-runtime", config=config)


def cost_usd(tokens_in: int, tokens_out: int) -> Decimal:
    return (tokens_in * INPUT_PER_MILLION_USD + tokens_out * OUTPUT_PER_MILLION_USD) / MILLION


def _json_object(text: str) -> dict[str, object]:
    """The first JSON object in the reply (plain, in a code fence or after a sentence), else empty."""
    match = JSON_OBJECT.search(text)
    if match is None:
        return {}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class BedrockBackend:
    """`LlmBackend` over the Converse API."""

    name = BACKEND_NAME

    def __init__(
        self, settings: Settings, *, client: BedrockRuntimeClient | None = None, wait: wait_base | None = None
    ) -> None:
        self._settings = settings
        self._client = client or make_client(settings)
        self._wait = wait or wait_random_exponential(multiplier=1, max=settings.judge_backoff_cap_s)

    def complete(self, system: str, user: str, schema: Mapping[str, object]) -> LlmReply:
        system_text = (
            f"{system}\n\nReply with a single JSON object that matches this JSON schema and nothing else: "
            f"{json.dumps(schema)}"
        )
        retrying = Retrying(
            retry=retry_if_exception_type(_TransientError),
            wait=self._wait,
            stop=stop_after_attempt(self._settings.judge_max_attempts),
            reraise=True,
        )
        started = time.monotonic()
        try:
            response = retrying(self._converse, system_text, user)
        except _TransientError as exc:
            reason = "throttled" if "Throttling" in str(exc) else "timeout"
            raise JudgeCallError(
                f"Bedrock call failed after {self._settings.judge_max_attempts} attempts: {exc}",
                reason=reason,
            ) from exc
        elapsed_ms = round((time.monotonic() - started) * 1000)
        return self._reply(response, elapsed_ms)

    def _converse(self, system_text: str, user: str) -> dict[str, Any]:
        try:
            return self._client.converse(  # pyright: ignore[reportReturnType]
                modelId=self._settings.bedrock_judge_model_id,
                system=[{"text": system_text}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"maxTokens": MAX_OUTPUT_TOKENS, "temperature": 0},
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in RETRYABLE_CODES:
                raise _TransientError(f"{code}") from exc
            if code == "AccessDeniedException":
                raise JudgeConfigError(
                    f"AccessDeniedException calling {self._settings.bedrock_judge_model_id!r} in "
                    f"{self._settings.aws_region}: {exc.response.get('Error', {}).get('Message', '')}"
                ) from exc
            raise JudgeCallError(f"Bedrock rejected the call ({code}): {exc}") from exc
        except BotoCoreError as exc:
            raise _TransientError(f"{type(exc).__name__}: {exc}") from exc

    def _reply(self, response: Mapping[str, Any], elapsed_ms: int) -> LlmReply:
        parts = response["output"]["message"]["content"]
        text = "".join(part.get("text", "") for part in parts)
        usage = response.get("usage", {})
        tokens_in = int(usage.get("inputTokens", 0))
        tokens_out = int(usage.get("outputTokens", 0))
        latency = response.get("metrics", {}).get("latencyMs", elapsed_ms)
        return LlmReply(
            content=_json_object(text),
            raw=text,
            model=self._settings.bedrock_judge_model_id,
            backend=BACKEND_NAME,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=int(latency),
            cost_usd=cost_usd(tokens_in, tokens_out),
            cost_equivalent_usd=None,
        )
