"""Titan Text Embeddings V2 through Bedrock (R7, R8).

Titan takes one text per request, so throughput comes from a bounded thread pool. botocore's
adaptive mode rate-limits on the client; tenacity retries what botocore gives up on, but only
transient errors. Validation and access errors are permanent: the recipe is reported, not retried.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from botocore.config import Config
from botocore.exceptions import ClientError, HTTPClientError, ProfileNotFound
from botocore.exceptions import ConnectionError as BotocoreConnectionError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_random_exponential
from tenacity.wait import wait_base

from recipes_rag.config import Settings
from recipes_rag.core.bedrock import call_with_retries
from recipes_rag.core.embeddings.models import (
    TITAN,
    EmbeddingFailure,
    EmbeddingModel,
    EncodedBatch,
    PendingRecipe,
)
from recipes_rag.errors import ConfigError

if TYPE_CHECKING:
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient

PRICE_PER_MILLION_USD = 0.021
PRICE_SOURCE = "AWS Price List 2026-11-07, eu-north-1 on-demand"
CONNECT_TIMEOUT_S = 5
READ_TIMEOUT_S = 60
SDK_RETRIES = {"mode": "adaptive", "max_attempts": 3}
MAX_ATTEMPTS = 6
RETRYABLE_CODES = frozenset(
    {
        "ThrottlingException",
        "ServiceUnavailableException",
        "ModelTimeoutException",
        "ModelNotReadyException",
        "InternalServerException",
    }
)
# Transport failures: connect/read timeouts, refused endpoints and connections dropped mid-response
# (ConnectionClosedError) all derive from these two botocore bases.
NETWORK_ERRORS = (HTTPClientError, BotocoreConnectionError)

log = logging.getLogger(__name__)


class _TransientError(Exception):
    """A call worth retrying; carries the reason reported if retries run out."""


def cost_usd(tokens: int) -> float:
    return tokens * PRICE_PER_MILLION_USD / 1_000_000


def _reason(exc: ClientError) -> str:
    error = exc.response.get("Error", {})
    return f"{error.get('Code', 'ClientError')}: {error.get('Message', '')}".rstrip(": ")


@dataclass(frozen=True)
class _Result:
    vector: np.ndarray | None
    tokens: int | None
    failure: str | None


@dataclass(frozen=True)
class TitanEncoder:
    model: EmbeddingModel
    client: BedrockRuntimeClient
    model_id: str
    concurrency: int
    wait: wait_base

    @property
    def revision(self) -> str | None:
        return None  # a managed model: the model id is the version

    @property
    def device(self) -> str:
        return "bedrock"

    def _invoke_raw(self, text: str) -> tuple[np.ndarray, int]:
        """One request; errors are left as botocore raised them for the caller to classify."""
        request = {
            "inputText": text,
            "dimensions": self.model.dimension,
            "normalize": True,
            "embeddingTypes": ["float"],
        }
        response = self.client.invoke_model(
            modelId=self.model_id,
            body=json.dumps(request),
            contentType="application/json",
            accept="application/json",
        )
        payload: dict[str, Any] = json.loads(response["body"].read())
        return np.asarray(payload["embedding"], dtype=np.float32), int(payload["inputTextTokenCount"])

    def _invoke(self, text: str) -> tuple[np.ndarray, int]:
        try:
            return self._invoke_raw(text)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in RETRYABLE_CODES:
                raise _TransientError(_reason(exc)) from exc
            raise
        except NETWORK_ERRORS as exc:
            raise _TransientError(f"{type(exc).__name__}: {exc}") from exc

    def _invoke_with_retries(self, text: str) -> tuple[np.ndarray, int]:
        retrying = Retrying(
            retry=retry_if_exception_type(_TransientError),
            wait=self.wait,
            stop=stop_after_attempt(MAX_ATTEMPTS),
            reraise=True,
        )
        return retrying(self._invoke, text)

    def _embed_one(self, recipe: PendingRecipe) -> _Result:
        try:
            vector, tokens = self._invoke_with_retries(self.model.document_prefix + recipe.text)
        except ClientError as exc:
            return _Result(None, None, _reason(exc))
        except _TransientError as exc:
            return _Result(None, None, f"{exc} (after {MAX_ATTEMPTS} attempts)")
        if vector.shape != (self.model.dimension,):
            return _Result(None, None, f"unexpected vector size {vector.size}")
        return _Result(vector, tokens, None)

    def encode_documents(self, recipes: Sequence[PendingRecipe]) -> EncodedBatch:
        with ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="titan") as pool:
            results = list(pool.map(self._embed_one, recipes))
        ok = [(r, res) for r, res in zip(recipes, results, strict=True) if res.failure is None]
        return EncodedBatch(
            ids=tuple(r.id for r, _ in ok),
            vectors=tuple(res.vector for _, res in ok if res.vector is not None),
            tokens=tuple(res.tokens for _, res in ok),
            failures=tuple(
                EmbeddingFailure(r.id, res.failure)
                for r, res in zip(recipes, results, strict=True)
                if res.failure is not None
            ),
            text_md5s=tuple(r.text_md5 for r, _ in ok),
        )

    def encode_query(self, query: str) -> np.ndarray:
        vector, _ = self._invoke_with_retries(self.model.query_prefix + query)
        return vector

    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        """The query vector and the input tokens Titan billed, for the `embed` call record (FR-004).

        Uses the shared Bedrock helper, so an expired login or a missing model access surfaces as the
        system's own errors and a throttled call is retried.
        """
        text = self.model.query_prefix + query
        outcome = call_with_retries(lambda: self._invoke_raw(text), what="titan embedding", wait=self.wait)
        return outcome.value


def _make_client(settings: Settings) -> BedrockRuntimeClient:
    import boto3

    try:
        session = boto3.Session(profile_name=settings.aws_profile, region_name=settings.aws_region)
    except ProfileNotFound as exc:
        raise ConfigError(f"AWS profile {settings.aws_profile!r} not found: {exc}") from exc
    if session.get_credentials() is None:
        raise ConfigError(
            "no AWS credentials found: set AWS_PROFILE in .env or AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY"
        )
    config = Config(
        connect_timeout=CONNECT_TIMEOUT_S,
        read_timeout=READ_TIMEOUT_S,
        retries=SDK_RETRIES,  # pyright: ignore[reportArgumentType]
        max_pool_connections=max(10, settings.titan_concurrency),
    )
    return session.client("bedrock-runtime", config=config)


def titan_encoder(
    settings: Settings, client: BedrockRuntimeClient | None = None, wait: wait_base | None = None
) -> TitanEncoder:
    """Build the encoder; without `client`, checks that credentials resolve before any request."""
    return TitanEncoder(
        model=TITAN,
        client=client or _make_client(settings),
        model_id=settings.titan_model_id,
        concurrency=settings.titan_concurrency,
        wait=wait or wait_random_exponential(multiplier=0.5, max=20),
    )
