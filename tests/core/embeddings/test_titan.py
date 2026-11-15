from __future__ import annotations

import io
import json
from typing import Any

import boto3
import numpy as np
import pytest
from botocore.exceptions import (
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)
from botocore.response import StreamingBody
from botocore.stub import Stubber
from tenacity import wait_none

from recipes_rag.config import Settings, get_settings
from recipes_rag.core.embeddings import MODELS, PendingRecipe
from recipes_rag.core.embeddings.titan import (
    PRICE_PER_MILLION_USD,
    PRICE_SOURCE,
    TitanEncoder,
    cost_usd,
    titan_encoder,
)
from recipes_rag.errors import ConfigError

TITAN = MODELS["titan"]


@pytest.fixture
def aws_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)


@pytest.fixture
def settings(aws_env: None) -> Settings:
    # one worker: Stubber answers in order, so requests must not race
    return get_settings(env_file=None).model_copy(update={"titan_concurrency": 1})


@pytest.fixture
def client(aws_env: None):
    return boto3.client("bedrock-runtime", region_name="eu-north-1")


def body(vector: list[float], tokens: int) -> StreamingBody:
    raw = json.dumps({"embedding": vector, "inputTextTokenCount": tokens}).encode()
    return StreamingBody(io.BytesIO(raw), len(raw))


def expected(text: str) -> dict[str, object]:
    return {
        "modelId": "amazon.titan-embed-text-v2:0",
        "body": json.dumps(
            {"inputText": text, "dimensions": 1024, "normalize": True, "embeddingTypes": ["float"]}
        ),
        "contentType": "application/json",
        "accept": "application/json",
    }


def encoder_with(settings: Settings, client) -> TitanEncoder:
    return titan_encoder(settings, client=client, wait=wait_none())


RECIPES = (PendingRecipe(1, "Tea\n\nIngredients:\nwater", "m1"), PendingRecipe(2, "Toast", "m2"))
VECTOR = [0.5] * 1024


def test_success_maps_vector_and_tokens(settings: Settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_response(
            "invoke_model",
            {"body": body(VECTOR, 11), "contentType": "application/json"},
            expected(RECIPES[0].text),
        )
        stub.add_response(
            "invoke_model",
            {"body": body(VECTOR, 3), "contentType": "application/json"},
            expected(RECIPES[1].text),
        )
        batch = encoder_with(settings, client).encode_documents(RECIPES)
        stub.assert_no_pending_responses()
    assert batch.ids == (1, 2)
    assert batch.tokens == (11, 3)
    assert batch.text_md5s == ("m1", "m2")
    assert batch.failures == ()
    assert batch.vectors[0].shape == (1024,)
    assert batch.vectors[0].dtype == np.float32


def test_throttling_is_retried(settings: Settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("invoke_model", service_error_code="ThrottlingException", http_status_code=429)
        stub.add_client_error(
            "invoke_model", service_error_code="ModelTimeoutException", http_status_code=408
        )
        stub.add_response("invoke_model", {"body": body(VECTOR, 5), "contentType": "application/json"})
        batch = encoder_with(settings, client).encode_documents(RECIPES[:1])
        stub.assert_no_pending_responses()
    assert batch.ids == (1,)
    assert batch.tokens == (5,)


NETWORK_FAILURES = (
    ConnectionClosedError(endpoint_url="https://bedrock-runtime.eu-north-1.amazonaws.com"),
    ReadTimeoutError(endpoint_url="https://bedrock-runtime.eu-north-1.amazonaws.com"),
    ConnectTimeoutError(endpoint_url="https://bedrock-runtime.eu-north-1.amazonaws.com"),
    EndpointConnectionError(endpoint_url="https://bedrock-runtime.eu-north-1.amazonaws.com"),
)


@pytest.mark.parametrize("error", NETWORK_FAILURES, ids=lambda e: type(e).__name__)
def test_network_errors_are_retried(
    settings: Settings, client, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    calls: list[int] = []

    def flaky_invoke(**_kwargs: Any) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            raise error
        return {"body": body(VECTOR, 5), "contentType": "application/json"}

    monkeypatch.setattr(client, "invoke_model", flaky_invoke)
    batch = encoder_with(settings, client).encode_documents(RECIPES[:1])
    assert len(calls) == 2
    assert batch.ids == (1,)
    assert batch.failures == ()


def test_persistent_network_error_becomes_a_failure(
    settings: Settings, client, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_invoke(**_kwargs: Any) -> dict[str, Any]:
        raise NETWORK_FAILURES[0]

    monkeypatch.setattr(client, "invoke_model", broken_invoke)
    batch = encoder_with(settings, client).encode_documents(RECIPES[:1])
    assert batch.ids == ()
    assert batch.failures[0].reason.startswith("ConnectionClosedError")
    assert batch.failures[0].reason.endswith("(after 6 attempts)")


def test_validation_error_is_a_failure_without_retry(settings: Settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error(
            "invoke_model",
            service_error_code="ValidationException",
            service_message="too long",
            http_status_code=400,
        )
        stub.add_response("invoke_model", {"body": body(VECTOR, 2), "contentType": "application/json"})
        batch = encoder_with(settings, client).encode_documents(RECIPES)
        stub.assert_no_pending_responses()
    assert batch.ids == (2,)
    assert len(batch.failures) == 1
    assert batch.failures[0].recipe_id == 1
    assert batch.failures[0].reason == "ValidationException: too long"


def test_exhausted_retries_become_a_failure(settings: Settings, client) -> None:
    with Stubber(client) as stub:
        for _ in range(6):
            stub.add_client_error(
                "invoke_model", service_error_code="ThrottlingException", http_status_code=429
            )
        batch = encoder_with(settings, client).encode_documents(RECIPES[:1])
        stub.assert_no_pending_responses()
    assert batch.ids == ()
    assert batch.failures[0].reason.startswith("ThrottlingException")


def test_query_is_sent_without_prefix(settings: Settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_response(
            "invoke_model",
            {"body": body(VECTOR, 4), "contentType": "application/json"},
            expected("vegan curry"),
        )
        vector = encoder_with(settings, client).encode_query("vegan curry")
    assert vector.shape == (1024,)


def test_wrong_dimension_is_a_failure(settings: Settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_response("invoke_model", {"body": body([0.1] * 10, 4), "contentType": "application/json"})
        batch = encoder_with(settings, client).encode_documents(RECIPES[:1])
    assert batch.failures[0].reason.startswith("unexpected vector size 10")


def test_client_config_has_timeouts_and_adaptive_retries(aws_env: None) -> None:
    settings = get_settings(env_file=None).model_copy(update={"titan_concurrency": 24})
    encoder = titan_encoder(settings)
    config: Any = encoder.client.meta.config  # botocore stubs omit the resolved option attributes
    assert config.connect_timeout == 5
    assert config.read_timeout == 60
    assert config.retries == {"mode": "adaptive", "total_max_attempts": 4}  # 3 retries + the first call
    assert config.max_pool_connections >= 24
    assert encoder.client.meta.region_name == "eu-north-1"
    assert encoder.revision is None


def test_missing_credentials_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(boto3.Session, "get_credentials", lambda _self: None)
    with pytest.raises(ConfigError, match="AWS credentials"):
        titan_encoder(get_settings(env_file=None))


def test_cost() -> None:
    assert PRICE_PER_MILLION_USD == 0.021
    assert PRICE_SOURCE == "AWS Price List 2026-11-07, eu-north-1 on-demand"
    assert cost_usd(12_000_000) == pytest.approx(0.252)
    assert cost_usd(0) == 0.0


def test_encode_query_with_tokens_returns_vector_and_token_count(settings: Settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_response(
            "invoke_model",
            {"body": body(VECTOR, 7), "contentType": "application/json"},
            expected("vegan curry"),
        )
        vector, tokens = encoder_with(settings, client).encode_query_with_tokens("vegan curry")
    assert tokens == 7
    assert vector.shape == (1024,)


def test_encode_query_with_tokens_retries_throttling(settings: Settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("invoke_model", service_error_code="ThrottlingException", http_status_code=429)
        stub.add_response("invoke_model", {"body": body(VECTOR, 4), "contentType": "application/json"})
        _, tokens = encoder_with(settings, client).encode_query_with_tokens("soup")
        stub.assert_no_pending_responses()
    assert tokens == 4
