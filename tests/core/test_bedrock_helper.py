"""The system's AWS client helper (T010): Region, timeouts, retries and error classes (FR-005)."""

from __future__ import annotations

from decimal import Decimal

import boto3
import pytest
from botocore.exceptions import EndpointConnectionError, TokenRetrievalError
from botocore.stub import Stubber
from tenacity import wait_none

from recipes_rag.config import get_settings
from recipes_rag.core.bedrock import (
    BACKOFF_CAP_S,
    MAX_ATTEMPTS,
    call_with_retries,
    llm_cost_usd,
    make_client,
)
from recipes_rag.errors import ConfigError, CredentialsExpiredError, ModelCallError

CONVERSE_OK = {
    "output": {"message": {"role": "assistant", "content": [{"text": "OK"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 10, "outputTokens": 2, "totalTokens": 12},
    "metrics": {"latencyMs": 120},
}
REQUEST = {
    "modelId": "eu.anthropic.claude-haiku-4-5-20251001-v1:0",
    "messages": [{"role": "user", "content": [{"text": "Reply with OK."}]}],
}


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch):
    for name in ("AWS_PROFILE", "RECIPES_RAG_AWS_PROFILE", "AWS_REGION", "RECIPES_RAG_AWS_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    return get_settings(env_file=None)


@pytest.fixture
def client():
    return boto3.client(
        "bedrock-runtime",
        region_name="eu-north-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )


def test_client_uses_the_project_region_timeouts_and_adaptive_retries(settings) -> None:
    runtime = make_client(settings, "bedrock-runtime", read_timeout_s=42)
    config = runtime.meta.config
    assert runtime.meta.region_name == "eu-north-1"
    assert config.connect_timeout == 5
    assert config.read_timeout == 42
    assert config.retries is not None
    assert config.retries.get("mode") == "adaptive"


def test_missing_credentials_are_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "nonexistent-config")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "nonexistent-credentials")
    with pytest.raises(ConfigError, match="aws login"):
        make_client(get_settings(env_file=None), "bedrock-runtime")


def test_success_returns_the_value_and_no_retries(client) -> None:
    with Stubber(client) as stub:
        stub.add_response("converse", CONVERSE_OK, REQUEST)
        outcome = call_with_retries(lambda: client.converse(**REQUEST), what="haiku", wait=wait_none())
    assert outcome.value["usage"]["inputTokens"] == 10
    assert outcome.retries == 0


@pytest.mark.parametrize(
    "code", ["ThrottlingException", "ServiceUnavailableException", "ModelTimeoutException"]
)
def test_transient_errors_are_retried(client, code: str) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("converse", service_error_code=code, http_status_code=429)
        stub.add_client_error("converse", service_error_code=code, http_status_code=429)
        stub.add_response("converse", CONVERSE_OK, REQUEST)
        outcome = call_with_retries(lambda: client.converse(**REQUEST), what="haiku", wait=wait_none())
    assert outcome.retries == 2


def test_retries_stop_after_the_limit(client) -> None:
    assert MAX_ATTEMPTS == 5
    assert BACKOFF_CAP_S == 30
    with Stubber(client) as stub:
        for _ in range(MAX_ATTEMPTS):
            stub.add_client_error("converse", service_error_code="ThrottlingException", http_status_code=429)
        with pytest.raises(ModelCallError, match=r"haiku.*5 attempts"):
            call_with_retries(lambda: client.converse(**REQUEST), what="haiku", wait=wait_none())


def test_connection_errors_are_retried() -> None:
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise EndpointConnectionError(endpoint_url="https://bedrock-runtime.eu-north-1.amazonaws.com")
        return "ok"

    outcome = call_with_retries(flaky, what="titan", wait=wait_none())
    assert (outcome.value, outcome.retries) == ("ok", 2)


@pytest.mark.parametrize("code", ["AccessDeniedException", "ResourceNotFoundException"])
def test_access_errors_are_config_errors_with_the_form_hint(client, code: str) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("converse", service_error_code=code, http_status_code=404)
        with pytest.raises(ConfigError, match="use-case form") as info:
            call_with_retries(lambda: client.converse(**REQUEST), what="haiku", wait=wait_none())
    assert "eu-north-1" in str(info.value) or "haiku" in str(info.value)


@pytest.mark.parametrize("code", ["ExpiredTokenException", "UnrecognizedClientException"])
def test_expired_login_stops_the_run(client, code: str) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("converse", service_error_code=code, http_status_code=403)
        with pytest.raises(CredentialsExpiredError, match="aws login"):
            call_with_retries(lambda: client.converse(**REQUEST), what="haiku", wait=wait_none())


def test_credential_refresh_failure_stops_the_run() -> None:
    def refresh_fails() -> None:
        raise TokenRetrievalError(provider="login", error_msg="session expired")

    with pytest.raises(CredentialsExpiredError, match="aws login"):
        call_with_retries(refresh_fails, what="titan", wait=wait_none())


def test_validation_errors_are_not_retried(client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("converse", service_error_code="ValidationException", http_status_code=400)
        with pytest.raises(ModelCallError, match="ValidationException"):
            call_with_retries(lambda: client.converse(**REQUEST), what="haiku", wait=wait_none())
        stub.assert_no_pending_responses()


def test_llm_cost_uses_the_configured_prices(settings) -> None:
    # defaults: 1.0 USD in, 5.0 USD out per million tokens
    assert llm_cost_usd(settings, 1_000_000, 200_000) == Decimal("2.000000")
    assert llm_cost_usd(settings, 0, 0) == Decimal("0")
