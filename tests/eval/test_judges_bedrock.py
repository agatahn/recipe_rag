"""Bedrock fallback backend tests with botocore Stubber (research R3)."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import boto3
import pytest
from botocore.stub import ANY, Stubber
from tenacity import wait_none

from recipes_rag.config import Settings
from recipes_rag.errors import JudgeCallError, JudgeConfigError
from recipes_rag.eval.judges.base import reply_to_call
from recipes_rag.eval.judges.bedrock import (
    INPUT_PER_MILLION_USD,
    OUTPUT_PER_MILLION_USD,
    BedrockBackend,
    make_client,
)
from recipes_rag.eval.judges.llm import reply_schema

SYSTEM = "You grade recipes."
USER = "Search request: lemon cake\n\nRecipe:\nTitle: Cake"
SCHEMA = reply_schema("topic")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    return boto3.client("bedrock-runtime", region_name="eu-north-1")


def _converse(text: str, tokens_in: int = 700, tokens_out: int = 12) -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": tokens_in,
            "outputTokens": tokens_out,
            "totalTokens": tokens_in + tokens_out,
        },
        "metrics": {"latencyMs": 640},
    }


def _backend(client, **settings: Any) -> BedrockBackend:
    return BedrockBackend(Settings(**settings), client=client, wait=wait_none())


def test_request_uses_the_judge_profile_and_the_same_texts(client) -> None:
    expected = {
        "modelId": "eu.anthropic.claude-sonnet-4-6",
        "system": [{"text": ANY}],
        "messages": [{"role": "user", "content": [{"text": USER}]}],
        "inferenceConfig": ANY,
    }
    with Stubber(client) as stub:
        stub.add_response("converse", _converse('{"grade": 3}'), expected)
        reply = _backend(client).complete(SYSTEM, USER, SCHEMA)
        stub.assert_no_pending_responses()
    assert reply.content == {"grade": 3}


def test_system_text_keeps_the_prompt_and_asks_for_json_only(client) -> None:
    seen: dict[str, Any] = {}

    def capture(params: dict[str, Any], **_: Any) -> None:
        seen.update(params)

    client.meta.events.register("provide-client-params.bedrock-runtime.Converse", capture)
    with Stubber(client) as stub:
        stub.add_response("converse", _converse('{"grade": 1}'))
        _backend(client).complete(SYSTEM, USER, SCHEMA)
    system_text = seen["system"][0]["text"]
    assert system_text.startswith(SYSTEM)
    assert "JSON" in system_text
    assert json.dumps(SCHEMA) in system_text
    assert seen["inferenceConfig"]["temperature"] == 0


def test_reply_cost_is_tokens_times_the_price_constants(client) -> None:
    with Stubber(client) as stub:
        stub.add_response("converse", _converse('{"grade": 2}', tokens_in=1_000_000, tokens_out=100_000))
        reply = _backend(client).complete(SYSTEM, USER, SCHEMA)
    assert reply.cost_usd == INPUT_PER_MILLION_USD + OUTPUT_PER_MILLION_USD / 10
    assert reply.cost_equivalent_usd is None
    assert (reply.tokens_in, reply.tokens_out) == (1_000_000, 100_000)
    assert reply.latency_ms == 640
    assert reply.model == "eu.anthropic.claude-sonnet-4-6"


def test_model_call_is_a_bedrock_call(client) -> None:
    with Stubber(client) as stub:
        stub.add_response("converse", _converse('{"answer": "yes"}'))
        reply = _backend(client).complete(SYSTEM, USER, reply_schema("constraint"))
    call = reply_to_call(reply, run_id="r", query_id="dev-feasible-01", step="judge_constraint")
    assert call.backend == "bedrock"
    assert call.cost_usd > Decimal(0)
    assert call.variant == "judge:llm"


@pytest.mark.parametrize("text", ['```json\n{"grade": 3}\n```', 'Here: {"grade": 3}'])
def test_json_in_a_fence_or_prose_is_still_read(client, text: str) -> None:
    with Stubber(client) as stub:
        stub.add_response("converse", _converse(text))
        assert _backend(client).complete(SYSTEM, USER, SCHEMA).content == {"grade": 3}


def test_text_that_is_not_json_gives_empty_content_and_the_raw_text(client) -> None:
    with Stubber(client) as stub:
        stub.add_response("converse", _converse("I would say three."))
        reply = _backend(client).complete(SYSTEM, USER, SCHEMA)
    assert reply.content == {}
    assert reply.raw == "I would say three."


def test_throttling_is_retried(client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("converse", service_error_code="ThrottlingException", http_status_code=429)
        stub.add_client_error("converse", service_error_code="ThrottlingException", http_status_code=429)
        stub.add_response("converse", _converse('{"grade": 0}'))
        reply = _backend(client).complete(SYSTEM, USER, SCHEMA)
        stub.assert_no_pending_responses()
    assert reply.content == {"grade": 0}


def test_persistent_throttling_stops_after_the_attempt_limit(client) -> None:
    attempts = 3
    with Stubber(client) as stub:
        for _ in range(attempts):
            stub.add_client_error("converse", service_error_code="ThrottlingException", http_status_code=429)
        with pytest.raises(JudgeCallError, match="ThrottlingException"):
            _backend(client, judge_max_attempts=attempts).complete(SYSTEM, USER, SCHEMA)
        stub.assert_no_pending_responses()


def test_validation_errors_are_not_retried(client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("converse", service_error_code="ValidationException", http_status_code=400)
        with pytest.raises(JudgeCallError, match="ValidationException"):
            _backend(client).complete(SYSTEM, USER, SCHEMA)
        stub.assert_no_pending_responses()


def test_access_denied_is_a_configuration_error(client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("converse", service_error_code="AccessDeniedException", http_status_code=403)
        with pytest.raises(JudgeConfigError, match="AccessDenied"):
            _backend(client).complete(SYSTEM, USER, SCHEMA)


def test_a_missing_use_case_form_is_a_configuration_error(client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error(
            "converse",
            service_error_code="ResourceNotFoundException",
            service_message="Model use case details have not been submitted for this account.",
            http_status_code=404,
        )
        with pytest.raises(JudgeConfigError, match="use case"):
            _backend(client).complete(SYSTEM, USER, SCHEMA)
        stub.assert_no_pending_responses()


def test_model_timeouts_are_retried(client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("converse", service_error_code="ModelTimeoutException", http_status_code=408)
        stub.add_response("converse", _converse('{"grade": 1}'))
        assert _backend(client).complete(SYSTEM, USER, SCHEMA).content == {"grade": 1}


def test_client_has_explicit_timeouts_and_adaptive_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    built = make_client(Settings())
    config: Any = built.meta.config
    assert config.retries["mode"] == "adaptive"
    assert config.connect_timeout == 5
    assert config.read_timeout == Settings().judge_timeout_s
    assert built.meta.region_name == "eu-north-1"
