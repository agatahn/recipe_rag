"""The answer step (T017): what the model sees, how the call is recorded, what the prompt says."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from botocore.exceptions import ClientError
from tenacity import wait_none

from recipes_rag.config import get_settings
from recipes_rag.core.answer import BedrockAnswerer
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.prompts import load_prompt
from recipes_rag.core.search import RecipeDoc
from recipes_rag.errors import ModelCallError

DOCS = (
    RecipeDoc(7, "Peanut curry", ("1 cup rice", "2 tbsp curry paste"), ("Boil the rice. " * 80,), "t"),
    RecipeDoc(3, "Lentil soup", ("1 cup lentils",), ("Simmer.",), "t"),
)


class FakeClient:
    def __init__(self, response: dict[str, Any] | Exception) -> None:
        self.response = response
        self.requests: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.requests.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


OK = {
    "output": {"message": {"role": "assistant", "content": [{"text": "Try the curry."}]}},
    "usage": {"inputTokens": 1000, "outputTokens": 100},
    "metrics": {"latencyMs": 250},
}


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch):
    for name in ("AWS_PROFILE", "RECIPES_RAG_AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    return get_settings(env_file=None)


def answerer(settings, client: FakeClient, calls: list[ModelCall]) -> BedrockAnswerer:
    return BedrockAnswerer(settings, client=client, recorder=calls.append, wait=wait_none())


def test_request_has_query_and_recipes_in_rank_order(settings) -> None:
    client = FakeClient(OK)
    result = answerer(settings, client, []).answer(
        "vegan curry", DOCS, run_id="r", query_id="q", variant="v0_titan"
    )
    request = client.requests[0]
    assert request["inferenceConfig"] == {"maxTokens": settings.answer_max_tokens, "temperature": 0}
    assert request["modelId"] == settings.answer_model_id
    text = request["messages"][0]["content"][0]["text"]
    assert "vegan curry" in text
    assert text.index("Peanut curry") < text.index("Lentil soup")
    assert "id=7" in text
    assert "2 tbsp curry paste" in text
    directions = DOCS[0].directions[0]
    assert directions[: settings.answer_directions_chars] in text
    assert directions[: settings.answer_directions_chars + 20] not in text
    assert result.text == "Try the curry."


def test_the_call_is_recorded_with_tokens_latency_and_cost(settings) -> None:
    calls: list[ModelCall] = []
    answerer(settings, FakeClient(OK), calls).answer("q", DOCS, run_id="r", query_id="q1", variant="v1")
    (call,) = calls
    assert (call.step, call.backend, call.status) == ("answer", "bedrock", "ok")
    assert (call.run_id, call.query_id, call.variant) == ("r", "q1", "v1")
    assert (call.tokens_in, call.tokens_out) == (1000, 100)
    assert call.latency_ms is not None
    assert call.cost_usd == Decimal("0.001500")


def test_a_failed_call_is_recorded_and_raised(settings) -> None:
    error = ClientError({"Error": {"Code": "ValidationException", "Message": "bad"}}, "Converse")
    calls: list[ModelCall] = []
    with pytest.raises(ModelCallError):
        answerer(settings, FakeClient(error), calls).answer("q", DOCS, run_id="r", query_id="q", variant="v")
    assert [c.status for c in calls] == ["error"]


def test_the_prompt_has_a_version_and_no_guarantees() -> None:
    prompt = load_prompt("answer")
    assert prompt.version >= 1
    assert len(prompt.sha256) == 64
    lowered = prompt.text.lower()
    assert "never" in lowered
    assert "guarantee" in lowered
    for banned in ("100%", "safe for allergies"):
        assert banned not in lowered
    assert lowered.count("guarantee") == lowered.count("never guarantee")  # only inside the instruction


def test_prompt_asks_for_ingredient_list_wording_and_a_check_reminder() -> None:
    prompt = load_prompt("answer")
    assert prompt.version == 3
    lowered = prompt.text.lower()
    assert "ingredient list" in lowered
    assert "check the labels" in lowered
    assert "do not recommend it" in lowered  # conflicting ingredients are flagged, not recommended


def test_prompt_names_the_forbidden_claims() -> None:
    lowered = load_prompt("answer").text.lower()
    for phrase in ("peanut-free", "vegan-friendly", "without peanuts", "allergen-free"):
        assert phrase in lowered  # listed as not allowed
    assert "not allowed" in lowered
