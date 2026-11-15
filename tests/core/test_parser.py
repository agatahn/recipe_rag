"""The Bedrock query parser (T029): forced tool use, normalisation, one retry, call records."""

from __future__ import annotations

from typing import Any

import pytest
from tenacity import wait_none

from recipes_rag.config import get_settings
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.parser import TOOL_NAME, BedrockQueryParser, ParsedQuery
from recipes_rag.core.topics import load_topics
from recipes_rag.dictionary import Diet, load_dictionary
from recipes_rag.errors import ParserError

TOPICS = load_topics()


class FakeClient:
    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.requests.append(kwargs)
        return self.responses.pop(0)


def tool_response(tool_input: dict[str, Any]) -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"toolUse": {"toolUseId": "t1", "name": TOOL_NAME, "input": tool_input}}],
            }
        },
        "usage": {"inputTokens": 500, "outputTokens": 40},
    }


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    return get_settings(env_file=None)


def parser(settings, client: FakeClient, calls: list[ModelCall]) -> BedrockQueryParser:
    return BedrockQueryParser(settings, TOPICS, client=client, recorder=calls.append, wait=wait_none())


def parse(p: BedrockQueryParser) -> ParsedQuery:
    return p.parse("vegan curry no peanuts", run_id="r", query_id="q", variant="v1")


def test_the_request_forces_one_tool_with_the_parsed_query_schema(settings) -> None:
    client = FakeClient(tool_response({"search_text": "curry"}))
    parse(parser(settings, client, []))
    request = client.requests[0]
    (tool,) = request["toolConfig"]["tools"]
    assert tool["toolSpec"]["name"] == TOOL_NAME
    assert set(tool["toolSpec"]["inputSchema"]["json"]["properties"]) == set(ParsedQuery.model_fields)
    assert request["toolConfig"]["toolChoice"] == {"tool": {"name": TOOL_NAME}}
    assert request["inferenceConfig"]["temperature"] == 0
    assert request["modelId"] == settings.parser_model_id
    assert request["messages"][0]["content"][0]["text"] == "vegan curry no peanuts"


def test_the_prompt_lists_topics_and_no_dictionary_vocabulary(settings) -> None:
    client = FakeClient(tool_response({"search_text": "curry"}))
    parse(parser(settings, client, []))
    system = client.requests[0]["system"][0]["text"]
    assert all(topic.name in system for topic in TOPICS)
    assert "{{topics}}" not in system
    sample = [e for e in load_dictionary().entries if len(e.split()) >= 2][:200]
    assert sum(entry in system for entry in sample) <= 2  # only incidental words from the examples


def test_a_valid_tool_input_becomes_a_parsed_query(settings) -> None:
    client = FakeClient(
        tool_response(
            {
                "topic": TOPICS[0].name,
                "search_text": "curry",
                "keywords": ["curry"],
                "diets": ["vegan"],
                "exclude_ingredients": ["peanuts"],
            }
        )
    )
    result = parse(parser(settings, client, []))
    assert result.topic == TOPICS[0].name
    assert result.diets == [Diet.VEGAN]
    assert result.exclude_ingredients == ["peanuts"]


def test_unknown_topic_and_diets_are_normalised(settings) -> None:
    client = FakeClient(
        tool_response({"topic": "space food", "search_text": "x", "diets": ["vegan", "keto"]})
    )
    result = parse(parser(settings, client, []))
    assert result.topic is None
    assert result.diets == [Diet.VEGAN]


def test_an_invalid_input_is_retried_once_then_raises(settings) -> None:
    bad = tool_response({"search_text": "x", "keywords": [str(i) for i in range(12)]})
    client, calls = FakeClient(bad, bad), []
    with pytest.raises(ParserError):
        parse(parser(settings, client, calls))
    assert len(client.requests) == 2
    assert [c.status for c in calls] == ["error", "error"]


def test_the_retry_can_succeed_and_each_attempt_is_recorded(settings) -> None:
    bad = tool_response({"search_text": "x", "keywords": [str(i) for i in range(12)]})
    client, calls = FakeClient(bad, tool_response({"search_text": "curry"})), []
    assert parse(parser(settings, client, calls)).search_text == "curry"
    assert [(c.step, c.status) for c in calls] == [("parse", "error"), ("parse", "ok")]
    assert all(c.tokens_in == 500 and c.backend == "bedrock" for c in calls)


def test_a_response_without_the_tool_call_is_invalid(settings) -> None:
    text_only = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Sure!"}]}},
        "usage": {"inputTokens": 5, "outputTokens": 2},
    }
    with pytest.raises(ParserError, match="tool call"):
        parse(parser(settings, FakeClient(text_only, text_only), []))


def test_the_prompt_examples_use_only_listed_topics_and_always_give_keywords(settings) -> None:
    import re

    from recipes_rag.core.prompts import load_prompt

    text = load_prompt("parser").text
    names = {t.name for t in TOPICS}
    examples = text.split("Examples (request, then fields):")[1].split("Topics:")[0]
    used = re.findall(r"topic ([a-z][a-z ]*?);", examples)
    assert used
    assert all(u == "null" or u in names for u in used)
    assert examples.count("keywords") >= examples.count("topic ")  # every example gives keywords
    assert load_prompt("parser").version == 3


def test_the_prompt_tells_the_model_to_require_ingredients_after_with_phrases() -> None:
    from recipes_rag.core.prompts import load_prompt

    text = load_prompt("parser").text.lower()
    for cue in ('"with"', '"made with"', '"that uses"'):
        assert cue in text
    assert "even an unusual one" in text
