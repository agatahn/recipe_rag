"""The V1 query parser: Claude Haiku turns a query into a `ParsedQuery` through forced tool use.

`ParsedQuery` is also the shape of the `v1_oracle` override (the ideal parse of a benchmark query).
The parser prompt lists the topic names and describes the fields; it does not list dictionary
entries, so the model never sees the vocabulary the filter is built on (FR-013).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from decimal import Decimal
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError
from tenacity.wait import wait_base

from recipes_rag.config import Settings
from recipes_rag.core.bedrock import call_with_retries, llm_cost_usd, make_client
from recipes_rag.core.llm_calls import CallRecorder, ModelCall
from recipes_rag.core.prompts import load_prompt
from recipes_rag.core.topics import Topic
from recipes_rag.dictionary import Diet
from recipes_rag.errors import ModelCallError, ParserError

log = logging.getLogger(__name__)

MAX_KEYWORDS = 8
TOOL_NAME = "parse_query"
READ_TIMEOUT_S = 60
ATTEMPTS = 2  # the first call and one retry on an invalid tool input


class ParsedQuery(BaseModel):
    """Hard constraints (diets, excluded and required ingredient phrases) and the soft fields."""

    topic: str | None = None  # a topic name from topics.toml, else None
    search_text: str = ""  # positive wording for the vector channel and the reranker
    keywords: list[str] = Field(default_factory=list, max_length=MAX_KEYWORDS)  # full-text channel
    diets: list[Diet] = Field(default_factory=list)
    exclude_ingredients: list[str] = Field(default_factory=list)
    require_ingredients: list[str] = Field(default_factory=list)


class QueryParser(Protocol):
    def parse(self, query: str, *, run_id: str, query_id: str, variant: str) -> ParsedQuery: ...


def tool_schema() -> dict[str, Any]:
    text_list = {"type": "array", "items": {"type": "string"}}
    return {
        "type": "object",
        "properties": {
            "topic": {"type": ["string", "null"], "description": "a topic from the list, or null"},
            "search_text": {"type": "string", "description": "positive wording, no exclusions or diets"},
            "keywords": {**text_list, "maxItems": MAX_KEYWORDS},
            "diets": {**text_list, "description": "vegan, vegetarian, gluten_free, dairy_free, nut_free"},
            "exclude_ingredients": text_list,
            "require_ingredients": text_list,
        },
        "required": ["search_text"],
    }


def render_prompt(topics: Sequence[Topic]) -> str:
    prompt = load_prompt("parser")
    listing = "\n".join(f"- {t.name}: {t.description}" for t in topics)
    return prompt.text.replace("{{topics}}", listing)


def normalize(raw: dict[str, Any], topic_names: frozenset[str]) -> ParsedQuery:
    """Validate a tool input: unknown topics become None and unknown diets are dropped, both logged."""
    data = dict(raw)
    topic = data.get("topic")
    if topic is not None and topic not in topic_names:
        log.info("parser returned an unknown topic %r; set to None", topic)
        data["topic"] = None
    valid = {d.value for d in Diet}
    given = data.get("diets") or []
    diets = [d for d in given if d in valid]
    if len(diets) != len(given):
        log.info("parser returned diets outside the five: %s", given)
    data["diets"] = diets
    return ParsedQuery.model_validate(data)


class BedrockQueryParser:
    def __init__(
        self,
        settings: Settings,
        topics: Sequence[Topic],
        *,
        client: Any | None = None,
        recorder: CallRecorder,
        wait: wait_base | None = None,
    ) -> None:
        self._settings = settings
        self._client = (
            client
            if client is not None
            else make_client(settings, "bedrock-runtime", read_timeout_s=READ_TIMEOUT_S)
        )
        self._topics = frozenset(t.name for t in topics)
        self._system = render_prompt(topics)
        self._recorder = recorder
        self._wait = wait

    def _request(self, query: str) -> dict[str, Any]:
        return {
            "modelId": self._settings.parser_model_id,
            "system": [{"text": self._system}],
            "messages": [{"role": "user", "content": [{"text": query}]}],
            "toolConfig": {
                "tools": [
                    {
                        "toolSpec": {
                            "name": TOOL_NAME,
                            "description": "Report the parsed constraints and search fields.",
                            "inputSchema": {"json": tool_schema()},
                        }
                    }
                ],
                "toolChoice": {"tool": {"name": TOOL_NAME}},
            },
            "inferenceConfig": {"maxTokens": 400, "temperature": 0},
        }

    def parse(self, query: str, *, run_id: str, query_id: str, variant: str) -> ParsedQuery:
        request = self._request(query)
        problem = "no attempt made"
        for _ in range(ATTEMPTS):
            started = time.perf_counter()
            try:
                outcome = call_with_retries(
                    lambda: self._client.converse(**request), what="parser", wait=self._wait
                )
            except ModelCallError:
                self._record(run_id, query_id, variant, None, None, started, ok=False)
                raise
            response = outcome.value
            usage = response.get("usage", {})
            tokens_in, tokens_out = int(usage.get("inputTokens", 0)), int(usage.get("outputTokens", 0))
            parsed, problem = self._read(response)
            self._record(run_id, query_id, variant, tokens_in, tokens_out, started, ok=parsed is not None)
            if parsed is not None:
                return parsed
            log.warning("parser output rejected (%s) for %s", problem, query_id)
        raise ParserError(f"parser output is invalid after {ATTEMPTS} attempts: {problem}")

    def _read(self, response: dict[str, Any]) -> tuple[ParsedQuery | None, str]:
        parts = response.get("output", {}).get("message", {}).get("content", [])
        uses = [p["toolUse"] for p in parts if "toolUse" in p and p["toolUse"].get("name") == TOOL_NAME]
        if not uses:
            return None, "no parse_query tool call"
        try:
            return normalize(uses[0].get("input", {}), self._topics), ""
        except ValidationError as exc:
            return None, str(exc).splitlines()[0]

    def _record(
        self,
        run_id: str,
        query_id: str,
        variant: str,
        tokens_in: int | None,
        tokens_out: int | None,
        started: float,
        *,
        ok: bool,
    ) -> None:
        cost = (
            llm_cost_usd(self._settings, tokens_in, tokens_out)
            if tokens_in is not None and tokens_out is not None
            else Decimal(0)
        )
        self._recorder(
            ModelCall(
                run_id=run_id,
                query_id=query_id,
                variant=variant,
                step="parse",
                model=self._settings.parser_model_id,
                backend="bedrock",
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=round((time.perf_counter() - started) * 1000),
                cost_usd=cost,
                cost_equivalent_usd=None,
                status="ok" if ok else "error",
            )
        )
