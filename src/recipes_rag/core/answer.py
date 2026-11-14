"""The answer step: Claude Haiku on Bedrock writes a short recommendation over the returned recipes.

It sees the raw query and the recipes in rank order, and never changes which recipes are returned
(FR-011). Cost and latency go to the recorder as an `answer` call.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Protocol

from tenacity.wait import wait_base

from recipes_rag.config import Settings
from recipes_rag.core.bedrock import call_with_retries, llm_cost_usd, make_client
from recipes_rag.core.contradictions import Conflict, Constraints
from recipes_rag.core.llm_calls import CallRecorder, ModelCall
from recipes_rag.core.prompts import load_prompt
from recipes_rag.core.search import RecipeDoc
from recipes_rag.errors import ModelCallError

READ_TIMEOUT_S = 60

CONFLICT_TEXT = "These requirements contradict each other, so no recipe can satisfy them: {reasons}."
EMPTY_FILTER_TEXT = (
    "No recipe in the collection matches all of these requirements: {requirements}. Try relaxing one of them."
)


@dataclass(frozen=True)
class Answer:
    text: str
    retries: int
    latency_ms: int


class Answerer(Protocol):
    def answer(
        self, query: str, recipes: Sequence[RecipeDoc], *, run_id: str, query_id: str, variant: str
    ) -> Answer: ...


def format_recipes(recipes: Sequence[RecipeDoc], directions_chars: int) -> str:
    blocks: list[str] = []
    for rank, recipe in enumerate(recipes, 1):
        directions = " ".join(recipe.directions)[:directions_chars]
        ingredients = "\n".join(f"- {line}" for line in recipe.ingredients)
        blocks.append(
            f"[{rank}] id={recipe.id} {recipe.title}\nIngredients:\n{ingredients}\nDirections: {directions}"
        )
    return "\n\n".join(blocks)


class BedrockAnswerer:
    def __init__(
        self,
        settings: Settings,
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
        self._recorder = recorder
        self._wait = wait
        self._prompt = load_prompt("answer")

    def answer(
        self, query: str, recipes: Sequence[RecipeDoc], *, run_id: str, query_id: str, variant: str
    ) -> Answer:
        settings = self._settings
        message = (
            f"Request: {query}\n\nRecipes, best first:\n\n"
            f"{format_recipes(recipes, settings.answer_directions_chars)}"
        )
        request = {
            "modelId": settings.answer_model_id,
            "system": [{"text": self._prompt.text}],
            "messages": [{"role": "user", "content": [{"text": message}]}],
            "inferenceConfig": {"maxTokens": settings.answer_max_tokens, "temperature": 0},
        }
        started = time.perf_counter()
        try:
            outcome = call_with_retries(
                lambda: self._client.converse(**request), what="answer", wait=self._wait
            )
        except ModelCallError:
            self._record(run_id, query_id, variant, None, None, started, Decimal(0), "error")
            raise
        response = outcome.value
        usage = response.get("usage", {})
        tokens_in, tokens_out = int(usage.get("inputTokens", 0)), int(usage.get("outputTokens", 0))
        parts = response.get("output", {}).get("message", {}).get("content", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        latency_ms = self._record(
            run_id, query_id, variant, tokens_in, tokens_out, started,
            llm_cost_usd(settings, tokens_in, tokens_out), "ok",
        )  # fmt: skip
        return Answer(text=text, retries=outcome.retries, latency_ms=latency_ms)

    def _record(
        self,
        run_id: str,
        query_id: str,
        variant: str,
        tokens_in: int | None,
        tokens_out: int | None,
        started: float,
        cost: Decimal,
        status: str,
    ) -> int:
        latency_ms = round((time.perf_counter() - started) * 1000)
        self._recorder(
            ModelCall(
                run_id=run_id,
                query_id=query_id,
                variant=variant,
                step="answer",
                model=self._settings.answer_model_id,
                backend="bedrock",
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
                cost_usd=cost,
                cost_equivalent_usd=None,
                status="ok" if status == "ok" else "error",
            )
        )
        return latency_ms


def refusal_text(conflicts: Sequence[Conflict] | None, constraints: Constraints | None) -> str:
    """A templated explanation of a refusal; it makes no model call (constitution II).

    With conflicts it names them; without, it describes the constraints that admitted no recipe.
    """
    if conflicts:
        return CONFLICT_TEXT.format(reasons="; ".join(c.explanation for c in conflicts))
    parts: list[str] = []
    if constraints is not None:
        if constraints.diets:
            parts.append("diet " + ", ".join(sorted(d.replace("_", " ") for d in constraints.diets)))
        if constraints.require:
            parts.append("with " + ", ".join(sorted(constraints.require)))
        if constraints.exclude:
            parts.append("without " + ", ".join(sorted(constraints.exclude)))
    return EMPTY_FILTER_TEXT.format(requirements="; ".join(parts) or "the request")
