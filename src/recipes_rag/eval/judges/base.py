"""Judge value types, protocols and version strings.

FR-023: a judge sees the recipe title, ingredient lines and directions plus the question, and nothing
else. `RecipeText` therefore has no tags, ground-truth fields, rank or variant.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, Protocol

from recipes_rag.config import Settings
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.errors import JudgeConfigError

REVISION_LENGTH = 7
REGION_PREFIX = re.compile(r"^[a-z]{2,6}\.(?=anthropic\.)")
VERSION_SUFFIX = re.compile(r"-v\d+(?::\d+)?$")
PROVIDER_PREFIX = "anthropic."
LLM_VARIANT = "judge:llm"

FailureReason = Literal["timeout", "throttled", "invalid_reply", "context_leak", "too_long"]


@dataclass(frozen=True)
class Question:
    question_id: str  # diet:vegan | contains:egg | contains_derived:egg | topic:<query_id>
    text: str  # verbatim from the annotation guide


@dataclass(frozen=True)
class RecipeText:
    """What a judge may read (FR-023): deliberately no tags, no ground truth, no rank, no variant."""

    recipe_id: int
    title: str
    ingredients: tuple[str, ...]
    directions: tuple[str, ...]


@dataclass(frozen=True)
class Judgment:
    """One raw judge answer; thresholds are applied later, never stored (J2)."""

    recipe_id: int
    question_id: str  # diet:vegan | contains:egg | contains_derived:egg | topic:<query_id>
    judge: str  # decider | llm
    judge_version: str
    run_id: str
    answer: str  # yes | no | cannot_tell | 0..3
    confidence: float | None  # Decider P(yes)


@dataclass(frozen=True)
class JudgmentFailure:
    """A failed attempt (J3); never a judgment."""

    recipe_id: int
    question_id: str
    judge: str
    judge_version: str
    run_id: str
    reason: FailureReason
    raw: str | None = None
    permanent: bool = False


@dataclass(frozen=True)
class LlmReply:
    """One structured LLM answer with what the call used."""

    content: Mapping[str, object]
    raw: str
    model: str
    backend: str
    tokens_in: int | None
    tokens_out: int | None
    latency_ms: int | None
    cost_usd: Decimal
    cost_equivalent_usd: Decimal | None = None


@dataclass(frozen=True)
class JudgeResult:
    """What one judge call produced for one recipe: raw judgments and failed attempts (J3)."""

    judgments: list[Judgment]
    failures: list[JudgmentFailure]


class ConstraintJudge(Protocol):
    """Decider, or the FR-021a replacement."""

    @property
    def version(self) -> str: ...

    def judge(self, recipe: RecipeText, questions: Sequence[Question], *, run_id: str) -> JudgeResult: ...


class LlmBackend(Protocol):
    """`claude_code` or `bedrock`; raises UsageLimitError, ContextLeakError or JudgeCallError."""

    name: str

    def complete(self, system: str, user: str, schema: Mapping[str, object]) -> LlmReply: ...


def reply_to_call(
    reply: LlmReply, *, run_id: str, query_id: str, step: str, status: Literal["ok", "error"] = "ok"
) -> ModelCall:
    """The `llm_calls` record of one judge call (FR-010): subscription calls cost 0, keep the list price."""
    return ModelCall(
        run_id=run_id,
        query_id=query_id,
        variant=LLM_VARIANT,
        step=step,
        model=reply.model,
        backend=reply.backend,
        tokens_in=reply.tokens_in,
        tokens_out=reply.tokens_out,
        latency_ms=reply.latency_ms,
        cost_usd=reply.cost_usd,
        cost_equivalent_usd=reply.cost_equivalent_usd,
        status=status,
    )


def render_recipe(recipe: RecipeText) -> str:
    """The recipe as judge input: title, ingredient lines and directions, in that order."""
    ingredients = "\n".join(f"- {line}" for line in recipe.ingredients)
    directions = "\n".join(f"- {line}" for line in recipe.directions)
    return f"Title: {recipe.title}\n\nIngredients:\n{ingredients}\n\nDirections:\n{directions}\n"


def decider_version(
    *,
    repo: str,
    revision: str,
    base_revision: str,
    question_template_version: int,
    guide_version: int,
) -> str:
    return (
        f"decider|{repo}@{revision[:REVISION_LENGTH]}|base@{base_revision[:REVISION_LENGTH]}"
        f"|q{question_template_version}|guide{guide_version}"
    )


def llm_version(*, model: str, backend: str, prompt_version: int, guide_version: int) -> str:
    return f"llm|{model}|{backend}|p{prompt_version}|guide{guide_version}"


def base_model_name(model_id: str) -> str:
    """A model id without the Region prefix (`eu.`) and the version suffix (`-v1:0`)."""
    return VERSION_SUFFIX.sub("", REGION_PREFIX.sub("", model_id))


def _comparable(model_id: str) -> str:
    return base_model_name(model_id).removeprefix(PROVIDER_PREFIX)


def check_judge_model(settings: Settings) -> None:
    """FR-002: the LLM judge must be a different base model from the parser and the answer model."""
    system_models = {_comparable(settings.parser_model_id), _comparable(settings.answer_model_id)}
    for judge_model in (settings.llm_judge_model, settings.bedrock_judge_model_id):
        if _comparable(judge_model) in system_models:
            raise JudgeConfigError(
                f"the LLM judge model {judge_model!r} must differ from the parser and answer models "
                f"({settings.parser_model_id!r}, {settings.answer_model_id!r}); see FR-002"
            )
