"""LLM judge prompts, reply schemas and reply parsing, shared by both backends (research R2, R3).

Constraint questions carry no query context; topic questions carry only the query's `search_text`
(FR-023). The same system and user text goes to Claude Code and to Bedrock, so a change here is a
new `PROMPT_VERSION` and with it a new judge version.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from recipes_rag.eval.guide import Guide
from recipes_rag.eval.judges.base import JudgmentFailure, LlmReply, RecipeText, render_recipe

PROMPT_VERSION = 1
JUDGE_NAME = "llm"
GRADES = (0, 1, 2, 3)
CONSTRAINT_ANSWERS = ("yes", "no", "cannot_tell")
Kind = Literal["constraint", "topic"]

CONSTRAINT_PREAMBLE = (
    "You judge one recipe against one question about it. Answer only from the recipe text. "
    'Reply with JSON only: {"answer": "yes" | "no" | "cannot_tell"}.'
)
TOPIC_PREAMBLE = (
    "You grade how well one recipe fits a search request. Answer only from the recipe text. "
    'Reply with JSON only: {"grade": 0 | 1 | 2 | 3}.'
)


@dataclass(frozen=True)
class PairContext:
    """Identifies the (recipe, question) pair a reply belongs to, for failure records."""

    recipe_id: int
    question_id: str
    judge_version: str
    run_id: str


def reply_schema(kind: Kind) -> dict[str, object]:
    if kind == "topic":
        return {
            "type": "object",
            "properties": {"grade": {"type": "integer", "minimum": 0, "maximum": 3}},
            "required": ["grade"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {"answer": {"enum": list(CONSTRAINT_ANSWERS)}},
        "required": ["answer"],
        "additionalProperties": False,
    }


def build_system_prompt(guide: Guide, kind: Kind) -> str:
    if kind == "topic":
        scale = "\n".join(guide.topic.scale)
        return f"{TOPIC_PREAMBLE}\n\n{guide.topic.instructions}\n\nScale:\n{scale}"
    rules = "\n".join(f"- {rule}" for rule in guide.general_rules)
    return f"{CONSTRAINT_PREAMBLE}\n\nRules:\n{rules}"


def build_user_prompt(
    kind: Kind, recipe: RecipeText, *, question: str | None = None, search_text: str | None = None
) -> str:
    """The user message: the question (constraint) or the search text (topic), then the recipe."""
    if kind == "topic":
        if search_text is None:
            raise ValueError("a topic prompt needs the query's search_text")
        return f"Search request: {search_text}\n\nRecipe:\n{render_recipe(recipe)}"
    if question is None:
        raise ValueError("a constraint prompt needs the question text")
    return f"Question: {question}\n\nRecipe:\n{render_recipe(recipe)}"


def _answer(content: Mapping[str, object], kind: Kind) -> str | None:
    if kind == "topic":
        grade = content.get("grade")
        if set(content) == {"grade"} and type(grade) is int and grade in GRADES:
            return str(grade)
        return None
    answer = content.get("answer")
    if set(content) == {"answer"} and isinstance(answer, str) and answer in CONSTRAINT_ANSWERS:
        return answer
    return None


def parse_reply(reply: LlmReply, kind: Kind, context: PairContext) -> str | JudgmentFailure:
    """The raw answer (`yes`/`no`/`cannot_tell` or `0`-`3`), or an `invalid_reply` failure."""
    answer = _answer(reply.content, kind)
    if answer is not None:
        return answer
    return JudgmentFailure(
        recipe_id=context.recipe_id,
        question_id=context.question_id,
        judge=JUDGE_NAME,
        judge_version=context.judge_version,
        run_id=context.run_id,
        reason="invalid_reply",
        raw=reply.raw,
    )
