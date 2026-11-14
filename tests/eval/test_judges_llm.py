"""LLM judge prompt and reply tests (acceptance US4-3, FR-023, edge case: invalid replies)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from test_guide import _guide_text

from recipes_rag.dictionary import Diet
from recipes_rag.eval.guide import Guide, load_guide
from recipes_rag.eval.judges.base import JudgmentFailure, LlmReply, RecipeText
from recipes_rag.eval.judges.llm import (
    PROMPT_VERSION,
    PairContext,
    build_system_prompt,
    build_user_prompt,
    parse_reply,
    reply_schema,
)
from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints

RECIPE = RecipeText(1, "Lemon Cake", ("1 cup flour", "2 eggs"), ("Mix.", "Bake."))
CONTEXT = PairContext(
    recipe_id=1, question_id="topic:dev-feasible-01", judge_version="llm|m|b|p1|guide2", run_id="r"
)


@pytest.fixture
def guide(tmp_path: Path) -> Guide:
    path = tmp_path / "guide.toml"
    path.write_text(_guide_text(), encoding="utf-8")
    return load_guide(path)


def _query() -> EvalQuery:
    return EvalQuery(
        query_id="dev-feasible-01",
        text="please find me a dairy-free lemon thing for tonight",
        kind="feasible",
        split="dev",
        topic_kind="concrete",
        constraints=QueryConstraints(
            topic="cake",
            search_text="lemon cake",
            keywords=["lemon"],
            diets=[Diet.DAIRY_FREE],
            exclude_ingredients=[],
            require_ingredients=[],
        ),
        candidate_count=100,
        template_id="feasible-none",
        status="active",
    )


def _reply(content: dict[str, object], raw: str = "raw") -> LlmReply:
    return LlmReply(
        content=content,
        raw=raw,
        model="m",
        backend="b",
        tokens_in=1,
        tokens_out=1,
        latency_ms=1,
        cost_usd=Decimal(0),
    )


def test_topic_system_prompt_holds_the_instructions_and_the_scale(guide: Guide) -> None:
    system = build_system_prompt(guide, "topic")
    assert guide.topic.instructions in system
    for line in guide.topic.scale:
        assert line in system


def test_constraint_system_prompt_holds_the_general_rules(guide: Guide) -> None:
    system = build_system_prompt(guide, "constraint")
    for rule in guide.general_rules:
        assert rule in system
    assert "cannot_tell" in system


def test_topic_user_prompt_has_search_text_and_recipe_but_not_the_query_text() -> None:
    query = _query()
    prompt = build_user_prompt("topic", RECIPE, search_text=query.constraints.search_text)
    assert "lemon cake" in prompt
    assert "Lemon Cake" in prompt
    assert "1 cup flour" in prompt
    assert query.text not in prompt
    assert "dairy" not in prompt.lower()  # constraints never reach a topic judge


def test_constraint_user_prompt_has_the_question_and_the_recipe_only() -> None:
    prompt = build_user_prompt("constraint", RECIPE, question="Is egg an ingredient of this dish?")
    assert "Is egg an ingredient of this dish?" in prompt
    assert "2 eggs" in prompt


def test_prompt_version_is_one() -> None:
    assert PROMPT_VERSION == 1


def test_reply_schemas() -> None:
    topic = reply_schema("topic")
    assert topic["properties"] == {"grade": {"type": "integer", "minimum": 0, "maximum": 3}}  # type: ignore[index]
    assert topic["required"] == ["grade"]
    constraint = reply_schema("constraint")
    assert constraint["properties"] == {"answer": {"enum": ["yes", "no", "cannot_tell"]}}  # type: ignore[index]
    assert constraint["required"] == ["answer"]


@pytest.mark.parametrize(("grade", "expected"), [(0, "0"), (1, "1"), (2, "2"), (3, "3")])
def test_valid_topic_replies_are_accepted(grade: int, expected: str) -> None:
    assert parse_reply(_reply({"grade": grade}), "topic", CONTEXT) == expected


@pytest.mark.parametrize("answer", ["yes", "no", "cannot_tell"])
def test_valid_constraint_replies_are_accepted(answer: str) -> None:
    assert parse_reply(_reply({"answer": answer}), "constraint", CONTEXT) == answer


@pytest.mark.parametrize(
    ("content", "kind"),
    [
        ({"grade": 4}, "topic"),
        ({"grade": -1}, "topic"),
        ({"grade": "2"}, "topic"),
        ({"grade": 2.5}, "topic"),
        ({"grade": True}, "topic"),
        ({"grade": 2, "why": "x"}, "topic"),
        ({}, "topic"),
        ({"answer": "maybe"}, "constraint"),
        ({"answer": "yes", "extra": 1}, "constraint"),
        ({"grade": 2}, "constraint"),
        ({}, "constraint"),
    ],
)
def test_anything_else_is_an_invalid_reply_failure_with_the_raw_text(
    content: dict[str, object], kind: str
) -> None:
    result = parse_reply(_reply(content, raw="the raw text"), kind, CONTEXT)  # type: ignore[arg-type]
    assert isinstance(result, JudgmentFailure)
    assert result.reason == "invalid_reply"
    assert result.raw == "the raw text"
    assert (result.recipe_id, result.question_id, result.run_id) == (1, "topic:dev-feasible-01", "r")
    assert result.judge == "llm"
