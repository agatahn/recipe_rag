"""Judge input and version tests (FR-002, FR-023, FR-024, acceptance US4-6)."""

from __future__ import annotations

import dataclasses

import pytest

from recipes_rag.config import Settings
from recipes_rag.errors import JudgeConfigError
from recipes_rag.eval.judges.base import (
    RecipeText,
    base_model_name,
    check_judge_model,
    decider_version,
    llm_version,
    render_recipe,
)

RECIPE = RecipeText(
    recipe_id=7,
    title="Lemon Cake",
    ingredients=("1 cup flour", "2 eggs"),
    directions=("Mix.", "Bake for 30 minutes."),
)


def test_recipe_text_has_only_the_blind_fields() -> None:
    names = [f.name for f in dataclasses.fields(RecipeText)]
    assert names == ["recipe_id", "title", "ingredients", "directions"]


def test_render_recipe_has_title_ingredients_and_directions_only() -> None:
    text = render_recipe(RECIPE)
    for part in ("Lemon Cake", "1 cup flour", "2 eggs", "Mix.", "Bake for 30 minutes."):
        assert part in text
    assert "recipe_id" not in text


def test_render_recipe_is_deterministic() -> None:
    assert render_recipe(RECIPE) == render_recipe(RECIPE)


def test_decider_version_format() -> None:
    version = decider_version(
        repo="StrandsAgents/strands-decider-2B-hobson-v21",
        revision="2b52a62abcdef",
        base_revision="b1485b2ffff",
        question_template_version=1,
        guide_version=3,
    )
    assert version == "decider|StrandsAgents/strands-decider-2B-hobson-v21@2b52a62|base@b1485b2|q1|guide3"


def test_llm_version_format() -> None:
    assert (
        llm_version(model="claude-sonnet-4-6", backend="claude_code", prompt_version=1, guide_version=2)
        == "llm|claude-sonnet-4-6|claude_code|p1|guide2"
    )


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("eu.anthropic.claude-haiku-4-5-20251001-v1:0", "anthropic.claude-haiku-4-5-20251001"),
        ("anthropic.claude-haiku-4-5-20251001-v1:0", "anthropic.claude-haiku-4-5-20251001"),
        ("eu.anthropic.claude-sonnet-4-6", "anthropic.claude-sonnet-4-6"),
        ("claude-sonnet-4-6", "claude-sonnet-4-6"),
    ],
)
def test_base_model_name_drops_region_prefix_and_version_suffix(model_id: str, expected: str) -> None:
    assert base_model_name(model_id) == expected


def test_default_settings_pass_the_model_check() -> None:
    check_judge_model(Settings())


@pytest.mark.parametrize("field", ["parser_model_id", "answer_model_id"])
def test_judge_model_equal_to_a_system_model_is_rejected(field: str) -> None:
    same = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    settings = Settings(
        llm_judge_model="claude-haiku-4-5-20251001",
        bedrock_judge_model_id="eu.anthropic.claude-haiku-4-5-20251001",
        parser_model_id=same if field == "parser_model_id" else Settings().parser_model_id,
        answer_model_id=same if field == "answer_model_id" else Settings().answer_model_id,
    )
    with pytest.raises(JudgeConfigError, match="differ"):
        check_judge_model(settings)
