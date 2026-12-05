"""Versioned prompt files (005-local-reranker)."""

from __future__ import annotations

import re

from recipes_rag.core.prompts import load_prompt

RERANK_INSTRUCTION = (
    "Given a short recipe search query naming a dish, cuisine, occasion, flavour or ingredient, "
    "judge whether the recipe is a good example of what the query asks for."
)


def test_rerank_instruction_prompt_loads_with_version() -> None:
    """AC-1.7: the Qwen3 instruction lives in the versioned prompt file `rerank_instruction.md`."""
    prompt = load_prompt("rerank_instruction")
    assert prompt.name == "rerank_instruction"
    assert prompt.version >= 1
    assert prompt.text == RERANK_INSTRUCTION
    assert re.fullmatch(r"[0-9a-f]{64}", prompt.sha256)
