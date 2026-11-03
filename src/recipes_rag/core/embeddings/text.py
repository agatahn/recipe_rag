"""The single embedding input format: every model gets exactly this text (constitution IV, R3)."""

from __future__ import annotations

from collections.abc import Sequence


def _lines(values: Sequence[str]) -> list[str]:
    return [line for line in (str(v).strip() for v in values) if line]


def build_text(title: str, ingredients: Sequence[str], directions: Sequence[str]) -> str:
    """Title, ingredient lines and direction steps, in that order, with section labels."""
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("recipe title is blank")
    return "\n".join(
        [
            clean_title,
            "",
            "Ingredients:",
            *_lines(ingredients),
            "",
            "Directions:",
            *_lines(directions),
        ]
    )
