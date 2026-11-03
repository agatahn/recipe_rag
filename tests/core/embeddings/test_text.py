from __future__ import annotations

import pytest

from recipes_rag.core.embeddings import build_text


def test_format() -> None:
    text = build_text("Pancakes", ["1 cup flour", "2 eggs"], ["Mix.", "Fry."])
    assert text == "Pancakes\n\nIngredients:\n1 cup flour\n2 eggs\n\nDirections:\nMix.\nFry."


def test_lines_are_stripped_and_empty_lines_dropped() -> None:
    text = build_text("  Soup ", ["  1 onion ", "", "   "], [" Boil. ", ""])
    assert text == "Soup\n\nIngredients:\n1 onion\n\nDirections:\nBoil."


def test_order_is_kept_and_output_is_deterministic() -> None:
    args = ("T", ["b", "a"], ["2", "1"])
    assert build_text(*args) == build_text(*args)
    assert build_text(*args).index("b") < build_text(*args).index("a")


@pytest.mark.parametrize("title", ["", "   "])
def test_blank_title_is_rejected(title: str) -> None:
    with pytest.raises(ValueError, match="title"):
        build_text(title, ["x"], ["y"])
