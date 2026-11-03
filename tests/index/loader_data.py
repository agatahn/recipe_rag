"""Synthetic sample and tags parquets in the block 1 / block 2 layouts, for loader tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

NER_SENTINEL = "NER-SENTINEL-MUST-NOT-LEAK"


@dataclass(frozen=True)
class FakeRecipe:
    id: int
    title: str
    ingredients: tuple[str, ...] = ("1 cup water",)
    directions: tuple[str, ...] = ("Boil.",)
    domain: str = "example.com"
    ingredient_terms: tuple[str, ...] = ()
    all_terms: tuple[str, ...] = ()
    diets: tuple[str, ...] = field(default=())


def write_sample(path: Path, recipes: Sequence[FakeRecipe]) -> Path:
    frame = pd.DataFrame(
        {
            "id": pd.Series([r.id for r in recipes], dtype="int64"),
            "title": [r.title for r in recipes],
            "ingredients": [list(r.ingredients) for r in recipes],
            "directions": [list(r.directions) for r in recipes],
            "link": [f"https://{r.domain}/{r.id}" for r in recipes],
            "source": ["Gathered"] * len(recipes),
            "domain": [r.domain for r in recipes],
            "NER": [[NER_SENTINEL] for _ in recipes],
        }
    )
    frame.to_parquet(path, index=False)
    return path


def write_tags(path: Path, recipes: Sequence[FakeRecipe]) -> Path:
    frame = pd.DataFrame(
        {
            "id": pd.Series([r.id for r in recipes], dtype="int64"),
            "ingredient_terms": [list(r.ingredient_terms) for r in recipes],
            "all_terms": [list(r.all_terms) for r in recipes],
            "diets": [list(r.diets) for r in recipes],
        }
    )
    frame.to_parquet(path, index=False)
    return path


def write_both(tmp_path: Path, recipes: Sequence[FakeRecipe]) -> tuple[Path, Path]:
    return write_sample(tmp_path / "sample.parquet", recipes), write_tags(tmp_path / "tags.parquet", recipes)
