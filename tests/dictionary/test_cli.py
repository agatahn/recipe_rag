"""Entry points on a synthetic sample; the NER column is poisoned and must never be requested."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from recipes_rag.dictionary.tag import main as tag_main

SAMPLE_STEM = "recipes_test"


@pytest.fixture
def sample_path(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "id": [10, 11, 12],
            "ingredients": [
                ["2 cups flour", "1 cup milk", "Frosting:"],
                ["1 dragon fruit", "2 tbsp olive oil"],
                ["3 eggs", "1 cup almond milk"],
            ],
            "directions": [["Mix."], ["Serve with crackers."], ["Bake."]],
            "NER": [["POISON"], ["POISON"], ["POISON"]],
        }
    )
    path = tmp_path / f"{SAMPLE_STEM}.parquet"
    frame.to_parquet(path, index=False)
    return path


@pytest.fixture
def spy_read_parquet(monkeypatch: pytest.MonkeyPatch) -> list[list[str] | None]:
    requested: list[list[str] | None] = []
    original = pd.read_parquet

    def spy(path: object, *args: object, **kwargs: object) -> pd.DataFrame:
        columns = kwargs.get("columns")
        requested.append(list(columns) if isinstance(columns, list) else None)
        return original(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pd, "read_parquet", spy)
    return requested


def run_tag(sample: Path, data_dir: Path, *extra: str) -> int:
    return tag_main(["--sample", str(sample), "--data-dir", str(data_dir), *extra])


def test_tag_recipes_writes_tags_and_coverage_report(
    sample_path: Path, tmp_path: Path, write_dictionary: Callable[[str], Path], small_toml: str
) -> None:
    data_dir = tmp_path / "out"
    assert run_tag(sample_path, data_dir, "--dictionary", str(write_dictionary(small_toml))) == 0

    tags = pd.read_parquet(data_dir / "tags" / f"{SAMPLE_STEM}_tags.parquet")
    assert list(tags.columns) == ["id", "ingredient_terms", "all_terms", "diets"]
    assert tags["id"].dtype == "int64"
    assert len(tags) == 3
    first = tags.set_index("id").loc[10]
    assert list(first["ingredient_terms"]) == sorted(first["ingredient_terms"])
    assert "flour" in list(first["ingredient_terms"])
    assert "gluten_free" not in list(first["diets"])

    coverage = json.loads((data_dir / "stats" / "dictionary_coverage.json").read_text(encoding="utf-8"))
    assert coverage["recipes_total"] == 3
    assert (data_dir / "stats" / "dictionary_coverage.md").is_file()


def test_tag_recipes_requests_only_id_and_ingredients(
    sample_path: Path,
    tmp_path: Path,
    spy_read_parquet: list[list[str] | None],
    write_dictionary: Callable[[str], Path],
    small_toml: str,
) -> None:
    assert run_tag(sample_path, tmp_path / "out", "--dictionary", str(write_dictionary(small_toml))) == 0
    sample_reads = [columns for columns in spy_read_parquet if columns is not None and "id" in columns]
    assert sample_reads == [["id", "ingredients"]]
    assert all(columns is None or "NER" not in columns for columns in spy_read_parquet)


def test_tag_recipes_fails_on_a_missing_column(tmp_path: Path) -> None:
    path = tmp_path / "bad.parquet"
    pd.DataFrame({"id": [1]}).to_parquet(path, index=False)
    assert run_tag(path, tmp_path / "out") == 1


def test_tag_recipes_fails_on_a_missing_sample(tmp_path: Path) -> None:
    assert run_tag(tmp_path / "missing.parquet", tmp_path / "out") == 1


def test_tag_recipes_fails_on_an_invalid_dictionary(
    sample_path: Path, tmp_path: Path, write_dictionary: Callable[[str], Path]
) -> None:
    assert (
        run_tag(sample_path, tmp_path / "out", "--dictionary", str(write_dictionary("schema_version = 9")))
        == 1
    )
