"""Entry points on a synthetic sample; the NER column is poisoned and must never be requested."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from recipes_rag.dictionary.measure_directions import main as measure_main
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


def run_measure(sample: Path, tags: Path, data_dir: Path, *extra: str) -> int:
    return measure_main(["--sample", str(sample), "--tags", str(tags), "--data-dir", str(data_dir), *extra])


@pytest.fixture
def tagged(sample_path: Path, tmp_path: Path) -> Path:
    """Tags of the synthetic sample made with the packaged dictionary."""
    assert run_tag(sample_path, tmp_path / "out") == 0
    return tmp_path / "out" / "tags" / f"{SAMPLE_STEM}_tags.parquet"


def test_measure_directions_writes_report_and_notes(sample_path: Path, tagged: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "out"
    assert run_measure(sample_path, tagged, data_dir) == 0

    notes = pd.read_parquet(data_dir / "stats" / "direction_notes.parquet")
    assert list(notes.columns) == ["recipe_id", "diet", "step_index", "line", "role", "cue"]
    assert notes.to_dict("records") == [
        {
            "recipe_id": 11,
            "diet": "gluten_free",
            "step_index": 0,
            "line": "Serve with crackers.",
            "role": "serving_or_variant",
            "cue": "serve with",
        }
    ]
    report = json.loads((data_dir / "stats" / "directions_mentions.json").read_text(encoding="utf-8"))
    assert {row["diet"] for row in report["per_diet"]} == {
        "vegan",
        "vegetarian",
        "gluten_free",
        "dairy_free",
        "nut_free",
    }
    assert report["label_accuracy"] is None
    assert (data_dir / "stats" / "directions_mentions.md").is_file()


def test_measure_directions_never_changes_the_tags(sample_path: Path, tagged: Path, tmp_path: Path) -> None:
    before = tagged.read_bytes()
    assert run_measure(sample_path, tagged, tmp_path / "out") == 0
    assert tagged.read_bytes() == before


def test_measure_directions_requests_only_the_needed_columns(
    sample_path: Path, tagged: Path, tmp_path: Path, spy_read_parquet: list[list[str] | None]
) -> None:
    assert run_measure(sample_path, tagged, tmp_path / "out") == 0
    assert ["id", "directions"] in spy_read_parquet
    assert all(columns is None or "NER" not in columns for columns in spy_read_parquet)


def test_measure_directions_reports_label_accuracy(sample_path: Path, tagged: Path, tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "recipe_id,step_index,diet,role\n11,0,gluten_free,serving_or_variant\n", encoding="utf-8"
    )
    data_dir = tmp_path / "out"
    assert run_measure(sample_path, tagged, data_dir, "--labels", str(labels)) == 0
    report = json.loads((data_dir / "stats" / "directions_mentions.json").read_text(encoding="utf-8"))
    assert report["label_accuracy"] == 1.0


def test_measure_directions_skips_a_missing_labels_file(
    sample_path: Path, tagged: Path, tmp_path: Path
) -> None:
    assert run_measure(sample_path, tagged, tmp_path / "out", "--labels", str(tmp_path / "none.csv")) == 0


def test_measure_directions_fails_on_a_missing_column(tagged: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad.parquet"
    pd.DataFrame({"id": [10]}).to_parquet(bad, index=False)
    assert run_measure(bad, tagged, tmp_path / "out") == 1


def test_measure_directions_fails_without_tags(sample_path: Path, tmp_path: Path) -> None:
    assert run_measure(sample_path, tmp_path / "missing.parquet", tmp_path / "out") == 1
