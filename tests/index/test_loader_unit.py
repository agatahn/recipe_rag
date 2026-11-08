from __future__ import annotations

from pathlib import Path

import pytest
from loader_data import NER_SENTINEL, FakeRecipe, write_both, write_sample, write_tags

from recipes_rag.errors import DatasetFormatError, IndexLoadError
from recipes_rag.index.loader import SAMPLE_COLUMNS, TAG_COLUMNS, prepare_rows

RECIPES = (
    FakeRecipe(1, "Omelette", ("2 eggs",), ("Whisk.", "Fry."), ingredient_terms=("egg",), all_terms=("egg",)),
    FakeRecipe(2, "Salad", ("1 lettuce",), ("Toss.",), diets=("vegan", "vegetarian")),
    FakeRecipe(3, "Mystery", ("Topping",), ("Serve.",)),
)


def test_sample_column_list_never_includes_ner() -> None:
    assert SAMPLE_COLUMNS == ("id", "title", "ingredients", "directions", "domain")
    assert TAG_COLUMNS == ("id", "ingredient_terms", "all_terms", "diets")


def test_prepared_rows_carry_text_and_tags_but_no_ner(tmp_path: Path) -> None:
    rows = prepare_rows(*write_both(tmp_path, RECIPES))
    assert list(rows.columns) == [
        "id",
        "title",
        "ingredients",
        "directions",
        "domain",
        "text",
        "ingredient_terms",
        "all_terms",
        "diets",
    ]
    assert NER_SENTINEL not in rows.to_string()
    first = rows.iloc[0]
    assert first["text"] == "Omelette\n\nIngredients:\n2 eggs\n\nDirections:\nWhisk.\nFry."
    assert list(first["ingredient_terms"]) == ["egg"]
    assert list(rows.iloc[1]["diets"]) == ["vegan", "vegetarian"]
    assert list(rows.iloc[2]["diets"]) == []  # nothing recognised: stays empty


def test_rows_are_ordered_by_id(tmp_path: Path) -> None:
    sample, tags = write_both(tmp_path, tuple(reversed(RECIPES)))
    assert prepare_rows(sample, tags)["id"].tolist() == [1, 2, 3]


def test_id_mismatch_lists_ids_and_counts(tmp_path: Path) -> None:
    sample = write_sample(tmp_path / "s.parquet", RECIPES)
    tags = write_tags(tmp_path / "t.parquet", (*RECIPES[:2], FakeRecipe(9, "Other")))
    with pytest.raises(IndexLoadError) as info:
        prepare_rows(sample, tags)
    message = str(info.value)
    assert "3" in message
    assert "9" in message
    assert "sample has 3" in message
    assert "tags have 3" in message


def test_mismatch_message_lists_at_most_20_ids(tmp_path: Path) -> None:
    many = tuple(FakeRecipe(i, f"R{i}") for i in range(1, 51))
    sample = write_sample(tmp_path / "s.parquet", many)
    tags = write_tags(tmp_path / "t.parquet", many[:5])
    with pytest.raises(IndexLoadError, match=r"45 id\(s\) only in the sample") as info:
        prepare_rows(sample, tags)
    listed = str(info.value).split("only in the sample (e.g. ")[1].split(")")[0]
    assert listed == str(list(range(6, 26)))


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    sample = write_sample(tmp_path / "s.parquet", (*RECIPES, RECIPES[0]))
    tags = write_tags(tmp_path / "t.parquet", RECIPES)
    with pytest.raises(IndexLoadError, match="duplicate"):
        prepare_rows(sample, tags)


def test_blank_title_is_a_load_error(tmp_path: Path) -> None:
    recipes = (*RECIPES, FakeRecipe(4, "  "))
    with pytest.raises(IndexLoadError, match=r"blank title.*4"):
        prepare_rows(*write_both(tmp_path, recipes))


def test_missing_file_is_a_format_error(tmp_path: Path) -> None:
    _, tags = write_both(tmp_path, RECIPES)
    with pytest.raises(DatasetFormatError, match="not found"):
        prepare_rows(tmp_path / "missing.parquet", tags)
