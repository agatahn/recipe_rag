import json
from pathlib import Path

import pandas as pd
import pytest

from recipes_rag.data.sampling import allocate, build_sample, extract_domain, parse_list
from recipes_rag.errors import DatasetFormatError


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        ("www.cookbooks.com/Recipe-Details.cfm?id=44874", "cookbooks.com"),
        ("https://www.allrecipes.com/recipe/1/", "allrecipes.com"),
        ("WWW.Food.com/recipe/x", "food.com"),
        ("tastykitchen.com:8080/a", "tastykitchen.com"),
        ("", "unknown"),
        (None, "unknown"),
    ],
)
def test_extract_domain(link, expected):
    assert extract_domain(link) == expected


def test_allocate_is_proportional_and_sums_to_n():
    quota = allocate({"a": 700, "b": 200, "c": 100}, 10)
    assert quota == {"a": 7, "b": 2, "c": 1}


def test_allocate_largest_remainder_is_deterministic():
    quota = allocate({"a": 1, "b": 1, "c": 1}, 2)
    assert sum(quota.values()) == 2
    assert quota == {"a": 1, "b": 1, "c": 0}


def test_allocate_returns_everything_when_n_exceeds_total():
    assert allocate({"a": 3, "b": 2}, 100) == {"a": 3, "b": 2}


def test_parse_list_handles_json_python_and_garbage():
    assert parse_list('["1 c. sugar", "2 eggs"]') == ["1 c. sugar", "2 eggs"]
    assert parse_list("['a', 'b']") == ["a", "b"]
    assert parse_list("") == []
    assert parse_list("not a list [") == ["not a list ["]


def write_recipenlg_csv(path: Path, domain_sizes: dict[str, int]) -> Path:
    """CSV in RecipeNLG layout: first column is an unnamed index, lists stored as JSON."""
    rows = []
    for domain, size in domain_sizes.items():
        for _ in range(size):
            i = len(rows)
            rows.append(
                {
                    "": i,
                    "title": f"Recipe {i}",
                    "ingredients": json.dumps([f"{i} c. flour", "1 egg"]),
                    "directions": json.dumps(["Mix.", "Bake."]),
                    "link": f"www.{domain}/r/{i}",
                    "source": "Gathered",
                    "NER": json.dumps(["flour", "egg"]),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_build_sample_is_stratified_and_reproducible(tmp_path):
    csv_path = write_recipenlg_csv(
        tmp_path / "full_dataset.csv", {"big.com": 600, "mid.com": 300, "small.com": 100}
    )

    first = build_sample(csv_path, n=100, seed=7)
    second = build_sample(csv_path, n=100, seed=7)
    other_seed = build_sample(csv_path, n=100, seed=8)

    sample = first.sample
    assert len(sample) == 100
    assert sample["domain"].value_counts().to_dict() == {"big.com": 60, "mid.com": 30, "small.com": 10}
    assert sample["id"].is_unique
    assert sample["ingredients"].iloc[0][1] == "1 egg"
    assert first.full_size == 1000
    assert first.full_domain_counts == {"big.com": 600, "mid.com": 300, "small.com": 100}
    assert sample["id"].tolist() == second.sample["id"].tolist()
    assert sample["id"].tolist() != other_seed.sample["id"].tolist()


def test_build_sample_rejects_csv_without_required_columns(tmp_path):
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame({"title": ["x"]}).to_csv(csv_path, index=False)
    with pytest.raises(DatasetFormatError, match="missing columns"):
        build_sample(csv_path, n=1, seed=0)
