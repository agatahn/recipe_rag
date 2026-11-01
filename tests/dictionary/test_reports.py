from __future__ import annotations

import json
from dataclasses import asdict

from recipes_rag.dictionary import Dictionary, match_line
from recipes_rag.dictionary.model import LineResult, RecipeTags
from recipes_rag.dictionary.reports import build_coverage_report, render_coverage_markdown
from recipes_rag.dictionary.tagging import tag_lines

Item = tuple[RecipeTags, list[LineResult]]


def item(recipe_id: int, lines: list[str], dictionary: Dictionary) -> Item:
    results = [match_line(line, dictionary) for line in lines]
    return tag_lines(recipe_id, results, dictionary), results


def sample_items(dictionary: Dictionary) -> list[Item]:
    return [
        item(1, ["2 cups flour", "1 cup milk", "Frosting:"], dictionary),
        item(2, ["1 dragon fruit", "2 tbsp mystery paste"], dictionary),
        item(3, ["pecans and eggs"], dictionary),
    ]


def test_line_counts_exclude_headers_from_the_share(small_dictionary: Dictionary) -> None:
    report = build_coverage_report(sample_items(small_dictionary))
    assert report.total_lines == 6
    assert report.header_lines == 1
    assert report.recognised_lines == 3
    assert report.recognised_share == 3 / 5


def test_recipes_without_a_recognised_line_are_counted(small_dictionary: Dictionary) -> None:
    report = build_coverage_report(sample_items(small_dictionary))
    assert report.recipes_total == 3
    assert report.recipes_without_recognised_line == 1


def test_top_unrecognised_lines_are_normalised_and_counted(small_dictionary: Dictionary) -> None:
    report = build_coverage_report(sample_items(small_dictionary))
    assert report.top_unrecognised == (("dragon fruit", 1), ("mystery paste", 1))


def test_residual_tokens_come_from_recognised_lines_without_stopwords(small_dictionary: Dictionary) -> None:
    report = build_coverage_report(sample_items(small_dictionary))
    assert report.residual_tokens == (("pecans", 1),)


def test_entry_and_diet_counts(small_dictionary: Dictionary) -> None:
    report = build_coverage_report(sample_items(small_dictionary))
    assert report.entry_recipe_counts["flour"] == 1
    assert report.entry_recipe_counts["gluten"] == 1
    assert report.entry_recipe_counts["egg"] == 1
    assert report.diet_counts["vegetarian"] == 3
    assert report.diet_counts["gluten_free"] == 2
    assert report.diet_counts["vegan"] == 1


def test_unrecognised_lines_among_the_most_frequent_are_listed(small_dictionary: Dictionary) -> None:
    lines = ["milk", "milk", "dragon fruit", "dragon fruit", "dragon fruit", "mystery paste"]
    items = [item(1, lines, small_dictionary)]
    report = build_coverage_report(items, frequent_n=2)
    assert report.unrecognised_frequent == (("dragon fruit", 3),)
    assert ("mystery paste", 1) in report.top_unrecognised


def test_report_is_json_serialisable(small_dictionary: Dictionary) -> None:
    report = build_coverage_report(sample_items(small_dictionary))
    assert json.loads(json.dumps(asdict(report)))["total_lines"] == 6


def test_markdown_contains_each_section(small_dictionary: Dictionary) -> None:
    text = render_coverage_markdown(build_coverage_report(sample_items(small_dictionary)))
    for heading in (
        "# Dictionary coverage",
        "## Lines",
        "## Most frequent unrecognised lines",
        "## Residual tokens",
        "## Unrecognised lines among the most frequent",
        "## Recipes per diet",
        "## Recipes per entry",
    ):
        assert heading in text
    assert "dragon fruit" in text
