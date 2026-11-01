from __future__ import annotations

import json
from dataclasses import asdict

from recipes_rag.dictionary import Dictionary, match_line
from recipes_rag.dictionary.model import Diet, DirectionMention, LineResult, RecipeTags
from recipes_rag.dictionary.reports import (
    build_coverage_report,
    build_directions_report,
    render_coverage_markdown,
    render_directions_markdown,
)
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
    # recipe 2 has no recognised line, so it carries no diet tags
    assert report.diet_counts["vegetarian"] == 2
    assert report.diet_counts["gluten_free"] == 1
    assert report.diet_counts["vegan"] == 0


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


def mention(recipe_id: int, step: int, diet: Diet, line: str, cue: str | None = None) -> DirectionMention:
    return DirectionMention(
        recipe_id=recipe_id,
        diet=diet,
        step_index=step,
        line=line,
        role="serving_or_variant" if cue else "main",
        cue=cue,
    )


def direction_entries() -> list[tuple[frozenset[Diet], list[DirectionMention]]]:
    both = frozenset({Diet.GLUTEN_FREE, Diet.DAIRY_FREE})
    return [
        (
            both,
            [
                mention(1, 0, Diet.GLUTEN_FREE, "Serve with crackers.", "serve with"),
                mention(1, 1, Diet.DAIRY_FREE, "Add butter."),
            ],
        ),
        (frozenset({Diet.GLUTEN_FREE}), []),
        (
            frozenset({Diet.DAIRY_FREE}),
            [
                mention(3, 0, Diet.DAIRY_FREE, "Butter a dish.", "butter a"),
                mention(3, 1, Diet.DAIRY_FREE, "Stir in butter."),
            ],
        ),
    ]


def diet_row(report, diet: str):
    return next(row for row in report.per_diet if row.diet == diet)


def test_directions_report_counts_recipes_and_roles_per_diet() -> None:
    report = build_directions_report(direction_entries())
    gluten = diet_row(report, "gluten_free")
    assert (gluten.tagged_recipes, gluten.recipes_with_mentions, gluten.share) == (2, 1, 0.5)
    assert (gluten.recipes_main, gluten.recipes_serving_or_variant) == (0, 1)
    dairy = diet_row(report, "dairy_free")
    assert (dairy.tagged_recipes, dairy.recipes_with_mentions, dairy.share) == (2, 2, 1.0)
    assert (dairy.recipes_main, dairy.recipes_serving_or_variant) == (2, 0)


def test_directions_report_counts_cue_and_default_decisions_per_mention() -> None:
    report = build_directions_report(direction_entries())
    dairy = diet_row(report, "dairy_free")
    assert (dairy.mentions, dairy.mentions_by_cue, dairy.mentions_by_default) == (3, 1, 2)
    assert dairy.cue_counts == {"butter a": 1}
    assert diet_row(report, "gluten_free").cue_counts == {"serve with": 1}


def test_diets_without_tagged_recipes_have_a_zero_share() -> None:
    nut = diet_row(build_directions_report(direction_entries()), "nut_free")
    assert (nut.tagged_recipes, nut.share) == (0, 0.0)


def test_examples_are_limited_per_diet_and_role() -> None:
    many = [mention(1, i, Diet.DAIRY_FREE, f"Add butter {i}.") for i in range(5)]
    report = build_directions_report([(frozenset({Diet.DAIRY_FREE}), many)])
    assert diet_row(report, "dairy_free").examples["main"] == (
        "Add butter 0.",
        "Add butter 1.",
        "Add butter 2.",
    )


def test_label_accuracy_compares_step_level_roles() -> None:
    labels = {(1, 0, "gluten_free"): "serving_or_variant", (1, 1, "dairy_free"): "serving_or_variant"}
    report = build_directions_report(direction_entries(), labels)
    assert report.labelled_mentions == 2
    assert report.label_accuracy == 0.5


def test_label_accuracy_is_absent_without_labels() -> None:
    report = build_directions_report(direction_entries())
    assert report.label_accuracy is None
    assert report.labelled_mentions == 0


def test_labels_without_a_mention_are_counted_apart() -> None:
    labels = {(1, 0, "gluten_free"): "serving_or_variant", (99, 0, "vegan"): "main"}
    report = build_directions_report(direction_entries(), labels)
    assert (report.labelled_mentions, report.labels_without_mention) == (1, 1)
    assert report.label_accuracy == 1.0


def test_not_an_ingredient_labels_are_counted_apart_from_role_accuracy() -> None:
    labels = {
        (1, 0, "gluten_free"): "serving_or_variant",
        (1, 1, "dairy_free"): "not_an_ingredient",
    }
    report = build_directions_report(direction_entries(), labels)
    assert (report.labelled_mentions, report.labelled_false_positives) == (1, 1)
    assert report.label_accuracy == 1.0


def test_directions_report_is_json_serialisable_and_rendered() -> None:
    report = build_directions_report(direction_entries(), {(1, 0, "gluten_free"): "serving_or_variant"})
    assert json.loads(json.dumps(asdict(report)))["per_diet"][0]["diet"]
    text = render_directions_markdown(report)
    for expected in ("# Directions measurement", "gluten_free", "Serve with crackers.", "Label accuracy"):
        assert expected in text
