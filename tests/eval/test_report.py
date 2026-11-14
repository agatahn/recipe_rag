"""The set report: one row per query and summary counts, aggregates only (FR-040, T095)."""

from __future__ import annotations

from test_judging_plan import _query

from recipes_rag.dictionary import Diet
from recipes_rag.eval.report import render_set_report


def _queries():
    feasible = _query("dev-feasible-01", diets=(Diet.VEGAN,), exclude=("egg",)).model_copy(
        update={"candidate_count": 120, "supply_d": 14, "template_id": "feasible-exclude"}
    )
    low = _query("dev-feasible-02", diets=(Diet.VEGAN, Diet.NUT_FREE), require=("tofu",)).model_copy(
        update={"candidate_count": 80, "supply_d": 3, "template_id": "feasible-require"}
    )
    replaced = _query("dev-feasible-03").model_copy(update={"status": "replaced", "supply_d": 1})
    new = _query("dev-feasible-04").model_copy(
        update={"replaces": "dev-feasible-03", "candidate_count": 90, "supply_d": 12}
    )
    empty = _query("dev-empty-01", kind="empty").model_copy(update={"candidate_count": 0})
    return [feasible, low, replaced, new, empty]


def test_every_live_query_has_a_row_with_its_columns() -> None:
    report = render_set_report(_queries(), review={"dev-empty-01": "empty confirmed"})
    for query in _queries():
        if query.status == "replaced":
            continue
        assert f"| {query.query_id} |" in report
    row = next(line for line in report.splitlines() if line.startswith("| dev-feasible-01 |"))
    assert "vegan" in row
    assert "exclude: egg" in row
    assert "120" in row
    assert "| 14 |" in row


def test_the_summary_counts_kinds_diets_topics_conditions_replacements_and_reviews() -> None:
    report = render_set_report(_queries(), review={"dev-empty-01": "empty confirmed"})
    assert "feasible 3" in report
    assert "empty 1" in report
    assert "vegan 3" in report  # in 3 live feasible queries
    assert "nut_free 1" in report
    assert "concrete 3" in report
    assert "exclude 1" in report
    assert "require 1" in report
    assert "Replacements: 1" in report
    assert "empty confirmed 1" in report
    assert "Low supply (D below 10): 1" in report


def test_replaced_queries_are_listed_apart_from_the_live_ones() -> None:
    report = render_set_report(_queries(), review={})
    live, _, replaced = report.partition("## Replaced queries")
    assert "| dev-feasible-03 |" not in live
    assert "dev-feasible-03" in replaced
    assert "replaced by dev-feasible-04" in replaced


def test_the_report_holds_no_recipe_text() -> None:
    report = render_set_report(_queries(), review={})
    assert "ingredient lines" not in report
    assert "directions" not in report.lower()
