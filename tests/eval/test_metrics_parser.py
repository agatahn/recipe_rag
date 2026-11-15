"""Parser agreement with the ideal hard constraints (T066, FR-037a)."""

from __future__ import annotations

from typing import Any

import pytest

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.eval.metrics.parser_agreement import parser_agreement
from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints


def _query(
    query_id: str,
    kind: str = "feasible",
    *,
    diets: tuple[Diet, ...] = (),
    exclude: tuple[str, ...] = (),
    require: tuple[str, ...] = (),
) -> EvalQuery:
    return EvalQuery(
        query_id=query_id,
        text=f"text of {query_id}",
        kind=kind,  # type: ignore[arg-type]
        split="test",
        topic_kind="concrete" if kind == "feasible" else None,
        constraints=QueryConstraints(
            topic=None,
            search_text="soup",
            keywords=["soup"],
            diets=list(diets),
            exclude_ingredients=list(exclude),
            require_ingredients=list(require),
        ),
        candidate_count=None if kind == "contradiction" else 20,
        template_id="t",
        status="frozen",
    )


def _trace(
    diets: list[str] = (),  # type: ignore[assignment]
    exclude: list[str] = (),  # type: ignore[assignment]
    require: list[str] = (),  # type: ignore[assignment]
    *,
    unmapped: dict[str, list[str]] | None = None,
    refusal: str | None = None,
    topic: str | None = "soup",
    search_text: str = "anything the parser wrote",
) -> dict[str, Any]:
    unmapped = unmapped or {}
    return {
        "parse": {"diets": list(diets), "topic": topic, "search_text": search_text, "keywords": ["x"]},
        "mapping": {
            "exclude": {"entries": list(exclude), "unmapped": unmapped.get("exclude", [])},
            "require": {"entries": list(require), "unmapped": unmapped.get("require", [])},
        },
        "refusal": refusal,
        "error": None,
    }


QUERIES = [
    _query("test-feasible-01", diets=(Diet.VEGAN,), exclude=("eggs",)),  # ideal names are canonicalised
    _query("test-feasible-02", diets=(Diet.GLUTEN_FREE,), require=("shellfish",)),
    _query("test-feasible-03", exclude=("meat",)),
    _query("test-empty-01", "empty", diets=(Diet.VEGAN,), require=("meat",)),
    _query("test-contradiction-01", "contradiction", diets=(Diet.VEGAN,), require=("egg",)),
]

TRACES = {
    # exact match: ideal "eggs" is the entry "egg"
    ("v1", "test-feasible-01"): _trace(diets=["vegan"], exclude=["egg"]),
    # the diet is right, the required entry is missing and a spurious exclusion appears
    ("v1", "test-feasible-02"): _trace(
        diets=["gluten_free"], exclude=["egg"], unmapped={"require": ["crab claws"]}
    ),
    # a required entry the query never asked for
    ("v1", "test-feasible-03"): _trace(exclude=["meat"], require=["egg"], refusal="empty_filter"),
    ("v1", "test-empty-01"): _trace(diets=["vegan"], require=["meat"], refusal="contradiction"),
    ("v1", "test-contradiction-01"): _trace(
        diets=["vegan"], require=[]
    ),  # the parser lost the egg: no refusal
    # V0 variants never parse: they have no parse and are skipped
    ("v0_titan", "test-feasible-01"): {"parse": None, "mapping": None, "refusal": None, "error": None},
}


def _agreement(dictionary: Dictionary):
    return parser_agreement(TRACES, QUERIES, dictionary)["v1"]


def test_only_variants_that_ran_the_parser_are_compared(dictionary: Dictionary) -> None:
    assert set(parser_agreement(TRACES, QUERIES, dictionary)) == {"v1"}


def test_exact_match_of_the_whole_hard_part(dictionary: Dictionary) -> None:
    result = _agreement(dictionary)
    assert result.queries == 5
    assert result.exact == 2  # feasible-01 and empty-01
    assert result.exact_share == pytest.approx(0.4)


def test_precision_and_recall_per_constraint_kind(dictionary: Dictionary) -> None:
    diets = _agreement(dictionary).overall["diets"]
    assert (diets.true_positives, diets.false_positives, diets.false_negatives) == (4, 0, 0)
    exclude = _agreement(dictionary).overall["exclude"]
    # ideal: egg (f1), meat (f3); parsed: egg (f1), egg (f2, spurious), meat (f3)
    assert (exclude.true_positives, exclude.false_positives, exclude.false_negatives) == (2, 1, 0)
    assert exclude.precision == pytest.approx(2 / 3)
    assert exclude.recall == pytest.approx(1.0)
    require = _agreement(dictionary).overall["require"]
    # ideal: shellfish (f2), meat (e1), egg (c1); parsed: egg (f3, spurious), meat (e1)
    assert (require.true_positives, require.false_positives, require.false_negatives) == (1, 1, 2)
    assert require.precision == pytest.approx(0.5)
    assert require.recall == pytest.approx(1 / 3)


def test_the_comparison_is_split_by_query_kind(dictionary: Dictionary) -> None:
    by_kind = _agreement(dictionary).by_kind
    assert set(by_kind) == {"feasible", "empty", "contradiction"}
    assert by_kind["feasible"].queries == 3
    assert by_kind["feasible"].exact == 1
    assert by_kind["empty"].exact == 1
    assert by_kind["contradiction"].exact == 0
    assert by_kind["contradiction"].constraints["require"].false_negatives == 1


def test_a_score_with_nothing_to_score_is_undefined(dictionary: Dictionary) -> None:
    only_feasible = parser_agreement(
        {("v1", "test-feasible-03"): _trace(exclude=["meat"])}, [QUERIES[2]], dictionary
    )["v1"]
    assert only_feasible.overall["require"].precision is None
    assert only_feasible.overall["require"].recall is None


def test_unmapped_phrases_are_counted_apart_from_the_constraints(dictionary: Dictionary) -> None:
    result = _agreement(dictionary)
    assert result.unmapped_phrases == 1  # "crab claws"
    assert result.overall["require"].false_positives == 1  # it did not turn into a false positive


def test_false_and_missed_refusals_are_listed_with_their_parse(dictionary: Dictionary) -> None:
    refusals = {(r.query_id, r.kind): r for r in _agreement(dictionary).refusal_errors}
    assert set(refusals) == {("test-feasible-03", "false"), ("test-contradiction-01", "missed")}
    assert refusals[("test-feasible-03", "false")].parse["diets"] == []
    assert refusals[("test-contradiction-01", "missed")].parse["diets"] == ["vegan"]


def test_topic_search_text_and_keywords_are_not_compared(dictionary: Dictionary) -> None:
    other = {
        ("v1", "test-feasible-01"): _trace(
            diets=["vegan"], exclude=["egg"], topic="something else", search_text="entirely different"
        )
    }
    assert parser_agreement(other, [QUERIES[0]], dictionary)["v1"].exact == 1


def test_a_failed_query_is_not_compared(dictionary: Dictionary) -> None:
    failed = {("v1", "test-feasible-01"): {"parse": None, "mapping": None, "refusal": None, "error": "boom"}}
    result = parser_agreement(failed, [QUERIES[0]], dictionary)["v1"]
    assert (result.queries, result.failed) == (0, 1)
