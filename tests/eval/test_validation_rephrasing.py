"""Rephrasing test (research R8, FR-031): satisfied versus violated diet."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping

import pytest

from recipes_rag.dictionary import Diet
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.eval.store import GroundTruthDiets
from recipes_rag.eval.toml_io import dump_toml, update_table
from recipes_rag.eval.validation.rephrasing import (
    BOUND_DEFAULT,
    PAIRS,
    PER_PAIR,
    Contrast,
    contrast_candidates,
    evaluate,
    render_report,
    select_contrast,
    thresholds_table,
)

GLUTEN, VEGAN, VEGETARIAN, NUT, DAIRY = (
    Diet.GLUTEN_FREE,
    Diet.VEGAN,
    Diet.VEGETARIAN,
    Diet.NUT_FREE,
    Diet.DAIRY_FREE,
)


def _tags(recipe_id: int, diets: set[Diet]) -> RecipeTags:
    return RecipeTags(recipe_id, frozenset(), frozenset(), frozenset(diets))


def _truth(diets: set[Diet], unknown: set[Diet] | None = None) -> GroundTruthDiets:
    return GroundTruthDiets(frozenset(diets), frozenset(unknown or set()))


def test_the_five_pairs_and_the_default_bound() -> None:
    assert PAIRS == (
        (GLUTEN, VEGAN),
        (GLUTEN, VEGETARIAN),
        (VEGAN, NUT),
        (DAIRY, VEGETARIAN),
        (NUT, DAIRY),
    )
    assert PER_PAIR == 50
    assert BOUND_DEFAULT == 0.80


def test_contrast_needs_tags_and_ground_truth_to_agree_in_either_direction() -> None:
    tags = {
        1: _tags(1, {GLUTEN}),  # satisfies gluten_free, violates vegan: both sources agree
        2: _tags(2, {VEGAN}),  # the other direction
        3: _tags(3, {GLUTEN, VEGAN}),  # satisfies both: no contrast
        4: _tags(4, set()),  # violates both: no contrast
        5: _tags(5, {GLUTEN}),  # tags say gluten_free, ground truth does not
        6: _tags(6, {GLUTEN}),  # vegan is undecidable in the ground truth: not a clear violation
    }
    truth = {
        1: _truth({GLUTEN}),
        2: _truth({VEGAN}),
        3: _truth({GLUTEN, VEGAN}),
        4: _truth(set()),
        5: _truth(set()),
        6: _truth({GLUTEN}, unknown={VEGAN}),
    }
    found = {
        (c.recipe_id, c.satisfied, c.violated) for c in contrast_candidates(tags, truth, (GLUTEN, VEGAN))
    }
    assert found == {(1, GLUTEN, VEGAN), (2, VEGAN, GLUTEN)}


def test_a_recipe_missing_from_the_ground_truth_is_never_a_contrast() -> None:
    assert contrast_candidates({1: _tags(1, {GLUTEN})}, {}, (GLUTEN, VEGAN)) == []


def _population(n: int = 200) -> tuple[dict[int, RecipeTags], dict[int, GroundTruthDiets]]:
    tags: dict[int, RecipeTags] = {}
    truth: dict[int, GroundTruthDiets] = {}
    for i in range(1, n + 1):
        diets = {GLUTEN} if i % 2 else {VEGAN}
        tags[i] = _tags(i, diets)
        truth[i] = _truth(diets)
    return tags, truth


def test_select_draws_fifty_per_pair_deterministically() -> None:
    tags, truth = _population()
    first = select_contrast(tags, truth, seed=3)
    again = select_contrast(tags, truth, seed=3)
    other = select_contrast(tags, truth, seed=4)
    assert first == again
    assert first != other
    assert len(first[(GLUTEN, VEGAN)]) == 50
    assert len({c.recipe_id for c in first[(GLUTEN, VEGAN)]}) == 50


def test_a_pair_with_fewer_candidates_returns_all_of_them() -> None:
    tags, truth = _population(12)
    assert len(select_contrast(tags, truth, seed=1)[(GLUTEN, VEGAN)]) == 12
    assert select_contrast(tags, truth, seed=1)[(NUT, DAIRY)] == []


def _contrasts(n: int, pair: tuple[Diet, Diet] = (GLUTEN, VEGAN), start: int = 1) -> list[Contrast]:
    return [Contrast(i, pair[0], pair[1]) for i in range(start, start + n)]


def _confidences(
    contrasts: list[Contrast], wins: int, *, tie_at: int | None = None
) -> Mapping[tuple[int, str], float]:
    out: dict[tuple[int, str], float] = {}
    for index, c in enumerate(contrasts):
        winning = index < wins
        out[(c.recipe_id, f"diet:{c.satisfied.value}")] = 0.8 if winning else 0.3
        out[(c.recipe_id, f"diet:{c.violated.value}")] = 0.2 if winning else 0.6
        if tie_at is not None and index == tie_at:
            out[(c.recipe_id, f"diet:{c.satisfied.value}")] = 0.5
            out[(c.recipe_id, f"diet:{c.violated.value}")] = 0.5
    return out


def test_a_pair_passes_at_exactly_the_bound_and_fails_below_it() -> None:
    contrasts = _contrasts(50)
    passing = evaluate({(GLUTEN, VEGAN): contrasts}, _confidences(contrasts, 40), bound=0.80)
    failing = evaluate({(GLUTEN, VEGAN): contrasts}, _confidences(contrasts, 39), bound=0.80)
    assert (passing[0].wins, passing[0].share, passing[0].passed) == (40, 0.8, True)
    assert (failing[0].wins, failing[0].passed) == (39, False)


def test_equal_probabilities_are_not_a_win() -> None:
    contrasts = _contrasts(10)
    result = evaluate({(GLUTEN, VEGAN): contrasts}, _confidences(contrasts, 10, tie_at=0), bound=0.80)
    assert result[0].wins == 9


def test_a_missing_judgment_is_not_a_win_and_is_counted() -> None:
    contrasts = _contrasts(10)
    confidences = dict(_confidences(contrasts, 10))
    del confidences[(1, "diet:gluten_free")]
    result = evaluate({(GLUTEN, VEGAN): contrasts}, confidences, bound=0.80)[0]
    assert result.wins == 9
    assert result.missing == 1


def test_a_pair_with_no_contrast_recipes_fails() -> None:
    result = evaluate({(NUT, DAIRY): []}, {}, bound=0.80)[0]
    assert result.n == 0
    assert not result.passed


def test_the_judge_fails_when_any_pair_fails() -> None:
    a, b = _contrasts(10), _contrasts(10, (VEGAN, NUT), start=101)
    confidences = {**_confidences(a, 10), **_confidences(b, 5)}
    results = evaluate({(GLUTEN, VEGAN): a, (VEGAN, NUT): b}, confidences, bound=0.80)
    assert [r.passed for r in results] == [True, False]
    assert not all(r.passed for r in results)


def test_the_report_states_share_pass_per_pair_and_the_bound() -> None:
    a, b = _contrasts(10), _contrasts(10, (VEGAN, NUT), start=101)
    results = evaluate(
        {(GLUTEN, VEGAN): a, (VEGAN, NUT): b}, {**_confidences(a, 10), **_confidences(b, 5)}, 0.80
    )
    report = render_report(results, bound=0.80)
    assert "0.80" in report
    assert "gluten_free + vegan" in report
    assert "10/10" in report
    assert "5/10" in report
    assert "pass" in report.lower()
    assert "FAIL" in report
    assert "the judge FAILS" in report


def test_the_thresholds_table_has_the_share_and_pass_of_every_pair() -> None:
    a = _contrasts(10)
    results = evaluate({(GLUTEN, VEGAN): a}, _confidences(a, 9), bound=0.80)
    table = thresholds_table(results, bound=0.80)
    assert table["bound"] == 0.80
    assert table["passed"] is True
    assert table["pairs"]["gluten_free+vegan"] == {
        "n": 10,
        "wins": 9,
        "share": 0.9,
        "passed": True,
        "missing": 0,
    }


def test_toml_round_trips_nested_tables_and_update_keeps_other_keys(tmp_path) -> None:
    data = {
        "number": 3,
        "name": 'quote " and \\ backslash',
        "flags": [True, False],
        "table": {"x": 1.5, "inner": {"a": "b", "weird key": 2}},
    }
    assert tomllib.loads(dump_toml(data)) == data
    path = tmp_path / "thresholds.toml"
    path.write_text(dump_toml({"keep": "me", "rephrasing": {"old": 1}}), encoding="utf-8")
    update_table(path, "rephrasing", {"bound": 0.8, "pairs": {"a+b": {"n": 1}}})
    loaded = tomllib.loads(path.read_text(encoding="utf-8"))
    assert loaded == {"keep": "me", "rephrasing": {"bound": 0.8, "pairs": {"a+b": {"n": 1}}}}
    update_table(tmp_path / "new.toml", "rephrasing", {"bound": 0.8})
    assert tomllib.loads((tmp_path / "new.toml").read_text(encoding="utf-8")) == {
        "rephrasing": {"bound": 0.8}
    }


@pytest.mark.parametrize("bad", [None, {1, 2}])
def test_toml_writer_rejects_values_it_cannot_write(bad: object) -> None:
    with pytest.raises(TypeError):
        dump_toml({"x": bad})
