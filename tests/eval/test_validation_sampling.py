"""The stage-1 labelling sample and its sheet (FR-032, FR-033, acceptance US6-2 and US6-3)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from test_guide import _guide_text

from recipes_rag.config import Settings
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.guide import Guide, load_guide
from recipes_rag.eval.judges.base import RecipeText
from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints
from recipes_rag.eval.validation.sampling import (
    HARD_CASES,
    PER_DIET,
    Candidate,
    build_label_items,
    check_targets,
    draw_sample,
    stratum_of,
    write_meta,
)

ALL = frozenset(Diet)


def _candidate(
    recipe_id: int, *, hard=(), directions=False, violated=(), query="dev-feasible-01"
) -> Candidate:
    return Candidate(recipe_id, query, frozenset(hard), directions, frozenset(violated))


def _population(n: int = 600, seed: int = 5) -> list[Candidate]:
    rng = random.Random(seed)
    out: list[Candidate] = []
    for recipe_id in range(1, n + 1):
        hard = [c for c in HARD_CASES if rng.random() < 0.02]
        violated = [d for d in Diet if rng.random() < {Diet.VEGAN: 0.5, Diet.VEGETARIAN: 0.3}.get(d, 0.1)]
        out.append(_candidate(recipe_id, hard=hard, directions=rng.random() < 0.03, violated=violated))
    return out


def test_strata_are_assigned_in_the_order_hard_case_directions_violation_remainder() -> None:
    counts = {Diet.NUT_FREE: 1, Diet.VEGAN: 50}
    both = _candidate(1, hard=["soy sauce"], directions=True, violated=[Diet.VEGAN])
    assert stratum_of(both, counts) == "hard:soy sauce"
    assert stratum_of(_candidate(2, directions=True, violated=[Diet.VEGAN]), counts) == "directions"
    assert stratum_of(_candidate(3, violated=[Diet.VEGAN, Diet.NUT_FREE]), counts) == "violation:nut_free"
    assert stratum_of(_candidate(4), counts) == "remainder"


def test_a_recipe_with_two_hard_cases_takes_the_first_in_the_fixed_order() -> None:
    both = _candidate(1, hard=["butter or margarine", "almond milk"])
    assert stratum_of(both, {}) == f"hard:{HARD_CASES[0]}"
    assert HARD_CASES[0] == "almond milk"


def test_the_sample_has_about_forty_recipes_and_at_least_eight_violators_per_diet() -> None:
    result = draw_sample(_population(), [], n=40, seed=3)
    assert 40 <= len(result.drawn) <= 50
    by_id = {c.recipe_id: c for c in _population()}
    for diet in Diet:
        assert sum(diet in by_id[d.recipe_id].violated for d in result.drawn) >= PER_DIET == 8
    assert result.shortfalls == {}


def test_every_hard_case_and_a_directions_mention_are_included() -> None:
    population = _population()
    result = draw_sample(population, [], n=40, seed=3)
    strata = {d.stratum for d in result.drawn}
    for case in HARD_CASES:
        assert f"hard:{case}" in strata
    assert "directions" in strata


def test_every_recipe_has_one_stratum_and_a_probability_in_the_unit_interval() -> None:
    result = draw_sample(_population(), [], n=40, seed=3)
    assert len({d.recipe_id for d in result.drawn}) == len(result.drawn)
    for drawn in result.drawn:
        assert 0 < drawn.selection_probability <= 1


def test_selection_probability_is_drawn_over_stratum_size_in_the_dev_pools() -> None:
    population = _population()
    result = draw_sample(population, [], n=40, seed=3)
    counts = {d: sum(d in c.violated for c in population) for d in Diet}
    sizes: dict[str, int] = {}
    for c in population:
        sizes[stratum_of(c, counts)] = sizes.get(stratum_of(c, counts), 0) + 1
    drawn_in: dict[str, int] = {}
    for d in result.drawn:
        drawn_in[d.stratum] = drawn_in.get(d.stratum, 0) + 1
    for d in result.drawn:
        assert d.selection_probability == pytest.approx(drawn_in[d.stratum] / sizes[d.stratum])
    assert result.strata["remainder"].size == sizes["remainder"]
    assert result.strata["remainder"].drawn == drawn_in["remainder"]


def test_the_same_seed_gives_the_same_sample_and_another_seed_a_different_one() -> None:
    population = _population()
    a = draw_sample(population, [], n=40, seed=3)
    b = draw_sample(population, [], n=40, seed=3)
    c = draw_sample(population, [], n=40, seed=4)
    assert a == b
    assert {d.recipe_id for d in a.drawn} != {d.recipe_id for d in c.drawn}


def test_draws_come_only_from_the_candidates_given() -> None:
    population = _population()
    ids = {c.recipe_id for c in population}
    assert {d.recipe_id for d in draw_sample(population, [], n=40, seed=1).drawn} <= ids


def test_a_diet_the_dev_pools_cannot_supply_is_filled_from_the_fallback_and_flagged() -> None:
    others = [d for d in Diet if d != Diet.NUT_FREE]
    dev = [_candidate(i, violated=others if i % 2 else []) for i in range(1, 200)]
    fallback = [_candidate(1000 + i, violated=[Diet.NUT_FREE]) for i in range(30)]
    result = draw_sample(dev, fallback, n=40, seed=2)
    fallback_drawn = [d for d in result.drawn if d.stratum == "fallback:nut_free"]
    assert len(fallback_drawn) == PER_DIET
    assert all(d.recipe_id >= 1000 for d in fallback_drawn)
    assert all(d.selection_probability == pytest.approx(8 / 30) for d in fallback_drawn)
    assert result.shortfalls == {Diet.NUT_FREE: 8}
    assert result.strata["fallback:nut_free"].size == 30


def test_a_shortfall_that_the_fallback_cannot_fill_is_reported_in_full() -> None:
    dev = [_candidate(i) for i in range(1, 100)]
    result = draw_sample(dev, [_candidate(500, violated=[Diet.DAIRY_FREE])], n=40, seed=2)
    assert result.shortfalls[Diet.DAIRY_FREE] == 8
    assert sum(d.stratum == "fallback:dairy_free" for d in result.drawn) == 1


def test_stage_one_targets_must_be_the_committed_defaults() -> None:
    check_targets(Settings())
    with pytest.raises(EvalInputError, match="threshold_target_satisfies"):
        check_targets(Settings(threshold_target_satisfies=0.9))
    with pytest.raises(EvalInputError, match="topic_agreement_bound"):
        check_targets(Settings(topic_agreement_bound=0.6))


@pytest.fixture
def guide(tmp_path: Path) -> Guide:
    extra = '[groups.egg]\ndescription = "Hen eggs."\n[groups.dairy]\ndescription = "Milk products."\n'
    path = tmp_path / "guide.toml"
    path.write_text(_guide_text(groups=extra), encoding="utf-8")
    return load_guide(path)


def _query(query_id: str, kind: str = "feasible", require=("egg",), exclude=("dairy",)) -> EvalQuery:
    return EvalQuery(
        query_id=query_id,
        text="the full free text of the query",
        kind=kind,  # type: ignore[arg-type]
        split="dev",
        topic_kind="concrete" if kind == "feasible" else None,
        constraints=QueryConstraints(
            topic="cake" if kind == "feasible" else None,
            search_text="lemon cake",
            keywords=["cake"],
            diets=[Diet.VEGAN],
            exclude_ingredients=list(exclude),
            require_ingredients=list(require),
        ),
        candidate_count=60,
        template_id="t",
        status="active",
    )


def _sheet_inputs():
    recipes = {
        11: RecipeText(11, "Lemon Cake", ("1 cup flour", "2 eggs"), ("Mix.", "Bake.")),
        12: RecipeText(12, "Soy Noodles", ("1 tbsp soy sauce",), ("Boil.",)),
    }
    queries = {"dev-feasible-01": _query("dev-feasible-01"), "dev-empty-01": _query("dev-empty-01", "empty")}
    drawn = draw_sample(
        [
            _candidate(11, violated=[Diet.VEGAN], query="dev-feasible-01"),
            _candidate(12, hard=["soy sauce"], query="dev-empty-01"),
        ],
        [],
        n=2,
        seed=1,
    )
    return recipes, queries, drawn


def test_the_items_show_the_text_the_questions_and_the_search_text(
    guide: Guide, dictionary: Dictionary
) -> None:
    recipes, queries, drawn = _sheet_inputs()
    items = {i.item_id: i for i in build_label_items(drawn.drawn, recipes, queries, guide, dictionary)}
    cake = items["r-11"]
    assert cake.readonly["title"] == "Lemon Cake"
    assert cake.readonly["ingredients"] == ["1 cup flour", "2 eggs"]
    assert cake.readonly["directions"] == ["Mix.", "Bake."]
    assert cake.readonly["search_text"] == "lemon cake"
    questions = cake.readonly["questions"]
    assert {f"diet:{d.value}" for d in Diet} <= set(questions)
    assert "contains:egg" in questions
    assert "contains_derived:dairy" in questions
    assert "topic:dev-feasible-01" in questions
    assert questions["diet:vegan"].startswith("Using this definition:")
    assert set(cake.editable["answers"]) == set(questions)
    assert all(v == "" for v in cake.editable["answers"].values())


def test_a_recipe_drawn_with_an_empty_query_gets_no_topic_question(
    guide: Guide, dictionary: Dictionary
) -> None:
    recipes, queries, drawn = _sheet_inputs()
    items = {i.item_id: i for i in build_label_items(drawn.drawn, recipes, queries, guide, dictionary)}
    assert not [q for q in items["r-12"].readonly["questions"] if q.startswith("topic:")]


def test_the_exported_sheet_hides_tags_ground_truth_judgments_and_strata(
    tmp_path: Path, guide: Guide, dictionary: Dictionary
) -> None:
    from recipes_rag.eval.sheets import export_sheet

    recipes, queries, drawn = _sheet_inputs()
    sheet = tmp_path / "labels_stage1.toml"
    export_sheet(sheet, "labels", 1, build_label_items(drawn.drawn, recipes, queries, guide, dictionary))
    text = sheet.read_text(encoding="utf-8").lower()
    for secret in (
        "stratum",
        "selection_probability",
        "violation:",
        "hard:",
        "directions mention",
        "ingredient_terms",
        "all_terms",
        "confidence",
        "decider",
        "judgment",
        "ground_truth",
        "full free text of the query",  # only the search_text is shown, never the query text
    ):
        assert secret not in text
    assert "lemon cake" in text
    assert text.count("[[item]]") == 2


def test_the_sidecar_holds_strata_probabilities_and_targets(tmp_path: Path) -> None:
    _, _, drawn = _sheet_inputs()
    meta = tmp_path / "labels_stage1.meta.json"
    write_meta(meta, seed=3, settings=Settings(), guide_version=2, result=drawn)
    data = json.loads(meta.read_text(encoding="utf-8"))
    assert data["seed"] == 3
    assert data["guide_version"] == 2
    assert data["targets"] == {"satisfies": 0.95, "violates": 0.90, "topic_agreement_lower": 0.70}
    assert set(data["items"]) == {"r-11", "r-12"}
    first = data["items"]["r-11"]
    assert set(first) == {"recipe_id", "query_id", "stratum", "selection_probability"}
    assert 0 < first["selection_probability"] <= 1
    assert "strata" in data
    assert isinstance(data["shortfalls"], dict)  # two recipes cannot supply 8 violators per diet
