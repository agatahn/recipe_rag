"""Supply D: recipes of the unfiltered pool that satisfy the query and are on topic (FR-037, T092)."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_guide import _guide_text
from test_judging_plan import _query

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.eval.guide import Guide, load_guide
from recipes_rag.eval.states import Thresholds
from recipes_rag.eval.supply import (
    MIN_SUPPLY,
    SupplyInputs,
    compute_supply,
    low_supply,
    replacements_per_template,
)

THRESHOLDS = Thresholds(t_lo=0.38, t_hi=0.45)
VERSION = "decider|test|q1|guide2"


@pytest.fixture
def guide(tmp_path: Path) -> Guide:
    path = tmp_path / "guide.toml"
    path.write_text(
        _guide_text(groups='[groups.egg]\ndescription = "Hen eggs."\n'),
        encoding="utf-8",
    )
    return load_guide(path)


def _inputs(**kwargs) -> SupplyInputs:
    base = {
        "pool": {},
        "confidences": {},
        "llm_answers": {},
        "grades": {},
        "thresholds": THRESHOLDS,
        "decider_version": VERSION,
        "llm_diets": frozenset(),
    }
    return SupplyInputs(**{**base, **kwargs})


def test_d_counts_recipes_that_satisfy_the_query_and_have_grade_two_or_more(
    guide: Guide, dictionary: Dictionary
) -> None:
    query = _query("dev-feasible-01", diets=(Diet.VEGAN,))
    inputs = _inputs(
        pool={"dev-feasible-01": [1, 2, 3, 4]},
        confidences={(r, "diet:vegan"): 0.9 for r in (1, 2, 3, 4)},
        grades={(1, "topic:dev-feasible-01"): "3", (2, "topic:dev-feasible-01"): "2"}
        | {(3, "topic:dev-feasible-01"): "1", (4, "topic:dev-feasible-01"): "0"},
    )
    assert compute_supply([query], inputs, dictionary, guide) == {"dev-feasible-01": 2}


def test_unknown_and_violating_recipes_are_not_counted(guide: Guide, dictionary: Dictionary) -> None:
    query = _query("dev-feasible-01", diets=(Diet.VEGAN,))
    topic = "topic:dev-feasible-01"
    inputs = _inputs(
        pool={"dev-feasible-01": [1, 2, 3, 4]},
        confidences={(1, "diet:vegan"): 0.9, (2, "diet:vegan"): 0.1, (3, "diet:vegan"): 0.42},
        grades={(r, topic): "3" for r in (1, 2, 3, 4)},  # 3 is in the band, 4 has no judgment
    )
    assert compute_supply([query], inputs, dictionary, guide) == {"dev-feasible-01": 1}


def test_a_recipe_without_a_topic_grade_is_not_counted(guide: Guide, dictionary: Dictionary) -> None:
    query = _query("dev-feasible-01", diets=(Diet.VEGAN,))
    inputs = _inputs(
        pool={"dev-feasible-01": [1, 2]},
        confidences={(1, "diet:vegan"): 0.9, (2, "diet:vegan"): 0.9},
        grades={(1, "topic:dev-feasible-01"): "2"},
    )
    assert compute_supply([query], inputs, dictionary, guide) == {"dev-feasible-01": 1}


def test_an_excluded_entry_uses_the_negated_confidence(guide: Guide, dictionary: Dictionary) -> None:
    query = _query("dev-feasible-01", diets=(Diet.VEGAN,), exclude=("egg",))
    topic = "topic:dev-feasible-01"
    inputs = _inputs(
        pool={"dev-feasible-01": [1, 2]},
        confidences={
            (1, "diet:vegan"): 0.9,
            (1, "contains_derived:egg"): 0.9,  # contains egg: violates the exclusion
            (2, "diet:vegan"): 0.9,
            (2, "contains_derived:egg"): 0.05,
        },
        grades={(1, topic): "3", (2, topic): "3"},
    )
    assert compute_supply([query], inputs, dictionary, guide) == {"dev-feasible-01": 1}


def test_a_diet_judged_by_the_llm_uses_its_answer(guide: Guide, dictionary: Dictionary) -> None:
    query = _query("dev-feasible-01", diets=(Diet.GLUTEN_FREE,))
    topic = "topic:dev-feasible-01"
    inputs = _inputs(
        pool={"dev-feasible-01": [1, 2, 3]},
        confidences={(r, "diet:gluten_free"): 0.99 for r in (1, 2, 3)},  # ignored for an LLM diet
        llm_answers={(1, "diet:gluten_free"): "yes", (2, "diet:gluten_free"): "no"},
        llm_diets=frozenset({Diet.GLUTEN_FREE}),
        grades={(r, topic): "3" for r in (1, 2, 3)},
    )
    assert compute_supply([query], inputs, dictionary, guide) == {"dev-feasible-01": 1}


def test_only_feasible_queries_get_a_supply(guide: Guide, dictionary: Dictionary) -> None:
    empty = _query("dev-empty-01", kind="empty")
    assert compute_supply([empty], _inputs(), dictionary, guide) == {}


def test_a_query_with_an_empty_pool_has_supply_zero(guide: Guide, dictionary: Dictionary) -> None:
    query = _query("dev-feasible-01")
    assert compute_supply([query], _inputs(), dictionary, guide) == {"dev-feasible-01": 0}


def test_low_supply_lists_the_queries_below_the_minimum_in_order() -> None:
    supply = {"a": MIN_SUPPLY, "b": MIN_SUPPLY - 1, "c": 0, "d": MIN_SUPPLY + 5}
    assert low_supply(supply) == ["b", "c"]


def test_replacements_are_counted_per_template() -> None:
    old = [
        _query("dev-feasible-01"),
        _query("dev-feasible-02"),
        _query("dev-feasible-03"),
    ]
    templates = {"dev-feasible-01": "t-a", "dev-feasible-02": "t-a", "dev-feasible-03": "t-b"}
    replaced = {"dev-feasible-01", "dev-feasible-03"}
    assert replacements_per_template(
        [q.model_copy(update={"template_id": templates[q.query_id]}) for q in old], replaced
    ) == {"t-a": 1, "t-b": 1}


# --- replacements (FR-037) ------------------------------------------------------------------------------

from recipes_rag.errors import EvalInputError  # noqa: E402
from recipes_rag.eval.supply import Replacement, apply_replacements  # noqa: E402


def _test_query(number: int, *, diets=(Diet.VEGAN,), template: str = "feasible-none"):
    return _query(f"dev-feasible-{number:02d}", diets=diets).model_copy(update={"template_id": template})


def _replacement(old: str, number: int, *, diets=(Diet.VEGAN,), template: str = "feasible-none"):
    return Replacement(old, _test_query(number, diets=diets, template=template))


def _support(query, case) -> int:
    return 100


def test_a_replacement_marks_the_old_query_replaced_and_links_the_new_one(dictionary: Dictionary) -> None:
    existing = [_test_query(1), _test_query(2)]
    new = _replacement("dev-feasible-01", 3)
    updated = apply_replacements(existing, [new], dictionary, _support)
    by_id = {q.query_id: q for q in updated}
    assert by_id["dev-feasible-01"].status == "replaced"
    assert by_id["dev-feasible-03"].replaces == "dev-feasible-01"
    assert by_id["dev-feasible-03"].status == "active"
    assert "dev-feasible-02" not in by_id  # untouched queries are not returned


def test_a_replacement_must_come_from_the_same_template(dictionary: Dictionary) -> None:
    existing = [_test_query(1, template="a")]
    with pytest.raises(EvalInputError, match="template"):
        apply_replacements(existing, [_replacement("dev-feasible-01", 2, template="b")], dictionary, _support)


def test_an_unknown_or_already_replaced_query_cannot_be_replaced(dictionary: Dictionary) -> None:
    done = _test_query(3).model_copy(update={"replaces": "dev-feasible-01"})
    existing = [_test_query(1).model_copy(update={"status": "replaced"}), _test_query(2), done]
    with pytest.raises(EvalInputError, match="dev-feasible-01"):
        apply_replacements(existing, [_replacement("dev-feasible-01", 4)], dictionary, _support)
    with pytest.raises(EvalInputError, match="dev-feasible-99"):
        apply_replacements(existing, [_replacement("dev-feasible-99", 3)], dictionary, _support)


def test_a_frozen_query_cannot_be_replaced(dictionary: Dictionary) -> None:
    existing = [_test_query(1).model_copy(update={"status": "frozen"})]
    with pytest.raises(EvalInputError, match="frozen"):
        apply_replacements(existing, [_replacement("dev-feasible-01", 2)], dictionary, _support)


def test_two_replacements_of_one_query_are_rejected(dictionary: Dictionary) -> None:
    existing = [_test_query(1)]
    both = [_replacement("dev-feasible-01", 2), _replacement("dev-feasible-01", 3)]
    with pytest.raises(EvalInputError, match="twice"):
        apply_replacements(existing, both, dictionary, _support)


def test_a_replacement_that_breaks_the_coverage_is_rejected(dictionary: Dictionary) -> None:
    # dev needs every diet in a feasible query: the only nut_free query cannot be swapped for a vegan one
    existing = [_test_query(1, diets=(Diet.NUT_FREE,))] + [
        _test_query(i, diets=(d,))
        for i, d in enumerate((Diet.VEGAN, Diet.VEGETARIAN, Diet.GLUTEN_FREE, Diet.DAIRY_FREE), start=2)
    ]
    with pytest.raises(EvalInputError, match="nut_free"):
        apply_replacements(
            existing, [_replacement("dev-feasible-01", 6, diets=(Diet.VEGAN,))], dictionary, _support
        )


# --- proposing replacements ------------------------------------------------------------------------------

from test_generator import RECORDS, TEMPLATES, TOPICS  # noqa: E402

from recipes_rag.eval.queries.generator import generate  # noqa: E402
from recipes_rag.eval.queries.index import MemoryIndex  # noqa: E402
from recipes_rag.eval.supply import propose_replacements  # noqa: E402


def _stored(dictionary: Dictionary, *, per_template: int = 4) -> list:
    """Dev queries as the import would store them, from a generated set."""
    index = MemoryIndex(RECORDS, dictionary)
    result = generate(
        split="dev",
        seed=1,
        topics=TOPICS,
        templates=TEMPLATES,
        dictionary=dictionary,
        index=index,
        per_template=per_template,
        attempts=300,
    )
    counters: dict[str, int] = {}
    stored = []
    for proposal in result.proposals:
        counters[proposal.kind] = counters.get(proposal.kind, 0) + 1
        stored.append(
            EvalQuery(
                query_id=f"dev-{proposal.kind}-{counters[proposal.kind]:02d}",
                text=proposal.text,
                kind=proposal.kind,
                split=proposal.split,
                topic_kind=proposal.topic_kind,
                constraints=proposal.constraints,
                candidate_count=proposal.candidate_count,
                template_id=proposal.template_id,
                status="active",
            )
        )
    return stored


def _propose(dictionary: Dictionary, existing, low, **kwargs):
    options = {"seed": 7, "per_query": 2, "attempts": 300} | kwargs
    return propose_replacements(
        low,
        existing=existing,
        topics=TOPICS,
        templates=TEMPLATES,
        dictionary=dictionary,
        index=MemoryIndex(RECORDS, dictionary),
        support=_support,
        **options,
    )


from recipes_rag.eval.queries.model import EvalQuery  # noqa: E402


def test_proposals_come_from_the_template_and_topic_kind_of_the_query_they_replace(
    dictionary: Dictionary,
) -> None:
    existing = _stored(dictionary)
    low = [q for q in existing if q.kind == "feasible"][:2]
    found, shortfalls = _propose(dictionary, existing, low)
    assert shortfalls == []
    assert {r.replaces for r in found} == {q.query_id for q in low}
    by_id = {q.query_id: q for q in low}
    for item in found:
        old = by_id[item.replaces]
        assert (item.proposal.template_id, item.proposal.topic_kind, item.proposal.split) == (
            old.template_id,
            old.topic_kind,
            old.split,
        )


def test_each_replaced_query_gets_up_to_per_query_proposals_and_none_repeats_a_stored_text(
    dictionary: Dictionary,
) -> None:
    existing = _stored(dictionary)
    low = [q for q in existing if q.kind == "feasible"][:1]
    found, _ = _propose(dictionary, existing, low, per_query=3)
    assert 1 <= len(found) <= 3
    stored_texts = {q.text.strip().lower() for q in existing}
    texts = [r.proposal.text.strip().lower() for r in found]
    assert not stored_texts & set(texts)
    assert len(texts) == len(set(texts))


def test_the_proposals_are_reproducible(dictionary: Dictionary) -> None:
    existing = _stored(dictionary)
    low = [q for q in existing if q.kind == "feasible"][:2]
    first, _ = _propose(dictionary, existing, low)
    second, _ = _propose(dictionary, existing, low)
    assert [(r.replaces, r.proposal.text) for r in first] == [(r.replaces, r.proposal.text) for r in second]


def test_a_query_whose_template_is_unknown_is_reported_as_a_shortfall(dictionary: Dictionary) -> None:
    existing = _stored(dictionary)
    low = [q.model_copy(update={"template_id": "gone"}) for q in existing if q.kind == "feasible"][:1]
    found, shortfalls = _propose(dictionary, existing, low)
    assert found == []
    assert shortfalls
    assert low[0].query_id in shortfalls[0]


def test_a_query_marked_replaced_by_the_empty_review_can_still_get_its_replacement(
    dictionary: Dictionary,
) -> None:
    existing = [_test_query(1).model_copy(update={"status": "replaced"}), _test_query(2)]
    updated = apply_replacements(existing, [_replacement("dev-feasible-01", 3)], dictionary, _support)
    assert {q.query_id: q.replaces for q in updated if q.replaces} == {"dev-feasible-03": "dev-feasible-01"}
