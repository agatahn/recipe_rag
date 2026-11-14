"""Ground-truth records and the derived `gt_state` predicate (research R4, data-model G1-G4)."""

from __future__ import annotations

from recipes_rag.core.contradictions import Constraints
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.eval.ground_truth import GroundTruthRecord, build_record, gt_state

ALL = frozenset(Diet)


def _diets(*names: str) -> frozenset[Diet]:
    return frozenset(Diet(n) for n in names)


# --- build_record -------------------------------------------------------------------------------


def test_alternative_with_a_clean_option_makes_the_diet_undecidable(dictionary: Dictionary) -> None:
    # NER keeps only "butter"; the line offers olive oil as well, so dairy cannot be decided.
    record = build_record(1, ["butter"], ["1 cup butter or olive oil"], dictionary)
    assert record.diets_unknown == _diets("dairy_free", "vegan")
    assert record.diets == ALL - _diets("dairy_free", "vegan")
    assert "butter" in record.ingredient_terms


def test_butter_or_margarine_still_violates_dairy_free(dictionary: Dictionary) -> None:
    # Margarine is "ambiguous, assume butter-based" (DP-009): every alternative violates.
    record = build_record(1, ["butter"], ["1 cup butter or margarine"], dictionary)
    assert record.diets_unknown == frozenset()
    assert Diet.DAIRY_FREE not in record.diets
    assert Diet.VEGAN not in record.diets


def test_free_from_qualifier_makes_the_diet_undecidable(dictionary: Dictionary) -> None:
    record = build_record(1, ["butter"], ["2 tbsp vegan butter"], dictionary)
    assert record.diets_unknown == _diets("dairy_free", "vegan")


def test_longer_entry_makes_the_name_contested(dictionary: Dictionary) -> None:
    record = build_record(1, ["milk"], ["1 cup almond milk"], dictionary)
    assert record.diets_unknown == _diets("dairy_free", "vegan")
    assert "milk" in record.terms_unknown
    assert "milk" in record.all_terms
    # R4 only moves recipes towards unknown; a nut that NER lost is left to the cross-check report.
    assert Diet.NUT_FREE in record.diets


def test_gluten_free_flour_is_undecidable_but_the_term_stands(dictionary: Dictionary) -> None:
    record = build_record(1, ["flour"], ["2 cups gluten-free flour"], dictionary)
    assert record.diets_unknown == _diets("gluten_free")
    assert "flour" in record.ingredient_terms
    assert "flour" not in record.terms_unknown


def test_eggplant_is_not_egg(dictionary: Dictionary) -> None:
    record = build_record(1, ["eggplant"], ["1 eggplant"], dictionary)
    assert "egg" not in record.all_terms
    assert Diet.VEGAN in record.diets


def test_soy_sauce_violates_gluten_free(dictionary: Dictionary) -> None:
    record = build_record(1, ["soy sauce"], ["1 tbsp soy sauce"], dictionary)
    assert Diet.GLUTEN_FREE not in record.diets
    assert Diet.GLUTEN_FREE not in record.diets_unknown


def test_unaligned_name_is_its_own_line(dictionary: Dictionary) -> None:
    record = build_record(1, ["butter"], ["1 cup water"], dictionary)
    assert record.unaligned_names == 1
    assert Diet.DAIRY_FREE not in record.diets
    assert record.diets_unknown == frozenset()


def test_name_aligns_to_the_first_line_containing_it(dictionary: Dictionary) -> None:
    lines = ["1 cup peanut butter", "2 tbsp butter or olive oil"]
    record = build_record(1, ["butter"], lines, dictionary)
    # "butter" is a contiguous run of the first line, whose reading has no dairy: contested.
    assert Diet.DAIRY_FREE in record.diets_unknown
    assert record.unaligned_names == 0


def test_empty_ner_gives_no_diets(dictionary: Dictionary) -> None:
    record = build_record(1, [], ["1 cup butter"], dictionary)
    assert record.diets == frozenset()
    assert record.diets_unknown == frozenset()
    assert record.ingredient_terms == frozenset()


def test_unrecognised_names_give_no_diets(dictionary: Dictionary) -> None:
    record = build_record(1, ["zzzqx"], ["1 cup zzzqx"], dictionary)
    assert record.diets == frozenset()
    assert record.diets_unknown == frozenset()


def test_clean_violation_wins_over_a_conflicted_one(dictionary: Dictionary) -> None:
    lines = ["1 cup butter or olive oil", "1 cup milk"]
    record = build_record(1, ["butter", "milk"], lines, dictionary)
    assert Diet.DAIRY_FREE not in record.diets
    assert Diet.DAIRY_FREE not in record.diets_unknown
    assert Diet.VEGAN not in record.diets_unknown


def test_record_keeps_the_ner_names(dictionary: Dictionary) -> None:
    record = build_record(7, ["butter", "milk"], ["1 cup butter", "1 cup milk"], dictionary)
    assert record.recipe_id == 7
    assert record.ner == ("butter", "milk")


# --- gt_state -----------------------------------------------------------------------------------


def _record(
    *,
    diets: frozenset[Diet] = frozenset(),
    diets_unknown: frozenset[Diet] = frozenset(),
    terms: frozenset[str] = frozenset(),
    all_terms: frozenset[str] | None = None,
    terms_unknown: frozenset[str] = frozenset(),
) -> GroundTruthRecord:
    return GroundTruthRecord(
        recipe_id=1,
        ner=(),
        ingredient_terms=terms,
        all_terms=terms if all_terms is None else all_terms,
        diets=diets,
        diets_unknown=diets_unknown,
        terms_unknown=terms_unknown,
        unaligned_names=0,
    )


def test_gt_state_satisfies(dictionary: Dictionary) -> None:
    record = _record(diets=_diets("vegan", "gluten_free"), terms=frozenset({"rice", "tomato"}))
    query = Constraints(diets=_diets("vegan"), require=frozenset({"rice"}), exclude=frozenset({"egg"}))
    assert gt_state(record, query, dictionary) == "satisfies"


def test_gt_state_violates_for_missing_diet_missing_required_or_present_excluded(
    dictionary: Dictionary,
) -> None:
    record = _record(diets=_diets("vegan"), terms=frozenset({"rice", "egg"}))
    assert gt_state(record, Constraints(diets=_diets("nut_free")), dictionary) == "violates"
    assert gt_state(record, Constraints(require=frozenset({"tomato"})), dictionary) == "violates"
    assert gt_state(record, Constraints(exclude=frozenset({"egg"})), dictionary) == "violates"


def test_gt_state_unknown_when_only_undecidable(dictionary: Dictionary) -> None:
    record = _record(
        diets=_diets("vegan"),
        diets_unknown=_diets("dairy_free"),
        terms=frozenset({"milk", "rice"}),
        terms_unknown=frozenset({"milk"}),
    )
    assert gt_state(record, Constraints(diets=_diets("dairy_free")), dictionary) == "unknown"
    assert gt_state(record, Constraints(require=frozenset({"milk"})), dictionary) == "unknown"
    # almond milk with NER "milk": excluding milk cannot be decided (FR-004)
    assert gt_state(record, Constraints(exclude=frozenset({"milk"})), dictionary) == "unknown"


def test_gt_state_violation_beats_unknown(dictionary: Dictionary) -> None:
    record = _record(diets_unknown=_diets("dairy_free"), terms=frozenset({"rice"}))
    query = Constraints(diets=_diets("dairy_free"), require=frozenset({"tomato"}))
    assert gt_state(record, query, dictionary) == "violates"


def test_gt_state_group_exclusion_uses_expanded_terms(dictionary: Dictionary) -> None:
    record = build_record(1, ["butter"], ["1 cup butter"], dictionary)
    assert gt_state(record, Constraints(exclude=frozenset({"dairy"})), dictionary) == "violates"


def test_gt_state_ignores_names_outside_the_dictionary(dictionary: Dictionary) -> None:
    record = _record(terms=frozenset({"rice"}))
    assert gt_state(record, Constraints(exclude=frozenset({"zzzqx"})), dictionary) == "satisfies"
