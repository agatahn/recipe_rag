"""Hypothesis invariants of the ground-truth record (data-model G2-G4)."""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from recipes_rag.dictionary import Dictionary, load_dictionary
from recipes_rag.eval.ground_truth import build_record

_DICTIONARY = load_dictionary()
_SURFACES = sorted(" ".join(tokens) for tokens in _DICTIONARY.surface_index)
_NOISE = ["fresh", "chopped", "large", "zzzqx", "or", "and", "gluten free", "vegan", "plain", "ripe"]

_names = st.lists(st.sampled_from(_SURFACES + _NOISE), min_size=0, max_size=4).map(" ".join)
_ner = st.lists(st.sampled_from(_SURFACES) | _names.filter(bool), max_size=6)
_lines = st.lists(
    st.builds(
        lambda qty, first, second, joiner: f"{qty} cup {first} {joiner} {second}".strip(),
        st.integers(1, 9),
        st.sampled_from(_SURFACES + _NOISE),
        st.sampled_from(_SURFACES + _NOISE),
        st.sampled_from(["or", "and", ""]),
    ),
    max_size=6,
)

_SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _build(dictionary: Dictionary, ner: list[str], lines: list[str]):
    return build_record(1, ner, lines, dictionary)


@_SETTINGS
@given(ner=_ner, lines=_lines)
def test_diets_and_undecidable_diets_are_disjoint(ner: list[str], lines: list[str]) -> None:
    record = _build(_DICTIONARY, ner, lines)
    assert not (record.diets & record.diets_unknown)
    assert record.terms_unknown <= record.all_terms
    assert record.ingredient_terms <= record.all_terms


@_SETTINGS
@given(ner=_ner, lines=_lines)
def test_nothing_recognised_means_nothing_decided(ner: list[str], lines: list[str]) -> None:
    record = _build(_DICTIONARY, ner, lines)
    if not record.all_terms:
        assert record.diets == frozenset()
        assert record.diets_unknown == frozenset()
        assert record.terms_unknown == frozenset()


@_SETTINGS
@given(ner=_ner, lines=_lines)
def test_build_record_is_deterministic(ner: list[str], lines: list[str]) -> None:
    assert _build(_DICTIONARY, ner, lines) == _build(_DICTIONARY, ner, lines)
