"""Hypothesis invariants of the generator over random seeds (Q3, Q4)."""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from query_fixtures import TEMPLATES, TOPICS, synthetic_records

from recipes_rag.core.contradictions import find_conflicts
from recipes_rag.dictionary import Diet, load_dictionary
from recipes_rag.dictionary.normalize import normalize_line
from recipes_rag.eval.queries.checks import to_constraints
from recipes_rag.eval.queries.generator import generate
from recipes_rag.eval.queries.index import MemoryIndex

_DICTIONARY = load_dictionary()
_INDEX = MemoryIndex(synthetic_records(), _DICTIONARY)
_DIET_TOKENS = {d.value for d in Diet}


def _surface_forms(entry: str) -> list[tuple[str, ...]]:
    return [tokens for tokens, name in _DICTIONARY.surface_index.items() if name == entry]


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(min_value=0, max_value=10_000), split=st.sampled_from(["dev", "test"]))
def test_ranking_fields_never_hold_diets_or_excluded_ingredients(seed: int, split: str) -> None:
    result = generate(
        split=split,  # pyright: ignore[reportArgumentType]
        seed=seed,
        topics=TOPICS,
        templates=TEMPLATES,
        dictionary=_DICTIONARY,
        index=_INDEX,
        per_template=2,
        attempts=80,
    )
    for p in result.proposals:
        c = p.constraints
        fields = [c.search_text, *c.keywords]
        tokens = [normalize_line(f) for f in fields]
        assert not any(set(t) & _DIET_TOKENS for t in tokens)
        for excluded in c.exclude_ingredients:
            for form in _surface_forms(excluded):
                for field_tokens in tokens:
                    n = len(form)
                    assert all(field_tokens[i : i + n] != form for i in range(len(field_tokens) - n + 1))


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_conflict_exists_exactly_for_contradiction_queries(seed: int) -> None:
    result = generate(
        split="test",
        seed=seed,
        topics=TOPICS,
        templates=TEMPLATES,
        dictionary=_DICTIONARY,
        index=_INDEX,
        per_template=2,
        attempts=80,
    )
    for p in result.proposals:
        conflicts = find_conflicts(to_constraints(p.constraints), _DICTIONARY)
        assert bool(conflicts) == (p.kind == "contradiction")
