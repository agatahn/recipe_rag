"""The seeded query generator (spec 003 US3; invariants Q2-Q5, FR-012, FR-017)."""

from __future__ import annotations

from query_fixtures import TEMPLATES, TOPICS, synthetic_records

from recipes_rag.core.contradictions import Constraints, find_conflicts
from recipes_rag.dictionary import Dictionary, Diet, resolve_name
from recipes_rag.dictionary.normalize import normalize_line
from recipes_rag.eval.queries.checks import to_constraints
from recipes_rag.eval.queries.generator import GenerationResult, generate
from recipes_rag.eval.queries.index import MemoryIndex
from recipes_rag.eval.queries.model import QueryConstraints

RECORDS = synthetic_records()
FINGERPRINTS = {
    "topics": "sha256:t",
    "templates": "sha256:x",
    "dictionary": "sha256:d",
    "ground_truth": "sha256:g",
}


def _run(dictionary: Dictionary, *, seed: int = 1, split: str = "dev", **kwargs) -> GenerationResult:
    options = {"per_template": 3, "attempts": 300, "fingerprints": FINGERPRINTS} | kwargs
    return generate(
        split=split,  # pyright: ignore[reportArgumentType]
        seed=seed,
        topics=TOPICS,
        templates=TEMPLATES,
        dictionary=dictionary,
        index=MemoryIndex(RECORDS, dictionary),
        **options,
    )


def _contains_run(tokens: tuple[str, ...], run: tuple[str, ...]) -> bool:
    return any(tokens[i : i + len(run)] == run for i in range(len(tokens) - len(run) + 1))


def _by_kind(result: GenerationResult, kind: str):
    return [p for p in result.proposals if p.kind == kind]


def test_same_seed_gives_the_same_proposals_in_order(dictionary: Dictionary) -> None:
    first, second = _run(dictionary, seed=5), _run(dictionary, seed=5)
    assert first.proposals == second.proposals
    assert first.proposals
    assert _run(dictionary, seed=6).proposals != first.proposals


def test_inputs_are_recorded_with_the_proposals(dictionary: Dictionary) -> None:
    result = _run(dictionary, seed=9)
    assert result.inputs["seed"] == 9
    assert result.inputs["split"] == "dev"
    for name, fingerprint in FINGERPRINTS.items():
        assert result.inputs[name] == fingerprint


def test_every_kind_is_proposed(dictionary: Dictionary) -> None:
    result = _run(dictionary)
    assert {p.kind for p in result.proposals} == {"feasible", "empty", "contradiction"}
    assert {p.topic_kind for p in _by_kind(result, "feasible")} == {"concrete", "abstract"}


def test_feasible_proposals_follow_q2(dictionary: Dictionary) -> None:
    index = MemoryIndex(RECORDS, dictionary)
    for p in _by_kind(_run(dictionary), "feasible"):
        c = p.constraints
        assert c.topic is not None
        assert 1 <= len(c.diets) <= 2
        assert len(c.exclude_ingredients) + len(c.require_ingredients) <= 1
        assert p.candidate_count is not None
        assert p.candidate_count >= 50
        assert p.candidate_count == index.satisfying(to_constraints(c))
        assert p.split == "dev"


def test_empty_proposals_have_no_possible_recipe_and_no_conflict(dictionary: Dictionary) -> None:
    index = MemoryIndex(RECORDS, dictionary)
    empties = _by_kind(_run(dictionary), "empty")
    assert empties
    for p in empties:
        constraints = to_constraints(p.constraints)
        assert index.possible(constraints) == 0
        assert index.satisfying(constraints) == 0
        assert find_conflicts(constraints, dictionary) == []
        assert p.candidate_count == 0
        assert p.topic_kind is None


def test_contradiction_proposals_trigger_the_conflict_check(dictionary: Dictionary) -> None:
    result = _run(dictionary)
    contradictions = _by_kind(result, "contradiction")
    assert contradictions
    for p in contradictions:
        assert find_conflicts(to_constraints(p.constraints), dictionary)
        assert p.candidate_count is None
    for p in result.proposals:
        if p.kind != "contradiction":
            assert find_conflicts(to_constraints(p.constraints), dictionary) == []


def test_both_contradiction_rules_are_generated(dictionary: Dictionary) -> None:
    kinds = {
        c.kind
        for p in _by_kind(_run(dictionary), "contradiction")
        for c in find_conflicts(to_constraints(p.constraints), dictionary)
    }
    assert kinds == {"diet_requirement", "require_exclude"}


def test_ingredients_are_dictionary_entries(dictionary: Dictionary) -> None:
    for p in _run(dictionary).proposals:
        for name in (*p.constraints.exclude_ingredients, *p.constraints.require_ingredients):
            assert resolve_name(name, dictionary) == name


def test_ranking_fields_follow_q3(dictionary: Dictionary) -> None:
    topics = {t.name: t for t in TOPICS}
    diet_tokens = {d.value for d in Diet}
    for p in _run(dictionary).proposals:
        c = p.constraints
        assert c.topic is not None
        topic = topics[c.topic]
        search_tokens = normalize_line(c.search_text)
        assert (
            normalize_line(topic.search_phrase) == search_tokens[: len(normalize_line(topic.search_phrase))]
        )
        for required in c.require_ingredients:
            assert normalize_line(required) == search_tokens[-len(normalize_line(required)) :]
            assert required in c.keywords
        assert set(topic.keywords) <= set(c.keywords)
        all_tokens = set(search_tokens) | {t for k in c.keywords for t in normalize_line(k)}
        assert not (all_tokens & diet_tokens)
        for excluded in c.exclude_ingredients:
            assert excluded not in c.keywords
            assert not _contains_run(search_tokens, normalize_line(excluded))


def test_text_states_every_hard_constraint_and_no_other_diet(dictionary: Dictionary) -> None:
    for p in _run(dictionary).proposals:
        tokens = normalize_line(p.text)
        for diet in p.constraints.diets:
            assert diet.value in tokens, p.text
        for diet in set(Diet) - set(p.constraints.diets):
            assert diet.value not in tokens, p.text
        for name in (*p.constraints.exclude_ingredients, *p.constraints.require_ingredients):
            assert " ".join(normalize_line(name)) in " ".join(tokens), p.text


def test_duplicates_of_existing_queries_are_skipped(dictionary: Dictionary) -> None:
    first = _run(dictionary, seed=3)
    existing = list(first.proposals)
    second = _run(dictionary, seed=3, existing=existing)
    keys = {(e.text) for e in existing}
    assert not [p for p in second.proposals if p.text in keys]
    constraint_keys = {
        (
            e.constraints.topic,
            frozenset(e.constraints.diets),
            frozenset(e.constraints.exclude_ingredients),
            frozenset(e.constraints.require_ingredients),
        )
        for e in existing
        if e.kind == "feasible"
    }
    for p in _by_kind(second, "feasible"):
        c = p.constraints
        key = (
            c.topic,
            frozenset(c.diets),
            frozenset(c.exclude_ingredients),
            frozenset(c.require_ingredients),
        )
        assert key not in constraint_keys


def test_no_duplicates_inside_one_run(dictionary: Dictionary) -> None:
    result = _run(dictionary, per_template=6)
    texts = [p.text for p in result.proposals]
    assert len(texts) == len(set(texts))


def test_exhausted_budget_reports_a_shortfall_and_never_lowers_the_bound(dictionary: Dictionary) -> None:
    few = RECORDS[:30]  # at most 30 candidates: below the bound of 50
    result = generate(
        split="dev",
        seed=1,
        topics=TOPICS,
        templates=TEMPLATES,
        dictionary=dictionary,
        index=MemoryIndex(few, dictionary),
        per_template=3,
        attempts=40,
    )
    assert not _by_kind(result, "feasible")
    shortfalls = [s for s in result.shortfalls if s.template_id.startswith("feasible")]
    assert shortfalls
    for shortfall in shortfalls:
        assert shortfall.found == 0
        assert shortfall.wanted == 3
        assert "attempt budget" in shortfall.reason


def test_constraints_model_is_the_boundary_type(dictionary: Dictionary) -> None:
    for p in _run(dictionary).proposals:
        assert isinstance(p.constraints, QueryConstraints)
        assert isinstance(to_constraints(p.constraints), Constraints)
