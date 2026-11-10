"""Set-level checks: split counts (Q1), coverage (FR-014, FR-016) and disjoint splits."""

from __future__ import annotations

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.eval.queries.checks import (
    HARD_CASES,
    check_coverage,
    check_split_counts,
    check_splits_disjoint,
    split_counts,
)
from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints

DIETS = list(Diet)


def _q(
    split: str,
    kind: str,
    number: int,
    *,
    topic_kind: str | None = None,
    diets: list[Diet] | None = None,
    exclude: list[str] | None = None,
    require: list[str] | None = None,
    status: str = "active",
    text: str | None = None,
    topic: str = "risotto",
) -> EvalQuery:
    return EvalQuery(
        query_id=f"{split}-{kind}-{number:02d}",
        text=text or f"{split} {kind} {number} {topic}",
        kind=kind,  # pyright: ignore[reportArgumentType]
        split=split,  # pyright: ignore[reportArgumentType]
        topic_kind=topic_kind,  # pyright: ignore[reportArgumentType]
        constraints=QueryConstraints(
            topic=topic,
            search_text=topic,
            keywords=[topic],
            diets=diets or [],
            exclude_ingredients=exclude or [],
            require_ingredients=require or [],
        ),
        candidate_count=None if kind == "contradiction" else (0 if kind == "empty" else 80),
        template_id="t",
        status=status,  # pyright: ignore[reportArgumentType]
    )


def _full_set(split: str) -> list[EvalQuery]:
    sizes = {"test": (20, 20, 6, 4), "dev": (4, 4, 2, 2)}[split]
    queries: list[EvalQuery] = []
    number = 1
    for kind, topic_kind, count in (
        ("feasible", "concrete", sizes[0]),
        ("feasible", "abstract", sizes[1]),
        ("empty", None, sizes[2]),
        ("contradiction", None, sizes[3]),
    ):
        for _ in range(count):
            queries.append(_q(split, kind, number, topic_kind=topic_kind))
            number += 1
    return queries


def test_complete_splits_have_no_problems() -> None:
    assert check_split_counts(_full_set("test"), "test") == ()
    assert check_split_counts(_full_set("dev"), "dev") == ()
    assert split_counts(_full_set("test"), "test") == {
        "feasible/concrete": 20,
        "feasible/abstract": 20,
        "empty": 6,
        "contradiction": 4,
    }


def test_missing_counts_are_reported_per_kind_and_topic_kind() -> None:
    queries = [q for q in _full_set("test") if not (q.kind == "feasible" and q.topic_kind == "abstract")][:-2]
    problems = check_split_counts(queries, "test")
    assert any("feasible/abstract" in p and "missing 20" in p for p in problems)
    assert any("contradiction" in p and "missing 2" in p for p in problems)
    assert not any("feasible/concrete" in p for p in problems)


def test_only_active_and_frozen_queries_count() -> None:
    queries = _full_set("dev")
    queries[0] = _q("dev", "feasible", 1, topic_kind="concrete", status="replaced")
    problems = check_split_counts(queries, "dev")
    assert any("feasible/concrete" in p and "missing 1" in p for p in problems)
    queries.append(_q("dev", "feasible", 99, topic_kind="concrete", status="frozen"))
    assert check_split_counts(queries, "dev") == ()


def _test_feasible(dictionary: Dictionary) -> list[EvalQuery]:
    """40 feasible queries: diets spread evenly, 20 with an ingredient condition (10 exclude, 10 require)."""
    queries: list[EvalQuery] = []
    for i in range(40):
        topic_kind = "concrete" if i < 20 else "abstract"
        kwargs: dict = {"diets": [DIETS[i % 5]]}
        if i % 2 == 0:
            kwargs["exclude" if i % 4 == 0 else "require"] = ["egg" if i % 4 == 0 else "rice"]
        queries.append(_q("test", "feasible", i + 1, topic_kind=topic_kind, topic=f"topic {i}", **kwargs))
    return queries


def _contradictions() -> list[EvalQuery]:
    return [
        _q("test", "contradiction", 41, diets=[Diet.VEGAN], require=["egg"]),
        _q("test", "contradiction", 42, diets=[Diet.VEGAN], require=["milk"]),
        _q("test", "contradiction", 43, require=["butter"], exclude=["dairy"]),
        _q("test", "contradiction", 44, require=["milk"], exclude=["milk"]),
    ]


def _support_all(query: EvalQuery, case: str) -> int:
    return 5


def test_coverage_passes_on_a_balanced_test_set(dictionary: Dictionary) -> None:
    queries = _test_feasible(dictionary) + _contradictions()
    assert check_coverage(queries, "test", dictionary, _support_all) == ()


def test_each_diet_needs_eight_feasible_queries(dictionary: Dictionary) -> None:
    queries = [q for q in _test_feasible(dictionary) if Diet.NUT_FREE not in q.constraints.diets]
    queries += [_q("test", "feasible", 50 + i, topic_kind="abstract", diets=[Diet.VEGAN]) for i in range(8)]
    problems = check_coverage(queries + _contradictions(), "test", dictionary, _support_all)
    assert any("nut_free" in p and "8" in p for p in problems)


def test_ingredient_conditions_must_be_16_to_24_of_the_feasible_queries(dictionary: Dictionary) -> None:
    queries = [
        _q("test", "feasible", i + 1, topic_kind="concrete", diets=[DIETS[i % 5]], topic=f"t{i}")
        for i in range(40)
    ]
    problems = check_coverage(queries + _contradictions(), "test", dictionary, _support_all)
    assert any("ingredient condition" in p and "16" in p for p in problems)


def test_both_condition_types_must_appear(dictionary: Dictionary) -> None:
    queries = _test_feasible(dictionary)
    queries = [
        q.model_copy(update={"constraints": q.constraints.model_copy(update={"require_ingredients": []})})
        for q in queries
    ]
    problems = check_coverage(queries + _contradictions(), "test", dictionary, _support_all)
    assert any("require" in p for p in problems)


def test_both_contradiction_rules_must_appear(dictionary: Dictionary) -> None:
    only_diet = [
        *_contradictions()[:2],
        _q("test", "contradiction", 45, diets=[Diet.NUT_FREE], require=["almond"]),
        _q("test", "contradiction", 46, diets=[Diet.VEGAN], require=["honey"]),
    ]
    problems = check_coverage(_test_feasible(dictionary) + only_diet, "test", dictionary, _support_all)
    assert any("require_exclude" in p for p in problems)


def test_every_hard_case_needs_a_query_with_three_candidates(dictionary: Dictionary) -> None:
    queries = _test_feasible(dictionary) + _contradictions()

    def support(query: EvalQuery, case: str) -> int:
        return 2 if case == "almond milk" else 5

    problems = check_coverage(queries, "test", dictionary, support)
    assert any("almond milk" in p for p in problems)
    assert not any("soy sauce" in p for p in problems)
    assert set(HARD_CASES) == {"almond milk", "soy sauce", "butter or margarine", "soy sauce in directions"}


def test_dev_split_only_needs_each_diet_once(dictionary: Dictionary) -> None:
    queries = [
        _q("dev", "feasible", i + 1, topic_kind="concrete", diets=[DIETS[i]], topic=f"t{i}") for i in range(5)
    ]
    assert check_coverage(queries, "dev", dictionary, lambda q, c: 0) == ()
    problems = check_coverage(queries[:4], "dev", dictionary, lambda q, c: 0)
    assert any("nut_free" in p for p in problems)


def test_splits_must_be_disjoint() -> None:
    dev = _q("dev", "feasible", 1, topic_kind="concrete", text="vegan risotto", diets=[Diet.VEGAN])
    other_text = _q("test", "feasible", 1, topic_kind="concrete", text="vegan risotto", diets=[Diet.NUT_FREE])
    same_constraints = _q(
        "test", "feasible", 2, topic_kind="concrete", text="a vegan risotto", diets=[Diet.VEGAN]
    )
    different = _q("test", "feasible", 3, topic_kind="concrete", text="nut-free pasta", topic="pasta")
    assert any("text" in p for p in check_splits_disjoint([dev, other_text]))
    assert any("constraint" in p for p in check_splits_disjoint([dev, same_constraints]))
    assert check_splits_disjoint([dev, different]) == ()
