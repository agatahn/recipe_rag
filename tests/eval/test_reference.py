"""Reference lists: the pure parts (research R6, acceptance US5-1..3)."""

from __future__ import annotations

from collections.abc import Iterable

from recipes_rag.core.contradictions import Constraints
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.eval.reference import (
    CHANNEL_ORDER,
    REJECTED_LIMIT,
    Member,
    PoolEntry,
    empty_control_set,
    fts_query,
    merge_channels,
    select_rejected,
    tags_pass,
)


def _tags(
    recipe_id: int,
    *,
    terms: Iterable[str] = (),
    all_terms: Iterable[str] | None = None,
    diets: Iterable[Diet] = (),
) -> RecipeTags:
    return RecipeTags(
        recipe_id, frozenset(terms), frozenset(terms if all_terms is None else all_terms), frozenset(diets)
    )


def test_merge_is_the_deduplicated_union_ranked_by_best_rank_then_recipe_id() -> None:
    merged = merge_channels({"titan": [5, 3, 9], "bge": [3, 7], "qwen": [], "fts": [9, 5]})
    assert [(e.recipe_id, e.rank) for e in merged] == [(3, 1), (5, 2), (9, 3), (7, 4)]
    assert len({e.recipe_id for e in merged}) == len(merged)


def test_merge_keeps_the_best_channel_rank_apart_from_the_unique_position() -> None:
    merged = merge_channels({"titan": [5, 3, 9], "bge": [3, 7], "qwen": [], "fts": [9, 5]})
    assert {e.recipe_id: e.best_rank for e in merged} == {3: 1, 5: 1, 9: 1, 7: 2}
    # position 4 is the unique rank; the best channel rank of recipe 7 is 2, which --depth uses
    assert [e.rank for e in merged] == [1, 2, 3, 4]


def test_merge_names_every_channel_that_found_the_recipe_in_channel_order() -> None:
    merged = {e.recipe_id: e.channels for e in merge_channels({"fts": [9], "titan": [9, 1], "bge": [1]})}
    assert merged == {9: ("titan", "fts"), 1: ("titan", "bge")}
    assert CHANNEL_ORDER == ("titan", "bge", "qwen", "fts")


def test_merge_of_empty_channels_is_empty() -> None:
    assert merge_channels({"titan": [], "fts": []}) == []


def test_merge_ranks_are_unique_even_when_best_ranks_tie() -> None:
    merged = merge_channels({"titan": [4, 8, 2], "bge": [8, 2, 4]})
    assert [(e.recipe_id, e.rank) for e in merged] == [(4, 1), (8, 2), (2, 3)]


def test_tags_pass_applies_diets_required_and_excluded_entries(dictionary: Dictionary) -> None:
    constraints = Constraints(
        diets=frozenset({Diet.VEGAN}), require=frozenset({"egg"}), exclude=frozenset({"dairy"})
    )
    ok = _tags(1, terms={"egg"}, diets={Diet.VEGAN})
    assert tags_pass(ok, constraints, dictionary)
    assert not tags_pass(_tags(2, terms={"egg"}, diets=set()), constraints, dictionary)  # diet missing
    assert not tags_pass(
        _tags(3, terms={"rice"}, diets={Diet.VEGAN}), constraints, dictionary
    )  # required missing
    assert not tags_pass(
        _tags(4, terms={"egg"}, all_terms={"egg", "dairy"}, diets={Diet.VEGAN}), constraints, dictionary
    )  # excluded present


def test_names_outside_the_dictionary_are_soft_and_never_reject(dictionary: Dictionary) -> None:
    constraints = Constraints(require=frozenset({"unobtainium"}), exclude=frozenset({"unobtainium"}))
    assert tags_pass(_tags(1), constraints, dictionary)


def _members(n_failing: int, n_passing: int) -> list[Member]:
    members = [
        Member(100 + i, distance=0.50 - i * 0.01, tags=_tags(100 + i, terms={"rice"}), channels=("titan",))
        for i in range(n_failing)
    ]
    members += [
        Member(
            200 + i,
            distance=0.10 + i * 0.01,
            tags=_tags(200 + i, terms={"egg"}, diets={Diet.VEGAN}),
            channels=("bge",),
        )
        for i in range(n_passing)
    ]
    return members


def test_rejected_are_the_failing_members_nearest_by_titan_distance_first_ten(dictionary: Dictionary) -> None:
    constraints = Constraints(diets=frozenset({Diet.VEGAN}), require=frozenset({"egg"}))
    rejected = select_rejected(_members(n_failing=15, n_passing=5), constraints, dictionary)
    assert len(rejected) == REJECTED_LIMIT == 10
    # failing members 100..114 have distances 0.50 down to 0.36: the ten nearest are 114..105
    assert [e.recipe_id for e in rejected] == list(range(114, 104, -1))
    assert [e.rank for e in rejected] == list(range(1, 11))
    assert all(e.recipe_id < 200 for e in rejected)  # members that satisfy the tags are not rejected


def test_fewer_failing_members_than_the_limit_are_all_returned(dictionary: Dictionary) -> None:
    constraints = Constraints(diets=frozenset({Diet.VEGAN}), require=frozenset({"egg"}))
    assert len(select_rejected(_members(3, 5), constraints, dictionary)) == 3
    assert select_rejected(_members(0, 5), constraints, dictionary) == []


def test_empty_control_set_is_the_unfiltered_union_plus_contested_recipes() -> None:
    union = [PoolEntry(3, 1, ("titan",)), PoolEntry(5, 2, ("fts",))]
    control = empty_control_set(union, contested_ids=[5, 40, 41])
    assert [e.recipe_id for e in control] == [3, 5, 40, 41]
    assert [e.rank for e in control] == [1, 2, 3, 4]
    assert control[2].channels == ("contested",)
    assert control[1].channels == ("fts",)  # already in the union: keeps its channels
    assert control[2].best_rank is None  # not found by a search, so --depth never drops it


def test_empty_control_set_without_contested_recipes_is_the_union() -> None:
    union = [PoolEntry(3, 1, ("titan",))]
    assert empty_control_set(union, contested_ids=[]) == union


def test_the_fts_query_joins_keywords_with_or() -> None:
    assert fts_query(["lemon", "cake"]) == "lemon OR cake"
    assert fts_query(["rolls"]) == "rolls"
    assert fts_query([]) == ""
    assert fts_query(["no-bake", "dessert"]) == "no-bake OR dessert"
