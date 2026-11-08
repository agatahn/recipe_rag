from __future__ import annotations

import pytest
from fakes import FakeEncoder, InMemoryStore

from recipes_rag.core.embeddings import MODELS
from recipes_rag.errors import EmbeddingError
from recipes_rag.index.job import MAX_LISTED_FAILURES, benchmark, embed_pending

BGE = MODELS["bge"]


def store_with(n: int) -> InMemoryStore:
    return InMemoryStore(texts={i: f"recipe {i} " + "word " * (i % 7) for i in range(1, n + 1)})


def test_full_run_embeds_everything_in_chunks_ordered_by_id() -> None:
    store = store_with(25)
    encoder = FakeEncoder(BGE)
    run = embed_pending(store, encoder, chunk_size=10)
    assert run.embedded == 25
    assert run.failed == 0
    assert run.mode == "full"
    assert [len(c) for c in encoder.calls] == [10, 10, 5]
    assert encoder.calls[0] == tuple(range(1, 11))
    assert store.count_pending(BGE) == 0
    assert run.model_key == "bge"
    assert run.model_id == BGE.model_id
    assert run.model_revision == "fake-rev"
    assert run.run_id.endswith("-bge")


def test_second_run_embeds_nothing() -> None:
    store = store_with(12)
    embed_pending(store, FakeEncoder(BGE), chunk_size=5)
    encoder = FakeEncoder(BGE)
    run = embed_pending(store, encoder, chunk_size=5)
    assert run.embedded == 0
    assert encoder.calls == []


def test_interrupted_run_resumes_without_redoing_stored_chunks() -> None:
    store = store_with(30)
    with pytest.raises(KeyboardInterrupt):
        embed_pending(store, FakeEncoder(BGE, explode_on_call=2), chunk_size=10)
    assert store.count_pending(BGE) == 20

    encoder = FakeEncoder(BGE)
    run = embed_pending(store, encoder, chunk_size=10)
    assert run.embedded == 20
    assert encoder.calls[0][0] == 11
    assert store.count_pending(BGE) == 0


def test_limit_stops_after_n() -> None:
    store = store_with(30)
    run = embed_pending(store, FakeEncoder(BGE), chunk_size=8, limit=12)
    assert run.embedded == 12
    assert run.mode == "limit"
    assert store.count_pending(BGE) == 18


def test_permanent_failures_are_listed_and_do_not_stop_the_run() -> None:
    store = store_with(40)
    fail_ids = frozenset(range(2, 40, 2))  # 19 failures, spread across chunks
    run = embed_pending(store, FakeEncoder(BGE, fail_ids=fail_ids), chunk_size=10)
    assert run.failed == 19
    assert run.embedded == 21
    assert {f.recipe_id for f in run.failures} == fail_ids
    assert all("ValidationException" in f.reason for f in run.failures)


def test_failure_list_is_capped() -> None:
    store = store_with(60)
    fail_ids = frozenset(range(1, 60, 2))  # 30 failures
    run = embed_pending(store, FakeEncoder(BGE, fail_ids=fail_ids), chunk_size=10)
    assert run.failed == 30
    assert len(run.failures) == MAX_LISTED_FAILURES == 20


def test_chunk_where_every_recipe_fails_stops_the_job() -> None:
    store = store_with(20)
    with pytest.raises(EmbeddingError, match="every recipe"):
        embed_pending(store, FakeEncoder(BGE, fail_ids=frozenset(range(1, 21))), chunk_size=10)


def test_failed_recipes_are_not_refetched_within_a_run() -> None:
    store = store_with(10)
    encoder = FakeEncoder(BGE, fail_ids=frozenset({3}))
    embed_pending(store, encoder, chunk_size=4)
    seen = [i for call in encoder.calls for i in call]
    assert seen.count(3) == 1


def test_stale_writes_are_counted() -> None:
    store = store_with(10)
    store.stale_ids = frozenset({4, 5})
    run = embed_pending(store, FakeEncoder(BGE), chunk_size=10)
    assert run.embedded == 8
    assert run.skipped_stale == 2


def test_benchmark_writes_nothing_and_projects_full_time() -> None:
    store = store_with(50)
    encoder = FakeEncoder(BGE)
    run = benchmark(store, encoder, n=20, chunk_size=8)
    assert run.mode == "benchmark"
    assert run.embedded == 20
    assert store.writes == 0
    assert store.count_pending(BGE) == 50
    assert run.recipes_per_s > 0
    assert run.projected_full_s == pytest.approx(run.elapsed_s / 20 * 50)
    # the warm-up call is excluded from the timed set but still happens
    assert sum(len(c) for c in encoder.calls) > 20
