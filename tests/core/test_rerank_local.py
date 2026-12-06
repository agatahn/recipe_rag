"""The local cross-encoder reranker and its offline pre-flight check (005-local-reranker)."""

from __future__ import annotations

import threading
from decimal import Decimal

import pytest
from rerank_fakes import FakeCrossEncoder, fake_hub, fake_torch

from recipes_rag.config import Settings, get_settings
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.prompts import load_prompt
from recipes_rag.core.rerank.local import LocalCrossEncoderReranker, check_local_reranker
from recipes_rag.errors import RerankerError, RerankerUnavailableError

ETTIN = "cross-encoder/ettin-reranker-150m-v1"
QWEN = "Qwen/Qwen3-Reranker-0.6B"
REVISION = "abc123"


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    fake_hub(monkeypatch, REVISION)
    fake_torch(monkeypatch, cuda=True)
    return get_settings(env_file=None)


def _docs(n: int) -> list[tuple[int, str]]:
    return [(100 + i, "word " * (i + 1)) for i in range(n)]


def _rerank(settings: Settings, model: FakeCrossEncoder, docs, top_n: int = 10, calls: list | None = None):
    log: list[ModelCall] = [] if calls is None else calls
    reranker = LocalCrossEncoderReranker(settings, recorder=log.append, factory=model.factory)
    return reranker.rerank("curry", docs, top_n, run_id="r1", query_id="q1", variant="v1")


def test_orders_by_score_desc_top10(settings: Settings) -> None:
    """AC-1.1: the top 10 come from the candidates, best score first, scores kept."""
    docs = _docs(30)
    scores = {text: (i % 17) / 17 + i / 1000 for i, (_, text) in enumerate(docs)}
    outcome = _rerank(settings, FakeCrossEncoder(scores), docs)
    expected = sorted(docs, key=lambda d: -scores[d[1]])[:10]
    assert [r.recipe_id for r in outcome.results] == [i for i, _ in expected]
    assert [r.score for r in outcome.results] == pytest.approx([scores[t] for _, t in expected], abs=1e-6)


def test_scores_all_10_to_49_docs(settings: Settings) -> None:
    """AC-1.2: with 10 to 49 candidates every one of them is scored."""
    model = FakeCrossEncoder()
    docs = _docs(37)
    outcome = _rerank(settings, model, docs)
    assert sorted(d for _, d in model.pairs) == sorted(t for _, t in docs)
    assert len(outcome.results) == 10


def test_fewer_than_10_returned_all(settings: Settings) -> None:
    """AC-1.2: fewer than 10 candidates are all returned, in reranker order."""
    outcome = _rerank(settings, FakeCrossEncoder(), _docs(4))
    assert [r.recipe_id for r in outcome.results] == [100, 101, 102, 103]  # shorter doc scores higher


def test_no_docs_no_call(settings: Settings) -> None:
    """AC-1.2: with no candidates the model is not called and no call row is written."""
    model, calls = FakeCrossEncoder(), []
    outcome = _rerank(settings, model, [], calls=calls)
    assert (outcome.results, outcome.truncated) == ((), 0)
    assert model.pairs == []
    assert calls == []


def test_query_and_full_text_passed_unchanged(settings: Settings) -> None:
    """AC-1.3: the model gets the query as given and each full text, nothing cut or rewritten; it is
    loaded from the local cache only, with the configured device, max length and fp16 weights."""
    model = FakeCrossEncoder()
    text = "Chicken curry\n\nIngredients:\n- 2 chicken thighs\n\nDirections:\nSimmer.  " * 40
    _rerank(settings, model, [(7, text)])
    assert model.pairs == [("curry", text)]
    ((model_id, kwargs),) = model.factory_calls
    assert model_id == ETTIN
    assert kwargs["local_files_only"] is True
    assert kwargs["device"] == "cuda"
    assert kwargs["max_length"] == 4096
    assert str(kwargs["model_kwargs"]["dtype"]).endswith("float16")


def test_truncation_counted_over_max_length(settings: Settings) -> None:
    """AC-1.4: documents with more tokens than the max length are counted; shorter ones are not."""
    docs = [(1, "a b c"), (2, "word " * 50), (3, "a b")]
    short_limit = settings.model_copy(update={"reranker_max_length": 20})
    assert _rerank(short_limit, FakeCrossEncoder(), docs).truncated == 1
    assert _rerank(settings, FakeCrossEncoder(), docs).truncated == 0


def test_exact_ties_keep_fused_order(settings: Settings) -> None:
    """AC-1.5: candidates with exactly equal scores keep their fused (input) order."""
    docs = [(30, "a b c d e"), (10, "a"), (20, "a b c"), (40, "z")]
    scores = {"a b c d e": 0.5, "a": 0.5, "a b c": 0.5, "z": 0.9}
    outcome = _rerank(settings, FakeCrossEncoder(scores), docs)
    assert [r.recipe_id for r in outcome.results] == [40, 30, 10, 20]


def test_fixed_batch_order_independent_of_input_order(settings: Settings) -> None:
    """AC-1.5, D-12: pairs reach the model in the same order whatever the input order, so the batch
    composition is the same on every run."""
    docs = _docs(40)
    first, second = FakeCrossEncoder(), FakeCrossEncoder()
    _rerank(settings, first, docs)
    _rerank(settings, second, docs[::3] + docs[1::3] + docs[2::3])
    assert first.pairs == second.pairs


def test_llm_calls_row_ok_and_error(settings: Settings) -> None:
    """AC-1.6: each rerank writes one `llm_calls` row, backend local, cost 0, status ok or error."""
    calls: list[ModelCall] = []
    _rerank(settings, FakeCrossEncoder(), _docs(3), calls=calls)
    with pytest.raises(RerankerError):
        _rerank(settings, FakeCrossEncoder(fail=RuntimeError("boom")), _docs(3), calls=calls)
    assert [c.status for c in calls] == ["ok", "error"]
    for call in calls:
        assert (call.step, call.backend, call.model) == ("rerank", "local", ETTIN)
        assert (call.run_id, call.query_id, call.variant) == ("r1", "q1", "v1")
        assert call.cost_usd == Decimal(0)
        assert call.latency_ms is not None
        assert call.latency_ms >= 0


def test_qwen_instruction_applied_ettin_none(settings: Settings) -> None:
    """AC-1.7: Qwen3 gets the instruction from the prompt file on every call; Ettin gets none."""
    qwen = settings.model_copy(update={"reranker_model_id": QWEN})
    model = FakeCrossEncoder()
    _rerank(qwen, model, _docs(20))
    assert model.prompts
    assert set(model.prompts) == {load_prompt("rerank_instruction").text}

    ettin = FakeCrossEncoder()
    _rerank(settings, ettin, _docs(20))
    assert set(ettin.prompts) == {None}


def test_library_error_becomes_reranker_error_no_device_retry(settings: Settings) -> None:
    """AC-2.4: a library error (CUDA out of memory) becomes `RerankerError`; the model is not
    reloaded on another device."""
    model = FakeCrossEncoder(fail=RuntimeError("CUDA out of memory"))
    with pytest.raises(RerankerError, match="out of memory"):
        _rerank(settings, model, _docs(3))
    assert [kwargs["device"] for _, kwargs in model.factory_calls] == ["cuda"]


def test_concurrent_calls_serialised(settings: Settings) -> None:
    """D-12 (plan check F4): dev runs use several threads and one model, so calls are serialised."""
    model = FakeCrossEncoder()
    model.delay_s = 0.05
    reranker = LocalCrossEncoderReranker(settings, recorder=lambda call: None, factory=model.factory)

    def run() -> None:
        reranker.rerank("curry", _docs(3), 10, run_id="r", query_id="q", variant="v1")

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert model.max_active == 1


def test_check_unavailable_when_not_cached_or_revision_differs(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-2.1: a model that is not in the local cache, or cached at another revision than the pinned
    one, is unavailable; the cached revision (pinned or not) is reported."""
    info = check_local_reranker(settings)
    assert (info.model_id, info.revision, info.device, info.device_name) == (
        ETTIN,
        REVISION,
        "cuda",
        "Fake GPU",
    )
    assert (info.dtype, info.max_length, info.batch_size) == ("float16", 4096, 16)
    assert (info.instruction_version, info.instruction_sha256) == (None, None)

    pinned = settings.model_copy(update={"reranker_revision": REVISION})
    assert check_local_reranker(pinned).revision == REVISION
    with pytest.raises(RerankerUnavailableError, match="other-rev"):
        check_local_reranker(settings.model_copy(update={"reranker_revision": "other-rev"}))

    fake_hub(monkeypatch, None)
    with pytest.raises(RerankerUnavailableError, match="ettin"):
        check_local_reranker(settings)


def test_check_unavailable_when_cuda_missing(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-2.1: device `cuda` without a GPU is unavailable (no fallback); `cpu` stays usable."""
    fake_torch(monkeypatch, cuda=False)
    with pytest.raises(RerankerUnavailableError, match=r"(?i)cuda"):
        check_local_reranker(settings)
    cpu = settings.model_copy(update={"reranker_device": "cpu", "reranker_dtype": "float32"})
    info = check_local_reranker(cpu)
    assert (info.device, info.device_name) == ("cpu", "cpu")


def test_check_never_downloads(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-2.1: the check only reads the cache (the fake hub raises on any download), for a cached and
    an uncached model."""
    check_local_reranker(settings)
    fake_hub(monkeypatch, None)
    with pytest.raises(RerankerUnavailableError):
        check_local_reranker(settings)
