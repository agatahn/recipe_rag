"""Failure paths of the local reranker: non-finite scores, pinned revisions, load errors."""

from __future__ import annotations

import sys
from typing import Any

import pytest
from rerank_fakes import FakeCrossEncoder, fake_hub, fake_torch

from recipes_rag.config import Settings, get_settings
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.rerank.local import LocalCrossEncoderReranker, check_local_reranker
from recipes_rag.errors import RerankerError, RerankerUnavailableError

PINNED = "0123abc"


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    fake_hub(monkeypatch, "abc123")
    fake_torch(monkeypatch, cuda=True)
    return get_settings(env_file=None)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_score_is_an_error(settings: Settings, bad: float) -> None:
    calls: list[ModelCall] = []
    model = FakeCrossEncoder({"a": 0.5, "b": bad})
    reranker = LocalCrossEncoderReranker(settings, recorder=calls.append, factory=model.factory)

    with pytest.raises(RerankerError, match="non-finite") as caught:
        reranker.rerank("curry", [(1, "a"), (2, "b")], 10, run_id="r", query_id="q", variant="v1")

    assert "\n" not in str(caught.value)
    assert [call.status for call in calls] == ["error"]


def _hub_with_only(monkeypatch: pytest.MonkeyPatch, cached: str) -> None:
    """A cache holding one revision and no `main` ref, as after `hf download --revision <sha>`."""
    hub = fake_hub(monkeypatch, cached)

    def lookup(repo_id: str, filename: str, revision: str | None = None, **kwargs: Any) -> str | None:
        return f"/cache/models--x/snapshots/{cached}/{filename}" if revision == cached else None

    monkeypatch.setattr(hub, "try_to_load_from_cache", lookup)
    assert sys.modules["huggingface_hub"] is hub


def test_pinned_revision_without_main_ref_is_accepted(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hub_with_only(monkeypatch, PINNED)
    pinned = settings.model_copy(update={"reranker_revision": PINNED})
    assert check_local_reranker(pinned).revision == PINNED

    with pytest.raises(RerankerUnavailableError, match="fedcba"):
        check_local_reranker(settings.model_copy(update={"reranker_revision": "fedcba"}))
    with pytest.raises(RerankerUnavailableError):
        check_local_reranker(settings)  # unpinned still means `main`


def test_factory_os_error_is_one_line_unavailable(settings: Settings) -> None:
    def factory(model_id: str, **kwargs: Any) -> FakeCrossEncoder:
        raise OSError("weights missing\n  second line")

    with pytest.raises(RerankerUnavailableError, match="weights missing second line") as caught:
        LocalCrossEncoderReranker(settings, recorder=lambda call: None, factory=factory)

    assert "\n" not in str(caught.value)
    assert isinstance(caught.value.__cause__, OSError)
