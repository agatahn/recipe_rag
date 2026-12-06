"""How `build_deps` wires the local reranker and releases the pool (offline, no torch)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from recipes_rag.config import Settings, get_settings
from recipes_rag.errors import RerankerUnavailableError
from recipes_rag.variants import deps
from recipes_rag.variants.registry import VARIANTS


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    return get_settings(env_file=None)


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    fake = MagicMock()
    monkeypatch.setattr(deps, "connect_pool", lambda settings, **kwargs: fake)
    for name in ("BedrockAnswerer", "BedrockQueryParser", "load_dictionary"):
        monkeypatch.setattr(deps, name, MagicMock())
    monkeypatch.setattr(deps, "load_topics", lambda: ())
    return fake


@pytest.fixture
def reranker_class(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    fake = MagicMock()
    monkeypatch.setattr(deps, "LocalCrossEncoderReranker", fake)
    monkeypatch.setattr(deps, "check_local_reranker", MagicMock())
    return fake


def test_failed_check_leaves_no_reranker(
    settings: Settings, pool: MagicMock, reranker_class: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = MagicMock(side_effect=RerankerUnavailableError("not cached"))
    monkeypatch.setattr(deps, "check_local_reranker", check)

    built = deps.build_deps(settings, [VARIANTS["v1"]])

    assert built.reranker is None
    reranker_class.assert_not_called()
    pool.close.assert_not_called()


def test_no_reranker_built_when_no_spec_reranks(
    settings: Settings, pool: MagicMock, reranker_class: MagicMock
) -> None:
    built = deps.build_deps(settings, [VARIANTS["v0_titan"], VARIANTS["v1_no_rerank"]])

    assert built.reranker is None
    reranker_class.assert_not_called()


@pytest.mark.parametrize("error", [RerankerUnavailableError("no"), MemoryError(), KeyboardInterrupt()])
def test_pool_closed_when_loading_fails(
    settings: Settings, pool: MagicMock, reranker_class: MagicMock, error: BaseException
) -> None:
    reranker_class.side_effect = error

    with pytest.raises(type(error)):
        deps.build_deps(settings, [VARIANTS["v1"]])

    pool.close.assert_called_once_with()
