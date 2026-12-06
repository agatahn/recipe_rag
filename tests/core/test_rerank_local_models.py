"""Real local reranker models (005-local-reranker): run with `uv run pytest -m models`.

Synthetic documents only: no RecipeNLG text in the repository.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from recipes_rag.config import Settings, get_settings
from recipes_rag.core import prompts
from recipes_rag.core.embeddings.local import cached_revision
from recipes_rag.core.rerank.local import LocalCrossEncoderReranker

pytestmark = pytest.mark.models

ETTIN = "cross-encoder/ettin-reranker-150m-v1"
QWEN = "Qwen/Qwen3-Reranker-0.6B"
DOCS = [
    (1, "Tomato soup\n\nIngredients:\n- tomatoes\n- water\n\nDirections:\nSimmer and blend."),
    (2, "Chocolate cake\n\nIngredients:\n- flour\n- cocoa\n- sugar\n\nDirections:\nBake for 30 minutes."),
    (3, "Green salad\n\nIngredients:\n- lettuce\n\nDirections:\nToss."),
]


def _settings(model_id: str, **changes: object) -> Settings:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    if cached_revision(model_id) is None:
        pytest.skip(f"{model_id} is not in the local cache")
    return get_settings(env_file=None).model_copy(update={"reranker_model_id": model_id, **changes})


def _rerank(settings: Settings, query: str):
    reranker = LocalCrossEncoderReranker(settings, recorder=lambda call: None)
    return reranker.rerank(query, DOCS, 10, run_id="smoke", query_id="q", variant="v1")


@pytest.mark.parametrize("model_id", [ETTIN, QWEN])
def test_smoke_rerank_synthetic_docs(model_id: str) -> None:
    """AC-1.1: the real model puts the relevant document first, scores in descending order."""
    outcome = _rerank(_settings(model_id), "chocolate birthday cake")
    assert next(r.recipe_id for r in outcome.results) == 2
    scores = [r.score for r in outcome.results]
    assert scores == sorted(scores, reverse=True)
    assert outcome.truncated == 0


def test_smoke_truncation_with_tiny_max_length() -> None:
    """AC-1.4: with a max length below one document's length the count is 1."""
    long_doc = (4, "Stew. " * 200)
    settings = _settings(ETTIN, reranker_max_length=64)
    reranker = LocalCrossEncoderReranker(settings, recorder=lambda call: None)
    outcome = reranker.rerank("stew", [*DOCS, long_doc], 10, run_id="smoke", query_id="q", variant="v1")
    assert outcome.truncated == 1


def test_smoke_qwen_instruction_changes_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-1.7: on the real Qwen3 model the instruction file's text changes the scores, so it is applied."""
    settings = _settings(QWEN)
    ours = [r.score for r in _rerank(settings, "tomato soup").results]
    other = tmp_path / "rerank_instruction.md"
    other.write_text(
        "---\nversion: 99\n---\nJudge whether the document is about car engine repair.\n", encoding="utf-8"
    )
    monkeypatch.setattr(prompts, "PROMPT_DIR", tmp_path)
    changed = [r.score for r in _rerank(settings, "tomato soup").results]
    assert ours != changed
