"""CPU (fp32) against GPU (fp16) on the real model, synthetic documents (005-local-reranker)."""

from __future__ import annotations

import pytest
from recipes_rag.eval.runs.rerank_compare import compare_rankings

from recipes_rag.config import get_settings
from recipes_rag.core.embeddings.local import cached_revision
from recipes_rag.core.rerank.local import LocalCrossEncoderReranker

pytestmark = pytest.mark.models

DISHES = (
    "tomato soup", "chocolate cake", "green salad", "beef stew", "banana bread", "fish tacos",
    "mushroom risotto", "lemon tart", "pancakes", "chicken curry", "apple pie", "potato gratin",
    "lentil dal", "pesto pasta",
)  # fmt: skip
DOCS = [
    (i, f"{d.title()}\n\nIngredients:\n- {d}\n\nDirections:\nCook the {d}.") for i, d in enumerate(DISHES)
]


def test_cpu_matches_cuda_synthetic() -> None:
    """AC-1.8 (D-16): `cpu` with fp32 returns the same set of 10 as `cuda` with fp16."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    gpu = get_settings(env_file=None)
    if cached_revision(gpu.reranker_model_id) is None:
        pytest.skip(f"{gpu.reranker_model_id} is not in the local cache")
    cpu = gpu.model_copy(update={"reranker_device": "cpu", "reranker_dtype": "float32"})

    def run(settings):
        reranker = LocalCrossEncoderReranker(settings, recorder=lambda call: None)
        return reranker.rerank("tomato soup", DOCS, 10, run_id="smoke", query_id="q", variant="v1").results

    found = compare_rankings(run(gpu), run(cpu))
    assert found.same_set, (found.only_reference, found.only_other)
