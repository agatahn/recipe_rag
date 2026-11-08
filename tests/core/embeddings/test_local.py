from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pytest

from recipes_rag.config import get_settings
from recipes_rag.core.embeddings import MODELS, PendingRecipe
from recipes_rag.core.embeddings.local import local_encoder, resolve_device
from recipes_rag.errors import EmbeddingError

BGE, QWEN = MODELS["bge"], MODELS["qwen"]


@dataclass
class FakeTokenizer:
    def __call__(self, texts: list[str], **kwargs: object) -> dict[str, list[list[int]]]:
        assert kwargs.get("truncation") is False
        return {"input_ids": [[0] * (len(t.split()) + 2) for t in texts]}  # +2 special tokens


@dataclass
class FakeSentenceTransformer:
    model_id: str
    dimension: int
    max_seq_length: int = 0
    calls: list[tuple[list[str], dict[str, object]]] = field(default_factory=list)
    tokenizer: FakeTokenizer = field(default_factory=FakeTokenizer)

    def encode(self, sentences: Sequence[str], **kwargs: object) -> np.ndarray:
        self.calls.append((list(sentences), kwargs))
        vectors = np.ones((len(sentences), self.dimension), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def factory_for(dimension: int, created: list[FakeSentenceTransformer]):
    def factory(model_id: str, **kwargs: object) -> FakeSentenceTransformer:
        assert kwargs.get("device") == "cpu"
        assert kwargs.get("model_kwargs") == {}
        fake = FakeSentenceTransformer(model_id, dimension)
        created.append(fake)
        return fake

    return factory


RECIPES = (PendingRecipe(1, "Soup\n\nIngredients:\nwater", "a"), PendingRecipe(2, "Tea", "b"))


@pytest.fixture
def settings():
    # tests never depend on the machine having a GPU
    return get_settings(env_file=None).model_copy(update={"local_device": "cpu"})


def test_documents_are_encoded_without_prefix_and_normalised(settings) -> None:
    created: list[FakeSentenceTransformer] = []
    encoder = local_encoder(BGE, settings, factory=factory_for(384, created))
    batch = encoder.encode_documents(RECIPES)
    sentences, kwargs = created[0].calls[0]
    assert sentences == [r.text for r in RECIPES]
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["batch_size"] == settings.bge_batch_size
    assert batch.ids == (1, 2)
    assert batch.text_md5s == ("a", "b")
    assert batch.tokens == (None, None)
    assert batch.failures == ()
    assert all(v.shape == (384,) for v in batch.vectors)


def test_query_gets_the_model_prefix(settings) -> None:
    created: list[FakeSentenceTransformer] = []
    encoder = local_encoder(QWEN, settings, factory=factory_for(1024, created))
    vector = encoder.encode_query("vegan curry without onion")
    assert created[0].calls[0][0] == [QWEN.query_prefix + "vegan curry without onion"]
    assert vector.shape == (1024,)


@pytest.mark.parametrize(
    ("model", "dimension", "max_len", "batch"), [(BGE, 384, 512, 64), (QWEN, 1024, 4096, 16)]
)
def test_sequence_length_and_batch_size(settings, model, dimension: int, max_len: int, batch: int) -> None:
    created: list[FakeSentenceTransformer] = []
    encoder = local_encoder(model, settings, factory=factory_for(dimension, created))
    assert created[0].max_seq_length == max_len
    encoder.encode_documents(RECIPES)
    assert created[0].calls[0][1]["batch_size"] == batch


def test_wrong_dimension_is_an_error(settings) -> None:
    encoder = local_encoder(BGE, settings, factory=factory_for(100, []))
    with pytest.raises(EmbeddingError, match="384"):
        encoder.encode_documents(RECIPES)


def test_count_truncated_uses_the_tokenizer_with_special_tokens(settings) -> None:
    encoder = local_encoder(BGE, settings, factory=factory_for(384, []))
    texts = ["w " * 510, "w " * 511, "w " * 600, "short"]  # 512, 513, 602, 3 tokens
    assert encoder.count_truncated(texts) == 2


def test_missing_extra_names_the_install_command(settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingError, match="uv sync --extra local"):
        local_encoder(BGE, settings)


@pytest.mark.models
def test_real_bge_small(settings) -> None:
    encoder = local_encoder(BGE, settings)
    first = encoder.encode_documents(RECIPES[:1]).vectors[0]
    again = encoder.encode_documents(RECIPES[:1]).vectors[0]
    assert first.shape == (384,)
    assert np.linalg.norm(first) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(first, again, atol=1e-6)
    assert encoder.revision


def test_auto_device_follows_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cuda") == "cuda"


def test_encoder_records_its_device(settings) -> None:
    encoder = local_encoder(BGE, settings, factory=factory_for(384, []))
    assert encoder.device == "cpu"
