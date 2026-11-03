from __future__ import annotations

import dataclasses

import pytest

from recipes_rag.core.embeddings import MODELS, EmbeddingModel


def test_registry_keys() -> None:
    assert set(MODELS) == {"titan", "bge", "qwen"}
    assert all(model.key == key for key, model in MODELS.items())


@pytest.mark.parametrize(
    ("key", "model_id", "column", "dimension", "max_tokens"),
    [
        ("titan", "amazon.titan-embed-text-v2:0", "emb_titan", 1024, 8192),
        ("bge", "BAAI/bge-small-en-v1.5", "emb_bge", 384, 512),
        ("qwen", "Qwen/Qwen3-Embedding-0.6B", "emb_qwen", 1024, 32768),
    ],
)
def test_model_specs(key: str, model_id: str, column: str, dimension: int, max_tokens: int) -> None:
    model = MODELS[key]
    assert model.model_id == model_id
    assert model.column == column
    assert model.dimension == dimension
    assert model.max_input_tokens == max_tokens


def test_documents_have_no_prefix() -> None:
    assert all(model.document_prefix == "" for model in MODELS.values())


def test_query_prefixes() -> None:
    assert MODELS["bge"].query_prefix == "Represent this sentence for searching relevant passages: "
    assert MODELS["qwen"].query_prefix == (
        "Instruct: Given a recipe search request, retrieve recipes that satisfy it\nQuery: "
    )
    assert MODELS["titan"].query_prefix == ""


def test_model_is_frozen() -> None:
    model: EmbeddingModel = MODELS["bge"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        model.dimension = 1  # type: ignore[misc]


def test_registry_is_read_only() -> None:
    with pytest.raises(TypeError):
        MODELS["other"] = MODELS["bge"]  # type: ignore[index]
