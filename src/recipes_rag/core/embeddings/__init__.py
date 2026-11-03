"""Embedding models, prefixes and encoders shared by the index jobs, the variants and the MCP server."""

from recipes_rag.core.embeddings.local import LocalEncoder, local_encoder
from recipes_rag.core.embeddings.models import (
    MODELS,
    DocumentEncoder,
    EmbeddingFailure,
    EmbeddingModel,
    EncodedBatch,
    PendingRecipe,
    QueryEncoder,
)
from recipes_rag.core.embeddings.text import build_text

__all__ = [
    "MODELS",
    "DocumentEncoder",
    "EmbeddingFailure",
    "EmbeddingModel",
    "EncodedBatch",
    "LocalEncoder",
    "PendingRecipe",
    "QueryEncoder",
    "build_text",
    "local_encoder",
]
