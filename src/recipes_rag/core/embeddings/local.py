"""bge-small and Qwen3 on the local GPU (or CPU) through sentence-transformers (R9).

The library is an optional extra (`uv sync --extra local`) and is imported only when an encoder is
built, so tests, the loader and the Titan job never need torch.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from recipes_rag.config import Settings
from recipes_rag.core.embeddings.models import EmbeddingModel, EncodedBatch, PendingRecipe
from recipes_rag.errors import EmbeddingError

# Qwen3 runs in fp16 on a GPU (half the memory, about twice the speed); bge stays fp32
HALF_PRECISION_ON_GPU = frozenset({"qwen"})
# bge's real limit; Qwen3 accepts 32k but our longest recipe is ~2.7k tokens, so cap memory use
MAX_SEQ_LENGTH = {"bge": 512, "qwen": 4096}
TOKENIZE_BATCH = 1000

log = logging.getLogger(__name__)


class SentenceModel(Protocol):
    max_seq_length: int

    @property
    def tokenizer(self) -> Any: ...

    def encode(self, sentences: Sequence[str], **kwargs: Any) -> Any: ...


ModelFactory = Callable[..., SentenceModel]


def _default_factory() -> ModelFactory:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "local embedding models need the optional dependencies: uv sync --extra local"
        ) from exc
    return SentenceTransformer  # pyright: ignore[reportReturnType]


def cached_revision(model_id: str, revision: str | None = None) -> str | None:
    """The snapshot hash cached for `revision` (None: `main`), read from the local cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    path = try_to_load_from_cache(model_id, "config.json", revision=revision)
    return Path(path).parent.name if isinstance(path, str) else None


@dataclass(frozen=True)
class LocalEncoder:
    model: EmbeddingModel
    sentence_model: SentenceModel
    batch_size: int
    revision: str | None
    device: str

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(
            self.sentence_model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if vectors.ndim != 2 or vectors.shape[1] != self.model.dimension:
            raise EmbeddingError(
                f"{self.model.model_id} returned vectors of shape {vectors.shape}, "
                f"expected {self.model.dimension} values each"
            )
        return vectors

    def encode_documents(self, recipes: Sequence[PendingRecipe]) -> EncodedBatch:
        vectors = self._encode([self.model.document_prefix + r.text for r in recipes])
        return EncodedBatch(
            ids=tuple(r.id for r in recipes),
            vectors=tuple(vectors),
            tokens=tuple(None for _ in recipes),
            failures=(),
            text_md5s=tuple(r.text_md5 for r in recipes),
        )

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode([self.model.query_prefix + query])[0]

    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        """Same shape as the Titan encoder's; a local model reports no billed tokens."""
        return self.encode_query(query), None

    def count_truncated(self, texts: Iterable[str]) -> int:
        """Texts longer than the model's input limit, counted with its tokenizer (FR-019)."""
        batch: list[str] = []
        over = 0
        for text in texts:
            batch.append(text)
            if len(batch) == TOKENIZE_BATCH:
                over += self._over_limit(batch)
                batch = []
        return over + (self._over_limit(batch) if batch else 0)

    def _over_limit(self, texts: list[str]) -> int:
        ids = self.sentence_model.tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]
        return sum(len(tokens) > self.model.max_input_tokens for tokens in ids)


def resolve_device(setting: str) -> str:
    """`auto` means the GPU when torch sees one, else the CPU."""
    if setting != "auto":
        return setting
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _model_kwargs(model: EmbeddingModel, device: str) -> dict[str, object]:
    if device == "cuda" and model.key in HALF_PRECISION_ON_GPU:
        import torch

        return {"torch_dtype": torch.float16}
    return {}


def local_encoder(
    model: EmbeddingModel, settings: Settings, factory: ModelFactory | None = None
) -> LocalEncoder:
    if model.key not in MAX_SEQ_LENGTH:
        raise EmbeddingError(f"{model.key} is not a local model")
    build = factory or _default_factory()
    device = resolve_device(settings.local_device)
    log.info("Loading %s on %s", model.model_id, device)
    try:
        sentence_model = build(model.model_id, device=device, model_kwargs=_model_kwargs(model, device))
    except OSError as exc:  # download or cache failure
        raise EmbeddingError(f"cannot load {model.model_id}: {exc}") from exc
    sentence_model.max_seq_length = MAX_SEQ_LENGTH[model.key]
    batch_size = settings.bge_batch_size if model.key == "bge" else settings.qwen_batch_size
    revision = cached_revision(model.model_id) if factory is None else None
    return LocalEncoder(model, sentence_model, batch_size, revision, device)
