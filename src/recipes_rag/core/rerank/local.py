"""The local cross-encoder reranker backend and its offline pre-flight check.

torch and sentence-transformers are an optional extra (`uv sync --extra local`) and are imported
only inside functions, so this module imports without them.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Any, Literal, Protocol

from recipes_rag.config import Settings
from recipes_rag.core.embeddings.local import cached_revision
from recipes_rag.core.llm_calls import CallRecorder, ModelCall
from recipes_rag.core.prompts import load_prompt
from recipes_rag.core.rerank.base import INSTRUCTION_MODELS, RerankerInfo, RerankOutcome, RerankResult
from recipes_rag.errors import RerankerError, RerankerUnavailableError

log = logging.getLogger(__name__)


class CrossEncoderModel(Protocol):
    @property
    def tokenizer(self) -> Any: ...

    def predict(self, inputs: Any, **kwargs: Any) -> Any: ...


CrossEncoderFactory = Callable[..., CrossEncoderModel]


def _default_factory() -> CrossEncoderFactory:
    from sentence_transformers import CrossEncoder

    return CrossEncoder  # pyright: ignore[reportReturnType]


def _load_model(settings: Settings, factory: CrossEncoderFactory | None) -> CrossEncoderModel:
    """Load from the local cache on the configured device; never downloads or switches device."""
    model_id = settings.reranker_model_id
    log.info("Loading reranker %s on %s", model_id, settings.reranker_device)
    try:
        build = factory or _default_factory()
        return build(
            model_id,
            revision=settings.reranker_revision or cached_revision(model_id),
            device=settings.reranker_device,
            local_files_only=True,
            max_length=settings.reranker_max_length,
            model_kwargs={"dtype": settings.reranker_dtype},
        )
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        detail = " ".join(str(exc).split())  # library messages span lines; the CLI prints one
        raise RerankerUnavailableError(
            f"cannot load reranker {model_id}: {detail}", reason="load_failed"
        ) from exc


def _device_name(device: str) -> str:
    """The GPU name for `cuda`, "cpu" for `cpu`; an unusable device is refused, never replaced."""
    try:
        import torch
    except (ImportError, OSError) as exc:  # OSError: a broken native library
        raise RerankerUnavailableError(
            "the local reranker needs the optional dependencies: uv sync --extra local",
            reason="not_installed",
        ) from exc
    if device != "cuda":
        return device
    if not torch.cuda.is_available():
        raise RerankerUnavailableError(
            "reranker device is cuda, but torch sees no cuda GPU", reason="no_device"
        )
    return torch.cuda.get_device_name(0)


def check_local_reranker(settings: Settings) -> RerankerInfo:
    """Check offline that the configured model, revision and device are usable; never downloads."""
    model_id = settings.reranker_model_id
    device_name = _device_name(settings.reranker_device)
    pinned = settings.reranker_revision
    # a pinned revision is looked up by itself: `hf download --revision <sha>` writes no `main` ref
    revision = cached_revision(model_id, pinned)
    if revision is None:
        wanted = model_id if pinned is None else f"{model_id} at pinned revision {pinned}"
        raise RerankerUnavailableError(
            f"reranker {wanted} is not in the local Hugging Face cache", reason="not_cached"
        )
    if pinned is not None and pinned != revision:
        raise RerankerUnavailableError(
            f"reranker {model_id} is pinned to revision {pinned}, but the cached revision is {revision}",
            reason="revision_mismatch",
        )
    prompt = load_prompt("rerank_instruction") if model_id in INSTRUCTION_MODELS else None
    return RerankerInfo(
        model_id=model_id,
        revision=revision,
        device=settings.reranker_device,
        device_name=device_name,
        dtype=settings.reranker_dtype,
        max_length=settings.reranker_max_length,
        batch_size=settings.reranker_batch_size,
        instruction_version=None if prompt is None else prompt.version,
        instruction_sha256=None if prompt is None else prompt.sha256,
    )


class LocalCrossEncoderReranker:
    """A cross-encoder on the local GPU (or CPU) behind the `Reranker` protocol.

    The model is loaded once, here. One lock per instance serialises model and tokenizer use: runs
    call from several threads and share the GPU memory.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        recorder: CallRecorder,
        factory: CrossEncoderFactory | None = None,
    ) -> None:
        self._model_id = settings.reranker_model_id
        self._max_length = settings.reranker_max_length
        self._batch_size = settings.reranker_batch_size
        self._recorder = recorder
        self._prompt_kwargs: dict[str, str] = (
            {"prompt": load_prompt("rerank_instruction").text} if self._model_id in INSTRUCTION_MODELS else {}
        )
        self._lock = threading.Lock()
        self._model = _load_model(settings, factory)

    def rerank(
        self,
        query: str,
        docs: Sequence[tuple[int, str]],
        top_n: int,
        *,
        run_id: str,
        query_id: str,
        variant: str,
    ) -> RerankOutcome:
        """Score every doc; best first, exact ties in input (fused) order, at most `top_n`."""
        if not docs:
            return RerankOutcome(results=(), truncated=0)

        def record(status: Literal["ok", "error"], started: float) -> None:
            latency_ms = round((time.perf_counter() - started) * 1000)
            self._recorder(self._call(run_id, query_id, variant, latency_ms, status))

        with self._lock:
            started = time.perf_counter()
            try:
                scores, truncated = self._score(query, docs)
            except (RuntimeError, ValueError, OSError) as exc:  # RuntimeError includes CUDA OOM
                record("error", started)
                raise RerankerError(f"reranking with {self._model_id} failed: {exc}") from exc
        non_finite = sum(not math.isfinite(score) for score in scores.values())
        if non_finite:
            record("error", started)
            raise RerankerError(f"reranking with {self._model_id} returned {non_finite} non-finite scores")
        record("ok", started)
        # sorted() is stable, so equal scores keep the input order
        ranked = sorted((RerankResult(i, scores[i]) for i, _ in docs), key=lambda r: -r.score)
        return RerankOutcome(results=tuple(ranked[:top_n]), truncated=truncated)

    def _score(self, query: str, docs: Sequence[tuple[int, str]]) -> tuple[dict[int, float], int]:
        """Scores by recipe id, and how many docs exceed the max length."""
        encoded = self._model.tokenizer([text for _, text in docs], add_special_tokens=True, truncation=False)
        lengths = [len(tokens) for tokens in encoded["input_ids"]]
        # `CrossEncoder.predict` (sentence-transformers 6.2) re-sorts the pairs by character length
        # itself; batch composition is deterministic because the list passed in has a fixed order
        # (token length, then id), whatever order the docs arrived in (D-12)
        ordered = sorted(zip(lengths, docs, strict=True), key=lambda item: (item[0], item[1][0]))
        raw = self._model.predict(
            [(query, text) for _, (_, text) in ordered],
            batch_size=self._batch_size,
            show_progress_bar=False,
            **self._prompt_kwargs,
        )
        scores = {i: float(score) for (_, (i, _)), score in zip(ordered, raw, strict=True)}
        return scores, sum(length > self._max_length for length in lengths)

    def _call(
        self, run_id: str, query_id: str, variant: str, latency_ms: int, status: Literal["ok", "error"]
    ) -> ModelCall:
        return ModelCall(
            run_id=run_id,
            query_id=query_id,
            variant=variant,
            step="rerank",
            model=self._model_id,
            backend="local",
            tokens_in=None,
            tokens_out=None,
            latency_ms=latency_ms,
            cost_usd=Decimal(0),
            cost_equivalent_usd=None,
            status=status,
        )
