"""Wiring: the real dependencies of `core.pipeline.run_query`, built for the variants that will run.

Encoders are created on first use, so a Titan-only V0 run never loads torch and a local run never
needs AWS credentials for embeddings. The local reranker is loaded up front, and only when a spec
reranks. The database pool and the call recorder share one pool.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

from recipes_rag.config import Settings
from recipes_rag.core.answer import BedrockAnswerer
from recipes_rag.core.embeddings.local import local_encoder
from recipes_rag.core.embeddings.models import MODELS, TITAN
from recipes_rag.core.embeddings.titan import titan_encoder
from recipes_rag.core.llm_calls import CallRecorder, ModelCall, record_call
from recipes_rag.core.parser import BedrockQueryParser
from recipes_rag.core.pipeline import PipelineDeps, QueryEncoder
from recipes_rag.core.rerank import LocalCrossEncoderReranker, Reranker, check_local_reranker
from recipes_rag.core.search import PostgresSearch
from recipes_rag.core.topics import load_topics
from recipes_rag.db import connect_pool
from recipes_rag.dictionary import load_dictionary
from recipes_rag.errors import RerankerUnavailableError
from recipes_rag.variants.registry import VariantSpec

if TYPE_CHECKING:
    from psycopg import Connection
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)


class LazyEncoders(Mapping[str, QueryEncoder]):
    """Encoders by model key, built on first access."""

    def __init__(self, settings: Settings, keys: Sequence[str]) -> None:
        self._settings = settings
        self._keys = tuple(dict.fromkeys(keys))
        self._built: dict[str, QueryEncoder] = {}

    def __getitem__(self, key: str) -> QueryEncoder:
        if key not in self._keys:
            raise KeyError(key)
        if key not in self._built:
            model = MODELS[key]
            self._built[key] = (
                titan_encoder(self._settings) if model is TITAN else local_encoder(model, self._settings)
            )
        return self._built[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)


class PoolRecorder:
    """Writes each model call to `llm_calls` in its own short transaction."""

    def __init__(self, pool: ConnectionPool[Connection]) -> None:
        self._pool = pool

    def __call__(self, call: ModelCall) -> None:
        with self._pool.connection() as conn:
            record_call(conn, call)


def _build_reranker(settings: Settings, recorder: CallRecorder) -> Reranker | None:
    """The local reranker, or None (with a warning) when its offline check fails.

    A model that passes the check but fails to load raises `RerankerUnavailableError`.
    """
    try:
        check_local_reranker(settings)
    except RerankerUnavailableError as exc:
        log.warning("reranked variants will be refused: %s", exc)
        return None
    return LocalCrossEncoderReranker(settings, recorder=recorder)


def build_deps(settings: Settings, specs: Sequence[VariantSpec]) -> PipelineDeps:
    """Dependencies for the given variants; the V1 pieces are built only when a spec needs them.

    Without a usable reranker `run_query` raises `RerankerUnavailableError` for a reranked variant:
    it is refused rather than run unreranked.
    """
    pool = connect_pool(settings, max_size=max(4, settings.dev_concurrency))
    recorder = PoolRecorder(pool)
    try:
        reranker = _build_reranker(settings, recorder) if any(spec.rerank for spec in specs) else None
    except BaseException:  # whatever stops the load, the pool's threads must not outlive it
        pool.close()
        raise
    v1 = any(spec.family == "v1" for spec in specs)
    topics = load_topics() if v1 else ()
    return PipelineDeps(
        search=PostgresSearch(pool),
        encoders=LazyEncoders(settings, [spec.embedding.key for spec in specs]),
        answerer=BedrockAnswerer(settings, recorder=recorder),
        recorder=recorder,
        settings=settings,
        closers=(pool.close,),
        dictionary=load_dictionary() if v1 else None,
        parser=BedrockQueryParser(settings, topics, recorder=recorder)
        if any(spec.parse for spec in specs)
        else None,
        reranker=reranker,
        topics={t.name: t for t in topics} if v1 else None,
    )
