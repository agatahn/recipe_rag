"""The resumable embedding loop, shared by every model.

Each chunk is read, encoded and committed before the next is read, so an interrupted run loses at
most one chunk (FR-012). Rows are fetched with keyset pagination on `id`, so a recipe that failed
permanently is not fetched again in the same run.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from recipes_rag.core.embeddings import DocumentEncoder, EmbeddingFailure
from recipes_rag.errors import EmbeddingError
from recipes_rag.index.store import VectorStore

MAX_LISTED_FAILURES = 20
WARMUP_RECIPES = 8

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmbeddingRun:
    """One job invocation (data-model.md); model-specific fields are filled by the entry point."""

    run_id: str
    model_key: str
    model_id: str
    model_revision: str | None
    mode: str  # full | limit | benchmark
    started_at: str
    elapsed_s: float
    embedded: int
    failed: int
    skipped_stale: int
    failures: tuple[EmbeddingFailure, ...]
    recipes_per_s: float
    projected_full_s: float | None
    input_tokens: int | None = None
    cost_usd: float | None = None
    price_per_million_usd: float | None = None
    price_source: str | None = None
    truncated: int | None = None
    truncated_share: float | None = None
    device: str | None = None


def _start(encoder: DocumentEncoder) -> tuple[str, str]:
    now = datetime.now(UTC)
    return f"{now:%Y%m%dT%H%M%SZ}-{encoder.model.key}", now.isoformat(timespec="seconds")


def embed_pending(
    store: VectorStore, encoder: DocumentEncoder, *, chunk_size: int, limit: int | None = None
) -> EmbeddingRun:
    """Embed recipes lacking a vector for `encoder.model`, at most `limit` of them."""
    model = encoder.model
    run_id, started_at = _start(encoder)
    pending_total = store.count_pending(model)
    target = pending_total if limit is None else min(limit, pending_total)
    embedded = failed = stale = attempted = 0
    failures: list[EmbeddingFailure] = []
    after_id: int | None = None
    started = time.perf_counter()

    while attempted < target:
        chunk = store.fetch_pending(model, min(chunk_size, target - attempted), after_id)
        if not chunk:
            break
        after_id = chunk[-1].id
        attempted += len(chunk)
        batch = encoder.encode_documents(chunk)
        if not batch.ids and batch.failures:
            raise EmbeddingError(
                f"every recipe in a chunk failed for {model.key}; first: {batch.failures[0].reason}"
            )
        written = store.write_vectors(model, batch)
        embedded += written
        stale += len(batch.ids) - written
        failed += len(batch.failures)
        failures.extend(batch.failures[: max(0, MAX_LISTED_FAILURES - len(failures))])
        for failure in batch.failures:
            log.warning("%s: recipe %d failed: %s", model.key, failure.recipe_id, failure.reason)
        elapsed = time.perf_counter() - started
        log.info(
            "%s: %d/%d done, %.1f recipes/s", model.key, attempted, target, attempted / max(elapsed, 1e-9)
        )

    elapsed = time.perf_counter() - started
    return EmbeddingRun(
        run_id=run_id,
        model_key=model.key,
        model_id=model.model_id,
        model_revision=encoder.revision,
        device=encoder.device,
        mode="full" if limit is None else "limit",
        started_at=started_at,
        elapsed_s=round(elapsed, 3),
        embedded=embedded,
        failed=failed,
        skipped_stale=stale,
        failures=tuple(failures),
        recipes_per_s=round(attempted / elapsed, 3) if elapsed > 0 else 0.0,
        projected_full_s=None,
    )


def benchmark(store: VectorStore, encoder: DocumentEncoder, *, n: int, chunk_size: int) -> EmbeddingRun:
    """Time `n` sample recipes without writing; project the time for the whole table (FR-013)."""
    model = encoder.model
    run_id, started_at = _start(encoder)
    sample = store.fetch_sample(n)
    if not sample:
        raise EmbeddingError("benchmark needs a loaded table; run load-index first")
    encoder.encode_documents(sample[:WARMUP_RECIPES])  # model load and first-call overhead

    started = time.perf_counter()
    for start in range(0, len(sample), chunk_size):
        encoder.encode_documents(sample[start : start + chunk_size])
    elapsed = max(time.perf_counter() - started, 1e-9)

    per_recipe = elapsed / len(sample)
    run = EmbeddingRun(
        run_id=run_id,
        model_key=model.key,
        model_id=model.model_id,
        model_revision=encoder.revision,
        device=encoder.device,
        mode="benchmark",
        started_at=started_at,
        elapsed_s=elapsed,
        embedded=len(sample),
        failed=0,
        skipped_stale=0,
        failures=(),
        recipes_per_s=len(sample) / elapsed,
        projected_full_s=per_recipe * store.count_total(),
    )
    log.info(
        "%s benchmark: %d recipes in %.1f s (%.2f recipes/s), projected full run %.0f s",
        model.key,
        len(sample),
        elapsed,
        run.recipes_per_s,
        run.projected_full_s,
    )
    return run
