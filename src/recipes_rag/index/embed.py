"""Plan block 3: embed every recipe with one model, resumably, and record the run.

uv run embed-recipes --model qwen --benchmark          # time 1000 recipes, write nothing
uv run embed-recipes --model bge
uv run embed-recipes --model titan --limit 200
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from pgvector.psycopg import register_vector

from recipes_rag.config import Settings, get_settings
from recipes_rag.core.embeddings import MODELS, DocumentEncoder, EmbeddingModel
from recipes_rag.core.embeddings.local import LocalEncoder, local_encoder
from recipes_rag.core.embeddings.titan import PRICE_PER_MILLION_USD, PRICE_SOURCE, cost_usd, titan_encoder
from recipes_rag.db import connect
from recipes_rag.errors import EmbeddingError, RecipesRagError
from recipes_rag.index.job import EmbeddingRun, benchmark, embed_pending
from recipes_rag.index.runs import Coverage, append_run, load_runs, write_summary
from recipes_rag.index.store import PostgresVectorStore, VectorStore

DEFAULT_BENCHMARK = 1000
EXIT_INTERRUPTED = 130

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODELS), help="embedding model")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, help="embed at most N pending recipes, then stop")
    mode.add_argument(
        "--benchmark",
        type=int,
        nargs="?",
        const=DEFAULT_BENCHMARK,
        help=f"time N recipes without writing vectors (default N: {DEFAULT_BENCHMARK})",
    )
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="output root (default: data)")
    return p.parse_args(argv)


def build_encoder(model: EmbeddingModel, settings: Settings) -> DocumentEncoder:
    """Titan checks AWS credentials here, before any row is read."""
    if model.key == "titan":
        return titan_encoder(settings)
    return local_encoder(model, settings)


@contextmanager
def open_store(settings: Settings) -> Iterator[VectorStore]:
    with connect(settings) as conn:
        register_vector(conn)
        yield PostgresVectorStore(conn)


def count_truncated(encoder: DocumentEncoder, texts: Iterable[str]) -> int:
    if not isinstance(encoder, LocalEncoder):
        raise EmbeddingError(f"{encoder.model.key} has no local tokenizer")
    return encoder.count_truncated(texts)


def _with_model_details(run: EmbeddingRun, encoder: DocumentEncoder, store: VectorStore) -> EmbeddingRun:
    if encoder.model.key == "bge" and run.mode != "benchmark":
        total = store.count_total()
        truncated = count_truncated(encoder, store.all_texts())
        return dataclasses.replace(
            run, truncated=truncated, truncated_share=round(truncated / total, 5) if total else 0.0
        )
    if encoder.model.key == "titan" and run.mode != "benchmark":
        tokens = store.sum_titan_tokens()  # whole table, so resumed runs add up (R8)
        return dataclasses.replace(
            run,
            input_tokens=tokens,
            cost_usd=round(cost_usd(tokens), 4),
            price_per_million_usd=PRICE_PER_MILLION_USD,
            price_source=PRICE_SOURCE,
        )
    return run


def run(args: argparse.Namespace) -> EmbeddingRun:
    settings = get_settings()
    model = MODELS[args.model]
    encoder = build_encoder(model, settings)
    with open_store(settings) as store:
        if args.benchmark is not None:
            result = benchmark(store, encoder, n=args.benchmark, chunk_size=settings.embed_chunk_size)
        else:
            result = embed_pending(store, encoder, chunk_size=settings.embed_chunk_size, limit=args.limit)
        result = _with_model_details(result, encoder, store)
        total = store.count_total()
        coverage = {key: Coverage(total - store.count_pending(m), total) for key, m in MODELS.items()}
    append_run(result, args.data_dir)
    summary = write_summary(load_runs(args.data_dir), coverage, args.data_dir)
    log.info(
        "%s %s run: %d embedded, %d failed, %.1f s; summary: %s",
        model.key,
        result.mode,
        result.embedded,
        result.failed,
        result.elapsed_s,
        summary,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # Hugging Face Hub logs every request
    args = parse_args(argv)
    try:
        run(args)
    except KeyboardInterrupt:
        log.warning("Interrupted; finished chunks are stored, run the same command to resume")
        return EXIT_INTERRUPTED
    except RecipesRagError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
