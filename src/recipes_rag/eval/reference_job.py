"""`recipes-eval reference build`: build the pools of every query (FR-026..FR-030, research R6).

Query vectors come from the same encoders as the system, with each model's registry query prefix.
The command refuses unless every recipe has a vector in all three embedding columns.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from dataclasses import dataclass

from pgvector.psycopg import register_vector

from recipes_rag.config import Settings
from recipes_rag.core.embeddings import MODELS
from recipes_rag.db import apply_schema, connect
from recipes_rag.dictionary import load_dictionary
from recipes_rag.eval.reference import POOL_DEPTH, VECTOR_CHANNELS, QueryEncoder, build_reference
from recipes_rag.eval.store import read_queries

log = logging.getLogger(__name__)


def _titan(settings: Settings) -> QueryEncoder:
    from recipes_rag.core.embeddings.titan import titan_encoder

    return titan_encoder(settings)


def _local(key: str) -> Callable[[Settings], QueryEncoder]:
    def build(settings: Settings) -> QueryEncoder:
        from recipes_rag.core.embeddings.local import local_encoder

        return local_encoder(MODELS[key], settings)

    return build


@dataclass(frozen=True)
class EncoderFactories:
    """How the query encoders are built; replaced by fakes in tests."""

    titan: Callable[[Settings], QueryEncoder]
    bge: Callable[[Settings], QueryEncoder]
    qwen: Callable[[Settings], QueryEncoder]

    def build(self, settings: Settings) -> dict[str, QueryEncoder]:
        return {key: getattr(self, key)(settings) for key in VECTOR_CHANNELS}


ENCODERS = EncoderFactories(titan=_titan, bge=_local("bge"), qwen=_local("qwen"))


def run_build(args: argparse.Namespace, settings: Settings) -> bool:
    dictionary = load_dictionary()
    with connect(settings) as conn:
        register_vector(conn)
        apply_schema(conn)
        queries = read_queries(conn)
        if not queries:
            log.info("eval.queries is empty: import the approved query sheets first")
            return True
        summary = build_reference(conn, queries, ENCODERS.build(settings), dictionary, depth=args.depth)
        conn.commit()
    log.info(
        "reference lists built for %s queries (depth %s): %s rows",
        summary.queries,
        args.depth,
        summary.rows,
    )
    return True


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    reference = subparsers.add_parser("reference", help="build the reference lists")
    actions = reference.add_subparsers(dest="reference_command", required=True, metavar="ACTION")
    build = actions.add_parser(
        "build", help="build pool_unfiltered, rejected and empty_check for every query"
    )
    build.add_argument("--depth", type=int, default=POOL_DEPTH, help="top-k of each channel (default 100)")
    build.set_defaults(run=run_build)
