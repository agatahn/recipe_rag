"""Plan block 3: load the tagged 50k sample into the local recipe index.

uv run load-index
uv run load-index --sample data/sample/recipes_50k_seed42.parquet --tags data/tags/my_tags.parquet
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from recipes_rag.config import get_settings
from recipes_rag.db import apply_schema, connect
from recipes_rag.errors import RecipesRagError
from recipes_rag.index.loader import load_index

DEFAULT_SAMPLE = Path("data/sample/recipes_50k_seed42.parquet")
DEFAULT_TAGS = Path("data/tags/recipes_50k_seed42_tags.parquet")

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--sample", type=Path, default=DEFAULT_SAMPLE, help=f"sample parquet (default: {DEFAULT_SAMPLE})"
    )
    p.add_argument("--tags", type=Path, default=DEFAULT_TAGS, help=f"tags parquet (default: {DEFAULT_TAGS})")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    started = time.perf_counter()
    with connect(settings) as conn:
        apply_schema(conn)
        result = load_index(conn, args.sample, args.tags)
    log.info(
        "Loaded recipes: inserted=%d updated=%d unchanged=%d total=%d in %.1f s",
        result.inserted,
        result.updated,
        result.unchanged,
        result.total,
        time.perf_counter() - started,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    try:
        run(parse_args(argv))
    except RecipesRagError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
