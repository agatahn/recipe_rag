"""Plan block 2: tag every recipe of the sample from its ingredient lines and report dictionary coverage.

uv run tag-recipes
uv run tag-recipes --sample data/sample/recipes_50k_seed42.parquet --dictionary my_dictionary.toml
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from recipes_rag.dictionary.loader import load_dictionary
from recipes_rag.dictionary.matcher import match_line
from recipes_rag.dictionary.model import Dictionary, LineResult, RecipeTags
from recipes_rag.dictionary.reports import build_coverage_report, write_coverage_report
from recipes_rag.dictionary.sample_io import read_sample_columns
from recipes_rag.dictionary.tagging import tag_lines
from recipes_rag.errors import RecipesRagError

DEFAULT_SAMPLE = Path("data/sample/recipes_50k_seed42.parquet")
SAMPLE_COLUMNS = ("id", "ingredients")

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--sample", type=Path, default=DEFAULT_SAMPLE, help=f"sample parquet (default: {DEFAULT_SAMPLE})"
    )
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="output root (default: data)")
    p.add_argument("--dictionary", type=Path, help="alternative dictionary TOML (default: the packaged one)")
    return p.parse_args(argv)


def _analyse(
    frame: pd.DataFrame, dictionary: Dictionary, collected: list[RecipeTags]
) -> Iterator[tuple[RecipeTags, list[LineResult]]]:
    """Match every line once; tags are collected on the side while the report consumes the stream."""
    for recipe_id, lines in zip(frame["id"].tolist(), frame["ingredients"].tolist(), strict=True):
        results = [match_line(str(line), dictionary) for line in lines]
        tags = tag_lines(int(recipe_id), results, dictionary)
        collected.append(tags)
        yield tags, results


def _tags_frame(tags: list[RecipeTags]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": pd.Series([t.recipe_id for t in tags], dtype="int64"),
            "ingredient_terms": [sorted(t.ingredient_terms) for t in tags],
            "all_terms": [sorted(t.all_terms) for t in tags],
            "diets": [sorted(str(d) for d in t.diets) for t in tags],
        }
    )


def run(args: argparse.Namespace) -> Path:
    dictionary = load_dictionary(args.dictionary)
    frame = read_sample_columns(args.sample, SAMPLE_COLUMNS)
    started = time.perf_counter()
    collected: list[RecipeTags] = []
    report = build_coverage_report(_analyse(frame, dictionary, collected))
    log.info("Tagged %d recipes in %.1f s", len(collected), time.perf_counter() - started)

    tags_dir = args.data_dir / "tags"
    tags_dir.mkdir(parents=True, exist_ok=True)
    tags_path = tags_dir / f"{args.sample.stem}_tags.parquet"
    _tags_frame(collected).to_parquet(tags_path, index=False)
    log.info("Tags: %s", tags_path)

    report_path = write_coverage_report(report, args.data_dir / "stats")
    log.info("Recognised %.1f%% of non-header lines", report.recognised_share * 100)
    log.info("Recipes per diet: %s", report.diet_counts)
    log.info("Coverage report: %s", report_path)
    return report_path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    load_dotenv()
    try:
        run(parse_args(argv))
    except RecipesRagError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
