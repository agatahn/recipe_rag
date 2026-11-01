"""Plan block 2: measure diet-violating ingredients mentioned only in the directions (DP-008).

uv run measure-directions
uv run measure-directions --labels data/labels/direction_roles.csv

Tags never change here; the outcome feeds a decision entry (spec 001, FR-024).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from recipes_rag.dictionary.directions import direction_mentions
from recipes_rag.dictionary.loader import load_dictionary
from recipes_rag.dictionary.model import Diet, DirectionMention
from recipes_rag.dictionary.reports import build_directions_report, write_directions_report
from recipes_rag.dictionary.sample_io import read_labels, read_sample_columns
from recipes_rag.errors import DatasetFormatError, RecipesRagError

DEFAULT_SAMPLE = Path("data/sample/recipes_50k_seed42.parquet")
DEFAULT_TAGS = Path("data/tags/recipes_50k_seed42_tags.parquet")
DEFAULT_LABELS = Path("data/labels/direction_roles.csv")
NOTE_COLUMNS = ["recipe_id", "diet", "step_index", "line", "role", "cue"]

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--sample", type=Path, default=DEFAULT_SAMPLE, help=f"sample parquet (default: {DEFAULT_SAMPLE})"
    )
    p.add_argument(
        "--tags", type=Path, default=DEFAULT_TAGS, help=f"tags from tag-recipes (default: {DEFAULT_TAGS})"
    )
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="output root (default: data)")
    p.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS,
        help=f"hand-labelled roles, skipped if absent (default: {DEFAULT_LABELS})",
    )
    return p.parse_args(argv)


def _diets_by_id(tags: pd.DataFrame) -> dict[int, frozenset[Diet]]:
    try:
        return {
            int(i): frozenset(Diet(d) for d in diets)
            for i, diets in zip(tags["id"], tags["diets"], strict=True)
        }
    except ValueError as exc:
        raise DatasetFormatError(f"tags file contains an unknown diet: {exc}") from exc


def _notes_frame(mentions: list[DirectionMention]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recipe_id": pd.Series([m.recipe_id for m in mentions], dtype="int64"),
            "diet": [str(m.diet) for m in mentions],
            "step_index": pd.Series([m.step_index for m in mentions], dtype="int64"),
            "line": [m.line for m in mentions],
            "role": [m.role for m in mentions],
            "cue": [m.cue for m in mentions],
        },
        columns=NOTE_COLUMNS,
    )


def run(args: argparse.Namespace) -> Path:
    dictionary = load_dictionary()
    sample = read_sample_columns(args.sample, ("id", "directions"))
    tags = read_sample_columns(args.tags, ("id", "diets"), what="tags file")
    diets_by_id = _diets_by_id(tags)

    all_mentions: list[DirectionMention] = []

    def entries() -> Iterator[tuple[frozenset[Diet], list[DirectionMention]]]:
        for recipe_id, steps in zip(sample["id"].tolist(), sample["directions"].tolist(), strict=True):
            diets = diets_by_id.get(int(recipe_id), frozenset())
            mentions = direction_mentions(int(recipe_id), [str(s) for s in steps], diets, dictionary)
            all_mentions.extend(mentions)
            yield diets, mentions

    labels = None
    if args.labels.is_file():
        labels = read_labels(args.labels)
    else:
        log.info("No labelled set at %s; skipping the accuracy check", args.labels)

    report = build_directions_report(entries(), labels)
    stats_dir = args.data_dir / "stats"
    report_path = write_directions_report(report, stats_dir)
    notes_path = stats_dir / "direction_notes.parquet"
    _notes_frame(all_mentions).to_parquet(notes_path, index=False)
    for row in report.per_diet:
        log.info(
            "%s: %d of %d tagged recipes mention a violating ingredient in the directions (%.1f%%)",
            row.diet,
            row.recipes_with_mentions,
            row.tagged_recipes,
            row.share * 100,
        )
    if report.label_accuracy is not None:
        log.info(
            "Role accuracy on %d labelled mentions: %.1f%%",
            report.labelled_mentions,
            report.label_accuracy * 100,
        )
    log.info("Directions report: %s; notes: %s", report_path, notes_path)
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
