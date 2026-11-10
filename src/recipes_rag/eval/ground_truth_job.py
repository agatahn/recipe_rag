"""The `ground-truth` subcommand: build `eval.ground_truth` from the sample and write the reports."""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from recipes_rag.config import Settings
from recipes_rag.db import apply_schema, connect
from recipes_rag.dictionary import Dictionary, load_dictionary
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.dictionary.sample_io import read_sample_columns
from recipes_rag.eval.crosscheck import build_crosscheck, render_crosscheck_markdown, write_audit_queue
from recipes_rag.eval.ground_truth import GroundTruthRecord, build_record
from recipes_rag.eval.store import PostgresEvalStore

DEFAULT_SAMPLE = Path("data/sample/recipes_50k_seed42.parquet")

log = logging.getLogger(__name__)


class GroundTruthStore(Protocol):
    def check_same_ids(self, sample_ids: Iterable[int]) -> None: ...

    def write_ground_truth(self, records: Sequence[GroundTruthRecord]) -> int: ...

    def read_system_tags(self) -> dict[int, RecipeTags]: ...


@contextmanager
def open_store(settings: Settings) -> Iterator[GroundTruthStore]:
    """A connection with the schema applied; committed when the block ends without error."""
    with connect(settings) as conn:
        apply_schema(conn)
        yield PostgresEvalStore(conn)


def run_ground_truth(
    sample_path: Path, reports_dir: Path, store: GroundTruthStore, dictionary: Dictionary
) -> int:
    """Build and store the records for the whole sample, then write the cross-check reports."""
    started = time.perf_counter()
    frame = read_sample_columns(sample_path, ["id", "ingredients", "NER"])
    ids = [int(i) for i in frame["id"]]
    store.check_same_ids(ids)
    records = [
        build_record(recipe_id, list(ner), list(lines), dictionary)
        for recipe_id, lines, ner in zip(ids, frame["ingredients"], frame["NER"], strict=True)
    ]
    written = store.write_ground_truth(records)
    report = build_crosscheck(records, store.read_system_tags(), dictionary)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "crosscheck.md").write_text(
        render_crosscheck_markdown(report), encoding="utf-8", newline="\n"
    )
    write_audit_queue(reports_dir / "audit_queue.json", report.audit)
    log.info(
        "Ground truth: %d records written in %.1f s; reports in %s",
        written,
        time.perf_counter() - started,
        reports_dir,
    )
    return written


def run(args: argparse.Namespace, settings: Settings) -> bool:
    reports_dir = Path(args.data_dir) / "eval" / "reports"
    with open_store(settings) as store:
        run_ground_truth(Path(args.sample), reports_dir, store, load_dictionary())
    return True


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    parser = subparsers.add_parser("ground-truth", help="build eval.ground_truth and the cross-check report")
    parser.add_argument(
        "--sample", default=str(DEFAULT_SAMPLE), help=f"sample parquet (default: {DEFAULT_SAMPLE})"
    )
    parser.set_defaults(run=run)
