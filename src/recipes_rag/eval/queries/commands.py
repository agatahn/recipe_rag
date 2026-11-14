"""Subcommands `title-report` and `queries propose | import | load` (contracts/cli.md, US3)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from psycopg import Connection

from recipes_rag.config import Settings
from recipes_rag.core.topics import DEFAULT_TOPICS_PATH, load_topics
from recipes_rag.db import apply_schema, connect
from recipes_rag.dictionary import Dictionary, Diet, load_dictionary
from recipes_rag.dictionary.sample_io import read_sample_columns
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import paths
from recipes_rag.eval.fingerprints import sha256_file
from recipes_rag.eval.queries import files
from recipes_rag.eval.queries.checks import (
    SupportFunction,
    check_coverage,
    check_query,
    check_split_counts,
    check_splits_disjoint,
    split_counts,
)
from recipes_rag.eval.queries.generator import DEFAULT_ATTEMPTS, DEFAULT_PER_TEMPLATE, generate
from recipes_rag.eval.queries.index import GroundTruthIndex
from recipes_rag.eval.queries.model import (
    EvalQuery,
    Proposal,
    QueryConstraints,
    load_templates,
)
from recipes_rag.eval.sheets import SheetItem, export_sheet, import_sheet
from recipes_rag.eval.supply import Replacement, apply_replacements
from recipes_rag.eval.topics import render_title_report, title_ngrams

log = logging.getLogger(__name__)

DEFAULT_SAMPLE = Path("data/sample/recipes_50k_seed42.parquet")
NOTES_NAME = "direction_notes.parquet"
MAX_PER_KIND = 99
ITEM_ID = "p-{:03d}"


class QueryStore(Protocol):
    def read_queries(self) -> list[EvalQuery]: ...

    def write_queries(self, queries: Sequence[EvalQuery]) -> int: ...


@dataclass(frozen=True)
class QuerySession:
    index: GroundTruthIndex
    store: QueryStore
    support: SupportFunction
    fingerprints: Mapping[str, str]
    conn: Connection


@contextmanager
def open_session(settings: Settings, dictionary: Dictionary, data_dir: Path) -> Iterator[QuerySession]:
    """A database connection with the schema applied; committed when the block ends without error."""
    from recipes_rag.eval.queries.hard_cases import HardCaseSupport
    from recipes_rag.eval.store import PostgresEvalStore, PostgresGroundTruthIndex, ground_truth_fingerprint

    with connect(settings) as conn:
        apply_schema(conn)
        yield QuerySession(
            index=PostgresGroundTruthIndex(conn, dictionary),
            store=PostgresEvalStore(conn),
            support=HardCaseSupport(conn, dictionary, data_dir / "stats" / NOTES_NAME),
            fingerprints={"ground_truth": ground_truth_fingerprint(conn)},
            conn=conn,
        )


# --- sheets ---------------------------------------------------------------------------------------------


def _item(position: int, p: Proposal, replaces: str | None = None) -> SheetItem:
    c = p.constraints
    readonly: dict[str, Any] = {
        "text": p.text,
        "kind": p.kind,
        "split": p.split,
        "template_id": p.template_id,
        "topic": c.topic or "",
        "search_text": c.search_text,
        "keywords": list(c.keywords),
        "diets": [d.value for d in c.diets],
        "exclude_ingredients": list(c.exclude_ingredients),
        "require_ingredients": list(c.require_ingredients),
    }
    if p.topic_kind is not None:
        readonly["topic_kind"] = p.topic_kind
    if p.candidate_count is not None:
        readonly["candidate_count"] = p.candidate_count
    if replaces is not None:
        readonly["replaces"] = replaces
    return SheetItem(ITEM_ID.format(position), readonly, {"approved": ""})


def export_proposals(
    path: Path,
    proposals: Sequence[Proposal],
    *,
    seed: int,
    created_at: str | None = None,
    replaces: Sequence[str | None] | None = None,
) -> None:
    """Write the review sheet: texts and constraints only, never recipes (FR-018).

    `replaces[i]` names the low-supply query that proposal `i` would replace (FR-037).
    """
    targets = replaces if replaces is not None else [None] * len(proposals)
    export_sheet(
        path,
        "queries",
        seed,
        [_item(i, p, targets[i - 1]) for i, p in enumerate(proposals, start=1)],
        created_at=created_at,
    )


def _proposal(item: SheetItem) -> Proposal:
    r = item.readonly
    return Proposal(
        kind=r["kind"],
        split=r["split"],
        topic_kind=r.get("topic_kind"),
        constraints=QueryConstraints(
            topic=r["topic"] or None,
            search_text=r["search_text"],
            keywords=list(r["keywords"]),
            diets=[Diet(d) for d in r["diets"]],
            exclude_ingredients=list(r["exclude_ingredients"]),
            require_ingredients=list(r["require_ingredients"]),
        ),
        text=r["text"],
        template_id=r["template_id"],
        candidate_count=r.get("candidate_count"),
    )


def _sheet_ids(path: Path) -> set[str]:
    import tomllib

    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise EvalInputError(f"cannot read sheet {path}: {exc}") from exc
    return {str(item.get("id", "")) for item in data.get("item", [])}


# --- import ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ImportReport:
    imported: tuple[EvalQuery, ...]
    problems: tuple[str, ...]
    counts: Mapping[str, Mapping[str, int]]


def _duplicate_of(p: Proposal, existing: Sequence[EvalQuery]) -> str | None:
    key = (
        p.constraints.topic if p.kind == "feasible" else None,
        frozenset(p.constraints.diets),
        frozenset(p.constraints.exclude_ingredients),
        frozenset(p.constraints.require_ingredients),
    )
    for q in existing:
        other = (
            q.constraints.topic if q.kind == "feasible" else None,
            frozenset(q.constraints.diets),
            frozenset(q.constraints.exclude_ingredients),
            frozenset(q.constraints.require_ingredients),
        )
        if q.text.strip().lower() == p.text.strip().lower() or (q.kind == p.kind and other == key):
            return q.query_id
    return None


def _next_numbers(existing: Sequence[EvalQuery]) -> dict[tuple[str, str], int]:
    numbers: dict[tuple[str, str], int] = {}
    for q in existing:
        key = (q.split, q.kind)
        numbers[key] = max(numbers.get(key, 0), int(q.query_id.rsplit("-", 1)[1]))
    return numbers


def import_queries(
    sheet: Path,
    *,
    index: GroundTruthIndex,
    store: QueryStore,
    dictionary: Dictionary,
    support: SupportFunction,
    queries_file: Path,
    fingerprints: Mapping[str, str],
) -> ImportReport:
    """Store the approved rows of a sheet and report the set-level checks (Q1 and coverage)."""
    items = import_sheet(sheet, "queries", known_ids=_sheet_ids(sheet), allowed={"approved": {True, False}})
    existing = store.read_queries()
    numbers = _next_numbers(existing)
    imported: list[EvalQuery] = []
    replacements: list[Replacement] = []
    for item in items:
        if item.editable.get("approved") is not True:
            continue
        proposal = _proposal(item)
        problems = check_query(proposal, dictionary, index)
        if problems:
            raise EvalInputError(f"{item.item_id}: {'; '.join(problems)}")
        duplicate = _duplicate_of(proposal, [*existing, *imported])
        if duplicate:
            raise EvalInputError(f"{item.item_id}: duplicates the stored query {duplicate}")
        key = (proposal.split, proposal.kind)
        numbers[key] = numbers.get(key, 0) + 1
        if numbers[key] > MAX_PER_KIND:
            raise EvalInputError(f"more than {MAX_PER_KIND} {proposal.split} {proposal.kind} queries")
        query = EvalQuery(
            query_id=f"{proposal.split}-{proposal.kind}-{numbers[key]:02d}",
            text=proposal.text,
            kind=proposal.kind,
            split=proposal.split,
            topic_kind=proposal.topic_kind,
            constraints=proposal.constraints,
            candidate_count=proposal.candidate_count,
            template_id=proposal.template_id,
            status="active",
        )
        imported.append(query)
        target = item.readonly.get("replaces")
        if target:
            replacements.append(Replacement(str(target), query))
    plain = [q for q in imported if q.query_id not in {r.query.query_id for r in replacements}]
    changed = (
        apply_replacements([*existing, *plain], replacements, dictionary, support) if replacements else []
    )
    store.write_queries([*plain, *changed])
    linked = {q.query_id: q for q in changed}
    imported = [linked.get(q.query_id, q) for q in imported]
    everything = store.read_queries()
    previous: dict[str, Any] = {}
    if queries_file.is_file():
        previous, _ = files.read_queries_file(queries_file)
    sheets = [*previous.get("sheets", []), sheet.stem]
    files.write_queries_file(queries_file, {"fingerprints": dict(fingerprints), "sheets": sheets}, everything)
    return ImportReport(
        imported=tuple(imported),
        problems=_set_problems(everything, {q.split for q in imported}, dictionary, support),
        counts={split: split_counts(everything, split) for split in ("dev", "test")},
    )


def _set_problems(
    queries: Sequence[EvalQuery], splits: set[str], dictionary: Dictionary, support: SupportFunction
) -> tuple[str, ...]:
    problems: list[str] = []
    for split in sorted(splits):
        counts = check_split_counts(queries, split)
        problems.extend(counts)
        if not counts:
            problems.extend(check_coverage(queries, split, dictionary, support))
    problems.extend(check_splits_disjoint(queries))
    return tuple(problems)


def load_queries(queries_file: Path, store: QueryStore) -> int:
    """Write the queries of the version-controlled file into the database (FR-019)."""
    _, queries = files.read_queries_file(queries_file)
    return store.write_queries(queries)


# --- subcommands ----------------------------------------------------------------------------------------


def _run_title_report(args: argparse.Namespace, settings: Settings) -> bool:
    titles = read_sample_columns(Path(args.sample), ["title"])["title"]
    out = paths.reports_dir(args.data_dir) / "title_words.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_title_report(title_ngrams(titles)), encoding="utf-8", newline="\n")
    log.info("Title report: %s", out)
    return True


def _run_propose(args: argparse.Namespace, settings: Settings) -> bool:
    dictionary = load_dictionary()
    topics_path = Path(args.topics)
    templates_path = Path(args.templates)
    topics = load_topics(topics_path)
    templates = load_templates(templates_path)
    with open_session(settings, dictionary, Path(args.data_dir)) as session:
        result = generate(
            split=args.split,
            seed=args.seed,
            topics=topics,
            templates=templates,
            dictionary=dictionary,
            index=session.index,
            existing=session.store.read_queries(),
            per_template=args.per_template,
            attempts=args.attempts,
            fingerprints={
                **session.fingerprints,
                "topics": sha256_file(topics_path),
                "templates": sha256_file(templates_path),
                "dictionary": sha256_file(paths.DICTIONARY_PATH),
            },
        )
    sheet = paths.sheets_dir(args.data_dir) / f"queries_{args.split}_{args.seed}.toml"
    export_proposals(sheet, result.proposals, seed=args.seed, created_at=datetime.now(UTC).isoformat())
    log.info("%d proposals written to %s (inputs %s)", len(result.proposals), sheet, dict(result.inputs))
    for s in result.shortfalls:
        log.warning(
            "template %s (%s): %d of %d proposals, %s",
            s.template_id,
            s.topic_kind or "-",
            s.found,
            s.wanted,
            s.reason,
        )
    return True


def _run_import(args: argparse.Namespace, settings: Settings) -> bool:
    dictionary = load_dictionary()
    with open_session(settings, dictionary, Path(args.data_dir)) as session:
        report = import_queries(
            Path(args.sheet),
            index=session.index,
            store=session.store,
            dictionary=dictionary,
            support=session.support,
            queries_file=Path(args.queries_file),
            fingerprints=session.fingerprints,
        )
    log.info("Imported %d approved queries from %s", len(report.imported), args.sheet)
    for split, counts in report.counts.items():
        log.info("%s split: %s", split, ", ".join(f"{k} {v}" for k, v in counts.items()))
    for problem in report.problems:
        log.warning("%s", problem)
    return not report.problems


def _run_load(args: argparse.Namespace, settings: Settings) -> bool:
    with open_session(settings, load_dictionary(), Path(args.data_dir)) as session:
        count = load_queries(Path(args.queries_file), session.store)
    log.info("Loaded %d queries from %s", count, args.queries_file)
    return True


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    title = subparsers.add_parser(
        "title-report", help="word frequencies of sample titles for choosing topics"
    )
    title.add_argument(
        "--sample", default=str(DEFAULT_SAMPLE), help=f"sample parquet (default: {DEFAULT_SAMPLE})"
    )
    title.set_defaults(run=_run_title_report)

    queries = subparsers.add_parser("queries", help="propose, import and load evaluation queries")
    sub = queries.add_subparsers(dest="queries_command", required=True, metavar="ACTION")

    propose = sub.add_parser("propose", help="write a review sheet of candidate queries")
    propose.add_argument("--split", choices=["dev", "test"], required=True)
    propose.add_argument("--seed", type=int, required=True)
    propose.add_argument("--topics", default=str(DEFAULT_TOPICS_PATH))
    propose.add_argument("--templates", default=str(paths.TEMPLATES_PATH))
    propose.add_argument("--queries-file", default=str(paths.QUERIES_PATH))
    propose.add_argument("--per-template", type=int, default=DEFAULT_PER_TEMPLATE)
    propose.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS)
    propose.set_defaults(run=_run_propose)

    imp = sub.add_parser("import", help="store the approved rows of a sheet")
    imp.add_argument("sheet")
    imp.add_argument("--queries-file", default=str(paths.QUERIES_PATH))
    imp.set_defaults(run=_run_import)

    load = sub.add_parser("load", help="load queries.json into the database")
    load.add_argument("--queries-file", default=str(paths.QUERIES_PATH))
    load.set_defaults(run=_run_load)
