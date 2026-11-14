"""`recipes-eval validate ...`: the stage-1 validation of the judges (contracts/cli.md).

`validate rephrasing` needs only the Decider, the corpus and the ground truth. The sampling, label
import and threshold subcommands of the stage-1 validation are added to this module.
"""

from __future__ import annotations

import argparse
import logging
import tomllib
import uuid
from datetime import UTC, datetime
from pathlib import Path

from recipes_rag.config import Settings
from recipes_rag.db import apply_schema, connect
from recipes_rag.dictionary import load_dictionary
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import paths
from recipes_rag.eval.guide import build_questions, load_guide
from recipes_rag.eval.judges import commands as judge_commands
from recipes_rag.eval.judges.base import Question, RecipeText, decider_version, llm_version
from recipes_rag.eval.judges.cache import PostgresJudgmentCache, read_answers, read_confidences
from recipes_rag.eval.judges.decider import (
    BASE_REVISION,
    DECIDER_REPO,
    DECIDER_REVISION,
    QUESTION_TEMPLATE_VERSION,
)
from recipes_rag.eval.judges.llm import PROMPT_VERSION
from recipes_rag.eval.judges.runner import LlmTask, judge_with_decider
from recipes_rag.eval.sheets import export_sheet
from recipes_rag.eval.store import (
    fetch_recipe_texts,
    read_ground_truth_diets,
    read_queries,
    read_system_tags,
)
from recipes_rag.eval.toml_io import update_table
from recipes_rag.eval.validation.candidates import build_candidates
from recipes_rag.eval.validation.labels import (
    labels_fingerprint,
    load_sheet_items,
    read_label_sheet,
    read_labels,
    read_meta,
    write_labels,
)
from recipes_rag.eval.validation.rephrasing import (
    Contrast,
    Pair,
    evaluate,
    render_report,
    select_contrast,
    thresholds_table,
)
from recipes_rag.eval.validation.sampling import (
    DEFAULT_N,
    build_label_items,
    check_targets,
    draw_sample,
    targets_table,
    write_meta,
)
from recipes_rag.eval.validation.thresholds import (
    ConstraintLabel,
    Stage1Result,
    choose_judges,
    compute_cuts,
    render_stage1_report,
    topic_agreement,
    write_thresholds,
)

log = logging.getLogger(__name__)

DECIDER = "decider"
DEFAULT_SEED = 1


def _items(
    chosen: dict[Pair, list[Contrast]], recipes: dict[int, RecipeText], questions: dict[str, Question]
) -> list[tuple[RecipeText, list[Question]]]:
    """For each recipe, the diet questions of every contrast it takes part in."""
    wanted: dict[int, dict[str, Question]] = {}
    for contrasts in chosen.values():
        for c in contrasts:
            for diet in (c.satisfied, c.violated):
                key = f"diet:{diet.value}"
                wanted.setdefault(c.recipe_id, {})[key] = questions[key]
    return [(recipes[rid], list(wanted[rid].values())) for rid in sorted(wanted)]


def run_rephrasing(args: argparse.Namespace, settings: Settings) -> bool:
    guide = load_guide(Path(args.guide))
    bound = settings.rephrasing_bound
    with connect(settings) as conn:
        apply_schema(conn)
        chosen = select_contrast(read_system_tags(conn), read_ground_truth_diets(conn), seed=args.seed)
        recipe_ids = sorted({c.recipe_id for contrasts in chosen.values() for c in contrasts})
        if not recipe_ids:
            raise EvalInputError("no contrast recipes found: build eval.ground_truth first")
        recipes = fetch_recipe_texts(conn, recipe_ids)
        questions = {q.question_id: q for q in build_questions(guide, None)}
        judge = judge_commands.FACTORIES.decider(settings, guide.version)
        items = _items(chosen, recipes, questions)
        summary = judge_with_decider(
            items, judge=judge, cache=PostgresJudgmentCache(conn), run_id=uuid.uuid4().hex[:12]
        )
        pairs = [
            (rid, q.question_id) for recipe, qs in items for rid, q in ((recipe.recipe_id, q) for q in qs)
        ]
        confidences = read_confidences(conn, DECIDER, judge.version, pairs)
    log.info(
        "rephrasing: %s recipes, %s pairs judged now, %s already cached, failures %s",
        len(recipe_ids),
        summary.judged,
        summary.cached,
        summary.failures or "none",
    )
    results = evaluate(chosen, confidences, bound)
    report = Path(args.data_dir) / "eval" / "reports" / "rephrasing.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_report(results, bound), encoding="utf-8", newline="\n")
    table = thresholds_table(results, bound)
    table.update({"seed": args.seed, "judge_version": judge.version})
    update_table(Path(args.thresholds), "rephrasing", table)
    for r in results:
        log.info(
            "%s + %s: %s/%s (%.2f) %s",
            r.pair[0].value,
            r.pair[1].value,
            r.wins,
            r.n,
            r.share,
            "pass" if r.passed else "FAIL",
        )
    if not all(r.passed for r in results):
        log.error("the rephrasing test failed; FR-021a applies (see %s)", report)
        return False
    return True


def _check_committed_targets(path: Path, settings: Settings) -> None:
    """FR-034: the targets must already be in the committed thresholds file before a label sheet exists."""
    expected = targets_table(settings)
    committed = {}
    if path.is_file():
        committed = tomllib.loads(path.read_text(encoding="utf-8")).get("targets", {})
    if committed != expected:
        raise EvalInputError(
            f"{path.name} must hold [targets] {expected} and be committed before the first label sheet "
            f"is exported (found {committed or 'none'})"
        )


def run_sample(args: argparse.Namespace, settings: Settings) -> bool:
    check_targets(settings)
    _check_committed_targets(Path(args.thresholds), settings)
    guide = load_guide(Path(args.guide))
    dictionary = load_dictionary()
    data_dir = Path(args.data_dir)
    notes = Path(args.notes) if args.notes else data_dir / "stats" / "direction_notes.parquet"
    with connect(settings) as conn:
        apply_schema(conn)
        queries = read_queries(conn)
        dev, fallback = build_candidates(
            conn, queries, read_system_tags(conn), read_ground_truth_diets(conn), notes
        )
        if not dev:
            raise EvalInputError("the dev pools are empty: run `reference build` first")
        result = draw_sample(dev, fallback, n=args.n, seed=args.seed)
        recipes = fetch_recipe_texts(conn, [d.recipe_id for d in result.drawn])
    items = build_label_items(result.drawn, recipes, {q.query_id: q for q in queries}, guide, dictionary)
    sheet = data_dir / "eval" / "sheets" / "labels_stage1.toml"
    export_sheet(sheet, "labels", args.seed, items)
    write_meta(
        sheet.with_suffix(".meta.json"),
        seed=args.seed,
        settings=settings,
        guide_version=guide.version,
        result=result,
    )
    log.info(
        "labelling sheet %s: %s recipes, %s answers to give",
        sheet,
        len(items),
        sum(len(i.editable["answers"]) for i in items),
    )
    for name, info in sorted(result.strata.items()):
        log.info("stratum %s: %s of %s drawn", name, info.drawn, info.size)
    for diet, missing in result.shortfalls.items():
        log.warning(
            "the dev pools hold too few violators of %s (%s short); the rest is drawn outside the pools",
            diet.value,
            missing,
        )
    return True


def _sheet_path(args: argparse.Namespace) -> Path:
    return Path(args.sheet) if args.sheet else Path(args.data_dir) / "eval" / "sheets" / "labels_stage1.toml"


def run_import(args: argparse.Namespace, settings: Settings) -> bool:
    guide = load_guide(Path(args.guide))
    sheet = _sheet_path(args)
    rows = read_label_sheet(sheet, sheet.with_suffix(".meta.json"), guide.version)
    with connect(settings) as conn:
        apply_schema(conn)
        written = write_labels(
            conn, rows, labeller=args.labeller, guide_version=guide.version, sheet=sheet.name
        )
        conn.commit()
    recipes = len({r.recipe_id for r in rows})
    log.info(
        "imported %s labels for %s recipes from %s (labeller %s)", written, recipes, sheet.name, args.labeller
    )
    return True


def run_judge_labels(args: argparse.Namespace, settings: Settings) -> bool:
    """Judge exactly what the author sees: the constraint questions with the Decider and the topic
    questions with the LLM judge, so the labels have something to be compared with."""
    guide = load_guide(Path(args.guide))
    sheet = _sheet_path(args)
    items = load_sheet_items(sheet)
    clean = True
    meta = read_meta(sheet.with_suffix(".meta.json"))
    with connect(settings) as conn:
        apply_schema(conn)
        recipes = fetch_recipe_texts(conn, [meta["items"][i["id"]]["recipe_id"] for i in items])
        cache = PostgresJudgmentCache(conn)
        run_id = uuid.uuid4().hex[:12]
        if args.judge in ("decider", "both"):
            work = []
            for item in items:
                recipe = recipes[meta["items"][item["id"]]["recipe_id"]]
                questions = [
                    Question(q, t) for q, t in item["questions"].items() if not q.startswith("topic:")
                ]
                work.append((recipe, questions))
            judge = judge_commands.FACTORIES.decider(settings, guide.version)
            summary = judge_with_decider(work, judge=judge, cache=cache, run_id=run_id)
            log.info(
                "Decider on the labelled recipes: %s judged, %s already cached",
                summary.judged,
                summary.cached,
            )
        if args.judge in ("llm", "both"):
            tasks = [
                LlmTask(
                    meta["items"][item["id"]]["recipe_id"],
                    question_id,
                    meta["items"][item["id"]]["query_id"],
                    "topic",
                    search_text=item["search_text"],
                )
                for item in items
                for question_id in item["questions"]
                if question_id.startswith("topic:")
            ]
            if tasks:
                options = argparse.Namespace(backend=args.backend, measure_one=False)
                summary = judge_commands._run_llm(
                    options, settings, conn, tasks, recipes, guide, cache, run_id
                )
                judge_commands._log_summary(summary)
                clean = summary.stopped not in {"context_leak", "budget"}
    return clean


def _topic_versions(settings: Settings, guide_version: int) -> list[str]:
    return [
        llm_version(
            model=settings.llm_judge_model,
            backend=b,
            prompt_version=PROMPT_VERSION,
            guide_version=guide_version,
        )
        for b in ("claude_code", "bedrock")
    ]


def run_thresholds(args: argparse.Namespace, settings: Settings) -> bool:
    guide = load_guide(Path(args.guide))
    sheet = _sheet_path(args)
    targets = read_meta(sheet.with_suffix(".meta.json"))[
        "targets"
    ]  # fixed before labelling, not the settings
    with connect(settings) as conn:
        apply_schema(conn)
        stored = read_labels(conn)
        if not stored:
            raise EvalInputError("no stage-1 labels: label the sheet and run `validate import` first")
        constraint = [x for x in stored if not x.question_id.startswith("topic:")]
        version = decider_version(
            repo=DECIDER_REPO,
            revision=DECIDER_REVISION,
            base_revision=BASE_REVISION,
            question_template_version=QUESTION_TEMPLATE_VERSION,
            guide_version=guide.version,
        )
        confidences = read_confidences(
            conn, DECIDER, version, [(x.recipe_id, x.question_id) for x in constraint]
        )
        topic_labels = [x for x in stored if x.question_id.startswith("topic:")]
        topic_pairs = [(x.recipe_id, x.question_id) for x in topic_labels]
        grades: dict[tuple[int, str], str] = {}
        for topic_version in _topic_versions(settings, guide.version):
            for key, grade in read_answers(conn, "llm", topic_version, topic_pairs).items():
                grades.setdefault(key, grade)
        row = conn.execute("SELECT count(*) FROM eval.judgment_failures WHERE permanent").fetchone()
        permanent = int(row[0]) if row else 0
    labels = [
        ConstraintLabel(
            x.recipe_id,
            x.question_id,
            x.answer,
            confidences.get((x.recipe_id, x.question_id)),
            x.selection_probability,
            x.stratum,
        )
        for x in constraint
    ]
    unjudged = sum(1 for x in labels if x.confidence is None and x.hand != "cannot_tell")
    if unjudged:
        log.warning("%s labelled pairs have no Decider judgment; run `validate judge-labels` first", unjudged)
    cuts = compute_cuts(labels, target_satisfies=targets["satisfies"], target_violates=targets["violates"])
    choices = choose_judges(labels)
    pairs = [
        (int(label.answer), int(grades[(label.recipe_id, label.question_id)]))
        for label in topic_labels
        if (label.recipe_id, label.question_id) in grades
    ]
    if len(pairs) < len(topic_labels):
        log.warning(
            "%s hand topic grades have no LLM judgment; run `validate judge-labels --judge llm`",
            len(topic_labels) - len(pairs),
        )
    topic = topic_agreement(pairs, targets["topic_agreement_lower"]) if pairs else None
    result = Stage1Result(
        targets=targets,
        cuts=cuts,
        diet_choices=choices,
        topic=topic,
        labels_fingerprint=labels_fingerprint(stored),
        computed_at=datetime.now(UTC).isoformat(),
    )
    if args.report_only:
        log.info("--report-only: %s left untouched", args.thresholds)
    else:
        write_thresholds(Path(args.thresholds), result)
    report = Path(args.data_dir) / "eval" / "reports" / "stage1.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        render_stage1_report(labels, result, permanent_failures=permanent), encoding="utf-8", newline="\n"
    )
    recipes = len({x.recipe_id for x in stored})
    log.info(
        "stage 1: %s labelled recipes, t_hi=%s, t_lo=%s, report %s", recipes, cuts.t_hi, cuts.t_lo, report
    )
    for diet, choice in choices.items():
        log.info(
            "  %s: %s (accuracy %.2f over %s recipes, upper bound %.2f)",
            diet.value,
            choice.judge,
            choice.accuracy,
            choice.n,
            choice.high,
        )
    if topic is None:
        log.error("no topic grades could be compared: the topic judge is not validated")
        return False
    log.info(
        "topic judge: agreement %.2f, lower bound %.2f -> %s",
        topic.agreement,
        topic.low,
        "pass" if topic.passed else "FAIL",
    )
    return topic.passed


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    validate = subparsers.add_parser("validate", help="validate the judges (stage 1)")
    validate.add_argument("--guide", default=str(paths.GUIDE_PATH), help="annotation guide")
    validate.add_argument(
        "--thresholds", default=str(paths.THRESHOLDS_PATH), help="thresholds file to update"
    )
    actions = validate.add_subparsers(dest="validate_command", required=True, metavar="ACTION")
    rephrasing = actions.add_parser("rephrasing", help="check that the constraint judge tells diets apart")
    rephrasing.add_argument("--seed", type=int, default=DEFAULT_SEED)
    rephrasing.set_defaults(run=run_rephrasing)
    sample = actions.add_parser("sample", help="draw the stage-1 labelling sample and write its sheet")
    sample.add_argument("--n", type=int, default=DEFAULT_N, help="about this many recipes (default 40)")
    sample.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sample.add_argument("--notes", default=None, help="direction notes file (default: data/stats/...)")
    sample.set_defaults(run=run_sample)
    sheet_help = "label sheet (default: data/eval/sheets/labels_stage1.toml)"
    importer = actions.add_parser("import", help="store the author's labels from the filled sheet")
    importer.add_argument("sheet", nargs="?", default=None, help=sheet_help)
    importer.add_argument("--labeller", default="author")
    importer.set_defaults(run=run_import)
    judge_labels = actions.add_parser(
        "judge-labels", help="judge the labelled recipes so labels can be compared"
    )
    judge_labels.add_argument("--sheet", default=None, help=sheet_help)
    judge_labels.add_argument("--judge", choices=["decider", "llm", "both"], default="both")
    judge_labels.add_argument("--backend", choices=["claude_code", "bedrock"], default=None)
    judge_labels.set_defaults(run=run_judge_labels)
    thresholds = actions.add_parser(
        "thresholds", help="compute the thresholds, the diet judges and the report"
    )
    thresholds.add_argument("--sheet", default=None, help=sheet_help)
    thresholds.add_argument(
        "--report-only",
        action="store_true",
        help="rewrite the stage-1 report without touching thresholds.toml (it is frozen)",
    )
    thresholds.set_defaults(run=run_thresholds)
