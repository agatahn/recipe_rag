"""`recipes-eval validate ...`: the stage-1 validation of the judges (contracts/cli.md).

`validate rephrasing` needs only the Decider, the corpus and the ground truth. The sampling, label
import and threshold subcommands of the stage-1 validation are added to this module.
"""

from __future__ import annotations

import argparse
import logging
import tomllib
import uuid
from pathlib import Path

from recipes_rag.config import Settings
from recipes_rag.db import apply_schema, connect
from recipes_rag.dictionary import load_dictionary
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import paths
from recipes_rag.eval.guide import build_questions, load_guide
from recipes_rag.eval.judges import commands as judge_commands
from recipes_rag.eval.judges.base import Question, RecipeText
from recipes_rag.eval.judges.cache import PostgresJudgmentCache, read_confidences
from recipes_rag.eval.judges.runner import judge_with_decider
from recipes_rag.eval.sheets import export_sheet
from recipes_rag.eval.store import (
    fetch_recipe_texts,
    read_ground_truth_diets,
    read_queries,
    read_system_tags,
)
from recipes_rag.eval.toml_io import update_table
from recipes_rag.eval.validation.candidates import build_candidates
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
    write_meta(sheet.with_suffix(".meta.json"), seed=args.seed, settings=settings, result=result)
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
