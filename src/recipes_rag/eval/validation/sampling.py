"""The stage-1 labelling sample and its sheet (FR-032, FR-033).

About 40 recipes from the dev pools, purposive with known selection probabilities: the hard cases, DP-010
directions mentions, at least 8 expected violators per diet and a random remainder. A recipe belongs to
exactly one stratum, assigned in that order; its selection probability is the number drawn from the
stratum divided by the stratum's size in the dev pools. When the dev pools cannot supply 8 violators of a
diet, the rest comes from recipes outside every test pool as stratum `fallback:<diet>`, and the shortfall is
reported. Tags and the ground truth only select recipes; they are never labels, and the sheet shows neither.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from recipes_rag.config import Settings
from recipes_rag.dictionary import Dictionary, Diet, resolve_name
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.fingerprints import canonical_json
from recipes_rag.eval.guide import Guide, build_questions
from recipes_rag.eval.judges.base import RecipeText
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.sheets import SheetItem

HARD_CASES = ("almond milk", "soy sauce", "butter or margarine")
DEFAULT_N = 40
PER_DIET = 8
PER_HARD = 2
PER_DIRECTIONS = 3
DIRECTIONS = "directions"
REMAINDER = "remainder"
# stage-1 targets that must be the committed defaults (FR-034): Settings field -> name in the sidecar
TARGET_FIELDS = {
    "threshold_target_satisfies": "satisfies",
    "threshold_target_violates": "violates",
    "topic_agreement_bound": "topic_agreement_lower",
}


@dataclass(frozen=True)
class Candidate:
    """A recipe that can be drawn: where it was found and what the selection may use (never shown)."""

    recipe_id: int
    query_id: str  # the dev query whose pool holds it, and so the query it is labelled with
    hard_cases: frozenset[str]
    directions: bool  # a DP-010 directions mention
    violated: frozenset[Diet]  # diets it is expected to violate (system tags or ground truth say so)


@dataclass(frozen=True)
class Drawn:
    recipe_id: int
    query_id: str
    stratum: str
    selection_probability: float


@dataclass(frozen=True)
class StratumInfo:
    size: int
    drawn: int


@dataclass(frozen=True)
class SampleResult:
    drawn: list[Drawn]
    strata: dict[str, StratumInfo]
    shortfalls: dict[Diet, int]  # violators per diet the dev pools could not supply


def stratum_of(candidate: Candidate, counts: Mapping[Diet, int]) -> str:
    """hard case, then directions mention, then expected violation of the rarest diet, then remainder."""
    for case in HARD_CASES:
        if case in candidate.hard_cases:
            return f"hard:{case}"
    if candidate.directions:
        return DIRECTIONS
    if candidate.violated:
        rarest = min(candidate.violated, key=lambda d: (counts.get(d, 0), d.value))
        return f"violation:{rarest.value}"
    return REMAINDER


def draw_sample(
    dev: Sequence[Candidate], fallback: Sequence[Candidate], *, n: int = DEFAULT_N, seed: int
) -> SampleResult:
    rng = random.Random(seed)
    counts = {d: sum(d in c.violated for c in dev) for d in Diet}
    strata: dict[str, list[Candidate]] = {}
    for c in sorted(dev, key=lambda c: c.recipe_id):
        strata.setdefault(stratum_of(c, counts), []).append(c)
    chosen: dict[int, tuple[Candidate, str]] = {}

    def take(pool: Sequence[Candidate], k: int, label_of) -> None:
        free = [c for c in pool if c.recipe_id not in chosen]
        for c in rng.sample(free, min(k, len(free))):
            chosen[c.recipe_id] = (c, label_of(c))

    own = lambda c: stratum_of(c, counts)  # noqa: E731
    for case in HARD_CASES:
        take(strata.get(f"hard:{case}", []), PER_HARD, own)
    take(strata.get(DIRECTIONS, []), PER_DIRECTIONS, own)

    shortfalls: dict[Diet, int] = {}
    for diet in sorted(Diet, key=lambda d: (counts[d], d.value)):
        have = sum(diet in c.violated for c, _ in chosen.values())
        if have < PER_DIET:
            take(strata.get(f"violation:{diet.value}", []), PER_DIET - have, own)
            have = sum(diet in c.violated for c, _ in chosen.values())
        if have < PER_DIET:
            take([c for c in dev if diet in c.violated], PER_DIET - have, own)
            have = sum(diet in c.violated for c, _ in chosen.values())
        if have < PER_DIET:
            shortfalls[diet] = PER_DIET - have
            label = f"fallback:{diet.value}"
            take([c for c in fallback if diet in c.violated], PER_DIET - have, lambda c, label=label: label)
    take(strata.get(REMAINDER, []), n - len(chosen), own)

    sizes = {name: len(members) for name, members in strata.items()}
    for diet in Diet:
        sizes[f"fallback:{diet.value}"] = sum(diet in c.violated for c in fallback)
    drawn_in: dict[str, int] = {}
    for _, label in chosen.values():
        drawn_in[label] = drawn_in.get(label, 0) + 1
    drawn = [
        Drawn(c.recipe_id, c.query_id, label, drawn_in[label] / sizes[label])
        for c, label in sorted(chosen.values(), key=lambda pair: pair[0].recipe_id)
    ]
    info = {
        name: StratumInfo(sizes[name], drawn_in.get(name, 0))
        for name in sizes
        if sizes[name] or name in drawn_in
    }
    return SampleResult(drawn=drawn, strata=info, shortfalls=shortfalls)


def check_targets(settings: Settings) -> None:
    """The stage-1 targets are fixed and committed (FR-034): refuse an environment override."""
    for field in TARGET_FIELDS:
        default = Settings.model_fields[field].default
        value = getattr(settings, field)
        if value != default:
            raise EvalInputError(
                f"{field} is {value}, but stage 1 must use the committed default {default}; "
                "remove the override from the environment or .env"
            )


def targets_table(settings: Settings) -> dict[str, float]:
    """The `targets` table of `thresholds.toml`: fixed and committed before the first label sheet."""
    return {name: getattr(settings, field) for field, name in TARGET_FIELDS.items()}


def build_label_items(
    drawn: Sequence[Drawn],
    recipes: Mapping[int, RecipeText],
    queries: Mapping[str, EvalQuery],
    guide: Guide,
    dictionary: Dictionary,
) -> list[SheetItem]:
    """One sheet item per drawn recipe: its raw text, the five diet questions, the drawing query's
    ingredient questions and its topic question; no tag, ground-truth field, judgment or stratum."""
    items: list[SheetItem] = []
    for d in drawn:
        recipe, query = recipes[d.recipe_id], queries[d.query_id]
        required = sorted(
            {e for e in (resolve_name(n, dictionary) for n in query.constraints.require_ingredients) if e}
        )
        excluded = sorted(
            {e for e in (resolve_name(n, dictionary) for n in query.constraints.exclude_ingredients) if e}
        )
        available = {
            q.question_id: q.text for q in build_questions(guide, query, entries=[*required, *excluded])
        }
        wanted = [
            *(f"diet:{diet.value}" for diet in sorted(Diet, key=lambda x: x.value)),
            *(f"contains:{e}" for e in required),
            *(f"contains_derived:{e}" for e in excluded),
        ]
        if query.kind == "feasible":
            wanted.append(f"topic:{query.query_id}")
        questions = {question_id: available[question_id] for question_id in wanted}
        readonly: dict[str, object] = {
            "title": recipe.title,
            "ingredients": list(recipe.ingredients),
            "directions": list(recipe.directions),
            "search_text": query.constraints.search_text,
            "questions": questions,
        }
        if query.kind == "feasible":
            readonly["topic_scale"] = list(guide.topic.scale)
        items.append(SheetItem(f"r-{d.recipe_id}", readonly, {"answers": dict.fromkeys(questions, "")}))
    return items


def write_meta(path, *, seed: int, settings: Settings, guide_version: int, result: SampleResult) -> None:
    """The sidecar: strata, selection probabilities and the targets, kept apart from the sheet (FR-033)."""
    body = {
        "seed": seed,
        "guide_version": guide_version,
        "targets": targets_table(settings),
        "items": {
            f"r-{d.recipe_id}": {
                "recipe_id": d.recipe_id,
                "query_id": d.query_id,
                "stratum": d.stratum,
                "selection_probability": d.selection_probability,
            }
            for d in result.drawn
        },
        "strata": {name: {"size": s.size, "drawn": s.drawn} for name, s in result.strata.items()},
        "shortfalls": {diet.value: missing for diet, missing in result.shortfalls.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(body))
