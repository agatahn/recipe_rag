"""The rephrasing test (research R8, FR-031).

The model card warns that answers often ignore wording. So before trusting the constraint judge we check
that it still tells a satisfied diet from a violated one: on recipes where the system tags and the
ground truth agree that the recipe satisfies one diet of a pair and violates the other, the judge's
P(yes) for the satisfied diet must be higher than for the violated one, for at least the bound
(0.80) of the pair's recipes. Tags and the ground truth only select the recipes; they never label.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from recipes_rag.dictionary import Diet
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.eval.store import GroundTruthDiets

Pair = tuple[Diet, Diet]

PAIRS: tuple[Pair, ...] = (
    (Diet.GLUTEN_FREE, Diet.VEGAN),
    (Diet.GLUTEN_FREE, Diet.VEGETARIAN),
    (Diet.VEGAN, Diet.NUT_FREE),
    (Diet.DAIRY_FREE, Diet.VEGETARIAN),
    (Diet.NUT_FREE, Diet.DAIRY_FREE),
)
PER_PAIR = 50
BOUND_DEFAULT = 0.80


@dataclass(frozen=True)
class Contrast:
    """A recipe that satisfies `satisfied` and violates `violated`, as tags and ground truth both say."""

    recipe_id: int
    satisfied: Diet
    violated: Diet


@dataclass(frozen=True)
class PairResult:
    pair: Pair
    n: int
    wins: int
    missing: int  # recipes with a missing judgment (counted as not won)
    share: float
    passed: bool


def pair_name(pair: Pair) -> str:
    return f"{pair[0].value}+{pair[1].value}"


def contrast_candidates(
    tags: Mapping[int, RecipeTags], truth: Mapping[int, GroundTruthDiets], pair: Pair
) -> list[Contrast]:
    """Recipes where tags and ground truth agree that one diet of the pair holds and the other does not."""
    found: list[Contrast] = []
    for recipe_id in sorted(set(tags) & set(truth)):
        t, g = tags[recipe_id], truth[recipe_id]
        for satisfied, violated in (pair, (pair[1], pair[0])):
            holds = satisfied in t.diets and satisfied in g.diets
            clearly_broken = violated not in t.diets and violated not in g.diets and violated not in g.unknown
            if holds and clearly_broken:
                found.append(Contrast(recipe_id, satisfied, violated))
    return found


def select_contrast(
    tags: Mapping[int, RecipeTags],
    truth: Mapping[int, GroundTruthDiets],
    *,
    seed: int,
    pairs: Sequence[Pair] = PAIRS,
    n: int = PER_PAIR,
) -> dict[Pair, list[Contrast]]:
    """Up to `n` contrast recipes per pair, drawn with a fixed seed."""
    chosen: dict[Pair, list[Contrast]] = {}
    for index, pair in enumerate(pairs):
        candidates = contrast_candidates(tags, truth, pair)
        rng = random.Random(seed * 1000 + index)
        chosen[pair] = sorted(
            rng.sample(candidates, min(n, len(candidates))), key=lambda c: (c.recipe_id, c.satisfied.value)
        )
    return chosen


def evaluate(
    contrasts: Mapping[Pair, Sequence[Contrast]], confidences: Mapping[tuple[int, str], float], bound: float
) -> list[PairResult]:
    """Share of recipes per pair with P(yes | satisfied diet) > P(yes | violated diet)."""
    results: list[PairResult] = []
    for pair, items in contrasts.items():
        wins = missing = 0
        for c in items:
            high = confidences.get((c.recipe_id, f"diet:{c.satisfied.value}"))
            low = confidences.get((c.recipe_id, f"diet:{c.violated.value}"))
            if high is None or low is None:
                missing += 1
            elif high > low:
                wins += 1
        n = len(items)
        share = wins / n if n else 0.0
        results.append(PairResult(pair, n, wins, missing, share, n > 0 and share >= bound - 1e-9))
    return results


def render_report(results: Sequence[PairResult], bound: float) -> str:
    lines = [
        "# Rephrasing test (FR-031)",
        "",
        "For each pair, the share of contrast recipes where the constraint judge's P(yes) is higher for the "
        f"diet the recipe satisfies than for the one it violates. A pair passes at {bound:.2f} or more.",
        "",
        "| Pair | Recipes won | Share | Missing judgments | Result |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        name = f"{r.pair[0].value} + {r.pair[1].value}"
        lines.append(
            f"| {name} | {r.wins}/{r.n} | {r.share:.2f} | {r.missing} | {'pass' if r.passed else 'FAIL'} |"
        )
    lines.append("")
    if all(r.passed for r in results):
        lines.append(f"Every pair reaches {bound:.2f}: the judge passes the rephrasing test.")
    else:
        lines.append(
            f"At least one pair is below {bound:.2f}: the judge FAILS the rephrasing test (FR-021a applies)."
        )
    return "\n".join(lines) + "\n"


def thresholds_table(results: Sequence[PairResult], bound: float) -> dict[str, Any]:
    """The `rephrasing` table of `thresholds.toml`."""
    return {
        "bound": bound,
        "passed": all(r.passed for r in results),
        "pairs": {
            pair_name(r.pair): {
                "n": r.n,
                "wins": r.wins,
                "share": round(r.share, 4),
                "passed": r.passed,
                "missing": r.missing,
            }
            for r in results
        },
    }
