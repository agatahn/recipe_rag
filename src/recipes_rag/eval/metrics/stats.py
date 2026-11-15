"""Paired bootstrap, Holm correction and the G1/G2 verdicts (FR-041).

Comparisons are paired over queries with percentile intervals from a fixed number of resamples and a fixed
seed, so a recomputed report is identical (SC-007). A G holds only when its Holm-adjusted p is below alpha at
both unknown bounds and the difference has the direction recorded in the evaluation freeze.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

RESAMPLES = 10_000
SEED = 20261114
ALPHA = 0.05
BOUNDS = ("lower", "upper")

Direction = Literal["greater", "less"]
Verdict = Literal["holds", "does_not_hold", "pending"]


@dataclass(frozen=True)
class BootstrapResult:
    n: int
    mean_diff: float
    ci_low: float
    ci_high: float
    p: float  # two-sided: 2 * min(P(diff <= 0), P(diff >= 0)), at most 1
    sd_paired: float


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, *, resamples: int = RESAMPLES, seed: int = SEED
) -> BootstrapResult:
    """Bootstrap the mean of the paired differences a - b over queries."""
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("paired_bootstrap needs two non-empty arrays of the same length")
    diffs = a.astype(float) - b.astype(float)
    n = int(diffs.size)
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, n, size=(resamples, n))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min(float(np.mean(means <= 0)), float(np.mean(means >= 0))))
    return BootstrapResult(
        n=n,
        mean_diff=float(diffs.mean()),
        ci_low=float(low),
        ci_high=float(high),
        p=p,
        sd_paired=float(diffs.std(ddof=1)) if n > 1 else 0.0,
    )


def holm(p_values: Mapping[str, float], alpha: float = ALPHA) -> dict[str, float]:
    """Holm-adjusted p-values: step-down, monotone, capped at 1 (alpha is only the level they are read at)."""
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    total = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (total - rank) * p))
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}


def parse_expected(text: str, variants: tuple[str, str]) -> Direction:
    """`v1 > v0_titan` (first variant larger) or `v1 < v1_no_filter` (first variant smaller)."""
    first = variants[0]
    for symbol, direction in ((">", "greater"), ("<", "less")):
        left, found, right = text.partition(symbol)
        if found and left.strip() == first and right.strip() == variants[1]:
            return direction  # pyright: ignore[reportReturnType]
    raise ValueError(f"cannot read the expected direction of {variants} from {text!r}")


@dataclass(frozen=True)
class PrimarySpec:
    """A pre-registered comparison from `freeze.toml`: the first variant against the second."""

    id: str
    variants: tuple[str, str]
    metric: str
    expected: Direction


@dataclass(frozen=True)
class Comparison:
    id: str
    variants: tuple[str, str]
    metric: str
    expected: Direction
    bounds: Mapping[str, BootstrapResult]  # empty while pending
    p_holm: Mapping[str, float]
    verdict: Verdict


def evaluate_primaries(
    specs: Sequence[PrimarySpec],
    values: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    available: Collection[str],
    resamples: int = RESAMPLES,
    seed: int = SEED,
    alpha: float = ALPHA,
) -> list[Comparison]:
    """Test the pre-registered comparisons; `values[bound][variant][query_id]` is the per-query metric.

    `available` holds the variants of the report's own run: a variant that only a `--with` run of another
    freeze has never enters a primary comparison (FR-028a), so its G stays pending.
    """
    raw: dict[str, dict[str, BootstrapResult]] = {}
    for spec in specs:
        if not all(v in available and all(v in values.get(b, {}) for b in BOUNDS) for v in spec.variants):
            continue
        raw[spec.id] = {}
        for bound in BOUNDS:
            first, second = (values[bound][v] for v in spec.variants)
            common = sorted(set(first) & set(second))
            if not common:
                raw.pop(spec.id)
                break
            raw[spec.id][bound] = paired_bootstrap(
                np.array([first[q] for q in common]),
                np.array([second[q] for q in common]),
                resamples=resamples,
                seed=seed,
            )
    adjusted: dict[str, dict[str, float]] = {spec_id: {} for spec_id in raw}
    for bound in BOUNDS:
        corrected = holm({spec_id: bounds[bound].p for spec_id, bounds in raw.items()}, alpha)
        for spec_id, p in corrected.items():
            adjusted[spec_id][bound] = p
    found: list[Comparison] = []
    for spec in specs:
        if spec.id not in raw:
            found.append(Comparison(spec.id, spec.variants, spec.metric, spec.expected, {}, {}, "pending"))
            continue
        bounds = raw[spec.id]
        holds = all(
            adjusted[spec.id][b] < alpha
            and (bounds[b].mean_diff > 0 if spec.expected == "greater" else bounds[b].mean_diff < 0)
            for b in BOUNDS
        )
        found.append(
            Comparison(
                spec.id,
                spec.variants,
                spec.metric,
                spec.expected,
                bounds,
                adjusted[spec.id],
                "holds" if holds else "does_not_hold",
            )
        )
    return found
