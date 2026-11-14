"""The few statistics the stage-1 validation needs, with numpy only (research R7).

Wilson score intervals for proportions over recipes, a cluster bootstrap that resamples recipes (not
labels) and an accuracy weighted by inverse selection probability.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

Z_95 = 1.959963984540054


def wilson(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """The Wilson score interval for `successes` out of `n`; the whole unit interval when `n` is 0."""
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be between 0 and n, got {successes} of {n}")
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    low = 0.0 if successes == 0 else max(0.0, centre - margin)
    high = 1.0 if successes == n else min(1.0, centre + margin)
    return low, high


def weighted_accuracy(items: Sequence[tuple[bool, float]]) -> float:
    """Accuracy with weights 1 / selection probability; `items` are (correct, selection probability)."""
    if not items:
        raise ValueError("weighted_accuracy needs at least one item (got no items)")
    total = correct = 0.0
    for is_correct, probability in items:
        if not 0 < probability <= 1:
            raise ValueError(f"selection probability must be in (0, 1], got {probability}")
        weight = 1 / probability
        total += weight
        if is_correct:
            correct += weight
    return correct / total


def cluster_bootstrap[T](
    clusters: Sequence[Sequence[T]],
    statistic: Callable[[list[T]], float],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> list[float]:
    """The statistic over `n_resamples` resamples of whole clusters (recipes) with replacement."""
    if not clusters:
        raise ValueError("cluster_bootstrap needs at least one cluster (got no clusters)")
    rng = np.random.default_rng(seed)
    count = len(clusters)
    values: list[float] = []
    for _ in range(n_resamples):
        picks = rng.integers(0, count, size=count)
        values.append(statistic([item for index in picks for item in clusters[int(index)]]))
    return values


def percentile_interval(values: Sequence[float], level: float = 0.95) -> tuple[float, float]:
    """The central `level` interval of the resampled values."""
    if not values:
        raise ValueError("percentile_interval needs resamples (got no resamples)")
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(np.asarray(values, dtype=float), [tail, 100 - tail])
    return float(low), float(high)
