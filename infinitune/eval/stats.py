"""Statistics used by every evaluation path.

Pure Python plus NumPy. No metric here ever invents a value: degenerate inputs
return ``None`` (or raise) rather than a plausible-looking number.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

Z95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z95) -> Optional[Tuple[float, float]]:
    """Wilson score interval for a binomial proportion; ``None`` when n == 0."""
    if n <= 0:
        return None
    if successes < 0 or successes > n:
        raise ValueError(f"successes={successes} outside [0, {n}]")
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_ci(y_true: Sequence, y_pred: Sequence, metric: Callable, draws: int = 1000,
                 seed: int = 0, alpha: float = 0.05) -> Optional[Tuple[float, float]]:
    """Percentile bootstrap CI of ``metric(y_true, y_pred)`` over rows."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        return None
    rng = np.random.default_rng(seed)
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    samples: List[float] = []
    for _ in range(draws):
        idx = rng.integers(0, n, size=n)
        try:
            v = metric(t[idx], p[idx])
        except Exception:
            continue
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            samples.append(float(v))
    if len(samples) < max(10, draws // 10):
        return None
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def mean_ci(values: Sequence[float], z: float = Z95) -> Optional[Tuple[float, float, float]]:
    """(mean, low, high) with a normal interval; ``None`` for fewer than 2 values."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size < 2:
        return None
    m = float(arr.mean())
    se = float(arr.std(ddof=1)) / math.sqrt(arr.size)
    return m, m - z * se, m + z * se


def paired_bootstrap_diff(a_correct: Sequence[int], b_correct: Sequence[int], draws: int = 2000,
                          seed: int = 0) -> Optional[dict]:
    """Paired bootstrap of mean(b) - mean(a) on identical, identically ordered rows."""
    a = np.asarray(a_correct, dtype=float)
    b = np.asarray(b_correct, dtype=float)
    if a.size == 0 or a.size != b.size:
        return None
    diff = b - a
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(draws)])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"delta": float(diff.mean()), "ci95": [float(lo), float(hi)], "n": int(a.size),
            "a_only": int(((a == 1) & (b == 0)).sum()), "b_only": int(((a == 0) & (b == 1)).sum())}


def mcnemar_exact(b_only: int, a_only: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def holm_correct(pvalues: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (order preserved)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def required_n(p: float, half_width: float, z: float = Z95) -> int:
    """Rows needed for a +/- ``half_width`` interval on a proportion near ``p``."""
    if not (0 < half_width < 1):
        raise ValueError("half_width must be in (0, 1)")
    p = min(max(p, 1e-6), 1 - 1e-6)
    return int(math.ceil(z * z * p * (1 - p) / (half_width ** 2)))


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) != len(y) or len(x) < 3:
        return None
    rx = _rank(np.asarray(x, dtype=float))
    ry = _rank(np.asarray(y, dtype=float))
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _rank(a: np.ndarray) -> np.ndarray:
    order = a.argsort(kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(a), dtype=float)
    # average ranks of ties
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks
