"""Seed-level statistics. The seed (chain) is the unit of replication: intervals are Student-t intervals over seeds."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# 97.5% quantiles of Student's t with 1..30 degrees of freedom; above 30, the Cornish-Fisher expansion in _t975
_T975 = (12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
         2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
         2.0796, 2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423)


def _t975(df: int) -> float:
    if df <= len(_T975):
        return _T975[df - 1]
    z = 1.959964
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def t_ci(values: Sequence[float], bounds: Optional[tuple[float, float]] = None) -> tuple[float, float]:
    """95% Student-t interval of the mean (degenerate for fewer than two values), cut to ``bounds`` for a quantity that
    cannot leave them, such as a rate. With four to eight seeds per experiment, a percentile bootstrap over seeds would
    give intervals that are too narrow."""
    v = np.asarray(list(values), dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0])
    half = _t975(len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    lo, hi = float(v.mean() - half), float(v.mean() + half)
    if bounds is not None:
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return lo, hi


def mean_ci(values: Sequence[float], bounds: Optional[tuple[float, float]] = None) -> tuple[float, float, float]:
    """(mean, lo, hi)."""
    v = list(values)
    lo, hi = t_ci(v, bounds)
    return (float(np.mean(v)) if v else float("nan")), lo, hi


def permutation_pvalue(a: Sequence[float], b: Sequence[float], n_perm: int = 10000,
                       rng: Optional[np.random.Generator] = None) -> float:
    """Two-sided permutation test for a difference in means."""
    a, b = np.asarray(list(a), float), np.asarray(list(b), float)
    rng = rng or np.random.default_rng(0)
    obs = abs(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        hits += abs(pooled[: len(a)].mean() - pooled[len(a):].mean()) >= obs - 1e-12
    return (hits + 1) / (n_perm + 1)
