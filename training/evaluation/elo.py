"""Role-aware Elo (Bradley-Terry) and interval estimates.

Model: in a game between the goat-side player ``g`` and the tiger-side player
``t``, the expected score of the goat side is

    E = 1 / (1 + 10 ** (-((R_g - R_t) + delta) / 400))

``delta`` is the game's built-in role advantage (positive favours the goats).
A player *name* carries one rating: a non-learning anchor such as ``"ab3"`` is
used under the same name in both roles (its strength is defined to be
role-independent, which is what makes ``delta`` identifiable), whereas a trained
agent's goat and tiger networks are different names. Scores count win 1, draw
0.5, loss 0. The fit maximises the binomial likelihood of the observed scores
with one pseudo-game at score 0.5 per row (a weak prior that keeps perfect
scores finite).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

_K = math.log(10.0) / 400.0


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def row_from_results(goat: str, tiger: str, results: Sequence) -> dict:
    """Summarise ``GameResult``s of one matchup into an Elo row."""
    score = sum(1.0 if r.winner == "goat" else 0.5 if r.winner is None else 0.0 for r in results) / max(1, len(results))
    return {"goat": goat, "tiger": tiger, "goat_score": score, "games": len(results)}


def fit_elo(
    rows: Sequence[dict],
    fixed: Optional[dict[str, float]] = None,
    prior_games: float = 1.0,
    iters: int = 60,
    base: float = 1000.0,
    role_offset: Optional[float] = None,
) -> dict:
    """Maximum-likelihood ratings and role offset. ``fixed`` pins the scale (name -> rating);
    ``role_offset`` (goat-side advantage in Elo) pins the offset too, e.g. to rate a single agent
    against an already calibrated ladder."""
    fixed = dict(fixed or {})
    names = sorted({r["goat"] for r in rows} | {r["tiger"] for r in rows} | set(fixed))
    free = [n for n in names if n not in fixed]
    idx = {n: i for i, n in enumerate(free)}
    fit_offset = role_offset is None
    m = len(free) + (1 if fit_offset else 0)            # + role offset (last column)
    x = np.zeros((len(rows), m))
    off = np.zeros(len(rows))                           # contribution of fixed ratings
    n_games = np.array([float(r["games"]) for r in rows])
    s = np.array([(r["goat_score"] * r["games"] + 0.5 * prior_games) / (r["games"] + prior_games) for r in rows])
    w_games = n_games + prior_games
    for i, r in enumerate(rows):
        for name, sign in ((r["goat"], 1.0), (r["tiger"], -1.0)):
            if name in fixed:
                off[i] += sign * fixed[name]
            else:
                x[i, idx[name]] += sign
        if fit_offset:
            x[i, -1] = 1.0
        else:
            off[i] += role_offset
    theta = np.zeros(m)
    if not fixed:
        theta[: len(free)] = base
    ridge = 1e-6 * np.eye(m)
    for _ in range(iters):
        z = _K * (x @ theta + off)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = _K * (x.T @ (w_games * (s - p)))
        hess = (_K ** 2) * (x.T * (w_games * p * (1 - p))) @ x + ridge
        step = np.linalg.solve(hess, grad)
        theta = theta + np.clip(step, -400.0, 400.0)
        if float(np.abs(step).max()) < 1e-6:
            break
    ratings = {n: float(theta[idx[n]]) for n in free}
    ratings.update(fixed)
    if not fixed:
        mean = float(np.mean(list(ratings.values())))
        ratings = {k: v - mean + base for k, v in ratings.items()}
    return {"ratings": ratings, "role_offset": float(theta[-1]) if fit_offset else float(role_offset)}


def bootstrap_ci(
    rows: Sequence[dict],
    fixed: Optional[dict[str, float]] = None,
    n_boot: int = 200,
    rng: Optional[np.random.Generator] = None,
    alpha: float = 0.05,
    **fit_kwargs,
) -> dict[str, tuple[float, float]]:
    """Percentile intervals from a parametric bootstrap of each row's score."""
    rng = rng or np.random.default_rng(0)
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        resampled = []
        for r in rows:
            n = int(r["games"])
            wins = rng.binomial(n, min(1.0, max(0.0, r["goat_score"])))
            resampled.append({**r, "goat_score": wins / n})
        fit = fit_elo(resampled, fixed=fixed, **fit_kwargs)
        for k, v in fit["ratings"].items():
            draws.setdefault(k, []).append(v)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) for k, v in draws.items()}
