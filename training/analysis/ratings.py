"""Calibrated per-agent ratings from arena rows and the anchor ladder."""

from __future__ import annotations

import json
from typing import Mapping, Optional

import numpy as np

from ..evaluation import elo


def load_ladder(path: str) -> dict:
    """Read the ``<anchors>.fit.json`` written by ``training.evaluation.calibrate --fit``."""
    with open(path) as f:
        return json.load(f)


def rate_agent(
    role: str,
    scores: Mapping[str, tuple[float, int]],
    ladder: dict,
    n_boot: int = 100,
    rng: Optional[np.random.Generator] = None,
    prior_games: float = 1.0,
) -> dict:
    """Elo of one agent playing ``role`` from its results against anchors.

    ``scores[anchor] = (score_points, games)`` where score_points counts win 1 / draw 0.5 from the
    agent's side. The anchors and the role offset come from ``ladder`` (fixed); the rating is
    the maximum-likelihood fit with a parametric-bootstrap 95% interval. ``saturated`` flags an
    agent that took (almost) every point from the strongest anchor it met, i.e. the rating is a
    lower bound set by the ladder rather than measured."""
    rng = rng or np.random.default_rng(0)
    rows = []
    for anchor, (points, games) in scores.items():
        agent_score = points / games
        if role == "goat":
            rows.append({"goat": "agent", "tiger": anchor, "goat_score": agent_score, "games": games})
        else:
            rows.append({"goat": anchor, "tiger": "agent", "goat_score": 1.0 - agent_score, "games": games})
    fixed = {a: float(ladder["ratings"][a]) for a in scores}
    offset = float(ladder["role_offset"])
    fit = elo.fit_elo(rows, fixed=fixed, role_offset=offset, prior_games=prior_games)
    draws = []
    for _ in range(n_boot):
        resampled = []
        for r in rows:
            n = int(r["games"])
            resampled.append({**r, "goat_score": rng.binomial(n, min(1.0, max(0.0, r["goat_score"]))) / n})
        draws.append(elo.fit_elo(resampled, fixed=fixed, role_offset=offset, prior_games=prior_games)["ratings"]["agent"])
    top = max(scores, key=lambda a: fixed[a])
    pts, n = scores[top]
    return {
        "rating": fit["ratings"]["agent"],
        "ci": (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))),
        "saturated": pts / n >= 0.97,
        "strongest_anchor": top,
    }
