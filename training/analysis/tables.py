"""Tables from the rating table (``collect.rate_rows``). All intervals are Student-t intervals over seeds."""

from __future__ import annotations

import numpy as np

from .stats import mean_ci

ALGO_ORDER = ("a2c", "ppo", "alphazero", "muzero")


def _select(ratings: list[dict], arm: str, mode: str) -> list[dict]:
    return [r for r in ratings if r["arm"] == arm and r["mode"] == mode]


def _finals(ratings: list[dict], arm: str, mode: str) -> dict[tuple, dict]:
    """(algorithm, role, seed) -> the rating at the last evaluated step."""
    best: dict[tuple, dict] = {}
    for r in _select(ratings, arm, mode):
        k = (r["algorithm"], r["role"], r["seed"])
        if k not in best or r["step"] > best[k]["step"]:
            best[k] = r
    return best


def _order(a: str) -> int:
    return ALGO_ORDER.index(a) if a in ALGO_ORDER else len(ALGO_ORDER)


def final_table(ratings: list[dict], arm: str, mode: str = "greedy") -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for (algo, role, _seed), r in _finals(ratings, arm, mode).items():
        groups.setdefault((algo, role), []).append(r)
    rows = []
    for (algo, role), rs in groups.items():
        m, lo, hi = mean_ci([r["rating"] for r in rs])
        rows.append({"algorithm": algo, "role": role, "mean": m, "ci_lo": lo, "ci_hi": hi, "n_seeds": len(rs),
                     "saturated": sum(r["saturated"] for r in rs), "final_step": int(np.median([r["step"] for r in rs]))})
    return sorted(rows, key=lambda r: (_order(r["algorithm"]), r["role"]))
