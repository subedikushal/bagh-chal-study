"""Load arena rows and turn them into calibrated per-agent ratings."""

from __future__ import annotations

import zlib
from typing import Optional

import numpy as np

from . import ratings as rt


def _group_rng(key: tuple) -> np.random.Generator:
    """A bootstrap generator seeded from the rated player itself, so that its interval does not change when rows of other
    players are added or reordered."""
    return np.random.default_rng(zlib.crc32(repr(key).encode()))


def rate_rows(rows: list[dict], ladder: dict, n_boot: int = 100, rng: Optional[np.random.Generator] = None,
              only: Optional[set] = None, exclude: Optional[dict] = None,
              n_boot_reference: Optional[int] = None) -> list[dict]:
    """One calibrated rating per (run, role, step, mode). When an anchor was played more than once
    (e.g. a 50-game curve pass and a 200-game final pass), the row with the most games is used.
    ``only`` restricts the ladder to a subset of anchors (e.g. the held-out ones); ``exclude`` maps an arm to
    anchors that must not be used for it (e.g. the anchors an arm trained against). Each player's bootstrap has its own
    generator seeded from the player (``rng`` overrides it with one shared generator). The reference players, whose
    game-bootstrap interval is the only interval they have, use ``n_boot_reference`` draws (default ``n_boot``)."""
    groups: dict[tuple, dict[str, dict]] = {}
    for r in rows:
        if r["opponent"] not in ladder["ratings"]:
            continue
        if only is not None and r["opponent"] not in only:
            continue
        if exclude and r["opponent"] in exclude.get(r["arm"], ()):
            continue
        key = (r["run"], r["arm"], r["algorithm"], r["seed"], r["role"], r["step"], r["mode"])
        best = groups.setdefault(key, {})
        if r["opponent"] not in best or r["games"] > best[r["opponent"]]["games"]:
            best[r["opponent"]] = r
    out = []
    for (run, arm, algorithm, seed, role, step, mode), by_opp in groups.items():
        scores = {a: (v["wins"] + 0.5 * v["draws"], v["games"]) for a, v in by_opp.items()}
        draws = n_boot_reference if (arm == "reference" and n_boot_reference) else n_boot
        res = rt.rate_agent(role, scores, ladder, n_boot=draws,
                            rng=rng or _group_rng((run, arm, algorithm, seed, role, step, mode)))
        any_row = next(iter(by_opp.values()))
        out.append({
            "run": run, "arm": arm, "algorithm": algorithm, "seed": seed, "role": role, "step": step, "mode": mode,
            "decisions": any_row.get("decisions", step), "rating": res["rating"], "ci_lo": res["ci"][0], "ci_hi": res["ci"][1], "saturated": res["saturated"],
            "n_anchors": len(scores), "cpu_seconds": any_row.get("cpu_seconds"), "wall_seconds": any_row.get("wall_seconds"),
        })
    return sorted(out, key=lambda r: (r["arm"], r["algorithm"], r["role"], r["seed"], r["step"]))
