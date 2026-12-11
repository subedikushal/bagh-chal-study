"""The paired results behind the exact-guided arm's settings: each candidate against its baseline, seed for seed.

    python -m ops.candidate_intervals [--runs results/exact-guided/candidates] [--out results/exact-guided/candidates.json]

Each candidate was trained for the same seeds as its baseline. For each role the script takes the calibrated greedy rating of every
seed in ``SEEDS`` from ``<runs>/<run>/ratings.json``, subtracts the baseline's from the candidate's seed by seed, and reports the mean
difference with a 95% t-interval (``T_95``, the two-sided value for three degrees of freedom). The rule fixed before the results:
a candidate is included if at least one role's interval lies above zero and no role's interval lies entirely below zero. The file
holds the runs, the rule and the per-seed differences, so every number in it can be recomputed from the ratings.
"""

from __future__ import annotations

import argparse
import json
import math
import os

RUNS = "results/exact-guided/candidates"
OUT = "results/exact-guided/candidates.json"
SEEDS = (100, 101, 102, 103)
ROLES = ("goat", "tiger")
MODE = "greedy"
#: Two-sided 95% t value for len(SEEDS) - 1 = 3 degrees of freedom.
T_95 = 3.18
RULE = ("A candidate is included if at least one role's 95% paired interval lies above zero and no role's interval lies "
        "entirely below zero.")

#: One entry per candidate and algorithm: the candidate's run and its baseline's run under ``RUNS``. The baseline of the PPO and A2C candidates is ``exact-teach-full``, of the AlphaZero candidates ``exact-selfplay-teach`` and of
#: MuZero's the exact potential without teaching, ``exact-selfplay``.
CANDIDATES = [
    {"id": "wide-ppo", "label": "512-wide networks", "algorithm": "ppo", "run": "exact-teach-wide", "baseline": "exact-teach-full"},
    {"id": "wide-a2c", "label": "512-wide networks", "algorithm": "a2c", "run": "exact-teach-wide", "baseline": "exact-teach-full"},
    {"id": "trap-ppo", "label": "Trap-setting pool opponent", "algorithm": "ppo", "run": "exact-teach-trap", "baseline": "exact-teach-full"},
    {"id": "trap-a2c", "label": "Trap-setting pool opponent", "algorithm": "a2c", "run": "exact-teach-trap", "baseline": "exact-teach-full"},
    {"id": "trap-selfplay-alphazero", "label": "Trap player in some of its games", "algorithm": "alphazero",
     "run": "exact-selfplay-trap", "baseline": "exact-selfplay-teach"},
    {"id": "symmetric-teaching-alphazero", "label": "Symmetric teaching", "algorithm": "alphazero",
     "run": "exact-selfplay-teach-sym", "baseline": "exact-selfplay-teach"},
    {"id": "teaching-muzero", "label": "Exact teaching", "algorithm": "muzero", "run": "exact-selfplay-teach-muzero",
     "baseline": "exact-selfplay"},
]


def ratings(runs: str, run: str, algorithm: str) -> dict[tuple[str, int], float]:
    """The greedy rating of each (role, seed) of ``algorithm`` in ``<runs>/<run>/ratings.json``."""
    with open(os.path.join(runs, run, "ratings.json")) as f:
        rows = json.load(f)
    out: dict[tuple[str, int], float] = {}
    for row in rows:
        if row["algorithm"] != algorithm or row["mode"] != MODE or row["role"] not in ROLES or row["seed"] not in SEEDS:
            continue
        key = (row["role"], int(row["seed"]))
        if key in out:
            raise ValueError(f"{run}: two {MODE} rows for {algorithm} {key[0]} seed {key[1]}")
        out[key] = float(row["rating"])
    missing = [(role, seed) for role in ROLES for seed in SEEDS if (role, seed) not in out]
    if missing:
        raise ValueError(f"{run}: no {MODE} rating of {algorithm} for {missing}")
    return out


def interval(differences: list[float]) -> dict:
    """Mean of paired differences with its 95% t-interval (sample standard deviation, ``T_95``)."""
    n = len(differences)
    mean = sum(differences) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in differences) / (n - 1))
    half = T_95 * sd / math.sqrt(n)
    return {"mean": mean, "low": mean - half, "high": mean + half}


def decide(roles: dict[str, dict]) -> tuple[bool, str]:
    """Apply ``RULE`` to the roles' intervals; the reason names the role that decided it."""
    above = [role for role in ROLES if roles[role]["low"] > 0]
    below = [role for role in ROLES if roles[role]["high"] < 0]
    if below:
        return False, f"the {below[0]}'s interval lies entirely below zero"
    if not above:
        return False, "no role above zero"
    other = [role for role in ROLES if role not in above]
    tail = f" and the {other[0]}'s spans zero" if other else ""
    return True, f"the {above[0]}'s interval lies above zero{tail}"


def build(runs: str = RUNS, candidates=None) -> dict:
    out = []
    for candidate in CANDIDATES if candidates is None else candidates:
        algorithm = candidate["algorithm"]
        trial = ratings(runs, candidate["run"], algorithm)
        base = ratings(runs, candidate["baseline"], algorithm)
        roles = {}
        for role in ROLES:
            differences = [trial[(role, seed)] - base[(role, seed)] for seed in SEEDS]
            roles[role] = {"differences": differences, **interval(differences)}
        included, reason = decide(roles)
        out.append({**candidate, "roles": roles, "included": included, "reason": reason})
    return {"seeds": list(SEEDS), "mode": MODE, "t": T_95, "rule": RULE, "candidates": out}


def dumps(data: dict) -> str:
    return json.dumps(data, indent=1) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", default=RUNS, help="directory holding the experiment runs")
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args(argv)
    data = build(args.runs)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(dumps(data))
    for c in data["candidates"]:
        cells = "  ".join(f"{role} {c['roles'][role]['mean']:+.0f} [{c['roles'][role]['low']:+.0f}, {c['roles'][role]['high']:+.0f}]"
                          for role in ROLES)
        print(f"{c['label']:42s} {c['algorithm']:10s} {cells}  {'in' if c['included'] else 'out'}: {c['reason']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
