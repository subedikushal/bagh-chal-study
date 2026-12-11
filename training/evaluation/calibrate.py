"""Calibrate the anchor ladder: a full round robin (every goat anchor vs every tiger anchor).

    python -m training.evaluation.calibrate --games 200 --workers 8 --out runs/anchors.jsonl
    python -m training.evaluation.calibrate --fit runs/anchors.jsonl

The fit fixes ``random`` at Elo 0 and estimates every other anchor plus the role offset
(anchors are role-independent by definition, see ``elo``); it prints and writes
``<out>.fit.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from .anchors import ANCHORS, make_anchor
from .elo import bootstrap_ci, fit_elo, wilson
from .play import play_match


def _cell(task: tuple) -> dict:
    goat, tiger, games, max_plies, opening_plies = task
    from .arena import game_seed

    results = play_match(make_anchor(goat), make_anchor(tiger), games, seed=game_seed(goat, tiger),
                         max_plies=max_plies, opening_plies=opening_plies)
    wins = sum(r.winner == "goat" for r in results)
    losses = sum(r.winner == "tiger" for r in results)
    draws = len(results) - wins - losses
    return {
        "goat": goat, "tiger": tiger, "games": len(results), "goat_wins": wins, "tiger_wins": losses, "draws": draws,
        "goat_score": (wins + 0.5 * draws) / max(1, len(results)),
        "plies_mean": sum(r.plies for r in results) / max(1, len(results)),
        "end_counts": dict(Counter(r.end for r in results)),
    }


def fit_ladder(rows: list[dict], n_boot: int = 200) -> dict:
    fit = fit_elo(rows, fixed={"random": 0.0})
    ci = bootstrap_ci(rows, fixed={"random": 0.0}, n_boot=n_boot)
    return {"ratings": fit["ratings"], "role_offset": fit["role_offset"], "ci95": ci}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--deep-games", type=int, default=100, help="games for cells involving a depth >= 5 anchor")
    p.add_argument("--anchors", nargs="+", default=list(ANCHORS))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-plies", type=int, default=600)
    p.add_argument("--opening-plies", type=int, default=4)
    p.add_argument("--out", default="runs/anchors.jsonl")
    p.add_argument("--fit", default=None, help="only fit an existing rows file")
    args = p.parse_args(argv)
    if args.fit:
        rows = [json.loads(line) for line in open(args.fit)]
        result = fit_ladder(rows)
        with open(args.fit + ".fit.json", "w") as f:
            json.dump(result, f, indent=2)
        for k, v in sorted(result["ratings"].items(), key=lambda kv: kv[1]):
            lo, hi = result["ci95"].get(k, (v, v))
            print(f"{k:8s} {v:8.1f}  [{lo:7.1f}, {hi:7.1f}]")
        print(f"role offset (goat side): {result['role_offset']:+.1f}")
        return
    done = set()
    if os.path.exists(args.out):
        done = {(json.loads(line)["goat"], json.loads(line)["tiger"]) for line in open(args.out)}
    deep = {a for a in args.anchors if a.startswith("ab") and int(a[2:]) >= 5}
    tasks = [
        (g, t, args.deep_games if (g in deep or t in deep) else args.games, args.max_plies, args.opening_plies)
        for g in args.anchors for t in args.anchors if (g, t) not in done
    ]
    tasks.sort(key=lambda x: -x[2])  # not a load balancer, just a stable order
    print(f"[calibrate] {len(tasks)} cells", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a") as f:
        rows = map(_cell, tasks) if args.workers <= 1 else ProcessPoolExecutor(args.workers).map(_cell, tasks)
        for row in rows:
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"  {row['goat']:>6s} (goat) vs {row['tiger']:<6s} (tiger): goat score {row['goat_score']:.2f} "
                  f"W/L/D {row['goat_wins']}/{row['tiger_wins']}/{row['draws']}  plies {row['plies_mean']:.0f}", flush=True)
    print("[calibrate] done; fit with --fit", args.out, flush=True)


if __name__ == "__main__":
    main()
