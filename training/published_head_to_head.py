"""Compute the 4x4 head-to-head matrix of the four published exact-guided networks (best published goat vs best published tiger).

Plays 200 paired seeded games per (goat, tiger) cell under the campaign evaluation protocol (greedy play, 4 random
opening plies, max 600 plies, threefold repetition draw) and writes ``results/exact-guided/head-to-head.json``.

    python -m training.published_head_to_head --workers 16
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import goat_safety_eval as gse
from .goat_safety_finetune import ALGORITHMS, PUBLISHED

PUBLISHED_ROOT = "runs/exact-guided-published"
OUT_JSON = "results/exact-guided/head-to-head.json"
NAMESPACE = "published-h2h"
GAMES = 200
CHUNK = 25


def _run_dir(root: str, algo: str) -> str:
    return os.path.join(root, algo, f"seed{PUBLISHED[algo]}")


def _cell_task(task: tuple) -> tuple:
    goat_algo, tiger_algo, root, start, n = task
    from .evaluation.agents import make_player
    from .evaluation.arena import game_seed
    from .evaluation.play import play_game
    goat = make_player(gse._final(_run_dir(root, goat_algo), "goat"), "goat", "greedy")
    tiger = make_player(gse._final(_run_dir(root, tiger_algo), "tiger"), "tiger", "greedy")
    seed = game_seed("goat", f"h2h-{goat_algo}-vs-{tiger_algo}", NAMESPACE)
    scores, captures, plies = [], [], []
    wins = draws = losses = 0
    for i in range(start, start + n):
        r = play_game(goat, tiger, seed=seed * 1_000_003 + i, max_plies=600, opening_plies=4)
        if r.winner == "goat":
            wins += 1
            scores.append(1.0)
        elif r.winner is None:
            draws += 1
            scores.append(0.5)
        else:
            losses += 1
            scores.append(0.0)
        captures.append(r.captures)
        plies.append(r.plies)
    return (goat_algo, tiger_algo), {"wins": wins, "draws": draws, "losses": losses,
                                     "scores": scores, "captures": captures, "plies": plies}


def evaluate(root: str = PUBLISHED_ROOT, games: int = GAMES, workers: int = 16) -> dict:
    tasks = [(g, t, root, start, min(CHUNK, games - start))
             for g in ALGORITHMS for t in ALGORITHMS for start in range(0, games, CHUNK)]
    agg: dict = {}
    with ProcessPoolExecutor(workers) as pool:
        for key, part in pool.map(_cell_task, tasks):
            cell = agg.setdefault(key, {"wins": 0, "draws": 0, "losses": 0, "scores": [], "captures": [], "plies": []})
            for k in ("wins", "draws", "losses"):
                cell[k] += part[k]
            for k in ("scores", "captures", "plies"):
                cell[k].extend(part[k])

    matrix: dict = {}
    for g in ALGORITHMS:
        matrix[g] = {}
        for t in ALGORITHMS:
            c = agg[(g, t)]
            n = len(c["scores"])
            matrix[g][t] = {
                "games": n,
                "goat_wins": c["wins"],
                "draws": c["draws"],
                "tiger_wins": c["losses"],
                "goat_score": round(float(np.mean(c["scores"])), 4),
                "tiger_score": round(1.0 - float(np.mean(c["scores"])), 4),
                "mean_captures": round(float(np.mean(c["captures"])), 2),
                "mean_plies": round(float(np.mean(c["plies"])), 1),
            }

    hashes = {
        a: {role: gse.sha256(gse._final(_run_dir(root, a), role).path) for role in ("goat", "tiger")}
        for a in ALGORITHMS
    }
    return {
        "generated_by": "python -m training.published_head_to_head",
        "protocol": {
            "games_per_cell": games,
            "opening_plies": 4,
            "max_plies": 600,
            "namespace": NAMESPACE,
            "mode": "greedy",
        },
        "algorithms": list(ALGORITHMS),
        "seeds": dict(PUBLISHED),
        "checkpoints_sha256": hashes,
        "matrix": matrix,
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=PUBLISHED_ROOT)
    p.add_argument("--games", type=int, default=GAMES)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", default=OUT_JSON)
    args = p.parse_args(argv)
    data = evaluate(root=args.root, games=args.games, workers=args.workers)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    print(f"wrote {args.out}")
    header = f"{'Goat \\ Tiger':<12} | " + " | ".join(f"{t:^17}" for t in ALGORITHMS)
    print(header)
    print("-" * len(header))
    for g in ALGORITHMS:
        row = []
        for t in ALGORITHMS:
            c = data["matrix"][g][t]
            row.append(f"{c['goat_score']:.2f} ({c['goat_wins']:>2}/{c['draws']:>3}/{c['tiger_wins']:>2})")
        print(f"{g:<12} | " + " | ".join(row))


if __name__ == "__main__":
    main()
