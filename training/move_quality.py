"""A ladder-free measure of play quality: on a fixed set of positions where some legal move gives up value, how often does a
network's greedy move drop the exact result class (win, draw or loss)?

    python -m training.move_quality eval results/move-quality/goat.json.gz goat <checkpoint.pt> [<checkpoint.pt> ...]

The position sets (``results/move-quality/{goat,tiger}.json.gz``) hold 1,000 positions per stage for the role to move: placement
with 0-9, 10-15 and 16-19 goats placed, and movement. Each position comes with its legal moves and the exact class of each move
(+1 win, 0 draw, -1 loss for the mover), so this measure needs neither the solver nor the value fit. The sets were sampled once,
during the development of the arm with the solver, from games of the exact-score player, uniform and softened samplers, the
trap-setting player and alpha-beta players, on game seeds that no training or rating uses; early-placement classes come from
the fitted placement values and are therefore approximate. ``eval`` prints, for each checkpoint, the drop rate per stage and
overall (the stages weighted equally) with a 95% binomial interval; ``training.goat_safety_eval``, ``training.goat_lesson2_eval``
and ``training.tiger_lesson_eval`` read these lines.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .baghchal import rules

STAGES = ("place 0-9", "place 10-15", "place 16-19", "movement")
POSITIONS = {"goat": "results/move-quality/goat.json.gz", "tiger": "results/move-quality/tiger.json.gz"}


def stage(state: rules.GameState) -> str:
    if state.phase != "placement":
        return "movement"
    placed = state.goats_placed_total
    return "place 0-9" if placed < 10 else "place 10-15" if placed < 16 else "place 16-19"


def state_record(state: rules.GameState) -> dict:
    return {"occupancy": state.occupancy, "pieces": {k: list(v) for k, v in state.pieces.items()}, "current": state.current,
            "phase": state.phase, "goats_placed_total": state.goats_placed_total, "goats_captured": state.goats_captured,
            "status": state.status, "move_number": state.move_number}


def state_from_record(record: dict) -> rules.GameState:
    return rules.GameState(occupancy=[list(row) for row in record["occupancy"]],
                           pieces={k: (v[0], int(v[1]), int(v[2])) for k, v in record["pieces"].items()},
                           current=record["current"], phase=record["phase"], goats_placed_total=record["goats_placed_total"],
                           goats_captured=record["goats_captured"], status=record["status"], move_number=record["move_number"])


def load_positions(path: str) -> tuple[str, list[tuple[rules.GameState, list[int], np.ndarray]]]:
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    return data["role"], [(state_from_record(p["state"]), list(p["legal"]), np.asarray(p["classes"], dtype=np.int64))
                          for p in data["positions"]]


def save_positions(path: str, role: str, positions) -> None:
    """Write a position set; gzip's timestamp is zero, so the same positions give the same bytes."""
    data = {"role": role, "stages": list(STAGES),
            "positions": [{"state": state_record(s), "legal": [int(a) for a in legal], "classes": [int(c) for c in classes]}
                          for s, legal, classes in positions]}
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        f.write(json.dumps(data, separators=(",", ":")).encode())


def _policy(path: str, role: str):
    from .evaluation.agents import list_checkpoints, make_player
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    ref = next(r for r in list_checkpoints(run_dir) if os.path.abspath(r.path) == os.path.abspath(path))
    player = make_player(ref, role, "greedy")
    rng = np.random.default_rng(0)
    return lambda state, legal: int(player.act(state, legal, rng))


def _eval_task(task) -> tuple[str, dict]:
    import torch
    torch.set_num_threads(1)
    path, role, positions_path = task
    _, positions = load_positions(positions_path)
    act = _policy(path, role)
    counts = {st: [0, 0] for st in STAGES}
    for state, legal, classes in positions:
        action = act(state, legal)
        counts[stage(state)][0] += 1
        counts[stage(state)][1] += int(classes[legal.index(action)] < classes.max())
    return path, counts


def line(path: str, counts: dict) -> str:
    rates = [counts[st][1] / max(counts[st][0], 1) for st in STAGES]
    n_all = sum(counts[st][0] for st in STAGES)
    mean = float(np.mean(rates))
    half = 1.96 * (mean * (1 - mean) / max(n_all, 1)) ** 0.5
    parts = ", ".join(f"{st} {100 * r:4.1f}%" for st, r in zip(STAGES, rates))
    return f"{path}: drop {100 * mean:.1f}% [+-{100 * half:.1f}]  ({parts})"


def evaluate(positions_path: str, role: str, paths: list[str], workers: int = 12) -> None:
    stored_role, _ = load_positions(positions_path)
    if stored_role != role:
        raise ValueError(f"{positions_path} holds {stored_role} positions, not {role} positions")
    with ProcessPoolExecutor(min(workers, len(paths))) as pool:
        for path, counts in pool.map(_eval_task, [(p, role, positions_path) for p in paths]):
            print(line(path, counts), flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Class-drop rate of greedy networks on the fixed position sets")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("eval")
    e.add_argument("positions")
    e.add_argument("role", choices=("goat", "tiger"))
    e.add_argument("checkpoints", nargs="+")
    e.add_argument("--workers", type=int, default=12)
    args = p.parse_args(argv)
    evaluate(args.positions, args.role, args.checkpoints, args.workers)


if __name__ == "__main__":
    main()
