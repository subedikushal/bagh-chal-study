"""Evaluate a run's checkpoints against the anchor ladder.

    python -m training.evaluation.arena --run-dir runs/competitive/ppo/seed100 \
        --stride 4 --games 100 --modes greedy sampled --workers 8

Appends one JSON row per (checkpoint, role, mode, opponent) to ``<run-dir>/eval.jsonl``
and skips rows that already exist, so it can be re-run as a run progresses. Every agent
faces identical openings against a given anchor (the game seed depends on the role and
the opponent only), which makes cross-agent comparisons paired.
"""

from __future__ import annotations

import argparse
import json
import os
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from .agents import CheckpointRef, list_checkpoints, make_player
from .anchors import ANCHORS, make_anchor
from .play import play_match, summarize


def game_seed(role: str, opponent: str, namespace: str = "") -> int:
    identity = f"{namespace}|{role}|{opponent}" if namespace else f"{role}|{opponent}"
    return zlib.crc32(identity.encode()) & 0x7FFFFFFF


def _evaluate(task: tuple) -> dict:
    import torch

    torch.set_num_threads(1)
    ref, role, mode, opponent, games, max_plies, opening_plies = task[:7]
    namespace = task[7] if len(task) > 7 else ""
    player = make_player(ref, role, mode)
    anchor = make_anchor(opponent)
    goat, tiger = (player, anchor) if role == "goat" else (anchor, player)
    results = play_match(goat, tiger, games, seed=game_seed(role, opponent, namespace),
                         max_plies=max_plies, opening_plies=opening_plies)
    row = {
        "run": ref.run_id, "arm": ref.arm, "algorithm": ref.algorithm, "seed": ref.seed, "role": role,
        "step": ref.step, "mode": mode, "opponent": opponent,
        "goat_mask": getattr(player, "goat_mask", "legal"), "training_goat_mask": ref.goat_mask,
        "opening_namespace": namespace,
        "cpu_seconds": ref.cpu_seconds, "wall_seconds": ref.wall_seconds, "max_plies": max_plies,
        "opening_plies": opening_plies, "end_counts": dict(Counter(r.end for r in results)),
        "phase2_rate": sum(r.phase2_entry_ply is not None for r in results) / max(1, len(results)),
    }
    row.update(summarize(results, role))
    if namespace:
        from .tactical_audit import sha256_file

        row["checkpoint_sha256"] = sha256_file(ref.path)
        row["evaluator_sha256"] = sha256_file(__file__)
    if getattr(player, "check", None):
        row["check"] = dict(player.check)          # what a play-time goat mask did (players.GreedyPolicy)
    return row


def _key(row: dict) -> tuple:
    return (row["step"], row["role"], row["mode"], row["opponent"], row["games"],
            row.get("max_plies", 600), row.get("opening_plies", 4), row.get("opening_namespace", ""))


def select(refs: list[CheckpointRef], stride: int) -> list[CheckpointRef]:
    """Every ``stride``-th checkpoint of each role, always including the final one."""
    chosen = []
    for role in sorted({r.role for r in refs}):
        mine = [r for r in refs if r.role == role]
        keep = {i for i in range(len(mine)) if i % stride == 0} | {len(mine) - 1}
        chosen += [mine[i] for i in sorted(keep)]
    return chosen


def plan(
    run_dir: str,
    stride: int,
    games: int,
    anchors: list[str],
    modes: list[str],
    max_plies: int = 600,
    opening_plies: int = 4,
    out: str | None = None,
    opening_namespace: str = "",
    steps: list[int] | None = None,
) -> list[tuple]:
    """Evaluation tasks still missing from ``<run_dir>/eval.jsonl`` (or ``out``)."""
    out = out or os.path.join(run_dir, "eval.jsonl")
    done: set = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {_key(json.loads(line)) for line in f if line.strip()}
    tasks = []
    refs = list_checkpoints(run_dir)
    chosen = select(refs, stride) if steps is None else [r for r in refs if r.step in steps]
    for ref in chosen:
        roles = ("goat", "tiger") if ref.role == "both" else (ref.role,)
        for role in roles:
            for mode in modes:
                if mode.startswith("search") and ref.algorithm not in ("alphazero", "muzero"):
                    continue
                if "+" in mode and role != "goat":         # a play-time goat mask says nothing about tigers
                    continue
                for opp in anchors:
                    key = (ref.step, role, mode, opp, games, max_plies, opening_plies, opening_namespace)
                    if key not in done:
                        task = (ref, role, mode, opp, games, max_plies, opening_plies)
                        tasks.append((*task, opening_namespace) if opening_namespace else task)
    return tasks


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Evaluate checkpoints against the anchor ladder")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--final-only", action="store_true", help="evaluate the final checkpoint of each role")
    p.add_argument("--stride", type=int, default=1, help="evaluate every stride-th checkpoint (plus the final one)")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--anchors", nargs="+", default=list(ANCHORS))
    p.add_argument("--modes", nargs="+", default=["greedy", "sampled"], help="greedy | sampled | search<N>")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-plies", type=int, default=600)
    p.add_argument("--opening-plies", type=int, default=4)
    p.add_argument("--out", default=None)
    p.add_argument("--opening-namespace", default="", help="independent paired opening cohort; empty preserves historical seeds")
    args = p.parse_args(argv)
    out = args.out or os.path.join(args.run_dir, "eval.jsonl")
    steps = None
    if args.final_only:
        refs = list_checkpoints(args.run_dir)
        steps = [max(r.step for r in refs if r.role == role) for role in {r.role for r in refs}]
    tasks = plan(args.run_dir, args.stride, args.games, args.anchors, args.modes, args.max_plies, args.opening_plies,
                 out, args.opening_namespace, steps=steps)
    print(f"[arena] {len(tasks)} evaluations to run for {args.run_dir}", flush=True)
    with open(out, "a") as f:
        rows = map(_evaluate, tasks) if args.workers <= 1 else ProcessPoolExecutor(args.workers).map(_evaluate, tasks)
        for row in rows:
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
