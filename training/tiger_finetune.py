"""Targeted fine-tune of a published exact-guided tiger network to eliminate late-placement traps, trap captures,
missed 2-ply forks and repetition draws in winning movement positions.

Starts from the published run directory (``runs/exact-guided-published/<algo>/seed<N>``, whose tiger is the arm's
original tiger and whose goat is the published lesson-2 goat), trains only the tiger policy, and copies the published
goat checkpoint unchanged byte for byte. The output directory is in the published per-role checkpoint format
(``goat_step<step>.pt`` and ``tiger_step<step>.pt`` plus ``manifest.json``).

    python -m training.tiger_finetune --algorithm ppo --workers 10
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import shutil
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch

from .algorithms import common
from .baghchal import encoding, rules
from .evaluation.anchors import ANCHORS
from .goat_safety_finetune import (
    ACT,
    ACT_INV_T,
    ALGORITHMS,
    OBS_INV_T,
    PUBLISHED,
    UNIFORM_BELOW,
    EpsilonGreedy,
    cross_entropy,
    final_step,
    game_plan,
    is_heldout,
    kl_to_original,
    policy_logits,
    sha256_file,
    target_distribution,
    trainable,
    write_checkpoint,
)

ARM = "exact-guided-tiger1"
DEFAULT_RUNS = "runs/exact-guided-published"
DEFAULT_OUT = "runs/exact-guided-tiger1"
WEIGHTS_FROM = ("start", "current")
TIERS = ("win_dtm", "draw_fork", "class_best")

#: Training-legal goat opponents (never rating anchors ab1-ab6).
TIGER_OPPONENTS = (
    "published-ppo",
    "published-a2c",
    "published-alphazero",
    "published-muzero",
    "exact-greedy-e0",
    "exact-trap-e0",
    "exact-greedy",
    "exact-trap",
    "exact-noisy",
    "random",
)
#: 40% published Lesson-2 goats, 35% exact-score goats, 25% noisier/weaker goats.
TIGER_MIX = (
    ("published-ppo", 0.075),
    ("published-a2c", 0.075),
    ("published-alphazero", 0.125),
    ("published-muzero", 0.125),
    ("exact-greedy-e0", 0.075),
    ("exact-trap-e0", 0.125),
    ("exact-greedy", 0.075),
    ("exact-trap", 0.075),
    ("exact-noisy", 0.150),
    ("random", 0.100),
)


@dataclass(frozen=True)
class Settings:
    algorithm: str
    seed: int
    runs: str = DEFAULT_RUNS
    out: str = DEFAULT_OUT
    rounds: int = 3
    games_per_round: int = 4000
    epochs: int = 30
    lr: float = 1e-3
    batch_size: int = 256
    heavy_weight: float = 8.0
    miss_weight: float = 4.0
    symmetric: bool = True
    margin: float = 0.02
    win_margin: float = 0.0005
    epsilon: float = 0.1
    published_epsilon: float = 0.05
    exact_epsilon: float = 0.1
    noisy_epsilon: float = 0.3
    heldout: float = 0.1
    max_plies: int = 600
    rng_seed: int = 0
    workers: int = 10
    threads: int = 1
    opponents: tuple = tuple(name for name, _ in TIGER_MIX)
    opponent_weights: Optional[tuple] = tuple(w for _, w in TIGER_MIX)
    opening_plies: tuple = (0, 2, 4)
    published: dict = field(default_factory=lambda: dict(PUBLISHED))
    chunk_games: int = 8
    chunk_states: int = 128
    weights_from: str = "current"
    opponent_runs: Optional[str] = None

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")
        check_opponents(self.opponents)
        if self.opponent_weights is not None and (
            len(self.opponent_weights) != len(self.opponents)
            or min(self.opponent_weights) < 0
            or sum(self.opponent_weights) <= 0
        ):
            raise ValueError("opponent weights must be nonnegative, not all zero, one per opponent")
        if not self.opening_plies or min(self.opening_plies) < 0:
            raise ValueError("opening plies must be a nonempty list of nonnegative numbers")
        if self.weights_from not in WEIGHTS_FROM:
            raise ValueError(f"weights_from must be one of {WEIGHTS_FROM}")
        if self.rounds < 1 or self.games_per_round < 1 or self.epochs < 1:
            raise ValueError("rounds, games per round and epochs must be positive")
        if not 0 <= self.heldout < 1 or not 0 <= self.epsilon <= 1:
            raise ValueError("held-out fraction must lie in [0, 1) and epsilon in [0, 1]")

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out, self.algorithm, f"seed{self.seed}")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["opponents"] = list(self.opponents)
        d["opening_plies"] = list(self.opening_plies)
        d["opponent_weights"] = None if self.opponent_weights is None else list(self.opponent_weights)
        return d


def check_opponents(names: Sequence[str]) -> None:
    """Only training-legal goat opponents are allowed: never rating anchors ab1-ab6."""
    for name in names:
        if name not in TIGER_OPPONENTS:
            raise ValueError(f"unknown training goat opponent {name!r}; choose from {TIGER_OPPONENTS}")
        if name in ANCHORS and name != "random" or re.fullmatch(r"ab\d+r?", name):
            raise ValueError(f"{name!r} is a rating anchor and must never generate training positions")


# ----------------------------------------------------------------------------------------------------------------------
# targets (pure functions of a tiger position and the exact score)


def is_capture_action(action: int) -> bool:
    return encoding.decode_action(int(action)).kind == "capture"


def creates_tiger_fork(state, action: int) -> bool:
    """True if ``action`` is a non-capture tiger move after which every legal goat reply leaves a tiger capture."""
    if is_capture_action(action):
        return False
    child = encoding.apply_encoded_action(state, int(action))
    if child.status != "playing" or child.current != "goat":
        return False
    goat_legal = encoding.get_legal_action_ids(child)
    if not goat_legal:
        return False
    for ga in goat_legal:
        after_g = encoding.apply_encoded_action(child, int(ga))
        if after_g.status != "playing":
            return False
        if not any(m.kind == "capture" for m in rules.all_legal_moves(after_g)):
            return False
    return True


def tiger_allowed(
    legal: np.ndarray,
    classes: np.ndarray,
    captures: np.ndarray,
    forks: np.ndarray,
    scores: np.ndarray,
    *,
    is_movement: bool,
    margin: float = 0.02,
    win_margin: float = 0.0005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """(C, fork_keep, allowed, tier, best_class) for a tiger decision from per-move arrays over the action space.

    ``classes`` are the goats' result classes (-1 tiger win, 0 draw, +1 goat win), so the tiger minimises ``classes``
    and maximises ``scores`` (the tiger's mover score). Priorities:
    1. Keep the best exact result class (C).
    2. When winning in movement (``best_class == -1`` and ``is_movement``), keep moves within ``win_margin`` of the best
       score (strictly minimal DTM, and strictly immediate winning 5th captures when available).
    3. Otherwise: when drawn (``best_class == 0``), no capture is in C, and some move in C creates a 2-ply tiger fork,
       restrict the pool to those fork-creating moves; then keep moves within ``margin`` of the best score in the pool.
    """
    legal = np.asarray(legal, dtype=bool)
    if not legal.any():
        raise ValueError("a tiger decision needs a legal move")
    classes = np.asarray(classes)
    captures = np.asarray(captures, dtype=bool)
    forks = np.asarray(forks, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    best_cls = int(classes[legal].min())
    keep = legal & (classes == best_cls)
    fork_keep = keep & forks & ~captures
    if best_cls == -1 and is_movement:
        pool = keep
        allowed = pool & (scores >= scores[pool].max() - win_margin)
        tier = 0
    elif best_cls == 0 and not (keep & captures).any() and fork_keep.any():
        pool = fork_keep
        allowed = pool & (scores >= scores[pool].max() - margin)
        tier = 1
    else:
        pool = keep
        allowed = pool & (scores >= scores[pool].max() - margin)
        tier = 2
    return keep, fork_keep, allowed, tier, best_cls


def tiger_labels(state, legal_mask: np.ndarray, score, margin: float = 0.02, win_margin: float = 0.0005) -> dict:
    """Labels of a live tiger decision: legal, captures, keep (C), fork_keep, allowed (T), tier, best_class, stage flags."""
    legal_mask = np.asarray(legal_mask, dtype=bool)
    ids = np.flatnonzero(legal_mask)
    captures = np.zeros(len(legal_mask), dtype=bool)
    classes = np.zeros(len(legal_mask), dtype=int)
    for a in ids:
        captures[a] = is_capture_action(int(a))
        classes[a] = score.result_class(encoding.apply_encoded_action(state, int(a)))
    scores = np.zeros(len(legal_mask), dtype=float)
    scores[ids] = np.asarray(score.mover_scores(state, ids), dtype=float)
    best_cls = int(classes[ids].min())
    keep_prelim = legal_mask & (classes == best_cls)
    forks = np.zeros(len(legal_mask), dtype=bool)
    # Only need 2-ply fork checks when drawn and no class-keeping capture exists
    if best_cls == 0 and not (keep_prelim & captures).any():
        for a in np.flatnonzero(keep_prelim & ~captures):
            forks[a] = creates_tiger_fork(state, int(a))
    is_movement = state.phase == "movement"
    keep, fork_keep, allowed, tier, best_cls = tiger_allowed(
        legal_mask, classes, captures, forks, scores, is_movement=is_movement, margin=margin, win_margin=win_margin
    )
    late_stage = bool(is_movement or state.goats_placed_total >= 14)
    win_cap5 = bool(state.goats_captured == 4 and (legal_mask & captures).any())
    has_fork_choice = bool(best_cls == 0 and not (keep & captures).any() and fork_keep.any())
    return {
        "legal": legal_mask,
        "captures": captures,
        "keep": keep,
        "fork_keep": fork_keep,
        "allowed": allowed,
        "tier": tier,
        "best_class": best_cls,
        "is_movement": is_movement,
        "late_stage": late_stage,
        "win_cap5": win_cap5,
        "has_fork_choice": has_fork_choice,
    }


# ----------------------------------------------------------------------------------------------------------------------
# opponents and collection


_WORKER: dict = {}


def _score(factory):
    if "score" not in _WORKER:
        _WORKER["score"] = factory()
    return _WORKER["score"]


def make_opponent(name: str, settings: Settings, score_factory):
    check_opponents([name])
    if name == "random":
        from .baghchal.opponents import RandomOpponent
        return RandomOpponent()
    if name == "exact-noisy":
        from .exact_players import ExactScorePlayer
        return ExactScorePlayer(_score(score_factory), epsilon=settings.noisy_epsilon, mode="greedy")
    if name.startswith("exact-"):
        from .exact_players import ExactScorePlayer
        _, mode, *tag = name.split("-")
        return ExactScorePlayer(_score(score_factory), epsilon=0.0 if tag == ["e0"] else settings.exact_epsilon, mode=mode)
    from .evaluation.agents import list_checkpoints, make_player
    algo = name.split("-", 1)[1]
    run_dir = os.path.join(settings.opponent_runs or settings.runs, algo, f"seed{settings.published[algo]}")
    ref = max((r for r in list_checkpoints(run_dir) if r.role in ("goat", "both")), key=lambda r: r.step)
    base = make_player(ref, "goat", "greedy")
    return EpsilonGreedy(base, settings.published_epsilon) if settings.published_epsilon > 0 else base


def _tiger_player(path: str, epsilon: float):
    from .evaluation.players import GreedyPolicy
    return EpsilonGreedy(GreedyPolicy(common.load_checkpoint(path).policy, "tiger"), epsilon)


def _init_worker() -> None:
    torch.set_num_threads(1)


def _collect_task(task: tuple) -> dict:
    from .evaluation.play import play_game
    settings, score_factory, path, opponent, seeds = task
    start = time.process_time()
    key = ("opp", opponent)
    if key not in _WORKER:
        _WORKER[key] = make_opponent(opponent, settings, score_factory)
    goat, tiger = _WORKER[key], _tiger_player(path, settings.epsilon)
    states: dict = {}
    counts: Counter = Counter()
    for seed, opening in seeds:
        result = play_game(goat, tiger, seed=seed, opening_plies=opening, max_plies=settings.max_plies, trace=True)
        counts["games"] += 1
        counts["plies"] += result.plies
        counts["captures"] += result.captures
        counts["tiger_won" if result.winner == "tiger" else "tiger_lost" if result.winner == "goat" else "drawn"] += 1
        for mover, state, _ in result.trace:
            if mover != "tiger":
                continue
            counts["tiger_decisions"] += 1
            states.setdefault(("tiger", encoding.encode_state(state).tobytes()), state)
    return {"states": states, "counts": counts, "opponent": opponent, "cpu": time.process_time() - start}


def _label_task(task: tuple) -> dict:
    states, margin, win_margin, score_factory = task
    start = time.process_time()
    score = _score(score_factory)
    out = []
    for state in states:
        legal = encoding.get_legal_action_mask(state).astype(bool)
        out.append(tiger_labels(state, legal, score, margin=margin, win_margin=win_margin))
    return {"labels": out, "cpu": time.process_time() - start}


def _map(pool, fn, tasks):
    return list(map(fn, tasks)) if pool is None else list(pool.map(fn, tasks))


# ----------------------------------------------------------------------------------------------------------------------
# dataset, flags, weights and metrics


STACK_COLS = ("obs", "legal", "captures", "keep", "fork_keep", "allowed")
SCALAR_COLS = ("tier", "best_class", "is_movement", "late_stage", "win_cap5", "has_fork_choice", "round", "heldout")


class TigerStateSet:
    def __init__(self) -> None:
        self.keys: set = set()
        self.cols: dict = {name: [] for name in (*STACK_COLS, *SCALAR_COLS)}

    def __len__(self) -> int:
        return len(self.cols["round"])

    def add(self, key, obs: np.ndarray, label: dict, rnd: int, heldout: bool) -> None:
        self.keys.add(key)
        self.cols["obs"].append(obs)
        for name in ("legal", "captures", "keep", "fork_keep", "allowed", "tier", "best_class",
                     "is_movement", "late_stage", "win_cap5", "has_fork_choice"):
            self.cols[name].append(label[name])
        self.cols["round"].append(rnd)
        self.cols["heldout"].append(heldout)

    def arrays(self) -> dict:
        return {name: np.stack(v) if name in STACK_COLS else np.array(v) for name, v in self.cols.items()}


def tiger_flags(logits: torch.Tensor, a: dict) -> dict:
    legal = torch.from_numpy(a["legal"])
    arg = logits.masked_fill(~legal, -torch.inf).argmax(dim=1).numpy()
    rows = np.arange(len(arg))
    outside_c = ~a["keep"][rows, arg]
    late_outside_c = outside_c & a["late_stage"]
    trap_capture = outside_c & a["captures"][rows, arg]
    missed_win_cap5 = a["win_cap5"] & ~a["captures"][rows, arg]
    win_mov = (a["best_class"] == -1) & a["is_movement"]
    win_dtm_miss = win_mov & ~a["allowed"][rows, arg]
    fork_miss = a["has_fork_choice"] & ~a["fork_keep"][rows, arg]
    outside_t = ~a["allowed"][rows, arg]
    return {
        "outside_c": outside_c,
        "late_outside_c": late_outside_c,
        "trap_capture": trap_capture,
        "missed_win_cap5": missed_win_cap5,
        "win_mov": win_mov,
        "win_dtm_miss": win_dtm_miss,
        "fork_miss": fork_miss,
        "outside_t": outside_t,
    }


def state_weights(net: torch.nn.Module, a: dict, settings: Settings) -> np.ndarray:
    f = tiger_flags(policy_logits(net, a["obs"]), a)
    heavy = f["late_outside_c"] | f["trap_capture"] | f["missed_win_cap5"]
    medium = f["outside_c"] | f["win_dtm_miss"] | f["fork_miss"]
    return np.maximum.reduce([
        np.ones(len(heavy)),
        np.where(medium, settings.miss_weight, 1.0),
        np.where(heavy, settings.heavy_weight, 1.0),
    ])


def uniform_fallbacks(policy0: torch.nn.Module, a: dict) -> int:
    legal = torch.from_numpy(a["legal"])
    p0 = torch.softmax(policy_logits(policy0, a["obs"]).double().masked_fill(~legal, -torch.inf), dim=1)
    return int(((p0 * torch.from_numpy(a["allowed"])).sum(dim=1) < UNIFORM_BELOW).sum())


def tiger_metrics(policy0: torch.nn.Module, policy: torch.nn.Module, a: dict, select: np.ndarray) -> dict:
    sub = {k: v[select] for k, v in a.items()}
    out: dict = {"states": int(select.sum())}
    if not select.any():
        return out
    legal = torch.from_numpy(sub["legal"])
    l0, l1 = policy_logits(policy0, sub["obs"]), policy_logits(policy, sub["obs"])
    out["kl_tiger"] = float(kl_to_original(l0, l1, legal).mean())
    choice = (sub["keep"] != sub["legal"]).any(axis=1)
    late_choice = choice & sub["late_stage"]
    has_trap_cap = (sub["captures"] & ~sub["keep"]).any(axis=1)
    has_fork = sub["has_fork_choice"]
    win_mov = (sub["best_class"] == -1) & sub["is_movement"]
    for tag, logits in (("original", l0), ("", l1)):
        f = tiger_flags(logits, sub)
        key = lambda name: f"{tag}_{name}" if tag else name
        out[key("outside_c_rate")] = float(f["outside_c"].mean())
        out[key("outside_c_with_choice")] = float(f["outside_c"][choice].mean()) if choice.any() else None
        out[key("late_outside_c_with_choice")] = float(f["outside_c"][late_choice].mean()) if late_choice.any() else None
        out[key("trap_capture_rate")] = float(f["trap_capture"][has_trap_cap].mean()) if has_trap_cap.any() else None
        out[key("missed_win_cap5")] = int(f["missed_win_cap5"].sum())
        out[key("win_dtm_miss_rate")] = float(f["win_dtm_miss"][win_mov].mean()) if win_mov.any() else None
        out[key("fork_miss_rate")] = float(f["fork_miss"][has_fork].mean()) if has_fork.any() else None
        out[key("outside_t_rate")] = float(f["outside_t"].mean())
    out["states_with_class_choice"] = int(choice.sum())
    out["late_states_with_class_choice"] = int(late_choice.sum())
    out["states_with_trap_capture"] = int(has_trap_cap.sum())
    out["states_with_fork_choice"] = int(has_fork.sum())
    out["states_win_movement"] = int(win_mov.sum())
    return out


def tiger_counts(policy0: torch.nn.Module, a: dict, settings: Settings) -> dict:
    heldout = a["heldout"]
    f = tiger_flags(policy_logits(policy0, a["obs"]), a)
    w = state_weights(policy0, a, settings)
    return {
        "states": len(a["round"]),
        "heldout": int(heldout.sum()),
        "train": int((~heldout).sum()),
        "best_class": {name: int((a["best_class"] == c).sum()) for name, c in (("tiger_win", -1), ("draw", 0), ("goat_win", 1))},
        "allowed_tier": {name: int((a["tier"] == i).sum()) for i, name in enumerate(TIERS)},
        "allowed_set_mean_size": float(a["allowed"].sum(axis=1).mean()),
        "late_stage_states": int(a["late_stage"].sum()),
        "win_movement_states": int(f["win_mov"].sum()),
        "states_with_fork_choice": int(a["has_fork_choice"].sum()),
        "original_argmax_outside_c": int(f["outside_c"].sum()),
        "original_argmax_late_outside_c": int(f["late_outside_c"].sum()),
        "original_argmax_trap_capture": int(f["trap_capture"].sum()),
        "original_argmax_missed_win_cap5": int(f["missed_win_cap5"].sum()),
        "original_argmax_win_dtm_miss": int(f["win_dtm_miss"].sum()),
        "original_argmax_fork_miss": int(f["fork_miss"].sum()),
        "upweighted": {
            "heavy": int(((w >= settings.heavy_weight) & ~heldout).sum()),
            "any": int(((w > 1) & ~heldout).sum()),
            "heavy_weight": settings.heavy_weight,
            "miss_weight": settings.miss_weight,
        },
        "states_with_uniform_fallback": uniform_fallbacks(policy0, a),
    }


def train(policy0, policy, optimizer, a: dict, weight: np.ndarray, train_idx: np.ndarray, settings: Settings, rng) -> dict:
    start = time.process_time()
    policy.train()
    obs, legal, allowed = (torch.from_numpy(a[k]) for k in ("obs", "legal", "allowed"))
    w = torch.from_numpy(weight)
    epochs = []
    for _ in range(settings.epochs):
        order = rng.permutation(train_idx)
        total = norm = 0.0
        for i in range(0, len(order), settings.batch_size):
            b = torch.from_numpy(order[i:i + settings.batch_size])
            x, lg, al = obs[b], legal[b], allowed[b]
            if settings.symmetric:
                k = torch.from_numpy(rng.integers(8, size=len(b)))
                x, lg, al = x.gather(1, OBS_INV_T[k]), lg.gather(1, ACT_INV_T[k]), al.gather(1, ACT_INV_T[k])
            with torch.no_grad():
                target = target_distribution(policy0(x), lg, al)
            loss_rows = cross_entropy(policy(x), lg, target)
            loss = (loss_rows * w[b]).sum() / w[b].sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float((loss_rows.detach() * w[b]).sum())
            norm += float(w[b].sum())
        epochs.append(total / max(norm, 1e-12))
    policy.eval()
    return {"epochs": epochs, "cpu": time.process_time() - start}


def _fresh_score_factory():
    from . import exact_score
    return exact_score.shared()


def run(settings: Settings, score_factory=_fresh_score_factory, log=print) -> dict:
    """Fine-tune the published tiger of ``settings`` and write the run directory; returns the manifest."""
    start_cpu, start_wall = time.process_time(), time.time()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    children_before = usage.ru_utime + usage.ru_stime
    out_dir = settings.run_dir
    _WORKER.clear()
    if os.path.exists(os.path.join(out_dir, "manifest.json")):
        raise FileExistsError(f"{out_dir} already holds a run; remove it or choose another --out")
    source_dir = os.path.join(settings.runs, settings.algorithm, f"seed{settings.seed}")
    source = final_step(source_dir, settings.algorithm, "tiger", per_role=True)
    source_sha = sha256_file(source)
    torch.manual_seed(settings.rng_seed)
    torch.set_num_threads(settings.threads)
    np_rng = np.random.default_rng(settings.rng_seed)
    policy0 = common.load_checkpoint(source).policy
    policy = common.load_checkpoint(source).policy
    for p in policy0.parameters():
        p.requires_grad_(False)
    params = trainable(policy, settings.algorithm)
    optimizer = torch.optim.Adam(params, lr=settings.lr)
    original_state = {k: v.clone() for k, v in policy.state_dict().items()}

    data = TigerStateSet()
    rounds: list = []
    cpu: Counter = Counter()
    pool = ProcessPoolExecutor(settings.workers, initializer=_init_worker) if settings.workers > 1 else None
    round_dir = os.path.join(out_dir, "rounds")
    try:
        for rnd in range(settings.rounds):
            path = source if rnd == 0 else os.path.join(round_dir, f"round{rnd}.pt")
            if rnd:
                write_checkpoint(source, path, policy)
            tasks = []
            for name, idx in game_plan(settings):
                for j in range(0, len(idx), settings.chunk_games):
                    chunk = idx[j:j + settings.chunk_games]
                    seeds = [
                        (int(zlib.crc32(f"tiger1|{settings.rng_seed}|{rnd}|{i}".encode())),
                         settings.opening_plies[i % len(settings.opening_plies)])
                        for i in chunk
                    ]
                    tasks.append((settings, score_factory, path, name, seeds))
            t0 = time.time()
            results = _map(pool, _collect_task, tasks)
            counts, per_opponent = Counter(), Counter()
            fresh: dict = {}
            for res in results:
                counts.update(res["counts"])
                per_opponent[res["opponent"]] += res["counts"]["games"]
                cpu["play"] += res["cpu"]
                for key, state in res["states"].items():
                    if key not in data.keys and key not in fresh:
                        fresh[key] = state
            tiger_new = list(fresh.items())
            label_tasks = [
                ([s for _, s in tiger_new[i:i + settings.chunk_states]], settings.margin, settings.win_margin, score_factory)
                for i in range(0, len(tiger_new), settings.chunk_states)
            ]
            labels = []
            for res in _map(pool, _label_task, label_tasks):
                labels += res["labels"]
                cpu["label"] += res["cpu"]
            added = len(data)
            for (key, _), label in zip(tiger_new, labels):
                data.add(key, np.frombuffer(key[1], dtype=np.float32), label, rnd,
                         is_heldout(settings.rng_seed, key, settings.heldout))
            arrays = data.arrays()
            new = np.arange(len(data)) >= added
            fresh_metrics = tiger_metrics(policy0, policy, arrays, new)
            log(f"[round {rnd}] {settings.algorithm} tiger: {counts['games']} games in {time.time() - t0:.0f}s, "
                f"W/D/L={counts['tiger_won']}/{counts['drawn']}/{counts['tiger_lost']}, {int(new.sum())} new states, "
                f"outside-C={fresh_metrics.get('outside_c_rate')}, late-outside-C={fresh_metrics.get('late_outside_c_with_choice')}, "
                f"trap-cap={fresh_metrics.get('trap_capture_rate')}")
            weight = state_weights(policy0 if settings.weights_from == "start" else policy, arrays, settings)
            train_idx = np.flatnonzero(~arrays["heldout"])
            losses = train(policy0, policy, optimizer, arrays, weight.astype(np.float32), train_idx, settings, np_rng)
            cpu["train"] += losses["cpu"]
            after = tiger_metrics(policy0, policy, arrays, arrays["heldout"])
            rounds.append({
                "round": rnd,
                "network": os.path.relpath(path, settings.runs) if rnd else source,
                "games": int(counts["games"]),
                "games_per_opponent": dict(per_opponent),
                "tiger_decisions": int(counts["tiger_decisions"]),
                "tiger_won": int(counts["tiger_won"]),
                "drawn": int(counts["drawn"]),
                "tiger_lost": int(counts["tiger_lost"]),
                "mean_plies": counts["plies"] / max(1, counts["games"]),
                "goats_captured_per_game": counts["captures"] / max(1, counts["games"]),
                "new_tiger_states": len(tiger_new),
                "total_states": len(data),
                "train_states": int(len(train_idx)),
                "heldout_states": int(arrays["heldout"].sum()),
                "upweighted_train_states": int((weight[train_idx] > 1).sum()),
                "weights_from": settings.weights_from,
                "fresh_states_metrics_before_training": fresh_metrics,
                "epoch_losses": losses["epochs"],
                "heldout_metrics_after": after,
                "seconds": time.time() - t0,
            })
            log(f"[round {rnd}] trained {settings.epochs} epochs, loss {losses['epochs'][-1]:.4f}; held-out "
                f"outside-C {after.get('original_outside_c_rate')} -> {after.get('outside_c_rate')}, "
                f"late {after.get('original_late_outside_c_with_choice')} -> {after.get('late_outside_c_with_choice')}, "
                f"trap-cap {after.get('original_trap_capture_rate')} -> {after.get('trap_capture_rate')}, "
                f"win-DTM-miss {after.get('original_win_dtm_miss_rate')} -> {after.get('win_dtm_miss_rate')}, "
                f"KL tiger {after.get('kl_tiger')}")
    finally:
        if pool is not None:
            pool.shutdown()
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    children_cpu = (children.ru_utime + children.ru_stime) - children_before

    arrays = data.arrays()
    heldout = arrays["heldout"]
    final_metrics = {
        "all_heldout": tiger_metrics(policy0, policy, arrays, heldout),
        "round0": tiger_metrics(policy0, policy, arrays, heldout & (arrays["round"] == 0)),
        "later_rounds": tiger_metrics(policy0, policy, arrays, heldout & (arrays["round"] > 0)),
        "train_states": tiger_metrics(policy0, policy, arrays, ~heldout),
    }

    name = os.path.basename(source)
    destination = os.path.join(out_dir, "checkpoints", name)
    write_checkpoint(source, destination, policy)
    goat_src = final_step(source_dir, settings.algorithm, "goat", per_role=True)
    goat_dst = os.path.join(out_dir, "checkpoints", os.path.basename(goat_src))
    shutil.copy2(goat_src, goat_dst)
    reloaded = common.load_checkpoint(destination).policy
    after_state = reloaded.state_dict()
    unchanged = [k for k in original_state if torch.equal(original_state[k], after_state[k])]
    with open(os.path.join(source_dir, "manifest.json")) as f:
        original = json.load(f)
    main_cpu = time.process_time() - start_cpu
    cpu_total = main_cpu + children_cpu
    manifest = {
        "kind": "tiger-lesson1-finetune",
        "arm": ARM,
        "algorithm": settings.algorithm,
        "seed": settings.seed,
        "goat_mask": original.get("goat_mask", "legal"),
        "reward": original.get("reward"),
        "potential": original.get("potential"),
        "exact_values": original.get("exact_values"),
        "steps_per_role": original.get("steps_per_role"),
        "max_plies": original.get("max_plies"),
        "hyperparameters": original.get("hyperparameters", {}),
        "source_manifest": os.path.join(source_dir, "manifest.json"),
        "source_manifest_sha256": sha256_file(os.path.join(source_dir, "manifest.json")),
        "finetune": {
            "source": {"checkpoint": source, "sha256": source_sha, "step": int(torch.load(source, map_location="cpu").get("step", 0))},
            "output_checkpoint": {"path": destination, "sha256": sha256_file(destination)},
            "goat_checkpoint": {"source": goat_src, "source_sha256": sha256_file(goat_src), "sha256": sha256_file(goat_dst), "unchanged": True},
            "settings": settings.as_dict(),
            "trained": {
                "scope": "tiger policy only: " + {"alphazero": "trunk and policy head", "muzero": "representation and policy head"}.get(
                    settings.algorithm, "all policy weights"
                ),
                "parameter_tensors_unchanged": f"{len(unchanged)} of {len(original_state)}",
                "goat": "the published goat file, copied unchanged",
            },
            "rounds": rounds,
            "state_counts": tiger_counts(policy0, arrays, settings),
            "heldout_metrics": final_metrics,
            "cpu_seconds": {
                "total": cpu_total,
                "play": cpu["play"],
                "labelling": cpu["label"],
                "training": cpu["train"],
                "main_process": main_cpu,
                "worker_processes": children_cpu,
            },
            "wall_seconds": time.time() - start_wall,
            "git_commit": common.git_commit(),
            "torch": torch.__version__,
            "command": (
                f"python -m training.tiger_finetune --algorithm {settings.algorithm} --seed {settings.seed} "
                f"--runs {settings.runs} --out {settings.out} --rounds {settings.rounds} "
                f"--games-per-round {settings.games_per_round} --epochs {settings.epochs} --lr {settings.lr} "
                f"--heavy-weight {settings.heavy_weight} --miss-weight {settings.miss_weight} "
                f"--win-margin {settings.win_margin} --weights-from {settings.weights_from} --rng-seed {settings.rng_seed}"
            ),
        },
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fine-tune a published exact-guided tiger network (Tiger Lesson 1)")
    p.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--runs", default=DEFAULT_RUNS)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--opponent-runs", default=None)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--games-per-round", type=int, default=4000)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--heavy-weight", type=float, default=8.0)
    p.add_argument("--miss-weight", type=float, default=4.0)
    p.add_argument("--margin", type=float, default=0.02)
    p.add_argument("--win-margin", type=float, default=0.0005)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--published-epsilon", type=float, default=0.05)
    p.add_argument("--weights-from", choices=WEIGHTS_FROM, default="current")
    p.add_argument("--no-symmetry", action="store_true")
    p.add_argument("--heldout", type=float, default=0.1)
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args(argv)
    settings = Settings(
        algorithm=args.algorithm,
        seed=args.seed if args.seed is not None else PUBLISHED[args.algorithm],
        runs=args.runs,
        out=args.out,
        opponent_runs=args.opponent_runs,
        rounds=args.rounds,
        games_per_round=args.games_per_round,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        heavy_weight=args.heavy_weight,
        miss_weight=args.miss_weight,
        margin=args.margin,
        win_margin=args.win_margin,
        epsilon=args.epsilon,
        published_epsilon=args.published_epsilon,
        weights_from=args.weights_from,
        symmetric=not args.no_symmetry,
        heldout=args.heldout,
        rng_seed=args.rng_seed,
        workers=args.workers,
        threads=args.threads,
    )
    manifest = run(settings)
    print(json.dumps(manifest["finetune"]["heldout_metrics"]["all_heldout"], indent=1))


if __name__ == "__main__":
    main()
