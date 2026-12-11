"""Targeted fine-tune of a published exact-guided goat network so that it stops leaving goats where a tiger can jump them.

The published goats sometimes play a move after which a tiger can capture, although a move that leaves no capture exists. The
exact score already prefers the safe move for PPO and A2C, and for AlphaZero and MuZero the teacher's margin covers about
half of the hanging moves. This module teaches the network directly, by supervised distillation on states it reaches itself:

1. Positions are collected over several rounds (DAgger style). Each round plays games with the current goat network, greedy
   with a small random-move rate, against tigers that are training opponents only (random, capture-first, the exact-score
   player in greedy and trap modes, the arm's published tiger networks). The rating anchors ab1-ab6 are never used here.
   Every goat decision state is recorded, and every tiger decision state too for AlphaZero and MuZero, whose one network plays
   both sides. States are deduplicated and 10% are held out by a hash of the state.
2. For each goat state the allowed set T is the legal moves within ``margin`` of the best exact mover score among the one-ply
   safe set S when S is nonempty, and the usual best set over the legal moves otherwise. The target is the original
   network's policy p0 restricted to T and renormalised (uniform over T when p0 puts under 1e-6 on T). The loss is the
   cross-entropy from the target to the current policy over the legal moves, so the hanging moves go and the network's own
   preferences stay. States where the original argmax hangs a goat while S is nonempty weigh ``hang_weight`` times more.
3. For AlphaZero and MuZero, tiger states have p0 itself as the target (pure distillation), which keeps the tiger's play
   as it was while the shared trunk moves.
4. Adam on CPU, minibatches of 256, a few epochs per round on all the states collected so far.

Only what the browser plays is trained: the policy (PPO, A2C), or the trunk or representation and the policy head
(AlphaZero, MuZero). The value, reward and dynamics heads are not trained and are not used by the browser. The output
directory is a run directory in the format of the original (``checkpoints/`` and ``manifest.json``), so ``list_checkpoints``,
``make_player``, the arena and ``training.export`` read it unchanged.

    python -m training.goat_safety_finetune --algorithm ppo --seed 104 --workers 8

Lesson 2 (``--lesson forks``) is a second, shorter lesson for the published goat, which avoids the double-threat ("fork") losses
against strong tigers. It starts from lesson 1's goat in ``runs/exact-guided-lesson1`` (so lesson 1 carries over), takes that
network's policy as p0, and trains the goat role only (no tiger distillation, since the published tiger of AlphaZero and MuZero is
the original network). The allowed set of a goat state is ``lesson2_allowed``, which applies these priorities in order, each only when
it leaves a move: keep the best result class (C), leave no goat capturable (lesson 1's rule), leave the tiger no fork, and stay within
the margin of the best exact score; the positions come from games against the exact-score tigers (epsilon 0 and 0.1, greedy and trap) about half of the time and
against the other training tigers. The output is ``runs/exact-guided-lesson2/<algo>/seed<N>``, a run directory of the published
format (a goat file and the published tiger file).

    python -m training.goat_safety_finetune --lesson forks --algorithm ppo --workers 8
"""

from __future__ import annotations

import argparse
import hashlib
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
from .baghchal import encoding
from .baghchal.safe_mask import safe_goat_action_mask
from .baghchal.symmetry import ACT_INV, OBS_INV
from .evaluation.anchors import ANCHORS

#: The published seed of each algorithm in the exact-guided arm (the representative chain the browser plays).
PUBLISHED = {"ppo": 104, "a2c": 104, "alphazero": 102, "muzero": 101}
ALGORITHMS = tuple(PUBLISHED)
SHARED_TRUNK = ("alphazero", "muzero")
ARM = "exact-guided-safety"
LESSONS = ("safety", "forks")
WEIGHTS_FROM = ("start", "current")
LESSON_ARM = {"safety": ARM, "forks": "exact-guided-lesson2"}
LESSON_OUT = {name: os.path.join("runs", arm) for name, arm in LESSON_ARM.items()}
#: Training-legal tigers. The rating anchors are not among them and never may be.
OPPONENTS = ("random", "capture", "exact-greedy", "exact-trap",
             "published-ppo", "published-a2c", "published-alphazero", "published-muzero")
#: Lesson 2 adds the exact-score tigers without random moves (``-e0``); ``exact-greedy`` and ``exact-trap`` keep epsilon 0.1.
FORKS_OPPONENTS = OPPONENTS + ("exact-greedy-e0", "exact-trap-e0")
#: Lesson 2's mix: the four exact-score tigers are half of the games, because that is where the losses are.
FORKS_MIX = (("exact-greedy-e0", 0.125), ("exact-greedy", 0.125), ("exact-trap-e0", 0.125), ("exact-trap", 0.125),
             ("published-ppo", 0.0625), ("published-a2c", 0.0625), ("published-alphazero", 0.0625), ("published-muzero", 0.0625),
             ("capture", 0.125), ("random", 0.125))
ACT = encoding.ACTION_COUNT
UNIFORM_BELOW = 1e-6


@dataclass(frozen=True)
class Settings:
    algorithm: str
    seed: int                       # the source chain's seed
    runs: str = "runs/exact-guided"
    out: str = "runs/exact-guided-safety"
    rounds: int = 3
    games_per_round: int = 480
    epochs: int = 3
    lr: float = 1e-4
    batch_size: int = 256
    hang_weight: float = 4.0
    tiger_weight: float = 1.0
    symmetric: bool = True
    margin: float = 0.02
    epsilon: float = 0.1
    heldout: float = 0.1
    max_plies: int = 600
    rng_seed: int = 0
    workers: int = 8
    exact_epsilon: float = 0.1
    opponents: tuple = OPPONENTS
    published: dict = field(default_factory=lambda: dict(PUBLISHED))
    chunk_games: int = 8
    chunk_states: int = 128
    #: lesson 2 only: the lesson, the weights of the opponents (None: every opponent equally), the number of random opening
    #: plies cycled over the games, the weights of the states where the starting network's argmax leaves the class (C) or
    #: allows a fork, and the torch threads of the training process
    lesson: str = "safety"
    opponent_weights: Optional[tuple] = None
    opening_plies: tuple = (0,)
    miss_weight: float = 4.0
    fork_weight: float = 4.0
    threads: int = 1
    #: the network whose argmax sets the state weights of a round: ``start`` (the starting network, every round) or ``current`` (the
    #: network that plays the round, so that states where it has drifted onto a mistake are up-weighted too)
    weights_from: str = "start"
    #: the runs root the ``published-*`` tiger opponents load from (None: ``runs``, the source root)
    opponent_runs: Optional[str] = None

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")
        if self.lesson not in LESSONS:
            raise ValueError(f"lesson must be one of {LESSONS}")
        check_opponents(self.opponents)
        if self.opponent_weights is not None and (len(self.opponent_weights) != len(self.opponents)
                                                  or min(self.opponent_weights) < 0 or sum(self.opponent_weights) <= 0):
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

    @property
    def forks(self) -> bool:
        return self.lesson == "forks"

    @property
    def distill_tiger(self) -> bool:
        """Lesson 1 keeps the tiger side of a shared network by distillation; lesson 2 trains the goat role only."""
        return self.lesson == "safety" and self.algorithm in SHARED_TRUNK


def check_opponents(names: Sequence[str]) -> None:
    """The opponent list may only hold training-legal tigers: never a rating anchor (ab1-ab6, or the ladder's random)
    and nothing the factory does not know. ``random`` here is the uniform tiger of the training pool, not the ladder's."""
    for name in names:
        if name not in FORKS_OPPONENTS:
            raise ValueError(f"unknown training opponent {name!r}; choose from {FORKS_OPPONENTS}")
        if name in ANCHORS and name != "random" or re.fullmatch(r"ab\d+r?", name):
            raise ValueError(f"{name!r} is a rating anchor and must never generate training positions")


# ----------------------------------------------------------------------------------------------------------------------
# targets (pure functions of a position, the exact score and the original policy)


def allowed_set(state, legal_mask: np.ndarray, score, margin: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """(S, T) for a live goat decision: S the legal moves after which no tiger capture exists, T the moves the target may use.

    T is the S-moves within ``margin`` of the best exact mover score among S when S is nonempty, and ``score.best_set`` over
    the legal moves otherwise (the same set the exact-score teacher teaches)."""
    legal_mask = np.asarray(legal_mask, dtype=bool)
    safe = safe_goat_action_mask(state, legal_mask.astype(np.int8)).astype(bool)
    if not safe.any():
        return safe, np.asarray(score.best_set(state, legal_mask, margin), dtype=bool)
    ids = np.flatnonzero(safe)
    scores = np.asarray(score.mover_scores(state, ids), dtype=float)
    allowed = np.zeros(len(legal_mask), dtype=bool)
    allowed[ids[scores >= scores.max() - margin]] = True
    return safe, allowed


# ----------------------------------------------------------------------------------------------------------------------
# lesson 2: the allowed set that avoids double threats

#: Which set a lesson-2 target was taken from: safe fork-free moves; safe moves when every safe class-keeping move allows a fork; or,
#: when no class-keeping move is safe, the class-keeping moves (fork-free ones when there are any).
TIERS = ("safe_fork_free", "safe_allows_fork", "no_safe_move")


def allows_fork(state, action: int) -> bool:
    """True if the goat's ``action`` leaves the tiger a reply after which every goat move leaves a goat capturable (the two-ply test
    of the blunder analysis). The goat must have a move to be forked: a reply that ends the game or leaves no goat move is not a fork."""
    from .baghchal.safe_mask import is_safe_goat_action
    child = encoding.apply_encoded_action(state, int(action))
    if child.status != "playing":
        return False
    for reply in encoding.get_legal_action_ids(child):
        after = encoding.apply_encoded_action(child, int(reply))
        if after.status != "playing" or after.current != "goat":
            continue
        goat_moves = encoding.get_legal_action_ids(after)
        if len(goat_moves) and not any(is_safe_goat_action(after, int(a)) for a in goat_moves):
            return True
    return False


def fork_mask(state, legal_mask: np.ndarray) -> np.ndarray:
    """The legal moves of a live goat decision after which the tiger has a fork."""
    legal_mask = np.asarray(legal_mask, dtype=bool)
    out = np.zeros(len(legal_mask), dtype=bool)
    for a in np.flatnonzero(legal_mask):
        out[a] = allows_fork(state, int(a))
    return out


def lesson2_allowed(legal: np.ndarray, classes: np.ndarray, forks: np.ndarray, safe: np.ndarray, scores: np.ndarray,
                    margin: float = 0.02) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(C, F, allowed, tier) of a goat state, from per-move arrays over the action space (``classes`` and ``scores`` are read on legal
    moves only). F is the class-keeping moves that leave the tiger no fork. The allowed set applies these priorities in order, each only
    when it leaves a move:

    1. keep the best result class among the legal moves (C);
    2. leave no goat capturable (lesson 1's rule stays intact);
    3. leave the tiger no fork;
    4. stay within ``margin`` of the best mover score of what is left.

    ``tier`` indexes ``TIERS``: 0 when the allowed moves are safe and fork-free, 1 when they are safe but every safe class-keeping move
    allows a fork, 2 when no class-keeping move is safe."""
    legal = np.asarray(legal, dtype=bool)
    if not legal.any():
        raise ValueError("a goat decision needs a legal move")
    classes = np.asarray(classes)
    scores = np.asarray(scores, dtype=float)
    safe = np.asarray(safe, dtype=bool)
    no_fork = ~np.asarray(forks, dtype=bool)
    keep = legal & (classes == classes[legal].max())
    free = keep & no_fork
    pool = keep
    has_safe = bool((pool & safe).any())
    if has_safe:
        pool = pool & safe
    has_free = bool((pool & no_fork).any())
    if has_free:
        pool = pool & no_fork
    allowed = pool & (scores >= scores[pool].max() - margin)
    tier = 2 if not has_safe else 0 if has_free else 1
    return keep, free, allowed, tier


def lesson2_labels(state, legal_mask: np.ndarray, score, margin: float = 0.02) -> dict:
    """The lesson-2 labels of a live goat decision: the legal mask, the one-ply safe set S, C, F, the fork set, the tier and the allowed set.

    ``score`` is anything with ``result_class(state)`` and ``mover_scores(state, legal_ids)`` (an ``ExactScore``)."""
    legal_mask = np.asarray(legal_mask, dtype=bool)
    ids = np.flatnonzero(legal_mask)
    safe = safe_goat_action_mask(state, legal_mask.astype(np.int8)).astype(bool)
    classes = np.zeros(len(legal_mask), dtype=int)
    for a in ids:
        classes[a] = score.result_class(encoding.apply_encoded_action(state, int(a)))
    scores = np.zeros(len(legal_mask))
    scores[ids] = np.asarray(score.mover_scores(state, ids), dtype=float)
    forks = fork_mask(state, legal_mask)
    keep, free, allowed, tier = lesson2_allowed(legal_mask, classes, forks, safe, scores, margin)
    return {"legal": legal_mask, "safe": safe, "keep": keep, "free": free, "fork": forks, "tier": tier,
            "best_class": int(classes[ids].max()), "allowed": allowed}


def target_distribution(logits0: torch.Tensor, legal: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """The original policy over the legal moves, restricted to ``allowed`` and renormalised; uniform over ``allowed`` for rows
    where it holds under 1e-6 of the original's mass. ``allowed == legal`` gives the original policy itself (the tiger rows
    of a shared network). Shapes [batch, actions]."""
    if (allowed & ~legal).any() or not allowed.any(dim=1).all():
        raise ValueError("each allowed set must be a nonempty subset of the legal moves")
    p0 = torch.softmax(logits0.double().masked_fill(~legal, -torch.inf), dim=1)
    kept = p0 * allowed
    mass = kept.sum(dim=1, keepdim=True)
    uniform = allowed.double() / allowed.sum(dim=1, keepdim=True)
    return torch.where(mass < UNIFORM_BELOW, uniform, kept / mass.clamp_min(1e-300)).float()


def cross_entropy(logits: torch.Tensor, legal: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-row cross-entropy from ``target`` to the policy softmax over the legal moves."""
    logp = torch.log_softmax(logits.masked_fill(~legal, -torch.inf), dim=1)
    return -(target * torch.where(legal, logp, torch.zeros_like(logp))).sum(dim=1)


def kl_to_original(logits0: torch.Tensor, logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Per-row KL(p0 || p) over the legal moves."""
    lp0 = torch.log_softmax(logits0.double().masked_fill(~legal, -torch.inf), dim=1)
    lp = torch.log_softmax(logits.double().masked_fill(~legal, -torch.inf), dim=1)
    return (lp0.exp() * torch.where(legal, lp0 - lp, torch.zeros_like(lp))).sum(dim=1)


# ----------------------------------------------------------------------------------------------------------------------
# networks and checkpoints


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def final_step(run_dir: str, algorithm: str, role: str, per_role: bool = False) -> str:
    """The path of the final checkpoint of ``role`` ('goat'/'tiger'; AlphaZero and MuZero have one network for both, unless
    ``per_role``: a published run directory holds a goat file and a tiger file for every algorithm)."""
    pattern = re.compile(r"^net_step(\d+)\.pt$" if algorithm in SHARED_TRUNK and not per_role else rf"^{role}_step(\d+)\.pt$")
    found = [(int(m.group(1)), name) for name in os.listdir(os.path.join(run_dir, "checkpoints"))
             if (m := pattern.match(name))]
    if not found:
        raise FileNotFoundError(f"no {role} checkpoint in {run_dir}")
    return os.path.join(run_dir, "checkpoints", max(found)[1])


def trainable(policy: torch.nn.Module, algorithm: str) -> list[torch.nn.Parameter]:
    """The parameters the browser's policy depends on: all of a PPO/A2C policy; the trunk and policy head of an AlphaZero
    net; the representation and policy head of a MuZero net."""
    if algorithm == "alphazero":
        return [*policy.net.trunk.parameters(), *policy.net.policy_head.parameters()]
    if algorithm == "muzero":
        return [*policy.net.representation.parameters(), *policy.net.policy_head.parameters()]
    return list(policy.parameters())


def write_checkpoint(source: str, destination: str, policy: torch.nn.Module) -> None:
    """A copy of ``source`` with only the policy (PPO, A2C) or the network (AlphaZero, MuZero) state replaced."""
    data = torch.load(source, map_location="cpu")
    if "net_state" in data:
        data["net_state"] = {k: v.detach().clone() for k, v in policy.net.state_dict().items()}
    else:
        data["policy_state"] = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    torch.save(data, destination)


# ----------------------------------------------------------------------------------------------------------------------
# opponents and play


class CaptureTiger:
    """Takes a capture whenever one exists, otherwise a uniform legal move."""

    def act(self, state, legal_ids, rng):
        captures = [a for a in legal_ids if encoding.decode_action(int(a)).kind == "capture"]
        pool = captures or list(legal_ids)
        return int(pool[int(rng.integers(len(pool)))])


class EpsilonGreedy:
    """Plays ``base``, except with probability ``epsilon`` a uniform legal move (drawn from the game's generator first)."""

    def __init__(self, base, epsilon: float) -> None:
        self.base, self.epsilon = base, float(epsilon)

    def act(self, state, legal_ids, rng):
        if rng.random() < self.epsilon:
            return int(legal_ids[int(rng.integers(len(legal_ids)))])
        return self.base.act(state, legal_ids, rng)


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
    if name == "capture":
        return CaptureTiger()
    if name.startswith("exact-"):
        from .exact_players import ExactScorePlayer
        _, mode, *tag = name.split("-")           # exact-greedy, exact-trap (epsilon 0.1) and exact-greedy-e0, exact-trap-e0
        return ExactScorePlayer(_score(score_factory), epsilon=0.0 if tag == ["e0"] else settings.exact_epsilon, mode=mode)
    from .evaluation.agents import list_checkpoints, make_player
    algo = name.split("-", 1)[1]
    run_dir = os.path.join(settings.opponent_runs or settings.runs, algo, f"seed{settings.published[algo]}")
    ref = max((r for r in list_checkpoints(run_dir) if r.role in ("tiger", "both")), key=lambda r: r.step)
    return make_player(ref, "tiger", "greedy")


def _goat_player(path: str, epsilon: float):
    from .evaluation.players import GreedyPolicy
    return EpsilonGreedy(GreedyPolicy(common.load_checkpoint(path).policy, "goat", goat_mask="legal"), epsilon)


def _init_worker() -> None:
    """Worker processes run one torch thread each; the training process sets its own (``Settings.threads``)."""
    torch.set_num_threads(1)


def _collect_task(task: tuple) -> dict:
    """Play ``games`` (seeds) of the goat network at ``path`` against ``opponent``; return the distinct decision states."""
    from .evaluation.play import play_game
    settings, score_factory, path, opponent, seeds, record_tiger = task
    start = time.process_time()
    key = ("opp", opponent)
    if key not in _WORKER:
        _WORKER[key] = make_opponent(opponent, settings, score_factory)
    goat, tiger = _goat_player(path, settings.epsilon), _WORKER[key]
    states: dict = {}
    counts: Counter = Counter()
    for seed in seeds:
        opening = 0
        if isinstance(seed, tuple):                       # (game seed, random opening plies)
            seed, opening = seed
        result = play_game(goat, tiger, seed=seed, opening_plies=opening, max_plies=settings.max_plies, trace=True)
        counts["games"] += 1
        counts["plies"] += result.plies
        counts["captures"] += result.captures
        for mover, state, _ in result.trace:
            if mover == "tiger" and not record_tiger:
                continue
            counts[f"{mover}_decisions"] += 1
            states.setdefault((mover, encoding.encode_state(state).tobytes()), state)
        if settings.forks:
            counts["goat_lost" if result.winner == "tiger" else "goat_won" if result.winner == "goat" else "drawn"] += 1
    return {"states": states, "counts": counts, "opponent": opponent, "cpu": time.process_time() - start}


def _label_task(task: tuple) -> dict:
    """The legal mask, the safe set S and the allowed set T of each goat state (lesson 2: also C, F, the fork set and the tier)."""
    states, margin, score_factory, *lesson = task
    start = time.process_time()
    score = _score(score_factory)
    out = []
    for state in states:
        legal = encoding.get_legal_action_mask(state).astype(bool)
        if lesson and lesson[0] == "forks":
            out.append(lesson2_labels(state, legal, score, margin))
        else:
            safe, allowed = allowed_set(state, legal, score, margin)
            out.append((legal, safe, allowed))
    return {"labels": out, "cpu": time.process_time() - start}


def _map(pool, fn, tasks):
    return list(map(fn, tasks)) if pool is None else list(pool.map(fn, tasks))


# ----------------------------------------------------------------------------------------------------------------------
# the data set


class StateSet:
    """The distinct states seen so far with their masks. ``role`` is 0 for a goat decision and 1 for a tiger decision. ``extra`` names
    more per-state columns (lesson 2: ``keep``, ``free``, ``fork`` masks, ``tier`` and ``best_class``)."""

    def __init__(self, extra: Sequence[str] = ()) -> None:
        self.keys: set = set()
        self.extra = tuple(extra)
        self.cols = {name: [] for name in ("obs", "legal", "safe", "allowed", "role", "round", "heldout", *self.extra)}

    def __len__(self) -> int:
        return len(self.cols["role"])

    def add(self, key, obs, legal, safe, allowed, role: int, rnd: int, heldout: bool, **extra) -> None:
        self.keys.add(key)
        if set(extra) != set(self.extra):
            raise ValueError(f"expected the extra columns {self.extra}")
        for name, value in zip(self.cols, (obs, legal, safe, allowed, role, rnd, heldout)):
            self.cols[name].append(value)
        for name, value in extra.items():
            self.cols[name].append(value)

    def arrays(self) -> dict:
        return {name: np.stack(v) if name in ("obs", "legal", "safe", "allowed", "keep", "free", "fork") else np.array(v)
                for name, v in self.cols.items()}


def is_heldout(rng_seed: int, key: tuple, fraction: float) -> bool:
    """A state is held out when a hash of the run's seed and the state falls in the lowest ``fraction`` of the buckets."""
    h = zlib.crc32(f"{rng_seed}|{key[0]}|".encode() + key[1])
    return (h % 10_000) < int(round(fraction * 10_000))


def policy_logits(policy: torch.nn.Module, obs: np.ndarray, batch: int = 2048) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for i in range(0, len(obs), batch):
            out.append(policy(torch.from_numpy(obs[i:i + batch])))
    return torch.cat(out) if out else torch.zeros(0, ACT)


def state_flags(logits0: torch.Tensor, a: dict) -> dict:
    """Per goat state, from the original network's argmax: whether S is nonempty, whether the argmax is outside T (``miss``),
    and whether it is outside S (``unsafe``: it hangs a goat while a safe move exists)."""
    legal = torch.from_numpy(a["legal"])
    arg = logits0.masked_fill(~legal, -torch.inf).argmax(dim=1).numpy()
    rows = np.arange(len(arg))
    goat = a["role"] == 0
    has_safe = a["safe"].any(axis=1) & goat
    return {"has_safe": has_safe, "miss": has_safe & ~a["allowed"][rows, arg], "unsafe": has_safe & ~a["safe"][rows, arg]}


def uniform_fallbacks(policy0: torch.nn.Module, a: dict) -> int:
    """Goat states whose original policy puts under 1e-6 of its mass on T, so that the target is uniform over T."""
    goat = a["role"] == 0
    legal = torch.from_numpy(a["legal"][goat])
    p0 = torch.softmax(policy_logits(policy0, a["obs"][goat]).double().masked_fill(~legal, -torch.inf), dim=1)
    return int(((p0 * torch.from_numpy(a["allowed"][goat])).sum(dim=1) < UNIFORM_BELOW).sum())


def metrics(policy0: torch.nn.Module, policy: torch.nn.Module, a: dict, select: np.ndarray) -> dict:
    """Hang rate (argmax outside T while S is nonempty), unsafe rate (argmax outside S while S is nonempty) and KL to p0, per
    role, on the states ``select``. Reported for the network ``policy``, and for the original as ``original_*``."""
    sub = {k: v[select] for k, v in a.items()}
    out: dict = {"states": int(select.sum())}
    if not select.any():
        return out
    legal = torch.from_numpy(sub["legal"])
    l0, l1 = policy_logits(policy0, sub["obs"]), policy_logits(policy, sub["obs"])
    kl = kl_to_original(l0, l1, legal).numpy()
    for tag, logits in (("original", l0), ("", l1)):
        f = state_flags(logits, sub)
        n = int(f["has_safe"].sum())
        key = (lambda s: f"{tag}_{s}" if tag else s)
        out[key("goat_states_with_safe_move")] = n
        out[key("hang_rate")] = float(f["miss"].sum() / n) if n else None
        out[key("unsafe_rate")] = float(f["unsafe"].sum() / n) if n else None
    for role, name in ((0, "goat"), (1, "tiger")):
        m = sub["role"] == role
        out[f"{name}_states"] = int(m.sum())
        out[f"kl_{name}"] = float(kl[m].mean()) if m.any() else None
    return out


def fork_flags(logits: torch.Tensor, a: dict) -> dict:
    """Per goat state of a lesson-2 set, from the argmax of ``logits``: ``outside_c`` (the move gives up the best result class),
    ``fork`` (it leaves the tiger a fork), ``fork_state`` (it forks although a fork-free class-keeping move exists), ``outside_t`` and
    ``unsafe`` (it hangs a goat while a safe move exists)."""
    legal = torch.from_numpy(a["legal"])
    arg = logits.masked_fill(~legal, -torch.inf).argmax(dim=1).numpy()
    rows = np.arange(len(arg))
    has_safe = a["safe"].any(axis=1)
    return {"outside_c": ~a["keep"][rows, arg], "fork": a["fork"][rows, arg], "has_free": a["free"].any(axis=1),
            "fork_state": a["fork"][rows, arg] & a["free"].any(axis=1), "outside_t": ~a["allowed"][rows, arg],
            "unsafe": has_safe & ~a["safe"][rows, arg], "has_safe": has_safe}


def metrics_forks(policy0: torch.nn.Module, policy: torch.nn.Module, a: dict, select: np.ndarray) -> dict:
    """Lesson 2's held-out metrics on the goat states ``select``, for ``policy`` and for the starting network as ``original_*``: the
    rate of an argmax outside C (over all states, and over the states where some legal move gives up the class), the fork rate (over
    all states, and over those with a fork-free class-keeping move), the rate outside T, the unsafe rate and the KL to p0."""
    sub = {k: v[select] for k, v in a.items()}
    out: dict = {"states": int(select.sum())}
    if not select.any():
        return out
    legal = torch.from_numpy(sub["legal"])
    l0, l1 = policy_logits(policy0, sub["obs"]), policy_logits(policy, sub["obs"])
    out["kl_goat"] = float(kl_to_original(l0, l1, legal).mean())
    choice = (sub["keep"] != sub["legal"]).any(axis=1)          # some legal move gives up the best class
    for tag, logits in (("original", l0), ("", l1)):
        f = fork_flags(logits, sub)
        key = (lambda name: f"{tag}_{name}" if tag else name)
        n, nc, nf, ns = len(choice), int(choice.sum()), int(f["has_free"].sum()), int(f["has_safe"].sum())
        out[key("outside_c_rate")] = float(f["outside_c"].mean())
        out[key("outside_c_rate_with_class_choice")] = float(f["outside_c"][choice].sum() / nc) if nc else None
        out[key("fork_rate")] = float(f["fork"].mean())
        out[key("fork_rate_with_fork_free_move")] = float(f["fork_state"].sum() / nf) if nf else None
        out[key("outside_t_rate")] = float(f["outside_t"].mean())
        out[key("unsafe_rate")] = float(f["unsafe"].sum() / ns) if ns else None
    out["states_with_class_choice"], out["states_with_fork_free_move"] = int(choice.sum()), int(f["has_free"].sum())
    return out


FORK_COLUMNS = ("keep", "free", "fork", "tier", "best_class")


def state_weights(net: torch.nn.Module, a: dict, settings: Settings) -> np.ndarray:
    """The loss weight of each state, from the argmax of ``net`` (the starting network, or with ``weights_from="current"`` the network
    that plays the round). Lesson 1: ``hang_weight`` where the argmax hangs a goat while a safe move exists, and ``tiger_weight`` on
    tiger states. Lesson 2: ``miss_weight`` where the argmax gives up the best result class (outside C), ``fork_weight`` where it allows
    a fork although a fork-free class-keeping move exists, and ``hang_weight`` where it hangs a goat although a safe move exists (so
    the first lesson's gain is kept); the largest applies when several do."""
    logits0 = policy_logits(net, a["obs"])
    if not settings.forks:
        flags0 = state_flags(logits0, a)
        return np.where(a["role"] == 0, np.where(flags0["unsafe"], settings.hang_weight, 1.0), settings.tiger_weight)
    f = fork_flags(logits0, a)
    return np.maximum.reduce([np.ones(len(f["fork"])), np.where(f["outside_c"], settings.miss_weight, 1.0),
                              np.where(f["fork_state"], settings.fork_weight, 1.0), np.where(f["unsafe"], settings.hang_weight, 1.0)])


def fork_counts(policy0: torch.nn.Module, a: dict, settings: Settings) -> dict:
    """The lesson-2 state counts: the labels, the starting network's argmax against them, and the up-weighted states."""
    heldout = a["heldout"]
    f = fork_flags(policy_logits(policy0, a["obs"]), a)
    weight = state_weights(policy0, a, settings)
    keep, free, legal = a["keep"], a["free"], a["legal"]
    return {
        "states": len(a["role"]), "goat": int((a["role"] == 0).sum()), "tiger": 0, "heldout": int(heldout.sum()), "train": int((~heldout).sum()),
        "best_class": {name: int((a["best_class"] == c).sum()) for name, c in (("goat_win", 1), ("draw", 0), ("tiger_win", -1))},
        "states_with_class_choice": int((keep != legal).any(axis=1).sum()),
        "states_where_some_class_keeping_move_forks": int((keep & ~free).any(axis=1).sum()),
        "states_without_fork_free_class_keeping_move": int((~free.any(axis=1)).sum()),
        "allowed_tier": {name: int((a["tier"] == i).sum()) for i, name in enumerate(TIERS)},
        "allowed_set_mean_size": float(a["allowed"].sum(axis=1).mean()),
        "goat_with_safe_move": int(f["has_safe"].sum()),
        "original_argmax_outside_c": int(f["outside_c"].sum()), "original_argmax_forks": int(f["fork"].sum()),
        "original_argmax_forks_with_fork_free_move": int(f["fork_state"].sum()), "original_argmax_hangs": int(f["unsafe"].sum()),
        "original_argmax_outside_t": int(f["outside_t"].sum()),
        "upweighted": {"outside_c": int((f["outside_c"] & ~heldout).sum()), "fork": int((f["fork_state"] & ~heldout).sum()),
                       "hang": int((f["unsafe"] & ~heldout).sum()), "any": int(((weight > 1) & ~heldout).sum()),
                       "miss_weight": settings.miss_weight, "fork_weight": settings.fork_weight, "hang_weight": settings.hang_weight},
        "goat_states_with_uniform_fallback": uniform_fallbacks(policy0, a)}


def game_plan(settings: Settings) -> list:
    """(opponent, game indices) for one round. Without opponent weights game i meets opponent i mod the number of opponents (lesson 1);
    with weights each opponent gets its share of the games (largest remainder), in contiguous blocks."""
    names, n = settings.opponents, settings.games_per_round
    if settings.opponent_weights is None:
        return [(name, list(range(k, n, len(names)))) for k, name in enumerate(names)]
    w = np.asarray(settings.opponent_weights, dtype=float)
    share = n * w / w.sum()
    counts = np.floor(share).astype(int)
    for k in np.argsort(-(share - counts), kind="stable")[: n - int(counts.sum())]:
        counts[k] += 1
    edges = np.concatenate([[0], np.cumsum(counts)])
    return [(name, list(range(int(edges[k]), int(edges[k + 1])))) for k, name in enumerate(names)]


# ----------------------------------------------------------------------------------------------------------------------
# the fine-tune


def _fresh_score_factory():
    from . import exact_score
    return exact_score.shared()


def run(settings: Settings, score_factory=_fresh_score_factory, log=print) -> dict:
    """Fine-tune the source network of ``settings`` and write the run directory; returns the manifest."""
    start_cpu, start_wall = time.process_time(), time.time()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    children_before = usage.ru_utime + usage.ru_stime
    out_dir = settings.run_dir
    _WORKER.clear()     # in-process mode keeps the score and opponents here; a new run starts with none
    if os.path.exists(os.path.join(out_dir, "manifest.json")):
        raise FileExistsError(f"{out_dir} already holds a run; remove it or choose another --out")
    source_dir = os.path.join(settings.runs, settings.algorithm, f"seed{settings.seed}")
    source = final_step(source_dir, settings.algorithm, "goat", per_role=settings.forks)
    source_sha = sha256_file(source)
    torch.manual_seed(settings.rng_seed)
    torch.set_num_threads(settings.threads)
    np_rng = np.random.default_rng(settings.rng_seed)
    policy0 = common.load_checkpoint(source).policy
    policy = common.load_checkpoint(source).policy
    for p in policy0.parameters():
        p.requires_grad_(False)
    both = settings.distill_tiger
    metrics_fn = metrics_forks if settings.forks else metrics
    params = trainable(policy, settings.algorithm)
    optimizer = torch.optim.Adam(params, lr=settings.lr)
    original_state = {k: v.clone() for k, v in policy.state_dict().items()}

    data = StateSet(FORK_COLUMNS if settings.forks else ())
    rounds: list = []
    cpu = Counter()
    pool = ProcessPoolExecutor(settings.workers, initializer=_init_worker) if settings.workers > 1 else None
    round_dir = os.path.join(out_dir, "rounds")
    try:
        for rnd in range(settings.rounds):
            path = source if rnd == 0 else os.path.join(round_dir, f"round{rnd}.pt")
            if rnd:
                write_checkpoint(source, path, policy)
            # games: game i of the round meets opponent i mod len(opponents); a game's seed depends on run seed, round and index
            tasks = []
            tag = "forks|" if settings.forks else ""
            for name, idx in game_plan(settings):
                for j in range(0, len(idx), settings.chunk_games):
                    seeds = [int(zlib.crc32(f"{tag}{settings.rng_seed}|{rnd}|{i}".encode())) for i in idx[j:j + settings.chunk_games]]
                    if settings.forks:
                        seeds = [(sd, settings.opening_plies[i % len(settings.opening_plies)]) for sd, i in zip(seeds, idx[j:j + settings.chunk_games])]
                    tasks.append((settings, score_factory, path, name, seeds, both))
            t0 = time.time()
            results = _map(pool, _collect_task, tasks)
            counts, per_opponent = Counter(), Counter()
            fresh: dict = {}
            for res in results:   # task order is fixed, so the first state kept for a key is reproducible
                counts.update(res["counts"])
                per_opponent[res["opponent"]] += res["counts"]["games"]
                cpu["play"] += res["cpu"]
                for key, state in res["states"].items():
                    if key not in data.keys and key not in fresh:
                        fresh[key] = state
            goat_new = [(k, s) for k, s in fresh.items() if k[0] == "goat"]
            tiger_new = [(k, s) for k, s in fresh.items() if k[0] == "tiger"]
            label_tasks = [([s for _, s in goat_new[i:i + settings.chunk_states]], settings.margin, score_factory, settings.lesson)
                           for i in range(0, len(goat_new), settings.chunk_states)]
            labels = []
            for res in _map(pool, _label_task, label_tasks):
                labels += res["labels"]
                cpu["label"] += res["cpu"]
            added = len(data)
            for (key, state), label in zip(goat_new, labels):
                if settings.forks:
                    data.add(key, np.frombuffer(key[1], dtype=np.float32), label["legal"], label["safe"], label["allowed"], 0, rnd,
                             is_heldout(settings.rng_seed, key, settings.heldout), keep=label["keep"], free=label["free"],
                             fork=label["fork"], tier=label["tier"], best_class=label["best_class"])
                else:
                    legal, safe, allowed = label
                    data.add(key, np.frombuffer(key[1], dtype=np.float32), legal, safe, allowed, 0, rnd,
                             is_heldout(settings.rng_seed, key, settings.heldout))
            for key, state in tiger_new:
                legal = encoding.get_legal_action_mask(state).astype(bool)
                data.add(key, np.frombuffer(key[1], dtype=np.float32), legal, legal, legal, 1, rnd,
                         is_heldout(settings.rng_seed, key, settings.heldout))
            arrays = data.arrays()
            new = np.arange(len(data)) >= added
            # the current network on the states it has just reached, before it trains on them: the DAgger signal
            fresh_metrics = metrics_fn(policy0, policy, arrays, new)
            headline = "outside_c_rate" if settings.forks else "hang_rate"
            log(f"[round {rnd}] {settings.algorithm}: {counts['games']} games in {time.time() - t0:.0f}s, {counts['goat_decisions']} goat "
                f"and {counts['tiger_decisions']} tiger decisions, {int(new.sum())} new distinct states, current-net {headline} on them "
                f"{fresh_metrics.get(headline)}" + (f", fork rate {fresh_metrics.get('fork_rate')}, unsafe rate {fresh_metrics.get('unsafe_rate')}"
                                                   if settings.forks else ""))
            weight = state_weights(policy0 if settings.weights_from == "start" else policy, arrays, settings)
            train_idx = np.flatnonzero(~arrays["heldout"])
            losses = train(policy0, policy, optimizer, arrays, weight.astype(np.float32), train_idx, settings, np_rng)
            cpu["train"] += losses["cpu"]
            after = metrics_fn(policy0, policy, arrays, arrays["heldout"])
            rounds.append({
                "round": rnd, "network": os.path.relpath(path, settings.runs) if rnd else source, "games": int(counts["games"]),
                "games_per_opponent": dict(per_opponent), "goat_decisions": int(counts["goat_decisions"]),
                "tiger_decisions": int(counts["tiger_decisions"]), "mean_plies": counts["plies"] / max(1, counts["games"]),
                "goats_captured_per_game": counts["captures"] / max(1, counts["games"]),
                "new_goat_states": len(goat_new), "new_tiger_states": len(tiger_new), "total_states": len(data),
                "train_states": int(len(train_idx)), "heldout_states": int(arrays["heldout"].sum()),
                "upweighted_train_states": int((weight[train_idx] > 1).sum()), "weights_from": settings.weights_from,
                "fresh_states_metrics_before_training": fresh_metrics, "epoch_losses": losses["epochs"],
                "heldout_metrics_after": after, "seconds": time.time() - t0})
            log(f"[round {rnd}] trained {settings.epochs} epochs, loss {losses['epochs'][-1]:.4f}; held-out "
                + (f"outside-C rate {after.get('original_outside_c_rate')} -> {after.get('outside_c_rate')}, avoidable fork rate "
                   f"{after.get('original_fork_rate_with_fork_free_move')} -> {after.get('fork_rate_with_fork_free_move')}, unsafe rate "
                   f"{after.get('original_unsafe_rate')} -> {after.get('unsafe_rate')}, KL goat {after.get('kl_goat')}" if settings.forks else
                   f"hang rate {after.get('original_hang_rate')} -> {after.get('hang_rate')}, KL goat {after.get('kl_goat')}"))
    finally:
        if pool is not None:
            pool.shutdown()
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    children_cpu = (children.ru_utime + children.ru_stime) - children_before

    arrays = data.arrays()
    flags0 = state_flags(policy_logits(policy0, arrays["obs"]), arrays)
    heldout = arrays["heldout"]
    by_origin = {"round0": metrics_fn(policy0, policy, arrays, heldout & (arrays["round"] == 0)),
                 "later_rounds": metrics_fn(policy0, policy, arrays, heldout & (arrays["round"] > 0))}
    counts = fork_counts(policy0, arrays, settings) if settings.forks else {
        "states": len(data), "goat": int((arrays["role"] == 0).sum()), "tiger": int((arrays["role"] == 1).sum()),
        "heldout": int(heldout.sum()), "train": int((~heldout).sum()),
        "goat_with_safe_move": int(flags0["has_safe"].sum()), "goat_without_safe_move": int(((arrays["role"] == 0) & ~flags0["has_safe"]).sum()),
        "goat_all_legal_safe": int((flags0["has_safe"] & (arrays["safe"] == arrays["legal"]).all(axis=1)).sum()),
        "original_argmax_outside_allowed": int(flags0["miss"].sum()), "original_argmax_hangs": int(flags0["unsafe"].sum()),
        "upweighted": int((flags0["unsafe"] & ~heldout).sum()), "hang_weight": settings.hang_weight,
        "allowed_set_mean_size": float(arrays["allowed"][arrays["role"] == 0].sum(axis=1).mean()),
        "goat_states_with_uniform_fallback": uniform_fallbacks(policy0, arrays)}
    final_metrics = {"all_heldout": metrics_fn(policy0, policy, arrays, heldout), **by_origin,
                     "train_states": metrics_fn(policy0, policy, arrays, ~heldout)}

    # the output run directory
    name = os.path.basename(source)
    destination = os.path.join(out_dir, "checkpoints", name)
    write_checkpoint(source, destination, policy)
    extra = {}
    if settings.forks or not both:                # the published tiger file (lesson 1: PPO and A2C's tiger) stays as it is
        tiger_src = final_step(source_dir, settings.algorithm, "tiger", per_role=settings.forks)
        tiger_dst = os.path.join(out_dir, "checkpoints", os.path.basename(tiger_src))
        shutil.copy2(tiger_src, tiger_dst)
        extra["tiger_checkpoint"] = {"source": tiger_src, "source_sha256": sha256_file(tiger_src), "sha256": sha256_file(tiger_dst),
                                     "unchanged": True}
    reloaded = common.load_checkpoint(destination).policy
    after_state = reloaded.state_dict()
    unchanged = [k for k in original_state if torch.equal(original_state[k], after_state[k])]
    with open(os.path.join(source_dir, "manifest.json")) as f:
        original = json.load(f)
    main_cpu = time.process_time() - start_cpu
    cpu_total = main_cpu + children_cpu
    manifest = {
        "kind": "lesson2-finetune" if settings.forks else "safety-finetune", "arm": LESSON_ARM[settings.lesson], "algorithm": settings.algorithm, "seed": settings.seed,
        "goat_mask": original.get("goat_mask", "legal"), "reward": original.get("reward"), "potential": original.get("potential"),
        "exact_values": original.get("exact_values"), "steps_per_role": original.get("steps_per_role"),
        "max_plies": original.get("max_plies"), "hyperparameters": original.get("hyperparameters", {}),
        "source_manifest": os.path.join(source_dir, "manifest.json"), "source_manifest_sha256": sha256_file(os.path.join(source_dir, "manifest.json")),
        "finetune": {
            "source": {"checkpoint": source, "sha256": source_sha, "step": int(torch.load(source, map_location="cpu").get("step", 0))},
            "output_checkpoint": {"path": destination, "sha256": sha256_file(destination)},
            **extra,
            "settings": settings.as_dict(),
            "trained": {"scope": "policy only: " + {"alphazero": "trunk and policy head", "muzero": "representation and policy head"}.get(
                settings.algorithm, "all policy weights"), "parameter_tensors_unchanged": f"{len(unchanged)} of {len(original_state)}",
                "tiger_kept_by_distillation": both, "lesson": settings.lesson,
                "tiger": "the published tiger file, copied unchanged" if settings.forks else None},
            **({"published_goat_finetune": original.get("goat_finetune")} if settings.forks else {}),
            **({"source_finetune": {"kind": original.get("kind"), "command": original["finetune"].get("command"),
                                    "git_commit": original["finetune"].get("git_commit")}} if "finetune" in original else {}),
            "rounds": rounds, "state_counts": counts, "heldout_metrics": final_metrics,
            "cpu_seconds": {"total": cpu_total, "play": cpu["play"], "labelling": cpu["label"], "training": cpu["train"],
                            "main_process": main_cpu, "worker_processes": children_cpu},
            "wall_seconds": time.time() - start_wall, "git_commit": common.git_commit(),
            "torch": torch.__version__,
            "command": "python -m training.goat_safety_finetune " + ("--lesson forks " if settings.forks else "") + " ".join(
                f"--{k.replace('_', '-')} {v}" for k, v in (("algorithm", settings.algorithm), ("seed", settings.seed),
                                                             ("rng_seed", settings.rng_seed), ("rounds", settings.rounds),
                                                             ("games_per_round", settings.games_per_round), ("epochs", settings.epochs),
                                                             ("lr", settings.lr), ("hang_weight", settings.hang_weight))) + ("" if settings.symmetric else " --no-symmetry")
                       + (f" --runs {settings.runs} --out {settings.out} --miss-weight {settings.miss_weight} --fork-weight "
                          f"{settings.fork_weight} --weights-from {settings.weights_from}"
                          + (f" --opponent-runs {settings.opponent_runs}" if settings.opponent_runs else "") + " --opening-plies "
                          + " ".join(map(str, settings.opening_plies)) + " --opponents " + " ".join(settings.opponents)
                          + ("" if settings.opponent_weights is None else " --opponent-weights " + " ".join(map(str, settings.opponent_weights)))
                          if settings.forks else "")},
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


OBS_INV_T, ACT_INV_T = torch.from_numpy(np.asarray(OBS_INV)), torch.from_numpy(np.asarray(ACT_INV))


def train(policy0, policy, optimizer, a: dict, weight: np.ndarray, train_idx: np.ndarray, settings: Settings, rng) -> dict:
    """``settings.epochs`` passes over the training states in shuffled minibatches; returns the weighted mean loss per epoch."""
    start = time.process_time()
    policy.train()
    obs, legal, allowed, role = (torch.from_numpy(a[k]) for k in ("obs", "legal", "allowed", "role"))
    w = torch.from_numpy(weight)
    epochs = []
    for _ in range(settings.epochs):
        order = rng.permutation(train_idx)
        total = norm = 0.0
        for i in range(0, len(order), settings.batch_size):
            b = torch.from_numpy(order[i:i + settings.batch_size])
            x, lg, al = obs[b], legal[b], allowed[b]
            if settings.symmetric:   # each row under its own random board symmetry: observation, legal set and allowed set together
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


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fine-tune a published exact-guided goat network not to leave goats hanging (lesson 1) "
                                            "or not to allow double threats (--lesson forks)")
    p.add_argument("--lesson", choices=LESSONS, default="safety")
    p.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    p.add_argument("--seed", type=int, default=None, help="the source chain's seed (default: the published one)")
    p.add_argument("--runs", default=None, help="the source runs root (default runs/exact-guided; lesson 2: runs/exact-guided-lesson1)")
    p.add_argument("--out", default=None, help="the output root (default runs/exact-guided-safety; lesson 2: runs/exact-guided-lesson2)")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--games-per-round", type=int, default=480)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hang-weight", type=float, default=4.0)
    p.add_argument("--tiger-weight", type=float, default=1.0)
    p.add_argument("--miss-weight", type=float, default=4.0, help="lesson 2: weight of states where the starting argmax gives up the class")
    p.add_argument("--fork-weight", type=float, default=4.0, help="lesson 2: weight of states where the starting argmax allows a fork")
    p.add_argument("--weights-from", choices=WEIGHTS_FROM, default="start",
                   help="the network whose argmax sets the state weights: the starting one, or the one that plays each round")
    p.add_argument("--opponent-runs", default=None, help="the runs root of the published-* tiger opponents (default: --runs)")
    p.add_argument("--no-symmetry", action="store_true", help="train on the states as collected, without random board symmetries")
    p.add_argument("--margin", type=float, default=0.02)
    p.add_argument("--epsilon", type=float, default=0.1, help="random-move rate of the goat while collecting")
    p.add_argument("--heldout", type=float, default=0.1)
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=1, help="torch threads of the training process")
    p.add_argument("--opponents", nargs="+", default=None,
                   help="training opponents (never rating anchors; default: lesson 1's list, or lesson 2's weighted mix)")
    p.add_argument("--opponent-weights", nargs="+", type=float, default=None, help="one weight per opponent (default: equal; lesson 2: its mix)")
    p.add_argument("--opening-plies", nargs="+", type=int, default=None,
                   help="random opening plies cycled over the games (default 0; lesson 2: 0 2 4)")
    args = p.parse_args(argv)
    forks = args.lesson == "forks"
    opponents, weights = args.opponents, args.opponent_weights
    if opponents is None:
        opponents = [name for name, _ in FORKS_MIX] if forks else list(OPPONENTS)
        if forks and weights is None:
            weights = [w for _, w in FORKS_MIX]
    settings = Settings(
        algorithm=args.algorithm, seed=args.seed if args.seed is not None else PUBLISHED[args.algorithm],
        runs=args.runs or ("runs/exact-guided-lesson1" if forks else "runs/exact-guided"),
        out=args.out or LESSON_OUT[args.lesson],
        rounds=args.rounds, games_per_round=args.games_per_round, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        hang_weight=args.hang_weight, tiger_weight=args.tiger_weight, symmetric=not args.no_symmetry, margin=args.margin, epsilon=args.epsilon, heldout=args.heldout,
        rng_seed=args.rng_seed, workers=args.workers, opponents=tuple(opponents), lesson=args.lesson,
        opponent_weights=None if weights is None else tuple(weights),
        opening_plies=tuple(args.opening_plies) if args.opening_plies else ((0, 2, 4) if forks else (0,)),
        miss_weight=args.miss_weight, fork_weight=args.fork_weight, threads=args.threads, weights_from=args.weights_from,
        opponent_runs=args.opponent_runs)
    manifest = run(settings)
    print(json.dumps(manifest["finetune"]["heldout_metrics"]["all_heldout"], indent=1))


if __name__ == "__main__":
    main()
