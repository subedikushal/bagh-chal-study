"""Goat values of placement-phase positions with fewer than 14 goats placed, fitted backwards from exact search.

``G_p(s)`` is the goats' value, in [-1, 1], of a goat-to-move placement position with ``p`` goats placed. From
``EXACT_FROM`` goats placed it is searched exactly (``training.placement``). Layer ``LABEL_LAYER`` is fitted to exact
labels; every earlier layer ``p`` is fitted to the backup, the maximum over placements of the minimum over tiger replies,
of the next layer's fitted network. Each layer trains on the sampled positions plus a few of the positions the layer
below will query (their grandchildren), augmented with the 8 board symmetries, so a network is accurate where the layer
below uses it.

The tracked fit in ``results/exact-values`` is fitted on the tracked positions ``results/exact-values/positions.npz``, and
its manifest records their SHA-256. Those positions come from the experiment that preceded this module: its sampler also
used the competitive campaign's final PPO, A2C, AlphaZero and MuZero networks as base players. Refit with

    python -m training.exact_values fit --positions results/exact-values/positions.npz --out results/exact-values --workers 8 --epochs 12

``sample`` regenerates positions from this repository alone, in one pass (random, alpha-beta and board-score players) or two
(the second with the exact-score greedy player, built on the first pass's fit, in four of the nine base-player slots). Both
fit the layers as well, but a greedy player on the resulting score wins fewer goat games than one on the tracked fit: the
positions strong goats reach are rarer in them (the design document's "Calls made after review" gives the ratings).

    python -m training.exact_values sample --games 40000 --seed 0 --workers 8 --out runs/exact-values/positions1.npz
    python -m training.exact_values fit --positions runs/exact-values/positions1.npz --out runs/exact-values/pass1 --workers 8 --epochs 12
    python -m training.exact_values sample --games 40000 --seed 0 --workers 8 --exact-players runs/exact-values/pass1 --out runs/exact-values/positions2.npz
    python -m training.exact_values fit --positions runs/exact-values/positions2.npz --out runs/exact-values/pass2 --workers 8 --epochs 12

``sample`` plays games between varied players and keeps every placement position it sees; the games are a source of
positions only. ``fit`` writes ``layerNN.pt`` for every layer and a ``manifest.json`` with the SHA-256 of the positions and
of every layer file, the settings, the per-layer fit statistics and the git commit. ``load_layers`` checks each layer file
against the manifest, and ``evaluate_layer`` evaluates a layer with NumPy only.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

from . import placement
from .baghchal.symmetry import CELL_PERMS

EXACT_FROM = 14          # layers from here on are searched exactly
LABEL_LAYER = 13         # the last fitted layer, fitted to exact labels
FEATURE_DIM = 111
DEFAULT_VALUES = "results/exact-values"
MANIFEST = "manifest.json"

GRANDCHILDREN = 4        # positions the layer below will query, added per sampled parent
HOLDOUT = 0.05
BATCH = 2048
LEARNING_RATE = 1e-3
DEFAULT_EPOCHS = 12
DEFAULT_THREADS = 8
CHUNK = 256              # positions per work item; fixed, so results do not depend on the worker count

BASES = ("random", "ab1", "ab2", "ab3", "board")
#: Pass-2 base players, used with ``--exact-players``. The exact-score player takes the four slots that four trained networks
#: held in the experiment's sampler, which the repository's sampler leaves out so that it can be reproduced.
EXACT_BASES = ("random", "ab1", "ab2", "ab3", "board", "exact", "exact", "exact", "exact")
RANDOM_RATES = (0.0, 0.1, 0.25, 0.5)
PLIES = 60
GAMES_PER_TASK = 50
SEED_STRIDE = 1_000_003

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def resolve_values(path: str) -> str:
    """``path`` itself when absolute, otherwise taken from the current working directory.

    Every entry point runs from the repository root. The code is also run from a copy of itself (the campaign's source snapshot),
    so a relative path must not depend on where the code lives."""
    return path if os.path.isabs(path) else os.path.abspath(path)


# --------------------------------------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------------------------------------

N = 25
FULL = (1 << N) - 1


def _adjacent(r1: int, c1: int, r2: int, c2: int) -> bool:
    dr, dc = abs(r1 - r2), abs(c1 - c2)
    if dr + dc == 1:
        return True
    return dr == 1 and dc == 1 and (r1 + c1) % 2 == 0


NBR = np.zeros(N, dtype=np.int64)
_JUMPS: list[tuple[int, int, int]] = []  # (from, middle, to)
for _r in range(5):
    for _c in range(5):
        for _dr in (-1, 0, 1):
            for _dc in (-1, 0, 1):
                if not _dr and not _dc:
                    continue
                _nr, _nc = _r + _dr, _c + _dc
                if 0 <= _nr < 5 and 0 <= _nc < 5 and _adjacent(_r, _c, _nr, _nc):
                    NBR[_r * 5 + _c] |= 1 << (_nr * 5 + _nc)
                    _tr, _tc = _r + 2 * _dr, _c + 2 * _dc
                    if 0 <= _tr < 5 and 0 <= _tc < 5:
                        _JUMPS.append((_r * 5 + _c, _nr * 5 + _nc, _tr * 5 + _tc))
JF = np.array([j[0] for j in _JUMPS])
JM = np.array([j[1] for j in _JUMPS])
JT = np.array([j[2] for j in _JUMPS])
_NBR_INT = [int(m) for m in NBR]
_JUMPS_FROM = [[(mid, to) for (f, mid, to) in _JUMPS if f == sq] for sq in range(N)]


def bits(masks) -> np.ndarray:
    """The 25 occupancy bits of every bitboard in ``masks``, as float32 rows."""
    m = np.asarray(masks, dtype=np.int64)
    return ((m[:, None] >> np.arange(N)) & 1).astype(np.float32)


def transform_masks(masks, perm: np.ndarray) -> np.ndarray:
    """Every bitboard in ``masks`` with each cell ``i`` moved to cell ``perm[i]``."""
    b = bits(masks).astype(np.int64)
    out = np.zeros(len(b), dtype=np.int64)
    for i in range(N):
        out |= b[:, i] << perm[i]
    return out


def features(t, g, placed, captured) -> np.ndarray:
    """Feature matrix ``(n, 111)``: tiger, goat and empty planes, jumpable goats, goats in hand, captured one-hot and tiger
    mobility statistics. ``t`` and ``g`` are bitboards (bit ``5 * row + col``)."""
    t = np.asarray(t, dtype=np.int64)
    g = np.asarray(g, dtype=np.int64)
    tb, gb = bits(t), bits(g)
    eb = 1.0 - tb - gb
    n = len(t)
    # Per-square step counts for tigers, jump availability, and the distinct goats that can be jumped.
    step = np.zeros((n, N), dtype=np.float32)
    for sq in range(N):
        step[:, sq] = bits(NBR[sq] & ~(t | g) & FULL).sum(1)
    jump_ok = tb[:, JF] * gb[:, JM] * eb[:, JT]
    jumps_from = np.zeros((n, N), dtype=np.float32)
    jumpable = np.zeros((n, N), dtype=np.float32)
    np.add.at(jumps_from.T, JF, jump_ok.T)
    np.maximum.at(jumpable.T, JM, jump_ok.T)
    moves = tb * (step + jumps_from)
    trapped = (tb * (moves == 0)).sum(1, keepdims=True)
    extra = np.concatenate([
        (tb * step).sum(1, keepdims=True) / 16.0,
        (tb * jumps_from).sum(1, keepdims=True) / 4.0,
        jumpable.sum(1, keepdims=True) / 4.0,
        trapped / 4.0,
        ((moves * tb) > 0).sum(1, keepdims=True) / 4.0,
    ], axis=1)
    hand = ((20 - np.asarray(placed)) / 20.0).astype(np.float32)[:, None]
    cap = np.eye(5, dtype=np.float32)[np.minimum(np.asarray(captured), 4)]
    return np.concatenate([tb, gb, eb, jumpable, hand, cap, extra], axis=1).astype(np.float32)


def features_one(t: int, g: int, placed: int, captured: int) -> np.ndarray:
    """``features`` of a single position by integer bit operations: the same values, much faster for small batches."""
    t, g = int(t), int(g)
    empty = ~(t | g) & FULL
    x = np.zeros(FEATURE_DIM, dtype=np.float32)
    steps_total = jumps_total = trapped = mobile = 0
    jumpable = 0
    tt = t
    while tt:
        sq = (tt & -tt).bit_length() - 1
        tt &= tt - 1
        x[sq] = 1.0
        s = (_NBR_INT[sq] & empty).bit_count()
        j = 0
        for mid, to in _JUMPS_FROM[sq]:
            if g >> mid & 1 and empty >> to & 1:
                j += 1
                jumpable |= 1 << mid
        steps_total += s
        jumps_total += j
        if s + j == 0:
            trapped += 1
        else:
            mobile += 1
    for plane, mask in ((1, g), (2, empty), (3, jumpable)):
        while mask:
            sq = (mask & -mask).bit_length() - 1
            mask &= mask - 1
            x[plane * N + sq] = 1.0
    x[4 * N] = (20 - placed) / 20.0
    x[4 * N + 1 + min(int(captured), 4)] = 1.0
    base = 4 * N + 6
    x[base] = steps_total / 16.0
    x[base + 1] = jumps_total / 4.0
    x[base + 2] = jumpable.bit_count() / 4.0
    x[base + 3] = trapped / 4.0
    x[base + 4] = mobile / 4.0
    return x


# --------------------------------------------------------------------------------------------------------------------
# Network, layer files and evaluation
# --------------------------------------------------------------------------------------------------------------------

class Net(nn.Module):
    """111 -> 256 -> 256 -> 128 -> 1, ReLU, tanh output."""

    def __init__(self) -> None:
        super().__init__()
        self.f = nn.Sequential(nn.Linear(FEATURE_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128),
                               nn.ReLU(), nn.Linear(128, 1), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x).squeeze(-1)


def layer_name(p: int) -> str:
    return f"layer{p:02d}.pt"


def save_layer(net: Net, out: str, p: int) -> str:
    """Write ``net``'s weights as layer ``p`` of the values directory ``out``; returns the file path."""
    path = os.path.join(out, layer_name(p))
    torch.save(net.state_dict(), path)
    return path


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict:
    """The repository's HEAD commit and whether the working tree differs from it."""
    def run(*args: str) -> str:
        return subprocess.run(["git", "-C", _REPO, *args], check=True, capture_output=True, text=True).stdout.strip()
    try:
        return {"git_commit": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": None}


def write_manifest(out: str, positions_sha256: str, sampler: Optional[dict], fit_settings: dict, layer_stats: dict) -> dict:
    """Write ``manifest.json`` in ``out``: the positions' hash, settings, per-layer statistics, every layer file's SHA-256
    and the git commit."""
    files = sorted(f for f in os.listdir(out) if f.startswith("layer") and f.endswith(".pt"))
    manifest = {
        "exact_from": EXACT_FROM, "label_layer": LABEL_LAYER, "feature_dim": FEATURE_DIM,
        "positions_sha256": positions_sha256, "sampler": sampler, "fit": fit_settings,
        "layers": {str(p): layer_stats[p] for p in sorted(layer_stats, reverse=True)},
        "layer_files": {f: sha256_file(os.path.join(out, f)) for f in files},
        **git_state(),
    }
    with open(os.path.join(out, MANIFEST), "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    return manifest


def load_layers(path: str = DEFAULT_VALUES) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Every layer of the values directory as ``(weight, bias)`` pairs with weights shaped ``(in, out)``.

    Each layer file is checked against the SHA-256 in the manifest first; a missing or changed file raises ``ValueError``
    naming it."""
    root = resolve_values(path)
    with open(os.path.join(root, MANIFEST)) as f:
        manifest = json.load(f)
    layers: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for name, digest in manifest["layer_files"].items():
        file = os.path.join(root, name)
        if not os.path.exists(file):
            raise ValueError(f"layer file {name} listed in {MANIFEST} is missing from {root}")
        with open(file, "rb") as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"layer file {name} does not match the SHA-256 in {MANIFEST}")
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        indices = sorted({k.split(".")[1] for k in state}, key=int)
        layers[int(name[len("layer"):-len(".pt")])] = [
            (state[f"f.{i}.weight"].numpy().T.copy(), state[f"f.{i}.bias"].numpy().copy()) for i in indices]
    return layers


def evaluate_layer(layers: dict, placed: int, t, g, c) -> np.ndarray:
    """The goats' value of goat-to-move positions with ``placed`` goats placed (tiger and goat bitboards ``t`` and ``g``,
    captured goats ``c``), from the fitted layer, with NumPy only."""
    t, g, c = (np.atleast_1d(np.asarray(a)) for a in (t, g, c))
    x = np.stack([features_one(a, b, placed, int(k)) for a, b, k in zip(t, g, c)]) if len(t) else np.zeros((0, FEATURE_DIM), np.float32)
    net = layers[placed]
    for i, (w, b) in enumerate(net):
        x = x @ w + b
        x = np.maximum(x, 0.0) if i < len(net) - 1 else np.tanh(x)
    return x[:, 0]


# --------------------------------------------------------------------------------------------------------------------
# Sampler
# --------------------------------------------------------------------------------------------------------------------

class BoardPlayer:
    """The greedy player on the campaign's board score: it picks the legal move whose resulting position is best for its
    role by ``CompetitiveReward("goat").potential`` (read from the goats' side, negated for the tigers)."""

    def __init__(self, role: str) -> None:
        from .baghchal.reward import CompetitiveReward
        self.potential = CompetitiveReward("goat").potential
        self.sign = 1.0 if role == "goat" else -1.0

    def value(self, state) -> float:
        terminal = {"goats-win": 1.0, "tigers-win": -1.0, "draw": 0.0}
        if state.status != "playing":
            return self.sign * terminal[state.status]
        return self.sign * self.potential(state)

    def act(self, state, legal, rng) -> int:
        from .baghchal import encoding
        best, choice = -9.0, legal[0]
        for a in legal:
            score = self.value(encoding.apply_encoded_action(state, a)) + 1e-9 * rng.random()
            if score > best:
                best, choice = score, a
        return int(choice)


class Noisy:
    """``base`` that plays a uniformly random legal move with probability ``eps``."""

    def __init__(self, base, eps: float) -> None:
        self.base, self.eps = base, eps

    def act(self, state, legal, rng) -> int:
        if self.eps and rng.random() < self.eps:
            return int(legal[int(rng.integers(len(legal)))])
        return self.base.act(state, legal, rng)


def check_exact_players(values: str) -> str:
    """Fail fast unless ``values`` is a values directory ``ExactScore`` can read: a ``manifest.json`` whose layer hashes
    ``load_layers`` verifies, with every fitted layer present. Returns the SHA-256 of the manifest."""
    root = resolve_values(values)
    manifest = os.path.join(root, MANIFEST)
    if not os.path.exists(manifest):
        raise FileNotFoundError(f"--exact-players {values!r}: no {MANIFEST} in {root!r}; fit pass 1 first")
    layers = load_layers(root)
    missing = [p for p in range(EXACT_FROM) if p not in layers]
    if missing:
        raise ValueError(f"--exact-players {values!r} has no layer for {missing}")
    return sha256_file(manifest)


def _base_player(name: str, role: str, exact_players: Optional[str] = None):
    if name == "board":
        return BoardPlayer(role)
    if name == "exact":
        if exact_players is None:
            raise ValueError("the 'exact' base player needs exact_players, the values directory it reads")
        # Imported here: exact_score imports this module. ``shared`` builds the score once per process.
        from .exact_players import ExactScorePlayer
        from .exact_score import shared
        return ExactScorePlayer(shared(exact_players), epsilon=0.0, mode="greedy")
    from .evaluation.anchors import make_anchor
    return make_anchor(name)


def sampler_settings(games: int, seed: int, exact_players: Optional[str] = None) -> dict:
    """The sampler's settings. With ``exact_players`` the pass-2 bases and the values directory it reads, with the SHA-256 of
    that directory's manifest, are recorded as well."""
    settings = {"games": games, "seed": seed, "game_seed": f"seed * {SEED_STRIDE} + game index", "bases": list(BASES),
                "random_move_rates": list(RANDOM_RATES), "plies": PLIES, "opening_plies": 4,
                "positions": "every placement-phase state met, both sides to move, distinct"}
    if exact_players is not None:
        settings["bases"] = list(EXACT_BASES)
        settings["exact_players"] = {"values": exact_players,
                                     "manifest_sha256": sha256_file(os.path.join(resolve_values(exact_players), MANIFEST))}
    return settings


def draw_players(game_seed: int, bases: Sequence[str] = BASES) -> list[tuple[str, float]]:
    """The (base player, random-move rate) of the goat and of the tiger in the game with ``game_seed``. The draws come from a
    generator keyed by ``(game_seed, 1)`` (the base is drawn uniformly from ``bases``), independent of the game's random opening, which ``play_game`` draws from
    ``default_rng(game_seed)``, and of the players' own stream (``game_seed + 1_000_003``)."""
    rng = np.random.default_rng([game_seed, 1])
    return [(bases[int(rng.integers(len(bases)))], RANDOM_RATES[int(rng.integers(len(RANDOM_RATES)))]) for _ in range(2)]


def _sample_task(args: tuple) -> list[tuple[int, int, int, int, int]]:
    """``(seed, start, count)`` or, for pass 2, ``(seed, start, count, exact_players)``."""
    seed, start, count = args[:3]
    exact_players = args[3] if len(args) > 3 else None
    bases = BASES if exact_players is None else EXACT_BASES
    from .evaluation.play import play_game
    cache: dict = {}
    rows = []
    for i in range(start, start + count):
        game_seed = seed * SEED_STRIDE + i
        players = {}
        for role, (name, rate) in zip(("goat", "tiger"), draw_players(game_seed, bases)):
            if (name, role) not in cache:
                cache[name, role] = _base_player(name, role, exact_players)
            players[role] = Noisy(cache[name, role], rate)
        result = play_game(players["goat"], players["tiger"], seed=game_seed, trace=True, max_plies=PLIES)
        for _, state, _ in result.trace:
            if state.phase != "placement":
                continue
            t, g = placement.masks(state)
            rows.append((t, g, 1 if state.current == "tiger" else 0, state.goats_placed_total, state.goats_captured))
    return rows


@contextlib.contextmanager
def worker_pool(workers: int):
    """A pool of ``workers`` processes, or ``None`` to run in this process (one worker)."""
    if workers <= 1:
        yield None
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("forkserver")) as pool:
        yield pool


def _map(pool: Optional[ProcessPoolExecutor], fn, tasks: list) -> list:
    return list(pool.map(fn, tasks)) if pool is not None else [fn(task) for task in tasks]


def sample_positions(games: int, seed: int, workers: int, out: str, log=print, exact_players: Optional[str] = None) -> np.ndarray:
    """Play ``games`` games and write the distinct placement positions to ``out`` (``t g side placed captured`` and the
    sampler settings). Game ``i`` is seeded with ``seed * 1_000_003 + i``; the result does not depend on ``workers``.

    With ``exact_players``, a values directory (pass 1's fit), each side's base player is drawn from ``EXACT_BASES`` and the
    ``"exact"`` base is the exact-score greedy player reading that directory. The directory is verified before any game."""
    extra: tuple = ()
    if exact_players is not None:
        check_exact_players(exact_players)
        extra = (exact_players,)
    tasks = [(seed, s, min(GAMES_PER_TASK, games - s), *extra) for s in range(0, games, GAMES_PER_TASK)]
    rows: list = []
    with worker_pool(workers) as pool:
        for part in _map(pool, _sample_task, tasks):
            rows.extend(part)
    a = np.unique(np.array(rows, dtype=np.int64).reshape(-1, 5), axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, t=a[:, 0].astype(np.uint32), g=a[:, 1].astype(np.uint32), side=a[:, 2].astype(np.int8),
                        placed=a[:, 3].astype(np.int8), captured=a[:, 4].astype(np.int8),
                        settings=np.array(json.dumps(sampler_settings(games, seed, exact_players))))
    log(f"{len(rows)} states, {len(a)} distinct -> {out}")
    log("goats placed: goat-to-move positions, tiger-to-move positions")
    for p in range(20):
        sel = a[:, 3] == p
        log(f"{p:2d} {int((sel & (a[:, 2] == 0)).sum())} {int((sel & (a[:, 2] == 1)).sum())}")
    return a


# --------------------------------------------------------------------------------------------------------------------
# Fitter
# --------------------------------------------------------------------------------------------------------------------

def _exact_chunk(args) -> list[int]:
    t, g, p, c = args
    return [placement.placement_value(int(a), int(b), 0, p, int(k)) for a, b, k in zip(t, g, c)]


def _chunks(n: int) -> list[np.ndarray]:
    return [i for i in np.array_split(np.arange(n), max(1, math.ceil(n / CHUNK))) if len(i)]


def exact_labels(t: np.ndarray, g: np.ndarray, p: int, c: np.ndarray, pool: Optional[ProcessPoolExecutor]) -> np.ndarray:
    """Exact results (1, 0, -1) for the goats of goat-to-move positions with ``p`` goats placed."""
    parts = _map(pool, _exact_chunk, [(t[i], g[i], p, c[i]) for i in _chunks(len(t))])
    return np.array([v for part in parts for v in part], dtype=np.float32)


def predict(net: Net, t, g, p: int, c, batch: int = 200_000) -> np.ndarray:
    out = np.empty(len(t), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(t), batch):
            x = torch.from_numpy(features(t[i:i + batch], g[i:i + batch], np.full(len(t[i:i + batch]), p), c[i:i + batch]))
            out[i:i + batch] = net(x).numpy()
    return out


def _expand_chunk(args):
    t, g, p, c, seed_key, k = args
    rng = np.random.default_rng(seed_key)
    entries, picks = [], []
    for j, (a, b, cc) in enumerate(zip(t, g, c)):
        e = placement.expand(int(a), int(b), p, int(cc))
        e["owner"] = np.full(len(e["t"]), j, dtype=np.int64)
        entries.append(e)
        live = np.flatnonzero(e["final"] == 0)
        if k and len(live):
            pick = rng.choice(live, size=min(k, len(live)), replace=False)
            picks.append(np.stack([e["t"][pick].astype(np.int64), e["g"][pick].astype(np.int64), e["c"][pick].astype(np.int64)], 1))
    cat = {key: np.concatenate([e[key] for e in entries]) for key in entries[0]}
    return cat, (np.concatenate(picks) if picks else np.zeros((0, 3), dtype=np.int64))


def expand_all(t: np.ndarray, g: np.ndarray, p: int, c: np.ndarray, pool: Optional[ProcessPoolExecutor], k: int = 0, seed: int = 0):
    """Every (placement, reply) pair of every position, with the index of its position in ``owner``, and ``k`` randomly
    picked non-final children per position (drawn with a generator seeded by ``(seed, chunk)``)."""
    idx = _chunks(len(t))
    parts = _map(pool, _expand_chunk, [(t[i], g[i], p, c[i], [seed, n], k) for n, i in enumerate(idx)])
    offsets = np.cumsum([0] + [len(i) for i in idx])[:-1]
    cat = {key: np.concatenate([part[0][key] + (off if key == "owner" else 0) for part, off in zip(parts, offsets)])
           for key in parts[0][0]}
    return cat, np.concatenate([part[1] for part in parts])


def backup(entries: dict, n_states: int, child_value: np.ndarray) -> np.ndarray:
    """Maximum over placements of the minimum over replies; ``child_value`` gives the values of the non-final entries."""
    v = entries["value"].astype(np.float32)
    live = entries["final"] == 0
    v[live] = child_value
    owner, parent = entries["owner"], entries["parent"].astype(np.int64)
    key = owner * 32 + parent
    uniq, inv = np.unique(key, return_inverse=True)
    per_place = np.full(len(uniq), np.inf, dtype=np.float32)
    np.minimum.at(per_place, inv, v)
    out = np.full(n_states, -np.inf, dtype=np.float32)
    np.maximum.at(out, uniq // 32, per_place)
    return out


def augment(t, g, c, y):
    """The positions under each of the 8 board symmetries, with their labels repeated."""
    ts = [transform_masks(t, perm) for perm in CELL_PERMS]
    gs = [transform_masks(g, perm) for perm in CELL_PERMS]
    return np.concatenate(ts), np.concatenate(gs), np.tile(c, 8), np.tile(y, 8)


def train(t, g, p: int, c, y, epochs: int, seed: int = 0):
    """Fit one layer: 5% of the positions held out, the rest augmented with the symmetries; Adam with a cosine schedule over
    ``epochs`` on the squared error. Returns the network and its statistics."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(t))
    n_hold = int(HOLDOUT * len(t))
    hold, fit = order[:n_hold], order[n_hold:]
    ta, ga, ca, ya = augment(t[fit], g[fit], c[fit], y[fit])
    x = torch.from_numpy(features(ta, ga, np.full(len(ta), p), ca))
    yt = torch.from_numpy(ya)
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), BATCH):
            b = perm[i:i + BATCH]
            loss = ((net(x[b]) - yt[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    ph = predict(net, t[hold], g[hold], p, c[hold])
    held = len(hold) > 0
    stats = {"n": int(len(t)),
             "holdout_mse": float(((ph - y[hold]) ** 2).mean()) if held else None,
             "holdout_sign_agree": float((np.sign(np.round(ph)) == np.sign(np.round(y[hold]))).mean()) if held else None,
             "target_mean": float(y.mean()), "target_std": float(y.std()), "pred_std": float(ph.std()) if held else 0.0}
    return net, stats


def fit_values(positions: str, out: str, workers: int, epochs: int, threads: int = DEFAULT_THREADS, log=print) -> dict:
    """Fit layers ``LABEL_LAYER`` down to 0 from the sampled positions and write them with the manifest to ``out``."""
    torch.set_num_threads(threads)
    os.makedirs(out, exist_ok=True)
    data = np.load(positions)
    goat = data["side"] == 0
    layer = {}
    for p in range(LABEL_LAYER + 1):
        sel = goat & (data["placed"] == p)
        layer[p] = tuple(data[k][sel].astype(np.int64) for k in ("t", "g", "captured"))
        if not len(layer[p][0]):
            raise ValueError(f"{positions} has no goat-to-move positions with {p} goats placed")
    with worker_pool(workers) as pool:
        # The positions each layer will be asked about: grandchildren of the layer below's sampled positions.
        extra = {p: np.zeros((0, 3), dtype=np.int64) for p in range(EXACT_FROM + 1)}
        for p in range(EXACT_FROM):
            t, g, c = layer[p]
            _, extra[p + 1] = expand_all(t, g, p, c, pool, k=GRANDCHILDREN, seed=p)
        stats_by_layer: dict[int, dict] = {}
        nets: dict[int, Net] = {}
        for p in range(LABEL_LAYER, -1, -1):
            t0 = time.time()
            t, g, c = layer[p]
            if len(extra[p]):
                key = np.unique(np.stack([np.concatenate([t, extra[p][:, 0]]), np.concatenate([g, extra[p][:, 1]]),
                                          np.concatenate([c, extra[p][:, 2]])], 1), axis=0)
                t, g, c = key[:, 0], key[:, 1], key[:, 2]
            if p == LABEL_LAYER:
                y = exact_labels(t, g, p, c, pool)
                source = "exact search"
            else:
                entries, _ = expand_all(t, g, p, c, pool)
                live = entries["final"] == 0
                child = predict(nets[p + 1], entries["t"][live].astype(np.int64), entries["g"][live].astype(np.int64), p + 1,
                                entries["c"][live].astype(np.int64))
                y = backup(entries, len(t), child)
                source = f"backup through layer {p + 1}"
            net, stats = train(t, g, p, c, y, epochs, seed=p)
            nets[p] = net
            save_layer(net, out, p)
            stats.update(source=source, seconds=round(time.time() - t0, 1))
            stats_by_layer[p] = stats
            log(f"layer {p:2d}: {stats}")
    settings = {"epochs": epochs, "grandchildren": GRANDCHILDREN, "holdout": HOLDOUT, "batch": BATCH, "optimizer": "Adam",
                "learning_rate": LEARNING_RATE, "schedule": "cosine over epochs", "augmentation": "8 board symmetries",
                "seed": "layer index", "torch_threads": threads, "torch": torch.__version__, "numpy": np.__version__}
    sampler = json.loads(str(data["settings"])) if "settings" in data.files else None
    return write_manifest(out, sha256_file(positions), sampler, settings, stats_by_layer)


# --------------------------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training.exact_values", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="sample placement positions from games between varied players")
    s.add_argument("--games", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--exact-players", metavar="DIR", default=None,
                   help="pass 2: values directory (a pass-1 fit) read by the exact-score players that join the base players")
    s.add_argument("--out", required=True)
    f = sub.add_parser("fit", help="fit layers 13..0 to the sampled positions")
    f.add_argument("--positions", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--workers", type=int, default=1)
    f.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    f.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="torch threads")
    args = parser.parse_args(argv)
    if args.command == "sample":
        sample_positions(args.games, args.seed, args.workers, args.out, exact_players=args.exact_players)
    else:
        fit_values(args.positions, args.out, args.workers, args.epochs, args.threads)


if __name__ == "__main__":
    main(sys.argv[1:])
