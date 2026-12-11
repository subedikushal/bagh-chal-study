"""Opponents built from learners, and the per-role training pool.

``StochasticPolicyOpponent`` plays a policy the way it acts in training
(sampled from the masked softmax) using the *caller-supplied* numpy generator, so it never touches the source
learner's RNG or counters. ``snapshot=True`` freezes a deep copy.
"""

from __future__ import annotations

import copy
from typing import Optional, Sequence

import numpy as np
import torch

from .baghchal import encoding, safe_mask
from .baghchal.opponents import EpisodePool, Opponent, RandomOpponent
from .baghchal.rules import GameState


class StochasticPolicyOpponent:
    def __init__(
        self,
        policy: torch.nn.Module,
        role: str,
        mode: str = "sample",
        epsilon: float = 0.05,
        device: str = "cpu",
        goat_mask: str = "legal",
        snapshot: bool = False,
    ) -> None:
        if mode != "sample":
            raise ValueError(f"mode must be 'sample', got {mode!r}")
        self.policy = copy.deepcopy(policy).eval() if snapshot else policy
        self.role = role
        self.mode = mode
        self.epsilon = float(epsilon)
        self.device = device
        self.goat_mask = goat_mask if role == "goat" else "legal"

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        legal = list(legal_ids)
        if self.goat_mask != "legal" and state.status == "playing":
            mask = np.zeros(encoding.ACTION_COUNT, dtype=np.int8)
            mask[legal] = 1
            allowed = safe_mask.goat_mask(state, mask, self.goat_mask)
            allowed_ids = [a for a in legal if allowed[a]]
            if allowed_ids:
                legal = allowed_ids
        obs = torch.from_numpy(encoding.encode_state(state)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.policy(obs)[0].double().cpu().numpy()
        sel = logits[legal]
        sel = sel - sel.max()
        probs = np.exp(sel)
        probs /= probs.sum()
        return int(legal[int(rng.choice(len(legal), p=probs))])


class AlphaBetaOpponent:
    """Fixed-depth alpha-beta (C++), the same players as the evaluation anchors ``ab<depth>``."""

    def __init__(self, depth: int) -> None:
        from .evaluation.anchors import AlphaBetaPlayer

        self.depth = int(depth)
        self._player = AlphaBetaPlayer(depth)

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        return self._player.act(state, legal_ids, rng)


def build_role_pool(
    latest: Opponent,
    snapshots: Sequence[Opponent],
    rng: np.random.Generator,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
    anchors: Sequence[Opponent] = (),
    anchor_weight: float = 0.0,
    exact: Optional[Opponent] = None,
    exact_weight: float = 0.0,
) -> EpisodePool:
    """Opponent pool for one learner: the other learner's ``latest`` policy
    (``weights[0]``), a uniformly drawn earlier ``snapshot`` (``weights[1]``
    split evenly), and uniform-random play (``weights[2]``). Sampled per episode.
    ``anchors`` (alpha-beta opponents) take ``anchor_weight`` of the total probability,
    split evenly; the other entries keep their relative weights within the rest. ``exact`` (the exact-score opponent) takes
    ``exact_weight`` of it in the same way, alongside the anchors; without it the entries and the random draws are as
    before."""
    w_latest, w_snap, w_random = weights
    entries: list[tuple[Opponent, float]] = [(latest, w_latest)]
    if snapshots:
        per = w_snap / len(snapshots)
        entries.extend((s, per) for s in snapshots)
    entries.append((RandomOpponent(rng), w_random))
    anchor_share = anchor_weight if anchors and anchor_weight > 0 else 0.0
    exact_share = exact_weight if exact is not None and exact_weight > 0 else 0.0
    if anchor_share or exact_share:
        rest = 1.0 - anchor_share - exact_share
        if rest <= 0:
            raise ValueError("anchor and exact opponent weights must leave room for the other opponents")
        base_total = sum(w for _, w in entries)
        entries = [(o, w * rest / base_total) for o, w in entries]
        if anchor_share:
            entries.extend((a, anchor_share / len(anchors)) for a in anchors)
        if exact_share:
            entries.append((exact, exact_share))
    return EpisodePool(entries, rng)
