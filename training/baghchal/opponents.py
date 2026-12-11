"""Opponents for self-play training and evaluation.

An opponent plays one role and is asked for an encoded action id from the
current legal set. All opponents re-derive legality from the engine; they
never invent actions.
"""

from __future__ import annotations

from typing import Optional, Protocol, Sequence

import numpy as np
import torch

from . import encoding, safe_mask
from .rules import GameState


class Opponent(Protocol):
    """Plays one role. ``legal_ids`` are the engine's legal encoded actions."""

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        ...


class RandomOpponent:
    """Uniformly random legal action."""

    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        self.rng = rng if rng is not None else np.random.default_rng()

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        return int(legal_ids[int(rng.integers(len(legal_ids)))])


class PolicyOpponent:
    """Plays a trained policy deterministically (masked argmax).

    With ``goat_mask`` != ``"legal"`` (goat role only), the policy is masked with
    that goat action mask (``safe_mask.GOAT_MASK_MODES``) instead of the plain
    legal mask — always the mask the goat was trained under."""

    def __init__(
        self,
        policy: torch.nn.Module,
        role: str,
        device: str = "cpu",
        goat_mask: str = "legal",
    ) -> None:
        self.policy = policy
        self.role = role
        self.device = device
        self.goat_mask = goat_mask if role == "goat" else "legal"
        policy.eval()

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
            logits = self.policy(obs)[0]
        legal_t = torch.zeros(encoding.ACTION_COUNT, dtype=torch.bool, device=self.device)
        legal_t[torch.tensor(legal, dtype=torch.long, device=self.device)] = True
        masked = logits.masked_fill(~legal_t, float("-inf"))
        return int(torch.argmax(masked).item())


class EpisodePool:
    """Weighted mixture of opponents, sampled **once per episode**.

    ``begin_episode()`` draws the opponent that plays the whole next game;
    ``act`` delegates to it, so a game is never played against a blend of the
    pool's members. Weights are
    normalized on construction. Environments call ``begin_episode`` from
    ``reset()``."""

    def __init__(
        self,
        entries: list[tuple[Opponent, float]],
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if not entries:
            raise ValueError("EpisodePool needs at least one entry")
        self.opponents = [entry[0] for entry in entries]
        weights = np.array([entry[1] for entry in entries], dtype=np.float64)
        if (weights <= 0).any():
            raise ValueError("Opponent weights must be positive")
        self.weights = weights / weights.sum()
        self.rng = rng if rng is not None else np.random.default_rng()
        self.current: Opponent = self.opponents[0]
        self.begin_episode()

    def begin_episode(self) -> None:
        idx = int(self.rng.choice(len(self.opponents), p=self.weights))
        self.current = self.opponents[idx]

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        return self.current.act(state, legal_ids, rng)
