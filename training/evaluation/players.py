"""Evaluation players. All follow the ``Opponent`` protocol used by the engine:
``act(state, legal_ids, rng) -> action id``, choosing only from ``legal_ids``."""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional, Sequence

import numpy as np
import torch

from ..algorithms import search
from ..baghchal import encoding, safe_mask
from ..baghchal.rules import GameState


class RandomPlayer:
    """Uniform over the legal actions."""

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        return int(legal_ids[int(rng.integers(len(legal_ids)))])


def _restricted(state: GameState, legal_ids: Sequence[int], role: str, goat_mask: str) -> Optional[list[int]]:
    """The goat moves ``goat_mask`` keeps, before its fallback: ``None`` when the mask does not apply (a tiger, the
    legal mask, a finished game), and an empty list when every legal move hangs a goat."""
    if role != "goat" or goat_mask == "legal" or state.status != "playing":
        return None
    if goat_mask != "tactical":
        raise ValueError(f"unknown goat mask {goat_mask!r}")
    return [a for a in legal_ids if safe_mask.is_safe_goat_action(state, a)]


def _allowed(state: GameState, legal_ids: Sequence[int], role: str, goat_mask: str) -> list[int]:
    ids = _restricted(state, legal_ids, role, goat_mask)
    return ids if ids else list(legal_ids)


class SafeRandomPlayer:
    """Uniform over the goat moves the safety check (tactical mask) allows, or over all legal moves when none is safe;
    a tiger plays uniformly. It measures what the check achieves with no learned policy behind it.

    ``check`` counts the goat decisions made under the check and those in which no move was safe."""

    def __init__(self, goat_mask: str = "tactical") -> None:
        self.goat_mask = goat_mask
        self.check: Counter = Counter()

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        ids = _restricted(state, legal_ids, state.current, self.goat_mask)
        if ids is not None:
            self.check.update(decisions=1, no_safe=int(not ids))
        ids = ids or list(legal_ids)
        return int(ids[int(rng.integers(len(ids)))])


class _PolicyPlayer:
    """``check`` counts, for a goat played under a mask other than the legal one, the decisions made, those in which
    the mask changed the move the network would have chosen among all legal moves (``overridden``), and those in
    which the mask kept nothing, so that every legal move was allowed (``no_safe``)."""

    def __init__(self, policy: torch.nn.Module, role: str, goat_mask: str = "legal", device: str = "cpu") -> None:
        self.policy = policy.eval()
        self.role = role
        self.goat_mask = goat_mask
        self.device = device
        self.check: Counter = Counter()

    def _logits(self, state: GameState, ids: list[int]) -> np.ndarray:
        obs = torch.from_numpy(encoding.encode_state(state)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.policy(obs)[0].double().cpu().numpy()
        return logits[ids]


class GreedyPolicy(_PolicyPlayer):
    """Masked argmax (ties -> lowest action id): the deterministic policy."""

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        ids = _restricted(state, legal_ids, self.role, self.goat_mask)
        if ids is None:
            ids = list(legal_ids)
            return int(ids[int(np.argmax(self._logits(state, ids)))])
        legal = list(legal_ids)
        logits = self._logits(state, legal)
        unmasked = legal[int(np.argmax(logits))]
        choice = unmasked
        if ids:
            kept = set(ids)
            choice = legal[int(np.argmax(np.where([a in kept for a in legal], logits, -np.inf)))]
        self.check.update(decisions=1, overridden=int(choice != unmasked), no_safe=int(not ids))
        return int(choice)


class SampledPolicy(_PolicyPlayer):
    """Softmax sampling over the allowed legal actions at ``temperature``."""

    def __init__(self, policy, role, temperature: float = 1.0, goat_mask: str = "legal", device: str = "cpu") -> None:
        super().__init__(policy, role, goat_mask, device)
        self.temperature = float(temperature)

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        ids = _allowed(state, legal_ids, self.role, self.goat_mask)
        z = self._logits(state, ids) / self.temperature
        p = np.exp(z - z.max())
        return int(ids[int(rng.choice(len(ids), p=p / p.sum()))])


class SearchPlayer:
    """Plays the most-visited move of an MCTS guided by ``model`` (a ``search.SearchModel``,
    e.g. an AlphaZero/MuZero agent's ``_model``): no exploration noise, temperature 0."""

    def __init__(self, model: Any, sims: int, c_puct: float = 1.5, adjudicate_draws: bool = False) -> None:
        self.model, self.sims, self.c_puct = model, int(sims), float(c_puct)
        self.adjudicate_draws = adjudicate_draws

    def act_with_history(self, state, legal_ids, rng, history, remaining):
        visits, _ = search.run_mcts(state, self.model, self.sims, self.c_puct, rng,
                                    history=history, remaining=remaining)
        return search.select_action(visits, 0.0, rng)

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        visits, _ = search.run_mcts(state, self.model, self.sims, self.c_puct, rng)
        return search.select_action(visits, 0.0, rng)
