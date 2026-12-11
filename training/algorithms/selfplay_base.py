"""Shared self-play loop for AlphaZero and MuZero.

Both algorithms play *both* roles with MCTS guided by one network, sampling the
move from the visit counts (temperature 1 for the first ``temp_plies`` plies,
greedy afterwards) with Dirichlet noise at the root. They differ only in the
model adapter used by the search and in how a finished game is stored/trained
on (``_store``, ``train_step``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from ..baghchal import encoding, rules
from ..baghchal.adjudication import RepetitionTracker
from ..baghchal.reward import SAFE_GOAT_WEIGHT, CompetitiveReward, RewardModel, placement_rescue_reward
from ..exact_values import DEFAULT_VALUES
from . import search
from .common import ACT_COUNT

POTENTIALS = ("board", "exact")


def mover_targets(movers: list[str], winner: Optional[str]) -> list[float]:
    """Outcome ``z`` for each ply from the perspective of the side that moved."""
    if winner is None:
        return [0.0] * len(movers)
    return [1.0 if m == winner else -1.0 for m in movers]


def make_potential(reward="shaped", safe_goat_weight=SAFE_GOAT_WEIGHT, placement_defense=True, tactical_board=True,
                   potential="board", values=DEFAULT_VALUES):
    """Phi(state) for the *side to move* (role-specific potentials of ``baghchal/reward.py``, no
    blunder term). Shaping by Phi is equivalent to initialising the value function with it
    (Wiewiora 2003): the search leaf value is ``network + Phi`` and the network learns the residual
    ``z - Phi``, which gives AlphaZero/MuZero the same dense information the model-free learners get
    from the shaped reward. ``potential="exact"`` (competitive reward only) takes the potential from the exact score of the
    values directory ``values`` instead of the board score."""
    if potential not in POTENTIALS:
        raise ValueError(f"potential must be one of {POTENTIALS}, got {potential!r}")
    if potential == "exact":
        from ..exact_score import ExactReward

        if reward != "competitive":
            raise ValueError("the exact potential requires the competitive reward")
        exact = {r: ExactReward(r, values=values) for r in ("goat", "tiger")}
        return lambda state: exact[state.current].potential(state)
    models = {r: CompetitiveReward(r, safe_goat_weight, placement_defense, tactical_board) if reward == "competitive" else RewardModel(role=r, blunder_scale=0.0)
              for r in ("goat", "tiger")}
    return lambda state: models[state.current].potential(state)


@dataclass
class GameRecord:
    obs: list = field(default_factory=list)
    pi: list = field(default_factory=list)
    legal: list = field(default_factory=list)
    movers: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    searched: list = field(default_factory=list)   # True where the ply was chosen by search (has a policy target)
    phi: list = field(default_factory=list)        # potential of the mover at each ply (0 when unshaped)
    winner: Optional[str] = None
    status: str = "playing"
    plies: int = 0
    captures: int = 0

    placement_rewards: list[float] = field(default_factory=list)

    @property
    def z(self) -> list[float]:
        targets = mover_targets(self.movers, self.winner)
        future = 0.0
        for i in reversed(range(len(self.placement_rewards))):
            future = self.placement_rewards[i] - future
            targets[i] += future
        return targets

    @property
    def rewards(self) -> list[float]:
        """Reward each ply's mover received: +1 on the ply that won the game, else 0."""
        r = [0.0] * len(self.movers)
        if self.winner is not None and self.plies == len(self.movers) and self.movers:
            if self.movers[-1] == self.winner:
                r[-1] = 1.0
        return r


class SelfPlayBase:
    """Subclasses set ``self.net``, ``self._model`` and implement ``_store``/``train_step``."""

    sims: int
    c_puct: float
    dirichlet: tuple[float, float]
    random_frac: float = 0.0
    symmetric_training: bool = False
    trap_frac: float = 0.0
    trap_epsilon: float = 0.1
    _trap = None
    shaped: bool = False
    potential: str = "board"
    exact_values: str = DEFAULT_VALUES
    _phi = staticmethod(lambda state: 0.0)
    temp_plies: int
    rng: np.random.Generator
    steps: dict

    def _store(self, rec: GameRecord) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _exact_fields(self) -> dict:
        """The potential and the values it was computed from; empty for the board potential, so default runs record nothing new."""
        if self.potential != "exact":
            return {}
        from ..exact_score import shared

        return {"potential": "exact", "exact_values": shared(self.exact_values).signature()}

    def _set_options(self, symmetric_training: bool, trap_frac: float, trap_epsilon: float) -> None:
        """Validate and store the opt-in options (they are set through the constructor only; assigning them later builds no
        trap player). Call after ``random_frac`` and the potential are set. With the defaults nothing
        is built, drawn or recorded, so default runs are unchanged."""
        if not 0.0 <= trap_frac <= 1.0:
            raise ValueError(f"trap_frac must lie in [0, 1], got {trap_frac!r}")
        if trap_frac > 0 and self.potential != "exact":
            raise ValueError("trap games need the exact potential (potential='exact')")
        if self.random_frac + trap_frac > 1.0 + 1e-9:
            raise ValueError(f"random_frac + trap_frac must not exceed 1, got {self.random_frac!r} + {trap_frac!r}")
        self.symmetric_training = bool(symmetric_training)
        self.trap_frac, self.trap_epsilon = float(trap_frac), float(trap_epsilon)
        if self.trap_frac > 0:
            from ..exact_players import ExactScorePlayer
            from ..exact_score import shared

            self._trap = ExactScorePlayer(shared(self.exact_values), self.trap_epsilon, "trap")

    def _option_fields(self) -> dict:
        """The options as a record keeps them, only when set: symmetric training, and the trap games with their player's epsilon
        and the random fraction they share the games with, so that a checkpoint reloads with fractions that still add up."""
        return {**({"symmetric_training": True} if self.symmetric_training else {}),
                **({"trap_frac": self.trap_frac, "trap_epsilon": self.trap_epsilon, "random_frac": self.random_frac}
                   if self.trap_frac > 0 else {})}

    @staticmethod
    def _restore_options(kwargs: dict, meta: dict) -> None:
        """For ``load``: a checkpoint resumes with the options it was trained with, unless the caller overrides them."""
        kwargs.setdefault("symmetric_training", meta.get("symmetric_training", False))
        kwargs.setdefault("trap_frac", meta.get("trap_frac", 0.0))
        kwargs.setdefault("trap_epsilon", meta.get("trap_epsilon", 0.1))
        if "trap_frac" in meta and "random_frac" in meta:
            kwargs.setdefault("random_frac", meta["random_frac"])     # only with the trap fraction: other checkpoints keep the default

    def check_exact_values(self, meta: dict) -> None:
        """Refuse a checkpoint trained on other exact values than the ones this agent reads."""
        if self.potential == "exact" and meta.get("exact_values") != self._exact_fields()["exact_values"]:
            raise ValueError(f"the checkpoint was trained on other exact values than {self.exact_values!r}")

    def play_game(self, max_plies: int = 600, on_decision=None) -> GameRecord:
        """One game. With probability ``random_frac`` a randomly chosen role is
        played by uniform-random moves (the same 20% random-opponent share the
        model-free pools use) and only the other, searching role is trained;
        with probability ``trap_frac`` it is played by the trap player of the exact score instead, and again only the
        searching role is trained; otherwise the network searches for both sides. One draw ``u`` decides the kind
        (random below ``random_frac``, trap below ``random_frac + trap_frac``), a second the role; both are made only
        when ``random_frac`` or ``trap_frac`` is positive (the second only for a game with a non-searching side)."""
        state = rules.create_initial_state()
        history = RepetitionTracker() if self.reward == "competitive" else None
        if history is not None:
            history.add(rules.position_signature(state))
        rec = GameRecord()
        other_role, other_kind = None, None
        episode_steps = {'goat': 0, 'tiger': 0}
        if self.random_frac > 0 or self.trap_frac > 0:
            u = self.rng.random()
            if u < self.random_frac:
                other_kind = "random"
            elif u < self.random_frac + self.trap_frac:
                other_kind = "trap"
            if other_kind:
                other_role = "goat" if self.rng.random() < 0.5 else "tiger"
        while state.status == "playing" and rec.plies < max_plies:
            legal = encoding.get_legal_action_ids(state)
            if not legal:
                break
            legal_mask = np.zeros(ACT_COUNT, dtype=bool)
            legal_mask[legal] = True
            if state.current == other_role:
                if other_kind == "random":
                    action = int(legal[int(self.rng.integers(len(legal)))])
                else:
                    if self._trap is None:
                        raise RuntimeError("a trap game was drawn but no trap player exists: set trap_frac through the constructor")
                    action = int(self._trap.act(state, legal, self.rng))
                pi = np.zeros(ACT_COUNT, dtype=np.float32)
                searched = False
            else:
                visits, _ = search.run_mcts(state, self._model, self.sims, self.c_puct, self.rng, self.dirichlet,
                                            history=history, remaining=max_plies - rec.plies)
                temperature = 1.0 if rec.plies < self.temp_plies else 0.0
                action = search.select_action(visits, temperature, self.rng)
                pi = (visits / visits.sum()).astype(np.float32)
                searched = True
            rec.obs.append(encoding.encode_state(state))
            rec.pi.append(pi)
            rec.legal.append(legal_mask)
            rec.movers.append(state.current)
            rec.actions.append(int(action))
            rec.searched.append(searched)
            rec.phi.append(float(self._phi(state)) if self.shaped else 0.0)
            if searched:
                episode_steps[state.current] += 1
            if on_decision is not None:
                counters = {r:self.steps[r] + episode_steps[r] for r in episode_steps}
                on_decision(state, rec.obs[-1], legal_mask, searched, counters)
            before = state
            state = encoding.apply_encoded_action(state, action)
            if history is not None:
                state = history.after_move(state, max_plies)
            if self.placement_defense:
                rec.placement_rewards.append(placement_rescue_reward(before, state))
            rec.plies += 1
        rec.status = state.status
        rec.captures = state.goats_captured
        rec.winner = {"tigers-win": "tiger", "goats-win": "goat"}.get(state.status)
        self._store(rec)
        for m, was_searched in zip(rec.movers, rec.searched):
            if was_searched:
                self.steps[m] += 1
        return rec
