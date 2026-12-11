"""Gymnasium environment for training one role of Bagh-Chal.

The agent always plays ``agent_role``; the opponent (any :class:`Opponent`)
plays the other role. One ``step`` is one agent action plus the opponent's
response, so the agent observes its own turn at every call.

Reward is sparse and zero-sum from the agent's perspective: +1 when the
agent's side wins, -1 when it loses, 0 on truncation (max plies). Terminal
rewards are delivered on the step that ends the game.

A dense, state-based reward can be supplied with ``reward_model`` (terminal outcome plus potential-based shaping, see
``reward.py``); it changes what the learner sees during training only, never the observation/action space or the win/loss
outcome used for evaluation.

A side with no legal action in a playing state (a rare goat endgame stall;
the spec defines no pass rule) ends the episode as a zero-reward
truncation — the game cannot continue, and no winner is declared.
"""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np

from . import encoding, rules, safe_mask
from .adjudication import RepetitionTracker
from .encoding import ACTION_COUNT, OBSERVATION_DIM
from .opponents import Opponent, RandomOpponent
from .reward import RewardModel

AGENT_ROLES = ("goat", "tiger")


class BaghChalEnv(gym.Env):
    """Single-role Bagh-Chal with a 650-dim masked discrete action space."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        agent_role: str = "goat",
        opponent: Optional[Opponent] = None,
        max_plies: int = 300,
        seed: Optional[int] = None,
        reward_model: Optional[RewardModel] = None,
        goat_mask: str = "legal",
        adjudicate_draws: bool = False,
    ) -> None:
        super().__init__()
        if agent_role not in AGENT_ROLES:
            raise ValueError(f"agent_role must be one of {AGENT_ROLES}, got {agent_role!r}")
        self.agent_role = agent_role
        self.opponent_role = "tiger" if agent_role == "goat" else "goat"
        self.max_plies = int(max_plies)
        self.adjudicate_draws = adjudicate_draws
        if adjudicate_draws and max_plies < 2:
            raise ValueError("adjudicated games require at least two plies")
        # Without a reward model the reward is the sparse terminal outcome.
        self.reward_model = reward_model
        if goat_mask not in safe_mask.GOAT_MASK_MODES:
            raise ValueError(f"goat_mask must be one of {safe_mask.GOAT_MASK_MODES}, got {goat_mask!r}")
        # Goat-only device: the tiger is never action-masked beyond legality.
        self.goat_mask = goat_mask if agent_role == "goat" else "legal"
        self.opponent: Opponent = opponent if opponent is not None else RandomOpponent()
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(OBSERVATION_DIM,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(ACTION_COUNT)
        self._state: Optional[rules.GameState] = None
        self._plies = 0
        self._opponent_rng = np.random.default_rng()
        if seed is not None:
            self._opponent_rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._opponent_rng = np.random.default_rng(seed + 1)
        self._state = rules.create_initial_state()
        self._plies = 0
        self._history = RepetitionTracker()
        self._history.add(rules.position_signature(self._state))
        # A pool opponent plays one whole episode: draw it before any move.
        begin = getattr(self.opponent, "begin_episode", None)
        if callable(begin):
            begin()
        # Goats always move first; if the agent plays Tigers, the opponent
        # makes the opening placement(s) until it is the agent's turn.
        while self._state.current != self.agent_role:
            self._state = self._adjudicate(self._opponent_act())
            self._plies += 1
        return self._observation(), self._info()

    def step(self, action: int):
        assert self._state is not None, "Call reset() before step()"
        if self._state.status != "playing" or self._state.current != self.agent_role:
            raise RuntimeError("step() called when it is not the agent's turn")
        legal = self._legal_ids(self._state)
        if action not in legal:
            raise ValueError(f"Action {action} is illegal for {self.agent_role}")

        prev = self._state
        agent_state = self._adjudicate(encoding.apply_encoded_action(prev, int(action)))
        self._plies += 1
        final_state = agent_state
        if agent_state.status == "playing":
            # A live time-limit bootstrap requires the next decision of the same role.
            # The spec defines no pass rule: if the side to move has no legal
            # action (a rare goat endgame stall), the episode ends as a
            # zero-reward truncation instead of crashing the trainer.
            if encoding.get_legal_action_ids(agent_state):
                final_state = self._adjudicate(self._opponent_act(agent_state))
                self._plies += 1

        self._state = final_state
        state = final_state
        won_game = state.status in ("goats-win", "tigers-win")
        terminated = won_game or (self.adjudicate_draws and state.status == "draw")

        if self.reward_model is not None and self.reward_model.enabled:
            reward = self.reward_model.step_reward(prev, agent_state, final_state, int(action))
        else:
            reward = 0.0
            if won_game:
                won = state.status == ("tigers-win" if self.agent_role == "tiger" else "goats-win")
                reward = 1.0 if won else -1.0
        # A "draw" status is the engine's goat-stall outcome: the game cannot
        # continue and no winner is declared, so it is a zero-reward truncation
        # (not a terminal loss). The "playing" + no-legal-action check is a
        # safety net for any stall the engine leaves unmarked.
        stalled = state.status == "draw" or (
            state.status == "playing" and not encoding.get_legal_action_ids(state)
        )
        reason = self.truncation_reason(state, self._plies, self.max_plies)
        truncated = (not terminated) and (stalled or reason is not None)
        info = self._info()
        info["truncation"] = reason if truncated else None
        return self._observation(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ #

    def _adjudicate(self, state: rules.GameState) -> rules.GameState:
        return self._history.after_move(state, self.max_plies) if self.adjudicate_draws else state

    @staticmethod
    def truncation_reason(state: rules.GameState, plies: int, max_plies: int) -> Optional[str]:
        """Why an episode that is not a win/loss ended: ``"stall"`` (the engine's
        goat-stall draw -- a true terminal, value 0) or ``"time_limit"`` (max
        plies reached in a live position -- learners must bootstrap). ``None``
        for wins/losses and live positions."""
        if state.status in ("goats-win", "tigers-win"):
            return None
        if state.status == "draw" or (state.status == "playing" and not encoding.get_legal_action_ids(state)):
            return "stall"
        if plies >= max_plies:
            return "time_limit"
        return None

    @property
    def state(self) -> rules.GameState:
        """Current rules state for training-only label acquisition; do not mutate it."""
        assert self._state is not None, "Call reset() before reading state"
        return self._state

    @property
    def action_mask(self) -> np.ndarray:
        """650-entry mask (1 = legal) for the agent in the current state, restricted by the goat mask mode
        (``goat_mask``; the tiger is never restricted beyond legality)."""
        assert self._state is not None
        mask = encoding.get_legal_action_mask(self._state)
        return safe_mask.goat_mask(self._state, mask, self.goat_mask)

    def _observation(self) -> np.ndarray:
        assert self._state is not None
        return encoding.encode_state(self._state)

    def _info(self) -> dict:
        assert self._state is not None
        return {
            "action_mask": self.action_mask,
            "plies": self._plies,
            "goats_captured": self._state.goats_captured,
            "goats_placed_total": self._state.goats_placed_total,
            "status": self._state.status,
        }

    def _legal_ids(self, state: rules.GameState) -> set[int]:
        return set(encoding.get_legal_action_ids(state))

    def _opponent_act(self, state: Optional[rules.GameState] = None) -> rules.GameState:
        """Let the opponent play one action in ``state`` (or the current one)."""
        if state is None:
            state = self._state
            assert state is not None
        assert state.current == self.opponent_role
        legal = encoding.get_legal_action_ids(state)
        if not legal:
            raise RuntimeError("Opponent has no legal actions in a playing state")
        action = self.opponent.act(state, legal, self._opponent_rng)
        return encoding.apply_encoded_action(state, int(action))
