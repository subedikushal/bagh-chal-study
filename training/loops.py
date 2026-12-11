"""Resumable single-learner training loops.

A loop owns nothing but the *cursor* into its environment: the learner, the
environment and the opponent pool are passed in, and ``run(n)`` may be called
repeatedly (the co-evolution driver alternates roles in phases of a few tens of
thousands of steps). The episode in progress survives between calls -- a
rollout boundary or a phase boundary never resets the game.

Episode-end semantics (see ``BaghChalEnv.truncation_reason``):

* a win/loss, or the engine's goat-stall draw, is a *terminal* (value 0 beyond it);
* hitting the max-plies cap in a live position is a *time-limit* truncation: the
  episode ends but learners bootstrap from V(s') (Pardo et al. 2018).
"""

from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np

from .algorithms.ppo import RolloutBatch
from .baghchal.environment import BaghChalEnv
from .safety_teaching import SafetyTeacher

EventFn = Optional[Callable[..., None]]


class _EpisodeStats:
    """Outcomes of the episodes completed since the last ``drain()``."""

    def __init__(self, role: str) -> None:
        self.role = role
        self.reset()

    def reset(self) -> None:
        self.episodes = self.wins = self.losses = self.draws = 0
        self.plies = 0

    def add(self, info: dict, terminated: bool) -> None:
        self.episodes += 1
        self.plies += int(info["plies"])
        status = info["status"]
        winner = {"tigers-win": "tiger", "goats-win": "goat"}.get(status)
        if winner is None:
            self.draws += 1
        elif winner == self.role:
            self.wins += 1
        else:
            self.losses += 1

    def snapshot(self) -> dict:
        return {
            "episodes": self.episodes,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "mean_plies": (self.plies / self.episodes) if self.episodes else None,
        }


class ActorCriticLoop:
    """PPO / A2C rollout loop (both expose ``act_and_value``/``state_value``/``update``)."""

    def __init__(self, algo, env: BaghChalEnv, horizon: int = 512, teacher: SafetyTeacher | None = None) -> None:
        self.algo, self.env = algo, env
        self.horizon = int(horizon)
        if self.horizon <= 0:
            raise ValueError("rollout horizon must be positive")
        if teacher is not None and ((env.agent_role != "goat" and teacher.config.roles != "both") or env.goat_mask != "legal"):
            raise ValueError("safety teaching requires a goat learner with the legal mask")
        self.teacher = teacher
        self.rl_updates = 0
        self.stats = _EpisodeStats(env.agent_role)
        self._obs = None
        self._info = None

    def reset_episode(self) -> None:
        """Discard the episode in progress (used when the opponent pool changes)."""
        self._obs = None

    def collect(self, length: int | None = None) -> RolloutBatch:
        algo, env = self.algo, self.env
        length = self.horizon if length is None else int(length)
        teaching = self.teacher is not None and algo.steps < self.teacher.active_until
        if teaching:
            length = min(length, self.teacher.active_until - algo.steps)
            self.teacher.begin_rollout(length)
        if self._obs is None:
            self._obs, self._info = env.reset()
        obs_l, act_l, lp_l, rew_l, val_l = [], [], [], [], []
        term_l, end_l, boot_l, mask_l = [], [], [], []
        for t in range(length):
            if teaching:
                self.teacher.observe(t, env.state, self._obs, self._info["action_mask"])
            legal = np.flatnonzero(self._info["action_mask"]).tolist()
            action, log_prob, value = algo.act_and_value(self._obs, legal)
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            ended = terminated or truncated
            terminal = terminated or next_info["truncation"] == "stall"
            boot = 0.0
            if not terminal and (ended or t == length - 1):
                boot = algo.state_value(next_obs)
            obs_l.append(self._obs)
            act_l.append(action)
            lp_l.append(log_prob)
            rew_l.append(reward)
            val_l.append(value)
            term_l.append(terminal)
            end_l.append(ended)
            boot_l.append(boot)
            mask_l.append(self._info["action_mask"])
            if ended:
                self.stats.add(next_info, terminated)
                self._obs, self._info = env.reset()
            else:
                self._obs, self._info = next_obs, next_info
        return RolloutBatch(
            obs=np.stack(obs_l).astype(np.float32),
            actions=np.array(act_l, dtype=np.int64),
            log_probs=np.array(lp_l, dtype=np.float32),
            rewards=np.array(rew_l, dtype=np.float32),
            values=np.array(val_l, dtype=np.float32),
            terminals=np.array(term_l, dtype=bool),
            episode_ends=np.array(end_l, dtype=bool),
            bootstrap=np.array(boot_l, dtype=np.float32),
            legal_masks=np.stack(mask_l).astype(bool),
        )

    def run(self, n_steps: int, on_event: EventFn = None) -> dict:
        algo = self.algo
        target = algo.steps + int(n_steps)
        t0 = time.time()
        start = algo.steps
        self.stats.reset()
        loss = None
        while algo.steps < target:
            teaching = self.teacher is not None and algo.steps < self.teacher.active_until
            batch = self.collect(min(self.horizon, target - algo.steps))
            selected = self.teacher.select(algo.actor, algo.device) if teaching else None
            metrics = algo.update(batch)
            self.rl_updates += metrics.get("optimizer_steps", 1)
            if teaching:
                self.teacher.update(algo, selected)
            loss = metrics["loss"]
            if on_event is not None:
                on_event(
                    "step",
                    steps=algo.steps,
                    steps_per_s=round((algo.steps - start) / max(1e-9, time.time() - t0), 1),
                    horizon=self.horizon,
                    rl_updates=self.rl_updates,
                    **({"teaching": self.teacher.snapshot()} if self.teacher is not None else {}),
                    **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                )
        out = {"steps": algo.steps, "loss": loss, "steps_per_s": (algo.steps - start) / max(1e-9, time.time() - t0)}
        out["rl_updates"] = self.rl_updates
        if self.teacher is not None:
            out["teaching"] = self.teacher.snapshot()
        out.update(self.stats.snapshot())
        return out
