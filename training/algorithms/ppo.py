"""Masked Proximal Policy Optimization (PPO) for one role of Bagh-Chal.

Masking: illegal logits are set to -inf before the softmax, which
renormalizes the policy distribution over the legal actions. This is applied
during rollout collection and again on every minibatch update (the legal set
is part of the stored transition).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .common import ACT_COUNT, OBS_DIM, CriticNet, PolicyNet, legal_mask_tensor, masked_argmax


@dataclass
class RolloutBatch:
    """One collected rollout of a single learner (T agent steps).

    ``terminals[t]``: the game really ended at step t (no bootstrap).
    ``episode_ends[t]``: the episode ended at step t for any reason, including
    a time-limit truncation (returns/advantages must not carry across it).
    ``bootstrap[t]``: V(s_{t+1}); only read where the next state's value is not
    already ``values[t+1]`` -- i.e. at an episode end that is not terminal, and
    at the last step of the rollout.
    """

    obs: np.ndarray  # (T, 54) float32
    actions: np.ndarray  # (T,) int64
    log_probs: np.ndarray  # (T,) float32
    rewards: np.ndarray  # (T,) float32
    values: np.ndarray  # (T,) float32
    terminals: np.ndarray  # (T,) bool
    episode_ends: np.ndarray  # (T,) bool
    bootstrap: np.ndarray  # (T,) float32
    legal_masks: np.ndarray  # (T, 650) bool


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    terminals: np.ndarray,
    episode_ends: np.ndarray,
    bootstrap: np.ndarray,
    gamma: float,
    lam: float,
) -> np.ndarray:
    """Generalized advantage estimation with correct episode handling.

    A real terminal does not bootstrap; a time-limit truncation bootstraps
    from ``bootstrap[t]`` but still cuts the advantage carry (a new episode
    starts at t+1)."""
    t_len = len(rewards)
    advantages = np.zeros(t_len, dtype=np.float64)
    gae = 0.0
    for t in range(t_len - 1, -1, -1):
        if t < t_len - 1 and not episode_ends[t]:
            next_value = float(values[t + 1])
        else:
            next_value = float(bootstrap[t])
        delta = rewards[t] + gamma * next_value * (1.0 - float(terminals[t])) - values[t]
        gae = delta + gamma * lam * (1.0 - float(episode_ends[t])) * gae
        advantages[t] = gae
    return advantages


class PPO:
    def __init__(
        self,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        epochs: int = 4,
        minibatch: int = 128,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
        seed: int = 0,
        hidden: int = 128,
    ) -> None:
        self.device = torch.device(device)
        self.hidden = hidden
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip = clip
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.epochs = epochs
        self.minibatch = minibatch
        self.max_grad_norm = max_grad_norm
        self.actor = PolicyNet(OBS_DIM, ACT_COUNT, hidden).to(self.device)
        self.critic = CriticNet(OBS_DIM, hidden).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr, eps=1e-5
        )
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.steps = 0

    def hyperparameters(self) -> dict:
        return {
            "lr": self.lr,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip": self.clip,
            "entropy_coef": self.entropy_coef,
            "value_coef": self.value_coef,
            "epochs": self.epochs,
            "minibatch": self.minibatch,
        }

    def act_and_value(
        self, obs: np.ndarray, legal_ids: Sequence[int], deterministic: bool = False
    ) -> tuple[int, float, float]:
        """Returns (action, log_prob, value)."""
        legal = legal_mask_tensor(legal_ids, self.device)
        x = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.actor(x)[0]
            value = float(self.critic(x).squeeze().item())
            if deterministic:
                action = masked_argmax(logits, legal)
                if action < 0:
                    raise ValueError("PPO: no legal actions available")
                return action, 0.0, value
            masked = logits.masked_fill(~legal, float("-inf"))
            log_probs = torch.log_softmax(masked, dim=-1)
            probs = log_probs.exp()
            action = int(torch.multinomial(probs, 1, generator=self.generator).item())
            log_prob = float(log_probs[action].item())
        self.steps += 1  # only sampled (training) actions count as steps
        return action, log_prob, value

    def state_value(self, obs: np.ndarray) -> float:
        """Critic value V(s) (no side effects, does not count as a step)."""
        x = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return float(self.critic(x).squeeze().item())

    def update(self, batch: RolloutBatch) -> dict:
        advantages = compute_gae(
            batch.rewards,
            batch.values,
            batch.terminals,
            batch.episode_ends,
            batch.bootstrap,
            self.gamma,
            self.gae_lambda,
        )
        returns = advantages + batch.values
        adv_t = torch.from_numpy(advantages.astype(np.float32)).to(self.device)
        ret_t = torch.from_numpy(returns.astype(np.float32)).to(self.device)
        obs_t = torch.from_numpy(batch.obs).to(self.device)
        act_t = torch.from_numpy(batch.actions).to(self.device)
        old_log_t = torch.from_numpy(batch.log_probs).to(self.device)
        mask_t = torch.from_numpy(batch.legal_masks).to(self.device)

        t = batch.obs.shape[0]
        total_loss = 0.0
        batches = 0
        for _ in range(self.epochs):
            perm = torch.randperm(t, device=self.device, generator=self.generator)
            for start in range(0, t, self.minibatch):
                sel = perm[start : start + self.minibatch]
                logits = self.actor(obs_t[sel])
                masked = logits.masked_fill(~mask_t[sel], float("-inf"))
                dist = torch.distributions.Categorical(logits=masked)
                new_log = dist.log_prob(act_t[sel])
                ratio = torch.exp(new_log - old_log_t[sel])
                adv = adv_t[sel]
                if adv.numel() > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv
                actor_loss = -torch.min(surr1, surr2).mean()
                entropy = dist.entropy().mean()
                values = self.critic(obs_t[sel]).squeeze(1)
                value_loss = F.mse_loss(values, ret_t[sel])
                loss = actor_loss - self.entropy_coef * entropy + self.value_coef * value_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()
                total_loss += float(loss.item())
                batches += 1
        return {"loss": total_loss / max(1, batches), "optimizer_steps": batches}
