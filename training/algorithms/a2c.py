"""Masked Advantage Actor-Critic (A2C) for one role of Bagh-Chal.

Same masking as PPO (illegal logits -> -inf before the softmax), but with
n-step returns over the rollout (n = rollout length, bootstrapped at the
rollout end and at time-limit truncations; no GAE, no ratio clipping) and a
single pass over each rollout.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .common import ACT_COUNT, OBS_DIM, CriticNet, PolicyNet, legal_mask_tensor, masked_argmax
from .ppo import RolloutBatch


def n_step_returns(
    rewards: np.ndarray,
    terminals: np.ndarray,
    episode_ends: np.ndarray,
    bootstrap: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Discounted n-step returns over a rollout (n = rollout length).

    R_t = r_t + gamma * (1 - terminal_t) * R_{t+1} within an episode; at an
    episode end that is not a real terminal (time-limit truncation) and at the
    last step of the rollout the return bootstraps from ``bootstrap[t]`` =
    V(s_{t+1})."""
    t_len = len(rewards)
    returns = np.zeros(t_len, dtype=np.float64)
    for t in range(t_len - 1, -1, -1):
        if t < t_len - 1 and not episode_ends[t]:
            nxt = returns[t + 1]
        else:
            nxt = float(bootstrap[t])
        returns[t] = rewards[t] + gamma * (1.0 - float(terminals[t])) * nxt
    return returns


class A2C:
    def __init__(
        self,
        lr: float = 1e-4,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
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
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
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
            "entropy_coef": self.entropy_coef,
            "value_coef": self.value_coef,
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
                    raise ValueError("A2C: no legal actions available")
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
        returns = n_step_returns(
            batch.rewards, batch.terminals, batch.episode_ends, batch.bootstrap, self.gamma
        )
        ret_t = torch.from_numpy(returns.astype(np.float32)).to(self.device)
        obs_t = torch.from_numpy(batch.obs).to(self.device)
        act_t = torch.from_numpy(batch.actions).to(self.device)
        mask_t = torch.from_numpy(batch.legal_masks).to(self.device)
        values = torch.from_numpy(batch.values).to(self.device)
        advantages = ret_t - values
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        t = batch.obs.shape[0]
        total_loss = 0.0
        batches = 0
        perm = torch.randperm(t, device=self.device, generator=self.generator)
        for start in range(0, t, self.minibatch):
            sel = perm[start : start + self.minibatch]
            logits = self.actor(obs_t[sel])
            masked = logits.masked_fill(~mask_t[sel], float("-inf"))
            dist = torch.distributions.Categorical(logits=masked)
            log_prob = dist.log_prob(act_t[sel])
            actor_loss = -(log_prob * advantages[sel]).mean() - self.entropy_coef * dist.entropy().mean()
            new_values = self.critic(obs_t[sel]).squeeze(1)
            value_loss = F.mse_loss(new_values, ret_t[sel])
            loss = actor_loss + self.value_coef * value_loss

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
