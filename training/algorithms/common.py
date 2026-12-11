"""Shared building blocks for the RL algorithms: policy networks, legal-action
masking utilities, and checkpoint I/O.

Masking is applied at every point a policy is used:

- PPO/A2C: illegal logits are set to -inf before the softmax, which
  renormalizes the distribution over the legal actions.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from ..baghchal import encoding

OBS_DIM = encoding.OBSERVATION_DIM
ACT_COUNT = encoding.ACTION_COUNT


class PolicyNet(nn.Module):
    """MLP 54 -> 128 -> 128 -> 650 logits. The same shape is used by every
    algorithm so exported models share the ``observation``/``logits`` I/O."""

    def __init__(self, obs_dim: int = OBS_DIM, action_count: int = ACT_COUNT, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_count),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CriticNet(nn.Module):
    """MLP 54 -> 128 -> 128 -> 1 value."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def legal_mask_tensor(legal_ids, device: torch.device | str) -> torch.Tensor:
    """Bool (650,) mask with True on the given legal action ids."""
    mask = torch.zeros(ACT_COUNT, dtype=torch.bool, device=device)
    if len(legal_ids) > 0:
        mask[torch.tensor(list(legal_ids), dtype=torch.long, device=device)] = True
    return mask


def masked_argmax(logits: torch.Tensor, legal: torch.Tensor) -> int:
    """Deterministic argmax over legal actions only. Ties -> lowest index.
    Returns -1 when no action is legal (callers must treat that as an error)."""
    masked = logits.masked_fill(~legal, float("-inf"))
    if not torch.isfinite(masked).any():
        return -1
    return int(torch.argmax(masked).item())


def sample_masked(logits: torch.Tensor, legal: torch.Tensor, generator: torch.Generator) -> int:
    """Sample from the softmax over legal actions only (renormalized)."""
    masked = logits.masked_fill(~legal, float("-inf"))
    probs = torch.softmax(masked, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


def git_commit() -> Optional[str]:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=root,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


@dataclass
class Checkpoint:
    path: str
    policy: nn.Module
    step: int
    meta: dict
    critic: Optional[nn.Module] = None


def save_checkpoint(
    path: str, policy: nn.Module, step: int, meta: dict, critic: Optional[nn.Module] = None
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload: dict = {"policy_state": policy.state_dict(), "step": int(step), "meta": meta}
    if critic is not None:
        payload["critic_state"] = critic.state_dict()
    torch.save(payload, path)


def load_checkpoint(path: str, device: str = "cpu") -> Checkpoint:
    data = torch.load(path, map_location=device)
    if "net_state" in data:
        # AlphaZero/MuZero checkpoints store the full policy/value (dynamics)
        # network; expose only the policy logits so it can be played,
        # evaluated, and exported like any other policy.
        algorithm = (data.get("meta") or {}).get("algorithm")
        if algorithm == "alphazero":
            from .alphazero import PolicyValueNet, _PolicyOnly

            net = PolicyValueNet(hidden=int((data.get("meta") or {}).get("hidden", 256))).to(device)
            net.load_state_dict(data["net_state"])
            policy = _PolicyOnly(net)
        elif algorithm == "muzero":
            from .muzero import MuZeroNet, _MuZeroPolicyOnly

            net = MuZeroNet(hidden=int((data.get("meta") or {}).get("hidden", 256))).to(device)
            net.load_state_dict(data["net_state"])
            policy = _MuZeroPolicyOnly(net)
        else:
            raise ValueError(f"Unknown net_state checkpoint algorithm: {algorithm!r}")
    else:
        hidden = int((data.get("meta") or {}).get("hidden", 128))
        policy = PolicyNet(hidden=hidden).to(device)
        policy.load_state_dict(data["policy_state"])
    policy.eval()
    critic: Optional[nn.Module] = None
    if "critic_state" in data:
        critic = CriticNet(hidden=int((data.get("meta") or {}).get("hidden", 128))).to(device)
        critic.load_state_dict(data["critic_state"])
        critic.eval()
    return Checkpoint(
        path=path, policy=policy, step=int(data.get("step", 0)), meta=data.get("meta", {}), critic=critic
    )
