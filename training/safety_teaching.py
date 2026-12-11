"""Training-only set supervision for PPO/A2C goats.

Candidates are sampled without replacement from each on-policy rollout using
an independent seeded RNG. Uniform and targeted teaching label the same number
of candidate states, then choose from informative states. Targeting ranks by
unsafe policy mass before the RL update; ties use rollout order. Labels are
discarded after one auxiliary update (no cross-rollout replay).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .baghchal.safe_mask import safe_goat_action_mask
from .baghchal.symmetry import ACT_INV, OBS_INV
from .exact_values import DEFAULT_VALUES

MODES = ("ordinary", "uniform", "targeted")
ORACLES = ("one-ply-capture", "exact-score")
ROLES = ("goat", "both")


#: The fields that, with a default value, are left out of ``as_dict`` (the other keys of ``as_dict`` are always present).
_EXACT_FIELDS = ("oracle", "margin", "updates", "symmetric", "roles", "values")


@dataclass(frozen=True)
class TeachingConfig:
    mode: str = "ordinary"
    coefficient: float = 0.1
    candidates: int = 64
    batch_size: int = 16
    withdrawal_fraction: float = 0.2
    oracle: str = "one-ply-capture"
    margin: float = 0.02
    updates: int = 1
    symmetric: bool = False
    roles: str = "goat"
    values: str = DEFAULT_VALUES

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"teaching mode must be one of {MODES}")
        if not math.isfinite(self.coefficient) or self.coefficient <= 0:
            raise ValueError("teaching coefficient must be finite and positive")
        if type(self.candidates) is not int or type(self.batch_size) is not int or self.batch_size <= 0 or self.candidates < self.batch_size:
            raise ValueError("teaching candidates must be >= a positive batch size")
        if not math.isfinite(self.withdrawal_fraction) or not 0 <= self.withdrawal_fraction < 1:
            raise ValueError("withdrawal fraction must be in [0, 1)")
        if self.oracle not in ORACLES:
            raise ValueError(f"teaching oracle must be one of {ORACLES}")
        if not math.isfinite(self.margin) or self.margin < 0:
            raise ValueError("teaching margin must be finite and non-negative")
        if type(self.updates) is not int or self.updates < 1:
            raise ValueError("teaching updates must be a positive integer")
        if self.roles not in ROLES:
            raise ValueError(f"teaching roles must be one of {ROLES}")
        if self.roles == "both" and self.oracle != "exact-score":
            raise ValueError("teaching both roles requires the exact-score oracle")

    def as_dict(self) -> dict:
        """The settings as a manifest records them. With the exact-score oracle every teaching setting is listed; otherwise the
        exact-teaching fields appear only while they differ from their defaults, so a default configuration reports exactly the
        dictionary it always has."""
        default = TeachingConfig()
        recorded = {k: v for k, v in asdict(self).items() if k not in _EXACT_FIELDS}
        out = {**recorded, "oracle": self.oracle, "replay": "rollout-only", "target_ties": "rollout-order",
               "auxiliary_updates_per_rollout": self.updates, "short_batch_policy": "repeat-informative-within-rollout"}
        for key in ("symmetric", "roles", "margin"):
            if self.oracle == "exact-score" or getattr(self, key) != getattr(default, key):
                out[key] = getattr(self, key)
        return out

    def active_until(self, budget: int) -> int:
        return int(round(budget * (1 - self.withdrawal_fraction)))


def safe_set_loss(logits: torch.Tensor, legal: torch.Tensor, safe: torch.Tensor) -> torch.Tensor:
    """Mean -log policy mass of the safe set, normalized over legal actions.

    Log-sum-exp avoids clamping away the gradient for very small safe mass.
    Empty safe sets must be excluded by the caller, never replaced by legal.
    """
    if logits.ndim != 2 or logits.shape != legal.shape or safe.shape != legal.shape:
        raise ValueError("logits and masks must have the same [batch, actions] shape")
    if logits.shape[0] == 0 or not safe.any(dim=1).all() or (safe & ~legal).any():
        raise ValueError("each safe set must be a nonempty subset of legal actions")
    if not torch.isfinite(logits[legal]).all():
        raise ValueError("safe-set loss requires finite legal logits")
    normalizer = torch.logsumexp(logits.masked_fill(~legal, -torch.inf), dim=1)
    safe_mass = torch.logsumexp(logits.masked_fill(~safe, -torch.inf), dim=1)
    return (normalizer - safe_mass).mean()


class SafetyTeacher:
    def __init__(self, config: TeachingConfig, seed: int, active_until: int):
        if config.mode == "ordinary":
            raise ValueError("ordinary training has no teacher")
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.selection_rng = np.random.default_rng(seed + 1)
        self.symmetry_rng = np.random.default_rng(seed + 2)  # drawn only by symmetric teaching
        self.active_until = active_until
        self.counts = {k: 0 for k in ("candidate_states", "transition_queries", "no_safe_states",
                                      "all_safe_states", "informative_states", "auxiliary_updates",
                                      "auxiliary_examples", "unique_auxiliary_examples", "short_batches", "empty_batches")}
        self.oracle_cpu_seconds = 0.0
        self.auxiliary_cpu_seconds = 0.0
        self.last_loss = None
        self._indices: set[int] = set()
        self._labels: list[tuple] = []

    def begin_rollout(self, length: int) -> None:
        self._indices = set(int(i) for i in self.rng.choice(
            length, size=min(length, self.config.candidates), replace=False))
        self._labels = []

    def observe(self, index: int, state, obs: np.ndarray, legal_mask: np.ndarray) -> None:
        if index not in self._indices:
            return
        start = time.process_time()
        legal = legal_mask.astype(bool)
        if self.config.oracle == "exact-score":
            from . import exact_score

            safe = exact_score.shared(self.config.values).best_set(state, legal, self.config.margin).astype(bool)
        else:
            safe = safe_goat_action_mask(state, legal).astype(bool)
        self.oracle_cpu_seconds += time.process_time() - start
        self.counts["candidate_states"] += 1
        self.counts["transition_queries"] += int(legal.sum())
        if not safe.any():
            self.counts["no_safe_states"] += 1
        elif np.array_equal(safe, legal):
            self.counts["all_safe_states"] += 1
        else:
            self.counts["informative_states"] += 1
            self._labels.append((obs.copy(), legal.copy(), safe.copy(), index))

    def select(self, actor, device) -> tuple | None:
        """Choose labels before the RL update; no teacher affects action selection."""
        labels = self._labels
        if not labels:
            self.counts["empty_batches"] += 1
            return None
        obs = torch.from_numpy(np.stack([s[0] for s in labels])).to(device)
        legal = torch.from_numpy(np.stack([s[1] for s in labels])).to(device)
        safe = torch.from_numpy(np.stack([s[2] for s in labels])).to(device)
        size = self.config.batch_size
        if len(labels) < size:
            self.counts["short_batches"] += 1
        if self.config.mode == "uniform":
            pick = self.selection_rng.choice(len(labels), size=size, replace=len(labels) < size).tolist()
        else:
            with torch.no_grad():
                probs = torch.softmax(actor(obs).masked_fill(~legal, -torch.inf), dim=1)
                unsafe = (probs * (legal & ~safe)).sum(dim=1).cpu().numpy()
            ranked = sorted(range(len(labels)), key=lambda i: (-float(unsafe[i]), labels[i][3]))
            pick = [ranked[i % len(ranked)] for i in range(size)]
        self._selected_unique_count = len(set(pick))
        return obs[pick], legal[pick], safe[pick]

    def update(self, algo, selected: tuple | None) -> None:
        """Run ``config.updates`` auxiliary steps on the selected batch, each under fresh symmetries when ``config.symmetric``."""
        if selected is None:
            return
        for _ in range(self.config.updates):
            self._step(algo, self._symmetrized(selected) if self.config.symmetric else selected)
        self._labels = []

    def _symmetrized(self, selected: tuple) -> tuple:
        """The batch with every row under its own random board symmetry: observation, legal set and taught set mapped together."""
        obs, legal, safe = selected
        k = torch.from_numpy(self.symmetry_rng.integers(8, size=len(obs))).to(obs.device)
        obs_inv, act_inv = torch.from_numpy(OBS_INV).to(obs.device)[k], torch.from_numpy(ACT_INV).to(obs.device)[k]
        return obs.gather(1, obs_inv), legal.gather(1, act_inv), safe.gather(1, act_inv)

    def _step(self, algo, batch: tuple) -> None:
        start = time.process_time()
        obs, legal, safe = batch
        loss = safe_set_loss(algo.actor(obs), legal, safe)
        algo.optimizer.zero_grad()
        (self.config.coefficient * loss).backward()
        torch.nn.utils.clip_grad_norm_(algo.actor.parameters(), algo.max_grad_norm)
        algo.optimizer.step()
        self.last_loss = float(loss.detach().item())
        self.counts["auxiliary_updates"] += 1
        self.counts["auxiliary_examples"] += len(obs)
        self.counts["unique_auxiliary_examples"] += self._selected_unique_count
        self.auxiliary_cpu_seconds += time.process_time() - start

    def snapshot(self) -> dict:
        return {**self.counts, "oracle_cpu_seconds": self.oracle_cpu_seconds,
                "auxiliary_cpu_seconds": self.auxiliary_cpu_seconds, "last_loss": self.last_loss}
