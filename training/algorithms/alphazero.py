"""AlphaZero for Bagh-Chal: canonical self-play with one shared network.

Both sides are played by MCTS guided by the *same* network; the observation
already encodes the side to move, so the network conditions on the role it is
playing. Every ply of every game is a training sample::

    (observation, MCTS visit distribution pi, legal mask, z)

where ``z`` is the game outcome from the perspective of the side that moved at
that ply (+1 won, -1 lost, 0 draw/cap). The network is trained with masked
cross-entropy against ``pi`` and MSE against ``z``.

Exploration follows AlphaZero: Dirichlet noise at the root and a temperature
schedule (sample proportionally to visit counts for the first ``temp_plies``
plies, then play the most-visited move). All randomness comes from seeded
generators, so a run is reproducible and the games of one iteration differ.

Step accounting: ``steps[role]`` counts the searches (agent decisions) made by
that role, the AlphaZero analogue of an environment step for the model-free
learners.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..baghchal import encoding, rules
from ..baghchal.reward import SAFE_GOAT_WEIGHT, placement_rescue_reward
from ..baghchal.symmetry import ACT_INV, OBS_INV
from .common import ACT_COUNT, OBS_DIM
from ..exact_values import DEFAULT_VALUES
from .selfplay_base import POTENTIALS, GameRecord, SelfPlayBase, make_potential, mover_targets  # noqa: F401 (re-exported)


class PolicyValueNet(nn.Module):
    """Shared-trunk policy/value network. ``forward`` returns ``(logits[B,650],
    value[B,1])`` with the value in [-1, 1] from the mover's perspective."""

    def __init__(self, obs_dim: int = OBS_DIM, action_count: int = ACT_COUNT, hidden: int = 256, bounded_value: bool = True):
        super().__init__()
        self.bounded_value = bounded_value
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, action_count)
        self.value_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        v = self.value_head(h)
        return self.policy_head(h), (torch.tanh(v) if self.bounded_value else v)


class _PolicyOnly(nn.Module):
    """Adapter exposing only the policy logits (for evaluation/export)."""

    def __init__(self, net: PolicyValueNet):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)[0]


class _Model:
    """Adapter from the network to the ``search.SearchModel`` protocol."""

    def __init__(self, az: "AlphaZero") -> None:
        self.az = az

    def root(self, state):
        logits, value = self.az.evaluate(state)
        return state, logits, value

    def child(self, parent_ctx, action, child_state):
        logits, value = self.az.evaluate(child_state)
        reward = placement_rescue_reward(parent_ctx, child_state) if self.az.placement_defense else 0.0
        return child_state, logits, value, reward


class AlphaZero(SelfPlayBase):
    def __init__(
        self,
        seed: int = 0,
        sims: int = 40,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        temp_plies: int = 30,
        random_frac: float = 0.2,
        reward: str = "shaped",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        buffer_size: int = 100_000,
        hidden: int = 256,
        device: str = "cpu",
        safe_goat_weight: float = SAFE_GOAT_WEIGHT,
        placement_defense: bool = True,
        tactical_board: bool = True,
        potential: str = "board",
        exact_values: str = DEFAULT_VALUES,
        symmetric_training: bool = False,
        trap_frac: float = 0.0,
        trap_epsilon: float = 0.1,
    ) -> None:
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.hidden = int(hidden)
        if reward not in ("shaped", "sparse", "competitive"):
            raise ValueError(f"reward must be 'shaped', 'sparse' or 'competitive', got {reward!r}")
        self.reward = reward
        self.safe_goat_weight = safe_goat_weight
        self.tactical_board = reward == "competitive" and tactical_board
        if potential not in POTENTIALS:
            raise ValueError(f"potential must be one of {POTENTIALS}, got {potential!r}")
        if potential == "exact" and reward != "competitive":
            raise ValueError("the exact potential requires the competitive reward")
        self.potential, self.exact_values = potential, exact_values
        self.placement_defense = reward == "competitive" and placement_defense and potential != "exact"
        self.shaped = reward != "sparse"
        self._phi = make_potential(reward, safe_goat_weight, self.placement_defense, self.tactical_board, potential, exact_values) if self.shaped else (lambda state: 0.0)
        self.net = PolicyValueNet(hidden=self.hidden, bounded_value=not self.shaped).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        self.sims, self.c_puct = int(sims), float(c_puct)
        self.dirichlet = (float(dirichlet_alpha), float(dirichlet_eps))
        self.temp_plies = int(temp_plies)
        self.random_frac = float(random_frac)
        self._set_options(symmetric_training, trap_frac, trap_epsilon)
        self.lr, self.weight_decay = float(lr), float(weight_decay)
        self.batch_size, self.buffer_size = int(batch_size), int(buffer_size)
        self.rng = np.random.default_rng(seed)
        self.buffer: list = []
        self._pos = 0
        self.steps = {"goat": 0, "tiger": 0}
        self._model = _Model(self)

    # ------------------------------------------------------------------ #

    def hyperparameters(self) -> dict:
        return {
            **({"safe_goat_weight": self.safe_goat_weight, "placement_defense": self.placement_defense,
                "tactical_board": self.tactical_board} if self.reward == "competitive" else {}),
            **self._exact_fields(), **self._option_fields(),
            "sims": self.sims, "c_puct": self.c_puct, "dirichlet": list(self.dirichlet),
            "temp_plies": self.temp_plies, "random_frac": self.random_frac, "reward": self.reward, "lr": self.lr, "weight_decay": self.weight_decay,
            "batch_size": self.batch_size, "buffer_size": self.buffer_size, "hidden": self.hidden,
        }

    def evaluate(self, state: rules.GameState) -> tuple[np.ndarray, float]:
        x = torch.from_numpy(encoding.encode_state(state)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, value = self.net(x)
        v = float(value.item())
        if self.shaped:
            v += float(self._phi(state))       # value = network residual + potential of the mover
        return logits[0].cpu().numpy(), v

    def _push(self, sample: tuple) -> None:
        if len(self.buffer) < self.buffer_size:
            self.buffer.append(sample)
        else:
            self.buffer[self._pos] = sample
            self._pos = (self._pos + 1) % self.buffer_size

    def _store(self, rec: GameRecord) -> None:
        for o, p, l, z, phi, searched in zip(rec.obs, rec.pi, rec.legal, rec.z, rec.phi, rec.searched):
            if searched:
                self._push((o, p, l, z, phi))

    def _target(self, z: float, phi: float) -> float:
        """Value-head target: the outcome, or the residual outcome - potential when shaped."""
        return z - phi if self.shaped else z

    def train_step(self) -> Optional[dict]:
        if not self.buffer:
            return None
        n = min(self.batch_size, len(self.buffer))
        idx = self.rng.integers(len(self.buffer), size=n)
        batch = [self.buffer[i] for i in idx]
        obs, pi, legal = (np.stack([b[j] for b in batch]) for j in range(3))
        if self.symmetric_training:
            # each sample under its own random symmetry: the observation and the per-action vectors move together
            k = self.rng.integers(8, size=n)
            obs, pi, legal = obs[np.arange(n)[:, None], OBS_INV[k]], pi[np.arange(n)[:, None], ACT_INV[k]], legal[np.arange(n)[:, None], ACT_INV[k]]
        obs, pi, legal = (torch.from_numpy(x).to(self.device) for x in (obs, pi, legal))
        z = torch.tensor([self._target(b[3], b[4]) for b in batch], dtype=torch.float32, device=self.device)
        logits, value = self.net(obs)
        logp = logits.masked_fill(~legal, float("-inf")).log_softmax(dim=-1)
        policy_loss = -(pi * logp.masked_fill(~legal, 0.0)).sum(dim=-1).mean()
        value_loss = F.mse_loss(value.squeeze(1), z)
        loss = policy_loss + value_loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return {"loss": float(loss.item()), "policy_loss": float(policy_loss.item()), "value_loss": float(value_loss.item())}

    @classmethod
    def load(cls, path: str, device: str = "cpu", **kwargs):
        """Rebuild an agent (network only) from a checkpoint written by ``save``."""
        data = torch.load(path, map_location=device)
        meta = data.get("meta") or {}
        # Checkpoints without a weight learned residuals with no safe-herd term.
        kwargs.setdefault("safe_goat_weight", meta.get("safe_goat_weight", 0.0))
        kwargs.setdefault("tactical_board", meta.get("tactical_board", False))
        kwargs.setdefault("placement_defense", meta.get("placement_defense", False))
        kwargs.setdefault("potential", meta.get("potential", "board"))
        cls._restore_options(kwargs, meta)
        agent = cls(hidden=int(meta.get("hidden", 256)), reward=meta.get("reward", "sparse"), device=device, **kwargs)
        agent.check_exact_values(meta)
        agent.net.load_state_dict(data["net_state"])
        agent.net.eval()
        return agent

    def save(self, path: str, step: int, meta: dict) -> None:
        import os

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        meta = {**meta, "algorithm": "alphazero", "hidden": self.hidden, "reward": self.reward}
        if self.reward == "competitive":
            meta["safe_goat_weight"] = self.safe_goat_weight
            meta["tactical_board"] = self.tactical_board
            meta["placement_defense"] = self.placement_defense
        meta.update(self._exact_fields())
        meta.update(self._option_fields())
        torch.save({"net_state": self.net.state_dict(), "step": int(step), "meta": meta}, path)

    @property
    def policy(self) -> nn.Module:
        return _PolicyOnly(self.net)
