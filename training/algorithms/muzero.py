"""MuZero for Bagh-Chal: a learned model searched with two-player MCTS.

Networks (all MLPs, latent size ``hidden``)::

    h  = represent(obs)                 latent state (min-max normalised to [0, 1])
    h', r = dynamics(h, action_onehot)  next latent + reward for the mover of the action
    pi, v = predict(h)                  policy logits + value for the side to move at h

The game rules are used only to enumerate legal actions and detect terminal
states; policy, value and reward for imagined states come from the learned
model. Self-play is canonical (one network plays both roles, Dirichlet noise +
temperature; see ``selfplay_base``) and training unrolls the model K steps
along the *real* action sequence of a stored game::

    L = 1/(K+1) sum_k [ CE(pi_k, policy_k) + MSE(z_k, value_k) ] + 1/K sum_k MSE(r_k, reward_k)

with targets ``pi_k`` (MCTS visit distribution), ``z_k`` (game outcome from the
perspective of the side that moved at ply t+k) and ``r_k`` (+1 for the ply that
won the game, else 0). Steps past the end of the game are absorbing (value 0,
reward 0, policy masked). The gradient into the dynamics function is scaled by
0.5 as in the MuZero paper.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..baghchal import encoding, rules
from ..baghchal.reward import SAFE_GOAT_WEIGHT
from ..baghchal.symmetry import ACT_FWD, ACT_INV, OBS_INV
from .common import ACT_COUNT, OBS_DIM
from ..exact_values import DEFAULT_VALUES
from .selfplay_base import POTENTIALS, GameRecord, SelfPlayBase, make_potential


def _minmax(h: torch.Tensor) -> torch.Tensor:
    lo = h.min(dim=-1, keepdim=True).values
    hi = h.max(dim=-1, keepdim=True).values
    return (h - lo) / (hi - lo + 1e-5)


class MuZeroNet(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, action_count: int = ACT_COUNT, hidden: int = 256, bounded_value: bool = True):
        super().__init__()
        self.bounded_value = bounded_value
        self.representation = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.dynamics_net = nn.Sequential(nn.Linear(hidden + action_count, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.reward_head = nn.Linear(hidden, 1)
        self.policy_head = nn.Linear(hidden, action_count)
        self.value_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def represent(self, obs: torch.Tensor) -> torch.Tensor:
        return _minmax(self.representation(obs))

    def dynamics(self, latent: torch.Tensor, action_onehot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.dynamics_net(torch.cat([latent, action_onehot], dim=-1))
        return _minmax(d), self.reward_head(F.relu(d))

    def predict(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.value_head(latent)
        return self.policy_head(latent), (torch.tanh(v) if self.bounded_value else v)


class _MuZeroPolicyOnly(nn.Module):
    """Adapter exposing the root policy logits (representation -> prediction)."""

    def __init__(self, net: MuZeroNet):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.predict(self.net.represent(x))[0]


def unroll_targets(game: GameRecord, t: int, k: int, shaped: bool = False, dense_reward: bool = False) -> dict:
    """Targets for unrolling ``k`` steps from ply ``t`` of ``game`` (absorbing past the end)."""
    n = len(game.obs)
    z, r = game.z, game.rewards
    if dense_reward:
        # Consecutive mover returns have opposite perspectives. Their sum recovers this ply's
        # outcome or placement credit, exactly once. The board score stays out of the edge: search
        # adds it to each child's value, so moves are compared by the score of the position they
        # reach, as in AlphaZero.
        r = [value + following for value, following in zip(z, z[1:] + [0.0])]
    actions = np.array([game.actions[t + i] if t + i < n else 0 for i in range(k)], dtype=np.int64)
    pi = np.zeros((k + 1, ACT_COUNT), dtype=np.float32)
    legal = np.zeros((k + 1, ACT_COUNT), dtype=bool)
    pmask = np.zeros(k + 1, dtype=bool)
    value = np.zeros(k + 1, dtype=np.float32)
    for i in range(k + 1):
        j = t + i
        if j < n:
            pi[i], legal[i], pmask[i] = game.pi[j], game.legal[j], game.searched[j]
            value[i] = z[j] - (game.phi[j] if shaped else 0.0)     # residual target when shaped
    reward = np.array([r[t + i - 1] if (t + i - 1) < n else 0.0 for i in range(1, k + 1)], dtype=np.float32)
    return {"obs": game.obs[t], "actions": actions, "pi": pi, "legal": legal, "policy_mask": pmask,
            "value": value, "reward": reward}


class _Model:
    """Adapter from the learned model to the ``search.SearchModel`` protocol."""

    def __init__(self, mz: "MuZero") -> None:
        self.mz = mz

    def root(self, state):
        net = self.mz.net
        x = torch.from_numpy(encoding.encode_state(state)).unsqueeze(0).to(self.mz.device)
        with torch.no_grad():
            latent = net.represent(x)
            logits, value = net.predict(latent)
        return latent, logits[0].cpu().numpy(), float(value.item()) + self._bias(state)

    def _bias(self, state) -> float:
        return float(self.mz._phi(state)) if self.mz.shaped else 0.0

    def child(self, parent_ctx, action, child_state):
        net = self.mz.net
        onehot = torch.zeros(1, ACT_COUNT, device=self.mz.device)
        onehot[0, action] = 1.0
        with torch.no_grad():
            latent, reward = net.dynamics(parent_ctx, onehot)
            logits, value = net.predict(latent)
        return latent, logits[0].cpu().numpy(), float(value.item()) + self._bias(child_state), float(reward.item())


class MuZero(SelfPlayBase):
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
        batch_size: int = 128,
        buffer_size: int = 50_000,
        hidden: int = 256,
        unroll_steps: int = 5,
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
        self.net = MuZeroNet(hidden=self.hidden, bounded_value=not self.shaped).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        self.sims, self.c_puct = int(sims), float(c_puct)
        self.dirichlet = (float(dirichlet_alpha), float(dirichlet_eps))
        self.temp_plies = int(temp_plies)
        self.random_frac = float(random_frac)
        self._set_options(symmetric_training, trap_frac, trap_epsilon)
        self.lr, self.weight_decay = float(lr), float(weight_decay)
        self.batch_size, self.buffer_size = int(batch_size), int(buffer_size)
        self.unroll = int(unroll_steps)
        self.rng = np.random.default_rng(seed)
        self.buffer: list[tuple[GameRecord, int]] = []   # one (game, ply) entry per stored ply, FIFO
        self.steps = {"goat": 0, "tiger": 0}
        self._model = _Model(self)

    def hyperparameters(self) -> dict:
        return {
            **({"safe_goat_weight": self.safe_goat_weight, "placement_defense": self.placement_defense,
                "tactical_board": self.tactical_board} if self.reward == "competitive" else {}),
            **self._exact_fields(), **self._option_fields(),
            "sims": self.sims, "c_puct": self.c_puct, "dirichlet": list(self.dirichlet),
            "temp_plies": self.temp_plies, "random_frac": self.random_frac, "reward": self.reward, "lr": self.lr, "weight_decay": self.weight_decay,
            "batch_size": self.batch_size, "buffer_size": self.buffer_size, "hidden": self.hidden,
            "unroll_steps": self.unroll,
        }

    def _store(self, rec: GameRecord) -> None:
        self.buffer.extend((rec, t) for t in range(len(rec.obs)))
        excess = len(self.buffer) - self.buffer_size
        if excess > 0:
            del self.buffer[:excess]

    # ------------------------------------------------------------------ #

    def _sample_batch(self) -> dict:
        idx = self.rng.integers(len(self.buffer), size=min(self.batch_size, len(self.buffer)))
        rows = [unroll_targets(*self.buffer[i], self.unroll, self.shaped, self.reward == "competitive") for i in idx]
        out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        if self.symmetric_training:
            # one symmetry for a whole unroll: its observation, actions, visit distributions and legal masks
            n = len(rows)
            k = self.rng.integers(8, size=n)
            out["obs"] = out["obs"][np.arange(n)[:, None], OBS_INV[k]]
            out["actions"] = ACT_FWD[k[:, None], out["actions"]]
            per_action = (np.arange(n)[:, None, None], np.arange(out["pi"].shape[1])[None, :, None], ACT_INV[k][:, None, :])
            out["pi"], out["legal"] = out["pi"][per_action], out["legal"][per_action]
        dev = self.device
        return {
            "obs": torch.from_numpy(out["obs"]).to(dev),
            "actions": torch.from_numpy(out["actions"]).to(dev),
            "pi": torch.from_numpy(out["pi"]).to(dev),
            "legal": torch.from_numpy(out["legal"]).to(dev),
            "policy_mask": torch.from_numpy(out["policy_mask"]).to(dev),
            "value": torch.from_numpy(out["value"]).to(dev),
            "reward": torch.from_numpy(out["reward"]).to(dev),
        }

    def _loss(self, b: dict) -> tuple[torch.Tensor, dict]:
        k = self.unroll
        latent = self.net.represent(b["obs"])
        policy_loss = value_loss = reward_loss = 0.0
        for i in range(k + 1):
            logits, value = self.net.predict(latent)
            legal = b["legal"][:, i]
            pmask = b["policy_mask"][:, i]
            legal = torch.where(pmask.unsqueeze(-1), legal, torch.ones_like(legal))   # dummy rows are masked out below
            logp = logits.masked_fill(~legal, float("-inf")).log_softmax(dim=-1).masked_fill(~legal, 0.0)
            policy_loss = policy_loss - ((b["pi"][:, i] * logp).sum(dim=-1) * pmask).mean()
            value_loss = value_loss + F.mse_loss(value.squeeze(-1), b["value"][:, i])
            if i < k:
                onehot = F.one_hot(b["actions"][:, i], ACT_COUNT).to(torch.float32)
                latent, reward = self.net.dynamics(latent, onehot)
                latent = 0.5 * latent + 0.5 * latent.detach()          # gradient scale 0.5 into the dynamics
                reward_loss = reward_loss + F.mse_loss(reward.squeeze(-1), b["reward"][:, i])
        policy_loss = policy_loss / (k + 1)
        value_loss = value_loss / (k + 1)
        reward_loss = reward_loss / max(1, k)
        loss = policy_loss + value_loss + reward_loss
        return loss, {"policy_loss": float(policy_loss.detach()), "value_loss": float(value_loss.detach()), "reward_loss": float(reward_loss.detach())}

    def train_step(self) -> Optional[dict]:
        if not self.buffer:
            return None
        loss, parts = self._loss(self._sample_batch())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return {"loss": float(loss.item()), **parts}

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
        meta = {**meta, "algorithm": "muzero", "hidden": self.hidden, "reward": self.reward}
        if self.reward == "competitive":
            meta["safe_goat_weight"] = self.safe_goat_weight
            meta["tactical_board"] = self.tactical_board
            meta["placement_defense"] = self.placement_defense
        meta.update(self._exact_fields())
        meta.update(self._option_fields())
        torch.save({"net_state": self.net.state_dict(), "step": int(step), "meta": meta}, path)

    @property
    def policy(self) -> nn.Module:
        return _MuZeroPolicyOnly(self.net)
