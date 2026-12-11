"""Discover a run's checkpoints and turn them into evaluation players."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Optional

import torch

from ..algorithms import common
from .players import GreedyPolicy, SampledPolicy, SearchPlayer

_ROLE_CKPT = re.compile(r"^(goat|tiger)_step(\d+)\.pt$")
_NET_CKPT = re.compile(r"^net_step(\d+)\.pt$")


@dataclass(frozen=True)
class CheckpointRef:
    path: str
    run_dir: str
    arm: str
    algorithm: str
    seed: int
    role: str                      # "goat" | "tiger" | "both" (one network plays either side)
    step: int
    goat_mask: str
    cpu_seconds: Optional[float]
    wall_seconds: Optional[float]

    @property
    def run_id(self) -> str:
        return f"{self.arm}/{self.algorithm}/seed{self.seed}"


def list_checkpoints(run_dir: str) -> list[CheckpointRef]:
    with open(os.path.join(run_dir, "manifest.json")) as f:
        manifest = json.load(f)
    arm = manifest.get("arm") or os.path.basename(os.path.dirname(os.path.dirname(os.path.normpath(run_dir))))
    ckdir = os.path.join(run_dir, "checkpoints")
    refs: list[CheckpointRef] = []
    for name in os.listdir(ckdir):
        m1, m2 = _ROLE_CKPT.match(name), _NET_CKPT.match(name)
        if not (m1 or m2):
            continue
        role, step = (m1.group(1), int(m1.group(2))) if m1 else ("both", int(m2.group(1)))
        path = os.path.join(ckdir, name)
        meta = torch.load(path, map_location="cpu").get("meta") or {}
        refs.append(CheckpointRef(
            path=path, run_dir=run_dir, arm=arm, algorithm=manifest["algorithm"], seed=int(manifest["seed"]),
            role=role, step=step, goat_mask=manifest.get("goat_mask", "legal"),
            cpu_seconds=meta.get("cpu_seconds"), wall_seconds=meta.get("wall_seconds"),
        ))
    return sorted(refs, key=lambda r: (r.role, r.step))


def make_player(ref: CheckpointRef, role: str, mode: str, device: str = "cpu"):
    """A player for ``role`` from ``ref``. ``mode``: ``greedy`` (masked argmax), ``sampled``
    (softmax sampling) or ``search<N>`` (MCTS with N simulations; AlphaZero/MuZero only, and never for a checkpoint trained with the exact potential).
    ``<mode>+<mask>`` (goats only, e.g. ``greedy+tactical``) plays under that goat mask instead of the one the
    checkpoint was trained with: it separates what a mask does at play time from what it does in training."""
    if ref.role not in ("both", role):
        raise ValueError(f"checkpoint plays {ref.role}, not {role}")
    mode, _, override = mode.partition("+")
    if override and role != "goat":
        raise ValueError("a play-time mask override applies to goats only")
    mask = (override or ref.goat_mask) if role == "goat" else "legal"
    if mode.startswith("search"):
        sims = int(mode[len("search"):])
        if ref.algorithm == "alphazero":
            from ..algorithms.alphazero import AlphaZero as Cls
        elif ref.algorithm == "muzero":
            from ..algorithms.muzero import MuZero as Cls
        else:
            raise ValueError(f"{ref.algorithm} has no inference-time search")
        if (torch.load(ref.path, map_location="cpu").get("meta") or {}).get("potential") == "exact":
            raise ValueError(f"{ref.path} was trained with the exact potential, so mode {mode!r} would add the exact score at every "
                             "search node and consult the solver while playing; use greedy or sampled, which load only the policy")
        agent = Cls.load(ref.path, device)
        return SearchPlayer(agent._model, sims, adjudicate_draws=agent.reward == "competitive")
    policy = common.load_checkpoint(ref.path, device).policy
    if mode == "greedy":
        return GreedyPolicy(policy, role, goat_mask=mask, device=device)
    if mode == "sampled":
        return SampledPolicy(policy, role, temperature=1.0, goat_mask=mask, device=device)
    raise ValueError(f"unknown mode {mode!r}")
