"""Short seeded chains of the competitive arm, hashed so a test can pin their behaviour."""

from __future__ import annotations

import hashlib
import os
import re

import torch

from training import cotrain, selfplay

TENSOR_KEYS = ("policy_state", "critic_state", "net_state")
MODEL_FREE_CHAIN = ["--reward", "competitive", "--steps-per-role", "2048", "--phase-steps", "1024",
                    "--horizon", "256", "--probe-games", "0", "--seed", "7"]
SEARCH_CHAIN = ["--reward", "competitive", "--steps-per-role", "200", "--checkpoint-steps", "200",
                "--sims", "8", "--games-per-iter", "2", "--train-steps-per-iter", "2",
                "--probe-games", "0", "--seed", "7"]


def _final(checkpoints: str, pattern: str) -> str:
    """The checkpoint with the highest step among those matching `pattern`."""
    best = max((int(m.group(1)), name) for name in os.listdir(checkpoints) if (m := re.fullmatch(pattern, name)))
    return os.path.join(checkpoints, best[1])


def hash_tensors(paths: list[str]) -> str:
    """SHA-256 of every tensor in the given checkpoints, taken in sorted key order, metadata excluded."""
    digest = hashlib.sha256()
    for path in paths:
        data = torch.load(path, map_location="cpu")
        for group in TENSOR_KEYS:
            if group not in data:
                continue
            for key in sorted(data[group]):
                digest.update(data[group][key].detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run_all(tmp_dir: str) -> dict[str, str]:
    torch.set_num_threads(1)
    hashes = {}
    for algorithm in ("ppo", "a2c"):
        out = os.path.join(tmp_dir, algorithm)
        cotrain.main(["--algorithm", algorithm, *MODEL_FREE_CHAIN, "--out", out])
        checkpoints = os.path.join(out, "checkpoints")
        hashes[algorithm] = hash_tensors([_final(checkpoints, rf"{role}_step(\d+)\.pt") for role in ("goat", "tiger")])
    for algorithm in ("alphazero", "muzero"):
        out = os.path.join(tmp_dir, algorithm)
        selfplay.main(["--algorithm", algorithm, *SEARCH_CHAIN, "--out", out])
        hashes[algorithm] = hash_tensors([_final(os.path.join(out, "checkpoints"), r"net_step(\d+)\.pt")])
    return hashes
