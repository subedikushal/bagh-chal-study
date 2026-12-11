"""The solver-free competitive arm keeps producing the same short chains."""

from __future__ import annotations

import json
import os

import pytest
import torch

from training import cotrain, selfplay
from training.tests.golden_chains import MODEL_FREE_CHAIN, SEARCH_CHAIN, _final, hash_tensors, run_all

GOLDEN = os.path.join(os.path.dirname(__file__), "golden", "competitive_chains.json")


@pytest.mark.skipif(
    bool(os.environ.get("CI")) or torch.__version__ != "2.13.0+cpu",
    reason="Golden tensor hashes are pinned to torch 2.13.0+cpu on the reference workstation; cross-machine bit-reproducibility is not claimed.",
)
def test_competitive_chains_match_golden_hashes(tmp_path):
    with open(GOLDEN) as handle:
        assert run_all(str(tmp_path)) == json.load(handle)


def _run_pair_hashes(out_root: str) -> dict[str, str]:
    torch.set_num_threads(1)
    ppo_out = os.path.join(out_root, "ppo")
    cotrain.main(["--algorithm", "ppo", *MODEL_FREE_CHAIN, "--out", ppo_out])
    ppo_hash = hash_tensors([_final(os.path.join(ppo_out, "checkpoints"), rf"{role}_step(\d+)\.pt") for role in ("goat", "tiger")])

    az_out = os.path.join(out_root, "alphazero")
    selfplay.main(["--algorithm", "alphazero", *SEARCH_CHAIN, "--out", az_out])
    az_hash = hash_tensors([_final(os.path.join(az_out, "checkpoints"), r"net_step(\d+)\.pt")])
    return {"ppo": ppo_hash, "alphazero": az_hash}


def test_competitive_chains_are_deterministic(tmp_path):
    assert _run_pair_hashes(str(tmp_path / "run_a")) == _run_pair_hashes(str(tmp_path / "run_b"))
