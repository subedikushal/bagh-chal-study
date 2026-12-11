"""Canonical two-role AlphaZero self-play (one shared network, MCTS on both sides)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from training.algorithms import common
from training.algorithms.alphazero import AlphaZero, mover_targets
from training.baghchal import encoding


def _az(seed=0, **kw):
    kw.setdefault("sims", 6)
    kw.setdefault("hidden", 32)
    kw.setdefault("batch_size", 16)
    return AlphaZero(seed=seed, **kw)


def test_self_play_games_differ_within_a_run():
    """Self-play games differ within a run (noise and temperature, not a fixed argmax on both sides)."""
    az = _az()
    g1 = az.play_game(max_plies=40)
    g2 = az.play_game(max_plies=40)
    assert [o.tobytes() for o in g1.obs] != [o.tobytes() for o in g2.obs]


def test_self_play_is_reproducible_from_the_seed():
    a = _az(seed=3).play_game(max_plies=30)
    b = _az(seed=3).play_game(max_plies=30)
    c = _az(seed=4).play_game(max_plies=30)
    assert [o.tobytes() for o in a.obs] == [o.tobytes() for o in b.obs]
    assert [o.tobytes() for o in a.obs] != [o.tobytes() for o in c.obs]


def test_both_roles_are_recorded_and_counted():
    az = _az()
    g = az.play_game(max_plies=30)
    assert set(g.movers) == {"goat", "tiger"}
    assert az.steps["goat"] + az.steps["tiger"] == len(g.obs)
    assert g.movers[0] == "goat" and g.movers[1] == "tiger"


def test_policy_targets_are_distributions_over_legal_ids():
    az = _az()
    az.play_game(max_plies=20)
    obs, pi, legal, z, phi = az.buffer[0]
    assert abs(pi.sum() - 1.0) < 1e-5 and (pi[~legal] == 0).all() and legal.sum() > 0
    assert -1.0 <= z <= 1.0 and np.isfinite(phi)


def test_mover_targets_use_each_movers_own_perspective():
    movers = ["goat", "tiger", "goat", "tiger"]
    assert mover_targets(movers, "goat") == [1.0, -1.0, 1.0, -1.0]
    assert mover_targets(movers, "tiger") == [-1.0, 1.0, -1.0, 1.0]
    assert mover_targets(movers, None) == [0.0, 0.0, 0.0, 0.0]


def test_training_reduces_loss_on_a_fixed_buffer():
    az = _az(batch_size=64)
    for _ in range(3):
        az.play_game(max_plies=40)
    first = az.train_step()["loss"]
    for _ in range(80):
        last = az.train_step()
    assert last["loss"] < first
    assert set(last) >= {"loss", "policy_loss", "value_loss"}


def test_checkpoint_loads_through_the_common_loader(tmp_path):
    az = _az()
    path = str(tmp_path / "net_step10.pt")
    az.save(path, step=10, meta={"algorithm": "alphazero", "seed": 0})
    ck = common.load_checkpoint(path)
    x = torch.from_numpy(encoding.encode_state(__import__("training.baghchal.rules", fromlist=["x"]).create_initial_state())).unsqueeze(0)
    assert ck.policy(x).shape == (1, 650) and ck.step == 10


def test_random_opponent_games_train_only_the_searching_role():
    """Pure self-play from scratch never gives the weaker role a non-losing game
    (observed: 544 tiger wins vs 8 goat wins); a fraction of games play a random opponent."""
    az = _az(random_frac=1.0)
    g = az.play_game(max_plies=40)
    searched_roles = {m for m, s in zip(g.movers, g.searched) if s}
    assert len(searched_roles) == 1 and any(not s for s in g.searched)
    role = next(iter(searched_roles))
    other = "tiger" if role == "goat" else "goat"
    assert len(az.buffer) == sum(g.searched)
    assert az.steps[role] == sum(g.searched) and az.steps[other] == 0


def test_no_random_games_when_fraction_is_zero():
    g = _az(random_frac=0.0).play_game(max_plies=20)
    assert all(g.searched)


# --------------------------------------------------------------------------- #
# Potential-based value initialisation (the search analogue of reward shaping)
# --------------------------------------------------------------------------- #


def test_shaped_leaf_value_is_network_output_plus_the_mover_potential():
    """Shaping by a potential == initialising the value function with it (Wiewiora 2003):
    with a zeroed value head the leaf value is exactly Phi(mover)."""
    from training.baghchal import rules
    from training.baghchal.reward import RewardModel

    az = _az(reward="shaped")
    with torch.no_grad():
        az.net.value_head[-1].weight.zero_()
        az.net.value_head[-1].bias.zero_()
    s = rules.create_initial_state()
    _, v = az.evaluate(s)
    assert v == pytest.approx(RewardModel("goat", blunder_scale=0.0).potential(s))


def test_shaped_training_target_is_the_residual_outcome_minus_potential():
    az = _az(reward="shaped")
    az.play_game(max_plies=30)
    _, _, _, z, phi = az.buffer[3]
    from training.baghchal import rules  # noqa: F401  (schema check only)

    assert az._target(z, phi) == pytest.approx(z - phi)
    assert _az(reward="sparse")._target(z, phi) == pytest.approx(z)


def test_sparse_mode_keeps_a_bounded_value_head():
    az = _az(reward="sparse")
    from training.baghchal import rules

    _, v = az.evaluate(rules.create_initial_state())
    assert -1.0 <= v <= 1.0
