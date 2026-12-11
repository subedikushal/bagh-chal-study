"""MuZero: learned model with K-step unrolled training and a two-player search backup."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from training.algorithms import common
from training.algorithms.muzero import MuZero, unroll_targets
from training.algorithms.selfplay_base import GameRecord
from training.baghchal import encoding, rules


def _mz(seed=0, **kw):
    kw.setdefault("sims", 6)
    kw.setdefault("hidden", 32)
    kw.setdefault("batch_size", 16)
    kw.setdefault("unroll_steps", 3)
    return MuZero(seed=seed, **kw)


def _game(n=6, winner="goat"):
    g = GameRecord()
    s = rules.create_initial_state()
    for i in range(n):
        legal = encoding.get_legal_action_ids(s)
        mask = np.zeros(650, bool)
        mask[legal] = True
        pi = np.zeros(650, np.float32)
        pi[legal[0]] = 1.0
        g.obs.append(encoding.encode_state(s)); g.pi.append(pi); g.legal.append(mask)
        g.movers.append(s.current); g.actions.append(int(legal[0]))
        s = encoding.apply_encoded_action(s, legal[0])
    g.searched = [True] * n
    g.phi = [0.25] * n
    g.plies, g.winner = n, winner
    return g


def test_dynamics_and_representation_receive_gradients():
    """The dynamics and representation networks receive gradients (the next latent is supervised)."""
    mz = _mz()
    for _ in range(3):
        mz.play_game(max_plies=30)
    mz.optimizer.zero_grad()
    mz.train_step()   # steps the optimiser; re-run manually to inspect grads
    mz.optimizer.zero_grad()
    loss = mz._loss(mz._sample_batch())[0]
    loss.backward()
    for name in ("representation", "dynamics_net", "reward_head", "policy_head", "value_head"):
        grads = [p.grad for p in getattr(mz.net, name).parameters() if p.grad is not None]
        assert grads and sum(float(g.abs().sum()) for g in grads) > 0, name


def test_unroll_targets_shapes_and_masks_at_game_end():
    g = _game(n=6, winner="goat")
    t = unroll_targets(g, t=4, k=3)
    assert t["actions"].shape == (3,) and t["pi"].shape == (4, 650) and t["value"].shape == (4,)
    # plies 4, 5 exist; ply 6 and 7 are past the end
    assert list(t["policy_mask"]) == [True, True, False, False]
    assert t["value"][2] == 0.0 and t["value"][3] == 0.0                 # absorbing
    assert t["reward"][1] == 0.0 or t["reward"][1] == 1.0
    assert t["reward"].shape == (3,)


def test_reward_target_is_the_winning_move_for_its_mover():
    g = _game(n=5, winner=None)
    assert g.rewards == [0.0] * 5
    g.winner = g.movers[-1]
    assert g.rewards[-1] == 1.0 and sum(g.rewards) == 1.0
    g.winner = "tiger" if g.movers[-1] == "goat" else "goat"      # the last mover lost: no reward
    assert sum(g.rewards) == 0.0


def test_latent_is_min_max_normalised():
    mz = _mz()
    x = torch.from_numpy(np.stack([encoding.encode_state(rules.create_initial_state())] * 3))
    h = mz.net.represent(x)
    assert float(h.min().detach()) >= 0.0 and float(h.max().detach()) <= 1.0 + 1e-6


def test_self_play_games_differ_and_are_seeded():
    a1 = _mz(seed=3)
    g1, g2 = a1.play_game(30), a1.play_game(30)
    assert [o.tobytes() for o in g1.obs] != [o.tobytes() for o in g2.obs]
    h = _mz(seed=3).play_game(30)
    assert [o.tobytes() for o in g1.obs] == [o.tobytes() for o in h.obs]


def test_training_reduces_loss():
    mz = _mz(batch_size=32)
    for _ in range(4):
        mz.play_game(max_plies=40)
    first = mz.train_step()["loss"]
    for _ in range(120):
        last = mz.train_step()
    assert last["loss"] < first and set(last) >= {"loss", "policy_loss", "value_loss", "reward_loss"}


def test_checkpoint_roundtrip_through_common_loader(tmp_path):
    mz = _mz()
    path = str(tmp_path / "net_step5.pt")
    mz.save(path, step=5, meta={"seed": 0})
    ck = common.load_checkpoint(path)
    x = torch.from_numpy(encoding.encode_state(rules.create_initial_state())).unsqueeze(0)
    assert ck.policy(x).shape == (1, 650) and ck.meta["algorithm"] == "muzero"


def test_random_opponent_plies_are_kept_for_dynamics_but_have_no_policy_target():
    mz = _mz(random_frac=1.0)
    g = mz.play_game(max_plies=30)
    assert len(mz.buffer) == len(g.obs)                       # the model must unroll through every real ply
    t = unroll_targets(g, t=0, k=3)
    assert list(t["policy_mask"]) == list(g.searched[:4])
    assert mz.steps["goat"] + mz.steps["tiger"] == sum(g.searched)


def test_shaped_muzero_leaf_and_targets_use_the_potential():
    from training.baghchal.reward import RewardModel

    mz = _mz(reward="shaped")
    with torch.no_grad():
        mz.net.value_head[-1].weight.zero_()
        mz.net.value_head[-1].bias.zero_()
    s = rules.create_initial_state()
    _, _, v = mz._model.root(s)
    assert v == pytest.approx(RewardModel("goat", blunder_scale=0.0).potential(s))
    g = _game(n=6, winner="goat")
    t = unroll_targets(g, t=1, k=3, shaped=True)
    z = g.z
    assert t["value"][0] == pytest.approx(z[1] - 0.25) and t["value"][1] == pytest.approx(z[2] - 0.25)
    t0 = unroll_targets(g, t=1, k=3)
    assert t0["value"][0] == pytest.approx(z[1])
    t_end = unroll_targets(g, t=5, k=3, shaped=True)
    assert t_end["value"][1] == 0.0          # absorbing beyond the end: no potential either
