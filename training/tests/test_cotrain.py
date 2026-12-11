"""Opponent pools and the model-free co-evolution driver."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from training import cotrain
from training.algorithms.ppo import PPO
from training.baghchal import encoding, rules
from training.baghchal.opponents import EpisodePool, RandomOpponent
from training.pools import StochasticPolicyOpponent, build_role_pool


def _state():
    s = rules.create_initial_state()
    return s, encoding.get_legal_action_ids(s)


def test_stochastic_opponent_samples_only_legal_and_varies():
    torch.manual_seed(0)
    algo = PPO(seed=0)
    opp = StochasticPolicyOpponent(algo.actor, "goat", mode="sample")
    s, legal = _state()
    rng = np.random.default_rng(0)
    picks = {opp.act(s, legal, rng) for _ in range(60)}
    assert picks <= set(legal) and len(picks) > 3


def test_stochastic_opponent_does_not_touch_the_source_learner():
    torch.manual_seed(0)
    algo = PPO(seed=0)
    before_steps = algo.steps
    before_gen = algo.generator.get_state().clone()
    opp = StochasticPolicyOpponent(algo.actor, "goat", mode="sample")
    s, legal = _state()
    for _ in range(20):
        opp.act(s, legal, np.random.default_rng(1))
    assert algo.steps == before_steps
    assert torch.equal(algo.generator.get_state(), before_gen)


def test_snapshot_is_frozen_while_the_live_policy_changes():
    torch.manual_seed(0)
    algo = PPO(seed=0)
    snap = StochasticPolicyOpponent(algo.actor, "goat", mode="sample", snapshot=True)
    live = StochasticPolicyOpponent(algo.actor, "goat", mode="sample")
    with torch.no_grad():
        for p in algo.actor.parameters():
            p.add_(1.0)
    obs = torch.from_numpy(encoding.encode_state(rules.create_initial_state())).unsqueeze(0)
    assert not torch.equal(snap.policy(obs), live.policy(obs))


def test_build_role_pool_weights_and_membership():
    rng = np.random.default_rng(0)
    latest = RandomOpponent(rng)
    snaps = [RandomOpponent(rng) for _ in range(3)]
    pool = build_role_pool(latest, snaps, rng, weights=(0.5, 0.3, 0.2))
    assert isinstance(pool, EpisodePool)
    assert len(pool.opponents) == 1 + 3 + 1            # latest, 3 snapshots, random
    assert pool.weights[0] == pytest.approx(0.5)
    assert pool.weights[1:4].sum() == pytest.approx(0.3)
    assert pool.weights[-1] == pytest.approx(0.2)
    first = build_role_pool(latest, [], rng, weights=(0.5, 0.3, 0.2))
    assert len(first.opponents) == 2 and first.weights.sum() == pytest.approx(1.0)


def _run(tmp_path, algorithm="ppo", extra=()):
    out = tmp_path / f"run-{algorithm}"
    cotrain.main([
        "--algorithm", algorithm, "--seed", "100", "--steps-per-role", "512",
        "--phase-steps", "256", "--horizon", "128", "--max-plies", "60",
        "--probe-games", "2", "--out", str(out), *extra,
    ])
    return out


def test_cotrain_writes_dense_checkpoints_manifest_and_events(tmp_path):
    out = _run(tmp_path)
    ckpts = sorted(os.listdir(out / "checkpoints"))
    assert any(c.startswith("goat_step") for c in ckpts) and any(c.startswith("tiger_step") for c in ckpts)
    assert len([c for c in ckpts if c.startswith("goat_step")]) == 2   # 512 / 256 phases
    manifest = json.load(open(out / "manifest.json"))
    assert manifest["algorithm"] == "ppo" and manifest["goat_mask"] == "legal"
    assert (out / "done.json").exists()
    events = [json.loads(line) for line in open(out / "events.jsonl")]
    types = {e["type"] for e in events}
    assert {"step", "phase", "probe", "checkpoint"} <= types
    from training.algorithms import common
    ck = common.load_checkpoint(str(out / "checkpoints" / [c for c in ckpts if c.startswith("goat_step")][-1]))
    assert ck.meta["role"] == "goat" and ck.critic is not None


def test_cotrain_is_deterministic(tmp_path):
    a = _run(tmp_path / "a")
    b = _run(tmp_path / "b")

    def losses(run):
        return [e["loss"] for e in map(json.loads, open(run / "events.jsonl")) if e["type"] == "step" and "loss" in e]

    assert losses(a) == losses(b) and len(losses(a)) > 0


# --------------------------------------------------------------------------- #
# Anchor-curriculum arm: alpha-beta opponents in the training pool
# --------------------------------------------------------------------------- #


def test_pool_with_anchors_adds_alpha_beta_entries_and_keeps_weights_normalised():
    from training.pools import AlphaBetaOpponent

    rng = np.random.default_rng(0)
    latest = RandomOpponent(rng)
    anchors = [AlphaBetaOpponent(1), AlphaBetaOpponent(2), AlphaBetaOpponent(3)]
    pool = build_role_pool(latest, [], rng, weights=(0.5, 0.3, 0.2), anchors=anchors, anchor_weight=0.4)
    assert len(pool.opponents) == 1 + 1 + 3                    # latest, random, three anchors
    assert pool.weights.sum() == pytest.approx(1.0)
    assert pool.weights[2:].sum() == pytest.approx(0.4)
    assert pool.weights[0] == pytest.approx(0.5 * 0.6 / (0.5 + 0.2))      # base weights scaled by (1 - anchor_weight)


def test_alpha_beta_opponent_plays_legal_moves():
    from training.pools import AlphaBetaOpponent

    s, legal = _state()
    o = AlphaBetaOpponent(2)
    assert all(o.act(s, legal, np.random.default_rng(i)) in legal for i in range(10))


def test_cotrain_anchor_arm_runs_and_records_its_recipe(tmp_path):
    out = _run(tmp_path, "ppo", ("--anchor-depths", "1", "2", "--anchor-weight", "0.3"))
    m = json.load(open(out / "manifest.json"))
    assert m["anchor_depths"] == [1, 2] and m["anchor_weight"] == 0.3
    ev = [json.loads(line) for line in open(out / "events.jsonl")]
    sizes = {e["pool_size"] for e in ev if e["type"] == "phase"}
    assert max(sizes) >= 4                                     # latest/snapshots + random + 2 anchors




def test_learning_rate_defaults_are_fixed_and_can_be_overridden(tmp_path):
    """The model-free learning rates are fixed settings of both arms."""
    assert cotrain.DEFAULT_LR == {"ppo": 1e-3, "a2c": 1e-3}
    out = _run(tmp_path, "ppo")
    assert json.load(open(out / "manifest.json"))["hyperparameters"]["goat"]["lr"] == 1e-3
    out2 = _run(tmp_path / "x", "ppo", ("--lr", "5e-4"))
    assert json.load(open(out2 / "manifest.json"))["hyperparameters"]["tiger"]["lr"] == 5e-4


@pytest.mark.parametrize("algorithm", ["ppo", "a2c"])
def test_the_hidden_width_reaches_the_networks_the_checkpoints_and_the_loader(tmp_path, algorithm):
    """Wider networks (a candidate setting of the exact-guided arm) reach the checkpoints, which must rebuild them."""
    out = _run(tmp_path, algorithm, extra=("--hidden", "256"))
    manifest = json.load(open(out / "manifest.json"))
    assert manifest["cli"]["hidden"] == 256
    from training.algorithms import common
    ckpts = sorted(c for c in os.listdir(out / "checkpoints") if c.startswith("goat_step"))
    ck = common.load_checkpoint(str(out / "checkpoints" / ckpts[-1]))
    assert ck.meta["hidden"] == 256
    assert ck.policy.net[0].weight.shape[0] == 256
    assert ck.critic.net[0].weight.shape[0] == 256


def test_the_default_width_is_unchanged(tmp_path):
    out = _run(tmp_path, "ppo")
    from training.algorithms import common
    ckpts = sorted(c for c in os.listdir(out / "checkpoints") if c.startswith("goat_step"))
    assert common.load_checkpoint(str(out / "checkpoints" / ckpts[-1])).policy.net[0].weight.shape[0] == 128
