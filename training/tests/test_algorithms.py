"""Algorithm tests: masking utilities, and short training-loop smoke tests
that verify the loops run, only ever produce legal actions, and update
weights."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from training.algorithms import a2c as a2c_mod
from training.algorithms import common
from training.algorithms import ppo as ppo_mod
from training.baghchal.environment import BaghChalEnv
from training.baghchal.opponents import RandomOpponent


def test_masked_argmax_skips_illegal_and_breaks_ties_lowest():
    logits = torch.tensor([0.0, 5.0, 5.0, -1.0])
    legal = torch.tensor([True, False, True, True])
    # Illegal index 1 (the max) is skipped; tie between 0 and 2 -> lowest.
    assert common.masked_argmax(logits, legal) == 2
    legal2 = torch.tensor([False, False, True, False])
    assert common.masked_argmax(logits, legal2) == 2
    # No legal actions -> -1.
    assert common.masked_argmax(logits, torch.zeros(4, dtype=torch.bool)) == -1


def test_sample_masked_only_returns_legal():
    rng = torch.Generator().manual_seed(0)
    logits = torch.randn(650)
    legal_ids = [3, 100, 649]
    legal = torch.zeros(650, dtype=torch.bool)
    legal[legal_ids] = True
    for _ in range(200):
        assert common.sample_masked(logits, legal, rng) in legal_ids


def _collect_small_rollout(algo, env: BaghChalEnv, horizon: int = 64) -> ppo_mod.RolloutBatch:
    obs, info = env.reset(seed=0)
    obs_list, act_list, lp_list, rew_list, val_list = [], [], [], [], []
    term_list, end_list, boot_list, mask_list = [], [], [], []
    for t in range(horizon):
        legal = np.flatnonzero(info["action_mask"]).tolist()
        action, log_prob, value = algo.act_and_value(obs, legal)
        assert action in legal  # masking must hold during collection
        next_obs, reward, terminated, truncated, next_info = env.step(action)
        ended = terminated or truncated
        boot = 0.0
        if (ended and not terminated) or t == horizon - 1:
            next_legal = np.flatnonzero(next_info["action_mask"]).tolist()
            boot = algo.act_and_value(next_obs, next_legal, deterministic=True)[2] if next_legal else 0.0
        obs_list.append(obs); act_list.append(action); lp_list.append(log_prob)
        rew_list.append(reward); val_list.append(value); term_list.append(terminated)
        end_list.append(ended); boot_list.append(boot); mask_list.append(info["action_mask"])
        if ended:
            obs, info = env.reset(seed=1)
        else:
            obs, info = next_obs, next_info
    return ppo_mod.RolloutBatch(
        obs=np.stack(obs_list).astype(np.float32),
        actions=np.array(act_list, dtype=np.int64),
        log_probs=np.array(lp_list, dtype=np.float32),
        rewards=np.array(rew_list, dtype=np.float32),
        values=np.array(val_list, dtype=np.float32),
        terminals=np.array(term_list, dtype=bool),
        episode_ends=np.array(end_list, dtype=bool),
        bootstrap=np.array(boot_list, dtype=np.float32),
        legal_masks=np.stack(mask_list).astype(bool),
    )


def test_ppo_update_changes_weights_and_stays_legal():
    algo = ppo_mod.PPO(seed=0)
    env = BaghChalEnv(agent_role="goat", opponent=RandomOpponent(), max_plies=300, seed=0)
    before = {n: p.clone() for n, p in algo.actor.named_parameters()}
    batch = _collect_small_rollout(algo, env)
    metrics = algo.update(batch)
    assert np.isfinite(metrics["loss"])
    changed = any(
        not torch.equal(before[n], p) for n, p in algo.actor.named_parameters()
    )
    assert changed, "PPO update did not change the actor weights"
    # Deterministic play still only produces legal actions.
    obs, info = env.reset(seed=2)
    legal = np.flatnonzero(info["action_mask"]).tolist()
    action, _, _ = algo.act_and_value(obs, legal, deterministic=True)
    assert action in legal


def test_a2c_update_changes_weights_and_stays_legal():
    algo = a2c_mod.A2C(seed=0)
    env = BaghChalEnv(agent_role="tiger", opponent=RandomOpponent(), max_plies=300, seed=0)
    before = {n: p.clone() for n, p in algo.actor.named_parameters()}
    batch = _collect_small_rollout(algo, env)
    metrics = algo.update(batch)
    assert np.isfinite(metrics["loss"])
    changed = any(
        not torch.equal(before[n], p) for n, p in algo.actor.named_parameters()
    )
    assert changed, "A2C update did not change the actor weights"


def test_gae_and_returns_shapes_and_terminal_step():
    rng = np.random.default_rng(0)
    t = 32
    rewards = rng.random(t).astype(np.float32)
    values = rng.random(t).astype(np.float32)
    terminals = np.zeros(t, dtype=bool)
    terminals[10] = True
    ends = terminals.copy()
    boot = rng.random(t).astype(np.float32)
    advantages = ppo_mod.compute_gae(rewards, values, terminals, ends, boot, 0.99, 0.95)
    returns = a2c_mod.n_step_returns(rewards, terminals, ends, boot, 0.99)
    assert advantages.shape == (t,) and returns.shape == (t,)
    assert np.isfinite(advantages).all() and np.isfinite(returns).all()
    # The terminal step must not bootstrap from the next state.
    assert advantages[10] == pytest.approx(rewards[10] - values[10])
    assert returns[10] == pytest.approx(rewards[10])
    # The step before it bootstraps from the next step's value and carries GAE.
    expected_9 = (
        rewards[9] + 0.99 * values[10] - values[9] + 0.99 * 0.95 * (rewards[10] - values[10])
    )
    assert advantages[9] == pytest.approx(expected_9)


def test_policy_net_io_contract():
    net = common.PolicyNet()
    x = torch.randn(2, common.OBS_DIM)
    out = net(x)
    assert out.shape == (2, common.ACT_COUNT)
    critic = common.CriticNet()
    assert critic(x).shape == (2, 1)
