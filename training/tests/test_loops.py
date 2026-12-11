"""Resumable actor-critic training loops used by the co-evolution driver."""

from __future__ import annotations

import numpy as np
import torch

from training.algorithms.a2c import A2C
from training.algorithms.ppo import PPO
from training.baghchal.environment import BaghChalEnv
from training.baghchal.opponents import RandomOpponent
from training.loops import ActorCriticLoop


def _env(role="goat", max_plies=600, seed=0):
    return BaghChalEnv(agent_role=role, opponent=RandomOpponent(np.random.default_rng(seed)), max_plies=max_plies, seed=seed)


def _params(algo):
    net = algo.policy if hasattr(algo, "policy") else algo.actor
    return [p.detach().clone() for p in net.parameters()]


def test_actor_critic_run_is_resumable_and_deterministic():
    def make():
        torch.manual_seed(0)
        return PPO(seed=0), _env(seed=0)

    a, env_a = make()
    loop_a = ActorCriticLoop(a, env_a, horizon=128)
    loop_a.run(256)
    loop_a.run(256)
    b, env_b = make()
    loop_b = ActorCriticLoop(b, env_b, horizon=128)
    loop_b.run(512)
    assert a.steps == b.steps == 512
    for pa, pb in zip(_params(a), _params(b)):
        assert torch.equal(pa, pb)


def test_rollout_marks_time_limit_truncation_as_bootstrapped_episode_end():
    torch.manual_seed(0)
    algo = PPO(seed=0)
    loop = ActorCriticLoop(algo, _env(max_plies=6), horizon=64)
    batch = loop.collect()
    ends = batch.episode_ends
    assert ends.sum() >= 5                      # many short (time-limited) episodes
    assert not batch.terminals.any()            # none of them is a real terminal
    assert np.abs(batch.bootstrap[ends]).sum() > 0   # each bootstraps V(s')
    assert batch.bootstrap[~ends][:-1].sum() == 0    # no wasted forward passes mid-episode


def test_rollout_real_terminal_has_no_bootstrap():
    torch.manual_seed(0)
    algo = A2C(seed=0)
    loop = ActorCriticLoop(algo, _env(role="tiger", max_plies=600), horizon=1024)
    batch = loop.collect()
    assert batch.terminals.any()
    assert (batch.bootstrap[batch.terminals] == 0).all()


def test_run_reports_episode_statistics():
    torch.manual_seed(0)
    algo = PPO(seed=0)
    stats = ActorCriticLoop(algo, _env(role="tiger"), horizon=256).run(1024)
    assert stats["steps"] == algo.steps >= 1024
    assert stats["episodes"] > 0
    assert stats["wins"] + stats["losses"] + stats["draws"] <= stats["episodes"]
    assert np.isfinite(stats["loss"])
