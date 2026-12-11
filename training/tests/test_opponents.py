"""Opponent tests: legality, determinism of policy opponents, pool weighting."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from training.algorithms import common
from training.baghchal import encoding, rules, safe_mask
from training.baghchal.opponents import EpisodePool, PolicyOpponent, RandomOpponent


def test_random_opponent_only_plays_legal():
    opp = RandomOpponent(np.random.default_rng(0))
    state = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(state)
    rng = np.random.default_rng(1)
    for _ in range(200):
        assert opp.act(state, legal, rng) in legal


def test_policy_opponent_is_deterministic_and_legal():
    policy = common.PolicyNet()
    policy.eval()
    opp = PolicyOpponent(policy, "goat")
    state = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(state)
    rng = np.random.default_rng(2)
    first = opp.act(state, legal, rng)
    for _ in range(5):
        assert opp.act(state, legal, rng) == first
    assert first in legal


class _FixedLogits(torch.nn.Module):
    """Policy stub: returns the same fixed 650-dim logit vector for any input."""

    def __init__(self, logits: np.ndarray) -> None:
        super().__init__()
        self.logits = torch.tensor(np.asarray(logits, dtype=np.float32))

    def forward(self, x):
        return self.logits.unsqueeze(0)


def _state_after(actions):
    state = rules.create_initial_state()
    for a in actions:
        state = encoding.apply_encoded_action(state, int(a))
    return state


def test_policy_opponent_applies_the_tactical_goat_mask():
    # After goat place + one tiger move (actions 19, 541) it is the goat's placement turn. A placement that a tiger can
    # capture immediately is removed by the tactical mask, so a policy that strongly prefers it plays a safe placement.
    state = _state_after([19, 541])
    legal = encoding.get_legal_action_ids(state)
    tactical = safe_mask.tactical_goat_mask(state, encoding.get_legal_action_mask(state))
    unsafe = [a for a in legal if not tactical[a]]
    assert unsafe and state.current == "goat" and state.phase == "placement"

    logits = np.zeros(encoding.ACTION_COUNT, dtype=np.float32)
    logits[unsafe[0]] = 100.0
    policy = _FixedLogits(logits)

    plain = PolicyOpponent(policy, "goat")
    assert plain.act(state, legal, np.random.default_rng(0)) == unsafe[0]

    masked = PolicyOpponent(policy, "goat", goat_mask="tactical")
    chosen = masked.act(state, legal, np.random.default_rng(0))
    assert chosen != unsafe[0] and tactical[chosen]


def test_policy_opponent_goat_mask_is_goat_only():
    opp = PolicyOpponent(_FixedLogits(np.zeros(encoding.ACTION_COUNT)), "tiger", goat_mask="tactical")
    assert opp.goat_mask == "legal"       # no-op for the tiger role


def test_opponent_pool_respects_weights_and_legality():
    a = RandomOpponent(np.random.default_rng(3))

    class LastLegal:
        def act(self, state, legal_ids, rng):
            return int(legal_ids[-1])

    pool = EpisodePool([(a, 1.0), (LastLegal(), 1.0)], np.random.default_rng(4))
    state = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(state)
    picks = set()
    for i in range(40):
        pool.begin_episode()  # the pool plays one opponent per episode
        picks.add(pool.act(state, legal, np.random.default_rng(i)))
    assert legal[-1] in picks  # the second opponent was used
    assert len(picks) >= 2  # both opponents were used
    assert all(p in legal for p in picks)


def test_opponent_pool_rejects_empty_and_nonpositive():
    with pytest.raises(ValueError):
        EpisodePool([])
    with pytest.raises(ValueError):
        EpisodePool([(RandomOpponent(), 0.0)])
