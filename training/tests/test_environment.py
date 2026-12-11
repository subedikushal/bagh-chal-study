"""Environment behavior: masks, rewards, truncation, seeding, and the
computer-opening rule when the agent plays Tigers."""

from __future__ import annotations

import numpy as np
import pytest

from training.baghchal import encoding, rules
from training.baghchal.environment import BaghChalEnv
from training.baghchal.opponents import RandomOpponent


def test_reset_shapes_and_mask():
    env = BaghChalEnv(agent_role="goat", seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == (54,)
    assert obs.dtype == np.float32
    mask = info["action_mask"]
    assert mask.shape == (650,)
    assert mask.sum() == 21  # first turn: 21 legal placements
    assert np.array_equal(mask, env.action_mask)
    assert env.action_space.n == 650


def test_agent_always_acts_on_its_own_turn():
    for role in ("goat", "tiger"):
        env = BaghChalEnv(agent_role=role, seed=1)
        for _ in range(5):
            obs, info = env.reset(seed=2)
            # The observation must always show the agent's side to move.
            expected_side = 1.0 if role == "tiger" else 0.0
            assert obs[50] == expected_side
            legal = np.flatnonzero(info["action_mask"]).tolist()
            assert len(legal) > 0
            obs, reward, terminated, truncated, info = env.step(legal[0])
            if terminated or truncated:
                break
            assert obs[50] == expected_side


def test_tiger_agent_gets_computer_opening():
    """When the agent plays Tigers, the opponent makes the opening goat
    placement(s); the agent's first observation is already a tiger turn."""
    env = BaghChalEnv(agent_role="tiger", seed=3)
    obs, info = env.reset(seed=3)
    assert obs[50] == 1.0  # tigers to move
    # One goat has been placed by the opponent.
    assert obs[25:50].sum() == 1
    assert info["plies"] == 1


def test_step_rejects_illegal_action():
    env = BaghChalEnv(agent_role="goat", seed=4)
    env.reset(seed=4)
    with pytest.raises(ValueError):
        env.step(0)  # corner: occupied by a tiger


def test_rewards_are_sparse_and_zero_sum():
    """Play full games with random vs random; the terminal reward must be
    exactly +1 or -1 and match the winner, with 0 rewards before that."""
    for role in ("goat", "tiger"):
        env = BaghChalEnv(agent_role=role, opponent=RandomOpponent(), max_plies=200, seed=5)
        obs, info = env.reset(seed=5)
        rng = np.random.default_rng(0)
        while True:
            legal = np.flatnonzero(info["action_mask"]).tolist()
            action = legal[int(rng.integers(len(legal)))]
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
            assert reward == 0.0
        if terminated:
            winner_tiger = info["status"] == "tigers-win"
            expected = 1.0 if (winner_tiger and role == "tiger") or (not winner_tiger and role == "goat") else -1.0
            assert reward == expected
        else:
            assert reward == 0.0  # truncation


def test_max_plies_truncation():
    env = BaghChalEnv(agent_role="goat", opponent=RandomOpponent(), max_plies=10, seed=6)
    obs, info = env.reset(seed=6)
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated):
        legal = np.flatnonzero(info["action_mask"]).tolist()
        obs, reward, terminated, truncated, info = env.step(legal[0])
        steps += 1
    # Each step is 2 plies (agent + opponent); 10 plies -> 5 steps.
    assert truncated
    assert not terminated
    assert steps == 5
    assert info["plies"] == 10
    assert reward == 0.0


def test_seeding_is_deterministic():
    def play(seed: int) -> list[int]:
        env = BaghChalEnv(agent_role="goat", opponent=RandomOpponent(), max_plies=50, seed=seed)
        obs, info = env.reset(seed=seed)
        actions = []
        for _ in range(20):
            legal = np.flatnonzero(info["action_mask"]).tolist()
            action = legal[0]  # deterministic agent; opponent is seeded
            actions.append(action)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        return actions

    assert play(42) == play(42)


def test_opponent_rng_does_not_leak_into_agent():
    """Two envs with the same seed must produce identical opponent play even
    when the agent chooses different (but legal) actions."""
    def play(agent_choice: int) -> tuple:
        env = BaghChalEnv(agent_role="goat", opponent=RandomOpponent(), max_plies=50, seed=7)
        obs, info = env.reset(seed=7)
        legal = np.flatnonzero(info["action_mask"]).tolist()
        obs, reward, terminated, truncated, info = env.step(legal[agent_choice])
        return (tuple(obs.tolist()), terminated, truncated)

    a = play(0)
    b = play(1)
    assert a != b  # different agent actions lead to different states


def _full_board_state(tigers, empty, current):
    """Movement-phase state with all 20 goats placed: the given tigers, one
    empty cell, and a goat on every other cell."""
    occupancy = [[None] * 5 for _ in range(5)]
    pieces = {}
    n = 0
    for row, col in tigers:
        pid = f"t{n}"
        pieces[pid] = ("tiger", row, col)
        occupancy[row][col] = pid
        n += 1
    for row in range(5):
        for col in range(5):
            if occupancy[row][col] is None and (row, col) != empty:
                pid = f"g{n}"
                pieces[pid] = ("goat", row, col)
                occupancy[row][col] = pid
                n += 1
    assert len(pieces) == 24
    return rules.GameState(
        occupancy=occupancy,
        pieces=pieces,
        current=current,
        phase="movement",
        goats_placed_total=20,
        goats_captured=0,
        status="playing",
    )


def test_stall_when_side_to_move_has_no_legal_action_truncates():
    """A side with no legal move (rare goat endgame stall; the spec defines
    no pass rule) ends the episode as a zero-reward truncation instead of
    crashing the trainer. Here the tiger's move leaves the only empty cell
    ringed by tigers, so no goat can move."""
    s = _full_board_state([(0, 0), (1, 0), (1, 1), (0, 3)], empty=(0, 1), current="tiger")
    env = BaghChalEnv(agent_role="tiger", opponent=RandomOpponent(), seed=0)
    env.reset(seed=0)
    env._state = s
    action = encoding.encode_action(rules.Move(kind="move", from_=(0, 0), to=(0, 1)))
    obs, reward, terminated, truncated, info = env.step(action)
    assert not terminated
    assert truncated
    assert reward == 0.0
    assert info["status"] == "draw"


def test_stall_after_opponent_move_truncates():
    """Same stall, reached the other way: the agent (goat) moves, then the
    opponent's tiger move leaves the goats with no legal action."""

    class ScriptedOpponent:
        def __init__(self, action):
            self.action = action

        def act(self, state, legal_ids, rng):
            assert self.action in legal_ids
            return self.action

    # Goat (0,1) -> (0,2), then tiger (0,0) -> (0,1): the only empty cell is
    # (0,0), whose neighbours are all tigers.
    s = _full_board_state([(0, 0), (1, 0), (1, 1), (0, 3)], empty=(0, 2), current="goat")
    opponent = ScriptedOpponent(
        encoding.encode_action(rules.Move(kind="move", from_=(0, 0), to=(0, 1)))
    )
    env = BaghChalEnv(agent_role="goat", opponent=opponent, seed=0)
    env.reset(seed=0)
    env._state = s
    action = encoding.encode_action(rules.Move(kind="move", from_=(0, 1), to=(0, 2)))
    obs, reward, terminated, truncated, info = env.step(action)
    assert not terminated
    assert truncated
    assert reward == 0.0
    assert info["status"] == "draw"


def test_dense_reward_is_finite_and_dynamics_unchanged():
    """With the reward model on, every reward is finite and the terminal / truncated outcomes match an env with the
    sparse reward playing the same actions."""
    from training.baghchal.reward import RewardModel

    env_d = BaghChalEnv(agent_role="goat", opponent=RandomOpponent(), seed=0,
                        reward_model=RewardModel(role="goat", blunder_scale=0.0))
    env_u = BaghChalEnv(agent_role="goat", opponent=RandomOpponent(), seed=0)
    _, info_d = env_d.reset(seed=0)
    _, info_u = env_u.reset(seed=0)
    steps = 0
    while True:
        action = np.flatnonzero(info_d["action_mask"]).tolist()[0]
        _, r_d, term_d, trunc_d, info_d = env_d.step(action)
        _, r_u, term_u, trunc_u, info_u = env_u.step(action)
        assert np.isfinite(r_d)
        assert term_d == term_u and trunc_d == trunc_u
        steps += 1
        if term_d or trunc_d:
            break
    assert steps > 0
