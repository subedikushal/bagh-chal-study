"""Reward model: bounded role-specific potentials, potential-based shaping,
the blunder penalty, terminal rewards, and backward compatibility (off)."""

from __future__ import annotations

import numpy as np
import pytest

from training.baghchal import encoding, rules
from training.baghchal.opponents import RandomOpponent
from training.baghchal.reward import RewardModel, goat_reward_model


def _movement_state(tigers, goats, current="goat", goats_captured=0, placed=20):
    """A movement-phase state with the given tigers/goats on an otherwise
    empty board (the reserve absorbs the rest)."""
    occupancy = [[None] * 5 for _ in range(5)]
    pieces = {}
    n = 0
    for row, col in tigers:
        pid = f"t{n}"
        pieces[pid] = ("tiger", row, col)
        occupancy[row][col] = pid
        n += 1
    for row, col in goats:
        pid = f"g{n}"
        pieces[pid] = ("goat", row, col)
        occupancy[row][col] = pid
        n += 1
    return rules.GameState(
        occupancy=occupancy,
        pieces=pieces,
        current=current,
        phase="movement",
        goats_placed_total=placed,
        goats_captured=goats_captured,
        status="playing",
    )


# ---------------------------------------------------------------------- #
# Potentials
# ---------------------------------------------------------------------- #


def test_goat_potential_bounded_and_finite():
    rm = goat_reward_model()
    env_states = []
    # Walk a random game and check the potential at every agent turn.
    state = rules.create_initial_state()
    rng = np.random.default_rng(0)
    for _ in range(400):
        if state.status != "playing":
            break
        legal = rules.all_legal_moves(state)
        if not legal:
            break
        move = legal[int(rng.integers(len(legal)))]
        state = rules.apply_move(state, move)
        v = rm.potential(state)
        assert np.isfinite(v)
        assert -1.5 <= v <= 1.5
        env_states.append(v)
    assert env_states


def test_goat_potential_zero_when_finished():
    rm = goat_reward_model()
    won = _movement_state(tigers=[(0, 0)], goats=[], current="goat")
    won.status = "goats-win"
    lost = _movement_state(tigers=[(0, 0)], goats=[], current="goat")
    lost.status = "tigers-win"
    assert rm.potential(won) == 0.0
    assert rm.potential(lost) == 0.0


def test_goat_potential_rises_as_tigers_trapped():
    """A tiger with no empty neighbours (and no capture) is fully trapped and
    must raise the goat's potential versus the same tiger with open squares."""
    rm = goat_reward_model()
    # Tiger at (0,0): open (0,1) and (1,0) -> mobility 2.
    open_state = _movement_state(tigers=[(0, 0)], goats=[(2, 2)], current="goat")
    # Same tiger, but (0,1),(1,0) are goats AND (0,2),(2,0) filled so no
    # capture is possible -> mobility 0.
    trapped_state = _movement_state(
        tigers=[(0, 0)],
        goats=[(0, 1), (1, 0), (0, 2), (2, 0)],
        current="goat",
    )
    assert rm.potential(trapped_state) > rm.potential(open_state)


def test_goat_potential_falls_when_goat_eaten():
    rm = goat_reward_model()
    base = dict(tigers=[(0, 0), (0, 4), (4, 0), (4, 4)], goats=[(2, 2), (2, 3)], current="goat")
    before = _movement_state(goats_captured=0, **base)
    after = _movement_state(goats_captured=1, **base)
    assert rm.potential(after) < rm.potential(before)


def test_tiger_potential_rises_with_captures():
    rm = RewardModel(role="tiger")
    base = dict(tigers=[(0, 0), (0, 4), (4, 0), (4, 4)], goats=[(1, 1), (2, 2)], current="tiger")
    early = _movement_state(goats_captured=0, **base)
    late = _movement_state(goats_captured=4, **base)
    assert rm.potential(late) > rm.potential(early)


def test_tiger_potential_rewards_threat():
    """A tiger sitting on a goat with an open landing square (a live capture)
    has a higher potential than the same tiger with no capture available."""
    rm = RewardModel(role="tiger")
    # Tiger (0,0) can capture the goat at (0,1) by jumping to the empty (0,2).
    threat = _movement_state(tigers=[(0, 0)], goats=[(0, 1)], current="tiger")
    # Same layout but (0,2) is blocked, so the capture is not available.
    no_threat = _movement_state(tigers=[(0, 0)], goats=[(0, 1), (0, 2)], current="tiger")
    assert rm.potential(threat) > rm.potential(no_threat)


# ---------------------------------------------------------------------- #
# Shaping
# ---------------------------------------------------------------------- #


def test_shaping_matches_potential_formula():
    rm = goat_reward_model(gamma=0.99, shaping_scale=1.0)
    s = rules.create_initial_state()
    rng = np.random.default_rng(1)
    for _ in range(200):
        if s.status != "playing":
            break
        legal = rules.all_legal_moves(s)
        if not legal:
            break
        move = legal[int(rng.integers(len(legal)))]
        s2 = rules.apply_move(s, move)
        expected = rm.gamma * rm.potential(s2) - rm.potential(s)
        assert rm.shaping(s, s2) == pytest.approx(expected)
        s = s2


def test_shaping_negative_when_goat_backfoot():
    """A move that lets a goat get eaten (capture progress up) must produce a
    negative shaping reward for the goat."""
    rm = goat_reward_model()
    base = dict(tigers=[(0, 0), (0, 4), (4, 0), (4, 4)], goats=[(2, 2), (2, 3)], current="goat")
    before = _movement_state(goats_captured=0, **base)
    after = _movement_state(goats_captured=1, **base)
    assert rm.shaping(before, after) < 0.0


def test_shaping_positive_when_goat_improves():
    """Trapping a tiger (more trap progress) must produce a positive shaping
    reward for the goat."""
    rm = goat_reward_model()
    open_state = _movement_state(tigers=[(0, 0)], goats=[(2, 2)], current="goat")
    trapped_state = _movement_state(
        tigers=[(0, 0)], goats=[(0, 1), (1, 0), (0, 2), (2, 0)], current="goat"
    )
    assert rm.shaping(open_state, trapped_state) > 0.0


# ---------------------------------------------------------------------- #
# Blunder penalty
# ---------------------------------------------------------------------- #


def test_blunder_penalizes_capturable_placement():
    rm = goat_reward_model(blunder_scale=0.1)
    state = rules.create_initial_state()
    # (0,1) is adjacent to the tiger at (0,0) with an empty (0,2) -> immediate
    # threat, full penalty.
    unsafe = encoding.encode_action(rules.Move(kind="place", from_=(0, 1), to=(0, 1)))
    agent_state = encoding.apply_encoded_action(state, unsafe)
    assert rm.blunder(state, agent_state, unsafe) == pytest.approx(-0.1)
    # (2,2) is not immediately capturable, but a corner tiger can step in and
    # eat it next turn -> one-move threat, half penalty.
    lookahead = encoding.encode_action(rules.Move(kind="place", from_=(2, 2), to=(2, 2)))
    agent_state2 = encoding.apply_encoded_action(state, lookahead)
    assert rm.blunder(state, agent_state2, lookahead) == pytest.approx(-0.05)


def test_blunder_penalizes_capturable_move():
    rm = goat_reward_model(blunder_scale=0.2)
    # Tiger (0,0) threatens (0,1); a goat at (1,1) moving to (0,1) walks into it.
    s = _movement_state(
        tigers=[(0, 0), (0, 4), (4, 0), (4, 4)],
        goats=[(1, 1), (2, 2)],
        current="goat",
    )
    move = encoding.encode_action(rules.Move(kind="move", from_=(1, 1), to=(0, 1)))
    agent_state = encoding.apply_encoded_action(s, move)
    assert rm.blunder(s, agent_state, move) == pytest.approx(-0.2)


def test_blunder_is_goat_only():
    rm = RewardModel(role="tiger", blunder_scale=0.5)
    state = rules.create_initial_state()
    # A tiger "move" action id; the tiger blunder must always be 0.
    action = encoding.encode_action(rules.Move(kind="move", from_=(0, 0), to=(0, 1)))
    assert rm.blunder(state, state, action) == 0.0


# ---------------------------------------------------------------------- #
# Terminal + composition
# ---------------------------------------------------------------------- #


def test_terminal_rewards_by_role():
    won = _movement_state(tigers=[(0, 0)], goats=[], current="goat")
    won.status = "goats-win"
    lost = _movement_state(tigers=[(0, 0)], goats=[], current="goat")
    lost.status = "tigers-win"
    assert goat_reward_model().terminal(won) == 1.0
    assert goat_reward_model().terminal(lost) == -1.0
    assert RewardModel(role="tiger").terminal(won) == -1.0
    assert RewardModel(role="tiger").terminal(lost) == 1.0
    # Still playing / draw -> 0.
    assert goat_reward_model().terminal(_movement_state(tigers=[(0, 0)], goats=[])) == 0.0


def test_step_reward_combines_components():
    rm = goat_reward_model(gamma=0.99, shaping_scale=1.0, blunder_scale=0.1)
    state = rules.create_initial_state()
    unsafe = encoding.encode_action(rules.Move(kind="place", from_=(0, 1), to=(0, 1)))
    agent_state = encoding.apply_encoded_action(state, unsafe)
    # Not terminal: reward = shaping + blunder.
    expected = rm.shaping(state, agent_state) + rm.blunder(state, agent_state, unsafe)
    assert rm.step_reward(state, agent_state, agent_state, unsafe) == pytest.approx(expected)
    assert rm.step_reward(state, agent_state, agent_state, unsafe) < 0.0


def test_disabled_model_is_all_zero():
    rm = goat_reward_model(enabled=False)
    state = rules.create_initial_state()
    action = encoding.encode_action(rules.Move(kind="place", from_=(0, 1), to=(0, 1)))
    agent_state = encoding.apply_encoded_action(state, action)
    assert rm.potential(state) == 0.0
    assert rm.shaping(state, agent_state) == 0.0
    assert rm.blunder(state, agent_state, action) == 0.0
    won = _movement_state(tigers=[(0, 0)], goats=[])
    won.status = "goats-win"
    assert rm.terminal(won) == 0.0
    assert rm.step_reward(state, agent_state, agent_state, action) == 0.0


def test_rewards_finite_over_full_game():
    """Every per-move reward from a full random game is finite (no NaN/inf)."""
    rm = goat_reward_model()
    state = rules.create_initial_state()
    rng = np.random.default_rng(2)
    count = 0
    while state.status == "playing":
        legal = rules.all_legal_moves(state)
        if not legal:
            break
        move = legal[int(rng.integers(len(legal)))]
        action = encoding.encode_action(move)
        agent_state = rules.apply_move(state, move)
        r = rm.step_reward(state, agent_state, agent_state, action)
        assert np.isfinite(r)
        count += 1
        state = agent_state
    assert count > 0


def test_env_with_reward_model_finite_and_terminal_correct():
    """Through the env: every reward is finite, the terminal reward matches the
    winner, and the game dynamics (terminal/truncated) match an unshaped env."""
    from training.baghchal.environment import BaghChalEnv

    rm = goat_reward_model()
    env_d = BaghChalEnv(agent_role="goat", opponent=RandomOpponent(), seed=0, reward_model=rm)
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
    if term_d:
        # The terminal *component* must match the winner. (The total final
        # reward also carries the shaping term -Phi(prev), so its sign is not
        # guaranteed to match the winner — potential-based shaping preserves
        # the optimal policy, not per-step reward signs.)
        winner_goat = info_d["status"] == "goats-win"
        expected = 1.0 if winner_goat else -1.0
        assert rm.terminal(env_d._state) == expected
