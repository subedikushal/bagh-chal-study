from dataclasses import replace

import numpy as np
import pytest
import torch

from training.algorithms.alphazero import AlphaZero
from training.algorithms.muzero import MuZero, unroll_targets
from training.algorithms.selfplay_base import GameRecord
from training.baghchal import encoding, rules
from training.baghchal.adjudication import RepetitionTracker
from training.baghchal.environment import BaghChalEnv
from training.baghchal.reward import CompetitiveReward, placement_rescue_reward
from training.tablebase import state_from_masks


def test_shared_potential_rewards_safe_placement_and_telescopes():
    goat, tiger = (CompetitiveReward(role) for role in ("goat", "tiger"))
    start = rules.create_initial_state()
    safe = encoding.apply_encoded_action(start, 12)
    exposed = encoding.apply_encoded_action(start, 1)
    assert goat.potential(safe) > goat.potential(exposed)
    assert tiger.potential(exposed) > tiger.potential(safe)
    for state in (start, safe, exposed):
        assert goat.potential(state) == -tiger.potential(state)
    terminal = replace(exposed, status="draw")
    for reward in (goat, tiger):
        total = reward.shaping(start, exposed) + reward.gamma * reward.shaping(exposed, terminal)
        assert total == pytest.approx(-reward.potential(start))


@pytest.mark.parametrize(("setup", "action", "reply", "expected"), [
    ([], 12, 26, 0.0088125),             # C3 stays safe through A1-B1.
    ([1, 30], 0, 128, 0.02170625),     # A1 is safe and closes a route.
    ([2], 26, 5, 0.1538875),            # The tiger creates a jump over C1.
    ([1], 31, 3, 0.04743125),             # The tiger gains mobility.
    ([2, 26], 3, 134, 0.10570625),     # D1 blocks the jump over C1.
    ([2, 26], 12, 134, -0.0146875),     # Same quiet reply after declining the rescue.
    ([2, 26], 12, 53, -0.1372),     # B1-D1 takes the unprotected C1 goat.
    ([16], 31, 12, 0.045575),         # Blocking A5 opens a second jump from B2.
    ([16], 133, 12, -0.1281625),      # From D2, the second jump lands on occupied B4.
    ([], 1, 27, -0.23435625),           # The B1 goat is captured.
])
def test_competitive_turn_rewards(setup, action, reply, expected):
    state = rules.create_initial_state()
    for opening_move in setup:
        state = encoding.apply_encoded_action(state, opening_move)
    placed = encoding.apply_encoded_action(state, action)
    answered = encoding.apply_encoded_action(placed, reply)
    reward = CompetitiveReward(state.current)
    assert reward.step_reward(state, placed, answered, action) == pytest.approx(expected)


def test_safe_herd_uses_all_distinct_threats_and_only_pays_for_growth():
    state = rules.create_initial_state()
    for action in [8, 31, 22, 176, 16, 52, 7]:
        state = encoding.apply_encoded_action(state, action)
    # Four goats, three exposed, one of those threatened from two directions.
    reward = CompetitiveReward("goat")
    without_herd = CompetitiveReward("goat", safe_goat_weight=0.0)
    assert reward.potential(state) - without_herd.potential(state) == pytest.approx(0.01)
    assert reward.shaping(state, state) - without_herd.shaping(state, state) == pytest.approx(-0.0001)


def test_safe_opening_credit_depends_on_actual_tiger_reply():
    start = rules.create_initial_state()
    placed = encoding.apply_encoded_action(start, 12)
    exposed = encoding.apply_encoded_action(placed, 31)  # B2 threatens C3.
    reward = CompetitiveReward("goat")
    without_herd = CompetitiveReward("goat", safe_goat_weight=0.0)
    assert reward.potential(placed) > without_herd.potential(placed)
    assert reward.step_reward(start, placed, exposed, 12) == without_herd.step_reward(start, placed, exposed, 12)


@pytest.mark.parametrize("agent_type", [AlphaZero, MuZero])
def test_search_restores_the_safe_herd_weight_from_checkpoint(agent_type, tmp_path):
    path = str(tmp_path / "network.pt")
    agent = agent_type(reward="competitive", hidden=8)
    agent.save(path, 0, {})
    safe = encoding.apply_encoded_action(rules.create_initial_state(), 12)
    assert agent_type.load(path)._phi(safe) == pytest.approx(-0.11875)
    data = torch.load(path)
    del data["meta"]["tactical_board"]
    torch.save(data, path)
    assert agent_type.load(path)._phi(safe) == pytest.approx(-0.085)
    del data["meta"]["placement_defense"]
    torch.save(data, path)
    assert agent_type.load(path)._phi(safe) == pytest.approx(-0.0425)
    del data["meta"]["safe_goat_weight"]
    torch.save(data, path)
    assert agent_type.load(path)._phi(safe) == pytest.approx(-0.0375)


@pytest.mark.parametrize("role", ["goat", "tiger"])
def test_training_cap_is_a_terminal_draw_for_both_roles(role):
    env = BaghChalEnv(agent_role=role, max_plies=2, reward_model=CompetitiveReward(role), adjudicate_draws=True)
    _, info = env.reset(seed=4)
    before = env.state
    _, reward, terminated, truncated, info = env.step(np.flatnonzero(info["action_mask"])[0])
    assert terminated and not truncated and info["status"] == "draw" and info["plies"] == 2
    assert reward == pytest.approx(-env.reward_model.potential(before))


def test_time_limit_bootstrap_returns_to_the_learner():
    env = BaghChalEnv(agent_role="tiger", max_plies=2)
    _, info = env.reset(seed=4)
    obs, _, terminated, truncated, _ = env.step(np.flatnonzero(info["action_mask"])[0])
    assert truncated and not terminated and obs[50] == 1


def test_third_visit_draws_and_terminal_outcome_takes_precedence():
    state = rules.create_initial_state()
    tracker = RepetitionTracker()
    assert [tracker.after_move(state, 600).status for _ in range(3)] == ["playing", "playing", "draw"]
    assert tracker.after_move(replace(state, status="goats-win", move_number=600), 600).status == "goats-win"


def _assert_returns_compose(game, targets):
    """Each mover's return is its edge reward minus the next mover's return: values are residuals,
    so the board score is added back, as the search does."""
    phi = np.array(game.phi + [0.0] * (len(targets["value"]) - len(game.phi)), dtype=np.float32)
    returns = targets["value"] + phi
    np.testing.assert_allclose(returns[:-1], targets["reward"] - returns[1:], atol=1e-7)


def test_muzero_edge_reward_targets_are_the_outcome_without_board_scores():
    game = GameRecord(obs=[np.zeros(54)] * 2, pi=[np.zeros(650)] * 2, legal=[np.ones(650)] * 2,
                      movers=["goat", "tiger"], actions=[12, 26], searched=[True, True],
                      phi=[0.05, 0.2], winner="goat", plies=2)
    targets = unroll_targets(game, 0, 3, shaped=True, dense_reward=True)
    np.testing.assert_allclose(targets["reward"], [0.0, -1.0, 0.0])
    _assert_returns_compose(game, targets)


def test_partial_rescue_is_not_a_defense_against_the_fifth_capture():
    start = rules.create_initial_state()
    for action in [8, 31, 22, 176, 16, 52]:
        start = encoding.apply_encoded_action(start, action)
    # Two goats can each be saved, but their jumps have different landings.
    defenses = [encoding.apply_encoded_action(start, a) for a in encoding.get_legal_action_ids(start)]
    assert max(placement_rescue_reward(start, s) for s in defenses) > 0
    critical = replace(start, goats_captured=4)
    assert all(placement_rescue_reward(critical, s) == 0 for s in defenses)


def test_muzero_and_alphazero_share_defense_returns_without_double_counting():
    game = GameRecord(obs=[np.zeros(54)] * 3, pi=[np.zeros(650)] * 3, legal=[np.ones(650)] * 3,
                      movers=["goat", "tiger", "goat"], actions=[3, 134, 12], searched=[True] * 3,
                      phi=[-0.025, -0.15, 0.1], winner=None, plies=3, placement_rewards=[0.024, 0.0, 0.0])
    assert game.z == pytest.approx([0.024, 0.0, 0.0])
    target = unroll_targets(game, 0, 3, shaped=True, dense_reward=True)
    np.testing.assert_allclose(target["reward"], [0.024, 0.0, 0.0])
    _assert_returns_compose(game, target)


def test_muzero_search_ranks_moves_by_the_exact_board_score_of_each_child():
    mz = MuZero(reward="competitive", hidden=8)
    with torch.no_grad():
        for head in (mz.net.reward_head, mz.net.value_head[-1]):
            head.weight.zero_()
            head.bias.zero_()
    state = rules.create_initial_state()
    ctx, _, _ = mz._model.root(state)
    for action in encoding.get_legal_action_ids(state)[:6]:
        child = encoding.apply_encoded_action(state, action)
        _, _, value, reward = mz._model.child(ctx, action, child)
        # With the learned residuals at zero, the parent sees each move as the child's board score.
        assert reward == 0.0 and value == pytest.approx(mz._phi(child))


def test_distinguishes_an_unanswerable_placement_threat_from_an_answerable_one():
    start = encoding.apply_encoded_action(rules.create_initial_state(), 16)  # Goat on B4.
    fork = encoding.apply_encoded_action(start, 31)    # A1–B2 covers the C3 block.
    loose = encoding.apply_encoded_action(start, 133)  # E1–D2 allows the C3 block.
    for state, can_block in ((fork, False), (loose, True)):
        replies = [rules.apply_move(state, m) for m in rules.all_legal_moves(state)]
        assert any(all(m.kind != "capture" for m in rules.all_legal_moves(s)) for s in replies) == can_block
    for side, difference in (("tiger", 0.08), ("goat", -0.08)):
        reward = CompetitiveReward(side)
        assert reward.potential(fork) - reward.potential(loose) == pytest.approx(difference)


def test_tiger_escape_preserves_the_last_mobile_tiger():
    state = state_from_masks(2104320, 31450047, 1, 0)
    exposed = encoding.apply_encoded_action(state, 281)
    secure = encoding.apply_encoded_action(state, 306)
    assert any(rules.apply_move(exposed, m).status == "goats-win" for m in rules.all_legal_moves(exposed))
    assert all(rules.apply_move(secure, m).status != "goats-win" for m in rules.all_legal_moves(secure))
    tiger = CompetitiveReward("tiger")
    assert tiger.potential(exposed) == pytest.approx(-0.90)
    assert tiger.potential(secure) > tiger.potential(exposed)


@pytest.mark.parametrize(("tigers", "goats", "side", "lost", "player"),
                         [(133188, 33420987, 0, 0, "goat"), (73745, 33457966, 1, 4, "tiger")])
def test_imminent_win_has_room_for_terminal_credit(tigers, goats, side, lost, player):
    state = state_from_masks(tigers, goats, side, lost)
    reward = CompetitiveReward(player)
    assert reward.potential(state) == pytest.approx(0.9)
    winning = next(s for m in rules.all_legal_moves(state)
                   if (s := rules.apply_move(state, m)).status == ("goats-win" if player == "goat" else "tigers-win"))
    assert reward.terminal(winning) + reward.shaping(state, winning) == pytest.approx(0.1)
