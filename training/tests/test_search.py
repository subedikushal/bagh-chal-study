"""Lazy-expansion two-player MCTS core shared by AlphaZero and MuZero."""

from __future__ import annotations

import numpy as np
import pytest

from training.algorithms import search
from training.baghchal import encoding, rules


def make_state(tigers, goats, current="tiger", captured=0, placed=20):
    occ = [[None] * 5 for _ in range(5)]
    pieces = {}
    for i, (r, c) in enumerate(tigers):
        pieces[f"tiger-{i}"] = ("tiger", r, c)
        occ[r][c] = f"tiger-{i}"
    for i, (r, c) in enumerate(goats):
        pieces[f"goat-{i}"] = ("goat", r, c)
        occ[r][c] = f"goat-{i}"
    return rules.GameState(
        occupancy=occ, pieces=pieces, current=current,
        phase="movement" if placed >= 20 else "placement",
        goats_placed_total=placed, goats_captured=captured, status="playing",
    )


class UniformModel:
    """Uniform priors, value 0, reward 0 for every non-terminal state."""

    def __init__(self):
        self.calls = 0

    def root(self, state):
        self.calls += 1
        return None, np.zeros(encoding.ACTION_COUNT), 0.0

    def child(self, parent_ctx, action, child_state):
        self.calls += 1
        return None, np.zeros(encoding.ACTION_COUNT), 0.0, 0.0


class ScriptedModel(UniformModel):
    """Child value/reward chosen per action id (value is from the *child's* mover perspective)."""

    def __init__(self, values=None, rewards=None):
        super().__init__()
        self.values, self.rewards = values or {}, rewards or {}

    def child(self, parent_ctx, action, child_state):
        return None, np.zeros(encoding.ACTION_COUNT), self.values.get(action, 0.0), self.rewards.get(action, 0.0)


def _winning_capture_state():
    # tiger (2,2) can capture the goat on (2,3) landing on (2,4): that is the 5th capture
    return make_state([(2, 2), (0, 0), (0, 4), (4, 0)], [(2, 3), (1, 1), (3, 3)], captured=4)


def test_terminal_win_is_found_with_an_uninformative_model():
    s = _winning_capture_state()
    win = encoding.encode_action(rules.Move("capture", (2, 2), (2, 4), (2, 3)))
    visits, root_v = search.run_mcts(s, UniformModel(), num_sims=40, c_puct=1.5, rng=np.random.default_rng(0))
    assert visits.sum() == 40
    assert int(np.argmax(visits)) == win
    assert root_v > 0.5           # mover is about to win


def test_child_value_is_from_the_opponents_perspective():
    """A child that is +1 for the side to move *there* is bad for the parent ."""
    s = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(s)
    good, bad = legal[0], legal[1]
    model = ScriptedModel(values={good: -1.0, bad: +1.0})
    visits, _ = search.run_mcts(s, model, num_sims=60, c_puct=1.5, rng=np.random.default_rng(0))
    assert visits[good] > visits[bad]


def test_edge_reward_is_credited_to_the_mover():
    s = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(s)
    a, b = legal[2], legal[3]
    model = ScriptedModel(rewards={a: 1.0})
    visits, _ = search.run_mcts(s, model, num_sims=60, c_puct=1.5, rng=np.random.default_rng(0))
    assert visits[a] > visits[b]


def test_visits_only_on_legal_actions_and_sum_to_sims():
    s = rules.create_initial_state()
    visits, _ = search.run_mcts(s, UniformModel(), num_sims=30, c_puct=1.5, rng=np.random.default_rng(1))
    legal = set(encoding.get_legal_action_ids(s))
    assert visits.sum() == 30 and set(np.flatnonzero(visits)) <= legal


def test_lazy_expansion_creates_at_most_one_state_per_simulation(monkeypatch):
    calls = {"apply": 0}
    real = encoding.apply_encoded_action

    def counting(state, a):
        calls["apply"] += 1
        return real(state, a)

    monkeypatch.setattr(encoding, "apply_encoded_action", counting)
    search.run_mcts(rules.create_initial_state(), UniformModel(), num_sims=25, c_puct=1.5, rng=np.random.default_rng(0))
    assert calls["apply"] <= 25          # lazy expansion: children are not all built


def test_dirichlet_noise_changes_root_exploration_but_stays_seeded():
    s = rules.create_initial_state()
    a = search.run_mcts(s, UniformModel(), 40, 1.5, np.random.default_rng(0), dirichlet=(0.3, 0.25))[0]
    b = search.run_mcts(s, UniformModel(), 40, 1.5, np.random.default_rng(0), dirichlet=(0.3, 0.25))[0]
    c = search.run_mcts(s, UniformModel(), 40, 1.5, np.random.default_rng(1), dirichlet=(0.3, 0.25))[0]
    assert (a == b).all() and not (a == c).all()


def test_select_action_temperature():
    counts = np.zeros(650)
    counts[[3, 7]] = [30, 10]
    rng = np.random.default_rng(0)
    assert all(search.select_action(counts, 0.0, rng) == 3 for _ in range(20))
    picks = [search.select_action(counts, 1.0, rng) for _ in range(2000)]
    assert set(picks) == {3, 7} and 0.70 < picks.count(3) / len(picks) < 0.80


def test_terminal_value_convention():
    s = _winning_capture_state()
    win = encoding.apply_encoded_action(s, encoding.encode_action(rules.Move("capture", (2, 2), (2, 4), (2, 3))))
    assert win.status == "tigers-win" and win.current == "goat"
    assert search.terminal_value(win) == -1.0       # side to move (the loser) sees -1
    assert search.terminal_value(s) == 0.0


def test_terminal_value_when_the_side_to_move_is_the_winner():
    """A tiger that moves into a position where all tigers are trapped hands the goats a win
    with the goat to move: the side to move is then the *winner* (+1), not the loser."""
    s = rules.create_initial_state()
    self_trap = rules.GameState(
        occupancy=s.occupancy, pieces=s.pieces, current="goat", phase="movement",
        goats_placed_total=20, goats_captured=0, status="goats-win",
    )
    assert search.terminal_value(self_trap) == 1.0
    tiger_trapped_by_goat = rules.GameState(
        occupancy=s.occupancy, pieces=s.pieces, current="tiger", phase="movement",
        goats_placed_total=20, goats_captured=0, status="goats-win",
    )
    assert search.terminal_value(tiger_trapped_by_goat) == -1.0
    assert search.terminal_value(replace_status(self_trap, "draw")) == 0.0


def replace_status(state, status):
    from dataclasses import replace

    return replace(state, status=status)



def _mover_won(state):
    return state.status == {"goat": "tigers-win", "tiger": "goats-win"}[state.current]


def _positions_with_wins(games=24, seed=0):
    """Positions from games between a random tiger and goats that mostly minimise tiger mobility,
    so both fifth captures and tiger traps occur."""
    rng = np.random.default_rng(seed)
    out = []
    for g in range(games):
        state = rules.create_initial_state()
        greedy = g % 2 == 0
        while state.status == "playing" and state.move_number < 200:
            out.append(state)
            legal = encoding.get_legal_action_ids(state)
            children = {a: encoding.apply_encoded_action(state, a) for a in legal}
            if state.current == "goat" and greedy and rng.random() < 0.8:
                def tiger_moves(child):
                    if child.status != "playing":
                        return -1 if child.status == "goats-win" else 99
                    return len(rules.all_legal_moves(child))
                action = min(legal, key=lambda a: (tiger_moves(children[a]), rng.random()))
            else:
                action = legal[int(rng.integers(len(legal)))]
            state = children[action]
    return out


def test_winning_actions_are_exactly_the_moves_that_win_under_the_rules():
    found = {"goat": 0, "tiger": 0}
    for state in _positions_with_wins():
        legal = encoding.get_legal_action_ids(state)
        expected = {a for a in legal if _mover_won(encoding.apply_encoded_action(state, a))}
        assert set(search.winning_actions(state, legal)) == expected
        found[state.current] += bool(expected)
    assert found["goat"] > 0 and found["tiger"] > 0      # both kinds of win are exercised


def test_an_immediate_win_takes_every_simulation_even_when_the_model_overrates_other_moves():
    s = _winning_capture_state()
    win = encoding.encode_action(rules.Move("capture", (2, 2), (2, 4), (2, 3)))
    # The goat would be at -1.5 after every other move: +1.5 for the tiger, above any real outcome.
    model = ScriptedModel(values={a: -1.5 for a in encoding.get_legal_action_ids(s) if a != win})
    for dirichlet in (None, (0.3, 0.25)):
        visits, root_v = search.run_mcts(s, model, num_sims=40, c_puct=1.5, rng=np.random.default_rng(0),
                                         dirichlet=dirichlet)
        assert visits[win] == 40 and root_v == 1.0


def test_a_move_that_allows_an_immediate_win_is_valued_as_lost():
    # Four goats are gone and the tiger on E5 threatens to jump D5 onto C5; only two goat moves block it.
    s = make_state([(0, 0), (0, 4), (4, 0), (4, 4)],
                   [(0, 1), (0, 2), (1, 0), (2, 0), (2, 2), (3, 3), (4, 3), (3, 4), (2, 4), (1, 3)],
                   current="goat", captured=4)
    legal = encoding.get_legal_action_ids(s)
    blocks = {a for a in legal if not search.winning_actions(c := encoding.apply_encoded_action(s, a),
                                                             encoding.get_legal_action_ids(c))}
    assert len(blocks) == 2
    # The model believes every losing move is excellent for the goat (-1.5 for the tiger to move).
    model = ScriptedModel(values={a: -1.5 for a in legal if a not in blocks})
    visits, _ = search.run_mcts(s, model, num_sims=60, c_puct=1.5, rng=np.random.default_rng(0))
    assert int(np.argmax(visits)) in blocks
    assert max(visits[a] for a in legal if a not in blocks) <= 1


def test_search_tree_matches_run_mcts():
    s = rules.create_initial_state()
    root = search.search_tree(s, UniformModel(), 30, 1.5, np.random.default_rng(3))
    visits, value = search.run_mcts(s, UniformModel(), 30, 1.5, np.random.default_rng(3))
    assert {a: c.visits for a, c in root.children.items() if c.visits} == {int(a): visits[a] for a in np.flatnonzero(visits)}
    assert value == root.value_sum / root.visits
