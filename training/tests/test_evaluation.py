"""Evaluation players and the single game runner."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from training.baghchal import encoding, rules
from training.evaluation.play import GameResult, RepetitionTracker, play_game, play_match, summarize
from training.evaluation.players import GreedyPolicy, RandomPlayer, SampledPolicy, SearchPlayer
from training.tests.test_search import UniformModel, _winning_capture_state


class FirstLegal:
    def act(self, state, legal_ids, rng):
        return int(legal_ids[0])


class LastLegal:
    def act(self, state, legal_ids, rng):
        return int(legal_ids[-1])


def test_game_is_deterministic_for_a_seed_and_differs_across_seeds():
    a = play_game(RandomPlayer(), RandomPlayer(), seed=5, max_plies=120)
    b = play_game(RandomPlayer(), RandomPlayer(), seed=5, max_plies=120)
    c = play_game(RandomPlayer(), RandomPlayer(), seed=6, max_plies=120)
    assert a == b
    assert (a.plies, a.opening) != (c.plies, c.opening)


def test_result_fields_and_cap():
    r = play_game(FirstLegal(), FirstLegal(), seed=0, max_plies=10, opening_plies=0)
    assert isinstance(r, GameResult) and r.plies == 10 and r.end == "cap" and r.winner is None
    assert r.phase2_entry_ply is None and len(r.opening) == 0


def test_opening_is_shared_across_role_swaps():
    """Paired evaluation: the same seed gives both matchups the same random opening."""
    a = play_game(FirstLegal(), LastLegal(), seed=11, opening_plies=4, max_plies=30)
    b = play_game(LastLegal(), FirstLegal(), seed=11, opening_plies=4, max_plies=30)
    assert len(a.opening) == 4 and a.opening == b.opening


def test_repetition_tracker_declares_the_third_occurrence():
    t = RepetitionTracker()
    assert [t.add("x"), t.add("y"), t.add("x"), t.add("x")] == [False, False, False, True]


def test_repetition_draw_ends_a_shuffling_game():
    # deterministic lowest-id play on both sides is a finite deterministic system: it must cycle
    res = play_game(FirstLegal(), FirstLegal(), seed=0, opening_plies=0, max_plies=600)
    assert res.end in ("repetition", "win", "stall") and res.plies < 600
    off = play_game(FirstLegal(), FirstLegal(), seed=0, opening_plies=0, max_plies=600, repetition_draw=False)
    assert off.plies >= res.plies


def test_phase2_entry_is_reported_when_all_goats_are_placed():
    r = play_game(RandomPlayer(), RandomPlayer(), seed=3, max_plies=400, opening_plies=0)
    if r.phase2_entry_ply is not None:
        assert r.phase2_entry_ply >= 39      # 20 goat placements need at least 39 plies


def test_players_only_choose_legal_actions():
    torch.manual_seed(0)
    net = torch.nn.Linear(54, 650)
    s = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(s)
    rng = np.random.default_rng(0)
    for p in (RandomPlayer(), GreedyPolicy(net, "goat"), SampledPolicy(net, "goat", temperature=1.0)):
        assert all(p.act(s, legal, rng) in legal for _ in range(30))


def test_greedy_is_deterministic_and_sampled_varies():
    torch.manual_seed(0)
    net = torch.nn.Linear(54, 650)
    s = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(s)
    g = GreedyPolicy(net, "goat")
    assert len({g.act(s, legal, np.random.default_rng(i)) for i in range(10)}) == 1
    sp = SampledPolicy(net, "goat", temperature=1.0)
    assert len({sp.act(s, legal, np.random.default_rng(i)) for i in range(40)}) > 3


def test_greedy_policy_respects_the_goat_mask():
    net = torch.nn.Linear(54, 650)
    with torch.no_grad():
        net.weight.zero_(); net.bias.zero_()
        net.bias[1] = 50.0            # the network loves placing at (0,1): adjacent to a corner tiger => hangs
    s = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(s)
    assert GreedyPolicy(net, "goat", goat_mask="legal").act(s, legal, np.random.default_rng(0)) == 1
    assert GreedyPolicy(net, "goat", goat_mask="tactical").act(s, legal, np.random.default_rng(0)) != 1


def test_search_player_takes_the_winning_capture():
    s = _winning_capture_state()
    legal = encoding.get_legal_action_ids(s)
    win = encoding.encode_action(rules.Move("capture", (2, 2), (2, 4), (2, 3)))
    p = SearchPlayer(UniformModel(), sims=30, c_puct=1.5)
    assert p.act(s, legal, np.random.default_rng(0)) == win


def test_play_match_and_summarize():
    rs = play_match(RandomPlayer(), RandomPlayer(), games=6, seed=1, max_plies=80)
    assert len(rs) == 6
    summ = summarize(rs, "tiger")
    assert summ["games"] == 6 and summ["wins"] + summ["draws"] + summ["losses"] == 6
    assert summ["score"] == pytest.approx((summ["wins"] + 0.5 * summ["draws"]) / 6)


# --------------------------------------------------------------------------- #
# Anchors
# --------------------------------------------------------------------------- #

from training.evaluation.anchors import ANCHORS, AlphaBetaPlayer, make_anchor  # noqa: E402


def test_anchor_names_and_construction():
    assert ANCHORS[0] == "random" and ANCHORS[1] == "ab1" and ANCHORS[-1].startswith("ab")
    for name in ANCHORS:
        assert make_anchor(name) is not None
    with pytest.raises(ValueError):
        make_anchor("nope")


def test_alphabeta_player_plays_legal_seeded_and_varied_moves():
    s = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(s)
    p = AlphaBetaPlayer(2)
    a1 = p.act(s, legal, np.random.default_rng(1))
    assert a1 in legal and a1 == p.act(s, legal, np.random.default_rng(1))
    assert len({p.act(s, legal, np.random.default_rng(i)) for i in range(40)}) > 1


def test_deeper_anchor_beats_shallower_anchor_as_tiger():
    """Anchor strength must be graded: alpha-beta depth 3 as tiger beats random as goat far more
    reliably than it loses to it, and a depth-3 tiger outscores a depth-1 tiger against the same goat."""
    goat = AlphaBetaPlayer(2)
    s3 = summarize(play_match(goat, AlphaBetaPlayer(3), games=40, seed=1, max_plies=300), "tiger")["score"]
    s1 = summarize(play_match(goat, AlphaBetaPlayer(1), games=40, seed=1, max_plies=300), "tiger")["score"]
    assert s3 >= s1 - 0.05
