"""Exact move-quality metrics from the movement-phase tablebase."""

from __future__ import annotations

import os

import numpy as np
import pytest

from training.baghchal import encoding, rules
from training.evaluation.play import play_game
from training.evaluation.players import RandomPlayer

TB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "tablebase", "movement.tb")


def test_play_game_can_return_a_trace_without_changing_the_game():
    a = play_game(RandomPlayer(), RandomPlayer(), seed=4, max_plies=80)
    b = play_game(RandomPlayer(), RandomPlayer(), seed=4, max_plies=80, trace=True)
    assert a.trace is None and b.trace is not None
    assert (a.winner, a.end, a.plies, a.captures, a.opening) == (b.winner, b.end, b.plies, b.captures, b.opening)
    assert len(b.trace) == b.plies
    mover, before, action = b.trace[0]
    assert mover == "goat" and before.move_number == 0 and action in encoding.get_legal_action_ids(before)


@pytest.mark.skipif(not os.path.exists(TB_PATH), reason="tablebase not built")
class TestWithTable:
    @pytest.fixture(scope="class")
    def tb(self):
        from training.tablebase import Tablebase

        return Tablebase(TB_PATH)

    def test_perfect_player_never_blunders_and_random_does(self, tb):
        from training.evaluation import exact

        perfect = exact.ExactPlayer(tb)
        rs = [play_game(perfect, RandomPlayer(), seed=s, max_plies=200, trace=True) for s in range(40)]
        m_perfect = exact.analyze(rs, "goat", tb)      # exact player as goat
        rs2 = [play_game(RandomPlayer(), RandomPlayer(), seed=s, max_plies=200, trace=True) for s in range(40)]
        m_random = exact.analyze(rs2, "goat", tb)
        assert m_perfect["phase2_moves"] > 0 and m_random["phase2_moves"] > 0
        assert m_perfect["blunders"] == 0
        assert m_random["blunders"] > 0 and m_random["blunder_rate"] > 0.01

    def test_metrics_schema(self, tb):
        from training.evaluation import exact

        rs = [play_game(RandomPlayer(), RandomPlayer(), seed=s, max_plies=200, trace=True) for s in range(10)]
        m = exact.analyze(rs, "tiger", tb)
        assert {"phase2_moves", "blunders", "blunder_rate", "value_preserving_rate", "blunders_by_kind",
                "entry_positions", "entry_value_counts", "wins_faced", "wins_kept"} <= set(m)
        assert 0.0 <= m["value_preserving_rate"] <= 1.0


