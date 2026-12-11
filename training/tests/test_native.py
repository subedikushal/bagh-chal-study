"""Differential tests: the C++ engine must agree with the Python rules engine."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest

from training import native
from training.baghchal import encoding, rules
from training.tests.test_search import make_state


# ``BAGH_DIFF_POSITIONS=240000`` runs the two differential tests below on that many positions each (the larger run that backs the documented differential-test size); the default keeps the suite fast.
DIFF_POSITIONS = int(os.environ.get("BAGH_DIFF_POSITIONS", "0"))


def _positions(n: int, seed: int) -> list:
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        s = rules.create_initial_state()
        for _ in range(rng.randint(0, 160)):
            ms = rules.all_legal_moves(s)
            if not ms or s.status != "playing":
                break
            out.append(s)
            s = rules.apply_move(s, rng.choice(ms))
        else:
            out.append(s)
    return out[:n]


def test_legal_actions_match_python_engine():
    for s in _positions(DIFF_POSITIONS or 4000, 1):
        assert native.legal_actions(s) == encoding.get_legal_action_ids(s)


def test_apply_and_status_match_python_engine():
    checked = 0
    for s in _positions(DIFF_POSITIONS or 600, 2):
        for a in encoding.get_legal_action_ids(s)[:6]:
            py = encoding.apply_encoded_action(s, a)
            occ, side, placed, captured, status = native.apply(s, a)
            assert status == {"playing": 0, "tigers-win": 1, "goats-win": 2, "draw": 3}[py.status], (a, py.status)
            assert captured == py.goats_captured and placed == py.goats_placed_total
            assert side == (1 if py.current == "tiger" else 0)
            expect = [0] * 25
            for r in range(5):
                for c in range(5):
                    pid = py.occupancy[r][c]
                    if pid is not None:
                        expect[r * 5 + c] = 1 if py.pieces[pid][0] == "tiger" else 2
            assert list(occ) == expect
            checked += 1
    assert checked > 2000


def test_alphabeta_takes_an_available_win_and_a_capture():
    s = make_state([(2, 2), (0, 0), (0, 4), (4, 0)], [(2, 3), (1, 1), (3, 3)], captured=4)
    # two captures win the game from here ((2,3) landing (2,4), and (3,3) landing (4,4))
    for depth in (1, 2, 3):
        a = native.alphabeta_action(s, depth, seed=0)
        assert encoding.apply_encoded_action(s, a).status == "tigers-win"
    s2 = make_state([(2, 2), (0, 0), (0, 4), (4, 0)], [(2, 3), (1, 1), (3, 3)], captured=1)
    a = native.alphabeta_action(s2, 1, seed=0)
    assert encoding.decode_action(a).kind == "capture"


def test_goat_alphabeta_mostly_avoids_hanging_a_goat():
    """A depth-2 heuristic search is not perfect (a shallow line that creates many threats can
    outscore a clean move), but it must play tactically far better than chance."""
    from training.baghchal import safe_mask

    cases = safe = 0
    chance = 0.0
    for s in _positions(500, 3):
        if s.current != "goat" or s.status != "playing":
            continue
        legal = encoding.get_legal_action_mask(s)
        tactical = safe_mask.tactical_goat_mask(s, legal)
        if (tactical == legal).all():
            continue          # no clean move exists, or all moves are clean
        cases += 1
        safe += int(tactical[native.alphabeta_action(s, 2, seed=0)] == 1)
        chance += tactical.sum() / legal.sum()
    assert cases > 20
    assert safe / cases > 0.9 and safe / cases > chance / cases + 0.3


def test_alphabeta_is_deterministic_per_seed_and_returns_legal_actions():
    for s in _positions(60, 4):
        if s.status != "playing":
            continue
        legal = encoding.get_legal_action_ids(s)
        if not legal:
            continue
        a = native.alphabeta_action(s, 3, seed=7)
        assert a in legal and a == native.alphabeta_action(s, 3, seed=7)


def test_alphabeta_ties_are_broken_by_the_seed():
    s = rules.create_initial_state()
    picks = {native.alphabeta_action(s, 1, seed=i) for i in range(40)}
    assert len(picks) > 1
