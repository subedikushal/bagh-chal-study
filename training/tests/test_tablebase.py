"""Exact movement-phase tablebase (skipped until runs/tablebase/movement.tb exists)."""

from __future__ import annotations

import os
import random

import pytest

from training.baghchal import encoding, rules

TB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "tablebase", "movement.tb")
pytestmark = pytest.mark.skipif(not os.path.exists(TB_PATH), reason="tablebase not built")


@pytest.fixture(scope="module")
def tb():
    from training.tablebase import Tablebase

    return Tablebase(TB_PATH)


def _movement_positions(n, seed):
    """Random-play positions in the movement phase (goats all placed)."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        s = rules.create_initial_state()
        while s.status == "playing":
            ms = rules.all_legal_moves(s)
            if not ms:
                break
            if s.phase == "movement" and s.goats_captured <= 4:
                out.append(s)
            s = rules.apply_move(s, rng.choice(ms))
    return out[:n]


def test_values_are_defined_only_in_the_movement_phase(tb):
    assert tb.value(rules.create_initial_state()) is None


def test_table_is_consistent_with_the_python_engine(tb):
    """Every win has a move to a loss one ply shorter; every loss has only winning replies with a
    longest one ply shorter; a draw has no winning move and at least one non-losing reply. This uses
    the Python rules engine, independent of the C++ move generator that built the table."""
    checked = 0
    for s in _movement_positions(1500, 1):
        v = tb.value(s)
        if v is None:
            continue
        kids = []
        for a in encoding.get_legal_action_ids(s):
            c = encoding.apply_encoded_action(s, a)
            if c.status == "playing":
                cv = tb.value(c)
                kids.append(("draw", 0) if cv is None else (cv.result, cv.dtm))
            elif (c.status == "tigers-win" and s.current == "tiger") or (c.status == "goats-win" and s.current == "goat"):
                kids.append(("loss", 0))          # terminal loss for the opponent
            elif c.status in ("tigers-win", "goats-win"):
                kids.append(("win", 0))           # the mover walked into a lost terminal
            else:
                kids.append(("draw", 0))
        results = [k[0] for k in kids]
        if v.result == "win":
            assert any(k == ("loss", v.dtm - 1) for k in kids)
            assert not any(k[0] == "loss" and k[1] < v.dtm - 1 for k in kids)     # shortest win
        elif v.result == "loss":
            assert kids and all(r == "win" for r in results)
            assert max(k[1] for k in kids) == v.dtm - 1                            # longest resistance
        else:
            assert "loss" not in results
            assert not kids or any(r != "win" for r in results)
        checked += 1
    assert checked > 1000


def test_known_structure_of_the_solution(tb):
    from training.tablebase import LayerCounts

    counts = LayerCounts.load(os.path.join(os.path.dirname(TB_PATH), "layers.json"))
    assert counts.total() == 704092428
    # with all 20 goats still on the board the goats win almost everything (one empty point)
    assert counts.share(0, "goat", "win") > 0.85
    assert counts.share(4, "tiger", "win") > 0.9
