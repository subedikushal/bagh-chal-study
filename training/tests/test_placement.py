"""Exact placement search over the movement-phase table (skipped until runs/tablebase/movement.tb exists)."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest

from training import placement
from training.baghchal import rules
from training.tablebase import Tablebase

TB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "tablebase", "movement.tb")
pytestmark = pytest.mark.skipif(not os.path.exists(TB_PATH), reason="tablebase not built")

_SIDE = {"goat": 0, "tiger": 1}


@pytest.fixture(scope="module")
def tb():
    return Tablebase(TB_PATH)


def _random_states(n, seed, keep):
    """``n`` distinct positions met in random play for which ``keep(state)`` holds."""
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        s = rules.create_initial_state()
        while s.status == "playing":
            ms = rules.all_legal_moves(s)
            if not ms:
                break
            if keep(s):
                key = (rules.position_signature(s), s.goats_placed_total, s.goats_captured)
                if key not in seen:
                    seen.add(key)
                    out.append(s)
            s = rules.apply_move(s, rng.choice(ms))
    return out[:n]


def late_placement_states(n, seed, current="goat"):
    return _random_states(n, seed, lambda s: s.phase == "placement" and s.current == current and s.goats_placed_total in (18, 19))


def movement_states(n, seed):
    return _random_states(n, seed, lambda s: s.phase == "movement" and s.goats_captured <= 4)


def brute_force(state, tb):
    """The mover's exact result by minimax over the rules engine; movement-phase leaves come from the table."""
    if state.status == "goats-win":
        return 1 if state.current == "goat" else -1
    if state.status == "tigers-win":
        return 1 if state.current == "tiger" else -1
    if state.status == "draw":
        return 0
    if state.phase == "movement":
        v = tb.value(state)
        assert v is not None
        return {"win": 1, "draw": 0, "loss": -1}[v.result]
    return max(-brute_force(rules.apply_move(state, m), tb) for m in rules.all_legal_moves(state))


def _args(state):
    t, g = placement.masks(state)
    return t, g, _SIDE[state.current], state.goats_placed_total, state.goats_captured


def test_missing_table_is_reported_by_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.tb"):
        placement.open_table(str(tmp_path / "nope.tb"))


def test_open_table_is_idempotent():
    placement.open_table()
    placement.open_table()
    placement.open_table(placement.DEFAULT_TABLE)


def test_a_relative_table_path_is_taken_from_the_working_directory(monkeypatch, tmp_path):
    """The code also runs from the campaign's snapshot, so a relative path must not depend on where the code lives."""
    (tmp_path / "runs/tablebase").mkdir(parents=True)
    (tmp_path / "runs/tablebase/movement.tb").symlink_to(os.path.abspath(TB_PATH))
    monkeypatch.chdir(tmp_path)
    try:
        placement.open_table()
        assert placement._opened == os.path.join(os.getcwd(), placement.DEFAULT_TABLE)
        with pytest.raises(FileNotFoundError, match="elsewhere.tb"):
            placement.open_table("elsewhere.tb")
    finally:
        monkeypatch.undo()
        placement.open_table(os.path.abspath(TB_PATH))


def test_masks_put_each_piece_on_its_bit():
    t, g = placement.masks(rules.create_initial_state())
    assert t == sum(1 << (r * 5 + c) for r, c in rules.TIGER_STARTS) and g == 0


def test_placement_search_matches_minimax_over_the_table(tb):
    for state in late_placement_states(60, seed=3):
        t, g, side, placed, captured = _args(state)
        assert placement.placement_value(t, g, side, placed, captured) == brute_force(state, tb)


def test_placement_search_for_the_tiger_to_move(tb):
    for state in late_placement_states(40, seed=5, current="tiger"):
        assert placement.placement_value(*_args(state)) == brute_force(state, tb)


def test_placement_search_is_repeatable_with_a_warm_transposition_table(tb):
    for state in late_placement_states(10, seed=6):
        first = placement.placement_value(*_args(state))
        assert placement.placement_value(*_args(state)) == first


def _result_from_raw(raw):
    return "draw" if raw == 0 else ("loss" if raw & 1 else "win")


def test_movement_raw_agrees_with_the_tablebase(tb):
    for state in movement_states(300, seed=4):
        t, g = placement.masks(state)
        raw = placement.movement_raw(t, g, _SIDE[state.current])
        assert raw >= 0
        assert _result_from_raw(raw) == tb.value(state).result
        assert raw >> 1 == tb.value(state).dtm


def test_movement_raw_is_negative_outside_the_table():
    t, g = placement.masks(rules.create_initial_state())      # no goats on the board
    assert placement.movement_raw(t, g, 0) == -1


def test_tiger_children_are_the_tiger_moves(tb):
    for state in late_placement_states(25, seed=8, current="tiger"):
        t, g, side, placed, captured = _args(state)
        kids = placement.tiger_children(t, g, captured)
        moves = rules.all_legal_moves(state)
        assert len(kids["t"]) == len(moves)
        expected = set()
        for m in moves:
            nxt = rules.apply_move(state, m)
            nt, ng = placement.masks(nxt)
            final = int(nxt.status != "playing")
            value = {"goats-win": 1, "tigers-win": -1}.get(nxt.status, 0)
            expected.add((nt, ng, nxt.goats_captured, final, value))
        got = {(int(a), int(b), int(c), int(f), int(v)) for a, b, c, f, v in zip(kids["t"], kids["g"], kids["c"], kids["final"], kids["value"])}
        assert got == expected


def test_expand_lists_every_placement_and_reply(tb):
    for state in late_placement_states(25, seed=9):
        t, g, side, placed, captured = _args(state)
        out = placement.expand(t, g, placed, captured)
        n_empty = 25 - bin(t | g).count("1")
        assert set(out) == {"t", "g", "c", "final", "value", "parent"}
        assert set(out["parent"].tolist()) == set(range(n_empty))
        # the goats' value of each placement is the minimum over the tiger replies; the best placement is the position's value
        best = -2
        for i in range(n_empty):
            sel = out["parent"] == i
            vals = []
            for fin, val, ot, og, oc in zip(out["final"][sel], out["value"][sel], out["t"][sel], out["g"][sel], out["c"][sel]):
                vals.append(int(val) if fin else placement.placement_value(int(ot), int(og), 0, placed + 1, int(oc)))
            best = max(best, min(vals))
        assert best == brute_force(state, tb)


def test_reply_mean_is_the_mean_result_over_the_movers_moves(tb):
    for current in ("goat", "tiger"):
        for state in late_placement_states(15, seed=10, current=current):
            moves = rules.all_legal_moves(state)
            expected = sum(-brute_force(rules.apply_move(state, m), tb) for m in moves) / len(moves)
            assert placement.reply_mean(*_args(state)) == pytest.approx(expected)


def test_reply_mean_in_the_movement_phase(tb):
    for state in movement_states(40, seed=11):
        moves = rules.all_legal_moves(state)
        if not moves:
            continue
        expected = sum(-brute_force(rules.apply_move(state, m), tb) for m in moves) / len(moves)
        assert placement.reply_mean(*_args(state)) == pytest.approx(expected)
