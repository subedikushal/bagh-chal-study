"""Encoding checks: shapes, key action ids, decode geometry, and masks."""

from __future__ import annotations

import numpy as np
import pytest

from training.baghchal import encoding, rules


def test_constants():
    assert encoding.OBSERVATION_DIM == 54
    assert encoding.ACTION_COUNT == 650
    assert encoding.OBSERVATION_SCHEMA == "baghchal-observation"
    assert encoding.ACTION_SCHEMA == "baghchal-action"


def test_encode_initial_state():
    obs = encoding.encode_state(rules.create_initial_state())
    assert obs.shape == (54,)
    assert obs.dtype == np.float32
    # Tigers at the four corners.
    for corner in (0, 4, 20, 24):
        assert obs[corner] == 1.0
    assert obs[25:50].sum() == 0
    assert obs[50] == 0.0  # goats to move
    assert obs[51] == 0.0  # placement phase
    assert obs[52] == 0.0
    assert obs[53] == 0.0


def test_encode_layout_after_capture():
    state = rules.create_initial_state()
    state = rules.apply_move(state, rules.Move(kind="place", from_=(0, 1), to=(0, 1)))
    state = rules.apply_move(state, rules.Move(kind="capture", from_=(0, 0), to=(0, 2), captured=(0, 1)))
    obs = encoding.encode_state(state)
    assert obs[2] == 1.0  # tiger now at (0,2)
    assert obs[0] == 0.0  # (0,0) vacated
    assert obs[25 + 1] == 0.0  # goat captured
    assert obs[50] == 0.0  # goats to move again
    assert obs[53] == 1.0 / 5  # one capture


def test_encode_action_ids():
    assert encoding.encode_action(rules.Move(kind="place", from_=(1, 1), to=(1, 1))) == 6
    # Tiger (0,0) -> (0,1): 25 + 0*25 + 1.
    assert encoding.encode_action(rules.Move(kind="move", from_=(0, 0), to=(0, 1))) == 26
    # Capture (0,1) -> (0,3) over (0,2).
    assert encoding.encode_action(rules.Move(kind="capture", from_=(0, 1), to=(0, 3), captured=(0, 2))) == 53
    # Diagonal move (0,0) -> (1,1).
    assert encoding.encode_action(rules.Move(kind="move", from_=(0, 0), to=(1, 1))) == 31
    # Diagonal capture (0,0) -> (2,2) over (1,1).
    assert encoding.encode_action(rules.Move(kind="capture", from_=(0, 0), to=(2, 2), captured=(1, 1))) == 37
    # Trap move (4,4) -> (3,4): 25 + 24*25 + 19.
    assert encoding.encode_action(rules.Move(kind="move", from_=(4, 4), to=(3, 4))) == 644


def test_decode_round_trip():
    state = rules.create_initial_state()
    for move in rules.all_legal_moves(state):
        action_id = encoding.encode_action(move)
        decoded = encoding.decode_action(action_id)
        assert decoded.kind == move.kind
        assert decoded.from_ == move.from_
        assert decoded.to == move.to
        assert decoded.captured == move.captured


def test_decode_geometry_cases():
    # One step straight: move.
    assert encoding.decode_action(26).kind == "move"
    # One step diagonal: move.
    assert encoding.decode_action(31).kind == "move"
    # Two aligned steps straight: capture with midpoint.
    m = encoding.decode_action(53)
    assert m.kind == "capture" and m.captured == (0, 2)
    # Two aligned steps diagonal: capture with midpoint.
    m = encoding.decode_action(37)
    assert m.kind == "capture" and m.captured == (1, 1)
    # Knight shape: illegal geometry.
    with pytest.raises(ValueError):
        encoding.decode_action(152)  # (1,0) -> (0,2)
    # Zero displacement: illegal geometry.
    with pytest.raises(ValueError):
        encoding.decode_action(25)
    # Out of range.
    with pytest.raises(ValueError):
        encoding.decode_action(-1)
    with pytest.raises(ValueError):
        encoding.decode_action(650)


def test_decode_does_not_enforce_parity():
    # (1,0) -> (3,2) decodes to a diagonal capture; the ENGINE rejects it
    # because (1,0) -> (2,1) is not a board edge (odd parity).
    m = encoding.decode_action(167)
    assert m.kind == "capture"
    assert m.from_ == (1, 0) and m.to == (3, 2) and m.captured == (2, 1)
    state = rules.create_initial_state()
    assert not rules.is_legal_move(state, m)


def test_legal_action_mask_initial():
    mask = encoding.get_legal_action_mask(rules.create_initial_state())
    assert mask.shape == (650,)
    # 21 legal placements: every cell except the four occupied corners.
    assert mask[:25].sum() == 21
    assert mask[0] == 0 and mask[4] == 0 and mask[20] == 0 and mask[24] == 0
    assert mask[25:].sum() == 0  # no moves/captures on the very first turn


def test_legal_action_ids_sorted_and_consistent():
    state = rules.create_initial_state()
    ids = encoding.get_legal_action_ids(state)
    assert ids == sorted(ids)
    mask = encoding.get_legal_action_mask(state)
    assert ids == [i for i in range(650) if mask[i] == 1]


def test_apply_encoded_action_rejects_illegal_without_mutating():
    state = rules.create_initial_state()
    snapshot = [row[:] for row in state.occupancy]
    with pytest.raises(ValueError):
        encoding.apply_encoded_action(state, 0)  # place on occupied corner
    assert state.occupancy == snapshot
    with pytest.raises(ValueError):
        encoding.decode_action(9999)


def test_finished_games_have_no_legal_actions():
    state = rules.create_initial_state()
    tiger_at = (0, 0)
    while state.status == "playing":
        state = rules.apply_move(state, rules.Move(kind="place", from_=(0, 1), to=(0, 1)))
        dest = (0, 2) if tiger_at == (0, 0) else (0, 0)
        state = rules.apply_move(
            state, rules.Move(kind="capture", from_=tiger_at, to=dest, captured=(0, 1))
        )
        tiger_at = dest
    assert state.status == "tigers-win"
    assert encoding.get_legal_action_ids(state) == []
    assert encoding.get_legal_action_mask(state).sum() == 0
