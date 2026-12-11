"""Board symmetries as index maps on cells, observations and actions."""

from __future__ import annotations

import numpy as np
import pytest

from training.baghchal import encoding, rules
from training.baghchal.symmetry import ACT_FWD, ACT_INV, CELL_PERMS, OBS_INV, transform_state


def random_states(count: int, seed: int) -> list[rules.GameState]:
    """Positions from random legal play, covering placement, movement and captures; deterministic in ``seed``."""
    rng = np.random.default_rng(seed)
    states: list[rules.GameState] = []
    while len(states) < count:
        state = rules.create_initial_state()
        while state.status == "playing" and len(states) < count:
            states.append(state)
            moves = rules.all_legal_moves(state)
            if not moves:
                break
            state = rules.apply_move(state, moves[int(rng.integers(len(moves)))])
    return states


def test_random_states_cover_placement_movement_and_captures():
    states = random_states(400, seed=0)
    assert [rules.position_signature(s) for s in states] == [rules.position_signature(s) for s in random_states(400, seed=0)]
    assert any(s.phase == "placement" for s in states)
    assert any(s.phase == "movement" for s in states)
    assert any(s.goats_captured > 0 for s in states)


def test_identity_is_first():
    assert (CELL_PERMS[0] == np.arange(25)).all() and (ACT_FWD[0] == np.arange(650)).all()


def test_shapes_and_dtypes():
    assert CELL_PERMS.shape == (8, 25) and CELL_PERMS.dtype == np.int64
    assert OBS_INV.shape == (8, 54) and ACT_INV.shape == (8, 650) and ACT_FWD.shape == (8, 650)
    assert all(sorted(p) == list(range(25)) for p in CELL_PERMS)
    assert len({tuple(p) for p in CELL_PERMS}) == 8


@pytest.mark.parametrize("k", range(8))
def test_forward_and_inverse_action_maps_agree(k):
    assert (ACT_INV[k][ACT_FWD[k]] == np.arange(650)).all()


@pytest.mark.parametrize("k", range(8))
def test_observation_and_legal_moves_follow_the_transform(k):
    for state in random_states(200, seed=k):
        moved = transform_state(state, k)
        assert np.array_equal(encoding.encode_state(moved), encoding.encode_state(state)[OBS_INV[k]])
        legal = encoding.get_legal_action_ids(state)
        assert sorted(encoding.get_legal_action_ids(moved)) == sorted(int(ACT_FWD[k][a]) for a in legal)
        mask = np.zeros(650, bool)
        mask[legal] = True
        assert np.array_equal(mask[ACT_INV[k]], np.isin(np.arange(650), encoding.get_legal_action_ids(moved)))


def test_transform_state_leaves_other_fields_and_input_unchanged():
    state = random_states(60, seed=3)[-1]
    before = (dict(state.pieces), [row[:] for row in state.occupancy])
    for k in range(8):
        moved = transform_state(state, k)
        assert (moved.current, moved.phase, moved.goats_placed_total, moved.goats_captured, moved.status, moved.move_number) == (
            state.current, state.phase, state.goats_placed_total, state.goats_captured, state.status, state.move_number)
        assert set(moved.pieces) == set(state.pieces)
        for pid, (player, r, c) in moved.pieces.items():
            assert player == state.pieces[pid][0] and moved.occupancy[r][c] == pid
    assert (dict(state.pieces), state.occupancy) == (before[0], before[1])


def test_every_symmetry_keeps_diagonal_links():
    for k in range(8):
        assert all(
            (r + c) % 2 == (lambda j: (j // 5 + j % 5) % 2)(int(CELL_PERMS[k][r * 5 + c]))
            for r in range(5) for c in range(5)
        )
