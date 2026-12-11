"""Rule-engine checks (the fixture suite covers cross-language parity; these
cover engine invariants directly)."""

from __future__ import annotations

import pytest

from training.baghchal import rules


def test_board_has_56_edges():
    edges = set()
    for pos, neighbors in rules.ADJACENCY.items():
        for n in neighbors:
            edges.add(tuple(sorted((pos, n))))
    assert len(edges) == 56


def test_corners_have_three_neighbors():
    for corner in rules.TIGER_STARTS:
        assert len(rules.ADJACENCY[corner]) == 3


def test_diagonal_parity_rule():
    # Even-parity origin: diagonal edge exists (symmetric).
    assert rules.is_adjacent((0, 0), (1, 1))
    assert rules.is_adjacent((1, 1), (0, 0))
    assert rules.is_adjacent((2, 2), (3, 3))
    # Odd-parity origin: no diagonal edge.
    assert not rules.is_adjacent((0, 1), (1, 2))
    assert not rules.is_adjacent((1, 0), (2, 1))
    # Straight adjacency is always available.
    assert rules.is_adjacent((0, 1), (0, 2))
    assert rules.is_adjacent((1, 0), (2, 0))


def test_initial_state():
    state = rules.create_initial_state()
    assert state.current == "goat"
    assert state.phase == "placement"
    assert state.status == "playing"
    assert len(state.pieces) == 4
    assert rules.goats_in_reserve(state) == 20


def test_capture_and_win_condition():
    state = rules.create_initial_state()
    # Place a goat in the jump path of tiger (0,0).
    state = rules.apply_move(state, rules.Move(kind="place", from_=(0, 1), to=(0, 1)))
    capture = rules.Move(kind="capture", from_=(0, 0), to=(0, 2), captured=(0, 1))
    assert rules.is_legal_move(state, capture)
    state = rules.apply_move(state, capture)
    assert state.goats_captured == 1
    assert (0, 1) not in [(p[1], p[2]) for p in state.pieces.values() if p[0] == "goat"]
    # Captured goats return to the reserve: 20 placed-so-far 1, captured 1.
    assert rules.goats_in_reserve(state) == 20


def test_tigers_win_on_fifth_capture():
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
    assert state.goats_captured == 5


def test_goats_win_when_all_tigers_trapped():
    # Reuse the fixture's all-trapped configuration via the fixture record.
    import json
    import os

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, "fixtures", "states.json")) as f:
        states = {e["name"]: e for e in json.load(f)}
    record = states["all-trapped"]["state"]
    occupancy = [[None] * 5 for _ in range(5)]
    pieces = {}
    for p in record["pieces"]:
        pieces[p["id"]] = (p["player"], p["row"], p["col"])
        occupancy[p["row"]][p["col"]] = p["id"]
    state = rules.GameState(
        occupancy=occupancy,
        pieces=pieces,
        current=record["current"],
        phase=record["phase"],
        goats_placed_total=record["goatsPlacedTotal"],
        goats_captured=record["goatsCaptured"],
        status="playing",
    )
    assert rules.all_tigers_trapped(state)
    # The winning goat step: (4,4) -> (3,4).
    move = rules.Move(kind="move", from_=(4, 4), to=(3, 4))
    assert rules.is_legal_move(state, move)
    assert rules.apply_move(state, move).status == "goats-win"


def test_illegal_moves_raise():
    state = rules.create_initial_state()
    with pytest.raises(ValueError):
        rules.apply_move(state, rules.Move(kind="place", from_=(0, 0), to=(0, 0)))  # occupied
    with pytest.raises(ValueError):
        rules.apply_move(state, rules.Move(kind="move", from_=(0, 0), to=(0, 1)))  # tiger turn? no: goat turn
    # Placed goats cannot move during the placement phase.
    state = rules.apply_move(state, rules.Move(kind="place", from_=(1, 1), to=(1, 1)))
    state = rules.apply_move(
        state, rules.Move(kind="move", from_=(0, 0), to=(0, 1))
    )  # tiger moves
    with pytest.raises(ValueError):
        rules.apply_move(state, rules.Move(kind="move", from_=(1, 1), to=(1, 2)))


def test_apply_move_does_not_mutate_input():
    state = rules.create_initial_state()
    before = (
        [row[:] for row in state.occupancy],
        dict(state.pieces),
        state.goats_placed_total,
    )
    rules.apply_move(state, rules.Move(kind="place", from_=(1, 1), to=(1, 1)))
    assert state.occupancy == before[0]
    assert state.pieces == before[1]
    assert state.goats_placed_total == before[2]
