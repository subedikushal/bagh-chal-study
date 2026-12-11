"""Canonical observation/action encodings (Python side).

Shared contract with the TypeScript game and the ONNX models:

- ``baghchal-observation``: 54 floats
    [0..24]   tiger occupancy (1 when a tiger sits on the cell)
    [25..49]  goat occupancy
    [50]      side to move: 0 = goats, 1 = tigers
    [51]      phase: 0 = placement, 1 = movement
    [52]      goats placed so far / 20
    [53]      goats captured so far / 5
  Built by writing explicit indices in a fixed grid order.

- ``baghchal-action``: 650 discrete actions
    0..24        goat placement onto destination cell
    25 + o*25 + d  piece move or tiger capture from cell o to cell d
  where cell = row * 5 + column.

The JSON fixtures under ``/fixtures`` are the cross-language parity contract.
"""

from __future__ import annotations

import numpy as np

from . import rules
from .rules import Move, GameState

OBSERVATION_SCHEMA = "baghchal-observation"
ACTION_SCHEMA = "baghchal-action"

BOARD_CELLS = rules.BOARD_SIZE * rules.BOARD_SIZE  # 25
OBSERVATION_DIM = 2 * BOARD_CELLS + 4  # 54
ACTION_COUNT = BOARD_CELLS + BOARD_CELLS * BOARD_CELLS  # 650


def position_index(pos: tuple[int, int]) -> int:
    return pos[0] * rules.BOARD_SIZE + pos[1]


def index_to_position(index: int) -> tuple[int, int]:
    return (index // rules.BOARD_SIZE, index % rules.BOARD_SIZE)


def encode_state(state: GameState) -> np.ndarray:
    """Flat 54-float observation (float32), fixed grid-order index writes."""
    obs = np.zeros(OBSERVATION_DIM, dtype=np.float32)
    for row in range(rules.BOARD_SIZE):
        for col in range(rules.BOARD_SIZE):
            pid = state.occupancy[row][col]
            if pid is None:
                continue
            player, _, _ = state.pieces[pid]
            cell = row * rules.BOARD_SIZE + col
            obs[cell if player == "tiger" else BOARD_CELLS + cell] = 1.0
    obs[2 * BOARD_CELLS] = 1.0 if state.current == "tiger" else 0.0
    obs[2 * BOARD_CELLS + 1] = 1.0 if state.phase == "movement" else 0.0
    obs[2 * BOARD_CELLS + 2] = state.goats_placed_total / rules.TOTAL_GOATS
    obs[2 * BOARD_CELLS + 3] = state.goats_captured / rules.TIGER_CAPTURES_TO_WIN
    return obs


def encode_action(move: Move) -> int:
    if move.kind == "place":
        return position_index(move.to)
    return BOARD_CELLS + position_index(move.from_) * BOARD_CELLS + position_index(move.to)


def decode_action(action_id: int) -> Move:
    """Decode an action id back to an engine Move. Geometry decides the kind:
    one step (straight or diagonal) is a move; two aligned steps (straight or
    diagonal) is a capture with the midpoint included. Whether the diagonal
    actually exists on the board graph (parity rule) is the engine's job."""
    if not isinstance(action_id, (int, np.integer)) or isinstance(action_id, bool):
        raise ValueError(f"Action id out of range: {action_id!r}")
    action_id = int(action_id)
    if action_id < 0 or action_id >= ACTION_COUNT:
        raise ValueError(f"Action id out of range: {action_id}")
    if action_id < BOARD_CELLS:
        pos = index_to_position(action_id)
        return Move(kind="place", from_=pos, to=pos)
    offset = action_id - BOARD_CELLS
    frm = index_to_position(offset // BOARD_CELLS)
    to = index_to_position(offset % BOARD_CELLS)
    dr = abs(to[0] - frm[0])
    dc = abs(to[1] - frm[1])
    # One step: straight or diagonal move.
    if dr + dc == 1 or (dr == 1 and dc == 1):
        return Move(kind="move", from_=frm, to=to)
    # Two aligned steps: straight or diagonal capture (midpoint included).
    if (dr == 2 and dc == 0) or (dr == 0 and dc == 2) or (dr == 2 and dc == 2):
        captured = ((frm[0] + to[0]) // 2, (frm[1] + to[1]) // 2)
        return Move(kind="capture", from_=frm, to=to, captured=captured)
    raise ValueError(f"Action id does not decode to a legal geometry: {action_id}")


def get_legal_action_mask(state: GameState) -> np.ndarray:
    """650-entry legal-action mask: 1 where the engine accepts the action."""
    mask = np.zeros(ACTION_COUNT, dtype=np.int8)
    for move in rules.all_legal_moves(state):
        mask[encode_action(move)] = 1
    return mask


def get_legal_action_ids(state: GameState) -> list[int]:
    """Sorted list of legal action ids (the set bits of the mask)."""
    mask = get_legal_action_mask(state)
    return [i for i in range(ACTION_COUNT) if mask[i] == 1]


def apply_encoded_action(state: GameState, action_id: int) -> GameState:
    """Decode, validate against the rule engine, and apply. Raises ValueError
    instead of mutating when the action is illegal, so malformed model output
    can never corrupt the game state."""
    move = decode_action(action_id)
    if not rules.is_legal_move(state, move):
        raise ValueError(f"Encoded action {action_id} is illegal in the current state")
    return rules.apply_move(state, move)
