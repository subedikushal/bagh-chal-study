"""The eight symmetries of the board as index maps on cells, the 54-float observation and the 650 action ids.

Symmetry ``k`` is a reflection (bit 2) followed by ``k & 3`` quarter turns; ``k = 0`` is the identity. All eight keep the
diagonal links, which exist only from cells with ``(row + col) % 2 == 0``. For symmetry ``k``, ``obs[OBS_INV[k]]`` is the
observation of ``transform_state(state, k)`` and ``x[ACT_INV[k]]`` is a per-action vector (visit distribution, legal mask,
logits) of the transformed state; ``ACT_FWD[k][a]`` is the id of action ``a`` after the transform. Pure numpy: no torch."""

from __future__ import annotations

import numpy as np

from . import rules
from .rules import GameState

N = rules.BOARD_SIZE * rules.BOARD_SIZE  # 25
OBSERVATION_DIM = 2 * N + 4
ACTION_COUNT = N + N * N


def _cell_perms() -> np.ndarray:
    perms = np.zeros((8, N), dtype=np.int64)
    for k in range(8):
        for r in range(5):
            for c in range(5):
                rr, cc = r, c
                if k & 4:
                    rr, cc = cc, rr
                for _ in range(k & 3):
                    rr, cc = cc, 4 - rr
                perms[k][r * 5 + c] = rr * 5 + cc
    return perms


def _maps(perms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs_inv, act_inv, act_fwd_all = [], [], []
    origin, dest = np.divmod(np.arange(N * N), N)
    for perm in perms:
        obs_fwd = np.arange(OBSERVATION_DIM, dtype=np.int64)
        obs_fwd[:N] = perm
        obs_fwd[N:2 * N] = N + perm
        act_fwd = np.empty(ACTION_COUNT, dtype=np.int64)
        act_fwd[:N] = perm
        act_fwd[N:] = N + perm[origin] * N + perm[dest]
        oi = np.empty_like(obs_fwd)
        oi[obs_fwd] = np.arange(OBSERVATION_DIM)
        ai = np.empty_like(act_fwd)
        ai[act_fwd] = np.arange(ACTION_COUNT)
        obs_inv.append(oi)
        act_inv.append(ai)
        act_fwd_all.append(act_fwd)
    return np.stack(obs_inv), np.stack(act_inv), np.stack(act_fwd_all)


CELL_PERMS = _cell_perms()
OBS_INV, ACT_INV, ACT_FWD = _maps(CELL_PERMS)


def transform_state(state: GameState, k: int) -> GameState:
    """The position under symmetry ``k``: every piece moves to its image cell and ``occupancy`` is rebuilt; all other fields are kept."""
    perm = CELL_PERMS[k]
    pieces = {}
    occupancy: list[list] = [[None] * rules.BOARD_SIZE for _ in range(rules.BOARD_SIZE)]
    for pid, (player, row, col) in state.pieces.items():
        image = int(perm[row * rules.BOARD_SIZE + col])
        r, c = divmod(image, rules.BOARD_SIZE)
        pieces[pid] = (player, r, c)
        occupancy[r][c] = pid
    return GameState(
        occupancy=occupancy,
        pieces=pieces,
        current=state.current,
        phase=state.phase,
        goats_placed_total=state.goats_placed_total,
        goats_captured=state.goats_captured,
        status=state.status,
        move_number=state.move_number,
    )
