"""Goat action masks, shared by the environment and the evaluation players.

Two modes exist (``goat_mask``): ``"legal"`` (no restriction; the main experimental arm) and ``"tactical"`` (exact one-ply
safety: the goat may not play a move after which any tiger has a capture available). A goat policy must always be played
under the mask it was trained with, unless a study deliberately changes it (the play-time mask evaluation).

The browser game has no counterpart: it plays every network under the legal mask, the one the reported ratings were measured with.
"""

from __future__ import annotations

import numpy as np

from . import encoding, rules
from .rules import GameState


def is_goat_capturable(state: GameState, pos: tuple[int, int]) -> bool:
    """True if some tiger could capture a goat sitting at ``pos`` right now:
    an adjacent tiger, aligned with ``pos`` along a board line, with an empty
    landing cell beyond it (``rules.is_jump_path`` is the alignment test)."""
    row, col = pos
    occupied = {(p[1], p[2]) for p in state.pieces.values()}
    for piece in state.pieces.values():
        if piece[0] != "tiger":
            continue
        tr, tc = piece[1], piece[2]
        if (tr, tc) == (row, col):
            continue
        landing = (row + (row - tr), col + (col - tc))
        if not rules.in_bounds(landing[0], landing[1]) or landing in occupied:
            continue
        if rules.is_jump_path((tr, tc), (row, col), landing):
            return True
    return False


def is_safe_goat_action(state: GameState, action: int) -> bool:
    """Exact one-ply safety: after the goat's ``action`` no tiger capture is available (or the game is over)."""
    nxt = encoding.apply_encoded_action(state, int(action))
    return nxt.status != "playing" or not any(m.kind == "capture" for m in rules.all_legal_moves(nxt))


def safe_goat_action_mask(state: GameState, legal_mask: np.ndarray) -> np.ndarray:
    """Raw one-ply safe set, without the tactical mask's no-safe-action fallback.

    Training labels and tactical audits must distinguish an empty safe set from
    an all-safe state. This helper applies only to live goat decisions.
    """
    if state.current != "goat" or state.status != "playing":
        raise ValueError("safety labels require a live goat decision")
    safe = np.zeros_like(legal_mask)
    for a in np.flatnonzero(legal_mask):
        if is_safe_goat_action(state, int(a)):
            safe[a] = 1
    return safe


def tactical_goat_mask(state: GameState, legal_mask: np.ndarray) -> np.ndarray:
    """Exact one-ply goat safety: keep only goat actions after which no tiger
    capture is available (or that end the game). Falls back to the legal mask
    when every action hangs a goat, so the goat is never left without a move."""
    if state.current != "goat" or state.status != "playing":
        return legal_mask
    safe = safe_goat_action_mask(state, legal_mask)
    return safe if safe.any() else legal_mask


GOAT_MASK_MODES = ("legal", "tactical")


def goat_mask(state: GameState, legal_mask: np.ndarray, mode: str) -> np.ndarray:
    """Apply the goat action-mask ``mode`` to ``legal_mask``. Tiger turns and
    finished games are never restricted."""
    if mode not in GOAT_MASK_MODES:
        raise ValueError(f"goat mask mode must be one of {GOAT_MASK_MODES}, got {mode!r}")
    if mode == "legal" or state.current != "goat" or state.status != "playing":
        return legal_mask
    return tactical_goat_mask(state, legal_mask)
