"""Exact move-quality metrics and a perfect movement-phase player, from the tablebase.

A *blunder* is a move that lowers the game-theoretic value of the position for the mover
(win -> draw, win -> loss, draw -> loss). Because the table is exact, a move never *improves*
on the value, so "value preserving" is simply "not a blunder". Only movement-phase moves
(all 20 goats placed) are judged; the placement phase is summarised by the exact value of the
position at phase-2 entry (which side is theoretically winning, drawing or losing once the
goats are all placed, by number of captures) and by how the games that never get there end.

Values are those of the table: no move limit and no repetition rule. At phase-2 entry they also hold under the
evaluation rules (the longest forced win is far shorter than the moves left before the 600-ply cap, and no
movement-phase position can have occurred earlier in the game); for a later move, the game's history can make a
position that the table calls won a repetition draw.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional, Sequence

import numpy as np

from ..baghchal import encoding, rules
from ..tablebase import Tablebase
from .play import GameResult

ORDER = {"loss": 0, "draw": 1, "win": 2}
_FLIP = {"win": "loss", "loss": "win", "draw": "draw"}


def mover_outcome(before: rules.GameState, action: int, tb: Tablebase) -> tuple[str, int]:
    """Value (for the mover of ``action``) of the position reached, and its distance to the end."""
    after = encoding.apply_encoded_action(before, action)
    if after.status == "playing":
        v = tb.value(after)
        if v is None:
            return "draw", 0
        return _FLIP[v.result], v.dtm + 1
    if after.status in ("goats-win", "tigers-win"):
        mover_won = (after.status == "goats-win") == (before.current == "goat")
        return ("win" if mover_won else "loss"), 1
    return "draw", 0


class ExactPlayer:
    """Perfect play in the movement phase: the fastest win, else a draw, else the longest
    resistance. Before the movement phase (or outside the table) it plays ``fallback``."""

    def __init__(self, tb: Tablebase, fallback=None) -> None:
        from .anchors import AlphaBetaPlayer

        self.tb = tb
        self.fallback = fallback if fallback is not None else AlphaBetaPlayer(4)

    def act(self, state: rules.GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        if state.phase != "movement" or self.tb.value(state) is None:
            return int(self.fallback.act(state, legal_ids, rng))
        best_key, best = None, []
        for a in legal_ids:
            res, dtm = mover_outcome(state, a, self.tb)
            # win: shorter is better; loss: longer is better; draw: indifferent
            key = (ORDER[res], -dtm if res == "win" else dtm if res == "loss" else 0)
            if best_key is None or key > best_key:
                best_key, best = key, [a]
            elif key == best_key:
                best.append(a)
        return int(best[int(rng.integers(len(best)))])


def analyze(results: Sequence[GameResult], agent_role: str, tb: Tablebase) -> dict:
    """Exact statistics of ``agent_role``'s moves over traced games (see the module docstring)."""
    moves = blunders = wins_faced = wins_kept = draws_faced = draws_kept = 0
    kinds: Counter = Counter()
    entry: Counter = Counter()
    placement_end: Counter = Counter()          # games over before the movement phase, by result for agent_role
    entries = 0
    for res in results:
        if res.trace is None:
            raise ValueError("analyze() needs games played with trace=True")
        opening_len = len(res.opening)
        entry_seen = False
        for i, (mover, before, action) in enumerate(res.trace):
            if before.phase != "movement":
                continue
            if not entry_seen:
                entry_seen = True
                v = tb.value(before)
                if v is not None:
                    mine = v.result if before.current == agent_role else _FLIP[v.result]
                    entry[f"{before.goats_captured}/{mine}"] += 1
                    entries += 1
            if i < opening_len or mover != agent_role:
                continue
            vb = tb.value(before)
            if vb is None:
                continue
            after, _ = mover_outcome(before, action, tb)
            moves += 1
            if vb.result == "win":
                wins_faced += 1
                wins_kept += after == "win"
            elif vb.result == "draw":
                draws_faced += 1
                draws_kept += ORDER[after] >= ORDER["draw"]
            if ORDER[after] < ORDER[vb.result]:
                blunders += 1
                kinds[f"{vb.result}->{after}"] += 1
        if not entry_seen:
            placement_end["draw" if res.winner is None else "win" if res.winner == agent_role else "loss"] += 1
    return {
        "phase2_moves": moves,
        "blunders": blunders,
        "blunder_rate": blunders / moves if moves else 0.0,
        "value_preserving_rate": 1.0 - blunders / moves if moves else 1.0,
        "blunders_by_kind": dict(kinds),
        "wins_faced": wins_faced,
        "wins_kept": wins_kept,
        "draws_faced": draws_faced,
        "draws_kept": draws_kept,
        "entry_positions": entries,
        "entry_value_counts": dict(entry),
        "placement_end_counts": dict(placement_end),
    }
