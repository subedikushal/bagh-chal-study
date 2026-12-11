"""Non-learning reference players of graded strength (the calibration ladder).

``random`` plays uniformly at random; ``abK`` is fixed-depth alpha-beta (K plies)
with a static evaluation of captures, tiger mobility, trapped tigers and hanging
goats, and uniformly random tie-breaking. The same player serves both roles.
``abKr`` (``RepetitionAwarePlayer``) is ``abK`` that scores a return to an earlier position as a draw; it is an extra
opponent, not a ladder program.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from .. import native
from ..baghchal import encoding, rules
from ..baghchal.rules import GameState
from .players import RandomPlayer

ANCHORS = ("random", "ab1", "ab2", "ab3", "ab4", "ab5", "ab6")


class AlphaBetaPlayer:
    def __init__(self, depth: int) -> None:
        self.depth = int(depth)

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        return int(native.alphabeta_action(state, self.depth, int(rng.integers(1 << 62))))


class RepetitionAwarePlayer:
    """``abK`` with a memory of the game: a move back to a position that has already occurred in this game (same side
    to move, captures and board, as the threefold-repetition rule counts them) is scored as a draw, 0, the value the
    search gives any drawn game; every other move keeps its alpha-beta value (depth K - 1 below the move). With its
    evaluation scale, the tiger leaves a repetition unless every other move looks worse than a draw. Not a ladder
    program: it tests whether results that rest on repetition draws survive an opponent that avoids them.

    The history is what the player sees: the position at each of its turns and the position its move creates, which
    together cover every position from its first move on (positions of the random opening are placement positions and
    cannot recur). ``new_game`` clears it; ``play.play_game`` calls it. ``counts`` records the decisions, those in
    which scoring repetitions as draws changed the chosen value (``changed``) and those in which the player chose to
    repeat a position (``repeated``)."""

    WIN = 100000

    def __init__(self, depth: int) -> None:
        if depth < 2:
            raise ValueError("depth must be at least 2 (one ply for the move, one for the search below it)")
        self.depth = int(depth)
        self.seen: Counter = Counter()
        self.counts: Counter = Counter()

    def new_game(self) -> None:
        self.seen.clear()

    def _searched(self, state: GameState, action: int, rng: np.random.Generator) -> tuple[float, str]:
        """(alpha-beta value of ``action`` for the mover, signature of the position it creates)."""
        child = encoding.apply_encoded_action(state, action)
        sig = rules.position_signature(child)
        if child.status in ("goats-win", "tigers-win"):
            won = (child.status == "goats-win") == (state.current == "goat")
            return (self.WIN if won else -self.WIN), sig
        if child.status != "playing" or not encoding.get_legal_action_ids(child):
            return 0.0, sig
        return -native.alphabeta_value(child, self.depth - 1, int(rng.integers(1 << 62))), sig

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        self.seen[rules.position_signature(state)] += 1
        moves = []
        for a in legal_ids:
            plain, sig = self._searched(state, int(a), rng)
            moves.append((0.0 if self.seen[sig] else plain, plain, sig, int(a)))
        best = max(m[0] for m in moves)
        ties = [m for m in moves if m[0] == best]
        _, _, sig, action = ties[int(rng.integers(len(ties)))]
        self.counts["decisions"] += 1
        self.counts["changed"] += max(m[1] for m in moves) != best
        self.counts["repeated"] += self.seen[sig] > 0
        self.seen[sig] += 1
        return action


def make_anchor(name: str):
    if name == "random":
        return RandomPlayer()
    if name.startswith("ab") and name[2:].isdigit() and name in ANCHORS:
        return AlphaBetaPlayer(int(name[2:]))
    if name.startswith("ab") and name.endswith("r") and name[2:-1].isdigit():
        return RepetitionAwarePlayer(int(name[2:-1]))
    raise ValueError(f"unknown anchor {name!r}; choose from {ANCHORS}")
