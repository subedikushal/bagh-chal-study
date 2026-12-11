"""Players on the exact score: the training pool's exact-score opponent.

``ExactScorePlayer`` plays the best exact score (``greedy``), or among the moves that keep the best result class the one that
leaves the other side the fewest replies keeping its own best class (``trap``), and a uniform legal move with probability
``epsilon``. It follows the ``Opponent`` protocol, so it sits in a training pool next to the other opponents and plays with the
environment's opponent generator. Random draws are made in a fixed order (the epsilon draw, then the tie-break draw) so a
player is reproducible from its generator.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .baghchal import encoding
from .baghchal.rules import GameState

MODES = ("greedy", "trap")
#: The mover-score cut that separates result classes: above it a win, below its negative a loss, between them a draw. It is
#: the experiment's cut on the scaled mover score, so it differs from ``exact_score.CLASS_THRESHOLD`` (0.5), the cut on the
#: unscaled exact value.
CLASS_CUT = 0.45
#: Moves whose score is within this of the best are tied.
TIE = 1e-12


def classes(values: np.ndarray) -> np.ndarray:
    """The result class (1, 0 or -1) of each mover score."""
    return (values > CLASS_CUT).astype(int) - (values < -CLASS_CUT).astype(int)


class ExactScorePlayer:
    """Plays on ``score``, an ``ExactScore`` (anything with ``mover_scores(state, legal_ids)``)."""

    def __init__(self, score, epsilon: float = 0.1, mode: str = "greedy") -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must lie in [0, 1], got {epsilon!r}")
        self.score = score
        self.epsilon = float(epsilon)
        self.mode = mode

    def replies_keeping_class(self, state: GameState) -> int:
        """How many of the side to move's moves in ``state`` keep its best result class; a finished game counts -1."""
        if state.status != "playing":
            return -1
        replies = encoding.get_legal_action_ids(state)
        c = classes(self.score.mover_scores(state, replies))
        return int((c == c.max()).sum())

    def act(self, state: GameState, legal_ids: Sequence[int], rng: np.random.Generator) -> int:
        legal = [int(a) for a in legal_ids]
        if rng.random() < self.epsilon:
            return legal[int(rng.integers(len(legal)))]
        values = np.asarray(self.score.mover_scores(state, legal), dtype=float)
        if self.mode == "trap":
            c = classes(values)
            best = np.flatnonzero(c == c.max())
            width = np.array([self.replies_keeping_class(encoding.apply_encoded_action(state, legal[i])) for i in best],
                             dtype=float)
            width += 0.5 * rng.random(len(best))
            return legal[int(best[int(np.argmin(width))])]
        best = np.flatnonzero(values >= values.max() - TIE)
        return legal[int(best[int(rng.integers(len(best)))])]
