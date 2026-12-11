"""The exact score: the goats' value of a position in [-1, 1], anchored to exact play.

* Movement phase: the table's exact result. A won position is worth ``1 - dtm_weight * dtm / 140`` (faster wins score
  higher), a lost one the negative, a draw 0.
* Placement phase with at least ``EXACT_FROM`` goats placed: exact search into the table (``training.placement``).
* Earlier placement: the fitted layer networks (goats to move, ``training.exact_values``); with the tigers to move, the
  minimum over their moves.
* The exact part is multiplied by ``scale`` (0.9), so no live position scores as much as a finished game.
* Decided movement positions are ordered by DTM alone. Every other position adds ``tie_weight`` times the campaign's board
  score (``CompetitiveReward("goat").potential``), which orders positions of equal value by pressure, and a drawn position
  with an exact value (movement, or placement with at least ``EXACT_FROM`` goats placed) adds ``reply`` times the mean
  exact result of the side to move's moves, which prefers draws where the opponent can go wrong.

The reward, the search leaf, the teaching oracle and the exact-score opponent all read this one score through ``shared()``.
The values directory is read when the score is built; the table is opened on the first query that needs it.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from . import exact_values, placement
from .baghchal import encoding
from .baghchal.reward import CompetitiveReward, RewardModel
from .baghchal.rules import GameState

CACHE_LIMIT = 2_000_000
TERMINAL = {"goats-win": 1.0, "tigers-win": -1.0, "draw": 0.0}
CLASS_THRESHOLD = 0.5


class ExactScore:
    """The goats' score of a position; see the module docstring."""

    def __init__(self, values: str = exact_values.DEFAULT_VALUES, table: str = placement.DEFAULT_TABLE,
                 tie_weight: float = 0.1, dtm_weight: float = 0.1, scale: float = 0.9, reply: float = 0.1) -> None:
        self.values = exact_values.resolve_values(values)
        self.table = table
        manifest = os.path.join(self.values, exact_values.MANIFEST)
        if not os.path.exists(manifest):
            raise FileNotFoundError(f"no {exact_values.MANIFEST} in the values directory {self.values!r}")
        self.manifest_sha256 = exact_values.sha256_file(manifest)
        self.layers = exact_values.load_layers(self.values)
        missing = [p for p in range(exact_values.EXACT_FROM) if p not in self.layers]
        if missing:
            raise ValueError(f"values directory {self.values!r} has no layer for {missing}")
        self.tie_weight, self.dtm_weight, self.scale, self.reply = tie_weight, dtm_weight, scale, reply
        self.heuristic = CompetitiveReward("goat").potential if tie_weight else None
        self._table_open = False
        self._cache: dict = {}    # position -> score; the score depends on the board, side, placed and captured only
        self._classes: dict = {}  # position -> the goats' result class

    def signature(self) -> dict:
        """The SHA-256 of the values manifest and the weights: what a run's results depend on."""
        return {"values_sha256": self.manifest_sha256, "exact_from": exact_values.EXACT_FROM, "scale": self.scale,
                "tie_weight": self.tie_weight, "dtm_weight": self.dtm_weight, "reply": self.reply}

    def _open_table(self) -> None:
        if not self._table_open:
            placement.open_table(self.table)
            self._table_open = True

    @staticmethod
    def _key(state: GameState, t: int, g: int) -> tuple:
        return (t, g, state.current, state.goats_placed_total, state.goats_captured)

    def exact_part(self, state: GameState) -> tuple[float, bool, bool]:
        """(the value before the tie-break, whether the tie-break applies, whether the value is an exact draw)."""
        if state.status != "playing":
            return TERMINAL[state.status], False, False
        t, g = placement.masks(state)
        side = 1 if state.current == "tiger" else 0
        if state.phase == "movement":
            self._open_table()
            raw = placement.movement_raw(t, g, side)
            if raw < 0:
                raise ValueError(f"movement position outside the table: tigers {t:#x}, goats {g:#x}, side {side}")
            if raw == 0:
                return 0.0, True, True
            value = 1.0 - self.dtm_weight * (raw >> 1) / 140.0
            mover_wins = not raw & 1
            return (value if mover_wins == (side == 0) else -value), False, False
        p, c = state.goats_placed_total, state.goats_captured
        if p >= exact_values.EXACT_FROM:
            self._open_table()
            v = placement.placement_value(t, g, side, p, c)
            return float(v if side == 0 else -v), True, v == 0
        if side == 0:
            return float(exact_values.evaluate_layer(self.layers, p, [t], [g], [c])[0]), True, False
        self._open_table()
        kids = placement.tiger_children(t, g, c)
        vals = kids["value"].astype(np.float32)
        live = kids["final"] == 0
        if live.any():
            vals[live] = exact_values.evaluate_layer(self.layers, p, kids["t"][live], kids["g"][live], kids["c"][live])
        return float(vals.min()), True, False

    def reply_mean(self, state: GameState) -> float:
        """The goats' mean exact result over the side to move's moves."""
        self._open_table()
        t, g = placement.masks(state)
        side = 1 if state.current == "tiger" else 0
        m = placement.reply_mean(t, g, side, state.goats_placed_total, state.goats_captured)
        return m if side == 0 else -m

    def __call__(self, state: GameState) -> float:
        """The goats' score: a finished game scores its outcome, a live position stays inside (-1, 1)."""
        if state.status != "playing":
            return TERMINAL[state.status]
        t, g = placement.masks(state)
        key = self._key(state, t, g)
        v = self._cache.get(key)
        if v is None:
            e, tie, draw = self.exact_part(state)
            v = self.scale * e
            if tie and self.tie_weight:
                v += self.tie_weight * self.heuristic(state)
            if draw and self.reply:
                v += self.reply * self.reply_mean(state)
            if len(self._cache) >= CACHE_LIMIT:
                self._cache.clear()
            self._cache[key] = v
        return v

    def result_class(self, state: GameState) -> int:
        """The goats' result class of a position: 1 for a goat win, -1 for a tiger win, 0 for a draw. It is the unscaled exact
        value (before the tie-break and the reply term) cut at +-0.5, so fitted positions near the cut are classed by the
        fitted value."""
        t, g = placement.masks(state)
        key = (*self._key(state, t, g), state.status)
        c = self._classes.get(key)
        if c is None:
            v = self.exact_part(state)[0]
            c = 1 if v > CLASS_THRESHOLD else -1 if v < -CLASS_THRESHOLD else 0
            if len(self._classes) >= CACHE_LIMIT:
                self._classes.clear()
            self._classes[key] = c
        return c

    def mover_scores(self, state: GameState, legal_ids) -> np.ndarray:
        """The mover's score of the position after each move in ``legal_ids``: the goats' score for the goats, its negative
        for the tigers."""
        sign = 1.0 if state.current == "goat" else -1.0
        return np.array([sign * self(encoding.apply_encoded_action(state, int(a))) for a in legal_ids])

    def best_set(self, state: GameState, legal_mask: np.ndarray, margin: float = 0.02) -> np.ndarray:
        """The legal moves whose mover's score is within ``margin`` of the best: never empty, always legal."""
        legal_mask = np.asarray(legal_mask, dtype=bool)
        ids = np.flatnonzero(legal_mask)
        scores = self.mover_scores(state, ids)
        out = np.zeros(len(legal_mask), dtype=bool)
        out[ids[scores >= scores.max() - margin]] = True
        return out


_shared: dict[str, ExactScore] = {}


def shared(values: str = exact_values.DEFAULT_VALUES) -> ExactScore:
    """The process's one ``ExactScore`` (default weights) for a values directory."""
    key = exact_values.resolve_values(values)
    if key not in _shared:
        _shared[key] = ExactScore(values)
    return _shared[key]


class ExactReward(CompetitiveReward):
    """Potential-based shaping on the exact score: the potential is the score from the agent's side and 0 when the game is
    finished. There is no placement adjustment: the step reward is the plain terminal, shaping and blunder sum."""

    def __init__(self, role: str, values: str = exact_values.DEFAULT_VALUES, score: Optional[ExactScore] = None) -> None:
        super().__init__(role, placement_defense=False)
        self.score = score if score is not None else shared(values)

    step_reward = RewardModel.step_reward

    def potential(self, state: GameState) -> float:
        if state.status != "playing":
            return 0.0
        value = self.score(state)
        return value if self.role == "goat" else -value
