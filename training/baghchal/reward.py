"""Dynamic, state-based reward model for one role of Bagh-Chal.

The stock environment gives a *sparse* reward: +1 when the agent's side wins,
-1 when it loses, 0 otherwise, delivered only on the terminal step. For the
tiger that is workable (its goal — capture 5 goats — is a short, local
objective), but for the goat it is almost hopeless: winning requires *trapping
all four tigers at once*, a long-horizon coordination task with no signal until
the very end. A single forward pass cannot plan that, which is exactly why the
planning-based (MCTS) goat is strong while the policy goats are not.

This module gives every move a dense, state-based reward so the learner gets a
gradient toward the actual win condition from the first step. The per-move
reward is the sum of three components:

1. **Terminal** — ``+1`` win / ``-1`` loss / ``0`` draw-truncation, from the
   agent's perspective (unchanged from the stock env).

2. **Shaping** — potential-based reward shaping (Ng, Harada & Russell 1999):
   ``gamma * Phi(s') - Phi(s)``. This *provably preserves the optimal policy*
   (no reward hacking), while converting the sparse win/loss into a dense
   per-move signal. The invariance holds only while ``blunder_scale == 0``: the
   blunder term below is *not* potential-based, so the research protocol's main
   arm runs with it off. ``Phi`` is a role-specific potential that scores "how close
   is this position to my win condition":

   - **Goat** ``Phi`` reuses the MCTS "trap" value (the feature set proven to
     make the goat strong): per-tiger trap progress ``1 - mobility/4``, the
     *weakest link* (the last tiger to fall, ``min``), the mean, an
     all-trapped bonus, minus capture progress. The ``min`` term is what drives
     the "final push" — committing to corner the last tiger instead of stalling
     at 3/4.
   - **Tiger** ``Phi`` is capture progress (``goats_captured/5``) plus a threat
     bonus (how many goats are in immediate capture range), so each tiger move
     is rewarded for advancing toward the 5-capture win.

   Because the shaping is ``gamma * Phi(s') - Phi(s)``, any move that *worsens*
   the agent's position (``Phi(s') < Phi(s)``) gets a **negative** reward —
   this is the "backfoot" penalty, derived from the potential rather than
   bolted on. For the goat, losing a goat raises capture progress and drops
   ``Phi``, so a move that hands the tigers a capture is penalized.

3. **Blunder** — an explicit, immediate negative penalty for self-sabotaging
   moves: a goat *placed or moved* into a square a tiger can capture next turn.
   This is sharper than the potential (which only reacts once the goat is
   actually eaten) and matches the MCTS "safe" prior that masks out
   immediately-capturable placements.

The reward model is training-only: it changes the *signal* the learner sees,
not the observation/action space or the win/loss outcome used for evaluation.
``enabled=False`` turns every component off, reproducing the stock sparse
reward (backward compatibility).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional

from . import encoding, rules, safe_mask
from .board_value import tactical_goat_value, tiger_routes
from .rules import GameState

#: A tiger with 0 legal moves is fully trapped; 4+ is "free". The trap-progress
#: score saturates at 4 moves (the max a tiger can have on the open board).
_TIGER_MOBILITY_FULL = 4.0
#: A capture move counts as this fraction of a plain move in the tiger's
#: effective mobility. A capture is "freedom" for the tiger but it eats a goat,
#: so from the goat's trapping standpoint it is worth less than a plain move.
#: Weighing captures < 1 makes the potential sensitive to goat placements:
#: blocking a tiger's move into a square converts it into a capture (the raw
#: move count is unchanged), which lowers the weighted mobility.
_CAPTURE_MOBILITY_WEIGHT = 0.5
#: A goat that is capturable only after the tiger makes one move (not right now)
#: is a *potential* blunder, worth this fraction of the full blunder penalty. In
#: the opening every square is a one-move threat (the corner tigers can advance),
#: so this is a uniform offset there (harmless to the policy gradient); in the
#: midgame it differentiates real danger from safety.
_LOOKAHEAD_BLUNDER_FRACTION = 0.5
#: Normalizer for the tiger's "threat" bonus (distinct capturable goats).
_TIGER_THREAT_FULL = 8.0


class RewardModel:
    """Dense, state-based reward for one role. See the module docstring."""

    def __init__(
        self,
        role: str,
        gamma: float = 0.99,
        shaping_scale: float = 1.0,
        blunder_scale: float = 0.1,
        terminal_scale: float = 1.0,
        capture_weight: float = 1.0,
        enabled: bool = True,
    ) -> None:
        if role not in ("goat", "tiger"):
            raise ValueError(f"role must be 'goat' or 'tiger', got {role!r}")
        self.role = role
        self.gamma = float(gamma)
        self.shaping_scale = float(shaping_scale)
        self.blunder_scale = float(blunder_scale)
        self.terminal_scale = float(terminal_scale)
        # Weight of the capture-progress term in the goat potential. Lower = less
        # defensive (the goat cares less about avoiding captures and more about
        # trapping tigers); higher = more defensive.
        self.capture_weight = float(capture_weight)
        self.enabled = bool(enabled)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def potential(self, state: GameState) -> float:
        """``Phi(state)`` from the agent's perspective. ``0`` for finished games
        (the ``Phi(terminal) = 0`` convention that makes the shaping telescope)."""
        if not self.enabled or state.status != "playing":
            return 0.0
        if self.role == "goat":
            return self._goat_potential(state)
        return self._tiger_potential(state)

    def shaping(self, prev_state: GameState, next_state: GameState) -> float:
        """Potential-based shaping ``gamma * Phi(s') - Phi(s)``."""
        if not self.enabled:
            return 0.0
        return self.shaping_scale * (
            self.gamma * self.potential(next_state) - self.potential(prev_state)
        )

    def blunder(self, prev_state: GameState, agent_state: GameState, action: int) -> float:
        """``<= 0``. Penalty for a self-sabotaging move.

        ``agent_state`` is the position right after the agent's own move (before
        the opponent responds). A move is a blunder if the placed/moved goat is
        (a) capturable right now, or (b) capturable after the tiger makes one
        move — the "the tiger steps in and eats it next turn" trap. The one-move
        lookahead is what stops the goat from placing on a square that is safe
        today but becomes a capture once the tiger advances.
        """
        if not self.enabled or self.blunder_scale == 0.0:
            return 0.0
        if self.role != "goat":
            return 0.0  # the tiger's backfoot penalty comes from its potential
        move = encoding.decode_action(action)
        if move.kind not in ("place", "move"):
            return 0.0
        pos = move.to
        if self._pos_capturable(agent_state, pos):
            return -self.blunder_scale  # immediate threat: full penalty
        # One-move lookahead: does any legal tiger move put a tiger in a
        # position to capture pos on its next turn? A potential (not immediate)
        # blunder, worth a fraction of the full penalty.
        if agent_state.status == "playing":
            for tiger_action in encoding.get_legal_action_ids(agent_state):
                ns = encoding.apply_encoded_action(agent_state, tiger_action)
                if self._pos_capturable(ns, pos):
                    return -self.blunder_scale * _LOOKAHEAD_BLUNDER_FRACTION
        return 0.0

    def terminal(self, state: GameState) -> float:
        """``+1`` win / ``-1`` loss / ``0`` draw-or-still-playing, agent's view."""
        if not self.enabled:
            return 0.0
        if state.status == "goats-win":
            return self.terminal_scale if self.role == "goat" else -self.terminal_scale
        if state.status == "tigers-win":
            return self.terminal_scale if self.role == "tiger" else -self.terminal_scale
        return 0.0

    def step_reward(
        self, prev_state: GameState, agent_state: GameState, final_state: GameState, action: int
    ) -> float:
        """Full per-move reward: terminal (if the game ended) + shaping + blunder.

        ``prev_state`` is the agent's turn before the move; ``agent_state`` is
        right after the agent's move; ``final_state`` is after the opponent's
        response (== ``agent_state`` when the move ended the game).
        """
        reward = 0.0
        if final_state.status in ("goats-win", "tigers-win"):
            reward += self.terminal(final_state)
        reward += self.shaping(prev_state, final_state)
        reward += self.blunder(prev_state, agent_state, action)
        return reward

    def describe(self) -> str:
        if not self.enabled:
            return "reward: off (sparse terminal only)"
        return (
            f"reward: {self.role} dynamic "
            f"(shaping x{self.shaping_scale:g}, blunder x{self.blunder_scale:g}, "
            f"terminal x{self.terminal_scale:g}, gamma {self.gamma:g})"
        )

    # ------------------------------------------------------------------ #
    # Potentials
    # ------------------------------------------------------------------ #

    def _goat_potential(self, state: GameState) -> float:
        """How close is this position to the goat win (all tigers trapped)?

        Mirrors the MCTS "trap" value: the *weakest link* (the tiger furthest
        from being trapped) is weighted heaviest so the learner commits to
        finishing the last tiger, with a mean and an all-trapped bonus on top,
        minus capture progress (a goat eaten is real damage).
        """
        scores = [
            self._tiger_trap_progress(state, piece)
            for piece in state.pieces.values()
            if piece[0] == "tiger"
        ]
        if not scores:
            scores = [0.0]
        capture_progress = min(1.0, state.goats_captured / rules.TIGER_CAPTURES_TO_WIN)
        weakest = min(scores)
        mean = sum(scores) / len(scores)
        all_bonus = 1.0
        for s in scores:
            all_bonus *= 0.5 + 0.5 * s
        return 0.5 * weakest + 0.25 * mean + 0.25 * all_bonus - self.capture_weight * capture_progress

    def _tiger_potential(self, state: GameState) -> float:
        """How close is this position to the tiger win (5 goats captured)?

        Capture progress plus a threat bonus for having goats in immediate
        capture range, so a tiger is rewarded for maneuvering into kills, not
        only for landing them.
        """
        capture_progress = min(1.0, state.goats_captured / rules.TIGER_CAPTURES_TO_WIN)
        threat = self._goats_in_capture_range(state)
        threat_bonus = min(1.0, threat / _TIGER_THREAT_FULL)
        return capture_progress + 0.2 * threat_bonus

    def _tiger_trap_progress(self, state: GameState, piece: tuple) -> float:
        """Trap progress for one tiger: 1.0 when it cannot move at all.

        Uses *weighted* mobility: a plain move counts 1.0, a capture counts
        ``_CAPTURE_MOBILITY_WEIGHT``. This makes the potential sensitive to goat
        placements (blocking a move converts it into a capture, lowering the
        weighted mobility) where the raw move count is unchanged.
        """
        moves = rules._moves_for_piece(state, (piece[1], piece[2]), piece)
        effective = sum(
            _CAPTURE_MOBILITY_WEIGHT if m.kind == "capture" else 1.0 for m in moves
        )
        return 1.0 - min(1.0, effective / _TIGER_MOBILITY_FULL)

    def _goats_in_capture_range(self, state: GameState) -> int:
        """Number of distinct goats some tiger could capture right now."""
        capturable: set[tuple[int, int]] = set()
        for piece in state.pieces.values():
            if piece[0] != "tiger":
                continue
            for move in rules._moves_for_piece(state, (piece[1], piece[2]), piece):
                if move.kind == "capture" and move.captured is not None:
                    capturable.add(move.captured)
        return len(capturable)

    def _pos_capturable(self, state: GameState, pos: tuple[int, int]) -> bool:
        """True if a tiger could jump over a goat sitting at ``pos`` to an empty
        square two steps away (i.e. the goat is eaten on the next tiger move)."""
        row, col = pos
        for piece in state.pieces.values():
            if piece[0] != "tiger":
                continue
            tr, tc = piece[1], piece[2]
            if (tr, tc) == (row, col):
                continue
            dr, dc = row - tr, col - tc
            landing = (row + dr, col + dc)
            if not rules.in_bounds(landing[0], landing[1]):
                continue
            if state.occupancy[landing[0]][landing[1]] is not None:
                continue
            if rules.is_jump_path((tr, tc), (row, col), landing):
                return True
        return False


def goat_reward_model(gamma: float = 0.99, **kwargs) -> RewardModel:
    """Convenience constructor for the goat's dynamic reward model."""
    return RewardModel(role="goat", gamma=gamma, **kwargs)


def tiger_reward_model(gamma: float = 0.99, **kwargs) -> RewardModel:
    """Convenience constructor for the tiger's dynamic reward model."""
    return RewardModel(role="tiger", gamma=gamma, **kwargs)


SAFE_GOAT_WEIGHT = 0.10


PLACEMENT_RESCUE_REWARD = 0.024


def placement_strength(goats_placed: int) -> float:
    """Extra weight on the positional terms while goats are placed: 1 through the sixteenth
    placement, then a quarter less per placement, reaching 0 when movement begins."""
    return min(1.0, (rules.TOTAL_GOATS - goats_placed) / 4)


def placement_rescue_reward(before: GameState, after: GameState) -> float:
    """Grade the goat placement before the tiger replies, relative to the best available block."""
    if before.current != "goat" or before.phase != "placement" or after.status != "playing":
        return 0.0
    # An existing goat cannot move. A placement saves it exactly when it fills
    # the landing square of every legal jump over that goat.
    landings = defaultdict(set)
    for piece in before.pieces.values():
        if piece[0] == "tiger":
            for move in rules._moves_for_piece(before, piece[1:], piece):
                if move.kind == "capture":
                    landings[move.captured].add(move.to)
    saves = Counter(next(iter(squares)) for squares in landings.values() if len(squares) == 1)
    # Giving the tiger the blocking goat in exchange is not a clean rescue.
    clean = {square: count for square, count in saves.items()
             if not safe_mask.is_goat_capturable(before, square)
             and (before.goats_captured < rules.TIGER_CAPTURES_TO_WIN - 1 or count == len(landings))}
    if not clean:
        return 0.0
    placed = after.pieces[f"goat-{before.goats_placed_total}"][1:]
    best = max(clean.values())
    return PLACEMENT_RESCUE_REWARD * (2 * clean.get(placed, 0) / best - 1)


class CompetitiveReward(RewardModel):
    """Shared zero-sum board potential and tactical credit for a goat placement."""

    def __init__(self, role: str, safe_goat_weight: float = SAFE_GOAT_WEIGHT, placement_defense: bool = True,
                 tactical_board: bool = True):
        super().__init__(role=role, blunder_scale=0.0)
        self.safe_goat_weight = safe_goat_weight
        self.placement_defense = placement_defense
        self.tactical_board = tactical_board

    def step_reward(self, prev_state, agent_state, final_state, action):
        reward = super().step_reward(prev_state, agent_state, final_state, action)
        if not self.placement_defense:
            return reward
        if self.role == "goat":
            return reward + placement_rescue_reward(prev_state, agent_state)
        if final_state.move_number > agent_state.move_number:
            return reward - placement_rescue_reward(agent_state, final_state)
        return reward

    def potential(self, state: GameState) -> float:
        if state.status != "playing":
            return 0.0
        routes = tiger_routes(state)
        strength = 0.0
        if self.placement_defense and state.phase == "placement":
            strength = placement_strength(state.goats_placed_total)
        if self.tactical_board:
            value = tactical_goat_value(state, routes, strength, self.safe_goat_weight)
            return value if self.role == "goat" else -value
        # Restore the positional scale expected by checkpoints trained without tactical board features.
        trapped = sum(not options for options in routes)
        mobility = sum(map(len, routes))
        threats = {move.captured for options in routes for move in options if move.kind == "capture"}
        # A jump with four goats already captured can end the game on the next tiger turn.
        material = state.goats_captured / rules.TIGER_CAPTURES_TO_WIN
        danger = min(len(threats), 2) / 2
        if threats and state.goats_captured == rules.TIGER_CAPTURES_TO_WIN - 1:
            danger = 1.0
        confinement = 1.0 - min(1.0, mobility / 16.0)
        # Exclude every distinct jumpable goat, even when the danger term has saturated.
        safe_goats = state.goats_placed_total - state.goats_captured - len(threats)
        goat_value = (0.25 * trapped / 4 + 0.15 * confinement - 0.40 * material - 0.20 * danger
                      + self.safe_goat_weight * safe_goats / rules.TOTAL_GOATS)
        goat_value += strength * (0.25 * trapped / 4 + 0.15 * confinement - 0.60 * material
                                  + self.safe_goat_weight * safe_goats / rules.TOTAL_GOATS)
        return goat_value if self.role == "goat" else -goat_value
