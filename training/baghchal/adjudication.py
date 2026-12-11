"""Episode history which is absent from the policy's 54-float observation."""

from collections import Counter
from dataclasses import replace

from . import rules


class RepetitionTracker:
    def __init__(self):
        self.counts: Counter[str] = Counter()

    def add(self, signature: str) -> bool:
        self.counts[signature] += 1
        return self.counts[signature] >= 3

    def after_move(self, state: rules.GameState, max_plies: int) -> rules.GameState:
        if state.status != "playing":
            return state
        repeated = self.add(rules.position_signature(state))
        if repeated or state.move_number >= max_plies:
            return replace(state, status="draw")
        return state
