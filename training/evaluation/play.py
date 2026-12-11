"""The single game runner used by every evaluation.

Design rules (so a number of games is a number of *different* games):

* the first ``opening_plies`` plies are uniformly random for both sides and depend
  only on the game seed, so a role-swapped rematch with the same seed replays the
  same opening (paired comparisons);
* threefold repetition of a position (side to move, capture count, board) is a
  draw, as in the browser game's reducer; ``max_plies`` is a hard cap, also a draw;
* the players share one seeded generator, so a game is reproducible from its seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..baghchal import encoding, rules
from ..baghchal.adjudication import RepetitionTracker


@dataclass(frozen=True)
class GameResult:
    winner: Optional[str]                 # "goat" | "tiger" | None
    end: str                              # "win" | "stall" | "repetition" | "cap"
    plies: int
    captures: int
    phase2_entry_ply: Optional[int]       # ply at which the last goat was placed (None if never reached)
    opening: tuple[int, ...]              # action ids of the random opening
    trace: Optional[tuple] = None         # ((mover, state_before, action), ...) when requested


def play_game(
    goat,
    tiger,
    *,
    max_plies: int = 600,
    seed: int = 0,
    opening_plies: int = 4,
    repetition_draw: bool = True,
    start_state: Optional[rules.GameState] = None,
    trace: bool = False,
) -> GameResult:
    players = {"goat": goat, "tiger": tiger}
    for p in players.values():                 # players that keep the game's history start a new one
        if hasattr(p, "new_game"):
            p.new_game()
    opening_rng = np.random.default_rng(seed)
    player_rng = np.random.default_rng(seed + 1_000_003)
    state = start_state if start_state is not None else rules.create_initial_state()
    tracker = RepetitionTracker()
    tracker.add(rules.position_signature(state))
    opening: list[int] = []
    phase2_entry: Optional[int] = None
    moves: list = []
    plies = 0
    end = "cap"
    while True:
        if state.status != "playing":
            end = "win" if state.status in ("goats-win", "tigers-win") else "stall"
            break
        legal = encoding.get_legal_action_ids(state)
        if not legal:
            end = "stall"
            break
        if plies >= max_plies:
            end = "cap"
            break
        if plies < opening_plies:
            action = int(legal[int(opening_rng.integers(len(legal)))])
            opening.append(action)
        else:
            player = players[state.current]
            if repetition_draw and getattr(player, "adjudicate_draws", False):
                action = int(player.act_with_history(state, legal, player_rng, tracker, max_plies - plies))
            else:
                action = int(player.act(state, legal, player_rng))
            if action not in legal:
                raise ValueError(f"{type(players[state.current]).__name__} chose illegal action {action}")
        was_placement = state.phase == "placement"
        if trace:
            moves.append((state.current, state, action))
        state = encoding.apply_encoded_action(state, action)
        plies += 1
        if was_placement and state.phase == "movement" and phase2_entry is None:
            phase2_entry = plies
        if repetition_draw and state.status == "playing" and tracker.add(rules.position_signature(state)):
            end = "repetition"
            break
    winner = {"goats-win": "goat", "tigers-win": "tiger"}.get(state.status) if end == "win" else None
    return GameResult(winner, end, plies, state.goats_captured, phase2_entry, tuple(opening),
                      tuple(moves) if trace else None)


def play_match(goat, tiger, games: int, seed: int, **kwargs) -> list[GameResult]:
    """``games`` independent games; game i uses seed ``seed * 1_000_003 + i`` (so swapping the
    roles of two agents with the same ``seed`` gives paired openings)."""
    return [play_game(goat, tiger, seed=seed * 1_000_003 + i, **kwargs) for i in range(games)]


def summarize(results: Sequence[GameResult], role: str) -> dict:
    """Outcome counts and mean score (win 1 / draw 0.5 / loss 0) from ``role``'s side."""
    wins = sum(r.winner == role for r in results)
    losses = sum(r.winner is not None and r.winner != role for r in results)
    draws = len(results) - wins - losses
    n = max(1, len(results))
    return {
        "games": len(results), "wins": wins, "draws": draws, "losses": losses,
        "score": (wins + 0.5 * draws) / n,
        "plies_mean": float(np.mean([r.plies for r in results])) if results else 0.0,
        "captures_mean": float(np.mean([r.captures for r in results])) if results else 0.0,
    }
