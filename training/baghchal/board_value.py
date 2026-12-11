"""Competitive board potential. Values in this module use the goats' perspective."""

from . import rules, safe_mask
from .rules import GameState, Move

IMMINENT_WIN = 0.90
#: Share of one capture that a jump threat costs the goats: when they can block it cleanly on their turn, and when not.
BLOCKABLE_THREAT = 0.25
UNBLOCKABLE_THREAT = 0.65


def tiger_routes(state: GameState) -> list[list[Move]]:
    return [rules._moves_for_piece(state, p[1:], p) for p in state.pieces.values() if p[0] == "tiger"]


def _clean_block(state: GameState, routes: list[Move]) -> bool:
    # A placement can remove existing routes only at their shared landing point.
    # It opens a new jump only if a tiger can jump the blocking piece itself.
    if not routes:
        return False
    landing = routes[0].to
    return all(move.to == landing for move in routes) and not safe_mask.is_goat_capturable(state, landing)


def _position_score(state: GameState, routes: list[list[Move]], jumps: list[Move],
                    strength: float, safe_goat_weight: float) -> float:
    exits = [len(options) for options in routes]
    herd = state.goats_placed_total - state.goats_captured - len({move.captured for move in jumps})
    local = 1 - sum(min(count, 4) for count in exits) / 16
    freest = 1 - max(exits) / 8
    confinement = 0.70 * local + 0.30 * freest
    return ((1 + strength) * (0.25 * exits.count(0) / 4 + 0.15 * confinement
                              + safe_goat_weight * herd / rules.TOTAL_GOATS)
            - (0.16 + 0.04 * strength) * state.goats_captured)


def _movement_leaf(state: GameState, safe_goat_weight: float) -> tuple[float, bool]:
    """Static value after one legal reply and whether any tiger has a jump there."""
    if state.status != "playing":
        return {"goats-win": 1.0, "tigers-win": -1.0, "draw": 0.0}[state.status], False
    routes = tiger_routes(state)
    jumps = [m for options in routes for m in options if m.kind == "capture"]
    score = _position_score(state, routes, jumps, 0.0, safe_goat_weight)
    if jumps:
        if state.current == "tiger" and state.goats_captured == rules.TIGER_CAPTURES_TO_WIN - 1:
            return -IMMINENT_WIN, True
        score -= 0.16 * (UNBLOCKABLE_THREAT if state.current == "tiger" else BLOCKABLE_THREAT)
    return score, bool(jumps)


def tactical_goat_value(state: GameState, routes: list[list[Move]], strength: float,
                        safe_goat_weight: float) -> float:
    all_routes = [move for options in routes for move in options]
    jumps = [move for move in all_routes if move.kind == "capture"]
    goats_turn = state.current == "goat"
    last_capture = state.goats_captured == rules.TIGER_CAPTURES_TO_WIN - 1
    if not goats_turn and jumps and last_capture:
        return -IMMINENT_WIN

    reply_score = None
    if state.phase == "placement":
        if goats_turn and _clean_block(state, all_routes):
            return IMMINENT_WIN
        can_defend = goats_turn and _clean_block(state, jumps)
    else:
        moves = rules.all_legal_moves(state) if goats_turn else all_routes
        replies = [_movement_leaf(rules.apply_move(state, move), safe_goat_weight) for move in moves]
        # A live state produced by the engine always has a legal move.
        reply_score = (max if goats_turn else min)(value for value, _ in replies)
        if goats_turn and reply_score == 1.0:
            return IMMINENT_WIN
        can_defend = goats_turn and any(not threatened for _, threatened in replies)
        if goats_turn and last_capture and not can_defend:
            return -IMMINENT_WIN

    score = _position_score(state, routes, jumps, strength, safe_goat_weight)
    if jumps:
        if last_capture and not can_defend:
            return -IMMINENT_WIN
        score -= (0.16 + 0.04 * strength) * (BLOCKABLE_THREAT if can_defend else UNBLOCKABLE_THREAT)
    if reply_score is None:
        return score
    return (score + reply_score) / 2
