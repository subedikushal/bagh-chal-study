import { posKey } from './board';
import { isRepeatedPosition, legalMovesFor, movesForPiece, positionSignature } from './rules';
import type { GameState } from './types';

/** Keys (`"row,col"`) of all tigers that currently have zero legal moves. */
export function trappedTigerKeys(state: GameState): Set<string> {
  const keys = new Set<string>();
  for (const piece of Object.values(state.pieces)) {
    if (piece.player !== 'tiger') continue;
    if (movesForPiece(state, { row: piece.row, col: piece.col }, piece).length === 0) {
      keys.add(posKey(piece));
    }
  }
  return keys;
}

/**
 * Keys (`"row,col"`) of the current player's pieces that can be selected on this turn.
 * Returns an empty set when the game is over or during goat placement (where empty
 * intersections—not existing goats—are clicked).
 */
export function selectableKeys(state: GameState): Set<string> {
  const keys = new Set<string>();
  if (state.status !== 'playing') return keys;
  if (state.phase === 'placement' && state.current === 'goat') return keys;
  for (const piece of Object.values(state.pieces)) {
    if (piece.player !== state.current) continue;
    if (legalMovesFor(state, { row: piece.row, col: piece.col }).length > 0) {
      keys.add(posKey(piece));
    }
  }
  return keys;
}

/** Total occurrences of `state`'s canonical position, counting `state` itself plus `priorStates`. */
export function repetitionCount(state: GameState, priorStates: readonly GameState[]): number {
  const sig = positionSignature(state);
  let count = 1;
  for (const prior of priorStates) {
    if (positionSignature(prior) === sig) count += 1;
  }
  return count;
}

/** Returns whether a drawn game ended by threefold repetition or a goat stall. */
export function drawReason(
  state: GameState,
  priorStates: readonly GameState[],
): 'repetition' | 'stall' | null {
  if (state.status !== 'draw') return null;
  return isRepeatedPosition(state, priorStates, 3) ? 'repetition' : 'stall';
}
