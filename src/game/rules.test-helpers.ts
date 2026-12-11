import { legalMovesFor } from './rules';
import type { GameState, Move, Position } from './types';

const p = (row: number, col: number): Position => ({ row, col });

/** A plain (non-capture) tiger move; used to script alternating turns. */
export function anyTigerMove(state: GameState): Move {
  for (const piece of Object.values(state.pieces)) {
    if (piece.player !== 'tiger') continue;
    const moves = legalMovesFor(state, p(piece.row, piece.col)).filter((m) => m.kind === 'move');
    if (moves.length > 0) return moves[0];
  }
  throw new Error('no legal tiger move');
}
