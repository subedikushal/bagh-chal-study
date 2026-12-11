import { BOARD_SIZE } from './board';
import type { Move, Player, Position } from './types';

const COLUMN_LETTERS = 'ABCDE';

/** Short name of a point: the column letter A–E, then the row number 1–5 counted from the top (row 0 is "1"). */
export function pointName(pos: Position): string {
  if (pos.row < 0 || pos.row >= BOARD_SIZE || pos.col < 0 || pos.col >= BOARD_SIZE) {
    throw new RangeError(`Position (${pos.row}, ${pos.col}) is off the board`);
  }
  return `${COLUMN_LETTERS[pos.col]}${pos.row + 1}`;
}

/**
 * One-line description of a move, for the review bar: "Goat placed on C3",
 * "Tiger B2 → B3" or "Tiger B2 → D4, captured C3". `player` is the side that made the move.
 */
export function describeMove(move: Move, player: Player): string {
  const side = player === 'tiger' ? 'Tiger' : 'Goat';
  if (move.kind === 'place') return `${side} placed on ${pointName(move.to)}`;
  const path = `${side} ${pointName(move.from)} → ${pointName(move.to)}`;
  if (move.kind === 'capture' && move.captured) {
    return `${path}, captured ${pointName(move.captured)}`;
  }
  return path;
}

/** Compact label for the collapsible move list, e.g. "B1", "A1→B2", or "A1×C1". */
export function shortMove(move: Move): string {
  if (move.kind === 'place') return pointName(move.to);
  const sep = move.kind === 'capture' ? '×' : '→';
  return `${pointName(move.from)}${sep}${pointName(move.to)}`;
}
