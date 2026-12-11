import { BOARD_SIZE } from './board';
import type { GameStatus, GameState, Move, Piece, Phase, Player, Position } from './types';

/**
 * JSON-safe records for the cross-language fixtures under /fixtures. The
 * Python training package mirrors these shapes exactly (training/encoding.py);
 * the fixtures are the parity contract between the two engines.
 */

export interface StateRecord {
  pieces: Array<{ id: string; player: Player; row: number; col: number }>;
  current: Player;
  phase: Phase;
  goatsPlacedTotal: number;
  goatsCaptured: number;
  status: GameStatus;
}

export interface MoveRecord {
  kind: 'place' | 'move' | 'capture';
  from: Position;
  to: Position;
  captured?: Position;
}

const idSort = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);

export function stateToRecord(state: GameState): StateRecord {
  return {
    // Sorted by id so the JSON is deterministic regardless of object order.
    pieces: Object.values(state.pieces)
      .sort((a, b) => idSort(a.id, b.id))
      .map(({ id, player, row, col }) => ({ id, player, row, col })),
    current: state.current,
    phase: state.phase,
    goatsPlacedTotal: state.goatsPlacedTotal,
    goatsCaptured: state.goatsCaptured,
    status: state.status,
  };
}

export function stateFromRecord(rec: StateRecord): GameState {
  const occupancy: (string | null)[][] = Array.from({ length: BOARD_SIZE }, () =>
    Array<string | null>(BOARD_SIZE).fill(null),
  );
  const pieces: Record<string, Piece> = {};
  for (const p of rec.pieces) {
    pieces[p.id] = { id: p.id, player: p.player, row: p.row, col: p.col };
    occupancy[p.row][p.col] = p.id;
  }
  return {
    pieces,
    occupancy,
    current: rec.current,
    phase: rec.phase,
    goatsPlacedTotal: rec.goatsPlacedTotal,
    goatsCaptured: rec.goatsCaptured,
    status: rec.status,
    lastMove: null,
    moveNumber: 0,
  };
}

export function moveToRecord(move: Move): MoveRecord {
  const rec: MoveRecord = { kind: move.kind, from: move.from, to: move.to };
  if (move.captured) rec.captured = move.captured;
  return rec;
}

export function moveFromRecord(rec: MoveRecord): Move {
  const move: Move = { kind: rec.kind, from: rec.from, to: rec.to };
  if (rec.captured) move.captured = rec.captured;
  return move;
}
