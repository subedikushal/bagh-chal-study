import { ADJACENCY, BOARD_SIZE, inBounds, isJumpPath, posKey } from './board';
import type { GameState, Move, Piece, Player, Position } from './types';

export const TIGER_STARTS: readonly Position[] = [
  { row: 0, col: 0 },
  { row: 0, col: 4 },
  { row: 4, col: 0 },
  { row: 4, col: 4 },
];

export const TOTAL_GOATS = 20;
export const TIGER_CAPTURES_TO_WIN = 5;

export function createInitialState(): GameState {
  const pieces: Record<string, Piece> = {};
  const occupancy: (string | null)[][] = Array.from({ length: BOARD_SIZE }, () =>
    Array<string | null>(BOARD_SIZE).fill(null),
  );
  TIGER_STARTS.forEach((pos, i) => {
    const id = `tiger-${i}`;
    pieces[id] = { id, player: 'tiger', row: pos.row, col: pos.col };
    occupancy[pos.row][pos.col] = id;
  });
  return {
    pieces,
    occupancy,
    current: 'goat',
    phase: 'placement',
    goatsPlacedTotal: 0,
    goatsCaptured: 0,
    status: 'playing',
    lastMove: null,
    moveNumber: 0,
  };
}

/** Goats waiting to be placed (captured goats return to the reserve). */
export function goatsInReserve(state: GameState): number {
  return TOTAL_GOATS - state.goatsPlacedTotal + state.goatsCaptured;
}

export function pieceAt(state: GameState, pos: Position): Piece | null {
  const id = state.occupancy[pos.row]?.[pos.col];
  return id ? state.pieces[id] : null;
}

/**
 * Legal moves for the piece at `from`, when it belongs to the player whose
 * turn it is. Returns [] for the opponent's pieces, empty intersections,
 * and finished games.
 */
export function legalMovesFor(state: GameState, from: Position): Move[] {
  if (state.status !== 'playing') return [];
  const piece = pieceAt(state, from);
  if (!piece || piece.player !== state.current) return [];
  return movesForPiece(state, from, piece);
}

export function movesForPiece(state: GameState, from: Position, piece: Piece): Move[] {
  const moves: Move[] = [];
  for (const n of ADJACENCY.get(posKey(from)) ?? []) {
    if (state.occupancy[n.row][n.col] === null) {
      moves.push({ kind: 'move', from, to: n });
    }
  }
  if (piece.player === 'tiger') {
    for (const n of ADJACENCY.get(posKey(from)) ?? []) {
      const midId = state.occupancy[n.row][n.col];
      if (midId === null || state.pieces[midId].player !== 'goat') continue;
      const to = {
        row: from.row + 2 * (n.row - from.row),
        col: from.col + 2 * (n.col - from.col),
      };
      if (!inBounds(to.row, to.col)) continue;
      if (state.occupancy[to.row][to.col] !== null) continue;
      if (!isJumpPath(from, n, to)) continue;
      moves.push({ kind: 'capture', from, to, captured: n });
    }
  } else if (state.phase !== 'movement') {
    // Placed goats cannot move during the placement phase.
    return [];
  }
  return moves;
}

/**
 * Every legal move for the player whose turn it is: goat placements while it
 * is the goats' placement turn, otherwise the moves/captures of all of the
 * current player's pieces. Returns [] for finished games.
 */
export function allLegalMoves(state: GameState): Move[] {
  if (state.status !== 'playing') return [];
  const moves: Move[] = [];
  if (state.phase === 'placement' && state.current === 'goat') {
    for (let row = 0; row < BOARD_SIZE; row += 1) {
      for (let col = 0; col < BOARD_SIZE; col += 1) {
        if (state.occupancy[row][col] === null) {
          const pos = { row, col };
          moves.push({ kind: 'place', from: pos, to: pos });
        }
      }
    }
    return moves;
  }
  for (let row = 0; row < BOARD_SIZE; row += 1) {
    for (let col = 0; col < BOARD_SIZE; col += 1) {
      moves.push(...legalMovesFor(state, { row, col }));
    }
  }
  return moves;
}

/** True when every tiger has neither a legal move nor a legal capture. */
export function allTigersTrapped(state: GameState): boolean {
  const tigers = Object.values(state.pieces).filter((p) => p.player === 'tiger');
  if (tigers.length === 0) return true;
  return tigers.every(
    (t) => movesForPiece(state, { row: t.row, col: t.col }, t).length === 0,
  );
}

/**
 * A canonical string for the position: the player occupancy grid (T/g/.) plus
 * the side to move and the capture count. It deliberately ignores piece ids,
 * so the same placement reached by any move order hashes identically — which
 * is what repetition detection needs. The capture count matters because it
 * changes the goat reserve (goatsPlacedTotal = goats on board + captured), so
 * a tiger legitimately shuttling back and forth to capture is not a repeated
 * position.
 */
export function positionSignature(state: GameState): string {
  let grid = '';
  for (let row = 0; row < BOARD_SIZE; row += 1) {
    for (let col = 0; col < BOARD_SIZE; col += 1) {
      const id = state.occupancy[row][col];
      grid += id === null ? '.' : state.pieces[id].player === 'tiger' ? 'T' : 'g';
    }
  }
  return `${state.current}|${state.goatsCaptured}|${grid}`;
}

/**
 * True when `state`'s position has already occurred `threshold - 1` times in
 * `priorStates` (i.e. this occurrence would be the `threshold`-th). Used for
 * the threefold-repetition draw rule.
 */
export function isRepeatedPosition(
  state: GameState,
  priorStates: readonly GameState[],
  threshold = 3,
): boolean {
  const sig = positionSignature(state);
  let count = 1; // the state itself
  for (const s of priorStates) {
    if (positionSignature(s) === sig) count += 1;
  }
  return count >= threshold;
}

export function isLegalMove(state: GameState, move: Move): boolean {
  if (state.status !== 'playing') return false;
  const { kind, from, to } = move;
  if (!inBounds(to.row, to.col)) return false;
  if (state.occupancy[to.row][to.col] !== null) return false;

  if (kind === 'place') {
    return state.phase === 'placement' && state.current === 'goat';
  }

  const piece = pieceAt(state, from);
  if (!piece || piece.player !== state.current) return false;

  if (kind === 'move') {
    if (piece.player === 'goat' && state.phase !== 'movement') return false;
    return (ADJACENCY.get(posKey(from)) ?? []).some(
      (n) => n.row === to.row && n.col === to.col,
    );
  }

  // kind === 'capture'
  if (piece.player !== 'tiger') return false;
  const mid = { row: (from.row + to.row) / 2, col: (from.col + to.col) / 2 };
  if (!Number.isInteger(mid.row) || !Number.isInteger(mid.col)) return false;
  if (!isJumpPath(from, mid, to)) return false;
  const midPiece = pieceAt(state, mid);
  return midPiece !== null && midPiece.player === 'goat';
}

/**
 * Apply a legal move and return the next state. The input state is never
 * mutated. Throws on illegal moves so tests can assert loudly.
 */
export function applyMove(state: GameState, move: Move): GameState {
  if (!isLegalMove(state, move)) {
    throw new Error(`Illegal move: ${JSON.stringify(move)}`);
  }

  const pieces: Record<string, Piece> = { ...state.pieces };
  const occupancy = state.occupancy.map((row) => [...row]);
  let { goatsPlacedTotal, goatsCaptured, phase } = state;

  if (move.kind === 'place') {
    const id = `goat-${goatsPlacedTotal}`;
    pieces[id] = { id, player: 'goat', row: move.to.row, col: move.to.col };
    occupancy[move.to.row][move.to.col] = id;
    goatsPlacedTotal += 1;
    if (goatsPlacedTotal >= TOTAL_GOATS) phase = 'movement';
  } else {
    const id = occupancy[move.from.row][move.from.col] as string;
    pieces[id] = { ...pieces[id], row: move.to.row, col: move.to.col };
    occupancy[move.from.row][move.from.col] = null;
    occupancy[move.to.row][move.to.col] = id;
    if (move.kind === 'capture' && move.captured) {
      const capturedId = occupancy[move.captured.row][move.captured.col] as string;
      delete pieces[capturedId];
      occupancy[move.captured.row][move.captured.col] = null;
      goatsCaptured += 1;
    }
  }

  const current: Player = state.current === 'goat' ? 'tiger' : 'goat';

  const next: GameState = {
    pieces,
    occupancy,
    current,
    phase,
    goatsPlacedTotal,
    goatsCaptured,
    status: 'playing',
    lastMove: move,
    moveNumber: state.moveNumber + 1,
  };

  if (goatsCaptured >= TIGER_CAPTURES_TO_WIN) {
    next.status = 'tigers-win';
  } else if (allTigersTrapped(next)) {
    next.status = 'goats-win';
  } else if (allLegalMoves(next).length === 0) {
    // The side to move has no legal move and no win condition was met. The
    // tiger stall is already a goat win above, so this is a goat stall: the
    // goats are fully blocked and the game cannot continue.
    next.status = 'draw';
  }

  return next;
}
