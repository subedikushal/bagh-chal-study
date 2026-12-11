import { BOARD_SIZE, inBounds } from './board';
import { TIGER_CAPTURES_TO_WIN, TOTAL_GOATS, allLegalMoves, isLegalMove, applyMove } from './rules';
import type { GameState, Move, Position } from './types';

/**
 * Canonical encodings shared by the TypeScript game, the Python training
 * environment, and the ONNX models. Both sides must produce byte-identical
 * results for the same logical state; the JSON fixtures under /fixtures are
 * the parity contract (see scripts/generate-fixtures.ts).
 */

export const OBSERVATION_SCHEMA = 'baghchal-observation';
export const ACTION_SCHEMA = 'baghchal-action';

export const BOARD_CELLS = BOARD_SIZE * BOARD_SIZE; // 25
export const OBSERVATION_DIM = 2 * BOARD_CELLS + 4; // 54
export const ACTION_COUNT = BOARD_CELLS + BOARD_CELLS * BOARD_CELLS; // 650

export const positionIndex = (pos: Position): number => pos.row * BOARD_SIZE + pos.col;

export const indexToPosition = (index: number): Position => ({
  row: Math.floor(index / BOARD_SIZE),
  col: index % BOARD_SIZE,
});

/**
 * Observation layout (baghchal-observation), a flat 54-float vector:
 *   [0..24]   tiger occupancy, 1 when a tiger sits on the cell
 *   [25..49]  goat occupancy, 1 when a goat sits on the cell
 *   [50]      side to move: 0 = goats, 1 = tigers
 *   [51]      phase: 0 = placement, 1 = movement
 *   [52]      goats placed so far / 20
 *   [53]      goats captured so far / 5
 *
 * The vector is built by writing explicit indices in a fixed grid order, so
 * it never depends on JavaScript object property ordering.
 */
export function encodeState(state: GameState): Float32Array {
  const obs = new Float32Array(OBSERVATION_DIM);
  for (let row = 0; row < BOARD_SIZE; row += 1) {
    for (let col = 0; col < BOARD_SIZE; col += 1) {
      const id = state.occupancy[row][col];
      if (id === null) continue;
      const piece = state.pieces[id];
      const cell = positionIndex({ row, col });
      obs[piece.player === 'tiger' ? cell : BOARD_CELLS + cell] = 1;
    }
  }
  obs[2 * BOARD_CELLS] = state.current === 'tiger' ? 1 : 0;
  obs[2 * BOARD_CELLS + 1] = state.phase === 'movement' ? 1 : 0;
  obs[2 * BOARD_CELLS + 2] = state.goatsPlacedTotal / TOTAL_GOATS;
  obs[2 * BOARD_CELLS + 3] = state.goatsCaptured / TIGER_CAPTURES_TO_WIN;
  return obs;
}

/**
 * Action layout (baghchal-action), a fixed discrete space of 650 actions:
 *   0..24       goat placement onto destination cell
 *   25 + o*25 + d  piece move or tiger capture from cell o to cell d
 * where cell = row * 5 + column.
 */
export function encodeAction(move: Move): number {
  if (move.kind === 'place') return positionIndex(move.to);
  return BOARD_CELLS + positionIndex(move.from) * BOARD_CELLS + positionIndex(move.to);
}

/**
 * Decode an action id back to an engine Move. Geometry decides the kind:
 * one step (straight or diagonal) is a move; two aligned steps (straight or
 * diagonal) is a capture with the midpoint included. Whether the diagonal
 * actually exists on the board graph (parity rule) is the engine's job —
 * see applyEncodedAction / isLegalMove.
 */
export function decodeAction(actionId: number): Move {
  if (!Number.isInteger(actionId) || actionId < 0 || actionId >= ACTION_COUNT) {
    throw new Error(`Action id out of range: ${actionId}`);
  }
  if (actionId < BOARD_CELLS) {
    const pos = indexToPosition(actionId);
    return { kind: 'place', from: pos, to: pos };
  }
  const offset = actionId - BOARD_CELLS;
  const from = indexToPosition(Math.floor(offset / BOARD_CELLS));
  const to = indexToPosition(offset % BOARD_CELLS);
  const dr = Math.abs(to.row - from.row);
  const dc = Math.abs(to.col - from.col);
  // One step: straight or diagonal move.
  if (dr + dc === 1 || (dr === 1 && dc === 1)) return { kind: 'move', from, to };
  // Two aligned steps: straight or diagonal capture (midpoint included).
  if ((dr === 2 && dc === 0) || (dr === 0 && dc === 2) || (dr === 2 && dc === 2)) {
    const captured = { row: (from.row + to.row) / 2, col: (from.col + to.col) / 2 };
    return { kind: 'capture', from, to, captured };
  }
  throw new Error(`Action id does not decode to a legal geometry: ${actionId}`);
}

/** 650-entry legal-action mask: 1 where the engine accepts the action. */
export function getLegalActionMask(state: GameState): Uint8Array {
  const mask = new Uint8Array(ACTION_COUNT);
  for (const move of allLegalMoves(state)) {
    mask[encodeAction(move)] = 1;
  }
  return mask;
}

/** Sorted list of legal action ids (the set bits of the mask). */
export function getLegalActionIds(state: GameState): number[] {
  const mask = getLegalActionMask(state);
  const ids: number[] = [];
  for (let i = 0; i < ACTION_COUNT; i += 1) {
    if (mask[i] === 1) ids.push(i);
  }
  return ids;
}

/**
 * Decode, validate against the authoritative rule engine, and apply an
 * encoded action. Throws instead of mutating when the action is illegal, so
 * malformed model output can never corrupt the game state.
 */
export function applyEncodedAction(state: GameState, actionId: number): GameState {
  const move = decodeAction(actionId);
  if (!isLegalMove(state, move)) {
    throw new Error(`Encoded action ${actionId} is illegal in the current state`);
  }
  return applyMove(state, move);
}

export function isPositionIndex(index: number): boolean {
  return Number.isInteger(index) && index >= 0 && index < BOARD_CELLS && inBounds(indexToPosition(index).row, indexToPosition(index).col);
}
