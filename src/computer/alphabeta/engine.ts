import { BOARD_SIZE } from '../../game/board';
import type { GameState } from '../../game/types';

/**
 * A compact rules engine for search, mirroring `native/baghchal.cpp` (which is differential-tested against the Python
 * engine, which in turn shares the JSON fixtures with the TypeScript game). Cells are `row * 5 + col`; occupancy holds
 * 0 (empty), 1 (tiger) or 2 (goat); the side to move is 0 (goats) or 1 (tigers). Action ids follow the canonical
 * encoding: placement = destination cell, move or capture = `25 + from * 25 + to`.
 */

export const CELLS = BOARD_SIZE * BOARD_SIZE;
export const WIN_SCORE = 100_000;

export const EMPTY = 0;
export const TIGER = 1;
export const GOAT = 2;

/** Status codes of a position: 0 playing, 1 tigers win, 2 goats win, 3 draw (the side to move has no legal move). */
export type StatusCode = 0 | 1 | 2 | 3;

export interface Packed {
  occ: Int8Array;
  side: 0 | 1;
  placed: number;
  captured: number;
}

const adjacent = (r1: number, c1: number, r2: number, c2: number): boolean => {
  const dr = Math.abs(r1 - r2);
  const dc = Math.abs(c1 - c2);
  if (dr + dc === 1) return true;
  if (dr === 1 && dc === 1) return (r1 + c1) % 2 === 0;
  return false;
};

const ADJ: number[][] = Array.from({ length: CELLS }, (_, i) => {
  const r = Math.floor(i / BOARD_SIZE);
  const c = i % BOARD_SIZE;
  const out: number[] = [];
  for (let dr = -1; dr <= 1; dr += 1) {
    for (let dc = -1; dc <= 1; dc += 1) {
      if (dr === 0 && dc === 0) continue;
      const nr = r + dr;
      const nc = c + dc;
      if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) continue;
      if (adjacent(r, c, nr, nc)) out.push(nr * BOARD_SIZE + nc);
    }
  }
  return out;
});

/** Landing cell of a tiger on `from` jumping over the neighbour `mid`, or -1 when it would leave the board. */
const LANDING: Int8Array = (() => {
  const table = new Int8Array(CELLS * CELLS).fill(-1);
  for (let from = 0; from < CELLS; from += 1) {
    for (const mid of ADJ[from]) {
      const fr = Math.floor(from / BOARD_SIZE);
      const fc = from % BOARD_SIZE;
      const tr = 2 * Math.floor(mid / BOARD_SIZE) - fr;
      const tc = 2 * (mid % BOARD_SIZE) - fc;
      if (tr >= 0 && tr < BOARD_SIZE && tc >= 0 && tc < BOARD_SIZE) table[from * CELLS + mid] = tr * BOARD_SIZE + tc;
    }
  }
  return table;
})();

export function pack(state: GameState): Packed {
  const occ = new Int8Array(CELLS);
  for (let row = 0; row < BOARD_SIZE; row += 1) {
    for (let col = 0; col < BOARD_SIZE; col += 1) {
      const id = state.occupancy[row][col];
      if (id !== null) occ[row * BOARD_SIZE + col] = state.pieces[id].player === 'tiger' ? TIGER : GOAT;
    }
  }
  return {
    occ,
    side: state.current === 'tiger' ? 1 : 0,
    placed: state.goatsPlacedTotal,
    captured: state.goatsCaptured,
  };
}

/** Writes the legal action ids of `s` into `out` and returns how many there are (unsorted). */
export function legalMoves(s: Packed, out: Int32Array): number {
  let n = 0;
  const { occ } = s;
  if (s.side === 0) {
    if (s.placed < 20) {
      for (let i = 0; i < CELLS; i += 1) if (occ[i] === EMPTY) out[n++] = i;
    } else {
      for (let from = 0; from < CELLS; from += 1) {
        if (occ[from] !== GOAT) continue;
        for (const to of ADJ[from]) if (occ[to] === EMPTY) out[n++] = CELLS + from * CELLS + to;
      }
    }
  } else {
    for (let from = 0; from < CELLS; from += 1) {
      if (occ[from] !== TIGER) continue;
      for (const mid of ADJ[from]) {
        if (occ[mid] === EMPTY) out[n++] = CELLS + from * CELLS + mid;
        else if (occ[mid] === GOAT) {
          const to = LANDING[from * CELLS + mid];
          if (to >= 0 && occ[to] === EMPTY) out[n++] = CELLS + from * CELLS + to;
        }
      }
    }
  }
  return n;
}

export function applyMove(s: Packed, action: number): Packed {
  const occ = s.occ.slice();
  let { placed, captured } = s;
  if (action < CELLS) {
    occ[action] = GOAT;
    placed += 1;
  } else {
    const from = Math.floor((action - CELLS) / CELLS);
    const to = (action - CELLS) % CELLS;
    occ[to] = occ[from];
    occ[from] = EMPTY;
    const fr = Math.floor(from / BOARD_SIZE);
    const fc = from % BOARD_SIZE;
    const tr = Math.floor(to / BOARD_SIZE);
    const tc = to % BOARD_SIZE;
    if (Math.abs(tr - fr) === 2 || Math.abs(tc - fc) === 2) {
      occ[((fr + tr) / 2) * BOARD_SIZE + (fc + tc) / 2] = EMPTY;
      captured += 1;
    }
  }
  return { occ, side: s.side === 0 ? 1 : 0, placed, captured };
}

const tigerCanMove = (occ: Int8Array, from: number): boolean => {
  for (const mid of ADJ[from]) {
    if (occ[mid] === EMPTY) return true;
    if (occ[mid] === GOAT) {
      const to = LANDING[from * CELLS + mid];
      if (to >= 0 && occ[to] === EMPTY) return true;
    }
  }
  return false;
};

const allTigersTrapped = (occ: Int8Array): boolean => {
  for (let from = 0; from < CELLS; from += 1) if (occ[from] === TIGER && tigerCanMove(occ, from)) return false;
  return true;
};

const SCRATCH = new Int32Array(700);

export function status(s: Packed): StatusCode {
  if (s.captured >= 5) return 1;
  if (allTigersTrapped(s.occ)) return 2;
  return legalMoves(s, SCRATCH) === 0 ? 3 : 0;
}

/** Static evaluation from the tigers' point of view (captures, mobility, trapped tigers, hanging goats). */
export function evalTiger(s: Packed): number {
  const { occ } = s;
  let mobility = 0;
  let trapped = 0;
  let hanging = 0;
  const hit = new Uint8Array(CELLS);
  for (let from = 0; from < CELLS; from += 1) {
    if (occ[from] !== TIGER) continue;
    let moves = 0;
    for (const mid of ADJ[from]) {
      if (occ[mid] === EMPTY) moves += 1;
      else if (occ[mid] === GOAT) {
        const to = LANDING[from * CELLS + mid];
        if (to >= 0 && occ[to] === EMPTY) {
          moves += 1;
          if (!hit[mid]) {
            hit[mid] = 1;
            hanging += 1;
          }
        }
      }
    }
    mobility += moves;
    if (moves === 0) trapped += 1;
  }
  return 120 * s.captured + 4 * mobility - 60 * trapped + 25 * hanging;
}
