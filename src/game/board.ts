import type { Position } from './types';

export const BOARD_SIZE = 5;

export const posKey = (p: Position): string => `${p.row},${p.col}`;

export const inBounds = (row: number, col: number): boolean =>
  row >= 0 && row < BOARD_SIZE && col >= 0 && col < BOARD_SIZE;

/**
 * Two intersections are connected when they are horizontally/vertically
 * adjacent, or diagonally adjacent with the origin on a drawn diagonal:
 * (originRow + originColumn) % 2 === 0.
 *
 * The diagonal test is symmetric: moving one step diagonally changes
 * row + col by ±2, so both endpoints agree on whether the edge exists.
 */
export function isAdjacent(a: Position, b: Position): boolean {
  const dr = Math.abs(a.row - b.row);
  const dc = Math.abs(a.col - b.col);
  if (dr + dc === 1) return true;
  if (dr === 1 && dc === 1) return (a.row + a.col) % 2 === 0;
  return false;
}

export function neighborsOf(p: Position): Position[] {
  const result: Position[] = [];
  for (let dr = -1; dr <= 1; dr += 1) {
    for (let dc = -1; dc <= 1; dc += 1) {
      if (dr === 0 && dc === 0) continue;
      const row = p.row + dr;
      const col = p.col + dc;
      if (!inBounds(row, col)) continue;
      if (isAdjacent(p, { row, col })) result.push({ row, col });
    }
  }
  return result;
}

/**
 * The board graph: every intersection mapped to its connected neighbours.
 * Both rendering and move validation use this single source of truth.
 */
export const ADJACENCY: ReadonlyMap<string, readonly Position[]> = (() => {
  const map = new Map<string, readonly Position[]>();
  for (let row = 0; row < BOARD_SIZE; row += 1) {
    for (let col = 0; col < BOARD_SIZE; col += 1) {
      map.set(posKey({ row, col }), neighborsOf({ row, col }));
    }
  }
  return map;
})();

/**
 * True when `mid` lies exactly between `a` and `c` and both board edges
 * a–mid and mid–c exist. This is the alignment test for tiger jumps.
 */
export function isJumpPath(a: Position, mid: Position, c: Position): boolean {
  return (
    mid.row === (a.row + c.row) / 2 &&
    mid.col === (a.col + c.col) / 2 &&
    isAdjacent(a, mid) &&
    isAdjacent(mid, c)
  );
}

/**
 * All unique edges of the board graph, for rendering. Each edge is listed
 * once, as a pair of positions.
 */
export const BOARD_EDGES: readonly [Position, Position][] = (() => {
  const seen = new Set<string>();
  const edges: [Position, Position][] = [];
  for (let row = 0; row < BOARD_SIZE; row += 1) {
    for (let col = 0; col < BOARD_SIZE; col += 1) {
      const p = { row, col };
      for (const q of ADJACENCY.get(posKey(p)) ?? []) {
        const key = [posKey(p), posKey(q)].sort().join('|');
        if (seen.has(key)) continue;
        seen.add(key);
        edges.push([p, q]);
      }
    }
  }
  return edges;
})();
