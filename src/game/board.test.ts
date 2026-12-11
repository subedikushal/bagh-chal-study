import { describe, expect, it } from 'vitest';
import { ADJACENCY, BOARD_EDGES, BOARD_SIZE, isAdjacent, isJumpPath, neighborsOf, posKey } from './board';
import type { Position } from './types';

const p = (row: number, col: number): Position => ({ row, col });

describe('isAdjacent', () => {
  it('connects horizontally adjacent intersections', () => {
    expect(isAdjacent(p(0, 0), p(0, 1))).toBe(true);
    expect(isAdjacent(p(4, 3), p(4, 4))).toBe(true);
  });

  it('connects vertically adjacent intersections', () => {
    expect(isAdjacent(p(0, 0), p(1, 0))).toBe(true);
    expect(isAdjacent(p(3, 2), p(4, 2))).toBe(true);
  });

  it('connects diagonals on drawn diagonal lines', () => {
    expect(isAdjacent(p(0, 0), p(1, 1))).toBe(true);
    expect(isAdjacent(p(0, 2), p(1, 1))).toBe(true);
    expect(isAdjacent(p(2, 0), p(3, 1))).toBe(true);
    expect(isAdjacent(p(2, 4), p(3, 3))).toBe(true);
    expect(isAdjacent(p(3, 3), p(4, 4))).toBe(true);
  });

  it('does not connect diagonals without a drawn line', () => {
    expect(isAdjacent(p(0, 1), p(1, 0))).toBe(false);
    expect(isAdjacent(p(0, 1), p(1, 2))).toBe(false);
    expect(isAdjacent(p(1, 0), p(2, 1))).toBe(false);
    expect(isAdjacent(p(2, 1), p(3, 2))).toBe(false);
    expect(isAdjacent(p(3, 4), p(4, 3))).toBe(false);
  });

  it('is symmetric', () => {
    for (let r = 0; r < BOARD_SIZE; r += 1) {
      for (let c = 0; c < BOARD_SIZE; c += 1) {
        for (const n of neighborsOf(p(r, c))) {
          expect(isAdjacent(n, p(r, c))).toBe(true);
        }
      }
    }
  });

  it('does not connect non-adjacent intersections', () => {
    expect(isAdjacent(p(0, 0), p(0, 2))).toBe(false);
    expect(isAdjacent(p(0, 0), p(2, 2))).toBe(false);
    expect(isAdjacent(p(0, 0), p(4, 4))).toBe(false);
  });
});

describe('neighborsOf', () => {
  it('gives corner tigers three neighbours', () => {
    expect(neighborsOf(p(0, 0)).sort()).toEqual(
      [p(0, 1), p(1, 0), p(1, 1)].sort((a, b) => a.row - b.row || a.col - b.col),
    );
  });

  it('gives the centre eight neighbours', () => {
    expect(neighborsOf(p(2, 2))).toHaveLength(8);
  });

  it('gives edge midpoints five neighbours', () => {
    expect(neighborsOf(p(0, 2))).toHaveLength(5);
    expect(neighborsOf(p(2, 0))).toHaveLength(5);
  });
});

describe('ADJACENCY', () => {
  it('covers all 25 intersections', () => {
    expect(ADJACENCY.size).toBe(BOARD_SIZE * BOARD_SIZE);
  });

  it('is symmetric for every edge', () => {
    for (let r = 0; r < BOARD_SIZE; r += 1) {
      for (let c = 0; c < BOARD_SIZE; c += 1) {
        for (const n of ADJACENCY.get(posKey(p(r, c))) ?? []) {
          const back = ADJACENCY.get(posKey(n)) ?? [];
          expect(back.some((b) => b.row === r && b.col === c)).toBe(true);
        }
      }
    }
  });
});

describe('BOARD_EDGES', () => {
  it('contains 56 unique edges (20 horizontal + 20 vertical + 16 diagonal)', () => {
    expect(BOARD_EDGES).toHaveLength(56);
    const keys = BOARD_EDGES.map(([a, b]) => [posKey(a), posKey(b)].sort().join('|'));
    expect(new Set(keys).size).toBe(56);
  });

  it('only lists valid connections', () => {
    for (const [a, b] of BOARD_EDGES) {
      expect(isAdjacent(a, b)).toBe(true);
      expect(isAdjacent(b, a)).toBe(true);
    }
  });
});

describe('isJumpPath', () => {
  it('accepts aligned horizontal, vertical, and diagonal jumps with board edges', () => {
    expect(isJumpPath(p(0, 0), p(0, 1), p(0, 2))).toBe(true);
    expect(isJumpPath(p(0, 0), p(1, 0), p(2, 0))).toBe(true);
    expect(isJumpPath(p(0, 0), p(1, 1), p(2, 2))).toBe(true);
    expect(isJumpPath(p(0, 2), p(1, 1), p(2, 0))).toBe(true);
  });

  it('rejects jumps across a nonexistent diagonal', () => {
    expect(isJumpPath(p(1, 2), p(2, 1), p(3, 0))).toBe(false);
    expect(isJumpPath(p(0, 1), p(1, 2), p(2, 3))).toBe(false);
  });

  it('rejects non-aligned triples', () => {
    expect(isJumpPath(p(0, 0), p(0, 1), p(1, 2))).toBe(false);
    expect(isJumpPath(p(0, 0), p(1, 1), p(0, 2))).toBe(false);
  });
});
