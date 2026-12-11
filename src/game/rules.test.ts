import { describe, expect, it } from 'vitest';
import { BOARD_SIZE } from './board';
import { createGame, gameReducer } from './reducer';
import { anyTigerMove } from './rules.test-helpers';
import {
  TIGER_STARTS,
  allTigersTrapped,
  applyMove,
  createInitialState,
  goatsInReserve,
  isLegalMove,
  legalMovesFor,
} from './rules';
import type { GameState, Phase, Piece, Player, Position } from './types';

const p = (row: number, col: number): Position => ({ row, col });

/**
 * Build an arbitrary (not necessarily reachable) state for positional rule
 * checks: tigers and goats at the given intersections.
 */
function buildState(opts: {
  tigers?: Position[];
  goats?: Position[];
  current?: Player;
  captured?: number;
  phase?: Phase;
}): GameState {
  const base = createInitialState();
  const occupancy = base.occupancy.map((row) => [...row]);
  const pieces: Record<string, Piece> = {};
  const tigers = opts.tigers ?? TIGER_STARTS;
  tigers.forEach((pos, i) => {
    const id = `tiger-${i}`;
    pieces[id] = { id, player: 'tiger', row: pos.row, col: pos.col };
    occupancy[pos.row][pos.col] = id;
  });
  const goats = opts.goats ?? [];
  goats.forEach((pos, i) => {
    const id = `goat-${i}`;
    pieces[id] = { id, player: 'goat', row: pos.row, col: pos.col };
    occupancy[pos.row][pos.col] = id;
  });
  return {
    ...base,
    pieces,
    occupancy,
    phase: opts.phase ?? 'movement',
    current: opts.current ?? 'goat',
    goatsPlacedTotal: Math.max(goats.length, 20),
    goatsCaptured: opts.captured ?? 0,
  };
}

function emptyPositions(state: GameState): Position[] {
  const out: Position[] = [];
  for (let row = 0; row < BOARD_SIZE; row += 1) {
    for (let col = 0; col < BOARD_SIZE; col += 1) {
      if (state.occupancy[row][col] === null) out.push(p(row, col));
    }
  }
  return out;
}

/** Play one goat placement followed by one tiger move. */
function playRound(state: GameState, goatPos?: Position): GameState {
  const pos = goatPos ?? emptyPositions(state)[0];
  let next = applyMove(state, { kind: 'place', from: pos, to: pos });
  next = applyMove(next, anyTigerMove(next));
  return next;
}

describe('initial state', () => {
  it('places the four tigers at the four corners', () => {
    const state = createInitialState();
    expect(state.occupancy[0][0]).toBe('tiger-0');
    expect(state.occupancy[0][4]).toBe('tiger-1');
    expect(state.occupancy[4][0]).toBe('tiger-2');
    expect(state.occupancy[4][4]).toBe('tiger-3');
    expect(Object.values(state.pieces).filter((x) => x.player === 'tiger')).toHaveLength(4);
    expect(Object.values(state.pieces).filter((x) => x.player === 'goat')).toHaveLength(0);
  });

  it('gives the first turn to the goats', () => {
    expect(createInitialState().current).toBe('goat');
  });

  it('starts in the placement phase with all goats in reserve', () => {
    const state = createInitialState();
    expect(state.phase).toBe('placement');
    expect(state.goatsPlacedTotal).toBe(0);
    expect(goatsInReserve(state)).toBe(20);
  });
});

describe('goat placement', () => {
  it('allows placement only on empty intersections', () => {
    const state = createInitialState();
    expect(isLegalMove(state, { kind: 'place', from: p(1, 1), to: p(1, 1) })).toBe(true);
    // occupied by a tiger
    expect(isLegalMove(state, { kind: 'place', from: p(0, 0), to: p(0, 0) })).toBe(false);
  });

  it('allows placement only on the goat turn', () => {
    const afterPlace = applyMove(createInitialState(), {
      kind: 'place',
      from: p(1, 1),
      to: p(1, 1),
    });
    expect(afterPlace.current).toBe('tiger');
    expect(
      isLegalMove(afterPlace, { kind: 'place', from: p(1, 2), to: p(1, 2) }),
    ).toBe(false);
  });

  it('does not let placed goats move during the placement phase', () => {
    let state = applyMove(createInitialState(), {
      kind: 'place',
      from: p(2, 2),
      to: p(2, 2),
    });
    state = applyMove(state, anyTigerMove(state));
    expect(state.phase).toBe('placement');
    expect(legalMovesFor(state, p(2, 2))).toEqual([]);
    expect(
      isLegalMove(state, { kind: 'move', from: p(2, 2), to: p(2, 1) }),
    ).toBe(false);
  });

  it('switches to the movement phase only after twenty total placements', () => {
    let state = createInitialState();
    for (let i = 0; i < 19; i += 1) state = playRound(state);
    expect(state.goatsPlacedTotal).toBe(19);
    expect(state.phase).toBe('placement');
    state = applyMove(state, {
      kind: 'place',
      from: emptyPositions(state)[0],
      to: emptyPositions(state)[0],
    });
    expect(state.goatsPlacedTotal).toBe(20);
    expect(state.phase).toBe('movement');
  });

  it('returns captured goats to the reserve', () => {
    const state = buildState({ goats: [p(0, 1)], current: 'tiger', captured: 1 });
    expect(goatsInReserve(state)).toBe(1);
    const after = applyMove(state, {
      kind: 'capture',
      from: p(0, 0),
      to: p(0, 2),
      captured: p(0, 1),
    });
    expect(goatsInReserve(after)).toBe(2);
  });
});

describe('goat movement', () => {
  it('moves only to connected adjacent empty intersections', () => {
    const state = buildState({ goats: [p(2, 2)] });
    const dests = legalMovesFor(state, p(2, 2))
      .map((m) => `${m.to.row},${m.to.col}`)
      .sort();
    expect(dests).toEqual(
      ['1,1', '1,2', '1,3', '2,1', '2,3', '3,1', '3,2', '3,3'].sort(),
    );
  });

  it('respects missing diagonal connections', () => {
    const state = buildState({ goats: [p(0, 1)] });
    const dests = legalMovesFor(state, p(0, 1))
      .map((m) => `${m.to.row},${m.to.col}`)
      .sort();
    // (0,1) connects only to (0,0) [tiger], (0,2), and (1,1)
    expect(dests).toEqual(['0,2', '1,1']);
  });

  it('cannot move onto an occupied intersection', () => {
    const state = buildState({ goats: [p(2, 2), p(2, 1)] });
    const dests = legalMovesFor(state, p(2, 2)).map((m) => `${m.to.row},${m.to.col}`);
    expect(dests).not.toContain('2,1');
  });
});

describe('tiger movement', () => {
  it('moves only along valid board connections', () => {
    const state = applyMove(createInitialState(), {
      kind: 'place',
      from: p(2, 2),
      to: p(2, 2),
    });
    const dests = legalMovesFor(state, p(0, 0))
      .map((m) => `${m.to.row},${m.to.col}`)
      .sort();
    expect(dests).toEqual(['0,1', '1,0', '1,1']);
  });

  it('cannot move along a nonexistent diagonal', () => {
    let state = applyMove(createInitialState(), {
      kind: 'place',
      from: p(2, 2),
      to: p(2, 2),
    });
    state = applyMove(state, { kind: 'move', from: p(0, 0), to: p(0, 1) });
    // Place another goat so it is the tiger's turn again.
    state = applyMove(state, { kind: 'place', from: p(2, 1), to: p(2, 1) });
    const dests = legalMovesFor(state, p(0, 1))
      .map((m) => `${m.to.row},${m.to.col}`)
      .sort();
    expect(dests).toEqual(['0,0', '0,2', '1,1']);
    expect(dests).not.toContain('1,0');
  });
});

describe('tiger captures', () => {
  it('captures a goat with a horizontal jump', () => {
    const state = buildState({ goats: [p(0, 1)], current: 'tiger' });
    const capture = legalMovesFor(state, p(0, 0)).find((m) => m.kind === 'capture');
    expect(capture).toEqual({
      kind: 'capture',
      from: p(0, 0),
      to: p(0, 2),
      captured: p(0, 1),
    });
    const after = applyMove(state, capture!);
    expect(after.occupancy[0][2]).toBe('tiger-0');
    expect(after.occupancy[0][1]).toBeNull();
    expect(after.goatsCaptured).toBe(1);
  });

  it('captures a goat with a vertical jump', () => {
    const state = buildState({ goats: [p(1, 0)], current: 'tiger' });
    const capture = legalMovesFor(state, p(0, 0)).find((m) => m.kind === 'capture');
    expect(capture?.to).toEqual(p(2, 0));
    const after = applyMove(state, capture!);
    expect(after.occupancy[2][0]).toBe('tiger-0');
    expect(after.occupancy[1][0]).toBeNull();
  });

  it('captures a goat with a diagonal jump', () => {
    const state = buildState({ goats: [p(1, 1)], current: 'tiger' });
    const capture = legalMovesFor(state, p(0, 0)).find((m) => m.kind === 'capture');
    expect(capture?.to).toEqual(p(2, 2));
    const after = applyMove(state, capture!);
    expect(after.occupancy[2][2]).toBe('tiger-0');
    expect(after.occupancy[1][1]).toBeNull();
  });

  it('cannot jump across a nonexistent diagonal', () => {
    const state = buildState({
      tigers: [p(1, 2), p(0, 4), p(4, 0), p(4, 4)],
      goats: [p(2, 1)],
      current: 'tiger',
    });
    expect(legalMovesFor(state, p(1, 2)).filter((m) => m.kind === 'capture')).toEqual([]);
    expect(
      isLegalMove(state, { kind: 'capture', from: p(1, 2), to: p(3, 0), captured: p(2, 1) }),
    ).toBe(false);
  });

  it('cannot jump over another tiger', () => {
    const state = buildState({
      tigers: [p(0, 0), p(1, 1), p(0, 4), p(4, 0)],
      current: 'tiger',
    });
    expect(legalMovesFor(state, p(0, 0)).filter((m) => m.kind === 'capture')).toEqual([]);
    expect(
      isLegalMove(state, { kind: 'capture', from: p(0, 0), to: p(2, 2), captured: p(1, 1) }),
    ).toBe(false);
  });

  it('cannot land on an occupied intersection', () => {
    const state = buildState({ goats: [p(0, 1), p(0, 2)], current: 'tiger' });
    expect(legalMovesFor(state, p(0, 0)).filter((m) => m.kind === 'capture')).toEqual([]);
    expect(isLegalMove(state, { kind: 'move', from: p(0, 0), to: p(0, 1) })).toBe(false);
  });

  it('removes the captured goat from the board', () => {
    const state = buildState({ goats: [p(0, 1)], current: 'tiger' });
    const before = Object.keys(state.pieces).length;
    const after = applyMove(state, {
      kind: 'capture',
      from: p(0, 0),
      to: p(0, 2),
      captured: p(0, 1),
    });
    expect(Object.keys(after.pieces)).toHaveLength(before - 1);
    expect(after.occupancy[0][1]).toBeNull();
    expect(after.goatsCaptured).toBe(1);
  });

  it('allows at most one capture per turn', () => {
    const state = buildState({ goats: [p(0, 1), p(2, 2)], current: 'tiger' });
    const after = applyMove(state, {
      kind: 'capture',
      from: p(0, 0),
      to: p(0, 2),
      captured: p(0, 1),
    });
    expect(after.current).toBe('goat');
    // The tiger may not capture again before the goats have moved.
    expect(
      isLegalMove(after, { kind: 'capture', from: p(0, 2), to: p(0, 4), captured: p(0, 3) }),
    ).toBe(false);
  });

  it('is optional: a tiger may move instead of capturing', () => {
    const state = buildState({ goats: [p(0, 1)], current: 'tiger' });
    const moves = legalMovesFor(state, p(0, 0)).filter((m) => m.kind === 'move');
    expect(moves.length).toBeGreaterThan(0);
    const after = applyMove(state, moves[0]);
    expect(after.goatsCaptured).toBe(0);
  });
});

describe('winning conditions', () => {
  it('lets the tigers win immediately after the fifth capture', () => {
    const state = buildState({ goats: [p(0, 1)], current: 'tiger', captured: 4 });
    const after = applyMove(state, {
      kind: 'capture',
      from: p(0, 0),
      to: p(0, 2),
      captured: p(0, 1),
    });
    expect(after.goatsCaptured).toBe(5);
    expect(after.status).toBe('tigers-win');
  });

  it('lets the goats win when all four tigers are trapped', () => {
    // Three corner tigers plus one inner tiger. Every square a tiger could
    // step onto or jump onto is occupied by a goat.
    const tigers = [p(0, 0), p(0, 4), p(4, 0), p(2, 3)];
    const goats = [
      p(0, 1), p(0, 2), p(0, 3),
      p(1, 0), p(1, 1), p(1, 3), p(1, 4),
      p(2, 0), p(2, 1), p(2, 2), p(2, 4),
      p(3, 0), p(3, 1), p(3, 3),
      p(4, 1), p(4, 2), p(4, 3),
      p(4, 4),
    ];
    const state = buildState({ tigers, goats, current: 'goat', captured: 2 });
    expect(allTigersTrapped(state)).toBe(true);
    // The goat at (4,4) steps to the empty (3,4) without opening any square
    // a tiger could use, which seals the win.
    const after = applyMove(state, { kind: 'move', from: p(4, 4), to: p(3, 4) });
    expect(after.status).toBe('goats-win');
  });

  it('does not end the game while any tiger still has a move', () => {
    const state = buildState({
      goats: [p(1, 0), p(0, 1), p(1, 1), p(2, 0), p(0, 2), p(2, 2)],
      current: 'goat',
    });
    // Only the (0,0) tiger is surrounded; the others are free.
    expect(allTigersTrapped(state)).toBe(false);
  });

  it('draws when the goats have no legal move (goat stall)', () => {
    // The tiger captures the only goat on the board. The goats then have no
    // legal move (no pieces left to move) while the tigers are not trapped,
    // so the game is a draw rather than a tiger win.
    const state = buildState({
      tigers: [p(0, 0), p(0, 4), p(4, 0), p(4, 4)],
      goats: [p(1, 1)],
      current: 'tiger',
    });
    const after = applyMove(state, {
      kind: 'capture',
      from: p(0, 0),
      to: p(2, 2),
      captured: p(1, 1),
    });
    expect(after.status).toBe('draw');
  });

  it('stops accepting moves after the game ends', () => {
    const state = buildState({ goats: [p(0, 1)], current: 'tiger', captured: 4 });
    const after = applyMove(state, {
      kind: 'capture',
      from: p(0, 0),
      to: p(0, 2),
      captured: p(0, 1),
    });
    expect(after.status).toBe('tigers-win');
    expect(
      isLegalMove(after, { kind: 'move', from: p(0, 2), to: p(1, 2) }),
    ).toBe(false);
  });
});

describe('illegal actions', () => {
  it('rejects placement on an occupied intersection', () => {
    const state = createInitialState();
    expect(isLegalMove(state, { kind: 'place', from: p(0, 0), to: p(0, 0) })).toBe(false);
    expect(() =>
      applyMove(state, { kind: 'place', from: p(0, 0), to: p(0, 0) }),
    ).toThrow();
  });

  it('rejects moving a piece that is not the current player\'s', () => {
    const state = buildState({ goats: [p(2, 2)], current: 'goat' });
    expect(isLegalMove(state, { kind: 'move', from: p(0, 0), to: p(1, 0) })).toBe(false);
  });

  it('rejects captures that do not match the board graph', () => {
    const state = buildState({ goats: [p(0, 1)], current: 'tiger' });
    // Two steps sideways with no goat at the midpoint.
    expect(
      isLegalMove(state, { kind: 'capture', from: p(0, 0), to: p(0, 2), captured: p(0, 1) }),
    ).toBe(true);
    // Same geometry but the midpoint holds no goat.
    const emptyMid = buildState({ goats: [p(0, 2)], current: 'tiger' });
    expect(
      isLegalMove(emptyMid, { kind: 'capture', from: p(0, 0), to: p(0, 2), captured: p(0, 1) }),
    ).toBe(false);
  });

  it('does not mutate state when a move is rejected by the reducer', () => {
    const game = createGame();
    const rejected = gameReducer(game, {
      type: 'APPLY_MOVE',
      move: { kind: 'place', from: p(0, 0), to: p(0, 0) },
    });
    expect(rejected).toBe(game);
    expect(game.state.occupancy[0][0]).toBe('tiger-0');
    expect(game.state.goatsPlacedTotal).toBe(0);
  });
});
