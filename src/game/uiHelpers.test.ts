import { describe, expect, it } from 'vitest';
import { shortMove } from './notation';
import { createGame, gameReducer } from './reducer';
import { applyMove, createInitialState } from './rules';
import type { GameState, Move } from './types';
import { drawReason, repetitionCount, selectableKeys, trappedTigerKeys } from './uiHelpers';

function playMoves(moves: Move[]) {
  let game = createGame();
  for (const move of moves) {
    game = gameReducer(game, { type: 'APPLY_MOVE', move });
  }
  return game;
}

describe('shortMove', () => {
  it('formats placements, moves, and captures compactly', () => {
    expect(shortMove({ kind: 'place', from: { row: 0, col: 1 }, to: { row: 0, col: 1 } })).toBe('B1');
    expect(shortMove({ kind: 'move', from: { row: 0, col: 0 }, to: { row: 1, col: 1 } })).toBe('A1→B2');
    expect(
      shortMove({
        kind: 'capture',
        from: { row: 0, col: 0 },
        to: { row: 0, col: 2 },
        captured: { row: 0, col: 1 },
      }),
    ).toBe('A1×C1');
  });
});

describe('trappedTigerKeys', () => {
  it('detects immobilized tigers accurately', () => {
    let state = createInitialState();
    expect(trappedTigerKeys(state).size).toBe(0);

    // Surround the top-left corner tiger at (0,0): block (0,1), (1,0), (1,1) AND their jump landings (0,2), (2,0), (2,2).
    const blocks = [
      { row: 0, col: 1 },
      { row: 1, col: 0 },
      { row: 1, col: 1 },
      { row: 0, col: 2 },
      { row: 2, col: 0 },
      { row: 2, col: 2 },
    ];
    for (const pos of blocks) {
      if (state.current === 'tiger') {
        // Shuttle bottom-right tiger between (4,4) and (3,4) while goats build the cage.
        const from = state.pieces['tiger-3'];
        const nextRow = from.row === 4 ? 3 : 4;
        state = applyMove(state, { kind: 'move', from: { row: from.row, col: from.col }, to: { row: nextRow, col: 4 } });
      }
      state = applyMove(state, { kind: 'place', from: pos, to: pos });
    }

    const trapped = trappedTigerKeys(state);
    expect(trapped.has('0,0')).toBe(true);
    expect(trapped.size).toBe(1);
  });
});

describe('selectableKeys', () => {
  it('returns empty during goat placement and tiger keys on tiger turn', () => {
    const opening = createInitialState();
    expect(selectableKeys(opening).size).toBe(0);

    const afterGoat = applyMove(opening, {
      kind: 'place',
      from: { row: 2, col: 2 },
      to: { row: 2, col: 2 },
    });
    expect(selectableKeys(afterGoat)).toEqual(new Set(['0,0', '0,4', '4,0', '4,4']));
  });
});

describe('repetitionCount and drawReason', () => {
  it('counts repeated positions and identifies threefold-repetition vs stall draws', () => {
    // Move one pair of pieces back and forth cleanly in placement/movement? Wait: in placement, every goat placement increments goatsPlacedTotal, so signatures change during placement! Let's build a fast movement-phase repetition.
    let s: GameState = createInitialState();
    const empty = Array.from({ length: 5 }, () => Array<string | null>(5).fill(null));
    const pieces: GameState['pieces'] = {
      'tiger-0': { id: 'tiger-0', player: 'tiger', row: 0, col: 0 },
      'tiger-1': { id: 'tiger-1', player: 'tiger', row: 0, col: 4 },
      'tiger-2': { id: 'tiger-2', player: 'tiger', row: 4, col: 0 },
      'tiger-3': { id: 'tiger-3', player: 'tiger', row: 4, col: 4 },
      'goat-0': { id: 'goat-0', player: 'goat', row: 2, col: 2 },
    };
    for (const p of Object.values(pieces)) empty[p.row][p.col] = p.id;
    s = {
      pieces,
      occupancy: empty,
      current: 'goat',
      phase: 'movement',
      goatsPlacedTotal: 20,
      goatsCaptured: 0,
      status: 'playing',
      lastMove: null,
      moveNumber: 40,
    };

    let game = { state: s, history: [] as GameState[] };
    const cycle: Move[] = [
      { kind: 'move', from: { row: 2, col: 2 }, to: { row: 2, col: 1 } },
      { kind: 'move', from: { row: 4, col: 4 }, to: { row: 3, col: 4 } },
      { kind: 'move', from: { row: 2, col: 1 }, to: { row: 2, col: 2 } },
      { kind: 'move', from: { row: 3, col: 4 }, to: { row: 4, col: 4 } },
    ];
    for (const move of cycle) {
      game = gameReducer(game, { type: 'APPLY_MOVE', move });
    }
    expect(repetitionCount(game.state, game.history)).toBe(2);
    expect(drawReason(game.state, game.history)).toBeNull();

    for (const move of cycle) {
      game = gameReducer(game, { type: 'APPLY_MOVE', move });
    }
    expect(game.state.status).toBe('draw');
    expect(repetitionCount(game.state, game.history)).toBe(3);
    expect(drawReason(game.state, game.history)).toBe('repetition');
    expect(drawReason({ ...s, status: 'draw' }, [])).toBe('stall');
    expect(playMoves([]).state.status).toBe('playing');
  });
});
