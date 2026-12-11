import { describe, expect, it } from 'vitest';
import { createInitialState } from './rules';
import { anyTigerMove } from './rules.test-helpers';
import { createGame, gameReducer } from './reducer';
import type { GameState, Move, Piece, Position } from './types';

const p = (row: number, col: number) => ({ row, col });

/**
 * Build an arbitrary movement-phase state: the four tigers at `tigers` (or the
 * default corners) and the goats at `goats`. Used to script a repetition
 * position without playing out the whole placement phase.
 */
function buildState(tigers: Position[], goats: Position[], current: 'tiger' | 'goat'): GameState {
  const base = createInitialState();
  const occupancy = base.occupancy.map((row) => [...row]);
  const pieces: Record<string, Piece> = {};
  tigers.forEach((pos, i) => {
    const id = `tiger-${i}`;
    pieces[id] = { id, player: 'tiger', row: pos.row, col: pos.col };
    occupancy[pos.row][pos.col] = id;
  });
  goats.forEach((pos, i) => {
    const id = `goat-${i}`;
    pieces[id] = { id, player: 'goat', row: pos.row, col: pos.col };
    occupancy[pos.row][pos.col] = id;
  });
  return {
    ...base,
    pieces,
    occupancy,
    phase: 'movement',
    current,
    goatsPlacedTotal: 20,
  };
}

function scriptedGame(): { g1: ReturnType<typeof gameReducer>; g2: ReturnType<typeof gameReducer> } {
  const g0 = createGame();
  const g1 = gameReducer(g0, {
    type: 'APPLY_MOVE',
    move: { kind: 'place', from: p(1, 1), to: p(1, 1) },
  });
  const tigerMove: Move = anyTigerMove(g1.state);
  const g2 = gameReducer(g1, { type: 'APPLY_MOVE', move: tigerMove });
  return { g1, g2 };
}

describe('undo', () => {
  it('restores the complete previous state', () => {
    const g0 = createGame();
    const { g1, g2 } = scriptedGame();
    const g3 = gameReducer(g2, { type: 'UNDO' });
    expect(g3.state).toEqual(g1.state);
    expect(g3.history).toEqual(g1.history);
    const g4 = gameReducer(g3, { type: 'UNDO' });
    expect(g4.state).toEqual(g0.state);
    expect(g4.history).toHaveLength(0);
  });

  it('restores captured goats and counters', () => {
    // Place a goat in jump range, let the tiger capture it, then undo.
    const g0 = createGame();
    const g1 = gameReducer(g0, {
      type: 'APPLY_MOVE',
      move: { kind: 'place', from: p(0, 1), to: p(0, 1) },
    });
    const g2 = gameReducer(g1, {
      type: 'APPLY_MOVE',
      move: { kind: 'capture', from: p(0, 0), to: p(0, 2), captured: p(0, 1) },
    });
    expect(g2.state.goatsCaptured).toBe(1);
    expect(g2.state.occupancy[0][1]).toBeNull();
    const g3 = gameReducer(g2, { type: 'UNDO' });
    expect(g3.state).toEqual(g1.state);
    expect(g3.state.goatsCaptured).toBe(0);
    expect(g3.state.occupancy[0][1]).toBe('goat-0');
    expect(g3.state.current).toBe('tiger');
  });

  it('is a no-op with an empty history', () => {
    const g0 = createGame();
    expect(gameReducer(g0, { type: 'UNDO' })).toBe(g0);
  });

  it('can undo after the game has ended', () => {
    // Drive the tigers to a fifth capture, then undo back into play.
    let game = createGame();
    for (let i = 0; i < 5; i += 1) {
      game = gameReducer(game, {
        type: 'APPLY_MOVE',
        move: { kind: 'place', from: p(0, 1), to: p(0, 1) },
      });
      const tigerFrom = i % 2 === 0 ? p(0, 0) : p(0, 2);
      const tigerTo = i % 2 === 0 ? p(0, 2) : p(0, 0);
      game = gameReducer(game, {
        type: 'APPLY_MOVE',
        move: { kind: 'capture', from: tigerFrom, to: tigerTo, captured: p(0, 1) },
      });
    }
    expect(game.state.status).toBe('tigers-win');
    const undone = gameReducer(game, { type: 'UNDO' });
    expect(undone.state.status).toBe('playing');
    expect(undone.state.goatsCaptured).toBe(4);
  });
});

describe('restart', () => {
  it('restores the initial state and clears history', () => {
    const { g2 } = scriptedGame();
    const restarted = gameReducer(g2, { type: 'RESTART' });
    expect(restarted).toEqual(createGame());
  });
});

describe('threefold repetition', () => {
  it('declares a draw when the same position recurs three times', () => {
    // A goat and a tiger shuffle two squares each, forever. The position
    // (goat at (2,2), tiger at (2,3), goat to move) recurs every 4 plies, so
    // the third occurrence (after 8 plies) is a draw.
    const tigers = [p(0, 0), p(0, 4), p(4, 0), p(2, 3)];
    const goats = [p(2, 2)];
    let game: ReturnType<typeof gameReducer> = {
      state: buildState(tigers, goats, 'goat'),
      history: [],
    };
    const moves: Move[] = [
      { kind: 'move', from: p(2, 2), to: p(2, 1) }, // goat
      { kind: 'move', from: p(2, 3), to: p(2, 4) }, // tiger
      { kind: 'move', from: p(2, 1), to: p(2, 2) }, // goat
      { kind: 'move', from: p(2, 4), to: p(2, 3) }, // tiger
      // The position has now recurred twice (start + here). Two more plies
      // bring it back a third time.
      { kind: 'move', from: p(2, 2), to: p(2, 1) }, // goat
      { kind: 'move', from: p(2, 3), to: p(2, 4) }, // tiger
      { kind: 'move', from: p(2, 1), to: p(2, 2) }, // goat
      { kind: 'move', from: p(2, 4), to: p(2, 3) }, // tiger -> 3rd occurrence
    ];
    for (const move of moves) {
      game = gameReducer(game, { type: 'APPLY_MOVE', move });
    }
    expect(game.state.status).toBe('draw');
  });

  it('does not draw on a position that has only occurred twice', () => {
    // Same shuffle, but stop after the position has recurred only twice
    // (4 plies): still playing.
    const tigers = [p(0, 0), p(0, 4), p(4, 0), p(2, 3)];
    const goats = [p(2, 2)];
    let game: ReturnType<typeof gameReducer> = {
      state: buildState(tigers, goats, 'goat'),
      history: [],
    };
    const moves: Move[] = [
      { kind: 'move', from: p(2, 2), to: p(2, 1) }, // goat
      { kind: 'move', from: p(2, 3), to: p(2, 4) }, // tiger
      { kind: 'move', from: p(2, 1), to: p(2, 2) }, // goat
      { kind: 'move', from: p(2, 4), to: p(2, 3) }, // tiger -> 2nd occurrence
    ];
    for (const move of moves) {
      game = gameReducer(game, { type: 'APPLY_MOVE', move });
    }
    expect(game.state.status).toBe('playing');
  });
});
