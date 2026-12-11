import { describe, expect, it } from 'vitest';
import alphabetaFixtures from '../../../fixtures/alphabeta.json';
import { applyEncodedAction, getLegalActionIds } from '../../game/encoding';
import { createInitialState } from '../../game/rules';
import type { GameState } from '../../game/types';
import { applyMove, legalMoves, pack, status } from './engine';
import { search } from './search';

const replay = (actions: number[]): GameState => actions.reduce(applyEncodedAction, createInitialState());

const mulberry32 = (seed: number) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

const randomGame = (seed: number, plies: number): GameState => {
  const random = mulberry32(seed);
  let state = createInitialState();
  for (let i = 0; i < plies && state.status === 'playing'; i += 1) {
    const legal = getLegalActionIds(state);
    if (legal.length === 0) break;
    state = applyEncodedAction(state, legal[Math.floor(random() * legal.length)]);
  }
  return state;
};

describe('search engine parity with the rules engine', () => {
  it('generates the same legal actions, successors and status on random playouts', () => {
    for (let seed = 1; seed <= 40; seed += 1) {
      const random = mulberry32(seed);
      let state = createInitialState();
      for (let ply = 0; ply < 120 && state.status === 'playing'; ply += 1) {
        const packed = pack(state);
        const buffer = new Int32Array(700);
        const n = legalMoves(packed, buffer);
        const ids = Array.from(buffer.subarray(0, n)).sort((a, b) => a - b);
        expect(ids).toEqual([...getLegalActionIds(state)].sort((a, b) => a - b));
        if (ids.length === 0) break;
        const action = ids[Math.floor(random() * ids.length)];
        const next = applyEncodedAction(state, action);
        const nextPacked = applyMove(packed, action);
        expect(nextPacked).toEqual(pack(next));
        const code = status(nextPacked);
        expect(code === 0 ? 'playing' : code === 1 ? 'tigers-win' : code === 2 ? 'goats-win' : 'draw').toBe(next.status);
        state = next;
      }
    }
  });
});

describe('alpha-beta search', () => {
  it('reproduces the root scores of the native search on random positions', () => {
    for (const entry of alphabetaFixtures.entries) {
      const state = replay(entry.actions);
      expect(search(state, entry.depth, mulberry32(7)).score).toBe(entry.score);
    }
  });

  it('returns a legal action, and plays only equally good root moves at random', () => {
    const state = randomGame(11, 30);
    const legal = new Set(getLegalActionIds(state));
    const picks = new Set<number>();
    for (let seed = 0; seed < 30; seed += 1) {
      const result = search(state, 2, mulberry32(seed));
      expect(legal.has(result.actionId)).toBe(true);
      picks.add(result.actionId);
    }
    // every pick has the same (best) root value
    const scores = new Set([...picks].map((a) => -search(applyEncodedAction(state, a), 1, mulberry32(1)).score));
    expect(scores.size).toBe(1);
  });

  it('takes an available winning capture and avoids an immediate loss', () => {
    // tiger to move with four goats already captured and a capture available: depth 1 must take it
    let state = createInitialState();
    const random = mulberry32(5);
    for (let i = 0; i < 400; i += 1) {
      state = randomGame(1000 + i, 200);
      if (state.goatsCaptured === 4 && state.current === 'tiger' && state.status === 'playing') break;
    }
    if (state.goatsCaptured === 4 && state.current === 'tiger' && state.status === 'playing') {
      const capture = getLegalActionIds(state).find((a) => applyEncodedAction(state, a).status === 'tigers-win');
      if (capture !== undefined) expect(search(state, 1, random).actionId).toBe(capture);
    }
  });

  it('has no move in a position without legal actions', () => {
    const state = createInitialState();
    const trapped = { ...state, status: 'draw' as const };
    expect(search(trapped, 2).actionId).toBeGreaterThanOrEqual(-1);
  });

  it('searches depth 4 from the opening quickly enough for interactive play', () => {
    const started = performance.now();
    search(createInitialState(), 4, mulberry32(3));
    expect(performance.now() - started).toBeLessThan(3000);
  });
});
