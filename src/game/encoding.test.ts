import { describe, expect, it } from 'vitest';
import {
  ACTION_COUNT,
  ACTION_SCHEMA,
  OBSERVATION_DIM,
  OBSERVATION_SCHEMA,
  applyEncodedAction,
  decodeAction,
  encodeAction,
  encodeState,
  getLegalActionIds,
  getLegalActionMask,
  indexToPosition,
  positionIndex,
} from './encoding';
import { TIGER_STARTS, applyMove, createInitialState, isLegalMove } from './rules';
import type { GameState, Phase, Piece, Player, Position } from './types';

const p = (row: number, col: number): Position => ({ row, col });

/**
 * Build an arbitrary (not necessarily reachable) state for positional checks,
 * mirroring the helper in rules.test.ts.
 */
function buildState(opts: {
  tigers?: Position[];
  goats?: Position[];
  current?: Player;
  captured?: number;
  phase?: Phase;
}): GameState {
  // Clean board: unlike the rules.test.ts variant, the tigers here need not
  // include the four corners, so the initial corner occupancy must not leak in.
  const occupancy: (string | null)[][] = Array.from({ length: 5 }, () =>
    Array<string | null>(5).fill(null),
  );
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
    pieces,
    occupancy,
    phase: opts.phase ?? 'movement',
    current: opts.current ?? 'goat',
    goatsPlacedTotal: Math.max(goats.length, 20),
    goatsCaptured: opts.captured ?? 0,
    status: 'playing',
    lastMove: null,
    moveNumber: 0,
  };
}

/** Reachable state: one goat placed, tigers to move (8 legal moves). */
const tigerTurnState = (): GameState =>
  applyMove(createInitialState(), { kind: 'place', from: p(2, 2), to: p(2, 2) });

/** Tiger at (0,1) with a jump over the goat at (0,2) to empty (0,3). */
const captureState = (): GameState =>
  buildState({ tigers: [p(0, 1)], goats: [p(0, 2)], current: 'tiger' });

/** All 20 goats placed (one non-corner cell left empty), tigers to move. */
const fullPlacementState = (): GameState => {
  const goats: Position[] = [];
  for (let row = 0; row < 5; row += 1) {
    for (let col = 0; col < 5; col += 1) {
      if (TIGER_STARTS.some((t) => t.row === row && t.col === col)) continue;
      if (row === 4 && col === 3) continue; // keep one cell empty
      goats.push(p(row, col));
    }
  }
  return buildState({ goats, current: 'tiger', phase: 'movement' });
};

/** The verified goat-winning trap from rules.test.ts, goat to move. */
const trapState = (): GameState =>
  buildState({
    tigers: [p(0, 0), p(0, 4), p(4, 0), p(2, 3)],
    goats: [
      p(0, 1), p(0, 2), p(0, 3),
      p(1, 0), p(1, 1), p(1, 3), p(1, 4),
      p(2, 0), p(2, 1), p(2, 2), p(2, 4),
      p(3, 0), p(3, 1), p(3, 3),
      p(4, 1), p(4, 2), p(4, 3),
      p(4, 4),
    ],
    current: 'goat',
    captured: 2,
  });

/** One capture away from the tiger victory. */
const fifthCaptureState = (): GameState =>
  buildState({ tigers: [p(0, 1)], goats: [p(0, 2)], current: 'tiger', captured: 4 });

const CAPTURE_ID = 25 + positionIndex(p(0, 1)) * 25 + positionIndex(p(0, 3)); // 53
const TRAP_MOVE_ID = 25 + positionIndex(p(4, 4)) * 25 + positionIndex(p(3, 4)); // 644

describe('schema constants', () => {
  it('exposes the canonical schema identifiers', () => {
    expect(OBSERVATION_SCHEMA).toBe('baghchal-observation');
    expect(ACTION_SCHEMA).toBe('baghchal-action');
  });

  it('uses 54 observation floats and 650 actions', () => {
    expect(OBSERVATION_DIM).toBe(54);
    expect(ACTION_COUNT).toBe(650);
  });
});

describe('positionIndex / indexToPosition', () => {
  it('maps row-major grid order', () => {
    expect(positionIndex(p(0, 0))).toBe(0);
    expect(positionIndex(p(1, 2))).toBe(7);
    expect(positionIndex(p(4, 4))).toBe(24);
  });

  it('round-trips every cell', () => {
    for (let i = 0; i < 25; i += 1) {
      const pos = indexToPosition(i);
      expect(positionIndex(pos)).toBe(i);
      expect(pos.row).toBe(Math.floor(i / 5));
      expect(pos.col).toBe(i % 5);
    }
  });
});

describe('encodeState', () => {
  it('returns a Float32Array of exactly 54 floats', () => {
    const obs = encodeState(createInitialState());
    expect(obs).toBeInstanceOf(Float32Array);
    expect(obs.length).toBe(54);
  });

  it('encodes the initial state: corner tigers, goats to move, placement phase', () => {
    const obs = encodeState(createInitialState());
    for (const t of TIGER_STARTS) {
      expect(obs[positionIndex(t)]).toBe(1);
    }
    for (let i = 0; i < 25; i += 1) {
      const isTiger = TIGER_STARTS.some((t) => positionIndex(t) === i);
      expect(obs[25 + i]).toBe(0); // no goats yet
      if (!isTiger) expect(obs[i]).toBe(0);
    }
    expect(obs[50]).toBe(0); // goats to move
    expect(obs[51]).toBe(0); // placement phase
    expect(obs[52]).toBe(0); // 0 goats placed
    expect(obs[53]).toBe(0); // 0 goats captured
  });

  it('tracks a placed goat, the side-to-move flip, and the placement counter', () => {
    const obs = encodeState(tigerTurnState());
    expect(obs[25 + 12]).toBe(1); // goat at (2,2)
    expect(obs[12]).toBe(0);
    expect(obs[50]).toBe(1); // now the tigers move
    expect(obs[51]).toBe(0);
    expect(obs[52]).toBeCloseTo(1 / 20);
    expect(obs[53]).toBe(0);
  });

  it('sets the phase slot once all 20 goats are placed', () => {
    const obs = encodeState(fullPlacementState());
    expect(obs[51]).toBe(1);
    expect(obs[52]).toBe(1);
    let goatSlots = 0;
    for (let i = 0; i < 25; i += 1) {
      if (obs[25 + i] === 1) goatSlots += 1;
    }
    expect(goatSlots).toBe(20);
    expect(obs[25 + positionIndex(p(4, 3))]).toBe(0); // the one empty cell
  });

  it('increments the capture counter slot and updates occupancy', () => {
    const state = captureState();
    const next = applyMove(state, {
      kind: 'capture',
      from: p(0, 1),
      to: p(0, 3),
      captured: p(0, 2),
    });
    const obs = encodeState(next);
    expect(obs[53]).toBeCloseTo(1 / 5);
    expect(obs[positionIndex(p(0, 2))]).toBe(0); // goat removed
    expect(obs[25 + positionIndex(p(0, 2))]).toBe(0);
    expect(obs[positionIndex(p(0, 3))]).toBe(1); // tiger landed
    expect(obs[50]).toBe(0); // goats to move after the capture
  });

  it('is deterministic and independent of piece-record key order', () => {
    const state = applyMove(
      applyMove(createInitialState(), { kind: 'place', from: p(1, 1), to: p(1, 1) }),
      { kind: 'move', from: p(0, 0), to: p(0, 1) },
    );
    const first = Array.from(encodeState(state));
    expect(Array.from(encodeState(state))).toEqual(first);

    // Rebuild the pieces record in reversed key order; occupancy unchanged.
    const keys = Object.keys(state.pieces);
    const reversed: GameState['pieces'] = {};
    for (let i = keys.length - 1; i >= 0; i -= 1) {
      reversed[keys[i]] = state.pieces[keys[i]];
    }
    expect(Array.from(encodeState({ ...state, pieces: reversed }))).toEqual(first);
  });

  it('keeps occupancy slots binary', () => {
    const obs = encodeState(captureState());
    for (let i = 0; i < 50; i += 1) {
      expect([0, 1]).toContain(obs[i]);
    }
    expect(obs[positionIndex(p(0, 1))]).toBe(1); // the tiger
    expect(obs[25 + positionIndex(p(0, 2))]).toBe(1); // the goat
  });
});

describe('encodeAction', () => {
  it('encodes placements as the destination index', () => {
    expect(encodeAction({ kind: 'place', from: p(0, 0), to: p(0, 0) })).toBe(0);
    expect(encodeAction({ kind: 'place', from: p(3, 1), to: p(3, 1) })).toBe(16);
    expect(encodeAction({ kind: 'place', from: p(4, 4), to: p(4, 4) })).toBe(24);
  });

  it('encodes moves as 25 + from*25 + to', () => {
    expect(encodeAction({ kind: 'move', from: p(0, 0), to: p(0, 1) })).toBe(26);
    expect(encodeAction({ kind: 'move', from: p(4, 4), to: p(4, 3) })).toBe(25 + 24 * 25 + 23);
  });

  it('encodes captures with the same formula as moves', () => {
    expect(encodeAction({ kind: 'capture', from: p(0, 0), to: p(0, 2), captured: p(0, 1) })).toBe(27);
    expect(encodeAction({ kind: 'capture', from: p(2, 2), to: p(4, 2), captured: p(3, 2) })).toBe(25 + 12 * 25 + 22);
  });
});

describe('decodeAction', () => {
  it('decodes placement ids', () => {
    expect(decodeAction(12)).toEqual({ kind: 'place', from: p(2, 2), to: p(2, 2) });
  });

  it('decodes one-step ids as moves', () => {
    expect(decodeAction(26)).toEqual({ kind: 'move', from: p(0, 0), to: p(0, 1) });
  });

  it('decodes two-aligned-step ids as captures with the midpoint', () => {
    expect(decodeAction(27)).toEqual({
      kind: 'capture',
      from: p(0, 0),
      to: p(0, 2),
      captured: p(0, 1),
    });
    expect(decodeAction(25 + 12 * 25 + 22)).toEqual({
      kind: 'capture',
      from: p(2, 2),
      to: p(4, 2),
      captured: p(3, 2),
    });
  });

  it('round-trips every legal action in several states', () => {
    const states = [
      createInitialState(),
      tigerTurnState(),
      captureState(),
      fullPlacementState(),
      trapState(),
    ];
    for (const state of states) {
      const ids = getLegalActionIds(state);
      expect(ids.length).toBeGreaterThan(0);
      for (const id of ids) {
        const decoded = decodeAction(id);
        expect(isLegalMove(state, decoded)).toBe(true);
        expect(encodeAction(decoded)).toBe(id);
      }
    }
  });

  it('rejects out-of-range and non-integer ids', () => {
    expect(() => decodeAction(-1)).toThrow(/out of range/);
    expect(() => decodeAction(650)).toThrow(/out of range/);
    expect(() => decodeAction(1.5)).toThrow(/out of range/);
  });

  it('decodes diagonal one-step ids as moves', () => {
    // Corners sit on even parity, so (0,0) -> (1,1) is a board edge.
    expect(decodeAction(25 + 6)).toEqual({
      kind: 'move',
      from: p(0, 0),
      to: p(1, 1),
    });
  });

  it('decodes diagonal two-step ids as captures with the midpoint', () => {
    expect(decodeAction(25 + 12)).toEqual({
      kind: 'capture',
      from: p(0, 0),
      to: p(2, 2),
      captured: p(1, 1),
    });
  });

  it('rejects ids whose geometry is neither a step nor an aligned jump', () => {
    // (0,0) -> (1,2): Manhattan distance 3
    expect(() => decodeAction(25 + 7)).toThrow(/legal geometry/);
    // (0,0) -> (2,1): knight shape
    expect(() => decodeAction(25 + 11)).toThrow(/legal geometry/);
    // (0,0) -> (0,0): zero displacement
    expect(() => decodeAction(25 + 0)).toThrow(/legal geometry/);
  });
});

describe('getLegalActionMask', () => {
  it('always has exactly 650 binary entries', () => {
    for (const state of [createInitialState(), captureState(), trapState()]) {
      const mask = getLegalActionMask(state);
      expect(mask).toBeInstanceOf(Uint8Array);
      expect(mask.length).toBe(650);
      for (let i = 0; i < 650; i += 1) {
        expect([0, 1]).toContain(mask[i]);
      }
    }
  });

  it('marks exactly the empty cells on the first goat placement turn', () => {
    const mask = getLegalActionMask(createInitialState());
    const set = new Set<number>();
    for (let i = 0; i < 650; i += 1) if (mask[i] === 1) set.add(i);
    expect(set.size).toBe(21); // 25 cells - 4 tigers
    for (const t of TIGER_STARTS) expect(set.has(positionIndex(t))).toBe(false);
    expect(set.has(12)).toBe(true); // (2,2) is free
    for (const i of set) expect(i).toBeLessThan(25); // placements only
  });

  it('marks only move/capture ids on the tiger turn', () => {
    const state = tigerTurnState();
    const mask = getLegalActionMask(state);
    for (let i = 0; i < 25; i += 1) expect(mask[i]).toBe(0);
    const ids = getLegalActionIds(state);
    // Four corner tigers, three empty neighbours each (two straight plus the
    // diagonal into the board — corners sit on even parity), no captures yet.
    expect(ids).toHaveLength(12);
    for (const id of ids) {
      expect(id).toBeGreaterThanOrEqual(25);
      expect(isLegalMove(state, decodeAction(id))).toBe(true);
    }
  });

  it('includes the capture id when a jump is available', () => {
    const state = captureState();
    const mask = getLegalActionMask(state);
    expect(mask[CAPTURE_ID]).toBe(1);
    // Cross-check against an independent re-derivation of the legal set:
    // tiger (0,1) -> (0,0) move, (1,1) move, capture over (0,2) to (0,3).
    expect(new Set(getLegalActionIds(state))).toEqual(
      new Set([
        25 + positionIndex(p(0, 1)) * 25 + positionIndex(p(0, 0)),
        25 + positionIndex(p(0, 1)) * 25 + positionIndex(p(1, 1)),
        CAPTURE_ID,
      ]),
    );
  });

  it('is all zeros for finished games', () => {
    const tigersWin = applyEncodedAction(fifthCaptureState(), CAPTURE_ID);
    expect(tigersWin.status).toBe('tigers-win');
    const goatsWin = applyEncodedAction(trapState(), TRAP_MOVE_ID);
    expect(goatsWin.status).toBe('goats-win');
    for (const state of [tigersWin, goatsWin]) {
      const mask = getLegalActionMask(state);
      for (let i = 0; i < 650; i += 1) expect(mask[i]).toBe(0);
      expect(getLegalActionIds(state)).toEqual([]);
    }
  });
});

describe('getLegalActionIds', () => {
  it('returns sorted, unique ids matching the mask', () => {
    const state = captureState();
    const ids = getLegalActionIds(state);
    const mask = getLegalActionMask(state);
    expect(ids).toEqual([...new Set(ids)]);
    for (let i = 1; i < ids.length; i += 1) expect(ids[i]).toBeGreaterThan(ids[i - 1]);
    for (const id of ids) expect(mask[id]).toBe(1);
    expect(ids.length).toBe(mask.reduce((a, b) => a + b, 0));
  });
});

describe('applyEncodedAction', () => {
  it('applies a legal placement', () => {
    const state = createInitialState();
    const next = applyEncodedAction(state, 12);
    expect(next.goatsPlacedTotal).toBe(1);
    expect(next.current).toBe('tiger');
    expect(next.occupancy[2][2]).toBe('goat-0');
    // Input state is untouched.
    expect(state.occupancy[2][2]).toBeNull();
    expect(state.goatsPlacedTotal).toBe(0);
  });

  it('applies a legal move', () => {
    const state = tigerTurnState();
    const next = applyEncodedAction(state, 26); // tiger (0,0) -> (0,1)
    expect(next.occupancy[0][1]).toBe('tiger-0');
    expect(next.occupancy[0][0]).toBeNull();
    expect(next.current).toBe('goat');
  });

  it('applies a legal capture and removes the goat', () => {
    const state = captureState();
    const next = applyEncodedAction(state, CAPTURE_ID);
    expect(next.goatsCaptured).toBe(1);
    expect(next.occupancy[0][3]).toBe('tiger-0');
    expect(next.occupancy[0][2]).toBeNull();
    expect(next.occupancy[0][1]).toBeNull();
  });

  it('throws without mutating on an occupied destination', () => {
    const state = createInitialState();
    const before = {
      occupancy: state.occupancy.map((r) => [...r]),
      moveNumber: state.moveNumber,
      goatsPlacedTotal: state.goatsPlacedTotal,
    };
    expect(() => applyEncodedAction(state, positionIndex(p(0, 0)))).toThrow();
    expect({
      occupancy: state.occupancy.map((r) => [...r]),
      moveNumber: state.moveNumber,
      goatsPlacedTotal: state.goatsPlacedTotal,
    }).toEqual(before);
  });

  it('throws on a placement id during the tiger turn', () => {
    const state = tigerTurnState(); // tiger to move; (3,1) is empty
    expect(() => applyEncodedAction(state, positionIndex(p(3, 1)))).toThrow(/illegal/);
  });

  it('throws on a move id during the placement turn', () => {
    const state = createInitialState(); // goat placement turn
    expect(() => applyEncodedAction(state, 26)).toThrow(/illegal/);
  });

  it('throws on out-of-range ids', () => {
    const state = createInitialState();
    expect(() => applyEncodedAction(state, -1)).toThrow();
    expect(() => applyEncodedAction(state, 650)).toThrow();
  });

  it('throws on a geometrically valid but tactically illegal capture', () => {
    // No goat between (0,0) and (0,2) in the initial state, so id 27 must be
    // rejected even though it decodes to a capture shape.
    const state = createInitialState();
    expect(() => applyEncodedAction(state, 27)).toThrow(/illegal/);
  });

  it('ends the game when the fifth capture is applied', () => {
    const next = applyEncodedAction(fifthCaptureState(), CAPTURE_ID);
    expect(next.status).toBe('tigers-win');
    expect(next.goatsCaptured).toBe(5);
  });

  it('ends the game when all tigers become trapped', () => {
    const state = trapState();
    const ids = getLegalActionIds(state);
    expect(ids).toContain(TRAP_MOVE_ID);
    const next = applyEncodedAction(state, TRAP_MOVE_ID);
    expect(next.status).toBe('goats-win');
  });
});
