import { describe, expect, it } from 'vitest';
import { describeMove, pointName } from './notation';
import { applyMove, createInitialState, legalMovesFor } from './rules';

describe('pointName', () => {
  it('names columns A–E and rows 1–5 from the top', () => {
    expect(pointName({ row: 0, col: 0 })).toBe('A1');
    expect(pointName({ row: 2, col: 2 })).toBe('C3');
    expect(pointName({ row: 4, col: 4 })).toBe('E5');
    expect(pointName({ row: 1, col: 3 })).toBe('D2');
  });

  it('rejects points off the board', () => {
    expect(() => pointName({ row: 5, col: 0 })).toThrow(RangeError);
    expect(() => pointName({ row: 0, col: -1 })).toThrow(RangeError);
  });
});

describe('describeMove', () => {
  it('describes a goat placement', () => {
    const move = { kind: 'place', from: { row: 2, col: 2 }, to: { row: 2, col: 2 } } as const;
    expect(describeMove(move, 'goat')).toBe('Goat placed on C3');
  });

  it('describes a plain move', () => {
    const move = { kind: 'move', from: { row: 1, col: 1 }, to: { row: 3, col: 3 } } as const;
    expect(describeMove(move, 'tiger')).toBe('Tiger B2 → D4');
    expect(describeMove(move, 'goat')).toBe('Goat B2 → D4');
  });

  it('describes a capture with the captured point', () => {
    const move = {
      kind: 'capture',
      from: { row: 1, col: 1 },
      to: { row: 3, col: 3 },
      captured: { row: 2, col: 2 },
    } as const;
    expect(describeMove(move, 'tiger')).toBe('Tiger B2 → D4, captured C3');
  });

  it('describes the moves the rules engine produces', () => {
    const opening = createInitialState();
    let state = applyMove(opening, { kind: 'place', from: { row: 0, col: 1 }, to: { row: 0, col: 1 } });
    expect(describeMove(state.lastMove!, 'goat')).toBe('Goat placed on B1');
    const capture = legalMovesFor(state, { row: 0, col: 0 }).find((m) => m.kind === 'capture')!;
    state = applyMove(state, capture);
    expect(describeMove(state.lastMove!, 'tiger')).toBe('Tiger A1 → C1, captured B1');
  });
});
