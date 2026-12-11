import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  applyEncodedAction,
  decodeAction,
  encodeState,
  getLegalActionIds,
  getLegalActionMask,
} from './encoding';
import { moveFromRecord, stateFromRecord, stateToRecord } from './serialization';
import type { MoveRecord, StateRecord } from './serialization';

/**
 * Cross-language parity tests. The JSON files under /fixtures are generated
 * from this (TypeScript) engine by `npm run fixtures`; the Python training
 * package asserts the same expectations in training/tests/test_fixtures.py.
 * If either engine drifts, one of the two suites fails.
 */

interface StateFixture {
  name: string;
  state: StateRecord;
}

interface ObservationFixture {
  name: string;
  observation: number[];
}

interface LegalActionsFixture {
  name: string;
  actionIds: number[];
  mask: number[];
}

interface DecodedFixture {
  actionId: number;
  move?: MoveRecord;
  error?: 'out-of-range' | 'illegal-geometry';
}

interface TransitionFixture {
  name: string;
  state: string;
  actionId: number;
  result?: StateRecord;
  error?: boolean;
}

function load<T>(name: string): T {
  // Vitest runs with cwd = project root; resolve fixtures relative to it.
  return JSON.parse(readFileSync(join(process.cwd(), 'fixtures', name), 'utf8')) as T;
}

const states = load<StateFixture[]>('states.json');
const observations = load<ObservationFixture[]>('observations.json');
const legalActions = load<LegalActionsFixture[]>('legal-actions.json');
const decoded = load<DecodedFixture[]>('decoded.json');
const transitions = load<TransitionFixture[]>('transitions.json');

const stateByName = new Map(states.map((s) => [s.name, stateFromRecord(s.state)]));

describe('fixture: observations', () => {
  it('covers the same states as the other fixtures', () => {
    expect(observations.map((o) => o.name)).toEqual(states.map((s) => s.name));
    expect(legalActions.map((l) => l.name)).toEqual(states.map((s) => s.name));
  });

  for (const fixture of observations) {
    it(`matches the canonical observation for ${fixture.name}`, () => {
      const state = stateByName.get(fixture.name);
      expect(state).toBeDefined();
      expect(Array.from(encodeState(state as never))).toEqual(fixture.observation);
    });
  }
});

describe('fixture: legal actions and masks', () => {
  for (const fixture of legalActions) {
    it(`matches the legal action ids and 650-entry mask for ${fixture.name}`, () => {
      const state = stateByName.get(fixture.name);
      expect(state).toBeDefined();
      expect(getLegalActionIds(state as never)).toEqual(fixture.actionIds);
      expect(Array.from(getLegalActionMask(state as never))).toEqual(fixture.mask);
      expect(fixture.mask).toHaveLength(650);
    });
  }
});

describe('fixture: decoded actions', () => {
  for (const fixture of decoded) {
    it(`decodes action ${fixture.actionId} as expected`, () => {
      if (fixture.error) {
        expect(() => decodeAction(fixture.actionId)).toThrow(
          fixture.error === 'out-of-range' ? /out of range/ : /legal geometry/,
        );
      } else {
        expect(moveFromRecord(fixture.move as MoveRecord)).toEqual(decodeAction(fixture.actionId));
      }
    });
  }
});

describe('fixture: transitions', () => {
  for (const fixture of transitions) {
    it(`applies ${fixture.actionId} to ${fixture.state} (${fixture.name})`, () => {
      const state = stateByName.get(fixture.state);
      expect(state).toBeDefined();
      if (fixture.error) {
        expect(() => applyEncodedAction(state as never, fixture.actionId)).toThrow();
      } else {
        const next = applyEncodedAction(state as never, fixture.actionId);
        // Compare via the JSON record so transient fields (lastMove,
        // moveNumber) do not create false mismatches.
        expect(stateToRecord(next)).toEqual(fixture.result);
      }
    });
  }
});
