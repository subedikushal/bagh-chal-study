/**
 * Generates the cross-language JSON fixtures under /fixtures from the
 * TypeScript rule engine (the authoritative implementation). Both the Vitest
 * suite (src/game/fixtures.test.ts) and the pytest suite
 * (training/tests/test_fixtures.py) consume these files, so any drift between
 * the TS and Python engines is caught by both.
 *
 * Run with: npm run fixtures   (Vite SSR bundle + node)
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { applyMove, createInitialState, allLegalMoves } from '../src/game/rules';
import { applyEncodedAction, decodeAction, getLegalActionIds, getLegalActionMask, encodeState } from '../src/game/encoding';
import { moveToRecord, stateFromRecord, stateToRecord } from '../src/game/serialization';
import type { GameState, Move, Position } from '../src/game/types';

// The script is bundled by Vite before running, so resolve the output against
// the working directory (the repo root when run via `npm run fixtures`).
const outDir = join(process.cwd(), 'fixtures');

const p = (row: number, col: number): Position => ({ row, col });
const place = (row: number, col: number): Move => ({ kind: 'place', from: p(row, col), to: p(row, col) });

function firstEmptyPlacement(state: GameState): Move {
  for (let row = 0; row < 5; row += 1) {
    for (let col = 0; col < 5; col += 1) {
      if (state.occupancy[row][col] === null) return place(row, col);
    }
  }
  throw new Error('board is full');
}

function firstLegalAction(state: GameState): Move {
  const moves = allLegalMoves(state);
  if (moves.length === 0) throw new Error('no legal action (stall)');
  return moves[0];
}

/** Alternate goat placements (row-major) with first-legal tiger actions. */
function playPlacements(count: number): GameState {
  let state = createInitialState();
  for (let i = 0; i < count; i += 1) {
    state = applyMove(state, firstEmptyPlacement(state));
    if (i < count - 1) state = applyMove(state, firstLegalAction(state));
  }
  return state;
}

const tiger = (id: string, row: number, col: number) => ({ id, player: 'tiger' as const, row, col });
const goat = (id: string, row: number, col: number) => ({ id, player: 'goat' as const, row, col });

function arbitraryState(opts: {
  pieces: Array<ReturnType<typeof tiger> | ReturnType<typeof goat>>;
  current: 'tiger' | 'goat';
  captured?: number;
}): GameState {
  return stateFromRecord({
    pieces: opts.pieces,
    current: opts.current,
    phase: 'movement',
    goatsPlacedTotal: 20,
    goatsCaptured: opts.captured ?? 0,
    status: 'playing',
  });
}

const CORNERS = [tiger('tiger-0', 0, 0), tiger('tiger-1', 0, 4), tiger('tiger-2', 4, 0), tiger('tiger-3', 4, 4)];

// ---------------------------------------------------------------------------
// Named states (hard cases included)
// ---------------------------------------------------------------------------

const states: Record<string, GameState> = {
  // Fresh game: goats to place, 21 empty cells.
  initial: createInitialState(),
  // One goat placed; tigers to move (each corner tiger has 3 moves).
  'one-placement': applyMove(createInitialState(), place(2, 2)),
  // 19 placements done, tigers to move; one goat placement left in the
  // placement phase (it happens after this tiger move).
  'nineteen-placements': playPlacements(19),
  // 20 placements done: the phase has just switched to movement, tigers to move.
  'movement-start': playPlacements(20),
  // 19 goats placed, goat to move, still in the placement phase: the position
  // just before the 20th (final) placement. (In the alternating flow the 20th
  // placement always follows a tiger move, so this is built positionally.)
  'phase-transition-pre': (() => {
    const empty = new Set(['2,2', '3,3']);
    const pieces = [...CORNERS];
    let i = 0;
    for (let row = 0; row < 5; row += 1) {
      for (let col = 0; col < 5; col += 1) {
        if (CORNERS.some((t) => t.row === row && t.col === col)) continue;
        if (empty.has(`${row},${col}`)) continue;
        pieces.push(goat(`goat-${i}`, row, col));
        i += 1;
      }
    }
    return stateFromRecord({
      pieces,
      current: 'goat',
      phase: 'placement',
      goatsPlacedTotal: 19,
      goatsCaptured: 0,
      status: 'playing',
    });
  })(),
  // Movement phase, single goat at the centre with all 8 neighbours empty.
  'center-goat': arbitraryState({
    pieces: [...CORNERS, goat('goat-0', 2, 2)],
    current: 'goat',
  }),
  // Corner tigers, no goats: (0,0) has a diagonal move to (1,1) — valid
  // because (0+0) % 2 === 0.
  'diagonal-valid': arbitraryState({ pieces: [...CORNERS], current: 'tiger' }),
  // Tiger on odd parity (0,1): no diagonal edges, so (0,1)->(1,0) and
  // (0,1)->(1,2) must NOT be legal.
  'diagonal-invalid': arbitraryState({ pieces: [tiger('tiger-0', 0, 1)], current: 'tiger' }),
  // Horizontal capture: tiger (0,1) jumps over goat (0,2) to (0,3).
  'capture-h': arbitraryState({
    pieces: [tiger('tiger-0', 0, 1), goat('goat-0', 0, 2)],
    current: 'tiger',
  }),
  // Vertical capture: tiger (1,0) jumps over goat (2,0) to (3,0).
  'capture-v': arbitraryState({
    pieces: [tiger('tiger-0', 1, 0), goat('goat-0', 2, 0)],
    current: 'tiger',
  }),
  // Diagonal capture: tiger (0,0) jumps over goat (1,1) to (2,2).
  'capture-d': arbitraryState({
    pieces: [tiger('tiger-0', 0, 0), goat('goat-0', 1, 1)],
    current: 'tiger',
  }),
  // The straight two-step (1,0)->(3,2) is NOT a jump path: the first segment
  // (1,0)->(2,1) is a diagonal from odd parity, so no board edge exists.
  'no-diagonal-jump': arbitraryState({
    pieces: [tiger('tiger-0', 1, 0), goat('goat-0', 2, 1)],
    current: 'tiger',
  }),
  // Tiger (0,0) is fully trapped (moves and jump landings blocked) while the
  // other three tigers are free: the game must continue.
  'trapped-tiger': arbitraryState({
    pieces: [
      ...CORNERS,
      goat('goat-0', 0, 1), goat('goat-1', 1, 0), goat('goat-2', 0, 2), goat('goat-3', 2, 0),
    ],
    current: 'tiger',
  }),
  // Every tiger trapped; the goat at (4,4) steps to (3,4) and wins.
  'all-trapped': arbitraryState({
    pieces: [
      tiger('tiger-0', 0, 0), tiger('tiger-1', 0, 4), tiger('tiger-2', 4, 0), tiger('tiger-3', 2, 3),
      goat('goat-0', 0, 1), goat('goat-1', 0, 2), goat('goat-2', 0, 3),
      goat('goat-3', 1, 0), goat('goat-4', 1, 1), goat('goat-5', 1, 3), goat('goat-6', 1, 4),
      goat('goat-7', 2, 0), goat('goat-8', 2, 1), goat('goat-9', 2, 2), goat('goat-10', 2, 4),
      goat('goat-11', 3, 0), goat('goat-12', 3, 1), goat('goat-13', 3, 3),
      goat('goat-14', 4, 1), goat('goat-15', 4, 2), goat('goat-16', 4, 3), goat('goat-17', 4, 4),
    ],
    current: 'goat',
    captured: 2,
  }),
  // One capture away from the tiger victory.
  'fifth-capture': arbitraryState({
    pieces: [tiger('tiger-0', 0, 1), goat('goat-0', 0, 2)],
    current: 'tiger',
    captured: 4,
  }),
  // Edge/corner movement: tiger (4,4) can step to (4,3), (3,4) and diagonal
  // (3,3).
  'board-edges': arbitraryState({
    pieces: [tiger('tiger-0', 4, 4), goat('goat-0', 0, 0)],
    current: 'tiger',
  }),
};

// ---------------------------------------------------------------------------
// Decoded-action fixtures (state-independent)
// ---------------------------------------------------------------------------

const decoded: Array<{ actionId: number; move?: ReturnType<typeof moveToRecord>; error?: string }> = [];

function decodeCase(actionId: number): void {
  try {
    decoded.push({ actionId, move: moveToRecord(decodeAction(actionId)) });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    decoded.push({
      actionId,
      error: /out of range/.test(message) ? 'out-of-range' : 'illegal-geometry',
    });
  }
}

[0, 12, 24, 25, 26, 31, 32, 36, 37, 53, 152, 167, 643, 648, 649, -1].forEach(decodeCase);

// ---------------------------------------------------------------------------
// Transition fixtures: apply an encoded action, record the result or error
// ---------------------------------------------------------------------------

const transitions: Array<{
  name: string;
  state: string;
  actionId: number;
  result?: ReturnType<typeof stateToRecord>;
  error?: boolean;
}> = [];

function transitionCase(name: string, stateName: string, actionId: number, expectError = false): void {
  const state = states[stateName];
  try {
    const next = applyEncodedAction(state, actionId);
    if (expectError) throw new Error(`expected action ${actionId} to be rejected in ${stateName}`);
    transitions.push({ name, state: stateName, actionId, result: stateToRecord(next) });
  } catch (err) {
    if (!expectError) throw err;
    transitions.push({ name, state: stateName, actionId, error: true });
  }
}

transitionCase('place-first', 'initial', 12);
// The 20th placement: (2,2) is one of the two empty cells.
transitionCase('phase-transition', 'phase-transition-pre', 12);
transitionCase('move-center', 'center-goat', 25 + 12 * 25 + 7); // goat (2,2) -> (1,2)
transitionCase('capture-h-result', 'capture-h', 53);
transitionCase('capture-d-result', 'capture-d', 37);
transitionCase('fifth-capture-result', 'fifth-capture', 53);
// Goat (4,4) -> (3,4): 25 + 24*25 + 19.
transitionCase('all-trapped-result', 'all-trapped', 644);
transitionCase('occupied-destination', 'initial', 0, true); // place on tiger (0,0)
transitionCase('wrong-turn', 'one-placement', 16, true); // placement id on tiger turn
// (1,0) -> (3,2) over (2,1): decodes to a diagonal capture, but the first
// segment (1,0) -> (2,1) is a diagonal from odd parity, so no board edge
// exists and the engine must reject the jump.
transitionCase('no-diagonal-jump-rejected', 'no-diagonal-jump', 167, true);

// ---------------------------------------------------------------------------
// Write fixtures
// ---------------------------------------------------------------------------

mkdirSync(outDir, { recursive: true });

const statesJson = Object.entries(states).map(([name, state]) => ({ name, state: stateToRecord(state) }));

const observationsJson = Object.entries(states).map(([name, state]) => ({
  name,
  observation: Array.from(encodeState(state)),
}));

const legalActionsJson = Object.entries(states).map(([name, state]) => ({
  name,
  actionIds: getLegalActionIds(state),
  mask: Array.from(getLegalActionMask(state)),
}));

function write(name: string, data: unknown): void {
  writeFileSync(join(outDir, name), `${JSON.stringify(data, null, 2)}\n`);
  console.log(`wrote fixtures/${name}`);
}

write('states.json', statesJson);
write('observations.json', observationsJson);
write('legal-actions.json', legalActionsJson);
write('decoded.json', decoded);
write('transitions.json', transitions);

// Sanity: the phase-transition result must actually be in the movement phase.
const phaseTransition = transitions.find((t) => t.name === 'phase-transition');
if (!phaseTransition?.result || phaseTransition.result.phase !== 'movement') {
  throw new Error('phase-transition fixture did not reach the movement phase');
}
const fifth = transitions.find((t) => t.name === 'fifth-capture-result');
if (fifth?.result?.status !== 'tigers-win') throw new Error('fifth-capture fixture did not end the game');
const trapped = transitions.find((t) => t.name === 'all-trapped-result');
if (trapped?.result?.status !== 'goats-win') throw new Error('all-trapped fixture did not end the game');

console.log(`\n${Object.keys(states).length} states, ${decoded.length} decode cases, ${transitions.length} transitions`);
