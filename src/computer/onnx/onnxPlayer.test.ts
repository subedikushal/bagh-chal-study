import { describe, expect, it } from 'vitest';
import { createInitialState, applyMove } from '../../game/rules';
import type { GameState } from '../../game/types';
import { InferenceCancelledError, ModelOutputError } from '../types';
import { networkDescriptor, searchDescriptor } from '../../test/opponents';
import type { InferenceBackend } from './backend';
import { OnnxPlayer } from './onnxPlayer';

const SHA_GOAT = 'a'.repeat(64);
const SHA_TIGER = 'b'.repeat(64);

const descriptor = (algorithmId = 'ppo') => networkDescriptor(algorithmId, algorithmId.toUpperCase());

class FakeBackend implements InferenceBackend {
  loadedSessions: Array<{ key: string; url: string; sha256: string }> = [];
  predictCalls: Array<{ key: string; observation: Float32Array }> = [];
  disposed = false;
  private readonly logitsFor: (key: string) => Float32Array;

  constructor(logitsFor: (key: string) => Float32Array) {
    this.logitsFor = logitsFor;
  }

  async ensureSession(key: string, url: string, sha256: string): Promise<void> {
    this.loadedSessions.push({ key, url, sha256 });
  }

  async predict(key: string, observation: Float32Array): Promise<Float32Array> {
    this.predictCalls.push({ key, observation: new Float32Array(observation) });
    return this.logitsFor(key);
  }

  async dispose(): Promise<void> {
    this.disposed = true;
  }
}

/** Initial state: goat placement turn, legal ids 0..24 except the 4 corners. */
const initialState = (): GameState => createInitialState();

const LEGAL_PLACEMENTS = [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22];

function logitsWithMaxAt(index: number, value = 10): Float32Array {
  const logits = new Float32Array(650).fill(0);
  logits[index] = value;
  return logits;
}

describe('OnnxPlayer', () => {
  it('returns the masked argmax of the model logits', async () => {
    const backend = new FakeBackend(() => logitsWithMaxAt(0)); // 0 is a corner: illegal
    const player = new OnnxPlayer({ descriptor: descriptor(), role: 'goat', backend });
    const state = initialState();
    const action = await player.chooseAction(state, LEGAL_PLACEMENTS);
    // Highest legal logit is any of the 0-valued legal ids -> lowest index 1.
    expect(action.actionId).toBe(1);
  });

  it('prefers a legal high logit over illegal ones', async () => {
    const logits = new Float32Array(650).fill(0);
    logits[0] = 100; // illegal (corner occupied)
    logits[12] = 50; // legal (center)
    const backend = new FakeBackend(() => logits);
    const player = new OnnxPlayer({ descriptor: descriptor(), role: 'goat', backend });
    const action = await player.chooseAction(initialState(), LEGAL_PLACEMENTS);
    expect(action.actionId).toBe(12);
  });

  it('loads the role-specific artifact with its checksum', async () => {
    const backend = new FakeBackend(() => logitsWithMaxAt(12));
    const player = new OnnxPlayer({ descriptor: descriptor(), role: 'tiger', backend });
    const state = applyMove(initialState(), { kind: 'place', from: { row: 2, col: 2 }, to: { row: 2, col: 2 } });
    await player.chooseAction(state, [26]);
    expect(backend.loadedSessions).toEqual([
      { key: 'ppo:tiger', url: '/models/ppo/tiger.onnx', sha256: SHA_TIGER },
    ]);
    expect(backend.predictCalls[0].key).toBe('ppo:tiger');
  });

  it('loads the goat artifact for the goat role', async () => {
    const backend = new FakeBackend(() => logitsWithMaxAt(12));
    const player = new OnnxPlayer({ descriptor: descriptor('a2c'), role: 'goat', backend });
    await player.chooseAction(initialState(), LEGAL_PLACEMENTS);
    expect(backend.loadedSessions[0]).toEqual({
      key: 'a2c:goat',
      url: '/models/a2c/goat.onnx',
      sha256: SHA_GOAT,
    });
  });

  it('strips trailing slashes from a custom baseUrl', async () => {
    const backend = new FakeBackend(() => logitsWithMaxAt(12));
    const player = new OnnxPlayer({
      descriptor: descriptor(),
      role: 'goat',
      backend,
      baseUrl: '/custom/models/',
    });
    await player.chooseAction(initialState(), LEGAL_PLACEMENTS);
    expect(backend.loadedSessions[0].url).toBe('/custom/models/ppo/goat.onnx');
  });

  it('sends the canonical 54-float observation', async () => {
    const backend = new FakeBackend(() => logitsWithMaxAt(12));
    const player = new OnnxPlayer({ descriptor: descriptor(), role: 'goat', backend });
    await player.chooseAction(initialState(), LEGAL_PLACEMENTS);
    expect(backend.predictCalls[0].observation).toHaveLength(54);
    // Initial state: corner tigers, goats to move, placement phase.
    expect(backend.predictCalls[0].observation[0]).toBe(1);
    expect(backend.predictCalls[0].observation[4]).toBe(1);
    expect(backend.predictCalls[0].observation[50]).toBe(0);
    expect(backend.predictCalls[0].observation[51]).toBe(0);
  });

  it('throws ModelOutputError when no legal actions exist', async () => {
    const backend = new FakeBackend(() => logitsWithMaxAt(0));
    const player = new OnnxPlayer({ descriptor: descriptor(), role: 'goat', backend });
    await expect(player.chooseAction(initialState(), [])).rejects.toThrow(ModelOutputError);
  });

  it('throws ModelOutputError when every legal logit is non-finite', async () => {
    const logits = new Float32Array(650).fill(Number.NEGATIVE_INFINITY);
    const backend = new FakeBackend(() => logits);
    const player = new OnnxPlayer({ descriptor: descriptor(), role: 'goat', backend });
    await expect(player.chooseAction(initialState(), LEGAL_PLACEMENTS)).rejects.toThrow(
      ModelOutputError,
    );
  });

  it('rejects logits of the wrong length', async () => {
    const backend = new FakeBackend(() => new Float32Array(10));
    const player = new OnnxPlayer({ descriptor: descriptor(), role: 'goat', backend });
    await expect(player.chooseAction(initialState(), LEGAL_PLACEMENTS)).rejects.toThrow(/650/);
  });

  it('refuses an opponent that has no exported model', async () => {
    const backend = new FakeBackend(() => logitsWithMaxAt(12));
    const player = new OnnxPlayer({ descriptor: searchDescriptor(2, 627), role: 'goat', backend });
    await expect(player.chooseAction(initialState(), LEGAL_PLACEMENTS)).rejects.toThrow(/no exported model/);
    expect(backend.predictCalls).toHaveLength(0);
  });

  it('rejects non-finite logits', async () => {
    const logits = new Float32Array(650).fill(0);
    logits[5] = Number.NaN;
    const backend = new FakeBackend(() => logits);
    const player = new OnnxPlayer({ descriptor: descriptor(), role: 'goat', backend });
    await expect(player.chooseAction(initialState(), LEGAL_PLACEMENTS)).rejects.toThrow(
      /Non-finite/,
    );
  });

  it('honors a pre-aborted signal without running inference', async () => {
    const backend = new FakeBackend(() => logitsWithMaxAt(12));
    const player = new OnnxPlayer({ descriptor: descriptor(), role: 'goat', backend });
    const controller = new AbortController();
    controller.abort();
    await expect(
      player.chooseAction(initialState(), LEGAL_PLACEMENTS, controller.signal),
    ).rejects.toThrow(InferenceCancelledError);
    expect(backend.predictCalls).toHaveLength(0);
  });

  it('honors a signal aborted while inference is in flight', async () => {
    const backend: InferenceBackend = {
      async ensureSession() {},
      predict: () =>
        new Promise<Float32Array>((resolve) => {
          setTimeout(() => resolve(logitsWithMaxAt(12)), 20);
        }),
      async dispose() {},
    };
    const player = new OnnxPlayer({ descriptor: descriptor(), role: 'goat', backend });
    const controller = new AbortController();
    const pending = player.chooseAction(initialState(), LEGAL_PLACEMENTS, controller.signal);
    setTimeout(() => controller.abort(), 5);
    await expect(pending).rejects.toThrow(InferenceCancelledError);
  });
});
