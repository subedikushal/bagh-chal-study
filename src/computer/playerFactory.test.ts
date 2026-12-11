import { afterEach, describe, expect, it } from 'vitest';
import type { AlgorithmDescriptor, ComputerPlayer, EncodedAction } from './types';
import { AlphaBetaPlayer } from './alphabeta/alphabetaPlayer';
import { createPlayer, hasPlayerFactory, registerPlayerFactory, setSharedBackend } from './playerFactory';
import { OnnxPlayer } from './onnx/onnxPlayer';
import { networkDescriptor, searchDescriptor } from '../test/opponents';

class StubPlayer implements ComputerPlayer {
  async chooseAction(): Promise<EncodedAction> {
    return { actionId: 12 };
  }
}

afterEach(() => {
  setSharedBackend(null);
});

describe('player factory registry', () => {
  it.each(['goat', 'tiger'] as const)('uses the ONNX player for a network opponent (%s role)', (role) => {
    expect(createPlayer({ descriptor: networkDescriptor('ppo', 'PPO'), role })).toBeInstanceOf(OnnxPlayer);
  });

  it.each(['goat', 'tiger'] as const)('uses the alpha-beta player for a search opponent (%s role)', (role) => {
    expect(createPlayer({ descriptor: searchDescriptor(3, 649), role })).toBeInstanceOf(AlphaBetaPlayer);
  });

  it('uses a registered factory when one exists', () => {
    registerPlayerFactory('custom', () => new StubPlayer());
    const descriptor: AlgorithmDescriptor = { ...networkDescriptor('custom', 'Custom') };
    expect(createPlayer({ descriptor, role: 'tiger' })).toBeInstanceOf(StubPlayer);
    expect(hasPlayerFactory('custom')).toBe(true);
  });

  it('keeps the default factory for other opponents after a registration', () => {
    registerPlayerFactory('custom', () => new StubPlayer());
    expect(createPlayer({ descriptor: networkDescriptor('a2c', 'A2C'), role: 'goat' })).toBeInstanceOf(OnnxPlayer);
  });

  it('passes an injected backend to a network player', () => {
    const backend = {
      async ensureSession() {},
      async predict() {
        return new Float32Array(650);
      },
      async dispose() {},
    };
    expect(createPlayer({ descriptor: networkDescriptor('a2c', 'A2C'), role: 'goat', backend })).toBeInstanceOf(OnnxPlayer);
  });
});
