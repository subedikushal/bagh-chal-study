import type { Player } from '../game/types';
import { AlphaBetaPlayer } from './alphabeta/alphabetaPlayer';
import { createInferenceBackend } from './onnx/createBackend';
import { OnnxPlayer } from './onnx/onnxPlayer';
import type { InferenceBackend } from './onnx/backend';
import type { AlgorithmDescriptor, ComputerPlayer } from './types';

/**
 * Player factory registry. New algorithms plug in by registering a factory for their algorithm id; the game component
 * only ever calls createPlayer, so it never needs to change when a new algorithm is added.
 */

export interface PlayerFactoryContext {
  descriptor: AlgorithmDescriptor;
  role: Player;
  /** Injected for tests; a backend is created on demand otherwise. */
  backend?: InferenceBackend;
  baseUrl?: string;
}

export type PlayerFactory = (context: PlayerFactoryContext) => ComputerPlayer;

const factories = new Map<string, PlayerFactory>();

/**
 * One shared backend per page so the ONNX session cache (per algorithm:role)
 * survives across player instances and restarts.
 */
let sharedBackend: InferenceBackend | null = null;
function getSharedBackend(): InferenceBackend {
  if (!sharedBackend) sharedBackend = createInferenceBackend();
  return sharedBackend;
}

/** Test hook: replace (or clear) the shared backend. */
export function setSharedBackend(backend: InferenceBackend | null): void {
  sharedBackend = backend;
}

/**
 * Default: an opponent with `strategy: "alphabeta"` searches the game tree; every other opponent plays the masked argmax
 * of its exported ONNX policy.
 */
const defaultFactory: PlayerFactory = ({ descriptor, role, backend, baseUrl }) => {
  if (descriptor.strategy === 'alphabeta') return new AlphaBetaPlayer({ descriptor });
  return new OnnxPlayer({ descriptor, role, backend: backend ?? getSharedBackend(), baseUrl });
};

export function registerPlayerFactory(algorithmId: string, factory: PlayerFactory): void {
  factories.set(algorithmId, factory);
}

export function hasPlayerFactory(algorithmId: string): boolean {
  return factories.has(algorithmId);
}

export function createPlayer(context: PlayerFactoryContext): ComputerPlayer {
  const factory = factories.get(context.descriptor.algorithmId) ?? defaultFactory;
  return factory(context);
}
