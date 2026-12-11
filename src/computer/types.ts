import type { GameState, Player } from '../game/types';

/**
 * Computer-player layer. React components never contain RL logic: they ask a
 * ComputerPlayer for an EncodedAction and the rule engine re-validates it
 * before anything is applied.
 */

/** A model's output: one id from the canonical 650-action space. */
export interface EncodedAction {
  readonly actionId: number;
}

/**
 * A player that chooses actions for the computer side. Implementations must
 * only return actions that are legal in `state` (the legal ids are passed in
 * so the implementation can mask its output); the engine still re-validates.
 */
export interface ComputerPlayer {
  chooseAction(
    state: GameState,
    legalActionIds: number[],
    signal?: AbortSignal,
  ): Promise<EncodedAction>;
}

/** Raised when a model produces output that cannot be turned into a legal move. */
export class ModelOutputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ModelOutputError';
  }
}

/** Thrown when an in-flight inference is superseded (undo, restart, unmount). */
export class InferenceCancelledError extends Error {
  constructor() {
    super('Inference cancelled');
    this.name = 'InferenceCancelledError';
  }
}

/** SHA-256 hex digest of a model artifact. */
export type Sha256 = string;

/**
 * Strength of a computer opponent as an Elo rating with a 95% interval, on the scale of the calibrated ladder: uniform
 * random play is 0, a depth-2 alpha-beta search is about 627. Ratings are per role: they say how strong the opponent is
 * when it plays that side.
 */
export interface Rating {
  elo: number;
  lo: number;
  hi: number;
}

export interface RoleRatings {
  goat: Rating;
  tiger: Rating;
}

/**
 * How the computer turns its knowledge into a move: `policy` plays the masked argmax of an exported network,
 * `alphabeta` searches the game tree to a fixed depth.
 */
export type PlayerStrategy = 'policy' | 'alphabeta';

/** Which group an opponent belongs to in the selector. */
export type OpponentFamily = 'reinforcement-learning' | 'search';

export interface ModelArtifacts {
  /** Artifact paths relative to the models base URL (e.g. "ppo/goat.onnx"). */
  goat: string;
  tiger: string;
}

export interface ModelMetadata {
  algorithmId: string;
  displayName: string;
  artifacts: ModelArtifacts;
  checksums: { goat: Sha256; tiger: Sha256 };
  observationSchema: string;
  actionSchema: string;
  training: {
    seed: number;
    /** Training budget per role, in `unit`s. */
    stepsPerRole: number;
    unit: string;
    hyperparameters: Record<string, unknown>;
  };
  /** Rating of exactly this checkpoint (policy play, 200 games against each anchor of the ladder). */
  checkpointRatings: RoleRatings;
  /** How this chain was chosen among the trained seeds. */
  selection: string;
  /** ISO-8601 timestamp of the end of training. */
  createdAt: string;
  /** e.g. "pytorch 2.13.0". */
  framework: string;
  gitCommit?: string;
  /** Largest logit difference between PyTorch and ONNX Runtime on random positions. */
  onnxParityMaxDiff?: number;
  notes?: string;
}

/** One selectable computer opponent. */
export interface AlgorithmDescriptor {
  algorithmId: string;
  displayName: string;
  family: OpponentFamily;
  /** One sentence for the opponent card. */
  summary: string;
  /** How the computer plays; defaults to the network policy. */
  strategy?: PlayerStrategy;
  /** Search depth in plies (alpha-beta opponents). */
  depth?: number;
  /** Typical strength per role: the mean over the trained seeds, or the anchor's own rating for alpha-beta. */
  ratings: RoleRatings;
  /** The exported model (network opponents only). */
  metadata?: ModelMetadata;
}

/** All exported opponents and their measured ratings, before the publication filter. */
export interface ModelRegistryFile {
  algorithms: AlgorithmDescriptor[];
}

/** Pre-game configuration. Goats always move first regardless of side. */
export type GameConfig =
  | { mode: 'local' }
  | { mode: 'computer'; humanSide: Player; algorithmId: string };

export const isComputerConfig = (config: GameConfig): config is Extract<GameConfig, { mode: 'computer' }> =>
  config.mode === 'computer';

export const computerSide = (config: GameConfig): Player | null =>
  config.mode === 'computer' ? (config.humanSide === 'goat' ? 'tiger' : 'goat') : null;
