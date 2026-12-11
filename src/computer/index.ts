export type {
  AlgorithmDescriptor,
  ComputerPlayer,
  EncodedAction,
  GameConfig,
  ModelArtifacts,
  ModelMetadata,
  ModelRegistryFile,
  OpponentFamily,
  PlayerStrategy,
  Rating,
  RoleRatings,
  Sha256,
} from './types';
export { DEFAULT_ELO, defaultOpponent, ratingFor } from './strength';
export { AlphaBetaPlayer } from './alphabeta/alphabetaPlayer';
export {
  InferenceCancelledError,
  ModelOutputError,
  computerSide,
  isComputerConfig,
} from './types';

export { fetchRegistry, validateRegistry } from './registry';
export type { FetchLike } from './registry';

export {
  createPlayer,
  hasPlayerFactory,
  registerPlayerFactory,
  setSharedBackend,
} from './playerFactory';
export type { PlayerFactory, PlayerFactoryContext } from './playerFactory';

export type { InferenceBackend } from './onnx/backend';
export { MainThreadInferenceBackend } from './onnx/mainThreadBackend';
export { WorkerInferenceBackend } from './onnx/workerBackend';
export { createInferenceBackend } from './onnx/createBackend';
export { OnnxPlayer } from './onnx/onnxPlayer';
export type { OnnxPlayerOptions } from './onnx/onnxPlayer';
export {
  INPUT_NAME,
  OUTPUT_NAME,
  maskedArgmax,
  sha256Hex,
  validateLogits,
  validateObservation,
  verifyModelBytes,
} from './onnx/onnxInference';
