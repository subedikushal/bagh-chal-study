import type { Sha256 } from '../types';

/**
 * Session-level inference abstraction. Implementations cache one ONNX
 * session per key (the player uses `${algorithmId}:${role}`) and return raw
 * logits; masking and validation happen in the player, not here.
 */
export interface InferenceBackend {
  /** Download (once), checksum-verify, and create a session for `key`. */
  ensureSession(key: string, modelUrl: string, expectedSha256: Sha256): Promise<void>;
  /** Run the cached session; resolves the raw logits vector. */
  predict(key: string, observation: Float32Array): Promise<Float32Array>;
  /** Release all sessions. */
  dispose(): Promise<void>;
}
