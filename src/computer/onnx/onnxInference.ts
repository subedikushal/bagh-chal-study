import { ACTION_COUNT, OBSERVATION_DIM } from '../../game/encoding';
import type { Sha256 } from '../types';

/**
 * Inference primitives shared by the main-thread and Web Worker backends.
 * Kept free of any DOM/Worker-specific code so both environments (and the
 * Node integration test) can use it.
 */

export const INPUT_NAME = 'observation';
export const OUTPUT_NAME = 'logits';

/**
 * Deterministic argmax over the masked logits: illegal actions (mask 0) are
 * forced to -Infinity before the max, ties resolve to the lowest index, and
 * -1 is returned when no action is legal.
 */
export function maskedArgmax(logits: ArrayLike<number>, mask: ArrayLike<number>): number {
  let best = -1;
  let bestValue = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    if (mask[i] !== 1) continue;
    const v = logits[i];
    if (!Number.isFinite(v)) continue;
    if (v > bestValue) {
      bestValue = v;
      best = i;
    }
  }
  return best;
}

/** SHA-256 of raw bytes as lowercase hex; null when WebCrypto is unavailable. */
export async function sha256Hex(bytes: ArrayBuffer): Promise<Sha256 | null> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) return null;
  const digest = await subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

/**
 * Verify a downloaded model against its expected SHA-256. When WebCrypto is
 * unavailable (insecure context) the check is skipped and `verified` is
 * false with a warning — a mismatch is always fatal.
 */
export async function verifyModelBytes(
  bytes: ArrayBuffer,
  expectedSha256: Sha256,
): Promise<{ verified: boolean; warning?: string }> {
  const actual = await sha256Hex(bytes);
  if (actual === null) {
    return {
      verified: false,
      warning: 'SHA-256 verification skipped: WebCrypto is unavailable in this context',
    };
  }
  if (actual !== expectedSha256.toLowerCase()) {
    throw new Error(`Model checksum mismatch: expected ${expectedSha256}, got ${actual}`);
  }
  return { verified: true };
}

/** Validate a logits tensor against the canonical action space. */
export function validateLogits(logits: ArrayLike<number>): void {
  if (logits.length !== ACTION_COUNT) {
    throw new Error(`Expected ${ACTION_COUNT} logits, got ${logits.length}`);
  }
  for (let i = 0; i < logits.length; i += 1) {
    if (!Number.isFinite(logits[i])) {
      throw new Error(`Non-finite logit at index ${i}`);
    }
  }
}

/** Validate an observation vector against the canonical schema. */
export function validateObservation(observation: ArrayLike<number>): void {
  if (observation.length !== OBSERVATION_DIM) {
    throw new Error(`Expected ${OBSERVATION_DIM} observation floats, got ${observation.length}`);
  }
}
