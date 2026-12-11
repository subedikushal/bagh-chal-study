import { describe, expect, it } from 'vitest';
import {
  maskedArgmax,
  sha256Hex,
  validateLogits,
  validateObservation,
  verifyModelBytes,
} from './onnxInference';

describe('maskedArgmax', () => {
  it('returns the index of the maximum legal logit', () => {
    const logits = [0.1, 0.9, 0.5, 0.7];
    const mask = [1, 1, 1, 1];
    expect(maskedArgmax(logits, mask)).toBe(1);
  });

  it('ignores illegal actions even when they have the highest logit', () => {
    const logits = [0.1, 5.0, 0.5, 0.7];
    const mask = [1, 0, 1, 1];
    expect(maskedArgmax(logits, mask)).toBe(3);
  });

  it('resolves ties to the lowest index (deterministic)', () => {
    const logits = [0.5, 0.9, 0.9, 0.1];
    const mask = [1, 1, 1, 1];
    expect(maskedArgmax(logits, mask)).toBe(1);
  });

  it('returns -1 when no action is legal', () => {
    const logits = [0.5, 0.9];
    const mask = [0, 0];
    expect(maskedArgmax(logits, mask)).toBe(-1);
  });

  it('skips non-finite logits on legal actions', () => {
    const logits = [Number.NaN, Number.POSITIVE_INFINITY, 0.2, -Number.NEGATIVE_INFINITY];
    const mask = [1, 1, 1, 1];
    expect(maskedArgmax(logits, mask)).toBe(2);
  });
});

describe('validateLogits', () => {
  it('accepts a 650-float finite vector', () => {
    expect(() => validateLogits(new Float32Array(650))).not.toThrow();
  });

  it('rejects the wrong length', () => {
    expect(() => validateLogits(new Float32Array(649))).toThrow(/650/);
  });

  it('rejects non-finite values', () => {
    const logits = new Float32Array(650);
    logits[10] = Number.NaN;
    expect(() => validateLogits(logits)).toThrow(/Non-finite/);
  });
});

describe('validateObservation', () => {
  it('accepts a 54-float vector', () => {
    expect(() => validateObservation(new Float32Array(54))).not.toThrow();
  });

  it('rejects the wrong length', () => {
    expect(() => validateObservation(new Float32Array(53))).toThrow(/54/);
  });
});

describe('sha256Hex', () => {
  it('computes the known digest of the empty buffer', async () => {
    const digest = await sha256Hex(new ArrayBuffer(0));
    if (digest === null) {
      // WebCrypto unavailable in this environment — nothing to assert.
      return;
    }
    expect(digest).toBe(
      'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    );
  });
});

describe('verifyModelBytes', () => {
  const bytes = new TextEncoder().encode('model-bytes').buffer as ArrayBuffer;

  it('verifies matching checksums', async () => {
    const expected = await sha256Hex(bytes);
    if (expected === null) return;
    await expect(verifyModelBytes(bytes, expected)).resolves.toEqual({ verified: true });
  });

  it('throws on a checksum mismatch', async () => {
    const expected = await sha256Hex(bytes);
    if (expected === null) return;
    const wrong = 'b'.repeat(64);
    await expect(verifyModelBytes(bytes, wrong)).rejects.toThrow(/checksum mismatch/);
  });

  it('accepts uppercase expected digests', async () => {
    const expected = (await sha256Hex(bytes))?.toUpperCase();
    if (!expected) return;
    await expect(verifyModelBytes(bytes, expected)).resolves.toMatchObject({ verified: true });
  });
});
