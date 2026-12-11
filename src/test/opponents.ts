import { ACTION_SCHEMA, OBSERVATION_SCHEMA } from '../game/encoding';
import type { AlgorithmDescriptor, ModelMetadata, Rating, RoleRatings } from '../computer/types';

/** Builders for opponent descriptors used across the tests; never imported by production code. */

const SHA_GOAT = 'a'.repeat(64);
const SHA_TIGER = 'b'.repeat(64);

export const rating = (elo: number, halfWidth = 30): Rating => ({ elo, lo: elo - halfWidth, hi: elo + halfWidth });

export const ratings = (goat: number, tiger = goat): RoleRatings => ({ goat: rating(goat), tiger: rating(tiger) });

/** A network opponent whose exported checkpoint is rated `goat` / `tiger` (its typical rating is 10 higher). */
export function networkDescriptor(
  algorithmId: string,
  displayName: string,
  elo: { goat: number; tiger: number } = { goat: 300, tiger: 300 },
): AlgorithmDescriptor {
  const metadata: ModelMetadata = {
    algorithmId,
    displayName,
    artifacts: { goat: `${algorithmId}/goat.onnx`, tiger: `${algorithmId}/tiger.onnx` },
    checksums: { goat: SHA_GOAT, tiger: SHA_TIGER },
    observationSchema: OBSERVATION_SCHEMA,
    actionSchema: ACTION_SCHEMA,
    training: { seed: 42, stepsPerRole: 1000, unit: 'agent steps', hyperparameters: {} },
    checkpointRatings: ratings(elo.goat, elo.tiger),
    selection: 'Representative chain: seed 42, the median of 8 seeds.',
    createdAt: '2026-08-17T00:00:00.000Z',
    framework: 'pytorch 2.13.0',
  };
  return {
    algorithmId,
    displayName,
    family: 'reinforcement-learning',
    summary: `${displayName} test network`,
    strategy: 'policy',
    ratings: ratings(elo.goat + 10, elo.tiger + 10),
    metadata,
  };
}

/** A fixed-depth alpha-beta opponent rated `elo` in both roles. */
export function searchDescriptor(depth: number, elo: number): AlgorithmDescriptor {
  return {
    algorithmId: `alphabeta-${depth}`,
    displayName: `Alpha-beta, depth ${depth}`,
    family: 'search',
    summary: `Search ${depth} plies ahead`,
    strategy: 'alphabeta',
    depth,
    ratings: ratings(elo),
  };
}
