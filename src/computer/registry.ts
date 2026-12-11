import { ACTION_SCHEMA, OBSERVATION_SCHEMA } from '../game/encoding';
import type {
  AlgorithmDescriptor,
  ModelMetadata,
  ModelRegistryFile,
  OpponentFamily,
  PlayerStrategy,
  Rating,
  RoleRatings,
} from './types';

/** Validate the registry produced by the research export before constructing players. */

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);

const FAMILIES: readonly OpponentFamily[] = ['reinforcement-learning', 'search'];

function requireString(obj: Record<string, unknown>, key: string, where: string): string {
  const v = obj[key];
  if (typeof v !== 'string' || v.length === 0) {
    throw new Error(`Invalid registry: ${where}.${key} must be a non-empty string`);
  }
  return v;
}

function requireNumber(obj: Record<string, unknown>, key: string, where: string): number {
  const v = obj[key];
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    throw new Error(`Invalid registry: ${where}.${key} must be a finite number`);
  }
  return v;
}

function parseRating(raw: unknown, where: string): Rating {
  if (!isRecord(raw)) throw new Error(`Invalid registry: ${where} must be an object`);
  const rating = { elo: requireNumber(raw, 'elo', where), lo: requireNumber(raw, 'lo', where), hi: requireNumber(raw, 'hi', where) };
  if (rating.lo > rating.elo || rating.elo > rating.hi) {
    throw new Error(`Invalid registry: ${where} must satisfy lo <= elo <= hi`);
  }
  return rating;
}

function parseRoleRatings(raw: unknown, where: string): RoleRatings {
  if (!isRecord(raw)) throw new Error(`Invalid registry: ${where} must be an object`);
  return { goat: parseRating(raw.goat, `${where}.goat`), tiger: parseRating(raw.tiger, `${where}.tiger`) };
}

function validateMetadata(raw: unknown, algorithmId: string): ModelMetadata {
  const where = `algorithms[${algorithmId}].metadata`;
  if (!isRecord(raw)) throw new Error(`Invalid registry: ${where} must be an object`);
  const artifacts = raw.artifacts;
  if (!isRecord(artifacts) || typeof artifacts.goat !== 'string' || typeof artifacts.tiger !== 'string') {
    throw new Error(`Invalid registry: ${where}.artifacts must name goat and tiger artifacts`);
  }
  const training = raw.training;
  if (!isRecord(training) || typeof training.seed !== 'number' || typeof training.stepsPerRole !== 'number') {
    throw new Error(`Invalid registry: ${where}.training must include numeric seed and stepsPerRole`);
  }
  const checksums = raw.checksums;
  if (
    !isRecord(checksums) ||
    typeof checksums.goat !== 'string' ||
    !/^[0-9a-f]{64}$/i.test(checksums.goat) ||
    typeof checksums.tiger !== 'string' ||
    !/^[0-9a-f]{64}$/i.test(checksums.tiger)
  ) {
    throw new Error(`Invalid registry: ${where}.checksums must be 64-char hex SHA-256 digests`);
  }
  const metadata: ModelMetadata = {
    algorithmId: requireString(raw, 'algorithmId', where),
    displayName: requireString(raw, 'displayName', where),
    artifacts: { goat: artifacts.goat, tiger: artifacts.tiger },
    checksums: { goat: checksums.goat, tiger: checksums.tiger },
    observationSchema: requireString(raw, 'observationSchema', where),
    actionSchema: requireString(raw, 'actionSchema', where),
    training: {
      seed: training.seed,
      stepsPerRole: training.stepsPerRole,
      unit: requireString(training, 'unit', `${where}.training`),
      hyperparameters: isRecord(training.hyperparameters) ? training.hyperparameters : {},
    },
    checkpointRatings: parseRoleRatings(raw.checkpointRatings, `${where}.checkpointRatings`),
    selection: requireString(raw, 'selection', where),
    createdAt: requireString(raw, 'createdAt', where),
    framework: requireString(raw, 'framework', where),
  };
  if (typeof raw.gitCommit === 'string') metadata.gitCommit = raw.gitCommit;
  if (typeof raw.onnxParityMaxDiff === 'number') metadata.onnxParityMaxDiff = raw.onnxParityMaxDiff;
  if (typeof raw.notes === 'string') metadata.notes = raw.notes;

  // Schema ids must match the canonical encodings this build implements.
  if (metadata.observationSchema !== OBSERVATION_SCHEMA) {
    throw new Error(
      `Incompatible model ${algorithmId}: observation schema ${metadata.observationSchema} != ${OBSERVATION_SCHEMA}`,
    );
  }
  if (metadata.actionSchema !== ACTION_SCHEMA) {
    throw new Error(`Incompatible model ${algorithmId}: action schema ${metadata.actionSchema} != ${ACTION_SCHEMA}`);
  }
  if (metadata.algorithmId !== algorithmId) {
    throw new Error(`Invalid registry: metadata.algorithmId does not match the entry id`);
  }
  return metadata;
}

/** Structural validation; throws on anything the game cannot safely offer. */
export function validateRegistry(raw: unknown): ModelRegistryFile {
  if (!isRecord(raw)) throw new Error('Invalid registry: top level must be an object');
  if (!Array.isArray(raw.algorithms)) throw new Error('Invalid registry: algorithms must be an array');
  const algorithms: AlgorithmDescriptor[] = raw.algorithms.map((entry, i) => {
    const where = `algorithms[${i}]`;
    if (!isRecord(entry)) throw new Error(`Invalid registry: ${where} must be an object`);
    const algorithmId = requireString(entry, 'algorithmId', where);
    const family = requireString(entry, 'family', where);
    if (!(FAMILIES as readonly string[]).includes(family)) {
      throw new Error(`Invalid registry: ${where}.family must be one of ${FAMILIES.join(', ')}`);
    }
    const strategy = (entry.strategy ?? 'policy') as PlayerStrategy;
    if (strategy !== 'policy' && strategy !== 'alphabeta') {
      throw new Error(`Invalid registry: ${where}.strategy must be "policy" or "alphabeta"`);
    }
    const descriptor: AlgorithmDescriptor = {
      algorithmId,
      displayName: requireString(entry, 'displayName', where),
      family: family as OpponentFamily,
      summary: requireString(entry, 'summary', where),
      strategy,
      ratings: parseRoleRatings(entry.ratings, `${where}.ratings`),
    };
    if (strategy === 'alphabeta') {
      const depth = requireNumber(entry, 'depth', where);
      if (!Number.isInteger(depth) || depth < 1 || depth > 8) {
        throw new Error(`Invalid registry: ${where}.depth must be an integer between 1 and 8`);
      }
      descriptor.depth = depth;
    } else {
      descriptor.metadata = validateMetadata(entry.metadata, algorithmId);
    }
    return descriptor;
  });
  const ids = new Set(algorithms.map((a) => a.algorithmId));
  if (ids.size !== algorithms.length) throw new Error('Invalid registry: duplicate algorithm ids');
  return { algorithms };
}

export type FetchLike = (url: string) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

/** Fetch and validate the registry. `fetchImpl` is injectable for tests. */
export async function fetchRegistry(
  url = '/models/registry.json',
  fetchImpl: FetchLike = fetch,
): Promise<ModelRegistryFile> {
  let response;
  try {
    response = await fetchImpl(url);
  } catch (err) {
    throw new Error(`Failed to load model registry at ${url}`, { cause: err });
  }
  if (!response.ok) {
    throw new Error(`Model registry request failed with HTTP ${response.status}`);
  }
  let raw: unknown;
  try {
    raw = await response.json();
  } catch (err) {
    throw new Error('Model registry is not valid JSON', { cause: err });
  }
  return validateRegistry(raw);
}
