import { describe, expect, it } from 'vitest';
import { fetchRegistry, validateRegistry } from './registry';
import type { FetchLike } from './registry';
import { networkDescriptor, searchDescriptor } from '../test/opponents';
import type { ModelRegistryFile } from './types';

function validRegistry(): ModelRegistryFile {
  return { algorithms: [networkDescriptor('ppo', 'PPO', { goat: 240, tiger: 370 }), searchDescriptor(2, 627)] };
}

/** A registry entry as parsed from JSON, so tests can corrupt fields freely. */
const entryOf = (registry: ModelRegistryFile, index = 0) => registry.algorithms[index] as unknown as Record<string, any>;

describe('validateRegistry', () => {
  it('accepts a valid registry with a network and a search opponent', () => {
    const registry = validRegistry();
    expect(validateRegistry(registry)).toEqual(registry);
  });

  it('defaults the strategy to the network policy', () => {
    const registry = validRegistry();
    delete entryOf(registry).strategy;
    expect(validateRegistry(registry).algorithms[0].strategy).toBe('policy');
  });

  it('rejects an unknown strategy', () => {
    const registry = validRegistry();
    entryOf(registry).strategy = 'minimax';
    expect(() => validateRegistry(registry)).toThrow(/strategy/);
  });

  it('rejects an unknown family', () => {
    const registry = validRegistry();
    entryOf(registry).family = 'planning';
    expect(() => validateRegistry(registry)).toThrow(/family/);
  });

  it('requires ratings whose interval contains the estimate', () => {
    const registry = validRegistry();
    entryOf(registry).ratings.goat = { elo: 100, lo: 150, hi: 200 };
    expect(() => validateRegistry(registry)).toThrow(/lo <= elo <= hi/);
  });

  it('rejects missing or non-finite ratings', () => {
    const registry = validRegistry();
    delete entryOf(registry).ratings.tiger;
    expect(() => validateRegistry(registry)).toThrow(/ratings\.tiger/);
    const nan = validRegistry();
    entryOf(nan).ratings.goat.elo = Number.NaN;
    expect(() => validateRegistry(nan)).toThrow(/finite/);
  });

  it('requires a checkpoint rating for a network', () => {
    const registry = validRegistry();
    delete entryOf(registry).metadata.checkpointRatings;
    expect(() => validateRegistry(registry)).toThrow(/checkpointRatings/);
  });

  it('requires an integer search depth for an alpha-beta entry', () => {
    const registry = validRegistry();
    entryOf(registry, 1).depth = 2.5;
    expect(() => validateRegistry(registry)).toThrow(/depth/);
    delete entryOf(registry, 1).depth;
    expect(() => validateRegistry(registry)).toThrow(/depth/);
  });

  it('requires exported model metadata for a network', () => {
    const registry = validRegistry();
    delete entryOf(registry).metadata;
    expect(() => validateRegistry(registry)).toThrow(/metadata/);
  });

  it('does not require metadata for a search opponent', () => {
    expect(validateRegistry(validRegistry()).algorithms[1].metadata).toBeUndefined();
  });

  it('rejects a missing algorithms array', () => {
    expect(() => validateRegistry({})).toThrow(/algorithms/);
  });

  it('rejects duplicate algorithm ids', () => {
    const registry = validRegistry();
    registry.algorithms.push({ ...registry.algorithms[0] });
    expect(() => validateRegistry(registry)).toThrow(/duplicate/);
  });

  it('rejects incompatible observation schemas', () => {
    const registry = validRegistry();
    entryOf(registry).metadata.observationSchema = 'other-observation';
    expect(() => validateRegistry(registry)).toThrow(/observation schema/);
  });

  it('rejects incompatible action schemas', () => {
    const registry = validRegistry();
    entryOf(registry).metadata.actionSchema = 'other-action';
    expect(() => validateRegistry(registry)).toThrow(/action schema/);
  });

  it('rejects malformed checksums', () => {
    const registry = validRegistry();
    entryOf(registry).metadata.checksums = { goat: 'xyz', tiger: 'a'.repeat(64) };
    expect(() => validateRegistry(registry)).toThrow(/checksums/);
  });

  it('rejects missing artifacts', () => {
    const registry = validRegistry();
    delete entryOf(registry).metadata.artifacts.tiger;
    expect(() => validateRegistry(registry)).toThrow(/artifacts/);
  });

  it('rejects a metadata algorithmId that mismatches the entry', () => {
    const registry = validRegistry();
    entryOf(registry).metadata.algorithmId = 'muzero';
    expect(() => validateRegistry(registry)).toThrow(/algorithmId/);
  });

  it('rejects non-object input', () => {
    expect(() => validateRegistry(null)).toThrow(/top level/);
    expect(() => validateRegistry([])).toThrow(/top level/);
  });
});

describe('fetchRegistry', () => {
  const okResponse = (body: unknown) => ({ ok: true, status: 200, json: async () => body });

  it('fetches and validates the registry', async () => {
    const registry = validRegistry();
    const fetchImpl: FetchLike = async () => okResponse(registry) as never;
    await expect(fetchRegistry('/models/registry.json', fetchImpl)).resolves.toEqual(registry);
  });

  it('passes a custom URL to the injected fetch', async () => {
    const seen: string[] = [];
    const fetchImpl: FetchLike = async (url) => {
      seen.push(url);
      return okResponse(validRegistry()) as never;
    };
    await fetchRegistry('/custom/registry.json', fetchImpl);
    expect(seen).toEqual(['/custom/registry.json']);
  });

  it('surfaces HTTP failures', async () => {
    const fetchImpl: FetchLike = async () => ({ ok: false, status: 404, json: async () => ({}) }) as never;
    await expect(fetchRegistry('x', fetchImpl)).rejects.toThrow(/HTTP 404/);
  });

  it('surfaces invalid JSON', async () => {
    const fetchImpl: FetchLike = async () =>
      ({
        ok: true,
        status: 200,
        json: async () => {
          throw new Error('bad json');
        },
      }) as never;
    await expect(fetchRegistry('x', fetchImpl)).rejects.toThrow(/not valid JSON/);
  });

  it('surfaces network failures', async () => {
    const fetchImpl: FetchLike = async () => {
      throw new Error('offline');
    };
    await expect(fetchRegistry('x', fetchImpl)).rejects.toThrow(/Failed to load model registry/);
  });

  it('rejects a fetchable but invalid registry', async () => {
    const fetchImpl: FetchLike = async () => okResponse({ algorithms: 'none' }) as never;
    await expect(fetchRegistry('x', fetchImpl)).rejects.toThrow(/algorithms/);
  });
});
