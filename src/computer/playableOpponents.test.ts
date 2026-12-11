import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { networkDescriptor } from '../test/opponents';
import { loadPlayableOpponents } from './playableOpponents';
import type { FetchLike } from './registry';

const registry = JSON.parse(readFileSync('public/models/registry.json', 'utf8'));
const published = JSON.parse(readFileSync('public/opponents.json', 'utf8'));

function serve(config: unknown, status = 200, models = registry): FetchLike {
  return async (url) => {
    if (url === '/models/registry.json') return { ok: true, status: 200, json: async () => models };
    expect(url).toBe('/opponents.json');
    return { ok: status === 200, status, json: async () => config };
  };
}

describe('playable opponents', () => {
  it('offers only enabled opponents with published artifacts or a search descriptor', async () => {
    const opponents = await loadPlayableOpponents(serve(published));
    expect(opponents.map((o) => o.algorithmId)).toEqual(
      registry.algorithms.map((entry: { algorithmId: string }) => entry.algorithmId)
        .filter((id: string) => published.enabled.includes(id)),
    );
  });

  it('can enable other registered players and ignores duplicates and unknown IDs', async () => {
    const opponents = await loadPlayableOpponents(
      serve({ enabled: ['unknown', 'ppo', 'alphabeta-1', 'ppo'] }, 200, {
        algorithms: [networkDescriptor('ppo', 'PPO'), registry.algorithms.find((a: { algorithmId: string }) => a.algorithmId === 'alphabeta-1')],
      }),
    );
    expect(opponents.map((o) => o.algorithmId)).toEqual(['ppo', 'alphabeta-1']);
  });

  it('allows an empty list', async () => {
    await expect(loadPlayableOpponents(serve({ enabled: [] }))).resolves.toEqual([]);
  });

  it.each([{}, null, { enabled: 'ppo' }, { enabled: ['ppo', 1] }])(
    'rejects malformed configuration',
    async (config) => {
      await expect(loadPlayableOpponents(serve(config))).rejects.toThrow(/enabled array/);
    },
  );

  it('does not expose the registry when the configuration is missing', async () => {
    await expect(loadPlayableOpponents(serve(null, 404))).rejects.toThrow(/HTTP 404/);
  });
});
