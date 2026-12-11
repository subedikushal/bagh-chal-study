import { fetchRegistry, type FetchLike } from './registry';
import type { AlgorithmDescriptor } from './types';

/** Intersect the publisher's allowlist with the validated tournament registry. */
export async function loadPlayableOpponents(
  fetchImpl: FetchLike = fetch,
): Promise<AlgorithmDescriptor[]> {
  const [registry, response] = await Promise.all([
    fetchRegistry('/models/registry.json', fetchImpl),
    fetchImpl('/opponents.json'),
  ]);
  if (!response.ok) {
    throw new Error(`Opponent configuration request failed with HTTP ${response.status}`);
  }
  const config: unknown = await response.json();
  if (
    !config ||
    typeof config !== 'object' ||
    !('enabled' in config) ||
    !Array.isArray(config.enabled) ||
    !config.enabled.every((id) => typeof id === 'string')
  ) {
    throw new Error('opponents.json must contain an enabled array of opponent IDs.');
  }
  const enabled = new Set(config.enabled);
  return registry.algorithms.filter((opponent) => enabled.has(opponent.algorithmId));
}
