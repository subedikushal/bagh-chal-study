import type { AlgorithmDescriptor, Rating } from './types';
import type { Player } from '../game/types';

/**
 * The rating of the opponent you actually play when `algorithm` plays `role`: the exported checkpoint's own rating for a
 * network, the anchor's rating for an alpha-beta search.
 */
export const ratingFor = (algorithm: AlgorithmDescriptor, role: Player): Rating =>
  algorithm.metadata?.checkpointRatings[role] ?? algorithm.ratings[role];

/** The strength the setup screen preselects: a medium opponent, beatable by a new player who thinks. */
export const DEFAULT_ELO = 300;

/** The opponent whose rating for `role` is closest to `DEFAULT_ELO`; the first such one on a tie. */
export const defaultOpponent = (algorithms: readonly AlgorithmDescriptor[], role: Player): AlgorithmDescriptor | undefined =>
  algorithms.reduce<AlgorithmDescriptor | undefined>(
    (best, candidate) =>
      best === undefined ||
      Math.abs(ratingFor(candidate, role).elo - DEFAULT_ELO) < Math.abs(ratingFor(best, role).elo - DEFAULT_ELO)
        ? candidate
        : best,
    undefined,
  );
