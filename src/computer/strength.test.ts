import { describe, expect, it } from 'vitest';
import { defaultOpponent, ratingFor } from './strength';
import { networkDescriptor, searchDescriptor } from '../test/opponents';

describe('ratingFor', () => {
  it("is the shipped checkpoint's own rating for a network, not the typical one", () => {
    const network = networkDescriptor('ppo', 'PPO', { goat: 240, tiger: 370 });
    expect(ratingFor(network, 'goat').elo).toBe(240);
    expect(ratingFor(network, 'tiger').elo).toBe(370);
    expect(network.ratings.goat.elo).toBe(250);
  });

  it("is the anchor's rating for a search opponent", () => {
    expect(ratingFor(searchDescriptor(2, 627), 'goat').elo).toBe(627);
  });
});

describe('defaultOpponent', () => {
  const ladder = [
    networkDescriptor('weak', 'Weak', { goat: -280, tiger: 100 }),
    networkDescriptor('mid', 'Mid', { goat: 140, tiger: 290 }),
    searchDescriptor(2, 627),
  ];

  it('is the opponent closest to a medium strength for the computer role', () => {
    expect(defaultOpponent(ladder, 'tiger')?.algorithmId).toBe('mid');
    expect(defaultOpponent(ladder, 'goat')?.algorithmId).toBe('mid');
  });

  it('follows the role: a different opponent can be closest for each side', () => {
    const list = [networkDescriptor('a', 'A', { goat: 300, tiger: 700 }), networkDescriptor('b', 'B', { goat: 700, tiger: 320 })];
    expect(defaultOpponent(list, 'goat')?.algorithmId).toBe('a');
    expect(defaultOpponent(list, 'tiger')?.algorithmId).toBe('b');
  });

  it('is undefined for an empty list', () => {
    expect(defaultOpponent([], 'goat')).toBeUndefined();
  });
});
