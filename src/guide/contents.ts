/** The sections of the Documentation page and their subsections, in order, with the anchors the contents sidebar links to. */
export interface Part { id: string; name: string }
export interface Section extends Part { parts: Part[] }

export const SECTIONS: Section[] = [
  { id: 'game-modeling', name: '1. Game modeling', parts: [] },
  { id: 'reward-scheme', name: '2. Reward scheme', parts: [] },
  {
    id: 'algorithms', name: '3. Algorithms',
    parts: [
      { id: 'ppo', name: 'PPO' },
      { id: 'a2c', name: 'A2C' },
      { id: 'alphazero', name: 'AlphaZero' },
      { id: 'muzero', name: 'MuZero' },
      { id: 'algorithm-table', name: 'Side by side' },
      { id: 'policy', name: 'What each goat plays' },
    ],
  },
  { id: 'elo', name: '4. Elo rating', parts: [] },
  {
    id: 'analysis', name: '5. Complexity vs accuracy',
    parts: [
      { id: 'analysis-elo', name: 'Strength (Elo)' },
      { id: 'analysis-accuracy', name: 'Move accuracy' },
      { id: 'analysis-cost', name: 'Cost vs strength' },
    ],
  },
  { id: 'head-to-head', name: '6. Head-to-head (4×4)', parts: [] },
];

/** Every anchor in page order: each section, then its subsections. */
export const ANCHORS: Part[] = SECTIONS.flatMap(({ id, name, parts }) => [{ id, name }, ...parts]);

/** The section an anchor belongs to. */
export const sectionOf = (id: string): Section => SECTIONS.find((section) => section.id === id || section.parts.some((part) => part.id === id))!;
