import { guideData, signed } from './data';
import type { Anchor, PublishedResult, Quality } from './data';
import type { Player } from '../game/types';

/** Helpers shared by the two result subsections. Every number they print comes from `guideData.strength` and `guideData.cost`. */
export const ROLES = ['goat', 'tiger'] as const;
export const ARMS = ['competitive', 'exact-guided'] as const;
export const ARM_NAME = { competitive: 'board score only', 'exact-guided': 'exact-guided' } as const;
/** One colour per algorithm, used wherever the algorithm is told apart by colour. */
export const COLORS: Record<string, string> = { ppo: '#16835c', a2c: '#b8510f', alphazero: '#2f5f9e', muzero: '#8a3d8f' };
export const ARM_COLOR = { competitive: '#6d786f', 'exact-guided': '#16835c' } as const;

export const { anchors } = guideData.strength;

export const join = (names: string[]) => (names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}` : names[0]);
export const diamond = (x: number, y: number, r: number) => `M ${x} ${y - r} L ${x + r} ${y} L ${x} ${y + r} L ${x - r} ${y} Z`;

/** A whole number of Elo points with a true minus sign. */
export const elo = (value: number) => {
  const rounded = Math.round(value);
  return rounded < 0 ? `−${Math.abs(rounded)}` : `${rounded}`;
};
/** A change in whole Elo points, always signed. */
export const change = (value: number) => signed(value, 0);
/** CPU hours with two significant figures. */
export const hours = (value: number) => (value < 1 ? value.toFixed(2) : value < 10 ? value.toFixed(1) : value.toFixed(0));
export const thousands = (value: number) => `${Math.round(value / 1000)} thousand`;
export const millions = (value: number) => `${(value / 1e6).toFixed(value < 1e6 ? 2 : 1)} million`;

const byId = (id: string): Anchor => anchors.find((a) => a.id === id)!;
/** The fixed opponent in words: "random play" or "the opponent that looks 3 moves ahead". */
export const anchorName = (id: string) => {
  const { depth } = byId(id);
  return depth === 0 ? 'random play' : `the opponent that looks ${depth} move${depth === 1 ? '' : 's'} ahead`;
};

const depthOf = (id: string) => byId(id).depth;
/** "the opponent that looks 3 moves ahead", or "the opponents that look 3 and 4 moves ahead" for several. */
const searchers = (ids: string[]) => {
  const depths = ids.map(depthOf);
  return depths.length === 1
    ? `the opponent that looks ${depths[0]} move${depths[0] === 1 ? '' : 's'} ahead`
    : `the opponents that look ${join(depths.map(String))} moves ahead`;
};

/** Where a published opponent sits on the ladder, in words that never claim more than its ratings. */
export function place(result: PublishedResult) {
  if (result.level.length > 0) return `level with ${join(result.level.map(anchorName))}`;
  if (result.passed && result.next) {
    return depthOf(result.passed) === 0 ? `between random play and ${searchers([result.next])}` : `between ${searchers([result.passed, result.next])}`;
  }
  if (result.next) return `below ${anchorName(result.next)}`;
  return `above ${anchorName(result.passed!)}`;
}

/** The share of graded moves that keep the game's best result, in percent. */
export const accuracy = (q: Quality) => 100 - q.drop;

export interface GlanceRole { elo: number; trainingHours: number; lessonHours: number }
export interface GlanceRow { id: string; algorithm: string; seed: number; roles: Record<Player, GlanceRole>; multiplyAdds: number }

/** For each published opponent: its rating, the CPU hours its run spent on each side (plus extra lessons), and the work of one move in the browser. */
export const glance: GlanceRow[] = guideData.strength.roles.goat.map((goat, i) => {
  const rows = { goat, tiger: guideData.strength.roles.tiger[i] };
  const role = (side: Player): GlanceRole => {
    const row = rows[side];
    const run = row['exact-guided'].seeds.find((s) => s.seed === row.published.seed)!;
    const lesson = side === 'goat'
      ? guideData.goatSafety.algorithms.find((l) => l.id === row.id)!.cpuHours
      : guideData.tigerLesson.algorithms.find((l) => l.id === row.id)!.cpuHours;
    return { elo: row.published.shown, trainingHours: run.cpuHours, lessonHours: lesson };
  };
  return {
    id: goat.id, algorithm: goat.algorithm, seed: goat.published.seed,
    roles: { goat: role('goat'), tiger: role('tiger') },
    multiplyAdds: guideData.cost.play.find((p) => p.id === goat.id)!.multiplyAdds,
  };
});
