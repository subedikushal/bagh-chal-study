// The Documentation page's numbers, generated from the training code by `make guide-data` (training/guide_data.py).
import raw from './guide-data.json';
import { applyEncodedAction, decodeAction, indexToPosition } from '../game/encoding';
import { createInitialState } from '../game/rules';
import type { GameState, Player, Position } from '../game/types';

export interface Jump { tiger: number; goat: number; landing: number }
export interface TigerExits { tiger: number; to: number[] }
export interface Marks { safe: number[]; threatened: number[]; jumps: Jump[]; exits: TigerExits[]; trapped: number[] }
export type MarkLayer = keyof Marks;

export interface SearchEdge { action: number; prior: number; visits: number; q: number }
export interface SearchData {
  actions: number[];
  sims: number;
  legal: number;
  rootValue: number;
  children: SearchEdge[];
  best: number;
  replies: SearchEdge[];
  /** The running example's threat: the jump and the goat it endangers. */
  marks: Marks;
}

export interface MuZeroPly { action: number; mover: Player }
export interface PolicyData {
  algorithmId: string;
  displayName: string;
  checksum: string;
  probabilities: Record<string, number>;
  pick: number;
}

export type ExactResult = 'win' | 'draw' | 'loss';
/** One legal goat placement: the goats' exact result after it, the mover's score and whether the teacher keeps it. */
export interface ExactMove { action: number; result: ExactResult; score: number; taught: boolean }
export interface ExactTeaching {
  actions: number[];
  mover: Player;
  moves: ExactMove[];
  /** Display names of the algorithms that use the exact score in each way. */
  algorithms: { shaped: string[]; searchValue: string[]; taught: string[]; opponent: string[]; trap: string[]; neither: string[] };
  settings: { margin: number; exactFrom: number; opponentShare: number; opponentRandom: number; trapShare: number; trapRandom: number };
}

export interface FittedLayer { layer: number; agreement: number | null; positions: number; source: string }
export type ShareKey = 'latest' | 'snapshot' | 'random' | 'exact' | 'self' | 'trap';
export interface OpponentBar { key: ShareKey; label: string; share: number }
export interface Schedule {
  seeds: number[];
  modelFree: { algorithms: { name: string; learningRate: number }[]; stepsPerRole: number; phaseSteps: number; phases: number; order: Player[]; horizon: number };
  search: { algorithms: { name: string; learningRate: number }[]; stepsPerRole: number; sims: number; checkpointSteps: number; checkpoints: number };
}
export interface Candidate { id: string; label: string; algorithm: string; included: boolean }
export interface ExactTraining {
  source: { exactFrom: number; totalGoats: number; layers: FittedLayer[] };
  symmetry: { symmetricTeaching: string[]; symmetricTraining: string[] };
  opponents: { algorithms: { algorithm: string; searches: boolean; bars: OpponentBar[] }[]; exactRandom: number; trapRandom: number; anchors: string[] };
  schedule: Schedule;
  candidates: { seeds: number[]; rule: string; candidates: Candidate[] };
}

export type Arm = 'competitive' | 'exact-guided';
/** A fixed reference opponent: random moves (depth 0) or alpha-beta looking `depth` moves ahead. */
export interface Anchor { id: string; depth: number; rating: number; low: number; high: number }
export interface SeedPoint { seed: number; rating: number; cpuHours: number }
export interface ArmResult { seeds: SeedPoint[]; median: number; medianCpuHours: number }
/**
 * Where a published opponent sits on the anchor ladder: the strongest anchor below its rating, the weakest above it, and any with the same rating.
 * `shown` is the network's own measured rating. `armRating` is the arm's rating of the same run: for a goat, before its extra lessons; for a tiger, the same network.
 */
export interface PublishedResult { seed: number; shown: number; low: number; high: number; armRating: number; extraLesson: boolean; passed: string | null; next: string | null; level: string[] }
export interface StrengthRow {
  algorithm: string;
  id: string;
  competitive: ArmResult;
  'exact-guided': ArmResult;
  published: PublishedResult;
  change: number;
  /** The weakest exact-guided seed is above the strongest board-score-only seed. */
  separated: boolean;
}
export interface Rated { rating: number; low: number; high: number }
/** The share of graded moves, in percent, that gave away the game's best result, with the half-width of its 95% interval in points. */
export interface Quality { drop: number; half: number }
/** A goat's games against the exact-score tiger: its mean score, its losses, and the lost games whose first result-losing move allowed a double threat. */
export interface ExactGames { score: number; losses: number; forks: number }
/**
 * One algorithm's published goat through its two short extra lessons, and its published tiger (generated from
 * `results/exact-guided/goat-safety.json`, lesson 1, and `results/exact-guided/goat-lesson2.json`, lesson 2).
 */
export interface GoatLesson {
  id: string;
  algorithm: string;
  seed: number;
  /** Lesson 1: shares of the placements with a safe move at which the goat left a goat to be captured, against the capture-first tiger and against the strongest opponents. */
  hangs: { capture: { before: number; after: number }; strongest: { before: number; after: number } };
  /** Goat rating under the campaign's protocol before the lessons, after lesson 1 and as published, and the original with the one-move safety rule, as a reference. */
  elo: { before: Rated; lesson1: Rated; after: Rated; rule: Rated };
  /** Move quality of the goat before the lessons, after lesson 1 and as published, and of the tiger before its lesson and as published. */
  quality: { goatBefore: Quality; goatLesson1: Quality; goatAfter: Quality; tigerBefore: Quality; tiger: Quality };
  /** Lesson 2: the goat's games against the exact-score tiger before (after lesson 1) and after. */
  exact: { games: number; before: ExactGames; after: ExactGames };
  /**
   * The lesson-2 network that was published, whether the rule fixed in advance accepted it (otherwise the user's decision did), and its share of
   * placements with a safe move at which it left a goat to be captured against the strongest opponents, before and after lesson 2 (lesson 2's own games).
   */
  second: { network: string; byRule: boolean; hangs: { before: number; after: number } };
  lessonHours: { first: number; second: number };
  cpuHours: number;
}
export interface GoatSafety { algorithms: GoatLesson[]; strongest: string[] }
export interface TigerHeadlineGames { score: number; wins: number; losses: number; trapped: number }
export interface TigerLesson {
  id: string;
  algorithm: string;
  seed: number;
  elo: { before: Rated; after: Rated };
  quality: { before: Quality; after: Quality };
  headline: { games: number; before: TigerHeadlineGames; after: TigerHeadlineGames };
  strongScore: { before: number; after: number };
  cpuHours: number;
}
export interface TigerLessonData { algorithms: TigerLesson[] }
export interface Strength { anchors: Anchor[]; roleOffset: number; roles: Record<Player, StrengthRow[]> }
export interface HeadToHeadCell {
  tigerId: string;
  tiger: string;
  games: number;
  goatWins: number;
  draws: number;
  tigerWins: number;
  goatScore: number;
  tigerScore: number;
}
export interface HeadToHeadRow { goatId: string; goat: string; cells: HeadToHeadCell[]; meanScore: number }
export interface HeadToHead {
  gamesPerCell: number;
  openingPlies: number;
  maxPlies: number;
  algorithms: { id: string; name: string }[];
  rows: HeadToHeadRow[];
}

export interface TrainingCostRow {
  algorithm: string;
  id: string;
  /** Network looks per training move: one for PPO and A2C, the search's tries for AlphaZero and MuZero. */
  work: { networkEvaluations: number; simulations: number | null };
  competitive: ArmCost;
  'exact-guided': ArmCost;
}
export interface ArmCost { cpuHours: number; baselineHours: number; ratio: number }
export interface PlayRole { parameters: number; multiplyAdds: number; publishedMs: number }
export interface PlayRow {
  algorithm: string;
  id: string;
  parameters: number;
  multiplyAdds: number;
  /** Searched tries per move in training and the arithmetic of a whole searched move. Null for PPO and A2C. */
  tries: number | null;
  searchMultiplyAdds: number | null;
  searchFactor: number | null;
  roles: Record<Player, PlayRole>;
}
export interface PerHour { algorithm: string; id: string; eloPerHour: number }
export interface Strongest { algorithm: string; id: string; median: number; cpuHours: number; eloOverBestPerHour: number }
export interface Cost {
  training: TrainingCostRow[];
  play: PlayRow[];
  machine: { cpu: string; threads: number; onnxruntime: string; positions: number };
  oneTime: {
    answerBook: { wallSeconds: number; cpuSeconds: number; threads: number };
    valueFit: { wallSeconds: number; threads: number; cpuRecorded: boolean };
  };
  summary: {
    perHour: Record<Arm, Record<Player, PerHour[]>>;
    strongest: Record<Arm, Record<Player, Strongest>>;
    totalCpuHours: Record<Arm, number>;
  };
}

export interface GuideConfig {
  observationSize: number;
  actionCount: number;
  horizon: number;
  clip: number;
  epochs: number;
  hidden: { modelFree: number; search: number };
  sims: number;
  cPuct: number;
  unroll: number;
  tempPlies: number;
  randomFraction: number;
}

export interface GuideData {
  config: GuideConfig;
  search: SearchData;
  muzero: { actions: number[]; plies: MuZeroPly[] };
  policies: PolicyData[];
  exactTeaching: ExactTeaching;
  exactTraining: ExactTraining;
  strength: Strength;
  goatSafety: GoatSafety;
  tigerLesson: TigerLessonData;
  headToHead: HeadToHead;
  cost: Cost;
}

export const guideData = raw as GuideData;

/** The position reached by playing `actions` from the opening. */
export function replay(actions: readonly number[]): GameState {
  return actions.reduce(applyEncodedAction, createInitialState());
}

export const point = (index: number): Position => indexToPosition(index);

const FILES = 'ABCDE';

/** Board name of a point index, e.g. 3 → "D1". */
export function label(index: number): string {
  const { row, col } = point(index);
  return `${FILES[col]}${row + 1}`;
}

const name = ({ row, col }: Position) => `${FILES[col]}${row + 1}`;

/** Short name of an action: "D1" for a placement, "A1→B1" for a step, "B1×C1→D1" for a jump. */
export function actionLabel(action: number): string {
  const move = decodeAction(action);
  if (move.kind === 'place') return name(move.to);
  if (move.captured) return `${name(move.from)}×${name(move.captured)}→${name(move.to)}`;
  return `${name(move.from)}→${name(move.to)}`;
}

/** The board point of a placement action. */
export const placementPoint = (action: number): number => {
  const { to } = decodeAction(action);
  return to.row * 5 + to.col;
};

const list = (points: number[]) => points.map(label).join(', ');

/** A sentence for screen readers naming what the markings show. */
export function describeMarks(marks: Marks, layers: readonly MarkLayer[] = MARK_LAYERS): string {
  const parts: string[] = [];
  if (layers.includes('safe') && marks.safe.length) parts.push(`Safe goats: ${list(marks.safe)}.`);
  if (layers.includes('jumps')) {
    for (const jump of marks.jumps) parts.push(`The tiger on ${label(jump.tiger)} can jump ${label(jump.goat)} and land on ${label(jump.landing)}.`);
  }
  if (layers.includes('exits')) {
    parts.push(`Tiger moves: ${marks.exits.map(({ tiger, to }) => `${label(tiger)} ${to.length}`).join(', ')}.`);
  }
  if (layers.includes('trapped') && marks.trapped.length) parts.push(`Trapped tigers: ${list(marks.trapped)}.`);
  return parts.join(' ');
}

export const MARK_LAYERS: readonly MarkLayer[] = ['safe', 'threatened', 'jumps', 'exits', 'trapped'];

/** Signed number with a fixed count of decimals and a true minus sign. */
export function signed(value: number, digits = 3): string {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return (0).toFixed(digits);
  return `${value < 0 ? '−' : '+'}${text}`;
}

export const percent = (value: number, digits = 0): string => `${(100 * value).toFixed(digits)}%`;
