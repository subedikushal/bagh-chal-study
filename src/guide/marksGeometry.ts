import { point } from './data';
import type { Jump } from './data';

// Board coordinates match Board.tsx: viewBox 0 0 100 100, a point at 10 + col * 20, a piece 15 units wide.
type Vec = [number, number];
export const at = (index: number): Vec => {
  const { row, col } = point(index);
  return [10 + col * 20, 10 + row * 20];
};
const PIECE_RADIUS = 7.5;
export const RING_RADIUS = 9.0;   // with its stroke, rings on adjacent points (20 apart) stay clear of each other
export const LANDING_RADIUS = 4.6;
const ARROW_LENGTH = 3.6;
const ARROW_HALF_WIDTH = 2.1;
const ARC_HEIGHT = 22;   // control-point offset; the arc peaks at half of it, outside the jumped goat's ring

const add = (a: Vec, b: Vec): Vec => [a[0] + b[0], a[1] + b[1]];
const sub = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1]];
const scale = (a: Vec, k: number): Vec => [a[0] * k, a[1] * k];
const length = (a: Vec) => Math.hypot(a[0], a[1]);
const unit = (a: Vec): Vec => scale(a, 1 / length(a));
const fmt = (a: Vec) => `${a[0].toFixed(2)} ${a[1].toFixed(2)}`;

function bezier(p0: Vec, p1: Vec, p2: Vec, t: number): Vec {
  return add(add(scale(p0, (1 - t) ** 2), scale(p1, 2 * t * (1 - t))), scale(p2, t * t));
}

// Parameter where the curve's distance from `centre` crosses `radius`, searched between t = from and t = to.
function crossing(p0: Vec, p1: Vec, p2: Vec, centre: Vec, radius: number, from: number, to: number): number {
  let [lo, hi] = [from, to];
  const inside = (t: number) => length(sub(bezier(p0, p1, p2, t), centre)) < radius;
  const startInside = inside(from);
  for (let i = 0; i < 40; i += 1) {
    const mid = (lo + hi) / 2;
    if (inside(mid) === startInside) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

/** The jump drawn as an arc over the goat: from the tiger's edge to the landing ring, with an arrowhead. */
export function jumpArc(jump: Jump): { path: string; head: string } {
  const p0 = at(jump.tiger);
  const p2 = at(jump.landing);
  const middle = at(jump.goat);
  const normal: Vec = unit([-(p2[1] - p0[1]), p2[0] - p0[0]]);
  // Bend towards the board's centre so arcs along an edge stay on the board.
  const towardsCentre = length(sub(add(middle, normal), [50, 50])) <= length(sub(sub(middle, normal), [50, 50]));
  const p1 = add(middle, scale(normal, towardsCentre ? ARC_HEIGHT : -ARC_HEIGHT));
  const t0 = crossing(p0, p1, p2, p0, PIECE_RADIUS + 1, 0, 0.5);
  const tip = crossing(p0, p1, p2, p2, LANDING_RADIUS + 0.6, 0.5, 1);
  const base = crossing(p0, p1, p2, p2, LANDING_RADIUS + 0.6 + ARROW_LENGTH, 0.5, 1);
  // Control point of the sub-curve between t0 and base (de Casteljau).
  const derivative = add(scale(sub(p1, p0), 1 - t0), scale(sub(p2, p1), t0));
  const q1 = add(bezier(p0, p1, p2, t0), scale(derivative, base - t0));
  const tipPoint = bezier(p0, p1, p2, tip);
  const basePoint = bezier(p0, p1, p2, base);
  const direction = unit(sub(tipPoint, basePoint));
  const side: Vec = [-direction[1], direction[0]];
  const head = [tipPoint, add(basePoint, scale(side, ARROW_HALF_WIDTH)), add(basePoint, scale(side, -ARROW_HALF_WIDTH))]
    .map(fmt).join(' ');
  return { path: `M ${fmt(bezier(p0, p1, p2, t0))} Q ${fmt(q1)} ${fmt(basePoint)}`, head };
}

export function stepLine(from: number, to: number): { x1: number; y1: number; x2: number; y2: number } {
  const a = at(from);
  const b = at(to);
  const d = unit(sub(b, a));
  const start = add(a, scale(d, PIECE_RADIUS + 1));
  const end = sub(b, scale(d, 2.4));
  return { x1: start[0], y1: start[1], x2: end[0], y2: end[1] };
}
