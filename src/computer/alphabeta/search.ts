import type { GameState } from '../../game/types';
import { CELLS, WIN_SCORE, applyMove, evalTiger, legalMoves, pack, status, type Packed } from './engine';

/**
 * Fixed-depth alpha-beta (negamax) with the static evaluation of `engine.evalTiger`, mirroring `bc_alphabeta` in
 * `native/baghchal.cpp`: depth counts plies, terminal positions score `-(WIN - ply)` for the side to move, and equally
 * good root moves are tie-broken uniformly at random. The same player serves both roles.
 */

export interface SearchResult {
  /** The chosen action id, or -1 when there is no legal move. */
  actionId: number;
  /** Score of the chosen move for the side to move. */
  score: number;
  nodes: number;
}

const isCapture = (action: number): boolean => {
  if (action < CELLS) return false;
  const from = Math.floor((action - CELLS) / CELLS);
  const to = (action - CELLS) % CELLS;
  return Math.abs(Math.floor(from / 5) - Math.floor(to / 5)) === 2 || Math.abs((from % 5) - (to % 5)) === 2;
};

export function searchPacked(root: Packed, depth: number, random: () => number): SearchResult {
  let nodes = 0;
  const negamax = (s: Packed, remaining: number, alphaIn: number, beta: number, ply: number): number => {
    nodes += 1;
    const st = status(s);
    if (st === 1 || st === 2) return -(WIN_SCORE - ply); // the side to move is the loser
    if (st === 3) return 0;
    if (remaining === 0) {
      const e = evalTiger(s);
      return s.side === 1 ? e : -e;
    }
    const moves = new Int32Array(700);
    const n = legalMoves(s, moves);
    const list = Array.from(moves.subarray(0, n)).sort((a, b) => a - b);
    // captures first for the tigers: cheap and effective move ordering
    const ordered = s.side === 1 ? [...list.filter(isCapture), ...list.filter((a) => !isCapture(a))] : list;
    let best = -WIN_SCORE * 2;
    let alpha = alphaIn;
    for (const move of ordered) {
      const v = -negamax(applyMove(s, move), remaining - 1, -beta, -alpha, ply + 1);
      if (v > best) best = v;
      if (best > alpha) alpha = best;
      if (alpha >= beta) break;
    }
    return best;
  };

  const buffer = new Int32Array(700);
  const n = legalMoves(root, buffer);
  if (n === 0) return { actionId: -1, score: 0, nodes: 0 };
  const moves = Array.from(buffer.subarray(0, n)).sort((a, b) => a - b);
  for (let i = moves.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [moves[i], moves[j]] = [moves[j], moves[i]];
  }
  let best = -WIN_SCORE * 4;
  let pick = moves[0];
  let ties = 0;
  for (const move of moves) {
    const v = -negamax(applyMove(root, move), depth - 1, -WIN_SCORE * 4, -(best - 1), 1);
    if (v > best) {
      best = v;
      pick = move;
      ties = 1;
    } else if (v === best) {
      ties += 1;
      if (random() * ties < 1) pick = move;
    }
  }
  return { actionId: pick, score: best, nodes };
}

export function search(state: GameState, depth: number, random: () => number = Math.random): SearchResult {
  return searchPacked(pack(state), depth, random);
}
