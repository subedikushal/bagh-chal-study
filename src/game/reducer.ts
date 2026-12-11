import { applyMove, createInitialState, isLegalMove, isRepeatedPosition } from './rules';
import type { Game, GameState, Move } from './types';

export type GameAction =
  | { type: 'APPLY_MOVE'; move: Move }
  | { type: 'UNDO' }
  | { type: 'RESTART' };

export function createGame(): Game {
  return { state: createInitialState(), history: [] };
}

/**
 * Pure reducer over the full game (state + history). Illegal moves are
 * rejected by returning the game unchanged, so the UI can dispatch
 * optimistically without corrupting state.
 */
export function gameReducer(game: Game, action: GameAction): Game {
  switch (action.type) {
    case 'APPLY_MOVE': {
      if (!isLegalMove(game.state, action.move)) return game;
      let state: GameState = applyMove(game.state, action.move);
      // Threefold repetition: if the same position (piece placement + side to
      // move) has now occurred three times, the game is a draw. This breaks
      // infinite oscillation loops (e.g. a goat and tiger shuffling the same
      // two squares forever) that would otherwise never reach a win or draw.
      if (state.status === 'playing' && isRepeatedPosition(state, game.history)) {
        state = { ...state, status: 'draw' };
      }
      return { state, history: [...game.history, game.state] };
    }
    case 'UNDO': {
      if (game.history.length === 0) return game;
      const state = game.history[game.history.length - 1];
      return { state, history: game.history.slice(0, -1) };
    }
    case 'RESTART':
      return createGame();
    default:
      return game;
  }
}
