import { useEffect, useMemo, useState, type Dispatch } from 'react';
import {
  createPlayer,
  InferenceCancelledError,
  ModelOutputError,
  type AlgorithmDescriptor,
  type PlayerFactory,
} from '../computer';
import { decodeAction, getLegalActionIds } from '../game/encoding';
import type { GameAction } from '../game/reducer';
import { isLegalMove } from '../game/rules';
import type { GameState, Player } from '../game/types';

interface ComputerTurnOptions {
  state: GameState;
  role: Player | null;
  opponent: AlgorithmDescriptor | null;
  delayMs: number;
  playerFactory?: PlayerFactory;
  dispatch: Dispatch<GameAction>;
}

export function useComputerTurn({
  state,
  role,
  opponent,
  delayMs,
  playerFactory = createPlayer,
  dispatch,
}: ComputerTurnOptions) {
  const [error, setError] = useState<string | null>(null);
  const player = useMemo(
    () => role && opponent && playerFactory({ descriptor: opponent, role }),
    [role, opponent, playerFactory],
  );
  const thinking = state.status === 'playing' && state.current === role && error === null;

  useEffect(() => {
    if (!thinking) return;
    const controller = new AbortController();
    const { signal } = controller;
    async function play() {
      try {
        if (!player) throw new ModelOutputError('The selected opponent is unavailable.');
        const legalIds = getLegalActionIds(state);
        if (!legalIds.length) throw new ModelOutputError('No legal moves are available.');
        const { actionId } = await player.chooseAction(state, legalIds, signal);
        if (signal.aborted) return;
        const move = decodeAction(actionId);
        if (!isLegalMove(state, move)) {
          throw new ModelOutputError(`The computer returned an illegal action (id ${actionId}).`);
        }
        dispatch({ type: 'APPLY_MOVE', move });
      } catch (cause) {
        if (!signal.aborted && !(cause instanceof InferenceCancelledError)) {
          setError(cause instanceof Error ? cause.message : 'The computer could not make a move.');
        }
      }
    }
    const timer = setTimeout(() => void play(), delayMs);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [thinking, state, player, delayMs, dispatch]);

  return { thinking, error, clearError: () => setError(null) };
}
