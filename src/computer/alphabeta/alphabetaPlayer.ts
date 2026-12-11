import { InferenceCancelledError, ModelOutputError } from '../types';
import type { AlgorithmDescriptor, ComputerPlayer, EncodedAction } from '../types';
import type { GameState } from '../../game/types';
import { search } from './search';

export interface AlphaBetaPlayerOptions {
  descriptor: AlgorithmDescriptor;
  /** Random source for tie-breaking (injectable for tests). */
  random?: () => number;
}

/**
 * A ComputerPlayer that searches the game tree to a fixed depth. It is the browser twin of the calibration anchors
 * `ab1` ... `ab6` of the calibrated ladder (same evaluation, same tie-breaking), so the registry can quote their measured ratings.
 */
export class AlphaBetaPlayer implements ComputerPlayer {
  private readonly depth: number;
  private readonly random: () => number;

  constructor({ descriptor, random = Math.random }: AlphaBetaPlayerOptions) {
    if (descriptor.strategy !== 'alphabeta' || descriptor.depth === undefined) {
      throw new Error(`${descriptor.algorithmId} is not an alpha-beta opponent`);
    }
    this.depth = descriptor.depth;
    this.random = random;
  }

  async chooseAction(state: GameState, legalActionIds: number[], signal?: AbortSignal): Promise<EncodedAction> {
    if (signal?.aborted) throw new InferenceCancelledError();
    if (legalActionIds.length === 0) throw new ModelOutputError('No legal actions are available in this position');
    const { actionId } = search(state, this.depth, this.random);
    if (actionId < 0 || !legalActionIds.includes(actionId)) {
      throw new ModelOutputError('The search returned no legal action');
    }
    return { actionId };
  }
}
