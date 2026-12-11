import { encodeState, getLegalActionMask } from '../../game/encoding';
import type { GameState, Player } from '../../game/types';
import type { InferenceBackend } from './backend';
import { maskedArgmax, validateLogits } from './onnxInference';
import { InferenceCancelledError, ModelOutputError } from '../types';
import type { AlgorithmDescriptor, ComputerPlayer, EncodedAction } from '../types';

export interface OnnxPlayerOptions {
  descriptor: AlgorithmDescriptor;
  /** Which side the computer plays — selects the role-specific model. */
  role: Player;
  backend: InferenceBackend;
  /** Base URL for model artifacts (public/models in dev and build). */
  baseUrl?: string;
}

/**
 * A ComputerPlayer backed by an exported ONNX policy. Pipeline per turn:
 *   encode state -> (cached) session run -> validate logits -> mask illegal
 *   actions -> deterministic argmax -> return the encoded action.
 * The rule engine re-validates the action before it is applied, so a
 * malformed model output can never corrupt the game state.
 */
export class OnnxPlayer implements ComputerPlayer {
  private readonly options: OnnxPlayerOptions;
  private readonly baseUrl: string;

  constructor(options: OnnxPlayerOptions) {
    this.options = options;
    this.baseUrl = (options.baseUrl ?? '/models').replace(/\/+$/, '');
  }

  /** Session cache key: one model per (algorithm, role). */
  get sessionKey(): string {
    return `${this.options.descriptor.algorithmId}:${this.options.role}`;
  }

  async chooseAction(
    state: GameState,
    legalActionIds: number[],
    signal?: AbortSignal,
  ): Promise<EncodedAction> {
    const { descriptor, role, backend } = this.options;
    const metadata = descriptor.metadata;
    if (!metadata) throw new ModelOutputError(`${descriptor.algorithmId} has no exported model`);
    const artifact = metadata.artifacts[role];
    const checksum = metadata.checksums[role];

    await backend.ensureSession(this.sessionKey, `${this.baseUrl}/${artifact}`, checksum);
    if (signal?.aborted) throw new InferenceCancelledError();

    const observation = encodeState(state);
    const logits = await backend.predict(this.sessionKey, observation);
    if (signal?.aborted) throw new InferenceCancelledError();

    try {
      validateLogits(logits);
    } catch (err) {
      // Malformed model output is a model error, not a game error: the UI
      // offers retry, opponent selection and local play.
      throw new ModelOutputError(
        `Invalid model output: ${err instanceof Error ? err.message : String(err)}`,
      );
    }

    if (legalActionIds.length === 0) {
      // Documented stall edge case (a side with no legal move). Never guess.
      throw new ModelOutputError('No legal actions are available in this position');
    }

    // The legal mask: the action set every network of the campaign was trained and rated under.
    const mask = getLegalActionMask(state);
    const actionId = maskedArgmax(logits, mask);
    if (actionId === -1) {
      throw new ModelOutputError('Model output contains no finite logit for a legal action');
    }
    return { actionId };
  }
}
