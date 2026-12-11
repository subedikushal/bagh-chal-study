import type { AlgorithmDescriptor } from '../computer/types';
import { TIGER_CAPTURES_TO_WIN, TOTAL_GOATS } from '../game/rules';
import type { GameState, Player } from '../game/types';
import { GoatArt, TigerArt } from './board/Piece';

interface StatusPanelProps {
  state: GameState;
  canUndo: boolean;
  instruction: string;
  onUndo: () => void;
  onRestart: () => void;
  algorithm: AlgorithmDescriptor | null;
  humanSide: Player | null;
  opponentElo?: number | null;
  thinking: boolean;
  onNewGame: () => void;
  /** Optional: swap human vs computer sides and restart. */
  onSwapSides?: () => void;
  /** Position shown on the board when stepping through history; scores follow it. */
  viewState?: GameState;
  /** Count of tigers currently immobilized (0..4) for the shown position. */
  trappedTigers: number;
  /** True when stepping through an earlier position during an active game. */
  lookingBack?: boolean;
  /** True when a piece on the board is currently selected. */
  hasSelection?: boolean;
  /** True when the shown position has occurred twice (one repetition away from a draw). */
  repetitionWarning?: boolean;
  /** Present once the game is over: reopens the result pop-up. */
  onShowResult?: () => void;
}

export default function StatusPanel({
  state,
  canUndo,
  instruction,
  onUndo,
  onRestart,
  algorithm,
  humanSide,
  opponentElo,
  thinking,
  onNewGame,
  onSwapSides,
  viewState,
  trappedTigers,
  lookingBack = false,
  hasSelection = false,
  repetitionWarning = false,
  onShowResult,
}: StatusPanelProps) {
  const over = state.status !== 'playing';
  const shown = viewState ?? state;
  const tigersTurn = state.current === 'tiger';
  const turn = thinking
    ? 'Computer is thinking…'
    : humanSide
      ? 'Your turn'
      : tigersTurn
        ? "Tigers' turn"
        : "Goats' turn";
  const importantInstruction = over || lookingBack || hasSelection;

  return (
    <aside className="panel match" aria-label="Game status">
      <div className="match__top">
        <div className="match__header">
          <p className="match__players">
            {algorithm
              ? `You play ${humanSide === 'goat' ? 'goats' : 'tigers'} · ${algorithm.displayName}`
              : 'Local two-player'}
          </p>
          <div className="match__badges">
            <span className="badge badge--phase">
              {shown.phase === 'placement' ? 'Placement' : 'Movement'}
            </span>
            {opponentElo !== null && opponentElo !== undefined && (
              <span className="badge badge--elo">{Math.round(opponentElo)} Elo</span>
            )}
          </div>
        </div>
        <h2 className="turn">
          {tigersTurn ? <TigerArt /> : <GoatArt />}
          {over ? 'Game over' : lookingBack ? 'Viewing history' : turn}
        </h2>
        {!thinking && (
          <p className={`instruction${importantInstruction ? ' instruction--important' : ''}`}>
            {instruction}
          </p>
        )}
        {repetitionWarning && !over && (
          <p className="match__warning">
            Position repeated twice — one more repetition is a draw.
          </p>
        )}
        <dl className="score">
          <div>
            <dt>Goats to place</dt>
            <dd>{TOTAL_GOATS - shown.goatsPlacedTotal}</dd>
          </div>
          <div>
            <dt>Goats captured</dt>
            <dd
              className="score__pips"
              aria-label={`${shown.goatsCaptured} of ${TIGER_CAPTURES_TO_WIN} goats captured`}
            >
              <span className="pips" aria-hidden="true">
                {Array.from({ length: TIGER_CAPTURES_TO_WIN }, (_, i) => (
                  <i key={i} className={i < shown.goatsCaptured ? 'pip pip--danger' : 'pip'} />
                ))}
              </span>
              <span>
                {shown.goatsCaptured} / {TIGER_CAPTURES_TO_WIN}
              </span>
            </dd>
          </div>
          <div>
            <dt>Tigers trapped</dt>
            <dd className="score__pips" aria-label={`${trappedTigers} of 4 tigers trapped`}>
              <span className="pips" aria-hidden="true">
                {Array.from({ length: 4 }, (_, i) => (
                  <i key={i} className={i < trappedTigers ? 'pip pip--trapped' : 'pip'} />
                ))}
              </span>
              <span>{trappedTigers} / 4</span>
            </dd>
          </div>
        </dl>
      </div>
      <div className="match__bottom">
        <div className="match__actions">
          <button
            className="button button--ghost"
            title="Undo (Ctrl+Z)"
            onClick={onUndo}
            disabled={!canUndo}
          >
            Undo
          </button>
          <button className="button button--ghost" onClick={onRestart}>
            {over ? 'Play again' : 'Restart'}
          </button>
          {onSwapSides && (
            <button className="button button--ghost" onClick={onSwapSides}>
              Swap sides
            </button>
          )}
          <button
            className={`button button--ghost${onSwapSides ? '' : ' match__action--full'}`}
            onClick={onNewGame}
          >
            New game
          </button>
        </div>
        {onShowResult && (
          <div className="match__links">
            <button className="text-button" onClick={onShowResult}>
              Show result
            </button>
          </div>
        )}
      </div>
    </aside>
  );
}
