import { useRef } from 'react';
import type { GameStatus } from '../../game/types';
import Modal from './Modal';
import { GoatArt, TigerArt } from '../board/Piece';

interface WinnerOverlayProps {
  status: GameStatus;
  drawReason?: 'repetition' | 'stall' | null;
  onPlayAgain: () => void;
  /** Optional: swap sides against the current computer opponent and start a new game. */
  onSwapSides?: () => void;
  /** Optional: return to the setup screen (e.g. to change opponents). */
  onNewGame?: () => void;
  /** Close the pop-up to look at the final board (Escape, the close button and a click outside do the same). */
  onViewBoard: () => void;
}

export default function WinnerOverlay({
  status,
  drawReason,
  onPlayAgain,
  onSwapSides,
  onNewGame,
  onViewBoard,
}: WinnerOverlayProps) {
  const tigersWin = status === 'tigers-win';
  const draw = status === 'draw';
  const playAgainRef = useRef<HTMLButtonElement>(null);

  const title = tigersWin ? 'Tigers win!' : draw ? "It's a draw" : 'Goats win!';
  const detail = tigersWin
    ? 'The tigers captured five goats.'
    : draw
      ? drawReason === 'repetition'
        ? 'Threefold repetition: the same position occurred three times.'
        : drawReason === 'stall'
          ? 'Stalemate: the goats have no legal move remaining.'
          : 'Neither side wins this game.'
      : 'All four tigers are trapped with no legal move.';

  return (
    <Modal labelledBy="winner-title" initialFocusRef={playAgainRef} onClose={onViewBoard}>
      <button type="button" className="modal__close" aria-label="Close" onClick={onViewBoard}>
        <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" focusable="false">
          <path d="M6 6l12 12M18 6L6 18" />
        </svg>
      </button>
      {!draw && (
        <div className="winner__art" aria-hidden="true">
          {tigersWin ? <TigerArt /> : <GoatArt />}
        </div>
      )}
      <h2 id="winner-title">{title}</h2>
      <p>{detail}</p>
      <div className="modal__actions">
        {onNewGame && (
          <button type="button" className="button button--ghost" onClick={onNewGame}>
            New Game
          </button>
        )}
        {onSwapSides && (
          <button type="button" className="button button--ghost" onClick={onSwapSides}>
            Swap sides
          </button>
        )}
        <button type="button" className="button button--ghost" onClick={onViewBoard}>
          View board
        </button>
        <button type="button" className="button" ref={playAgainRef} onClick={onPlayAgain}>
          Play Again
        </button>
      </div>
    </Modal>
  );
}
