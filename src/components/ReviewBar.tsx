import { useEffect, useRef, useState } from 'react';
import type { Ref } from 'react';
import type { Player } from '../game/types';

export interface MoveEntry {
  ply: number;
  player: Player;
  label: string;
  description: string;
}

interface ReviewBarProps {
  /** Position being shown: 0 is the opening, `total` is the latest position. */
  index: number;
  /** Number of moves played so far. */
  total: number;
  /** Description of the move that led to the shown position (null at the opening). */
  description: string | null;
  /** True once the game is over, so the last position is "final" rather than "latest". */
  gameOver: boolean;
  /** True while viewing an earlier position during an active game. */
  lookingBack: boolean;
  /** Played moves so far, used for the collapsible clickable move log. */
  moves?: readonly MoveEntry[];
  onSelect: (index: number) => void;
  /** Present when looking back during an active game: jumps back to live play. */
  onBackToGame?: () => void;
  /** Focus target for the "previous move" button, used after the result pop-up closes. */
  focusRef?: Ref<HTMLButtonElement>;
}

function Icon({ children }: { children: React.ReactNode }) {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" focusable="false">
      {children}
    </svg>
  );
}

/** Always-visible move navigation bar with a collapsible clickable move list. */
export default function ReviewBar({
  index,
  total,
  description,
  gameOver,
  lookingBack,
  moves = [],
  onSelect,
  onBackToGame,
  focusRef,
}: ReviewBarProps) {
  const [listOpen, setListOpen] = useState(false);
  const activeMoveRef = useRef<HTMLButtonElement>(null);

  const atStart = index <= 0;
  const atEnd = index >= total;
  const endLabel = gameOver ? 'Final position' : 'Latest position';
  const showList = listOpen && total > 0 && moves.length > 0;

  useEffect(() => {
    if (total === 0) setListOpen(false);
  }, [total]);

  useEffect(() => {
    if (showList) {
      activeMoveRef.current?.scrollIntoView?.({ block: 'nearest' });
    }
  }, [showList, index]);

  const turns: Array<{ turn: number; goat: MoveEntry; tiger?: MoveEntry }> = [];
  for (let i = 0; i < moves.length; i += 2) {
    turns.push({
      turn: Math.floor(i / 2) + 1,
      goat: moves[i],
      tiger: moves[i + 1],
    });
  }

  return (
    <section
      className={`review${lookingBack ? ' review--history' : ''}`}
      aria-label="Move review"
    >
      <div className="review__bar">
        <div className="review__controls">
          <button
            type="button"
            className="button button--ghost review__button"
            aria-label="Start of game"
            title="Start of game (Home)"
            disabled={atStart}
            onClick={() => onSelect(0)}
          >
            <Icon>
              <path d="M6 5v14M19 5l-9 7 9 7z" />
            </Icon>
          </button>
          <button
            type="button"
            className="button button--ghost review__button"
            aria-label="Previous move"
            title="Previous move (←)"
            ref={focusRef}
            disabled={atStart}
            onClick={() => onSelect(index - 1)}
          >
            <Icon>
              <path d="M16 5l-9 7 9 7z" />
            </Icon>
          </button>
          <button
            type="button"
            className="button button--ghost review__button"
            aria-label="Next move"
            title="Next move (→)"
            disabled={atEnd}
            onClick={() => onSelect(index + 1)}
          >
            <Icon>
              <path d="M8 5l9 7-9 7z" />
            </Icon>
          </button>
          <button
            type="button"
            className="button button--ghost review__button"
            aria-label={endLabel}
            title={`${endLabel} (End)`}
            disabled={atEnd}
            onClick={() => onSelect(total)}
          >
            <Icon>
              <path d="M18 5v14M5 5l9 7-9 7z" />
            </Icon>
          </button>
        </div>

        <div className="review__status">
          <div className="review__text" aria-live="polite" aria-atomic="true">
            <strong className="review__count">
              Move {index} of {total}
            </strong>
            <span className="review__move">{description ?? 'Opening position'}</span>
          </div>
          {lookingBack && onBackToGame && (
            <button type="button" className="button review__back" onClick={onBackToGame}>
              Back to live
            </button>
          )}
        </div>

        <button
          type="button"
          className="button button--ghost review__list-toggle"
          aria-expanded={showList}
          disabled={total === 0}
          onClick={() => setListOpen((open) => !open)}
        >
          Moves
        </button>
      </div>

      {showList && (
        <div className="movelist" role="region" aria-label="Move list">
          <ol className="movelist__rows">
            {turns.map(({ turn, goat, tiger }) => (
              <li key={turn} className="movelist__row">
                <span className="movelist__turn">{turn}.</span>
                <button
                  type="button"
                  ref={goat.ply === index ? activeMoveRef : undefined}
                  className={`movelist__move movelist__move--goat${goat.ply === index ? ' movelist__move--active' : ''}`}
                  aria-label={`Move ${goat.ply}: ${goat.description}`}
                  aria-current={goat.ply === index ? 'step' : undefined}
                  onClick={() => onSelect(goat.ply)}
                >
                  {goat.label}
                </button>
                {tiger ? (
                  <button
                    type="button"
                    ref={tiger.ply === index ? activeMoveRef : undefined}
                    className={`movelist__move movelist__move--tiger${tiger.ply === index ? ' movelist__move--active' : ''}`}
                    aria-label={`Move ${tiger.ply}: ${tiger.description}`}
                    aria-current={tiger.ply === index ? 'step' : undefined}
                    onClick={() => onSelect(tiger.ply)}
                  >
                    {tiger.label}
                  </button>
                ) : (
                  <span className="movelist__empty" aria-hidden="true" />
                )}
              </li>
            ))}
          </ol>
        </div>
      )}
    </section>
  );
}
