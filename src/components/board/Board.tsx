import './board.css';
import { useRef } from 'react';
import type { ReactNode } from 'react';
import { ADJACENCY, BOARD_EDGES, BOARD_SIZE, posKey } from '../../game/board';
import { pieceAt } from '../../game/rules';
import type { GameState, Move, Position } from '../../game/types';
import { PieceView } from './Piece';

const x = (col: number) => 10 + col * 20;
const y = (row: number) => 10 + row * 20;

type Direction = 'up' | 'down' | 'left' | 'right';

function neighborInDirection(pos: Position, dir: Direction): Position | null {
  const candidates = (ADJACENCY.get(posKey(pos)) ?? []).filter((n) => {
    switch (dir) {
      case 'up':
        return n.row < pos.row;
      case 'down':
        return n.row > pos.row;
      case 'left':
        return n.col < pos.col;
      case 'right':
        return n.col > pos.col;
    }
  });
  if (candidates.length === 0) return null;
  candidates.sort((a, b) => {
    const aStraight = a.row === pos.row || a.col === pos.col ? 0 : 1;
    const bStraight = b.row === pos.row || b.col === pos.col ? 0 : 1;
    if (aStraight !== bStraight) return aStraight - bStraight;
    return (
      Math.abs(a.row - pos.row) +
      Math.abs(a.col - pos.col) -
      (Math.abs(b.row - pos.row) + Math.abs(b.col - pos.col))
    );
  });
  return candidates[0];
}

function intersectionLabel(
  state: GameState,
  pos: Position,
  isDestination: boolean,
  isCapture: boolean,
  isSelected: boolean,
): string {
  const piece = pieceAt(state, pos);
  const parts = [`Row ${pos.row + 1}, column ${pos.col + 1}`];
  parts.push(piece ? (piece.player === 'tiger' ? 'Tiger' : 'Goat') : 'Empty');
  if (isSelected) parts.push('Selected');
  if (isCapture) parts.push('Capture destination');
  else if (isDestination) parts.push('Legal destination');
  return parts.join('. ');
}

const FILES = ['A', 'B', 'C', 'D', 'E'] as const;
const RANKS = [1, 2, 3, 4, 5] as const;

interface BoardProps {
  state: GameState;
  selected: Position | null;
  legalDestinations: Map<string, Move>;
  onIntersectionClick?: (pos: Position) => void;
  /**
   * When false (the computer is thinking), intersections are not clickable,
   * move hints are hidden, and keyboard navigation is suspended.
   */
  interactive?: boolean;
  /** Drawn above the pieces in the same 0–100 coordinates as the board lines (used by the Documentation page). */
  overlay?: ReactNode;
  /** Show A–E file labels and 1–5 rank labels outside the board frame. */
  showCoordinates?: boolean;
  /** Intersections (`"row,col"`) containing trapped tigers. */
  trappedKeys?: ReadonlySet<string>;
  /** Intersections (`"row,col"`) containing pieces the current player can select. */
  selectableKeys?: ReadonlySet<string>;
}

export default function Board({
  state,
  selected,
  legalDestinations,
  onIntersectionClick,
  interactive = true,
  overlay,
  showCoordinates = false,
  trappedKeys,
  selectableKeys,
}: BoardProps) {
  const buttonRefs = useRef(new Map<string, HTMLButtonElement>());

  const handleKeyDown = (event: React.KeyboardEvent, pos: Position) => {
    if (!interactive) return;
    const dir: Direction | null =
      event.key === 'ArrowUp'
        ? 'up'
        : event.key === 'ArrowDown'
          ? 'down'
          : event.key === 'ArrowLeft'
            ? 'left'
            : event.key === 'ArrowRight'
              ? 'right'
              : null;
    if (!dir) return;
    event.preventDefault();
    const next = neighborInDirection(pos, dir);
    if (next) buttonRefs.current.get(posKey(next))?.focus();
  };

  const pieces = Object.values(state.pieces);
  const lastMove = state.lastMove;

  const boardElement = (
    <div className="board" role="group" aria-label="Bagh-Chal board">
      <svg className="board__lines" viewBox="0 0 100 100" aria-hidden="true">
        {BOARD_EDGES.map(([a, b]) => (
          <line
            key={`${posKey(a)}-${posKey(b)}`}
            x1={x(a.col)}
            y1={y(a.row)}
            x2={x(b.col)}
            y2={y(b.row)}
          />
        ))}
        {Array.from({ length: BOARD_SIZE * BOARD_SIZE }, (_, i) => {
          const row = Math.floor(i / BOARD_SIZE);
          const col = i % BOARD_SIZE;
          return <circle key={i} className="board__dot" cx={x(col)} cy={y(row)} r="1" />;
        })}
        {lastMove && (
          <g className={`board__last-move board__last-move--${lastMove.kind}`}>
            {lastMove.kind !== 'place' && (
              <>
                <line
                  className="board__last-line"
                  x1={x(lastMove.from.col)}
                  y1={y(lastMove.from.row)}
                  x2={x(lastMove.to.col)}
                  y2={y(lastMove.to.row)}
                />
                <circle
                  className="board__last-origin"
                  cx={x(lastMove.from.col)}
                  cy={y(lastMove.from.row)}
                  r="2.3"
                />
              </>
            )}
            <circle
              className="board__last-ring"
              cx={x(lastMove.to.col)}
              cy={y(lastMove.to.row)}
              r="9.1"
            />
            {lastMove.kind === 'capture' && lastMove.captured && (
              <g className="board__last-capture">
                <line
                  x1={x(lastMove.captured.col) - 2.4}
                  y1={y(lastMove.captured.row) - 2.4}
                  x2={x(lastMove.captured.col) + 2.4}
                  y2={y(lastMove.captured.row) + 2.4}
                />
                <line
                  x1={x(lastMove.captured.col) + 2.4}
                  y1={y(lastMove.captured.row) - 2.4}
                  x2={x(lastMove.captured.col) - 2.4}
                  y2={y(lastMove.captured.row) + 2.4}
                />
              </g>
            )}
          </g>
        )}
      </svg>

      <div className="board__pieces">
        {pieces.map((piece) => {
          const key = posKey(piece);
          return (
            <PieceView
              key={piece.id}
              piece={piece}
              isSelected={selected?.row === piece.row && selected?.col === piece.col}
              isTrapped={Boolean(trappedKeys?.has(key))}
              isSelectable={interactive && Boolean(selectableKeys?.has(key))}
            />
          );
        })}
      </div>

      <div className="board__hints" aria-hidden="true">
        {interactive &&
          [...legalDestinations.entries()].map(([key, move]) => {
            const { row, col } = move.to;
            return (
              <span
                key={key}
                className={`hint hint--${move.kind}`}
                style={{ left: `${10 + col * 20}%`, top: `${10 + row * 20}%` }}
              />
            );
          })}
      </div>

      {overlay}

      {onIntersectionClick && (
        <div className="board__controls">
          {Array.from({ length: BOARD_SIZE * BOARD_SIZE }, (_, i) => {
            const pos = { row: Math.floor(i / BOARD_SIZE), col: i % BOARD_SIZE };
            const key = posKey(pos);
            const move = legalDestinations.get(key);
            const clickable = interactive && (Boolean(move) || Boolean(selectableKeys?.has(key)));
            return (
              <button
                key={key}
                ref={(el) => {
                  if (el) buttonRefs.current.set(key, el);
                  else buttonRefs.current.delete(key);
                }}
                type="button"
                className={`intersection${!interactive ? ' intersection--disabled' : clickable ? ' intersection--clickable' : ''}`}
                style={{ left: `${10 + pos.col * 20}%`, top: `${10 + pos.row * 20}%` }}
                aria-label={intersectionLabel(
                  state,
                  pos,
                  Boolean(interactive && move && move.kind !== 'capture'),
                  Boolean(interactive && move?.kind === 'capture'),
                  Boolean(interactive && selected?.row === pos.row && selected?.col === pos.col),
                )}
                aria-disabled={interactive ? undefined : true}
                onClick={() => {
                  if (interactive) onIntersectionClick(pos);
                }}
                onKeyDown={(e) => handleKeyDown(e, pos)}
              />
            );
          })}
        </div>
      )}
    </div>
  );

  if (!showCoordinates) return boardElement;

  return (
    <div className="board-frame">
      <div className="board-frame__files" aria-hidden="true">
        {FILES.map((file) => (
          <span key={file}>{file}</span>
        ))}
      </div>
      <div className="board-frame__ranks" aria-hidden="true">
        {RANKS.map((rank) => (
          <span key={rank}>{rank}</span>
        ))}
      </div>
      {boardElement}
    </div>
  );
}
