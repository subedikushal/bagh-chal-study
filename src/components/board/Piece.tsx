import type { Piece as PieceModel } from '../../game/types';

export function TigerArt() {
  return <img className="animal-avatar" src="/pieces/tiger.webp" alt="" draggable={false} />;
}

export function GoatArt() {
  return <img className="animal-avatar" src="/pieces/goat.webp" alt="" draggable={false} />;
}

/** A board piece rendered at its intersection (decorative; buttons carry the a11y). */
export function PieceView({
  piece,
  isSelected,
  isTrapped = false,
  isSelectable = false,
}: {
  piece: PieceModel;
  isSelected: boolean;
  isTrapped?: boolean;
  isSelectable?: boolean;
}) {
  const classes = [
    'piece',
    `piece--${piece.player}`,
    isSelected ? 'piece--selected' : '',
    isTrapped ? 'piece--trapped' : '',
    isSelectable && !isSelected ? 'piece--selectable' : '',
  ]
    .filter(Boolean)
    .join(' ');
  return (
    <div
      className={classes}
      style={{
        left: `${10 + piece.col * 20}%`,
        top: `${10 + piece.row * 20}%`,
      }}
      aria-hidden="true"
    >
      {piece.player === 'tiger' ? <TigerArt /> : <GoatArt />}
    </div>
  );
}
