import Board from '../components/board/Board';
import type { GameState, Move } from '../game/types';
import BoardMarks from './BoardMarks';
import type { Candidate } from './BoardMarks';
import { describeMarks, MARK_LAYERS } from './data';
import type { MarkLayer, Marks } from './data';

const noHints = new Map<string, Move>();

interface PositionProps {
  state: GameState;
  description: string;
  highlightLastMove?: boolean;
  marks?: Marks;
  layers?: readonly MarkLayer[];
  heat?: Record<number, number>;
  emphasis?: number[];
  candidates?: Candidate[];
  /** Hide the file and rank labels (for small boards). */
  bare?: boolean;
}

export default function Position({ state, description, highlightLastMove, marks, layers = MARK_LAYERS, heat, emphasis, candidates, bare }: PositionProps) {
  const label = marks ? `${description} ${describeMarks(marks, layers)}`.trim() : description;
  const marked = Boolean(marks || heat || emphasis || candidates);
  // With markings, the board's green selection ring would read as a safe goat, so the caption names the move instead.
  const overlay = marked ? <BoardMarks marks={marks} layers={layers} heat={heat} emphasis={emphasis} candidates={candidates} /> : undefined;
  return (
    <div className={`position${bare ? ' position--bare' : ''}`} role="img" aria-label={label}>
      {!bare && <div className="position__files" aria-hidden="true">{['A', 'B', 'C', 'D', 'E'].map(f => <span key={f}>{f}</span>)}</div>}
      {!bare && <div className="position__ranks" aria-hidden="true">{[1, 2, 3, 4, 5].map(r => <span key={r}>{r}</span>)}</div>}
      <Board state={state} selected={highlightLastMove && !marked ? state.lastMove?.to ?? null : null} interactive={false} legalDestinations={noHints} overlay={overlay} />
    </div>
  );
}
