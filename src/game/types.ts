export type Player = 'tiger' | 'goat';

export type Phase = 'placement' | 'movement';

/**
 * 'draw' ends a game that cannot continue: the side to move has no legal move
 * (a goat stall — the goats are fully blocked) and no win condition was met.
 */
export type GameStatus = 'playing' | 'tigers-win' | 'goats-win' | 'draw';

export interface Position {
  row: number;
  col: number;
}

export interface Piece {
  id: string;
  player: Player;
  row: number;
  col: number;
}

export type MoveKind = 'place' | 'move' | 'capture';

export interface Move {
  kind: MoveKind;
  from: Position;
  to: Position;
  /** The midpoint holding the captured goat. Only present for captures. */
  captured?: Position;
}

export interface GameState {
  /** All pieces on the board, keyed by piece id. */
  pieces: Record<string, Piece>;
  /** occupancy[row][col] is the piece id at that intersection, or null. */
  occupancy: (string | null)[][];
  /** The player whose turn it is. */
  current: Player;
  phase: Phase;
  /** Cumulative goat placements (includes goats later captured). */
  goatsPlacedTotal: number;
  /** Goats captured so far (0..5). */
  goatsCaptured: number;
  status: GameStatus;
  lastMove: Move | null;
  /** Number of completed turns. */
  moveNumber: number;
}

/**
 * A full game: the current state plus a snapshot of every previous state,
 * which makes undo a simple pop.
 */
export interface Game {
  state: GameState;
  history: GameState[];
}
