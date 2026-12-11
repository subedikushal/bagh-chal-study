import { useEffect, useMemo, useReducer, useRef, useState } from 'react';
import {
  computerSide,
  ratingFor,
  type AlgorithmDescriptor,
  type GameConfig,
  type PlayerFactory,
} from '../computer';
import { useComputerTurn } from '../hooks/useComputerTurn';
import { posKey } from '../game/board';
import { describeMove, shortMove } from '../game/notation';
import { createGame, gameReducer } from '../game/reducer';
import { allLegalMoves, createInitialState, legalMovesFor, pieceAt } from '../game/rules';
import { loadSoundEnabled, playSound, saveSoundEnabled } from '../game/sound';
import {
  drawReason,
  repetitionCount,
  selectableKeys,
  trappedTigerKeys,
} from '../game/uiHelpers';
import type { Move, Position } from '../game/types';
import { GoatArt, TigerArt } from './board/Piece';
import Board from './board/Board';
import ConfirmDialog from './dialogs/ConfirmDialog';
import ModeConfig from './setup/ModeConfig';
import ReviewBar, { type MoveEntry } from './ReviewBar';
import Modal from './dialogs/Modal';
import RulesDialog from './dialogs/RulesDialog';
import StatusPanel from './StatusPanel';
import WinnerOverlay from './dialogs/WinnerOverlay';

const OPENING = createInitialState();
const NO_DESTINATIONS = new Map<string, Move>();
const NO_KEYS = new Set<string>();
const DEFAULT_THINKING_DELAY_MS = 400;

interface GameProps {
  /** Validated registry entries (null while the registry is still loading). */
  algorithms?: AlgorithmDescriptor[] | null;
  /** Set when the model registry could not be loaded. */
  registryError?: string | null;
  /** Test hook: overrides the default ONNX player factory. */
  playerFactory?: PlayerFactory;
  /** Configurable "thinking" delay before the computer moves. */
  thinkingDelayMs?: number;
}

export default function Game({
  algorithms = null,
  registryError = null,
  playerFactory,
  thinkingDelayMs = DEFAULT_THINKING_DELAY_MS,
}: GameProps = {}) {
  const [game, dispatch] = useReducer(gameReducer, undefined, createGame);
  const [screen, setScreen] = useState<'config' | 'game'>('config');
  const [config, setConfig] = useState<GameConfig>({ mode: 'local' });
  const [selected, setSelected] = useState<Position | null>(null);
  const [rulesOpen, setRulesOpen] = useState(false);
  const [confirmAction, setConfirmAction] = useState<'restart' | 'swap' | null>(null);
  const [announcement, setAnnouncement] = useState('');
  const [soundEnabled, setSoundEnabled] = useState(loadSoundEnabled);
  const soundEnabledRef = useRef(soundEnabled);
  useEffect(() => {
    soundEnabledRef.current = soundEnabled;
  }, [soundEnabled]);
  // Post-game review: the result pop-up can be closed to look at the final board.
  const [resultDismissed, setResultDismissed] = useState(false);
  // Position shown by the move bar (0 is the opening); null follows the latest position.
  const [viewIndex, setViewIndex] = useState<number | null>(null);
  const reviewFocusRef = useRef<HTMLButtonElement>(null);
  const focusReviewOnClose = useRef(false);
  const { state } = game;
  const gameOver = state.status !== 'playing';

  const computerConfig = config.mode === 'computer' ? config : null;
  const side = screen === 'game' ? computerSide(config) : null;
  const algorithm =
    algorithms?.find((entry) => entry.algorithmId === computerConfig?.algorithmId) ?? null;
  const opponentElo = algorithm && side ? ratingFor(algorithm, side).elo : null;

  const {
    thinking,
    error: modelError,
    clearError,
  } = useComputerTurn({
    state,
    role: side,
    opponent: algorithm,
    delayMs: thinkingDelayMs,
    playerFactory,
    dispatch,
  });

  // The whole game so far: positions[k] is the position after k moves.
  const positions = useMemo(() => [...game.history, state], [game.history, state]);
  const totalMoves = positions.length - 1;
  const shownIndex = viewIndex === null ? totalMoves : Math.min(viewIndex, totalMoves);
  const lookingBack = screen === 'game' && !gameOver && shownIndex < totalMoves;
  const reviewing = screen === 'game' && (gameOver || lookingBack);
  const humanTurn = state.status === 'playing' && state.current !== side && !lookingBack;
  const resultOpen = screen === 'game' && gameOver && !resultDismissed;

  const viewState = positions[shownIndex];
  const viewedMove = shownIndex > 0 ? viewState.lastMove : null;
  const viewedDescription = viewedMove
    ? describeMove(viewedMove, positions[shownIndex - 1].current)
    : null;

  const movesList = useMemo<MoveEntry[]>(() => {
    const entries: MoveEntry[] = [];
    for (let ply = 1; ply < positions.length; ply += 1) {
      const move = positions[ply].lastMove;
      if (!move) continue;
      const mover = positions[ply - 1].current;
      entries.push({
        ply,
        player: mover,
        label: shortMove(move),
        description: describeMove(move, mover),
      });
    }
    return entries;
  }, [positions]);

  const displayedBoardState = screen === 'config' ? OPENING : reviewing ? viewState : state;
  const trappedKeys = useMemo(
    () => (screen === 'config' ? NO_KEYS : trappedTigerKeys(displayedBoardState)),
    [screen, displayedBoardState],
  );
  const selectable = useMemo(
    () => (screen === 'game' && humanTurn && modelError === null ? selectableKeys(state) : NO_KEYS),
    [screen, humanTurn, modelError, state],
  );
  const repCount = useMemo(
    () =>
      screen === 'game'
        ? repetitionCount(viewState, positions.slice(0, shownIndex))
        : 1,
    [screen, viewState, positions, shownIndex],
  );
  const currentDrawReason = useMemo(
    () => (screen === 'game' ? drawReason(state, game.history) : null),
    [screen, state, game.history],
  );

  // Undoing the final move reopens the game, so the next ending shows its pop-up again.
  useEffect(() => {
    if (!gameOver) setResultDismissed(false);
  }, [gameOver]);

  // Closing the pop-up with "View board" moves focus to the review controls.
  useEffect(() => {
    if (!resultOpen && focusReviewOnClose.current) {
      focusReviewOnClose.current = false;
      reviewFocusRef.current?.focus();
    }
  }, [resultOpen]);

  const resetReview = () => {
    setViewIndex(null);
  };

  const selectReviewPosition = (index: number) => {
    const next = Math.max(0, Math.min(index, totalMoves));
    setViewIndex(next >= totalMoves ? null : next);
  };

  const closeResult = () => {
    focusReviewOnClose.current = true;
    setResultDismissed(true);
  };

  // Undo in computer mode reverses the computer's last move together with
  // the human move that preceded it, so the human is always back in control.
  const undoPops = useMemo(() => {
    if (thinking || modelError !== null) return 0;
    const historyLength = game.history.length;
    if (historyLength === 0) return 0;
    if (!computerConfig) return 1;
    if (state.status === 'playing') {
      // The human is in control, so the last move was the computer's: undo
      // removes the computer's move and the human move before it. With only
      // the computer's opening move in history (human plays Tigers) there is
      // nothing to undo.
      if (state.current !== side) return historyLength >= 2 ? 2 : 0;
      return 0;
    }
    // Game over: the side to move is the one that did NOT make the last move.
    if (state.current === side) return 1; // the human's move ended the game
    return historyLength >= 2 ? 2 : 0; // the computer's move ended the game
  }, [thinking, modelError, game.history.length, computerConfig, state, side]);

  const handleUndo = () => {
    resetReview();
    for (let i = 0; i < undoPops; i += 1) {
      dispatch({ type: 'UNDO' });
    }
  };

  const dialogOpen = rulesOpen || confirmAction !== null || resultOpen || modelError !== null;

  // Keyboard shortcuts during gameplay: Ctrl/Cmd+Z to undo, and ArrowLeft/ArrowRight/Home/End
  // to step through move history (without overriding arrow-key navigation on board squares).
  useEffect(() => {
    if (screen !== 'game' || dialogOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;
      const target = event.target;
      if (
        target instanceof HTMLElement &&
        (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))
      ) {
        return;
      }

      if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey) {
        if (event.key.toLowerCase() === 'z' && undoPops > 0) {
          event.preventDefault();
          resetReview();
          for (let i = 0; i < undoPops; i += 1) {
            dispatch({ type: 'UNDO' });
          }
        }
        return;
      }

      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      if (totalMoves === 0) return;

      const onInteractiveCell =
        humanTurn &&
        modelError === null &&
        target instanceof HTMLElement &&
        target.classList.contains('intersection');
      if (onInteractiveCell) return;

      const index =
        event.key === 'ArrowLeft'
          ? shownIndex - 1
          : event.key === 'ArrowRight'
            ? shownIndex + 1
            : event.key === 'Home'
              ? 0
              : event.key === 'End'
                ? totalMoves
                : null;
      if (index === null) return;
      event.preventDefault();
      selectReviewPosition(index);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  // A turn always changes after a move, undo, or restart, so the previous
  // selection is never meaningful again.
  useEffect(() => {
    setSelected(null);
  }, [state.moveNumber]);

  const legalDestinations = useMemo(() => {
    const map = new Map<string, Move>();
    if (state.status !== 'playing' || !humanTurn) return map;
    if (selected) {
      for (const move of legalMovesFor(state, selected)) {
        map.set(posKey(move.to), move);
      }
    } else if (state.phase === 'placement' && state.current === 'goat') {
      for (const move of allLegalMoves(state)) map.set(posKey(move.to), move);
    }
    return map;
  }, [state, selected, humanTurn]);

  // A piece is selectable when it belongs to the current player and has at
  // least one legal move (placed goats have none during the placement phase).
  const isSelectable = (pos: Position): boolean => {
    const piece = pieceAt(state, pos);
    return piece?.player === state.current && legalMovesFor(state, pos).length > 0;
  };

  const handleIntersectionClick = (pos: Position) => {
    if (state.status !== 'playing' || !humanTurn || reviewing) return;
    const destination = legalDestinations.get(posKey(pos));
    if (destination) {
      dispatch({ type: 'APPLY_MOVE', move: destination });
      return;
    }
    const samePiece = selected?.row === pos.row && selected.col === pos.col;
    setSelected(!samePiece && isSelectable(pos) ? pos : null);
  };

  const instruction = useMemo(() => {
    if (state.status === 'tigers-win') return 'The tigers win!';
    if (state.status === 'goats-win') return 'The goats win!';
    if (state.status === 'draw') return 'The game is a draw.';
    if (lookingBack) return 'Viewing an earlier move. Return to live play to make a move.';
    if (selected) return 'Select a highlighted destination';
    if (state.phase === 'placement' && state.current === 'goat') {
      return 'Place a goat on an empty intersection';
    }
    return state.current === 'tiger' ? 'Select a tiger to move' : 'Select a goat to move';
  }, [state, selected, lookingBack]);

  const prevStateRef = useRef(state);
  useEffect(() => {
    const prev = prevStateRef.current;
    prevStateRef.current = state;
    if (prev === state) return;

    if (soundEnabledRef.current && state.moveNumber > prev.moveNumber) {
      if (state.status === 'tigers-win' || state.status === 'goats-win') {
        playSound('win');
      } else if (state.status === 'draw') {
        playSound('draw');
      } else if (state.lastMove) {
        playSound(state.lastMove.kind);
      }
    }

    const messages: string[] = [];
    if (state.status !== 'playing') {
      messages.push(
        state.status === 'tigers-win'
          ? 'Tigers win! They captured five goats.'
          : state.status === 'goats-win'
            ? 'Goats win! All tigers are trapped.'
            : 'The game is a draw.',
      );
    } else if (state.moveNumber < prev.moveNumber) {
      messages.push(state.moveNumber === 0 ? 'Back to the opening position.' : 'Move undone.');
    } else if (state.lastMove) {
      const move = state.lastMove;
      if (move.kind === 'place') {
        messages.push(`Goat placed at row ${move.to.row + 1}, column ${move.to.col + 1}.`);
      } else if (move.kind === 'capture' && move.captured) {
        messages.push(
          `Tiger captures a goat at row ${move.captured.row + 1}, column ${move.captured.col + 1}.`,
        );
      } else {
        messages.push(
          `${prev.current === 'tiger' ? 'Tiger' : 'Goat'} moved to row ${move.to.row + 1}, column ${move.to.col + 1}.`,
        );
      }
      if (prev.phase === 'placement' && state.phase === 'movement') {
        messages.push('All goats placed. The movement phase begins.');
      }
      messages.push(state.current === 'tiger' ? "Tigers' turn." : "Goats' turn.");
    }
    if (messages.length > 0) setAnnouncement(messages.join(' '));
  }, [state]);

  const handleRestart = () => {
    setConfirmAction(null);
    clearError();
    resetReview();
    dispatch({ type: 'RESTART' });
  };

  const handleRestartClick = () => {
    if (state.moveNumber > 0 && !gameOver) {
      setConfirmAction('restart');
    } else {
      handleRestart();
    }
  };

  const performSwapSides = () => {
    if (!computerConfig) return;
    setConfirmAction(null);
    clearError();
    resetReview();
    setConfig({
      ...computerConfig,
      humanSide: computerConfig.humanSide === 'goat' ? 'tiger' : 'goat',
    });
    dispatch({ type: 'RESTART' });
  };

  const handleSwapSidesClick = () => {
    if (!computerConfig) return;
    if (state.moveNumber > 0 && !gameOver) {
      setConfirmAction('swap');
    } else {
      performSwapSides();
    }
  };

  const goToConfig = () => {
    clearError();
    resetReview();
    setConfirmAction(null);
    setScreen('config');
  };

  const handleStart = (nextConfig: GameConfig) => {
    setConfig(nextConfig);
    clearError();
    resetReview();
    setConfirmAction(null);
    setScreen('game');
    dispatch({ type: 'RESTART' });
  };

  const handleReturnToLocal = () => {
    // Keep the current position; continue it as a local two-player game.
    setConfig({ mode: 'local' });
    clearError();
  };

  const toggleSound = () => {
    const next = !soundEnabled;
    soundEnabledRef.current = next;
    setSoundEnabled(next);
    saveSoundEnabled(next);
  };

  const setup = screen === 'config';
  return (
    <div className="game">
      <header className="masthead">
        <a
          className="brand brand--link"
          href="/"
          title="Return to home"
          onClick={(event) => {
            if (
              event.metaKey ||
              event.ctrlKey ||
              event.shiftKey ||
              event.altKey ||
              event.button !== 0
            ) {
              return;
            }
            event.preventDefault();
            if (screen !== 'config') goToConfig();
          }}
        >
          <span className="brand__mark" aria-hidden="true">
            <TigerArt />
          </span>
          <div>
            <h1>Bagh-Chal</h1>
            <p className="brand__origin">A strategy game from Nepal</p>
          </div>
        </a>
        <nav className="game-links" aria-label="Game resources">
          <button
            type="button"
            className={`text-button sound-button${soundEnabled ? '' : ' sound-button--muted'}`}
            aria-pressed={soundEnabled}
            aria-label={soundEnabled ? 'Mute sounds' : 'Unmute sounds'}
            title={soundEnabled ? 'Mute sounds' : 'Unmute sounds'}
            onClick={toggleSound}
          >
            <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" focusable="false">
              <path d="M11 5L6 9H2v6h4l5 4V5z" />
              {soundEnabled ? (
                <>
                  <path d="M15.5 8.5a5 5 0 0 1 0 7" />
                  <path d="M18.5 5.5a9 9 0 0 1 0 13" />
                </>
              ) : (
                <path d="M22 9l-6 6M16 9l6 6" />
              )}
            </svg>
          </button>
          <a className="text-button" href="/guide/" target={setup ? undefined : '_blank'} rel="noopener">
            Documentation{!setup && <span className="visually-hidden"> (opens in a new tab)</span>}
          </a>
          <button className="text-button" onClick={() => setRulesOpen(true)}>How to play</button>
        </nav>
      </header>
      <main className="table">
        <section className="board-area" aria-label={setup ? 'Opening position' : 'Game board'}>
          <Board
            state={displayedBoardState}
            selected={setup || reviewing ? null : selected}
            legalDestinations={setup ? NO_DESTINATIONS : legalDestinations}
            onIntersectionClick={setup ? undefined : handleIntersectionClick}
            interactive={!setup && humanTurn && modelError === null}
            showCoordinates
            trappedKeys={trappedKeys}
            selectableKeys={selectable}
          />
          {!setup && (
            <ReviewBar
              index={shownIndex}
              total={totalMoves}
              description={viewedDescription}
              gameOver={gameOver}
              lookingBack={lookingBack}
              moves={movesList}
              onSelect={selectReviewPosition}
              onBackToGame={lookingBack ? resetReview : undefined}
              focusRef={reviewFocusRef}
            />
          )}
          {setup && (
            <div className="goals">
              <span>
                <TigerArt />
                <span>
                  <strong>Tigers</strong>Capture five goats
                </span>
              </span>
              <span>
                <GoatArt />
                <span>
                  <strong>Goats</strong>Trap all four tigers
                </span>
              </span>
            </div>
          )}
        </section>
        {setup ? (
          <ModeConfig
            algorithms={algorithms}
            registryError={registryError}
            initialConfig={config}
            onStart={handleStart}
          />
        ) : (
          <StatusPanel
            state={state}
            instruction={instruction}
            algorithm={algorithm}
            humanSide={computerConfig?.humanSide ?? null}
            opponentElo={opponentElo}
            thinking={thinking}
            canUndo={undoPops > 0}
            onUndo={handleUndo}
            onRestart={handleRestartClick}
            onNewGame={goToConfig}
            onSwapSides={computerConfig ? handleSwapSidesClick : undefined}
            viewState={reviewing ? viewState : undefined}
            trappedTigers={trappedKeys.size}
            lookingBack={lookingBack}
            hasSelection={selected !== null}
            repetitionWarning={repCount === 2}
            onShowResult={gameOver ? () => setResultDismissed(false) : undefined}
          />
        )}
      </main>
      <p className="visually-hidden" role="status" aria-live="polite">
        {announcement}
      </p>

      {rulesOpen && <RulesDialog onClose={() => setRulesOpen(false)} />}
      {confirmAction === 'restart' && (
        <ConfirmDialog onConfirm={handleRestart} onCancel={() => setConfirmAction(null)} />
      )}
      {confirmAction === 'swap' && (
        <ConfirmDialog
          title="Swap sides?"
          message="Your current game will reset and you will start as the other side."
          confirmLabel="Swap sides"
          onConfirm={performSwapSides}
          onCancel={() => setConfirmAction(null)}
        />
      )}
      {screen === 'game' && modelError !== null && (
        <Modal labelledBy="model-error-title" onClose={goToConfig}>
          <h2 id="model-error-title">The computer couldn't make a move</h2>
          <p className="model-error__message">{modelError}</p>
          <div className="modal__actions">
            <button type="button" className="button button--ghost" onClick={goToConfig}>
              Choose opponent
            </button>
            <button type="button" className="button button--ghost" onClick={handleReturnToLocal}>
              Continue locally
            </button>
            <button type="button" className="button" onClick={clearError}>
              Retry
            </button>
          </div>
        </Modal>
      )}
      {resultOpen && (
        <WinnerOverlay
          status={state.status}
          drawReason={currentDrawReason}
          onPlayAgain={handleRestart}
          onSwapSides={computerConfig ? performSwapSides : undefined}
          onNewGame={goToConfig}
          onViewBoard={closeResult}
        />
      )}
    </div>
  );
}
