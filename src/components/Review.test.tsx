import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it } from 'vitest';
import Game from './Game';

afterEach(() => {
  cleanup();
});

type User = ReturnType<typeof userEvent.setup>;

const cell = (row: number, col: number) =>
  screen.getByRole('button', { name: new RegExp(`^Row ${row + 1}, column ${col + 1}\\.`) });

async function startLocalGame(user: User) {
  render(<Game />);
  await user.click(screen.getByRole('button', { name: 'Start game' }));
}

/**
 * Five rounds of "goat placed on B1, tiger jumps it" end the game with a tiger win after ten moves.
 * Odd rounds jump A1 → C1, even rounds C1 → A1.
 */
async function playTigerWin(user: User) {
  for (let i = 0; i < 5; i += 1) {
    await user.click(cell(0, 1));
    await user.click(cell(0, i % 2 === 0 ? 0 : 2));
    await user.click(cell(0, i % 2 === 0 ? 2 : 0));
  }
}

async function finishAndClosePopup(user: User) {
  await startLocalGame(user);
  await playTigerWin(user);
  const dialog = await screen.findByRole('dialog', { name: 'Tigers win!' });
  await user.click(within(dialog).getByRole('button', { name: 'View board' }));
}

const moveCount = () => screen.getByText(/^Move \d+ of \d+$/);
const review = () => screen.getByRole('region', { name: 'Move review' });

describe('closing the result pop-up', () => {
  it('shows the final board and the result when "View board" is pressed', async () => {
    const user = userEvent.setup();
    await finishAndClosePopup(user);

    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(cell(0, 2)).toHaveAccessibleName(/^Row 1, column 3\. Tiger/);
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Empty/);
    const panel = screen.getByRole('complementary', { name: 'Game status' });
    expect(within(panel).getByText('The tigers win!')).toBeInTheDocument();
    expect(within(panel).getByText('Game over')).toBeInTheDocument();
    expect(within(panel).getByLabelText('5 of 5 goats captured')).toBeInTheDocument();
    for (const name of ['Play again', 'New game', 'Show result']) {
      expect(within(panel).getByRole('button', { name })).toBeInTheDocument();
    }
  });

  it('closes with Escape, the close button and a click outside', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await playTigerWin(user);
    await screen.findByRole('dialog', { name: 'Tigers win!' });
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Show result' }));
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Close' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Show result' }));
    const overlay = screen.getByRole('dialog').parentElement as HTMLElement;
    fireEvent.mouseDown(overlay);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  it('moves focus to the review controls', async () => {
    const user = userEvent.setup();
    await finishAndClosePopup(user);
    expect(within(review()).getByRole('button', { name: 'Previous move' })).toHaveFocus();
  });

  it('ignores clicks on the board after the game has ended', async () => {
    const user = userEvent.setup();
    await finishAndClosePopup(user);
    await user.click(cell(3, 3));
    await user.click(cell(0, 2));
    expect(cell(3, 3)).toHaveAccessibleName(/^Row 4, column 4\. Empty/);
    expect(cell(0, 2)).not.toHaveAccessibleName(/Selected/);
    expect(moveCount()).toHaveTextContent('Move 10 of 10');
    expect(cell(3, 3)).toHaveAttribute('aria-disabled', 'true');
  });

  it('"Show result" reopens the pop-up', async () => {
    const user = userEvent.setup();
    await finishAndClosePopup(user);
    await user.click(screen.getByRole('button', { name: 'Show result' }));
    const dialog = await screen.findByRole('dialog', { name: 'Tigers win!' });
    expect(dialog).toHaveTextContent('The tigers captured five goats.');
  });

  it('Play again from the status panel starts a fresh game and the next ending shows the pop-up again', async () => {
    const user = userEvent.setup();
    await finishAndClosePopup(user);
    await user.click(screen.getByRole('button', { name: 'Play again' }));
    expect(moveCount()).toHaveTextContent('Move 0 of 0');
    expect(screen.getByText("Goats' turn")).toBeInTheDocument();
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Empty/);

    await playTigerWin(user);
    expect(await screen.findByRole('dialog', { name: 'Tigers win!' })).toBeInTheDocument();
  });

  it('Play Again in the pop-up still works', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await playTigerWin(user);
    const dialog = await screen.findByRole('dialog', { name: 'Tigers win!' });
    await user.click(within(dialog).getByRole('button', { name: 'Play Again' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.getByText("Goats' turn")).toBeInTheDocument();
    expect(screen.getByText('20')).toBeInTheDocument();
  });
});

describe('post-game review', () => {
  it('starts on the final position', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await playTigerWin(user);
    // The review is on screen behind the pop-up.
    expect(moveCount()).toHaveTextContent('Move 10 of 10');
    expect(review()).toHaveTextContent('Tiger A1 → C1, captured B1');
    const bar = within(review());
    expect(bar.getByRole('button', { name: 'Next move' })).toBeDisabled();
    expect(bar.getByRole('button', { name: 'Final position' })).toBeDisabled();
  });

  it('steps back and forward with the buttons and shows each position', async () => {
    const user = userEvent.setup();
    await finishAndClosePopup(user);
    const bar = within(review());
    const panel = screen.getByRole('complementary', { name: 'Game status' });

    await user.click(bar.getByRole('button', { name: 'Previous move' }));
    expect(moveCount()).toHaveTextContent('Move 9 of 10');
    expect(review()).toHaveTextContent('Goat placed on B1');
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Goat/);
    expect(cell(0, 0)).toHaveAccessibleName(/^Row 1, column 1\. Tiger/);
    expect(cell(0, 2)).toHaveAccessibleName(/^Row 1, column 3\. Empty/);
    expect(within(panel).getByLabelText('4 of 5 goats captured')).toBeInTheDocument();

    await user.click(bar.getByRole('button', { name: 'Previous move' }));
    expect(moveCount()).toHaveTextContent('Move 8 of 10');
    expect(review()).toHaveTextContent('Tiger C1 → A1, captured B1');
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Empty/);

    await user.click(bar.getByRole('button', { name: 'Next move' }));
    expect(moveCount()).toHaveTextContent('Move 9 of 10');
    await user.click(bar.getByRole('button', { name: 'Next move' }));
    expect(moveCount()).toHaveTextContent('Move 10 of 10');
    expect(cell(0, 2)).toHaveAccessibleName(/^Row 1, column 3\. Tiger/);
  });

  it('jumps to the start and back to the final position', async () => {
    const user = userEvent.setup();
    await finishAndClosePopup(user);
    const bar = within(review());

    await user.click(bar.getByRole('button', { name: 'Start of game' }));
    expect(moveCount()).toHaveTextContent('Move 0 of 10');
    expect(review()).toHaveTextContent('Opening position');
    expect(cell(0, 0)).toHaveAccessibleName(/^Row 1, column 1\. Tiger/);
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Empty/);
    expect(cell(1, 1)).toHaveAccessibleName(/^Row 2, column 2\. Empty/);
    expect(bar.getByRole('button', { name: 'Previous move' })).toBeDisabled();
    expect(
      within(screen.getByRole('complementary', { name: 'Game status' })).getByLabelText(
        '0 of 5 goats captured',
      ),
    ).toBeInTheDocument();

    await user.click(bar.getByRole('button', { name: 'Final position' }));
    expect(moveCount()).toHaveTextContent('Move 10 of 10');
    expect(cell(0, 2)).toHaveAccessibleName(/^Row 1, column 3\. Tiger/);
  });

  it('marks the move that led to the position shown', async () => {
    const user = userEvent.setup();
    await finishAndClosePopup(user);
    const marks = () => document.querySelectorAll('.board__last-move');
    expect(marks()).toHaveLength(1);
    await user.click(within(review()).getByRole('button', { name: 'Previous move' }));
    expect(marks()).toHaveLength(1); // the goat placement circle
    await user.click(within(review()).getByRole('button', { name: 'Start of game' }));
    expect(marks()).toHaveLength(0);
  });

  it('announces the move shown politely', async () => {
    const user = userEvent.setup();
    await finishAndClosePopup(user);
    const live = review().querySelector('[aria-live]');
    expect(live).toHaveAttribute('aria-live', 'polite');
    await user.click(within(review()).getByRole('button', { name: 'Previous move' }));
    expect(live).toHaveTextContent('Move 9 of 10');
    expect(live).toHaveTextContent('Goat placed on B1');
  });

  it('steps with the arrow keys and jumps with Home and End', async () => {
    const user = userEvent.setup();
    await finishAndClosePopup(user);

    await user.keyboard('{ArrowLeft}');
    expect(moveCount()).toHaveTextContent('Move 9 of 10');
    await user.keyboard('{ArrowLeft}{ArrowLeft}');
    expect(moveCount()).toHaveTextContent('Move 7 of 10');
    await user.keyboard('{ArrowRight}');
    expect(moveCount()).toHaveTextContent('Move 8 of 10');
    await user.keyboard('{Home}');
    expect(moveCount()).toHaveTextContent('Move 0 of 10');
    await user.keyboard('{ArrowLeft}');
    expect(moveCount()).toHaveTextContent('Move 0 of 10');
    await user.keyboard('{End}');
    expect(moveCount()).toHaveTextContent('Move 10 of 10');
    await user.keyboard('{ArrowRight}');
    expect(moveCount()).toHaveTextContent('Move 10 of 10');
  });

  it('ignores the keys while a pop-up is open and inside text fields', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await playTigerWin(user);
    await screen.findByRole('dialog', { name: 'Tigers win!' });
    await user.keyboard('{ArrowLeft}');
    expect(moveCount()).toHaveTextContent('Move 10 of 10');
    await user.keyboard('{Escape}');

    const input = document.createElement('input');
    document.body.appendChild(input);
    input.focus();
    await user.keyboard('{ArrowLeft}{Home}');
    expect(moveCount()).toHaveTextContent('Move 10 of 10');
    input.remove();
    await user.keyboard('{ArrowLeft}');
    expect(moveCount()).toHaveTextContent('Move 9 of 10');
  });
});

describe('looking back during a game', () => {
  it('keeps the move bar visible during play so one click steps back, and Latest position returns to live play', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    const bar = within(review());
    expect(moveCount()).toHaveTextContent('Move 0 of 0');
    expect(bar.getByRole('button', { name: 'Previous move' })).toBeDisabled();

    await user.click(cell(0, 1)); // goat on B1
    await user.click(cell(0, 0)); // select tiger at A1
    await user.click(cell(1, 0)); // tiger to A2
    await user.click(cell(2, 2)); // goat on C3
    expect(moveCount()).toHaveTextContent('Move 3 of 3');
    expect(bar.getByRole('button', { name: 'Previous move' })).toBeEnabled();

    // One click steps straight back to move 2 without needing a separate toggle.
    await user.click(bar.getByRole('button', { name: 'Previous move' }));
    expect(moveCount()).toHaveTextContent('Move 2 of 3');
    expect(screen.getByRole('heading', { name: 'Viewing history' })).toBeInTheDocument();
    expect(cell(2, 2)).toHaveAccessibleName(/^Row 3, column 3\. Empty/);
    expect(cell(1, 0)).toHaveAccessibleName(/^Row 2, column 1\. Tiger/);
    expect(bar.getByRole('button', { name: 'Back to live' })).toBeInTheDocument();

    // Clicking while looking back does nothing, even on what would be legal moves.
    await user.click(cell(2, 2));
    await user.click(cell(1, 0));
    await user.keyboard('{ArrowLeft}');
    expect(moveCount()).toHaveTextContent('Move 1 of 3');
    await user.click(cell(3, 3));
    expect(cell(3, 3)).toHaveAccessibleName(/^Row 4, column 4\. Empty/);

    // Jumping to Latest position returns straight to live play.
    await user.click(bar.getByRole('button', { name: 'Latest position' }));
    expect(moveCount()).toHaveTextContent('Move 3 of 3');
    expect(screen.getByRole('heading', { name: "Tigers' turn" })).toBeInTheDocument();
    expect(bar.queryByRole('button', { name: 'Back to live' })).not.toBeInTheDocument();
    expect(cell(2, 2)).toHaveAccessibleName(/^Row 3, column 3\. Goat/);

    // Back to live button also returns to live play from an earlier move.
    await user.click(bar.getByRole('button', { name: 'Previous move' }));
    expect(screen.getByRole('heading', { name: 'Viewing history' })).toBeInTheDocument();
    await user.click(bar.getByRole('button', { name: 'Back to live' }));
    expect(moveCount()).toHaveTextContent('Move 3 of 3');
    expect(screen.getByRole('heading', { name: "Tigers' turn" })).toBeInTheDocument();
    await user.click(cell(1, 0)); // tiger's turn: tiger at A2 is selectable again
    expect(cell(1, 0)).toHaveAccessibleName('Row 2, column 1. Tiger. Selected');
  });

  it('opens a clickable move list to jump directly to any ply', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(0, 1)); // B1
    await user.click(cell(0, 0));
    await user.click(cell(1, 0)); // A1 -> A2
    await user.click(cell(2, 2)); // C3

    await user.click(within(review()).getByRole('button', { name: 'Moves' }));
    const moveList = screen.getByRole('region', { name: 'Move list' });
    await user.click(within(moveList).getByRole('button', { name: /^Move 1:/ }));
    expect(moveCount()).toHaveTextContent('Move 1 of 3');
    expect(cell(1, 0)).toHaveAccessibleName(/^Row 2, column 1\. Empty/);
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Goat/);

    await user.click(within(review()).getByRole('button', { name: 'Back to live' }));
    expect(moveCount()).toHaveTextContent('Move 3 of 3');
  });

  it('Undo and Restart return the move bar to live play', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(0, 1));
    await user.click(cell(0, 0));
    await user.click(cell(1, 0));
    await user.click(within(review()).getByRole('button', { name: 'Previous move' }));
    expect(moveCount()).toHaveTextContent('Move 1 of 2');
    await user.click(screen.getByRole('button', { name: 'Undo' }));
    expect(moveCount()).toHaveTextContent('Move 1 of 1');
    expect(within(review()).queryByRole('button', { name: 'Back to live' })).not.toBeInTheDocument();
  });
});
