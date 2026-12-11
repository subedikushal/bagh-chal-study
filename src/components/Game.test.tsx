import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { StrictMode } from 'react';
import { afterEach, describe, expect, it } from 'vitest';
import { ModelOutputError, type AlgorithmDescriptor, type PlayerFactory } from '../computer';
import { networkDescriptor, searchDescriptor } from '../test/opponents';
import Game from './Game';

afterEach(() => {
  cleanup();
});

/** The intersection button at (row, col), matched by its accessible label prefix. */
const cell = (row: number, col: number) =>
  screen.getByRole('button', {
    name: new RegExp(`^Row ${row + 1}, column ${col + 1}\\.`),
  });

// The default opponent is the one whose rating for the computer's side is closest to 300, so PPO is preselected in the
// tests below (300 in both roles) and A2C is a different, weaker choice.
const TEST_DESCRIPTOR = networkDescriptor('ppo-test', 'PPO (test)', { goat: 300, tiger: 300 });
const TEST_DESCRIPTOR_ALT = networkDescriptor('a2c-test', 'A2C (test)', { goat: -100, tiger: 150 });
const SEARCH_DESCRIPTOR = searchDescriptor(2, 627);

/** Render the app and start a local two-player game through the config screen. */
async function startLocalGame(user: ReturnType<typeof userEvent.setup>) {
  render(<Game />);
  await user.click(screen.getByRole('button', { name: 'Start game' }));
}

/**
 * A scripted computer player: plays the given action ids in order (falling
 * back to the first legal id), recording how often it was consulted.
 */
function makeScriptedPlayer(script: number[]) {
  let call = 0;
  let count = 0;
  const factory: PlayerFactory = () => ({
    chooseAction: async (_state, legalActionIds) => {
      count += 1;
      const preferred = script[call];
      call += 1;
      const actionId =
        preferred !== undefined && legalActionIds.includes(preferred)
          ? preferred
          : legalActionIds[0];
      return { actionId };
    },
  });
  return { factory, calls: () => count };
}

/**
 * A computer player whose inference hangs until `release(id)` is called, so
 * tests can observe the in-flight state and deliver a late result.
 */
function makeGatedPlayer() {
  let count = 0;
  let release: ((id: number) => void) | null = null;
  const factory: PlayerFactory = () => ({
    chooseAction: async (_state, legalActionIds) => {
      count += 1;
      const id = await new Promise<number>((resolve) => {
        release = resolve;
      });
      return { actionId: legalActionIds.includes(id) ? id : legalActionIds[0] };
    },
  });
  return {
    factory,
    calls: () => count,
    release: (id: number) => {
      release?.(id);
      release = null;
    },
  };
}

/** A computer player whose first `failTimes` calls raise ModelOutputError. */
function makeFailingPlayer(failTimes: number) {
  let count = 0;
  const factory: PlayerFactory = () => ({
    chooseAction: async (_state, legalActionIds) => {
      count += 1;
      if (count <= failTimes) {
        throw new ModelOutputError('Invalid model output: test failure');
      }
      return { actionId: legalActionIds[0] };
    },
  });
  return { factory, calls: () => count };
}

/** Start a computer game; `side` selects which side the human plays. */
async function startComputerGame(
  user: ReturnType<typeof userEvent.setup>,
  props: { algorithms: AlgorithmDescriptor[]; playerFactory: PlayerFactory },
  side: 'goat' | 'tiger' = 'goat',
) {
  render(
    <Game
      algorithms={props.algorithms}
      playerFactory={props.playerFactory}
      thinkingDelayMs={0}
    />,
  );
  await user.click(screen.getByRole('radio', { name: 'Computer' }));
  if (side === 'tiger') {
    await user.click(screen.getByRole('radio', { name: /Tigers/ }));
  }
  await user.click(screen.getByRole('button', { name: 'Start game' }));
}

describe('pre-game config screen', () => {
  it('starts on the config screen with local mode selected', () => {
    render(<Game />);
    expect(screen.getByRole('heading', { name: 'New game' })).toBeInTheDocument();
    expect(screen.getByRole('radio', { name: 'A friend' })).toBeChecked();
    // No validated models are loaded, so computer mode is unavailable.
    expect(screen.getByRole('radio', { name: 'Computer' })).toBeDisabled();
    expect(screen.queryByRole('button', { name: /^Row \d+, column \d+\./ })).not.toBeInTheDocument();
  });

  it('starts a local game from the config screen', async () => {
    const user = userEvent.setup();
    render(<Game />);
    await user.click(screen.getByRole('button', { name: 'Start game' }));
    expect(
      screen.getAllByRole('button', { name: /^Row \d+, column \d+\./ }),
    ).toHaveLength(25);
    expect(screen.getByText("Goats' turn")).toBeInTheDocument();
    expect(screen.getByText('Local two-player')).toBeInTheDocument();
  });

  it('shows a registry error and keeps local mode available', async () => {
    const user = userEvent.setup();
    render(<Game registryError="Model registry request failed with HTTP 404" />);
    expect(screen.getByRole('radio', { name: 'Computer' })).toBeDisabled();
    expect(screen.getByText(/Computer opponents could not be loaded/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Start game' }));
    expect(screen.getByText('Local two-player')).toBeInTheDocument();
  });

  it('shows a loading state while the registry is still arriving', () => {
    render(<Game algorithms={null} />);
    expect(screen.getByRole('radio', { name: 'Computer' })).toBeDisabled();
    expect(screen.getByText(/Loading opponents/)).toBeInTheDocument();
  });

  it('lists only validated algorithms and starts a computer game', async () => {
    const user = userEvent.setup();
    const scripted = makeScriptedPlayer([]);
    render(
      <Game
        algorithms={[TEST_DESCRIPTOR, TEST_DESCRIPTOR_ALT]}
        playerFactory={scripted.factory}
        thinkingDelayMs={0}
      />,
    );
    await user.click(screen.getByRole('radio', { name: 'Computer' }));
    expect(screen.getAllByRole('option')).toHaveLength(2);
    await user.selectOptions(screen.getByRole('combobox', { name: 'Computer opponent' }), TEST_DESCRIPTOR_ALT.algorithmId);
    await user.click(screen.getByRole('radio', { name: /Tigers/ }));
    await user.click(screen.getByRole('button', { name: 'Start game' }));
    // The computer (goats) makes the opening placement.
    await screen.findByText('Your turn');
    expect(screen.getByText(/You play .* · A2C \(test\)/)).toBeInTheDocument();
  });

  it('keeps local play available when the publisher enables no opponents', () => {
    render(<Game algorithms={[]} />);
    expect(screen.getByRole('radio', { name: 'Computer' })).toBeDisabled();
    expect(screen.getByText('Local play only.')).toBeVisible();
    expect(screen.getByRole('button', { name: 'Start game' })).toBeEnabled();
  });

  it('offers every opponent for either side, easiest first for the side the computer plays', async () => {
    const user = userEvent.setup();
    const strongGoat = networkDescriptor('strong-goat', 'Strong goat', { goat: 500, tiger: 120 });
    const strongTiger = networkDescriptor('strong-tiger', 'Strong tiger', { goat: 150, tiger: 520 });
    render(
      <Game
        algorithms={[strongGoat, strongTiger]}
        playerFactory={makeScriptedPlayer([]).factory}
        thinkingDelayMs={0}
      />,
    );
    await user.click(screen.getByRole('radio', { name: 'Computer' }));
    const learners = screen.getByRole('combobox', { name: 'Computer opponent' });
    const order = () => within(learners).getAllByRole('option').map((r) => (r as HTMLInputElement).value);

    // The human plays the goats, so the computer plays the tigers: the agent that is weaker as the tiger comes first.
    expect(order()).toEqual(['strong-goat', 'strong-tiger']);
    await user.click(screen.getByRole('radio', { name: /Tigers/ }));
    expect(order()).toEqual(['strong-tiger', 'strong-goat']);
  });

  it('shows the strength of each opponent for the side the computer plays', async () => {
    const user = userEvent.setup();
    render(
      <Game
        algorithms={[TEST_DESCRIPTOR_ALT]}
        playerFactory={makeScriptedPlayer([]).factory}
        thinkingDelayMs={0}
      />,
    );
    await user.click(screen.getByRole('radio', { name: 'Computer' }));
    const option = () => screen.getByRole('option', { name: /A2C/ });
    expect(option()).toHaveTextContent('150 Elo');
    await user.click(screen.getByRole('radio', { name: /Tigers/ }));
    expect(option()).toHaveTextContent('-100 Elo');
  });

  it('links the masthead to the Documentation page', () => {
    render(<Game algorithms={[]} />);
    expect(screen.getByRole('link', { name: 'Documentation' })).toHaveAttribute('href', '/guide/');
  });

  it('tells the player beside the opponent list that a higher Elo is stronger', async () => {
    const user = userEvent.setup();
    const strongGoat = networkDescriptor('strong-goat', 'Strong goat', { goat: 500, tiger: 120 });
    const strongTiger = networkDescriptor('strong-tiger', 'Strong tiger', { goat: 150, tiger: 520 });
    render(
      <Game
        algorithms={[strongTiger, strongGoat]}
        playerFactory={makeScriptedPlayer([]).factory}
        thinkingDelayMs={0}
      />,
    );
    await user.click(screen.getByRole('radio', { name: 'Computer' }));
    const select = screen.getByRole('combobox', { name: 'Computer opponent' });
    expect(select).toHaveAccessibleDescription(/higher is stronger/);
    expect(select).toHaveAccessibleDescription(/strength as the tigers, the side it will play/);
    const elos = () => within(select).getAllByRole('option').map((o) => Number(o.textContent!.match(/(-?\d+) Elo/)![1]));
    expect(elos()).toEqual([120, 520]);
    await user.click(screen.getByRole('radio', { name: /Tigers/ }));
    expect(select).toHaveAccessibleDescription(/strength as the goats, the side it will play/);
    expect(elos()).toEqual([150, 500]);
  });

  it('preselects the opponent closest to a medium strength for the computer side', async () => {
    const user = userEvent.setup();
    render(
      <Game
        algorithms={[TEST_DESCRIPTOR_ALT, SEARCH_DESCRIPTOR, TEST_DESCRIPTOR]}
        playerFactory={makeScriptedPlayer([]).factory}
        thinkingDelayMs={0}
      />,
    );
    await user.click(screen.getByRole('radio', { name: 'Computer' }));
    expect(screen.getByRole('combobox')).toHaveValue(TEST_DESCRIPTOR.algorithmId);
  });

  it('keeps the chosen opponent when the human switches sides', async () => {
    const user = userEvent.setup();
    render(
      <Game
        algorithms={[TEST_DESCRIPTOR, TEST_DESCRIPTOR_ALT, SEARCH_DESCRIPTOR]}
        playerFactory={makeScriptedPlayer([]).factory}
        thinkingDelayMs={0}
      />,
    );
    await user.click(screen.getByRole('radio', { name: 'Computer' }));
    await user.selectOptions(screen.getByRole('combobox'), SEARCH_DESCRIPTOR.algorithmId);
    await user.click(screen.getByRole('radio', { name: /Tigers/ }));
    expect(screen.getByRole('combobox')).toHaveValue(SEARCH_DESCRIPTOR.algorithmId);
    await user.click(screen.getByRole('radio', { name: /Goats/ }));
    expect(screen.getByRole('combobox')).toHaveValue(SEARCH_DESCRIPTOR.algorithmId);
  });

  it('can start a game against a search opponent', async () => {
    const user = userEvent.setup();
    const scripted = makeScriptedPlayer([]);
    render(
      <Game
        algorithms={[TEST_DESCRIPTOR, SEARCH_DESCRIPTOR]}
        playerFactory={scripted.factory}
        thinkingDelayMs={0}
      />,
    );
    await user.click(screen.getByRole('radio', { name: 'Computer' }));
    await user.selectOptions(screen.getByRole('combobox'), SEARCH_DESCRIPTOR.algorithmId);
    await user.click(screen.getByRole('radio', { name: /Tigers/ }));
    await user.click(screen.getByRole('button', { name: 'Start game' }));
    await screen.findByText('Your turn');
    expect(screen.getByText('You play tigers · Alpha-beta, depth 2')).toBeInTheDocument();
    expect(scripted.calls()).toBe(1);
  });
});

describe('initial render', () => {
  it('shows the title, subtitle, board, and status', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    expect(screen.getByRole('heading', { name: 'Bagh-Chal' })).toBeInTheDocument();
    expect(
      screen.getByText('A strategy game from Nepal'),
    ).toBeInTheDocument();
    expect(screen.getAllByRole('button', { name: /^Row \d+, column \d+\./ })).toHaveLength(25);
    expect(screen.getAllByRole('button', { name: /Tiger/ })).toHaveLength(4);
    expect(screen.getByText("Goats' turn")).toBeInTheDocument();
    expect(screen.getByText('20')).toBeInTheDocument();
    expect(screen.getByLabelText('0 of 5 goats captured')).toBeInTheDocument();
    expect(screen.getByText('Place a goat on an empty intersection')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Undo' })).toBeDisabled();
  });
});

describe('goat placement', () => {
  it('places a goat on a clicked empty intersection and passes the turn', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(0, 1));
    expect(cell(0, 1)).toHaveAccessibleName('Row 1, column 2. Goat');
    expect(screen.getByText("Tigers' turn")).toBeInTheDocument();
    expect(screen.getByText('Select a tiger to move')).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent(
      'Goat placed at row 1, column 2. Tigers\' turn.',
    );
  });

  it('does not let a placed goat be selected during the placement phase', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(1, 1)); // goat placed
    await user.click(cell(0, 0)); // select tiger
    await user.click(cell(1, 0)); // tiger moves
    // Goat turn again: clicking the placed goat must be a no-op.
    await user.click(cell(1, 1));
    expect(cell(1, 1)).toHaveAccessibleName('Row 2, column 2. Goat');
    expect(screen.getAllByRole('button', { name: /\bGoat\b/ })).toHaveLength(1);
    expect(screen.getByText('Place a goat on an empty intersection')).toBeInTheDocument();
  });
});

describe('selection and legal destinations', () => {
  it('highlights legal moves and captures for a selected tiger', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(1, 1)); // goat at (1,1)
    await user.click(cell(0, 0)); // select corner tiger
    expect(cell(0, 0)).toHaveAccessibleName('Row 1, column 1. Tiger. Selected');
    expect(cell(0, 1)).toHaveAccessibleName('Row 1, column 2. Empty. Legal destination');
    expect(cell(1, 0)).toHaveAccessibleName('Row 2, column 1. Empty. Legal destination');
    expect(cell(2, 2)).toHaveAccessibleName('Row 3, column 3. Empty. Capture destination');
  });

  it('deselects when the selected piece is clicked again', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(1, 1));
    await user.click(cell(0, 0));
    expect(cell(0, 0)).toHaveAccessibleName(/Selected/);
    await user.click(cell(0, 0));
    expect(cell(0, 0)).toHaveAccessibleName('Row 1, column 1. Tiger');
  });

  it('deselects on an invalid click and switches selection between pieces', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(2, 2)); // keep the corner area open
    await user.click(cell(0, 0)); // select tiger
    await user.click(cell(3, 3)); // invalid: empty, not a destination
    expect(cell(0, 0)).toHaveAccessibleName('Row 1, column 1. Tiger');
    await user.click(cell(4, 4)); // select a different tiger
    expect(cell(4, 4)).toHaveAccessibleName('Row 5, column 5. Tiger. Selected');
  });
});

describe('movement and capture', () => {
  it('moves a tiger to a legal destination', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(1, 1));
    await user.click(cell(0, 0));
    await user.click(cell(1, 0));
    expect(cell(1, 0)).toHaveAccessibleName('Row 2, column 1. Tiger');
    // The vacated square is empty; it also shows as a placement destination
    // because it is the goats' placement turn.
    expect(cell(0, 0)).toHaveAccessibleName(/^Row 1, column 1\. Empty/);
    expect(screen.getByText("Goats' turn")).toBeInTheDocument();
  });

  it('captures a goat on a highlighted capture destination', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(0, 1)); // goat in the tiger's jump path
    await user.click(cell(0, 0));
    await user.click(cell(0, 2));
    expect(cell(0, 2)).toHaveAccessibleName('Row 1, column 3. Tiger');
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Empty/);
    expect(screen.getByLabelText('1 of 5 goats captured')).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent(
      'Tiger captures a goat at row 1, column 2.',
    );
  });
});

describe('undo', () => {
  it('reverses the most recent complete turn', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(0, 1)); // goat placed
    await user.click(cell(0, 0)); // select tiger
    await user.click(cell(0, 2)); // capture
    expect(cell(0, 2)).toHaveAccessibleName('Row 1, column 3. Tiger');

    await user.click(screen.getByRole('button', { name: 'Undo' }));
    expect(cell(0, 1)).toHaveAccessibleName('Row 1, column 2. Goat');
    expect(cell(0, 0)).toHaveAccessibleName('Row 1, column 1. Tiger');
    expect(screen.getByText("Tigers' turn")).toBeInTheDocument();
    expect(screen.getByLabelText('0 of 5 goats captured')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Undo' }));
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Empty/);
    expect(screen.getByText("Goats' turn")).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Undo' })).toBeDisabled();
  });
});

describe('restart', () => {
  it('asks for confirmation mid-game and resets the board', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(cell(0, 1));

    await user.click(screen.getByRole('button', { name: 'Restart' }));
    const dialog = await screen.findByRole('dialog', { name: 'Restart the game?' });
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(cell(0, 1)).toHaveAccessibleName('Row 1, column 2. Goat');

    await user.click(screen.getByRole('button', { name: 'Restart' }));
    const again = await screen.findByRole('dialog', { name: 'Restart the game?' });
    await user.click(within(again).getByRole('button', { name: 'Restart' }));
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Empty/);
    expect(screen.getByText("Goats' turn")).toBeInTheDocument();
    expect(screen.getByText('20')).toBeInTheDocument();
  });
});

describe('full game to victory', () => {
  it('ends with a winner announcement and Play Again resets the game', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    for (let i = 0; i < 5; i += 1) {
      await user.click(cell(0, 1)); // place a goat in the jump path
      const tigerCol = i % 2 === 0 ? 0 : 2;
      await user.click(cell(0, tigerCol)); // select the tiger
      const destCol = i % 2 === 0 ? 2 : 0;
      await user.click(cell(0, destCol)); // capture
    }
    const dialog = await screen.findByRole('dialog', { name: 'Tigers win!' });
    expect(dialog).toHaveTextContent('The tigers captured five goats.');
    expect(screen.getByRole('status')).toHaveTextContent('Tigers win!');

    await user.click(within(dialog).getByRole('button', { name: 'Play Again' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(cell(0, 0)).toHaveAccessibleName('Row 1, column 1. Tiger');
    expect(screen.getByText("Goats' turn")).toBeInTheDocument();
    expect(screen.getByText('20')).toBeInTheDocument();
  });
});

describe('keyboard interaction', () => {
  it('moves focus with arrow keys and activates with Enter', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    cell(0, 0).focus();
    await user.keyboard('{ArrowRight}');
    expect(cell(0, 1)).toHaveFocus();
    await user.keyboard('{ArrowDown}');
    expect(cell(1, 1)).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(cell(1, 1)).toHaveAccessibleName('Row 2, column 2. Goat');
  });
});

describe('rules dialog', () => {
  it('opens, shows the rules, and closes with Escape', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(screen.getByRole('button', { name: 'How to play' }));
    const dialog = await screen.findByRole('dialog', { name: 'How to play Bagh-Chal' });
    expect(dialog).toHaveTextContent(
      'Tigers win immediately after capturing five goats.',
    );
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
});

describe('human vs computer', () => {
  it('computer makes the opening goat placement when the human plays Tigers', async () => {
    const user = userEvent.setup();
    const scripted = makeScriptedPlayer([6]); // place the goat at (1,1)
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: scripted.factory }, 'tiger');
    await screen.findByText('Your turn');
    expect(cell(1, 1)).toHaveAccessibleName('Row 2, column 2. Goat');
    // Only the computer's opening move is in history: undo is disabled.
    expect(screen.getByRole('button', { name: 'Undo' })).toBeDisabled();
    // The human can now move a tiger.
    await user.click(cell(0, 0));
    expect(cell(0, 0)).toHaveAccessibleName('Row 1, column 1. Tiger. Selected');
  });

  it('human plays goats and the computer responds as tigers', async () => {
    const user = userEvent.setup();
    const scripted = makeScriptedPlayer([26]); // tiger (0,0) -> (0,1)
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: scripted.factory });
    await user.click(cell(1, 1)); // human places a goat; the computer (tigers) moves
    await screen.findByText('Your turn'); // resolves only once the computer tiger moved
    expect(cell(0, 1)).toHaveAccessibleName('Row 1, column 2. Tiger');
    expect(scripted.calls()).toBe(1);
  });

  it('makes exactly one computer move per turn under StrictMode', async () => {
    const user = userEvent.setup();
    const scripted = makeScriptedPlayer([]);
    render(
      <Game
        algorithms={[TEST_DESCRIPTOR]}
        playerFactory={scripted.factory}
        thinkingDelayMs={0}
      />,
      { wrapper: StrictMode },
    );
    await user.click(screen.getByRole('radio', { name: 'Computer' }));
    await user.click(screen.getByRole('radio', { name: /Tigers/ }));
    await user.click(screen.getByRole('button', { name: 'Start game' }));
    await screen.findByText('Your turn');
    expect(scripted.calls()).toBe(1);
    // Exactly one goat was placed by the single computer move.
    expect(screen.getAllByRole('button', { name: /\bGoat\b/ })).toHaveLength(1);
  });

  it('disables the board and shows the thinking indicator while inferring', async () => {
    const user = userEvent.setup();
    const gated = makeGatedPlayer();
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: gated.factory });
    await user.click(cell(1, 1)); // human goat -> computer (tiger) turn
    await screen.findByText(/Computer is thinking/);
    expect(cell(0, 0)).toHaveAttribute('aria-disabled', 'true');
    // Clicking the board does nothing while the inference is in flight.
    await user.click(cell(0, 1));
    expect(gated.calls()).toBe(1);
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Empty/);
    // Release the inference with a legal tiger move: (0,0) -> (0,1).
    gated.release(26);
    await screen.findByText('Your turn');
    expect(cell(0, 1)).toHaveAccessibleName('Row 1, column 2. Tiger');
  });

  it('undo reverses the computer move and the preceding human move', async () => {
    const user = userEvent.setup();
    const scripted = makeScriptedPlayer([26]);
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: scripted.factory });
    await user.click(cell(1, 1)); // human goat; the computer (tigers) moves
    await screen.findByText('Your turn'); // resolves only once the computer moved
    expect(cell(0, 1)).toHaveAccessibleName('Row 1, column 2. Tiger');

    await user.click(screen.getByRole('button', { name: 'Undo' }));
    // Back to the initial position: the human is in control again.
    expect(cell(1, 1)).toHaveAccessibleName(/^Row 2, column 2\. Empty/);
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Empty/);
    expect(screen.getByText('Your turn')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Undo' })).toBeDisabled();
  });

  it('restart cancels a pending inference and ignores the late result', async () => {
    const user = userEvent.setup();
    const gated = makeGatedPlayer();
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: gated.factory });
    await user.click(cell(1, 1)); // human goat; computer inference is pending
    await screen.findByText(/Computer is thinking/);

    await user.click(screen.getByRole('button', { name: 'Restart' }));
    const dialog = await screen.findByRole('dialog', { name: 'Restart the game?' });
    await user.click(within(dialog).getByRole('button', { name: 'Restart' }));
    expect(cell(1, 1)).toHaveAccessibleName(/^Row 2, column 2\. Empty/);

    // The late inference result must be ignored: no move, no error.
    gated.release(26);
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(cell(0, 1)).toHaveAccessibleName(/^Row 1, column 2\. Empty/);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.getByText('Your turn')).toBeInTheDocument();
  });

  it('shows a model error modal and Retry re-runs the inference', async () => {
    const user = userEvent.setup();
    const failing = makeFailingPlayer(1); // first call fails, second succeeds
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: failing.factory });
    await user.click(cell(1, 1));
    const dialog = await screen.findByRole('dialog', {
      name: "The computer couldn't make a move",
    });
    expect(dialog).toHaveTextContent('Invalid model output: test failure');
    // The board is unchanged.
    expect(cell(1, 1)).toHaveAccessibleName('Row 2, column 2. Goat');

    await user.click(within(dialog).getByRole('button', { name: 'Retry' }));
    await screen.findByText('Your turn');
    expect(failing.calls()).toBe(2);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  it('Choosing an opponent from the error dialog returns to the config screen', async () => {
    const user = userEvent.setup();
    const failing = makeFailingPlayer(Number.POSITIVE_INFINITY);
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: failing.factory });
    await user.click(cell(1, 1));
    const dialog = await screen.findByRole('dialog', {
      name: "The computer couldn't make a move",
    });
    await user.click(within(dialog).getByRole('button', { name: 'Choose opponent' }));
    expect(screen.getByRole('heading', { name: 'New game' })).toBeInTheDocument();
    expect(screen.getByRole('radio', { name: 'Computer' })).toBeChecked();
  });

  it('Continuing locally keeps the position and continues locally', async () => {
    const user = userEvent.setup();
    const failing = makeFailingPlayer(Number.POSITIVE_INFINITY);
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: failing.factory });
    await user.click(cell(1, 1)); // goat placed; it is now the tigers' turn
    const dialog = await screen.findByRole('dialog', {
      name: "The computer couldn't make a move",
    });
    await user.click(within(dialog).getByRole('button', { name: 'Continue locally' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.getByText('Local two-player')).toBeInTheDocument();
    // The human takes over the tigers from the current position.
    await user.click(cell(0, 0));
    expect(cell(0, 0)).toHaveAccessibleName('Row 1, column 1. Tiger. Selected');
  });

  it('New game returns to the config screen with the selection preserved', async () => {
    const user = userEvent.setup();
    const scripted = makeScriptedPlayer([]);
    render(
      <Game
        algorithms={[TEST_DESCRIPTOR, TEST_DESCRIPTOR_ALT]}
        playerFactory={scripted.factory}
        thinkingDelayMs={0}
      />,
    );
    await user.click(screen.getByRole('radio', { name: 'Computer' }));
    await user.selectOptions(screen.getByRole('combobox'), TEST_DESCRIPTOR_ALT.algorithmId);
    await user.click(screen.getByRole('button', { name: 'Start game' }));
    expect(screen.getByText(/You play .* · A2C \(test\)/)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'New game' }));
    expect(screen.getByRole('heading', { name: 'New game' })).toBeInTheDocument();
    expect(screen.getByRole('radio', { name: 'Computer' })).toBeChecked();
    expect(screen.getByRole('combobox')).toHaveValue(TEST_DESCRIPTOR_ALT.algorithmId);
  });

  it('New Game returns to the config screen', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    await user.click(screen.getByRole('button', { name: 'New game' }));
    expect(screen.getByRole('heading', { name: 'New game' })).toBeInTheDocument();
  });
});

describe('board and status enhancements', () => {
  it('renders A-E and 1-5 coordinates around the board and updates last-move and capture markers', async () => {
    const user = userEvent.setup();
    await startLocalGame(user);
    const frame = document.querySelector('.board-frame') as HTMLElement;
    expect(frame.querySelector('.board-frame__files')).toHaveTextContent('ABCDE');
    expect(frame.querySelector('.board-frame__ranks')).toHaveTextContent('12345');

    // Smart hover: on tiger's turn, tigers are clickable while the placed goat at B1 is not.
    await user.click(cell(0, 1));
    expect(document.querySelector('.board__last-move--place')).toBeInTheDocument();
    expect(document.querySelector('.board__last-ring')).toBeInTheDocument();
    expect(cell(0, 0)).toHaveClass('intersection--clickable');
    expect(cell(0, 1)).not.toHaveClass('intersection--clickable');

    // Tiger capture adds capture marker and origin dot; on goat's turn empty squares are clickable and tigers are not.
    await user.click(cell(0, 0));
    await user.click(cell(0, 2));
    expect(document.querySelector('.board__last-move--capture')).toBeInTheDocument();
    expect(document.querySelector('.board__last-capture')).toBeInTheDocument();
    expect(cell(0, 2)).not.toHaveClass('intersection--clickable');
    expect(cell(0, 1)).toHaveClass('intersection--clickable');
    expect(cell(1, 1)).toHaveClass('intersection--clickable');
  });

  it('tracks trapped tigers, phase badge, Elo badge, and supports Ctrl+Z undo', async () => {
    const user = userEvent.setup();
    const scripted = makeScriptedPlayer([]);
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: scripted.factory }, 'goat');
    const panel = screen.getByRole('complementary', { name: 'Game status' });
    expect(within(panel).getByText('Placement')).toBeInTheDocument();
    expect(within(panel).getByText('300 Elo')).toBeInTheDocument();
    expect(within(panel).getByLabelText('0 of 4 tigers trapped')).toBeInTheDocument();

    // Local test for Ctrl+Z undo + live trapped-tiger indicator
    cleanup();
    await startLocalGame(user);
    // Cage the corner tiger at A1=(0,0) across 6 rounds while toggling bottom-right tiger E5 <-> E4.
    const cageSquares: Array<[number, number]> = [
      [0, 1],
      [1, 0],
      [1, 1],
      [0, 2],
      [2, 0],
      [2, 2],
    ];
    for (let i = 0; i < cageSquares.length; i += 1) {
      const [r, c] = cageSquares[i];
      await user.click(cell(r, c));
      if (i < cageSquares.length - 1) {
        const fromRow = i % 2 === 0 ? 4 : 3;
        const toRow = i % 2 === 0 ? 3 : 4;
        await user.click(cell(fromRow, 4));
        await user.click(cell(toRow, 4));
      }
    }
    expect(screen.getByLabelText('1 of 4 tigers trapped')).toBeInTheDocument();
    expect(document.querySelectorAll('.piece--trapped')).toHaveLength(1);

    await user.keyboard('{Control>}z{/Control}');
    expect(cell(2, 2)).toHaveAccessibleName(/^Row 3, column 3\. Empty/);
    expect(screen.getByLabelText('0 of 4 tigers trapped')).toBeInTheDocument();
  });

  it('swaps sides against the same computer opponent cleanly and toggles sound', async () => {
    const user = userEvent.setup();
    const scripted = makeScriptedPlayer([]);
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: scripted.factory }, 'goat');

    // Toggle sound mute/unmute cleanly.
    const muteBtn = screen.getByRole('button', { name: 'Mute sounds' });
    expect(muteBtn).toHaveAttribute('aria-pressed', 'true');
    await user.click(muteBtn);
    expect(screen.getByRole('button', { name: 'Unmute sounds' })).toHaveAttribute('aria-pressed', 'false');

    // Before any move (moveNumber 0), Swap sides flips straight over without confirmation.
    await user.click(screen.getByRole('button', { name: 'Swap sides' }));
    await screen.findByText('Your turn');
    expect(screen.getByText(/You play tigers · PPO \(test\)/)).toBeInTheDocument();

    // After making a move, Swap sides confirms first.
    await user.click(cell(0, 0));
    await user.click(cell(1, 0));
    await screen.findByText('Your turn');
    await user.click(screen.getByRole('button', { name: 'Swap sides' }));
    const confirm = await screen.findByRole('dialog', { name: 'Swap sides?' });
    await user.click(within(confirm).getByRole('button', { name: 'Swap sides' }));
    expect(screen.getByText(/You play goats · PPO \(test\)/)).toBeInTheDocument();
  });

  it('returns to the setup screen when clicking the Bagh-Chal brand header', async () => {
    const user = userEvent.setup();
    const scripted = makeScriptedPlayer([]);
    await startComputerGame(user, { algorithms: [TEST_DESCRIPTOR], playerFactory: scripted.factory }, 'goat');
    expect(screen.queryByRole('heading', { name: 'New game' })).not.toBeInTheDocument();

    const brandLink = screen.getByRole('link', { name: /Bagh-Chal/ });
    expect(brandLink).toHaveAttribute('href', '/');
    await user.click(brandLink);
    expect(screen.getByRole('heading', { name: 'New game' })).toBeInTheDocument();
    expect(screen.getByRole('radio', { name: 'Computer' })).toBeChecked();
  });
});
