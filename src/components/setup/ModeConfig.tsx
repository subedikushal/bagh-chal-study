import { useState } from 'react';
import { defaultOpponent, ratingFor } from '../../computer/strength';
import type { AlgorithmDescriptor, GameConfig } from '../../computer/types';
import type { Player } from '../../game/types';

interface ModeConfigProps {
  algorithms: AlgorithmDescriptor[] | null;
  registryError: string | null;
  initialConfig: GameConfig;
  onStart: (config: GameConfig) => void;
}

export default function ModeConfig({
  algorithms,
  registryError,
  initialConfig,
  onStart,
}: ModeConfigProps) {
  const [mode, setMode] = useState(initialConfig.mode);
  const [humanSide, setHumanSide] = useState<Player>(
    initialConfig.mode === 'computer' ? initialConfig.humanSide : 'goat',
  );
  const [chosenId, setChosenId] = useState(
    initialConfig.mode === 'computer' ? initialConfig.algorithmId : '',
  );
  const opponents = algorithms ?? [];
  const role = humanSide === 'goat' ? 'tiger' : 'goat';
  const available = !registryError && opponents.length > 0;
  const computer = mode === 'computer' && available;
  const selected =
    opponents.find((opponent) => opponent.algorithmId === chosenId) ?? defaultOpponent(opponents, role);
  const sorted = [...opponents].sort((a, b) => ratingFor(a, role).elo - ratingFor(b, role).elo);

  return (
    <form
      className="panel setup"
      aria-label="Game setup"
      onSubmit={(event) => {
        event.preventDefault();
        onStart(
          computer && selected
            ? { mode: 'computer', humanSide, algorithmId: selected.algorithmId }
            : { mode: 'local' },
        );
      }}
    >
      <h2>New game</h2>
      <fieldset>
        <legend>Play with</legend>
        <div className="switch">
          <label>
            <input type="radio" name="mode" checked={!computer} onChange={() => setMode('local')} />
            A friend
          </label>
          <label>
            <input
              type="radio"
              name="mode"
              checked={computer}
              disabled={!available}
              onChange={() => setMode('computer')}
            />
            Computer
          </label>
        </div>
      </fieldset>
      {!available && (
        <p className="muted" role="status">
          {registryError
            ? 'Computer opponents could not be loaded.'
            : algorithms === null
              ? 'Loading opponents…'
              : 'Local play only.'}
        </p>
      )}
      {computer && selected && (
        <>
          <fieldset>
            <legend>Your side</legend>
            <div className="switch">
              <label>
                <input
                  type="radio"
                  name="side"
                  checked={humanSide === 'goat'}
                  onChange={() => setHumanSide('goat')}
                />
                Goats
              </label>
              <label>
                <input
                  type="radio"
                  name="side"
                  checked={humanSide === 'tiger'}
                  onChange={() => setHumanSide('tiger')}
                />
                Tigers
              </label>
            </div>
          </fieldset>
          <div className="opponent-field">
            <label className="field">
              Computer opponent
              <select
                value={selected.algorithmId}
                aria-describedby="opponent-elo-hint"
                onChange={(event) => setChosenId(event.target.value)}
              >
                {sorted.map((opponent) => (
                  <option key={opponent.algorithmId} value={opponent.algorithmId}>
                    {opponent.displayName} · {Math.round(ratingFor(opponent, role).elo)} Elo
                  </option>
                ))}
              </select>
            </label>
            <p id="opponent-elo-hint" className="muted">
              Elo is a strength score: higher is stronger. Each number is the opponent’s strength as the{' '}
              {role === 'goat' ? 'goats' : 'tigers'}, the side it will play. The list runs from weakest to strongest.
            </p>
          </div>
        </>
      )}
      <button className="button start" type="submit">
        Start game <span aria-hidden="true">→</span>
      </button>
    </form>
  );
}
