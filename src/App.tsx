import { useEffect, useState } from 'react';
import { loadPlayableOpponents } from './computer/playableOpponents';
import type { AlgorithmDescriptor } from './computer/types';
import Game from './components/Game';

export default function App() {
  const [algorithms, setAlgorithms] = useState<AlgorithmDescriptor[] | null>(null);
  const [registryError, setRegistryError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadPlayableOpponents()
      .then((opponents) => {
        if (!cancelled) setAlgorithms(opponents);
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setRegistryError(
            error instanceof Error
              ? error.message
              : 'The model registry could not be loaded.',
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return <Game algorithms={algorithms} registryError={registryError} />;
}
