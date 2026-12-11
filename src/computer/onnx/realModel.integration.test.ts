// @vitest-environment node
/**
 * Integration test: loads the REAL exported ONNX networks from public/models through onnxruntime-web's Node build and
 * runs the full ComputerPlayer pipeline (registry -> session -> logits -> mask -> argmax) against the TS rule engine.
 * Skipped when no exported models are present; regenerate them with `python -m training.export` (see
 * docs/reproducing.md).
 *
 * Runs in the node environment (not jsdom) because it reads model files from disk instead of fetching them. Note that
 * vitest executes describe bodies even for skipped suites, so all file I/O happens in beforeAll, not at collection.
 */
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import { decodeAction, encodeState, getLegalActionIds } from '../../game/encoding';
import { applyMove, createInitialState, isLegalMove } from '../../game/rules';
import type { GameState, Player } from '../../game/types';
import { createPlayer } from '../playerFactory';
import { validateRegistry } from '../registry';
import type { AlgorithmDescriptor, ComputerPlayer } from '../types';
import { MainThreadInferenceBackend, type ModelFetch } from './mainThreadBackend';

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');
const modelsRoot = join(repoRoot, 'public', 'models');
const registryPath = join(modelsRoot, 'registry.json');
const modelsBaseUrl = pathToFileURL(modelsRoot).href;
// Trailing slash: onnxruntime-web concatenates the .wasm/.mjs file name directly onto wasmPaths.
const ortDistDir = join(repoRoot, 'node_modules', 'onnxruntime-web', 'dist') + '/';

const algorithms: AlgorithmDescriptor[] = existsSync(registryPath)
  ? validateRegistry(JSON.parse(readFileSync(registryPath, 'utf8'))).algorithms
  : [];
const networks = algorithms.filter((entry) => entry.family === 'reinforcement-learning');
const NETWORKS = networks.map((entry) => entry.algorithmId);
const ROLES: readonly Player[] = ['goat', 'tiger'];

/** Node's fetch does not support file:// URLs; read from disk instead. */
const fileFetch: ModelFetch = async (url) => {
  try {
    const buffer = await readFile(fileURLToPath(url));
    const bytes = new Uint8Array(buffer.byteLength);
    bytes.set(buffer);
    return { ok: true, status: 200, arrayBuffer: async () => bytes.buffer };
  } catch {
    return { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) };
  }
};

const sha256 = (relativePath: string): string =>
  createHash('sha256').update(readFileSync(join(modelsRoot, relativePath))).digest('hex');

/** A position in which `role` is to move: the initial one for goats, one goat placement later for tigers. */
function positionFor(role: Player): GameState {
  const start = createInitialState();
  if (role === 'goat') return start;
  return applyMove(start, decodeAction(getLegalActionIds(start)[0]));
}

describe.skipIf(networks.length === 0)('real ONNX model integration', () => {
  let backend: MainThreadInferenceBackend;
  const descriptor = (id: string): AlgorithmDescriptor => {
    const entry = algorithms.find((a) => a.algorithmId === id);
    if (!entry) throw new Error(`${id} is missing from registry.json`);
    return entry;
  };

  beforeAll(() => {
    backend = new MainThreadInferenceBackend(ortDistDir, fileFetch);
  });

  afterAll(async () => {
    await backend.dispose();
  });

  it('offers the six calibrated search depths alongside the networks', () => {
    expect(algorithms.filter((a) => a.family === 'search').map((a) => a.depth)).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it('registry checksums match the artifact files', () => {
    for (const id of NETWORKS) {
      const { metadata } = descriptor(id);
      for (const role of ROLES) {
        expect(sha256(metadata!.artifacts[role]), `${id} ${role}`).toBe(metadata!.checksums[role]);
      }
    }
  });

  describe.each(NETWORKS)('%s', (id) => {
    it.each(ROLES)('produces 650 finite logits as the %s', async (role) => {
      const { metadata } = descriptor(id);
      const key = `${id}:${role}`;
      await backend.ensureSession(key, pathToFileURL(join(modelsRoot, metadata!.artifacts[role])).href, metadata!.checksums[role]);
      const logits = await backend.predict(key, encodeState(positionFor(role)));
      expect(logits.length).toBe(650);
      expect(Array.from(logits).every(Number.isFinite)).toBe(true);
    }, 30000);

    it.each(ROLES)('plays a legal move as the %s', async (role) => {
      const player = createPlayer({ descriptor: descriptor(id), role, backend, baseUrl: modelsBaseUrl });
      const state = positionFor(role);
      const legal = getLegalActionIds(state);
      const { actionId } = await player.chooseAction(state, legal);
      expect(legal).toContain(actionId);
      expect(isLegalMove(state, decodeAction(actionId))).toBe(true);
    }, 30000);
  });

  it('a network and an alpha-beta search play a whole game of legal moves against each other', async () => {
    const players: Record<Player, ComputerPlayer> = {
      goat: createPlayer({ descriptor: networks[0], role: 'goat', backend, baseUrl: modelsBaseUrl }),
      tiger: createPlayer({ descriptor: descriptor('alphabeta-2'), role: 'tiger', backend, baseUrl: modelsBaseUrl }),
    };
    let state = createInitialState();
    let plies = 0;
    while (state.status === 'playing' && plies < 300) {
      const legal = getLegalActionIds(state);
      const { actionId } = await players[state.current].chooseAction(state, legal);
      const move = decodeAction(actionId);
      expect(isLegalMove(state, move)).toBe(true);
      state = applyMove(state, move);
      plies += 1;
    }
    expect(plies).toBeGreaterThan(0);
  }, 120000);
});
