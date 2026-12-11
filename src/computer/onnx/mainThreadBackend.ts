import type { InferenceBackend } from './backend';
import { INPUT_NAME, OUTPUT_NAME, validateObservation, verifyModelBytes } from './onnxInference';

type OrtModule = typeof import('onnxruntime-web');

/** Minimal fetch surface the backend needs (injectable for Node tests). */
export type ModelFetch = (
  url: string,
) => Promise<{ ok: boolean; status: number; arrayBuffer(): Promise<ArrayBuffer> }>;

/**
 * Runs ONNX inference on the main thread. Used when a Web Worker is not
 * available (tests, Node integration runs) as a fallback. The onnxruntime-web
 * module is imported lazily so it stays out of the initial bundle.
 */
export class MainThreadInferenceBackend implements InferenceBackend {
  private ort: OrtModule | null = null;
  private readonly wasmPaths: string;
  private readonly fetchImpl: ModelFetch;
  private sessions = new Map<string, Awaited<ReturnType<OrtModule['InferenceSession']['create']>>>();
  private loading = new Map<string, Promise<void>>();

  /**
   * @param wasmPaths Where onnxruntime-web loads its .wasm files from.
   *   Browsers: '/ort/' (copied by the build). Node integration runs: the
   *   package's dist directory.
   * @param fetchImpl Model downloader. Defaults to global fetch; Node
   *   integration tests inject a file-backed implementation (Node's fetch
   *   does not support file:// URLs).
   */
  constructor(
    wasmPaths = '/ort/',
    fetchImpl: ModelFetch = (url) => fetch(url).then((r) => r as never),
  ) {
    this.wasmPaths = wasmPaths;
    this.fetchImpl = fetchImpl;
  }

  private async runtime(): Promise<OrtModule> {
    if (!this.ort) {
      const ort = await import('onnxruntime-web');
      // Single-threaded WASM: no COOP/COEP cross-origin isolation needed.
      ort.env.wasm.wasmPaths = this.wasmPaths;
      ort.env.wasm.numThreads = 1;
      this.ort = ort;
    }
    return this.ort;
  }

  async ensureSession(key: string, modelUrl: string, expectedSha256: string): Promise<void> {
    if (this.sessions.has(key)) return;
    const pending = this.loading.get(key);
    if (pending) return pending;
    const load = this.doLoad(key, modelUrl, expectedSha256).finally(() => {
      this.loading.delete(key);
    });
    this.loading.set(key, load);
    return load;
  }

  private async doLoad(key: string, modelUrl: string, expectedSha256: string): Promise<void> {
    const ort = await this.runtime();
    const response = await this.fetchImpl(modelUrl);
    if (!response.ok) throw new Error(`Model download failed: HTTP ${response.status} for ${modelUrl}`);
    const bytes = await response.arrayBuffer();
    const { warning } = await verifyModelBytes(bytes, expectedSha256);
    if (warning) console.warn(warning);
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    this.sessions.set(key, session);
  }

  async predict(key: string, observation: Float32Array): Promise<Float32Array> {
    const session = this.sessions.get(key);
    if (!session) throw new Error(`No inference session for key "${key}"`);
    validateObservation(observation);
    const ort = await this.runtime();
    const tensor = new ort.Tensor('float32', observation, [1, observation.length]);
    const results = await session.run({ [INPUT_NAME]: tensor });
    const output = results[OUTPUT_NAME];
    if (!output) throw new Error(`Model did not produce output "${OUTPUT_NAME}"`);
    return new Float32Array(output.data as ArrayLike<number>);
  }

  async dispose(): Promise<void> {
    for (const session of this.sessions.values()) {
      await session.release().catch(() => undefined);
    }
    this.sessions.clear();
  }
}
