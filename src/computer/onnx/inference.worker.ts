/**
 * Web Worker host for ONNX inference. Keeps model loading and execution off
 * the main thread so the UI stays responsive while the computer "thinks".
 * Vite bundles this as a module worker (see WorkerInferenceBackend).
 */
import * as ort from 'onnxruntime-web';
import { INPUT_NAME, OUTPUT_NAME, validateObservation, verifyModelBytes } from './onnxInference';

ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = 1;

interface LoadMessage {
  type: 'load';
  key: string;
  url: string;
  sha256: string;
}

interface PredictMessage {
  type: 'predict';
  key: string;
  requestId: number;
  data: Float32Array;
}

type WorkerMessage = LoadMessage | PredictMessage | { type: 'dispose' };

const post = (message: Record<string, unknown>, transfer?: Transferable[]): void => {
  // The DOM lib types `self` as Window; the worker global has the
  // transfer-list overload.
  (self as unknown as { postMessage(msg: unknown, transfer?: Transferable[]): void }).postMessage(
    message,
    transfer,
  );
};

const sessions = new Map<string, ort.InferenceSession>();

self.onmessage = (event: MessageEvent<WorkerMessage>) => {
  const message = event.data;
  void (async () => {
    try {
      if (message.type === 'load') {
        if (!sessions.has(message.key)) {
          const response = await fetch(message.url);
          if (!response.ok) {
            throw new Error(`Model download failed: HTTP ${response.status} for ${message.url}`);
          }
          const bytes = await response.arrayBuffer();
          const { warning } = await verifyModelBytes(bytes, message.sha256);
          if (warning) console.warn(warning);
          sessions.set(
            message.key,
            await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] }),
          );
        }
        post({ type: 'loaded', key: message.key });
        return;
      }
      if (message.type === 'predict') {
        const session = sessions.get(message.key);
        if (!session) throw new Error(`No inference session for key "${message.key}"`);
        const observation = new Float32Array(message.data);
        validateObservation(observation);
        const tensor = new ort.Tensor('float32', observation, [1, observation.length]);
        const results = await session.run({ [INPUT_NAME]: tensor });
        const output = results[OUTPUT_NAME];
        if (!output) throw new Error(`Model did not produce output "${OUTPUT_NAME}"`);
        const logits = new Float32Array(output.data as ArrayLike<number>);
        post({ type: 'result', requestId: message.requestId, data: logits }, [logits.buffer]);
        return;
      }
      // dispose
      for (const session of sessions.values()) {
        await session.release().catch(() => undefined);
      }
      sessions.clear();
      post({ type: 'disposed' });
    } catch (err) {
      const m = message as { requestId?: number; key?: string };
      post({
        type: 'error',
        requestId: m.requestId ?? null,
        key: m.key ?? null,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  })();
};
