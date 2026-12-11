import { MainThreadInferenceBackend } from './mainThreadBackend';
import { WorkerInferenceBackend } from './workerBackend';
import type { InferenceBackend } from './backend';

/**
 * Prefer a Web Worker so model loading and inference keep the UI responsive;
 * fall back to the main thread where workers are unavailable (tests, Node
 * integration runs, exotic browsers).
 */
export function createInferenceBackend(): InferenceBackend {
  const inRealBrowser =
    typeof window !== 'undefined' &&
    typeof Worker !== 'undefined' &&
    typeof navigator !== 'undefined' &&
    !/jsdom|test/i.test(navigator.userAgent);
  if (inRealBrowser) {
    try {
      return new WorkerInferenceBackend();
    } catch {
      // Worker construction failed — fall through to the main thread.
    }
  }
  return new MainThreadInferenceBackend();
}
