import type { InferenceBackend } from './backend';

interface PendingRequest {
  resolve(value: Float32Array): void;
  reject(reason: Error): void;
}

interface PendingLoad {
  promise: Promise<void>;
  resolve(): void;
  reject(reason: Error): void;
}

/**
 * Drives the inference Web Worker. Sessions live inside the worker; this
 * class only tracks which keys are loaded and correlates predict requests by
 * id, so a late result for a superseded turn is simply dropped.
 */
export class WorkerInferenceBackend implements InferenceBackend {
  private worker: Worker;
  private loaded = new Set<string>();
  private pendingLoads = new Map<string, PendingLoad>();
  private requests = new Map<number, PendingRequest>();
  private nextRequestId = 1;
  private disposed = false;

  constructor() {
    // Vite bundles the .ts worker as a module worker at build/dev time.
    this.worker = new Worker(new URL('./inference.worker.ts', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (event: MessageEvent) => this.handleMessage(event.data);
    this.worker.onerror = (event: ErrorEvent) => {
      const error = new Error(event.message || 'Inference worker crashed');
      for (const pending of this.requests.values()) pending.reject(error);
      this.requests.clear();
      for (const pending of this.pendingLoads.values()) pending.reject(error);
      this.pendingLoads.clear();
    };
  }

  private handleMessage(message: Record<string, unknown>): void {
    switch (message.type) {
      case 'loaded': {
        const key = message.key as string;
        const pending = this.pendingLoads.get(key);
        if (pending) {
          this.pendingLoads.delete(key);
          pending.resolve();
        }
        this.loaded.add(key);
        break;
      }
      case 'result': {
        const requestId = message.requestId as number;
        const pending = this.requests.get(requestId);
        if (pending) {
          this.requests.delete(requestId);
          pending.resolve(new Float32Array(message.data as ArrayLike<number>));
        }
        // Unknown id: the caller already moved on (abort/restart) — drop it.
        break;
      }
      case 'error': {
        const error = new Error((message.message as string) ?? 'Inference worker error');
        if (typeof message.requestId === 'number') {
          const pending = this.requests.get(message.requestId);
          if (pending) {
            this.requests.delete(message.requestId);
            pending.reject(error);
          }
        }
        if (typeof message.key === 'string') {
          const pending = this.pendingLoads.get(message.key);
          if (pending) {
            this.pendingLoads.delete(message.key);
            pending.reject(error);
          }
        }
        break;
      }
      case 'disposed':
        break;
    }
  }

  async ensureSession(key: string, modelUrl: string, expectedSha256: string): Promise<void> {
    if (this.disposed) throw new Error('Inference backend has been disposed');
    if (this.loaded.has(key)) return;
    const existing = this.pendingLoads.get(key);
    if (existing) return existing.promise;
    let resolve!: () => void;
    let reject!: (reason: Error) => void;
    const promise = new Promise<void>((res, rej) => {
      resolve = res;
      reject = rej;
    });
    this.pendingLoads.set(key, { promise, resolve, reject });
    this.worker.postMessage({ type: 'load', key, url: modelUrl, sha256: expectedSha256 });
    return promise;
  }

  async predict(key: string, observation: Float32Array): Promise<Float32Array> {
    if (this.disposed) throw new Error('Inference backend has been disposed');
    if (!this.loaded.has(key) && !this.pendingLoads.has(key)) {
      throw new Error(`No inference session for key "${key}"`);
    }
    const requestId = this.nextRequestId++;
    const data = new Float32Array(observation);
    const promise = new Promise<Float32Array>((resolve, reject) => {
      this.requests.set(requestId, { resolve, reject });
    });
    this.worker.postMessage({ type: 'predict', key, requestId, data }, [data.buffer]);
    return promise;
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    this.worker.postMessage({ type: 'dispose' });
    this.worker.terminate();
    for (const pending of this.requests.values()) {
      pending.reject(new Error('Inference backend disposed'));
    }
    this.requests.clear();
    for (const pending of this.pendingLoads.values()) {
      pending.reject(new Error('Inference backend disposed'));
    }
    this.pendingLoads.clear();
  }
}
