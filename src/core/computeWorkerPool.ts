import type { ComputeWorkerRequest, ComputeWorkerResponse } from './computeWorker';

export type ComputeTaskPayload =
  ComputeWorkerRequest extends infer R
    ? R extends { id: number }
      ? Omit<R, 'id'>
      : never
    : never;

export interface WorkerLike {
  onmessage: ((ev: { data: ComputeWorkerResponse }) => void) | null;
  onerror: ((ev: { message?: string }) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
}

export interface ComputePoolOptions {
  maxWorkers?: number;
  workerFactory?: () => WorkerLike;
}

export interface RunTaskOptions {
  signal?: AbortSignal;
  /** Only pass buffers owned exclusively by the call site; never pass caller-owned ArrayBuffers. */
  transfer?: Transferable[];
}

export function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw makeAbortError(signal);
  }
}

function makeAbortError(signal?: AbortSignal): DOMException {
  const reason = signal?.reason;
  if (reason instanceof DOMException && reason.name === 'AbortError') {
    return reason;
  }
  return new DOMException(
    typeof reason === 'string' && reason.length > 0 ? reason : 'Operation aborted',
    'AbortError',
  );
}

interface QueuedTask {
  id: number;
  payload: ComputeTaskPayload;
  transfer?: Transferable[];
  signal?: AbortSignal;
  onAbort?: () => void;
  resolve: (value: unknown) => void;
  reject: (reason: unknown) => void;
}

interface WorkerSlot {
  worker: WorkerLike;
  busy: boolean;
  currentTask: QueuedTask | null;
}

export function getDefaultWorkerPoolSize(): number {
  const concurrency = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : 0;
  return Math.min(4, concurrency || 2);
}

function createDefaultModuleWorker(): WorkerLike {
  return new Worker(new URL('./computeWorker.ts', import.meta.url), { type: 'module' }) as unknown as WorkerLike;
}

export class ComputeWorkerPool {
  readonly maxWorkers: number;
  private readonly workerFactory: () => WorkerLike;
  private readonly slots: WorkerSlot[] = [];
  private readonly queue: QueuedTask[] = [];
  private nextId = 1;
  private disposed = false;

  constructor(options?: ComputePoolOptions) {
    this.maxWorkers = Math.max(1, options?.maxWorkers ?? getDefaultWorkerPoolSize());
    this.workerFactory = options?.workerFactory ?? createDefaultModuleWorker;
  }

  get activeWorkerCount(): number {
    return this.slots.length;
  }

  get queuedTaskCount(): number {
    return this.queue.length;
  }

  run<TResult>(
    payload: ComputeTaskPayload,
    fallback: () => TResult | Promise<TResult>,
    options?: RunTaskOptions,
  ): Promise<TResult> {
    const signal = options?.signal;
    if (signal?.aborted) {
      return Promise.reject(makeAbortError(signal));
    }

    if (this.disposed || (this.workerFactory === createDefaultModuleWorker && typeof Worker === 'undefined')) {
      return this.runInProcess(fallback, signal);
    }

    return new Promise<TResult>((resolve, reject) => {
      const task: QueuedTask = {
        id: this.nextId++,
        payload,
        transfer: options?.transfer,
        signal,
        resolve: resolve as (v: unknown) => void,
        reject,
      };

      if (signal) {
        const onAbort = () => {
          this.abortTask(task);
        };
        task.onAbort = onAbort;
        signal.addEventListener('abort', onAbort, { once: true });
      }

      this.queue.push(task);
      this.pump();
    });
  }

  dispose(): void {
    this.disposed = true;
    while (this.queue.length > 0) {
      const t = this.queue.shift()!;
      this.cleanupTaskAbort(t);
      t.reject(makeAbortError(t.signal));
    }
    for (const slot of this.slots.splice(0)) {
      if (slot.currentTask) {
        this.cleanupTaskAbort(slot.currentTask);
        slot.currentTask.reject(makeAbortError(slot.currentTask.signal));
        slot.currentTask = null;
      }
      slot.worker.terminate();
    }
  }

  private async runInProcess<TResult>(
    fallback: () => TResult | Promise<TResult>,
    signal?: AbortSignal,
  ): Promise<TResult> {
    if (signal?.aborted) throw makeAbortError(signal);
    const result = await fallback();
    if (signal?.aborted) throw makeAbortError(signal);
    return result;
  }

  private cleanupTaskAbort(task: QueuedTask): void {
    if (task.signal && task.onAbort) {
      task.signal.removeEventListener('abort', task.onAbort);
      task.onAbort = undefined;
    }
  }

  private abortTask(task: QueuedTask): void {
    const qIdx = this.queue.indexOf(task);
    if (qIdx >= 0) {
      this.queue.splice(qIdx, 1);
      this.cleanupTaskAbort(task);
      task.reject(makeAbortError(task.signal));
      return;
    }
    const sIdx = this.slots.findIndex((s) => s.currentTask === task);
    if (sIdx >= 0) {
      const slot = this.slots[sIdx]!;
      slot.currentTask = null;
      slot.busy = false;
      this.slots.splice(sIdx, 1);
      slot.worker.onmessage = null;
      slot.worker.onerror = null;
      slot.worker.terminate();
      this.cleanupTaskAbort(task);
      task.reject(makeAbortError(task.signal));
      this.pump();
    }
  }

  private spawnSlot(): WorkerSlot | null {
    if (this.slots.length >= this.maxWorkers) return null;
    const worker = this.workerFactory();
    const slot: WorkerSlot = { worker, busy: false, currentTask: null };
    worker.onmessage = (ev) => {
      const task = slot.currentTask;
      if (!task || ev.data.id !== task.id) return;
      slot.currentTask = null;
      slot.busy = false;
      this.cleanupTaskAbort(task);
      if (task.signal?.aborted) {
        task.reject(makeAbortError(task.signal));
      } else if (ev.data.ok) {
        task.resolve(ev.data.result);
      } else {
        task.reject(new Error(ev.data.error));
      }
      this.pump();
    };
    worker.onerror = (ev) => {
      const task = slot.currentTask;
      slot.currentTask = null;
      slot.busy = false;
      const idx = this.slots.indexOf(slot);
      if (idx >= 0) this.slots.splice(idx, 1);
      worker.terminate();
      if (task) {
        this.cleanupTaskAbort(task);
        task.reject(new Error(ev.message || 'Compute worker error'));
      }
      this.pump();
    };
    this.slots.push(slot);
    return slot;
  }

  private pump(): void {
    while (this.queue.length > 0) {
      let slot = this.slots.find((s) => !s.busy);
      if (!slot) {
        slot = this.spawnSlot() ?? undefined;
      }
      if (!slot) return;
      const task = this.queue.shift()!;
      if (task.signal?.aborted) {
        this.cleanupTaskAbort(task);
        task.reject(makeAbortError(task.signal));
        continue;
      }
      slot.busy = true;
      slot.currentTask = task;
      const msg = { ...task.payload, id: task.id } as ComputeWorkerRequest;
      try {
        if (task.transfer && task.transfer.length > 0) {
          slot.worker.postMessage(msg, task.transfer);
        } else {
          slot.worker.postMessage(msg);
        }
      } catch (err) {
        slot.currentTask = null;
        slot.busy = false;
        this.cleanupTaskAbort(task);
        task.reject(err);
      }
    }
  }
}

let sharedPool: ComputeWorkerPool | null = null;

export function getComputeWorkerPool(): ComputeWorkerPool {
  if (!sharedPool) {
    sharedPool = new ComputeWorkerPool();
  }
  return sharedPool;
}

export function runComputeTask<TResult>(
  payload: ComputeTaskPayload,
  fallback: () => TResult | Promise<TResult>,
  options?: RunTaskOptions,
): Promise<TResult> {
  return getComputeWorkerPool().run(payload, fallback, options);
}
