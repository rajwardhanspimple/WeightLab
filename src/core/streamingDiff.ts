import type { TensorIO } from './storage/tensorIO';
import { DiffTensorSummary, getMatrixDims, TensorRecord, UnifiedModel } from './types';
import {
  accumulatePairwiseDiffChunk,
  createPairwiseDiffAccumulator,
  finalizePairwiseDiff,
  MergeMethod,
  mergeTensorArrays,
  PairwiseDiffStats,
} from './weightMath';

export const DEFAULT_DIFF_CHUNK_ELEMENTS = 262_144;

export interface MatchedTensorPair {
  tensorA: TensorRecord;
  tensorB: TensorRecord;
}

export interface StreamingDiffProgress {
  completed: number;
  total: number;
  currentTensorName: string | null;
  summaries: DiffTensorSummary[];
}

export interface ComputeTensorDiffStreamingOptions {
  chunkElements?: number;
  signal?: AbortSignal;
  yieldToMain?: () => Promise<void>;
}

export interface ComputeModelDiffSummaryAsyncOptions {
  chunkElements?: number;
  signal?: AbortSignal;
  yieldIntervalMs?: number;
  emitIntervalMs?: number;
  onProgress?: (progress: StreamingDiffProgress) => void;
  yieldToMain?: () => Promise<void>;
}

export interface DiffHeatmapSample {
  width: number;
  height: number;
  deltas: Float32Array;
  maxAbsDiff: number;
}

export interface SamplePairwiseDiffHeatmapOptions {
  maxDim?: number;
  maxAbsHint?: number;
  signal?: AbortSignal;
  yieldToMain?: () => Promise<void>;
}

export interface ModelMergeProgress {
  active: boolean;
  completed: number;
  total: number;
  mergedCount: number;
  currentTensorName: string | null;
  cancelled: boolean;
}

export interface RunAsyncModelMergeInput {
  tensorNames: string[];
  modelATensorMap: Map<string, TensorRecord>;
  modelBTensorMap: Map<string, TensorRecord>;
  method: MergeMethod;
  alpha: number;
  resolveTensorA: (
    recA: TensorRecord,
  ) => Promise<{ floats: Float32Array; rawBytes?: Uint8Array } | null>;
  resolveTensorB: (recB: TensorRecord) => Promise<Float32Array | null>;
  commitMerged: (
    recA: TensorRecord,
    merged: Float32Array,
    maxAbsDelta: number,
    beforeFloat: Float32Array,
    beforeRaw?: Uint8Array,
  ) => Promise<boolean>;
  signal?: AbortSignal;
  onProgress?: (progress: ModelMergeProgress) => void;
  yieldToMain?: () => Promise<void>;
}

export interface RunAsyncModelMergeResult {
  mergedCount: number;
  attemptedCount: number;
  cancelled: boolean;
}

export function createAbortError(message = 'Aborted'): Error {
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

export function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
}

export function yieldToEventLoop(): Promise<void> {
  return new Promise((r) => setTimeout(r, 0));
}

const nowMs = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

function checkAbort(signal?: AbortSignal): void {
  if (signal?.aborted) throw createAbortError();
}

export function getMatchedDiffTensors(
  modelA: UnifiedModel,
  modelB: UnifiedModel,
  mapB?: Map<string, TensorRecord>,
): MatchedTensorPair[] {
  const indexB = mapB ?? new Map(modelB.tensors.map((t) => [t.name, t]));
  const pairs: MatchedTensorPair[] = [];
  for (const ta of modelA.tensors) {
    const tb = indexB.get(ta.name);
    if (tb && ta.logicalShape.join('x') === tb.logicalShape.join('x')) {
      pairs.push({ tensorA: ta, tensorB: tb });
    }
  }
  return pairs;
}

export async function computeTensorDiffStreaming(
  ioA: TensorIO,
  ioB: TensorIO,
  tensorName: string,
  options?: ComputeTensorDiffStreamingOptions,
): Promise<PairwiseDiffStats> {
  const signal = options?.signal;
  checkAbort(signal);
  const total = Math.min(ioA.tensor(tensorName).elementCount, ioB.tensor(tensorName).elementCount);
  const step = Math.max(256, Math.floor(options?.chunkElements ?? DEFAULT_DIFF_CHUNK_ELEMENTS));
  const yieldFn = options?.yieldToMain ?? yieldToEventLoop;

  const acc = createPairwiseDiffAccumulator();
  for (let off = 0; off < total; off += step) {
    checkAbort(signal);
    const count = Math.min(step, total - off);
    const [a, b] = await Promise.all([
      ioA.readFloatsRange(tensorName, off, count),
      ioB.readFloatsRange(tensorName, off, count),
    ]);
    checkAbort(signal);
    accumulatePairwiseDiffChunk(acc, a, b);
    if (off + count < total) await yieldFn();
  }
  return finalizePairwiseDiff(acc);
}

export async function computeModelDiffSummaryAsync(
  ioA: TensorIO,
  ioB: TensorIO,
  options?: ComputeModelDiffSummaryAsyncOptions,
): Promise<DiffTensorSummary[]> {
  const signal = options?.signal;
  checkAbort(signal);
  const pairs = getMatchedDiffTensors(ioA.model, ioB.model, ioB.getTensorMap());
  const total = pairs.length;
  const summaries: DiffTensorSummary[] = [];
  const yieldMs = options?.yieldIntervalMs ?? 8;
  const emitMs = options?.emitIntervalMs ?? 40;
  const yieldFn = options?.yieldToMain ?? yieldToEventLoop;
  const onProgress = options?.onProgress;

  onProgress?.({ completed: 0, total, currentTensorName: pairs[0]?.tensorA.name ?? null, summaries: [] });
  let lastYield = nowMs();
  let lastEmit = lastYield;

  for (let i = 0; i < total; i++) {
    checkAbort(signal);
    const { tensorA: ta, tensorB: tb } = pairs[i];
    const stats = await computeTensorDiffStreaming(ioA, ioB, ta.name, {
      chunkElements: options?.chunkElements,
      signal,
      yieldToMain: yieldFn,
    });
    checkAbort(signal);
    summaries.push({
      name: ta.name,
      shape: ta.logicalShape,
      dtypeA: ioA.getEffectiveDtype(ta.name),
      dtypeB: ioB.getEffectiveDtype(tb.name),
      ...stats,
      layerIndex: ta.layerIndex,
      role: ta.role,
    });

    const completed = i + 1;
    const t = nowMs();
    if (onProgress && (completed === total || t - lastEmit >= emitMs)) {
      onProgress({
        completed,
        total,
        currentTensorName: completed < total ? pairs[completed].tensorA.name : null,
        summaries: summaries.slice(),
      });
      lastEmit = t;
    }
    if (completed < total && t - lastYield >= yieldMs) {
      await yieldFn();
      lastYield = nowMs();
    }
  }
  checkAbort(signal);
  return summaries;
}

export async function samplePairwiseDiffHeatmap(
  ioA: TensorIO,
  ioB: TensorIO,
  tensorName: string,
  shape: number[],
  options?: SamplePairwiseDiffHeatmapOptions,
): Promise<DiffHeatmapSample> {
  const signal = options?.signal;
  checkAbort(signal);
  const { rows, cols } = getMatrixDims(shape);
  const maxDim = Math.max(1, Math.floor(options?.maxDim ?? 256));
  const width = Math.max(1, Math.min(cols, maxDim));
  const height = Math.max(1, Math.min(rows, maxDim));
  const deltas = new Float32Array(width * height);
  const yieldFn = options?.yieldToMain ?? yieldToEventLoop;

  let sampledMaxAbs = 0;
  let lastYield = nowMs();

  for (let y = 0; y < height; y++) {
    checkAbort(signal);
    const r = Math.min(rows - 1, Math.floor((y / height) * rows));
    const rowOff = y * width;

    if (cols <= DEFAULT_DIFF_CHUNK_ELEMENTS) {
      const [rowA, rowB] = await Promise.all([
        ioA.readRowSlice(tensorName, r, 0, cols),
        ioB.readRowSlice(tensorName, r, 0, cols),
      ]);
      checkAbort(signal);
      for (let x = 0; x < width; x++) {
        const c = Math.min(cols - 1, Math.floor((x / width) * cols));
        const d =
          (c < rowB.length && Number.isFinite(rowB[c]) ? rowB[c] : 0) -
          (c < rowA.length && Number.isFinite(rowA[c]) ? rowA[c] : 0);
        deltas[rowOff + x] = d;
        const ad = Math.abs(d);
        if (ad > sampledMaxAbs) sampledMaxAbs = ad;
      }
    } else {
      const baseFlat = r * cols;
      for (let x = 0; x < width; x++) {
        checkAbort(signal);
        const flatIdx = baseFlat + Math.min(cols - 1, Math.floor((x / width) * cols));
        const [a, b] = await Promise.all([
          ioA.readFloatsRange(tensorName, flatIdx, 1),
          ioB.readFloatsRange(tensorName, flatIdx, 1),
        ]);
        const d =
          (b.length > 0 && Number.isFinite(b[0]) ? b[0] : 0) -
          (a.length > 0 && Number.isFinite(a[0]) ? a[0] : 0);
        deltas[rowOff + x] = d;
        const ad = Math.abs(d);
        if (ad > sampledMaxAbs) sampledMaxAbs = ad;
      }
    }

    const t = nowMs();
    if (y + 1 < height && t - lastYield >= 8) {
      await yieldFn();
      lastYield = nowMs();
    }
  }

  return { width, height, deltas, maxAbsDiff: Math.max(1e-6, options?.maxAbsHint ?? 0, sampledMaxAbs) };
}

export async function runAsyncModelMerge(input: RunAsyncModelMergeInput): Promise<RunAsyncModelMergeResult> {
  const {
    tensorNames,
    modelATensorMap,
    modelBTensorMap,
    method,
    alpha,
    resolveTensorA,
    resolveTensorB,
    commitMerged,
    signal,
    onProgress,
  } = input;
  const yieldFn = input.yieldToMain ?? yieldToEventLoop;
  const total = tensorNames.length;
  let mergedCount = 0;
  let attemptedCount = 0;

  const finish = (completed: number, cancelled: boolean): RunAsyncModelMergeResult => {
    onProgress?.({ active: false, completed, total, mergedCount, currentTensorName: null, cancelled });
    return { mergedCount, attemptedCount, cancelled };
  };

  onProgress?.({ active: true, completed: 0, total, mergedCount: 0, currentTensorName: tensorNames[0] ?? null, cancelled: false });

  for (let i = 0; i < total; i++) {
    if (signal?.aborted) return finish(i, true);
    const name = tensorNames[i];
    const recA = modelATensorMap.get(name);
    const recB = modelBTensorMap.get(name);
    if (!recA || !recB || recA.logicalShape.join('x') !== recB.logicalShape.join('x')) continue;

    attemptedCount++;
    const resolvedA = await resolveTensorA(recA);
    if (signal?.aborted) return finish(i, true);
    const b = await resolveTensorB(recB);
    if (signal?.aborted) return finish(i, true);

    if (resolvedA && b && resolvedA.floats.length > 0 && b.length > 0) {
      const a = resolvedA.floats;
      const merged = mergeTensorArrays(a, b, method, alpha);
      let maxD = 0;
      for (let j = 0; j < merged.length; j++) {
        const d = Math.abs(merged[j] - a[j]);
        if (d > maxD) maxD = d;
      }
      if (signal?.aborted) return finish(i, true);
      if (await commitMerged(recA, merged, maxD, a, resolvedA.rawBytes)) mergedCount++;
    }

    onProgress?.({
      active: i + 1 < total,
      completed: i + 1,
      total,
      mergedCount,
      currentTensorName: i + 1 < total ? tensorNames[i + 1] : null,
      cancelled: false,
    });
    if (i + 1 < total) await yieldFn();
  }

  return finish(total, false);
}
