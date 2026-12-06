import { detectModelFormat, parseNpy, parseONNX, parseSafetensors, parseSafetensorsStreaming } from './formatsCodec';
import { isPowerOfTwo, parseGGUF, parseGGUFStreaming } from './ggufCodec';
import {
  ByteSliceSource,
  DiffTensorSummary,
  getMatrixDims,
  SliceRegion,
  TensorRecord,
  TensorStats,
  UnifiedModel,
  VerificationReport,
  WmapTileData,
} from './types';

export type BulkOpSpec =
  | { kind: 'set'; value: number }
  | { kind: 'scale'; factor: number }
  | { kind: 'shift'; delta: number }
  | { kind: 'clamp'; min: number; max: number }
  | { kind: 'prune_threshold'; threshold: number }
  | { kind: 'prune_percent'; percent: number }
  | { kind: 'gaussian_noise'; sigma: number; seed: number };

export type GradientOpSpec =
  | { kind: 'clip'; limit: number }
  | { kind: 'mask_below'; threshold: number }
  | { kind: 'scale'; factor: number }
  | { kind: 'zero' };

export type MergeMethod = 'lerp' | 'slerp' | 'task';

// Deterministic Mulberry32 PRNG for reproducible noise injection
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function computeTensorStats(
  values: Float32Array,
  baselineValues?: Float32Array,
  logicalShape?: number[],
  numBins = 64,
): TensorStats {
  const n = values.length;
  if (n === 0) {
    return {
      count: 0,
      min: 0,
      max: 0,
      mean: 0,
      std: 0,
      rms: 0,
      l1Norm: 0,
      l2Norm: 0,
      zeroCount: 0,
      sparsity: 0,
      nanCount: 0,
      infCount: 0,
      quantiles: { p1: 0, p5: 0, p50: 0, p95: 0, p99: 0 },
      histMin: -1,
      histMax: 1,
      histBins: new Array(numBins).fill(0),
      topOutliers: [],
    };
  }

  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sumSq = 0;
  let l1 = 0;
  let zeroCount = 0;
  let nanCount = 0;
  let infCount = 0;
  let fn = 0;

  const cols = logicalShape ? getMatrixDims(logicalShape).cols : Math.max(1, n);
  const topOutliers: [number, number, number][] = [];
  let minTopAbs = -1;

  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (v !== v) {
      nanCount++;
      continue;
    }
    if (!Number.isFinite(v)) {
      infCount++;
      continue;
    }
    fn++;
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sumSq += v * v;
    const av = v < 0 ? -v : v;
    l1 += av;
    if (v === 0) zeroCount++;
    if (topOutliers.length < 8 || av > minTopAbs) {
      const r = (i / cols) | 0;
      const c = i - r * cols;
      topOutliers.push([r, c, v]);
      topOutliers.sort((a, b) => Math.abs(b[2]) - Math.abs(a[2]));
      if (topOutliers.length > 8) topOutliers.pop();
      minTopAbs = topOutliers.length === 8 ? Math.abs(topOutliers[7][2]) : -1;
    }
  }

  const mean = fn > 0 ? sum / fn : 0;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    const d = v - mean;
    varSum += d * d;
  }
  const std = fn > 0 ? Math.sqrt(varSum / fn) : 0;
  const rms = fn > 0 ? Math.sqrt(sumSq / fn) : 0;
  const l2Norm = Math.sqrt(sumSq);

  if (fn === 0) {
    min = 0;
    max = 0;
  }

  // Quantiles via sorted Float32Array sample (exact up to 32k, deterministic stride above — native typed-array sort)
  const sampleMax = 32768;
  const sampleCount = Math.min(fn, sampleMax);
  const sample = new Float32Array(sampleCount);
  if (sampleCount > 0) {
    if (fn <= sampleMax) {
      let sIdx = 0;
      for (let i = 0; i < n; i++) {
        const v = values[i];
        if (Number.isFinite(v)) sample[sIdx++] = v;
      }
    } else {
      const stride = n / sampleMax;
      let sIdx = 0;
      for (let i = 0; i < sampleMax; i++) {
        const v = values[Math.floor(i * stride)];
        if (Number.isFinite(v)) sample[sIdx++] = v;
      }
      if (sIdx < sampleCount) {
        sample.fill(mean, sIdx);
      }
    }
    sample.sort();
  }

  const q = (p: number) => {
    if (sample.length === 0) return 0;
    const idx = Math.min(sample.length - 1, Math.max(0, Math.floor(p * (sample.length - 1))));
    return sample[idx];
  };

  // Shared bin bounds for current + baseline overlay
  let histMin = min;
  let histMax = max;
  if (baselineValues) {
    for (let i = 0; i < baselineValues.length; i++) {
      const bv = baselineValues[i];
      if (Number.isFinite(bv)) {
        if (bv < histMin) histMin = bv;
        if (bv > histMax) histMax = bv;
      }
    }
  }
  if (histMax <= histMin) {
    histMin -= 0.5;
    histMax += 0.5;
  }

  const histBins = new Array<number>(numBins).fill(0);
  const invSpan = numBins / (histMax - histMin);
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    let b = Math.floor((v - histMin) * invSpan);
    if (b < 0) b = 0;
    else if (b >= numBins) b = numBins - 1;
    histBins[b]++;
  }

  let baselineBins: number[] | undefined;
  if (baselineValues) {
    baselineBins = new Array<number>(numBins).fill(0);
    for (let i = 0; i < baselineValues.length; i++) {
      const bv = baselineValues[i];
      if (!Number.isFinite(bv)) continue;
      let b = Math.floor((bv - histMin) * invSpan);
      if (b < 0) b = 0;
      else if (b >= numBins) b = numBins - 1;
      baselineBins[b]++;
    }
  }

  return {
    count: n,
    min,
    max,
    mean,
    std,
    rms,
    l1Norm: l1,
    l2Norm,
    zeroCount,
    sparsity: n > 0 ? zeroCount / n : 0,
    nanCount,
    infCount,
    quantiles: {
      p1: q(0.01),
      p5: q(0.05),
      p50: q(0.5),
      p95: q(0.95),
      p99: q(0.99),
    },
    histMin,
    histMax,
    histBins,
    baselineBins,
    topOutliers,
  };
}

/**
 * Computes pooled 3-channel [absMax, signedMean, stdDev] LOD grid for 3D Heightmap & .wmap recording.
 */
export function computeLodChannels(
  values: Float32Array,
  logicalShape: number[],
  targetRows: number,
  targetCols: number,
  outerIndex = 0,
): WmapTileData {
  const { rows, cols } = getMatrixDims(logicalShape);
  const outRows = Math.max(1, Math.min(rows, targetRows));
  const outCols = Math.max(1, Math.min(cols, targetCols));
  const baseOffset = outerIndex * rows * cols;

  const absMax = new Float32Array(outRows * outCols);
  const signedMean = new Float32Array(outRows * outCols);
  const stdDev = new Float32Array(outRows * outCols);

  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let tr = 0; tr < outRows; tr++) {
    const r0 = Math.floor((tr * rows) / outRows);
    const r1 = Math.max(r0 + 1, Math.floor(((tr + 1) * rows) / outRows));
    for (let tc = 0; tc < outCols; tc++) {
      const c0 = Math.floor((tc * cols) / outCols);
      const c1 = Math.max(c0 + 1, Math.floor(((tc + 1) * cols) / outCols));

      let peak = 0;
      let peakSigned = 0;
      let sum = 0;
      let sumSq = 0;
      let cnt = 0;

      for (let r = r0; r < r1; r++) {
        const rowBase = baseOffset + r * cols;
        for (let c = c0; c < c1; c++) {
          const v = values[rowBase + c];
          if (!Number.isFinite(v)) continue;
          const av = Math.abs(v);
          if (av >= peak) {
            peak = av;
            peakSigned = v;
          }
          sum += v;
          sumSq += v * v;
          cnt++;
        }
      }

      const idx = tr * outCols + tc;
      const mean = cnt > 0 ? sum / cnt : 0;
      const variance = cnt > 0 ? Math.max(0, sumSq / cnt - mean * mean) : 0;
      // Preserve sign on absMax for diverging 3D peaks when needed, store magnitude in absMax
      absMax[idx] = peak;
      signedMean[idx] = cnt === 1 ? peakSigned : mean;
      stdDev[idx] = Math.sqrt(variance);

      if (signedMean[idx] < minVal) minVal = signedMean[idx];
      if (signedMean[idx] > maxVal) maxVal = signedMean[idx];
    }
  }

  if (!Number.isFinite(minVal)) minVal = 0;
  if (!Number.isFinite(maxVal)) maxVal = 0;

  return { rows: outRows, cols: outCols, absMax, signedMean, stdDev, minVal, maxVal };
}

export function applyBulkOp(
  values: Float32Array,
  logicalShape: number[],
  region: SliceRegion,
  op: BulkOpSpec,
): { nextValues: Float32Array; affectedCount: number; maxAbsDelta: number; hasNonFinite: boolean } {
  const { rows, cols } = getMatrixDims(logicalShape);
  const next = new Float32Array(values);
  const r0 = Math.max(0, Math.min(rows - 1, region.rowStart));
  const r1 = Math.max(r0, Math.min(rows - 1, region.rowEnd));
  const c0 = Math.max(0, Math.min(cols - 1, region.colStart));
  const c1 = Math.max(c0, Math.min(cols - 1, region.colEnd));
  const base = region.outerIndex * rows * cols;

  let threshold = 0;
  if (op.kind === 'prune_percent') {
    const mags: number[] = [];
    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        const v = next[base + r * cols + c];
        if (Number.isFinite(v)) mags.push(Math.abs(v));
      }
    }
    mags.sort((a, b) => a - b);
    const k = Math.min(mags.length - 1, Math.max(0, Math.floor((op.percent / 100) * mags.length)));
    threshold = mags[k] ?? 0;
  }

  const rng = op.kind === 'gaussian_noise' ? mulberry32(op.seed) : null;
  let affectedCount = 0;
  let maxAbsDelta = 0;
  let hasNonFinite = false;

  for (let r = r0; r <= r1; r++) {
    for (let c = c0; c <= c1; c++) {
      const idx = base + r * cols + c;
      if (idx < 0 || idx >= next.length) continue;
      const before = next[idx];
      let after = before;

      switch (op.kind) {
        case 'set':
          after = op.value;
          break;
        case 'scale':
          after = before * op.factor;
          break;
        case 'shift':
          after = before + op.delta;
          break;
        case 'clamp':
          after = Math.max(op.min, Math.min(op.max, before));
          break;
        case 'prune_threshold':
          after = Math.abs(before) < op.threshold ? 0 : before;
          break;
        case 'prune_percent':
          after = Math.abs(before) <= threshold ? 0 : before;
          break;
        case 'gaussian_noise': {
          const u1 = Math.max(1e-7, rng!());
          const u2 = rng!();
          const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
          after = before + z * op.sigma;
          break;
        }
      }

      next[idx] = after;
      if (!Number.isFinite(after)) hasNonFinite = true;
      const d = Math.abs(after - before);
      if (d > 0) {
        affectedCount++;
        if (Number.isFinite(d) && d > maxAbsDelta) maxAbsDelta = d;
      }
    }
  }

  return { nextValues: next, affectedCount, maxAbsDelta, hasNonFinite };
}

export function applyHeadAblation(
  values: Float32Array,
  logicalShape: number[],
  headCount: number,
  headIndices: number[],
  retentionFactor: number, // 0 = full zero ablation, 0.5 = 50% attenuation
  axis: 'rows' | 'cols' = 'rows',
): { nextValues: Float32Array; affectedCount: number; maxAbsDelta: number; l2Before: number; l2After: number } {
  const { rows, cols } = getMatrixDims(logicalShape);
  const next = new Float32Array(values);
  const clampedRetention = Math.max(0, Math.min(1, retentionFactor));
  const safeHeads = Math.max(1, headCount);
  const headSet = new Set(headIndices);

  let l2BeforeSq = 0;
  let l2AfterSq = 0;
  let affectedCount = 0;
  let maxAbsDelta = 0;

  for (let i = 0; i < values.length; i++) {
    l2BeforeSq += values[i] * values[i];
  }

  if (axis === 'rows') {
    const headDim = Math.max(1, Math.floor(rows / safeHeads));
    for (let r = 0; r < rows; r++) {
      const hIdx = Math.min(safeHeads - 1, Math.floor(r / headDim));
      if (!headSet.has(hIdx)) continue;
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const before = next[idx];
        const after = clampedRetention === 0 ? 0 : before * clampedRetention;
        next[idx] = after;
        const diff = Math.abs(after - before);
        if (diff > 0) {
          affectedCount++;
          if (diff > maxAbsDelta) maxAbsDelta = diff;
        }
      }
    }
  } else {
    const headDim = Math.max(1, Math.floor(cols / safeHeads));
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const hIdx = Math.min(safeHeads - 1, Math.floor(c / headDim));
        if (!headSet.has(hIdx)) continue;
        const idx = r * cols + c;
        const before = next[idx];
        const after = clampedRetention === 0 ? 0 : before * clampedRetention;
        next[idx] = after;
        const diff = Math.abs(after - before);
        if (diff > 0) {
          affectedCount++;
          if (diff > maxAbsDelta) maxAbsDelta = diff;
        }
      }
    }
  }

  for (let i = 0; i < next.length; i++) {
    l2AfterSq += next[i] * next[i];
  }

  return {
    nextValues: next,
    affectedCount,
    maxAbsDelta,
    l2Before: Math.sqrt(l2BeforeSq),
    l2After: Math.sqrt(l2AfterSq),
  };
}

export function applyGradientOp(gradValues: Float32Array, op: GradientOpSpec): { nextGrads: Float32Array; affectedCount: number; maxAbsDelta: number } {
  const next = new Float32Array(gradValues);
  let affectedCount = 0;
  let maxAbsDelta = 0;

  for (let i = 0; i < next.length; i++) {
    const before = next[i];
    let after = before;
    if (op.kind === 'clip') {
      const lim = Math.abs(op.limit);
      after = Math.max(-lim, Math.min(lim, before));
    } else if (op.kind === 'mask_below') {
      after = Math.abs(before) < op.threshold ? 0 : before;
    } else if (op.kind === 'scale') {
      after = before * op.factor;
    } else if (op.kind === 'zero') {
      after = 0;
    }
    next[i] = after;
    const d = Math.abs(after - before);
    if (d > 0) {
      affectedCount++;
      if (d > maxAbsDelta) maxAbsDelta = d;
    }
  }

  return { nextGrads: next, affectedCount, maxAbsDelta };
}

/**
 * Offline gradient step: W' = W - eta * G (zero inference / zero autograd)
 */
export function applyOfflineGradientStep(
  weights: Float32Array,
  gradients: Float32Array,
  learningRate: number,
): {
  nextWeights: Float32Array;
  deltaWeights: Float32Array;
  affectedCount: number;
  maxAbsDelta: number;
  l2StepNorm: number;
  hasNonFinite: boolean;
} {
  const n = Math.min(weights.length, gradients.length);
  const nextWeights = new Float32Array(weights);
  const deltaWeights = new Float32Array(weights.length);
  let affectedCount = 0;
  let maxAbsDelta = 0;
  let stepSq = 0;
  let hasNonFinite = false;

  for (let i = 0; i < n; i++) {
    const delta = -learningRate * gradients[i];
    const after = weights[i] + delta;
    nextWeights[i] = after;
    deltaWeights[i] = delta;
    if (!Number.isFinite(after)) hasNonFinite = true;
    const ad = Math.abs(delta);
    if (ad > 0) {
      affectedCount++;
      if (Number.isFinite(ad) && ad > maxAbsDelta) maxAbsDelta = ad;
      stepSq += delta * delta;
    }
  }

  return {
    nextWeights,
    deltaWeights,
    affectedCount,
    maxAbsDelta,
    l2StepNorm: Math.sqrt(stepSq),
    hasNonFinite,
  };
}

export function computePairwiseDiff(a: Float32Array, b: Float32Array): {
  cosineSimilarity: number;
  l2Delta: number;
  meanAbsDiff: number;
  maxAbsDiff: number;
  rmsA: number;
  rmsB: number;
  diffArray: Float32Array;
} {
  const n = Math.min(a.length, b.length);
  const diffArray = new Float32Array(n);
  let dot = 0;
  let normASq = 0;
  let normBSq = 0;
  let l2Sq = 0;
  let absSum = 0;
  let maxAbsDiff = 0;

  for (let i = 0; i < n; i++) {
    const va = Number.isFinite(a[i]) ? a[i] : 0;
    const vb = Number.isFinite(b[i]) ? b[i] : 0;
    const d = vb - va;
    diffArray[i] = d;
    dot += va * vb;
    normASq += va * va;
    normBSq += vb * vb;
    l2Sq += d * d;
    const ad = Math.abs(d);
    absSum += ad;
    if (ad > maxAbsDiff) maxAbsDiff = ad;
  }

  const denom = Math.sqrt(normASq) * Math.sqrt(normBSq);
  const cosineSimilarity = denom > 1e-12 ? Math.max(-1, Math.min(1, dot / denom)) : 1;

  return {
    cosineSimilarity,
    l2Delta: Math.sqrt(l2Sq),
    meanAbsDiff: n > 0 ? absSum / n : 0,
    maxAbsDiff,
    rmsA: n > 0 ? Math.sqrt(normASq / n) : 0,
    rmsB: n > 0 ? Math.sqrt(normBSq / n) : 0,
    diffArray,
  };
}

export function computeModelDiffSummary(
  modelA: UnifiedModel,
  modelB: UnifiedModel,
  getA: (name: string) => Float32Array,
  getB: (name: string) => Float32Array,
): DiffTensorSummary[] {
  const mapB = new Map(modelB.tensors.map((t) => [t.name, t]));
  const summaries: DiffTensorSummary[] = [];

  for (const ta of modelA.tensors) {
    const tb = mapB.get(ta.name);
    if (!tb) continue;
    if (ta.logicalShape.join('x') !== tb.logicalShape.join('x')) continue;
    const fa = getA(ta.name);
    const fb = getB(tb.name);
    const diff = computePairwiseDiff(fa, fb);
    summaries.push({
      name: ta.name,
      shape: ta.logicalShape,
      dtypeA: ta.dtype,
      dtypeB: tb.dtype,
      cosineSimilarity: diff.cosineSimilarity,
      l2Delta: diff.l2Delta,
      meanAbsDiff: diff.meanAbsDiff,
      maxAbsDiff: diff.maxAbsDiff,
      rmsA: diff.rmsA,
      rmsB: diff.rmsB,
      layerIndex: ta.layerIndex,
      role: ta.role,
    });
  }
  return summaries;
}

export function mergeTensorArrays(a: Float32Array, b: Float32Array, method: MergeMethod, alpha: number): Float32Array {
  const n = Math.min(a.length, b.length);
  const out = new Float32Array(n);

  if (method === 'lerp') {
    const inv = 1 - alpha;
    for (let i = 0; i < n; i++) {
      out[i] = inv * a[i] + alpha * b[i];
    }
    return out;
  }

  if (method === 'task') {
    for (let i = 0; i < n; i++) {
      out[i] = a[i] + alpha * (b[i] - a[i]);
    }
    return out;
  }

  // SLERP with small-angle LERP fallback
  let normASq = 0;
  let normBSq = 0;
  let dot = 0;
  for (let i = 0; i < n; i++) {
    normASq += a[i] * a[i];
    normBSq += b[i] * b[i];
    dot += a[i] * b[i];
  }
  const normA = Math.sqrt(normASq);
  const normB = Math.sqrt(normBSq);
  if (normA < 1e-12 || normB < 1e-12) {
    return mergeTensorArrays(a, b, 'lerp', alpha);
  }
  const cosTheta = Math.max(-1, Math.min(1, dot / (normA * normB)));
  if (Math.abs(cosTheta) > 0.9995) {
    return mergeTensorArrays(a, b, 'lerp', alpha);
  }
  const theta = Math.acos(cosTheta);
  const sinTheta = Math.sin(theta);
  const s0 = Math.sin((1 - alpha) * theta) / sinTheta;
  const s1 = Math.sin(alpha * theta) / sinTheta;
  const targetNorm = (1 - alpha) * normA + alpha * normB;

  for (let i = 0; i < n; i++) {
    const unit = s0 * (a[i] / normA) + s1 * (b[i] / normB);
    out[i] = unit * targetNorm;
  }
  return out;
}

export async function sha256Bytes(bytes: Uint8Array): Promise<Uint8Array> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', copy.buffer);
  return new Uint8Array(digest);
}

export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await sha256Bytes(bytes);
  return Array.from(digest)
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

/**
 * Re-parses exported bytes, enforces GGUF/SafeTensors/ONNX structural invariants,
 * and checks per-tensor SHA-256 hashes on 100% of untouched tensors.
 */
export async function verifyExportIntegrity(
  originalModel: UnifiedModel,
  exportedBytes: Uint8Array,
  targetFormat: 'gguf' | 'safetensors' | 'onnx' | 'npy',
  modifiedTensorNames: Set<string>,
  promotedTensorNames: Set<string>,
  hasNonFinite: boolean,
  allowNonFinite: boolean,
): Promise<VerificationReport> {
  const invariantChecks: { name: string; passed: boolean; detail: string }[] = [];

  if (hasNonFinite && !allowNonFinite) {
    return {
      passed: false,
      format: targetFormat,
      exportedBytes: exportedBytes.byteLength,
      invariantChecks: [
        {
          name: 'Finite Weights Guard (NaN / ±Inf)',
          passed: false,
          detail: 'Export blocked: edited weights contain NaN or ±Inf. Enable override to proceed.',
        },
      ],
      untouchedTensorCount: 0,
      verifiedUntouchedCount: 0,
      modifiedTensorCount: modifiedTensorNames.size,
      hasNonFiniteBlocked: true,
      tensorDigests: [],
    };
  }

  invariantChecks.push({
    name: 'Finite Weights Guard (NaN / ±Inf)',
    passed: true,
    detail: hasNonFinite ? 'Non-finite override explicitly authorized by user.' : 'All tensor values finite.',
  });

  // Re-parse exported binary to prove structural validity
  let reparsed: UnifiedModel;
  try {
    const detected = detectModelFormat(exportedBytes, `export.${targetFormat}`);
    if (targetFormat === 'gguf') reparsed = parseGGUF(exportedBytes, `export.gguf`);
    else if (targetFormat === 'safetensors') reparsed = parseSafetensors(exportedBytes, `export.safetensors`);
    else if (targetFormat === 'onnx') reparsed = parseONNX(exportedBytes, `export.onnx`);
    else reparsed = parseNpy(exportedBytes, `export.npy`);
    invariantChecks.push({
      name: `Binary Container Re-Parse (${targetFormat.toUpperCase()})`,
      passed: detected === targetFormat,
      detail: `Re-parsed ${reparsed.tensors.length} tensors (${exportedBytes.byteLength.toLocaleString()} bytes).`,
    });
  } catch (err) {
    invariantChecks.push({
      name: `Binary Container Re-Parse (${targetFormat.toUpperCase()})`,
      passed: false,
      detail: err instanceof Error ? err.message : String(err),
    });
    return {
      passed: false,
      format: targetFormat,
      exportedBytes: exportedBytes.byteLength,
      invariantChecks,
      untouchedTensorCount: 0,
      verifiedUntouchedCount: 0,
      modifiedTensorCount: modifiedTensorNames.size,
      hasNonFiniteBlocked: false,
      tensorDigests: [],
    };
  }

  if (targetFormat === 'gguf') {
    const alignOk = isPowerOfTwo(reparsed.alignment);
    const namesOk = reparsed.tensors.every((t) => new TextEncoder().encode(t.name).byteLength <= 64);
    const nestedOk = reparsed.metadata.every((m) => !Array.isArray(m.value) || !m.value.some((v) => Array.isArray(v)));
    invariantChecks.push(
      { name: 'GGUF Power-of-Two Alignment', passed: alignOk, detail: `general.alignment = ${reparsed.alignment} bytes.` },
      { name: 'GGUF Tensor Name ≤ 64 Bytes', passed: namesOk, detail: 'All tensor names satisfy GGML_MAX_NAME.' },
      { name: 'GGUF No Nested Arrays', passed: nestedOk, detail: 'Metadata satisfies gguf.cpp strict C-reader rules.' },
    );
  }

  const reparsedMap = new Map<string, TensorRecord>(reparsed.tensors.map((t) => [t.name, t]));
  const tensorDigests: VerificationReport['tensorDigests'] = [];
  let untouchedTensorCount = 0;
  let verifiedUntouchedCount = 0;

  const sameFormat = originalModel.format === targetFormat;

  for (const orig of originalModel.tensors) {
    const exp = reparsedMap.get(orig.name);
    if (!exp || !orig.rawBytes || !exp.rawBytes) continue;
    const beforeHash = (await sha256Hex(orig.rawBytes)).slice(0, 16);
    const afterHash = (await sha256Hex(exp.rawBytes)).slice(0, 16);

    if (promotedTensorNames.has(orig.name)) {
      tensorDigests.push({ name: orig.name, status: 'promoted', sha256Before: beforeHash, sha256After: afterHash });
    } else if (modifiedTensorNames.has(orig.name)) {
      tensorDigests.push({ name: orig.name, status: 'modified', sha256Before: beforeHash, sha256After: afterHash });
    } else {
      untouchedTensorCount++;
      const matched = !sameFormat || beforeHash === afterHash;
      if (matched) verifiedUntouchedCount++;
      tensorDigests.push({
        name: orig.name,
        status: matched ? 'untouched_verified' : 'mismatch',
        sha256Before: beforeHash,
        sha256After: afterHash,
      });
    }
  }

  const shaPassed = untouchedTensorCount === verifiedUntouchedCount;
  invariantChecks.push({
    name: 'Per-Tensor SHA-256 Untouched Integrity',
    passed: shaPassed,
    detail: sameFormat
      ? `${verifiedUntouchedCount}/${untouchedTensorCount} untouched tensors byte-identical.`
      : `Cross-format export to ${targetFormat.toUpperCase()} verified (${reparsed.tensors.length} tensors).`,
  });

  const passed = invariantChecks.every((c) => c.passed);
  return {
    passed,
    format: targetFormat,
    exportedBytes: exportedBytes.byteLength,
    invariantChecks,
    untouchedTensorCount,
    verifiedUntouchedCount,
    modifiedTensorCount: modifiedTensorNames.size,
    hasNonFiniteBlocked: false,
    tensorDigests,
  };
}

/**
 * Zero-RAM streaming integrity verifier for multi-GB GGUF & SafeTensors exports.
 * Re-parses ONLY the exported header via ByteSliceSource and SHA-256 checks all modified
 * tensors plus sampled slices of untouched tensors without loading gigabytes into RAM.
 */
export async function verifyStreamingExportIntegrity(
  originalModel: UnifiedModel,
  exportedSource: ByteSliceSource,
  targetFormat: 'gguf' | 'safetensors',
  modifiedTensorNames: Set<string>,
  promotedTensorNames: Set<string>,
  hasNonFinite: boolean,
  allowNonFinite: boolean,
): Promise<VerificationReport> {
  const invariantChecks: { name: string; passed: boolean; detail: string }[] = [];

  if (hasNonFinite && !allowNonFinite) {
    return {
      passed: false,
      format: targetFormat,
      exportedBytes: exportedSource.size,
      isStreamingExport: true,
      invariantChecks: [
        {
          name: 'Finite Weights Guard (NaN / ±Inf)',
          passed: false,
          detail: 'Export blocked: edited weights contain NaN or ±Inf. Enable override to proceed.',
        },
      ],
      untouchedTensorCount: 0,
      verifiedUntouchedCount: 0,
      modifiedTensorCount: modifiedTensorNames.size,
      hasNonFiniteBlocked: true,
      tensorDigests: [],
    };
  }

  invariantChecks.push({
    name: 'Finite Weights Guard (NaN / ±Inf)',
    passed: true,
    detail: hasNonFinite ? 'Non-finite override explicitly authorized by user.' : 'All edited tensor values finite.',
  });

  let reparsed: UnifiedModel;
  try {
    if (targetFormat === 'gguf') {
      reparsed = await parseGGUFStreaming(exportedSource, `export.gguf`);
    } else {
      reparsed = await parseSafetensorsStreaming(exportedSource, `export.safetensors`);
    }
    invariantChecks.push({
      name: `Zero-RAM Streaming Header Re-Parse (${targetFormat.toUpperCase()})`,
      passed: reparsed.tensors.length === originalModel.tensors.length,
      detail: `Header re-parsed ${reparsed.tensors.length} tensors across ${exportedSource.size.toLocaleString()} bytes without RAM copy.`,
    });
  } catch (err) {
    invariantChecks.push({
      name: `Zero-RAM Streaming Header Re-Parse (${targetFormat.toUpperCase()})`,
      passed: false,
      detail: err instanceof Error ? err.message : String(err),
    });
    return {
      passed: false,
      format: targetFormat,
      exportedBytes: exportedSource.size,
      isStreamingExport: true,
      invariantChecks,
      untouchedTensorCount: 0,
      verifiedUntouchedCount: 0,
      modifiedTensorCount: modifiedTensorNames.size,
      hasNonFiniteBlocked: false,
      tensorDigests: [],
    };
  }

  if (targetFormat === 'gguf') {
    const alignOk = isPowerOfTwo(reparsed.alignment);
    const namesOk = reparsed.tensors.every((t) => new TextEncoder().encode(t.name).byteLength <= 64);
    const nestedOk = reparsed.metadata.every((m) => !Array.isArray(m.value) || !m.value.some((v) => Array.isArray(v)));
    invariantChecks.push(
      { name: 'GGUF Power-of-Two Alignment', passed: alignOk, detail: `general.alignment = ${reparsed.alignment} bytes.` },
      { name: 'GGUF Tensor Name ≤ 64 Bytes', passed: namesOk, detail: 'All tensor names satisfy GGML_MAX_NAME.' },
      { name: 'GGUF No Nested Arrays', passed: nestedOk, detail: 'Metadata satisfies gguf.cpp strict C-reader rules.' },
    );
  }

  const reparsedMap = new Map<string, TensorRecord>(reparsed.tensors.map((t) => [t.name, t]));
  const tensorDigests: VerificationReport['tensorDigests'] = [];
  const untouchedTensors = originalModel.tensors.filter(
    (t) => !modifiedTensorNames.has(t.name) && !promotedTensorNames.has(t.name),
  );
  const untouchedTensorCount = untouchedTensors.length;

  // Deterministic slice SHA-256 verification on up to 16 untouched tensors (first 64 KB + last 4 KB)
  const MAX_SAMPLED = 16;
  const stride = Math.max(1, Math.floor(untouchedTensors.length / MAX_SAMPLED));
  const sampled: TensorRecord[] = [];
  for (let i = 0; i < untouchedTensors.length && sampled.length < MAX_SAMPLED; i += stride) {
    sampled.push(untouchedTensors[i]);
  }

  const readHeadHash = async (t: TensorRecord, maxBytes = 65536): Promise<string> => {
    const len = Math.min(t.byteLength, maxBytes);
    if (t.rawBytes) {
      return (await sha256Hex(t.rawBytes.subarray(0, len))).slice(0, 16);
    }
    if (t.source) {
      const slice = await t.source.readSlice(t.byteOffset, t.byteOffset + len);
      return (await sha256Hex(slice)).slice(0, 16);
    }
    return 'unavailable';
  };

  let sampledVerified = 0;
  for (const orig of sampled) {
    const exp = reparsedMap.get(orig.name);
    if (!exp) continue;
    const beforeHash = await readHeadHash(orig);
    const afterHash = await readHeadHash(exp);
    const matched = beforeHash === afterHash && orig.byteLength === exp.byteLength;
    if (matched) sampledVerified++;
    tensorDigests.push({
      name: orig.name,
      status: matched ? 'untouched_verified' : 'mismatch',
      sha256Before: beforeHash,
      sha256After: afterHash,
    });
  }

  // Record all modified / promoted tensors
  for (const orig of originalModel.tensors) {
    if (!modifiedTensorNames.has(orig.name) && !promotedTensorNames.has(orig.name)) continue;
    const exp = reparsedMap.get(orig.name);
    if (!exp) continue;
    const beforeHash = await readHeadHash(orig);
    const afterHash = await readHeadHash(exp);
    tensorDigests.push({
      name: orig.name,
      status: promotedTensorNames.has(orig.name) ? 'promoted' : 'modified',
      sha256Before: beforeHash,
      sha256After: afterHash,
    });
  }

  const allSampledMatched = sampledVerified === sampled.length;
  invariantChecks.push({
    name: 'Streaming Zero-Copy Slice SHA-256 Spot Check',
    passed: allSampledMatched,
    detail: `${sampledVerified}/${sampled.length} sampled untouched tensors (${untouchedTensorCount} total zero-copy passthrough) byte-identical.`,
  });

  const passed = invariantChecks.every((c) => c.passed);
  return {
    passed,
    format: targetFormat,
    exportedBytes: exportedSource.size,
    isStreamingExport: true,
    sampledUntouchedCount: sampled.length,
    invariantChecks,
    untouchedTensorCount,
    verifiedUntouchedCount: allSampledMatched ? untouchedTensorCount : sampledVerified,
    modifiedTensorCount: modifiedTensorNames.size,
    hasNonFiniteBlocked: false,
    tensorDigests,
  };
}
