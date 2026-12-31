import { detectModelFormat, exactONNXInt64, parseNpy, parseONNX, parseSafetensors, parseSafetensorsStreaming } from './formats/formatsCodec';
import { type SerializableTensor, equalGGUFMetadataValue, ggufMetadataType, isPowerOfTwo, normalizedGGUFMetadataValue, parseGGUF, parseGGUFStreaming } from './formats/ggufCodec';
import { decodeTensorBytesToFloat32 } from './formats/quantCodecs';
import { Sha256, sha256BytesHex } from './sha256';
import {
  ByteSliceSource,
  DiffTensorSummary,
  getMatrixDims,
  GGUFValueType,
  MetadataEntry,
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

export type MergeMethod = 'lerp' | 'slerp' | 'task' | 'task_arithmetic' | 'ties';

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

export const DEFAULT_STATS_RESYNC_INTERVAL = 64;

export interface IncrementalTensorStatsState {
  stats: TensorStats;
  sum: number;
  sumSq: number;
  m2: number;
  l1Norm: number;
  finiteCount: number;
  zeroCount: number;
  nanCount: number;
  infCount: number;
  minCount: number;
  maxCount: number;
  incrementalEdits: number;
  hasBaseline: boolean;
  cols: number;
  numBins: number;
}

export function createIncrementalTensorStats(
  values: Float32Array,
  baselineValues?: Float32Array,
  logicalShape?: number[],
  numBins = 64,
): IncrementalTensorStatsState {
  const n = values.length;
  const cols = logicalShape ? getMatrixDims(logicalShape).cols : Math.max(1, n);
  if (n === 0) {
    return {
      stats: {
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
        excessKurtosis: 0,
        outlier4SigmaPct: 0,
        dynamicRangeDb: 0,
      },
      sum: 0,
      sumSq: 0,
      m2: 0,
      l1Norm: 0,
      finiteCount: 0,
      zeroCount: 0,
      nanCount: 0,
      infCount: 0,
      minCount: 0,
      maxCount: 0,
      incrementalEdits: 0,
      hasBaseline: Boolean(baselineValues),
      cols,
      numBins,
    };
  }

  let min = Infinity;
  let max = -Infinity;
  let minCount = 0;
  let maxCount = 0;
  let sum = 0;
  let sumSq = 0;
  let l1 = 0;
  let zeroCount = 0;
  let nanCount = 0;
  let infCount = 0;
  let fn = 0;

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
    if (v < min) {
      min = v;
      minCount = 1;
    } else if (v === min) {
      minCount++;
    }
    if (v > max) {
      max = v;
      maxCount = 1;
    } else if (v === max) {
      maxCount++;
    }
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
  let m4Sum = 0;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    const d = v - mean;
    const d2 = d * d;
    varSum += d2;
    m4Sum += d2 * d2;
  }
  const variance = fn > 0 ? varSum / fn : 0;
  const std = Math.sqrt(variance);
  const rms = fn > 0 ? Math.sqrt(sumSq / fn) : 0;
  const l2Norm = Math.sqrt(sumSq);
  const excessKurtosis = fn > 0 && variance > 1e-18 ? m4Sum / fn / (variance * variance) - 3 : 0;

  if (fn === 0) {
    min = 0;
    max = 0;
    minCount = 0;
    maxCount = 0;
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
  const fourSigma = std * 4;
  let outlier4SigmaCount = 0;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    if (fourSigma > 1e-12 && Math.abs(v - mean) > fourSigma) outlier4SigmaCount++;
    let b = Math.floor((v - histMin) * invSpan);
    if (b < 0) b = 0;
    else if (b >= numBins) b = numBins - 1;
    histBins[b]++;
  }
  const outlier4SigmaPct = fn > 0 ? (outlier4SigmaCount / fn) * 100 : 0;
  const maxAbsVal = Math.max(Math.abs(min), Math.abs(max));
  const dynamicRangeDb = rms > 1e-12 && maxAbsVal > 0 ? 20 * Math.log10(maxAbsVal / rms) : 0;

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
    stats: {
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
      excessKurtosis,
      outlier4SigmaPct,
      dynamicRangeDb,
    },
    sum,
    sumSq,
    m2: varSum,
    l1Norm: l1,
    finiteCount: fn,
    zeroCount,
    nanCount,
    infCount,
    minCount,
    maxCount,
    incrementalEdits: 0,
    hasBaseline: Boolean(baselineValues),
    cols,
    numBins,
  };
}

export function updateTensorStatsIncremental(
  prevState: IncrementalTensorStatsState,
  values: Float32Array,
  elementOffset: number,
  beforeValues: Float32Array,
  afterValues: Float32Array,
  baselineValues?: Float32Array,
  logicalShape?: number[],
  resyncInterval: number = DEFAULT_STATS_RESYNC_INTERVAL,
): IncrementalTensorStatsState {
  const kLen = Math.min(beforeValues.length, afterValues.length);
  const ps = prevState.stats;
  const fallback = () => createIncrementalTensorStats(values, baselineValues, logicalShape, prevState.numBins);
  if (
    kLen === 0 ||
    ps.count !== values.length ||
    prevState.incrementalEdits + 1 >= resyncInterval ||
    kLen > 1024 ||
    kLen > values.length / 8 ||
    prevState.finiteCount === 0
  ) {
    return fallback();
  }

  const { cols, numBins } = prevState;
  const { histMin, histMax, min, max, topOutliers } = ps;
  const invSpan = numBins / (histMax - histMin);
  const minTopAbs = topOutliers.length === 8 ? Math.abs(topOutliers[7][2]) : -1;
  const binOf = (v: number) => Math.max(0, Math.min(numBins - 1, Math.floor((v - histMin) * invSpan)));

  let { sum, sumSq, m2, l1Norm, finiteCount, zeroCount, nanCount, infCount, minCount, maxCount } = prevState;
  let mean = sum / finiteCount;
  const histBins = ps.histBins.slice();

  for (let i = 0; i < kLen; i++) {
    const oldV = beforeValues[i];
    const newV = afterValues[i];
    if (oldV === newV || (oldV !== oldV && newV !== newV)) continue;

    const idx = elementOffset + i;
    const r = (idx / cols) | 0;
    const c = idx - r * cols;
    if (topOutliers.some((o) => o[0] === r && o[1] === c)) return fallback();

    if (oldV !== oldV) nanCount--;
    else if (!Number.isFinite(oldV)) infCount--;
    else {
      if ((oldV === min && --minCount <= 0) || (oldV === max && --maxCount <= 0) || finiteCount <= 1) return fallback();
      const om = mean;
      mean = (sum -= oldV) / --finiteCount;
      m2 -= (oldV - om) * (oldV - mean);
      sumSq -= oldV * oldV;
      l1Norm -= Math.abs(oldV);
      if (oldV === 0) zeroCount--;
      histBins[binOf(oldV)]--;
    }

    if (newV !== newV) nanCount++;
    else if (!Number.isFinite(newV)) infCount++;
    else {
      const av = Math.abs(newV);
      if (newV < min || newV > max || newV < histMin || newV > histMax || topOutliers.length < 8 || av > minTopAbs) {
        return fallback();
      }
      if (newV === min) minCount++;
      if (newV === max) maxCount++;
      const om = mean;
      mean = (sum += newV) / ++finiteCount;
      m2 += (newV - om) * (newV - mean);
      sumSq += newV * newV;
      l1Norm += av;
      if (newV === 0) zeroCount++;
      histBins[binOf(newV)]++;
    }
  }

  const safeSumSq = Math.max(0, sumSq);
  const safeM2 = Math.max(0, m2);
  const safeL1 = Math.max(0, l1Norm);
  const rms = finiteCount > 0 ? Math.sqrt(safeSumSq / finiteCount) : 0;
  const maxAbsVal = Math.max(Math.abs(min), Math.abs(max));
  const hasBaseline = Boolean(baselineValues);
  const baselineBins = hasBaseline ? (prevState.hasBaseline ? ps.baselineBins : ps.histBins.slice()) : undefined;

  return {
    stats: {
      ...ps,
      mean,
      std: Math.sqrt(finiteCount > 0 ? safeM2 / finiteCount : 0),
      rms,
      l1Norm: safeL1,
      l2Norm: Math.sqrt(safeSumSq),
      zeroCount,
      sparsity: ps.count > 0 ? zeroCount / ps.count : 0,
      nanCount,
      infCount,
      histBins,
      baselineBins,
      dynamicRangeDb: rms > 1e-12 && maxAbsVal > 0 ? 20 * Math.log10(maxAbsVal / rms) : 0,
    },
    sum,
    sumSq: safeSumSq,
    m2: safeM2,
    l1Norm: safeL1,
    finiteCount,
    zeroCount,
    nanCount,
    infCount,
    minCount,
    maxCount,
    incrementalEdits: prevState.incrementalEdits + 1,
    hasBaseline,
    cols,
    numBins,
  };
}

export function computeTensorStats(
  values: Float32Array,
  baselineValues?: Float32Array,
  logicalShape?: number[],
  numBins = 64,
): TensorStats {
  return createIncrementalTensorStats(values, baselineValues, logicalShape, numBins).stats;
}

/**
 * Computes pooled 3-channel [absMax, signedMean, stdDev] LOD grid for 3D Heightmap & .wmap recording.
 */
export function computeLodChannels(
  values: Float32Array,
  logicalShape: number[],
  targetRows: number,
  targetCols: number,
  outerIndex: number | "all" = 0,
): WmapTileData {
  const { rows, cols, outerDims } = getMatrixDims(logicalShape);
  const outerCount=outerDims.reduce((a,b)=>a*b,1);
  const firstOuter=outerIndex==="all"?0:outerIndex;
  const lastOuter=outerIndex==="all"?outerCount:firstOuter+1;
  if(!Number.isSafeInteger(firstOuter)||firstOuter<0||lastOuter>outerCount)throw new Error("Matrix outer index unavailable");
  const outRows = Math.max(1, Math.min(rows, targetRows));
  const outCols = Math.max(1, Math.min(cols, targetCols));
  const observedCounts=new Float64Array(outRows*outCols),finiteCounts=new Float64Array(outRows*outCols),expectedCounts=new Float64Array(outRows*outCols);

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
      let cnt = 0,observed=0;

      for(let outer=firstOuter,observedOuterEnd=Math.min(lastOuter,Math.ceil(values.length/Math.max(1,rows*cols)));outer<observedOuterEnd;outer++)for (let r=r0,observedRowEnd=Math.min(r1,Math.ceil((values.length-outer*rows*cols)/Math.max(1,cols)));r<observedRowEnd;r++){
        const rowBase=outer*rows*cols+r*cols;
        for(let c=c0,observedColEnd=Math.min(c1,values.length-rowBase);c<observedColEnd;c++){
          const i=rowBase+c;
          if(i>=values.length)continue;
          observed++;const v=values[i];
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
      observedCounts[idx]=observed;finiteCounts[idx]=cnt;expectedCounts[idx]=(r1-r0)*(c1-c0)*(lastOuter-firstOuter);
      const mean = cnt > 0 ? sum / cnt : NaN;
      const variance = cnt > 0 ? Math.max(0, sumSq / cnt - mean * mean) : NaN;
      // Preserve sign on absMax for diverging 3D peaks when needed, store magnitude in absMax
      absMax[idx] = cnt>0?peak:NaN;
      signedMean[idx] = cnt === 1 ? peakSigned : mean;
      stdDev[idx] = Math.sqrt(variance);

      if (signedMean[idx] < minVal) minVal = signedMean[idx];
      if (signedMean[idx] > maxVal) maxVal = signedMean[idx];
    }
  }

  if (!Number.isFinite(minVal)) minVal = 0;
  if (!Number.isFinite(maxVal)) maxVal = 0;

  return { rows: outRows, cols: outCols, absMax, signedMean, stdDev, minVal, maxVal, observedCounts,finiteCounts,expectedCounts };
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

  // Exact-percent pruning by rank (deterministic index tie-break): a magnitude
  // threshold over-prunes whenever many values tie at the cutoff (e.g. discrete
  // FP4 levels), so select precisely floor(pct * n) smallest-magnitude indices.
  const pruneIdx = new Set<number>();
  if (op.kind === 'prune_percent') {
    const pct = Math.max(0, Math.min(100, op.percent));
    if (pct > 0) {
      const candidates: { idx: number; mag: number }[] = [];
      for (let r = r0; r <= r1; r++) {
        for (let c = c0; c <= c1; c++) {
          const idx = base + r * cols + c;
          const v = next[idx];
          if (Number.isFinite(v)) candidates.push({ idx, mag: Math.abs(v) });
        }
      }
      candidates.sort((a, b) => a.mag - b.mag || a.idx - b.idx);
      const nPrune = Math.floor((pct / 100) * candidates.length);
      for (let i = 0; i < nPrune; i++) pruneIdx.add(candidates[i].idx);
    }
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
          after = pruneIdx.has(idx) ? 0 : before;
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
  const cosineSimilarity =
    denom > 1e-12
      ? Math.max(-1, Math.min(1, dot / denom))
      : normASq <= 1e-12 && normBSq <= 1e-12
        ? 1
        : 0;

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

  if (method === 'task' || method === 'task_arithmetic') {
    for (let i = 0; i < n; i++) {
      out[i] = a[i] + alpha * (b[i] - a[i]);
    }
    return out;
  }

  if (method === 'ties') {
    // TIES-Sign Consensus: trim bottom 20% smallest task-vector deltas & resolve sign conflicts
    const deltas = new Float32Array(n);
    const sampleStep = Math.max(1, Math.floor(n / 8192));
    const magSample: number[] = [];
    for (let i = 0; i < n; i++) {
      const d = b[i] - a[i];
      deltas[i] = d;
      if (i % sampleStep === 0 && Number.isFinite(d)) {
        magSample.push(Math.abs(d));
      }
    }
    magSample.sort((x, y) => x - y);
    const trimThreshold = magSample.length > 0 ? magSample[Math.floor(magSample.length * 0.2)] ?? 0 : 0;
    for (let i = 0; i < n; i++) {
      const va = a[i];
      const vb = b[i];
      const d = deltas[i];
      if (Math.abs(d) < trimThreshold) {
        out[i] = va;
        continue;
      }
      const sameSign = va === 0 || vb === 0 || (va > 0) === (vb > 0);
      if (sameSign || Math.abs(vb) >= Math.abs(va)) {
        out[i] = va + alpha * d;
      } else {
        // Conflicting sign where base A dominates: damp incoming delta to avoid destructive interference
        out[i] = va + alpha * 0.35 * d;
      }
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

/** Same-format GGUF export compares every key, value and type, not only tensor hashes.
 * The workspace's explicitly intended metadata is separate from the independently retained source.
 * Only truly unchanged entries may use original raw frames; edited values are checked against their typed encoding.
 */
export function verifyGGUFMetadataIntegrity(original: UnifiedModel, actual: UnifiedModel, intended: MetadataEntry[]=original.metadata): VerificationReport['invariantChecks'][number] {
  const active=intended.filter(m=>!m.isDeleted);
  const originalMap=new Map(original.metadata.map(m=>[m.key,m]));
  const actualMap=new Map(actual.metadata.map(m=>[m.key,m]));
  const seen=new Set<string>();
  const failures:string[]=[];
  let unchangedExact=0, intentional=0, typedVerified=0, wireUnavailable=0;
  for(const want of active){
    if(seen.has(want.key)){failures.push('duplicate intended key '+want.key);continue;}seen.add(want.key);
    const got=actualMap.get(want.key), prev=originalMap.get(want.key);
    try{
      const type=ggufMetadataType(want);
      const elem=type===GGUFValueType.ARRAY?(want.arrayElemTypeId??GGUFValueType.STRING):undefined;
      const value=normalizedGGUFMetadataValue(type,want.value,elem);
      if(!got||got.ggufTypeId!==type||got.arrayElemTypeId!==elem||!equalGGUFMetadataValue(value,got.value)){
        failures.push('value/type mismatch: '+want.key);continue;
      }
      typedVerified++;
      const unchanged=prev && prev.ggufTypeId===type && prev.arrayElemTypeId===elem && equalGGUFMetadataValue(prev.value,value);
      if(unchanged){
        const w=prev.ggufOriginalWire?.bytes, g=got.ggufOriginalWire?.bytes;
        if(!w||!g){wireUnavailable++;}
        else if(w.byteLength!==g.byteLength||sha256BytesHex(w)!==sha256BytesHex(g))failures.push('original wire mismatch: '+want.key);
        else unchangedExact++;
      }else intentional++;
    }catch(err){failures.push(want.key+': '+(err instanceof Error?err.message:String(err)));}
  }
  const removed=original.metadata.filter(m=>!seen.has(m.key)).length;
  for(const got of actual.metadata)if(!seen.has(got.key))failures.push('unexpected key: '+got.key);
  if(actual.metadata.length!==active.length||actualMap.size!==actual.metadata.length)failures.push('metadata key count mismatch');
  const details=typedVerified+'/'+active.length+' complete typed entries; '+unchangedExact+' unchanged original value frames byte-identical; '+intentional+' intentional added/changed; '+removed+' intentionally removed.'+(wireUnavailable?' '+wireUnavailable+' unchanged frame(s) lacked original wire bytes; typed comparison only.':'');
  return {name:'GGUF Metadata Preservation (all entries)',passed:failures.length===0,detail:details+(failures.length?' '+failures.slice(0,3).join('; ')+(failures.length>3?' (+'+(failures.length-3)+' more)':''):'')};
}

/** Same-format ONNX supported ModelProto metadata and raw declared graph frames, independent of tensor checks. */
function verifyONNXMetadataIntegrity(original:UnifiedModel,actual:UnifiedModel,intended:MetadataEntry[]=original.metadata):VerificationReport['invariantChecks'][number]{
  const desired=intended.filter(m=>!m.isDeleted), byKey=new Map(actual.metadata.map(m=>[m.key,m.value]));
  const seen=new Set<string>(),failures:string[]=[];
  let checked=0;
  for(const m of desired){
    if(seen.has(m.key)){failures.push('duplicate key '+m.key);continue;}seen.add(m.key);
    try{
      const got=byKey.get(m.key), numeric=m.key==='onnx.ir_version'||m.key==='onnx.model_version';
      if(got===undefined||(numeric?exactONNXInt64(got)!==exactONNXInt64(m.value):got!==String(m.value)))failures.push('value mismatch: '+m.key);else checked++;
    }catch(err){failures.push(m.key+': '+(err instanceof Error?err.message:String(err)));}
  }
  for(const m of actual.metadata){if(seen.has(m.key))continue;
    if(m.key==='onnx.ir_version'&&!original.metadata.some(x=>x.key===m.key)&&m.value===8)continue;
    failures.push('unexpected key: '+m.key);
  }
  const frameSets=['onnxNodesRaw','onnxGraphUnknownFields','onnxUnknownFields'] as const;
  let nFrames=0;
  for(const kind of frameSets){const a=original.rawSource?.[kind]??[],b=actual.rawSource?.[kind]??[];nFrames+=a.length;
    if(a.length!==b.length||a.some((bytes,i)=>bytes.byteLength!==b[i]?.byteLength||sha256BytesHex(bytes)!==sha256BytesHex(b[i])))failures.push(kind+' changed');}
  for (const t of original.tensors) {
    const before = original.rawSource?.onnxTensorFields?.get(t.name) ?? [];
    const after = actual.rawSource?.onnxTensorFields?.get(t.name) ?? [];
    if (before.length !== after.length || before.some((b,i) => !equalBytes(b,after[i]))) {
      failures.push(t.name + ' initializer fields changed');
    }
  }
  if(original.rawSource?.onnxGraphName!==actual.rawSource?.onnxGraphName)failures.push('declared graph name changed');
  return {name:'ONNX Framed Metadata and Declared Graph Preservation',passed:failures.length===0,detail:checked+'/'+desired.length+' intended metadata entries; '+nFrames+' retained original graph/model frames compared.'+(failures.length?' '+failures.slice(0,3).join('; '):'')};
}

function equalBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i=0; i<a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Compare every descriptor even when the payload check only samples a large file.
function verifyTensorInventory(
  expected: TensorRecord[], actual: UnifiedModel, sameFormat: boolean, promoted: Set<string>,
  intended?: Map<string,SerializableTensor>,
): VerificationReport['invariantChecks'][number] {
  const byName = new Map(actual.tensors.map(t => [t.name,t]));
  const unique = new Set(expected.map(t => t.name));
  const bad = expected.find(t => {
    const out = byName.get(t.name);
    if (!out) return true;
    const shape = actual.format === 'gguf' && !t.logicalShape.length ? [1] : t.logicalShape;
    if (shape.length !== out.logicalShape.length || shape.some((d,i) => d !== out.logicalShape[i])) return true;
    const dtype = intended?.get(t.name)?.dtype ?? (sameFormat && !promoted.has(t.name) ? t.dtype : undefined);
    return dtype !== undefined && dtype.toUpperCase() !== out.dtype.toUpperCase();
  });
  const passed = !bad && expected.length === unique.size && actual.tensors.length === byName.size &&
    unique.size === byName.size && (!intended || (intended.size === unique.size && expected.every(t=>intended.has(t.name))));
  return {name:'Tensor names, shapes and types', passed, detail:bad ? 'Missing or changed tensor: '+bad.name :
    expected.length+' expected, '+byName.size+' unique tensors exported.'};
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
  intendedMetadata?: MetadataEntry[],
  intendedTensors?: SerializableTensor[],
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
    if(originalModel.format==='gguf'){
      if(originalModel.endianness==='be')invariantChecks.push({name:'GGUF source endianness',passed:false,detail:'Big-endian source is read-only; no little-endian checkpoint save authority.'});
      invariantChecks.push(verifyGGUFMetadataIntegrity(originalModel,reparsed,intendedMetadata));
    }
  }
  if(targetFormat==='onnx'&&originalModel.format==='onnx')invariantChecks.push(verifyONNXMetadataIntegrity(originalModel,reparsed,intendedMetadata));

  // NPY stores no tensor name. Bind it to the selected source, never the download filename.
  let expected = originalModel.tensors;
  if (targetFormat === 'npy') {
    const selected = intendedTensors?.[0]?.name ?? (expected.length === 1 ? expected[0].name : undefined);
    expected = expected.filter(t => t.name === selected);
    if (selected !== undefined) reparsed.tensors[0].name = selected;
  }
  const intended = intendedTensors && new Map(intendedTensors.map(t => [t.name,t]));
  invariantChecks.push(verifyTensorInventory(expected,reparsed,originalModel.format===targetFormat,promotedTensorNames,intended));
  const reparsedMap = new Map<string, TensorRecord>(reparsed.tensors.map((t) => [t.name, t]));
  const tensorDigests: VerificationReport['tensorDigests'] = [];
  let untouchedTensorCount = 0;
  let verifiedUntouchedCount = 0;
  let modifiedIntegrityPassed = true;

  const sameFormat = originalModel.format === targetFormat;

  for (const orig of expected) {
    const exp = reparsedMap.get(orig.name);
    const desired = intended?.get(orig.name);
    const before = orig.rawBytes ?? (orig.source && targetFormat === 'npy'
      ? await orig.source.readSlice(orig.byteOffset,orig.byteOffset+orig.byteLength) : undefined);
    if (!before || !exp?.rawBytes || (desired && !equalBytes(desired.rawBytes,exp.rawBytes))) {
      modifiedIntegrityPassed = false;
      tensorDigests.push({ name:orig.name, status:'mismatch', sha256Before:before ? sha256BytesHex(before) : 'missing',
        sha256After:exp?.rawBytes ? sha256BytesHex(exp.rawBytes) : 'missing' });
      continue;
    }
    const beforeHash = sha256BytesHex(before);
    const afterHash = sha256BytesHex(exp.rawBytes);

    if (promotedTensorNames.has(orig.name)) {
      const lenOk = exp.elementCount === orig.elementCount && exp.rawBytes.byteLength > 0;
      if (!lenOk) modifiedIntegrityPassed = false;
      tensorDigests.push({
        name: orig.name,
        status: lenOk ? 'promoted' : 'mismatch',
        sha256Before: beforeHash,
        sha256After: afterHash,
      });
    } else if (modifiedTensorNames.has(orig.name)) {
      const lenOk = exp.elementCount === orig.elementCount && exp.rawBytes.byteLength > 0;
      if (!lenOk) modifiedIntegrityPassed = false;
      tensorDigests.push({
        name: orig.name,
        status: lenOk ? 'modified' : 'mismatch',
        sha256Before: beforeHash,
        sha256After: afterHash,
      });
    } else {
      untouchedTensorCount++;
      let matched = false;
      if (orig.dtype.toUpperCase() === exp.dtype.toUpperCase()) {
        matched = beforeHash === afterHash && orig.byteLength === exp.byteLength && orig.elementCount === exp.elementCount;
      } else if (orig.elementCount === exp.elementCount && exp.rawBytes.byteLength > 0) {
        // Cross-format with dtype promotion/re-encoding: verify decoded float parity
        const aVals = decodeTensorBytesToFloat32(before, orig.dtype, orig.elementCount);
        const bVals = decodeTensorBytesToFloat32(exp.rawBytes, exp.dtype, exp.elementCount);
        matched = aVals.length === bVals.length;
        for (let i = 0; matched && i < aVals.length; i++) {
          const av = aVals[i];
          const bv = bVals[i];
          if (!Number.isFinite(av) || !Number.isFinite(bv)) {
            matched = Object.is(av, bv);
          } else if (Math.abs(av - bv) > Math.max(1e-2, Math.abs(av) * 1e-2)) {
            matched = false;
          }
        }
      }
      if (matched) verifiedUntouchedCount++;
      tensorDigests.push({
        name: orig.name,
        status: matched ? 'untouched_verified' : 'mismatch',
        sha256Before: beforeHash,
        sha256After: afterHash,
      });
    }
  }

  const shaPassed = untouchedTensorCount === verifiedUntouchedCount && modifiedIntegrityPassed;
  invariantChecks.push({
    name: 'Per-Tensor SHA-256 Untouched Integrity',
    passed: shaPassed,
    detail: !modifiedIntegrityPassed ? 'A tensor payload is missing or differs from the intended edit.' : sameFormat
      ? `${verifiedUntouchedCount}/${untouchedTensorCount} untouched tensors byte-identical (full 256-bit SHA-256).`
      : `Cross-format export to ${targetFormat.toUpperCase()} verified (${verifiedUntouchedCount}/${untouchedTensorCount} untouched tensors parity-verified).`,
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
 * Verifies all descriptors, compares supplied literal edits in bounded slices and
 * samples untouched tensors. Passthrough data does not need full hydration.
 */
export async function verifyStreamingExportIntegrity(
  originalModel: UnifiedModel,
  exportedSource: ByteSliceSource,
  targetFormat: 'gguf' | 'safetensors',
  modifiedTensorNames: Set<string>,
  promotedTensorNames: Set<string>,
  hasNonFinite: boolean,
  allowNonFinite: boolean,
  intendedMetadata?: MetadataEntry[],
  intendedEdits?: ReadonlyMap<string, {offset:number,bytes:Uint8Array}[]>,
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
    if(originalModel.format==='gguf'){
      if(originalModel.endianness==='be')invariantChecks.push({name:'GGUF source endianness',passed:false,detail:'Big-endian source is read-only; no little-endian checkpoint save authority.'});
      invariantChecks.push(verifyGGUFMetadataIntegrity(originalModel,reparsed,intendedMetadata));
    }
  }

  invariantChecks.push(verifyTensorInventory(originalModel.tensors,reparsed,originalModel.format===targetFormat,promotedTensorNames));
  const reparsedMap = new Map<string, TensorRecord>(reparsed.tensors.map((t) => [t.name, t]));
  const tensorDigests: VerificationReport['tensorDigests'] = [];
  const untouchedTensors = originalModel.tensors.filter(
    (t) => !modifiedTensorNames.has(t.name) && !promotedTensorNames.has(t.name),
  );
  const untouchedTensorCount = untouchedTensors.length;

  // Deterministic full 256-bit SHA-256 head (64 KB) + tail (4 KB) check on sampled untouched tensors
  const MAX_SAMPLED = 16;
  const stride = Math.max(1, Math.floor(untouchedTensors.length / MAX_SAMPLED));
  const sampled: TensorRecord[] = [];
  for (let i = 0; i < untouchedTensors.length && sampled.length < MAX_SAMPLED; i += stride) {
    sampled.push(untouchedTensors[i]);
  }

  const readHeadTailHash = async (t: TensorRecord, headBytes = 65536, tailBytes = 4096): Promise<string> => {
    const hasher = new Sha256();
    const total = t.byteLength;
    if (total === 0) return hasher.toHex();

    if (t.rawBytes) {
      if (total <= headBytes + tailBytes) {
        hasher.update(t.rawBytes.subarray(0, total));
      } else {
        hasher.update(t.rawBytes.subarray(0, headBytes));
        hasher.update(t.rawBytes.subarray(total - tailBytes, total));
      }
      return hasher.toHex();
    }
    if (t.source) {
      if (total <= headBytes + tailBytes) {
        const all = await t.source.readSlice(t.byteOffset, t.byteOffset + total);
        hasher.update(all);
      } else {
        const head = await t.source.readSlice(t.byteOffset, t.byteOffset + headBytes);
        const tail = await t.source.readSlice(t.byteOffset + total - tailBytes, t.byteOffset + total);
        hasher.update(head);
        hasher.update(tail);
      }
      return hasher.toHex();
    }
    return 'unavailable';
  };

  let sampledVerified = 0;
  for (const orig of sampled) {
    const exp = reparsedMap.get(orig.name);
    if (!exp) continue;
    const beforeHash = await readHeadTailHash(orig);
    const afterHash = await readHeadTailHash(exp);
    const matched = beforeHash !== 'unavailable' && beforeHash === afterHash && orig.byteLength === exp.byteLength;
    if (matched) sampledVerified++;
    tensorDigests.push({
      name: orig.name,
      status: matched ? 'untouched_verified' : 'mismatch',
      sha256Before: beforeHash,
      sha256After: afterHash,
    });
  }

  // Head/tail sampling cannot see an expert patch in the middle of a large tensor.
  if (intendedEdits) {
    let checked = 0;
    let failure: string | undefined;
    spans: for (const [name,edits] of intendedEdits) {
      const exp = reparsedMap.get(name);
      for (const {offset,bytes} of edits) {
        if (!exp || !Number.isSafeInteger(offset) || offset<0 || offset+bytes.length>exp.byteLength) {
          failure = name;
          break spans;
        }
        for (let start=0; start<bytes.length; start+=1024*1024) {
          const chunk = bytes.subarray(start,start+1024*1024);
          const pos = exp.byteOffset+offset+start;
          if (!equalBytes(chunk,await exportedSource.readSlice(pos,pos+chunk.length))) {
            failure = name;
            break spans;
          }
          checked+=chunk.length;
        }
      }
    }
    invariantChecks.push({name:'Edited byte ranges',passed:failure===undefined,
      detail:failure===undefined ? checked+' literal edit bytes verified.' : 'Changed or missing edit in '+failure});
  }

  // Record all modified / promoted tensors with byteLength validation
  let modifiedLenOk = true;
  for (const orig of originalModel.tensors) {
    if (!modifiedTensorNames.has(orig.name) && !promotedTensorNames.has(orig.name)) continue;
    const exp = reparsedMap.get(orig.name);
    if (!exp || exp.byteLength <= 0 || exp.elementCount !== orig.elementCount) {
      modifiedLenOk = false;
      tensorDigests.push({
        name: orig.name,
        status: 'mismatch',
        sha256Before: 'present',
        sha256After: exp ? 'size_mismatch' : 'missing',
      });
      continue;
    }
    const beforeHash = await readHeadTailHash(orig);
    const afterHash = await readHeadTailHash(exp);
    tensorDigests.push({
      name: orig.name,
      status: promotedTensorNames.has(orig.name) ? 'promoted' : 'modified',
      sha256Before: beforeHash,
      sha256After: afterHash,
    });
  }

  const untouchedSkipped = Math.max(0, untouchedTensorCount - sampled.length);
  const allSampledMatched = sampledVerified === sampled.length && modifiedLenOk;
  invariantChecks.push({
    name: 'Streaming Zero-Copy Head+Tail SHA-256 Spot Check',
    passed: allSampledMatched,
    detail: `${sampledVerified}/${sampled.length} sampled untouched tensors verified (first 64 KB + last 4 KB full 256-bit SHA-256; ${untouchedSkipped} unsampled passthrough tensors skipped).`,
  });

  const passed = invariantChecks.every((c) => c.passed);
  return {
    passed,
    format: targetFormat,
    exportedBytes: exportedSource.size,
    isStreamingExport: true,
    sampledUntouchedCount: sampled.length,
    untouchedSkipped,
    invariantChecks,
    untouchedTensorCount,
    verifiedUntouchedCount: sampledVerified,
    modifiedTensorCount: modifiedTensorNames.size,
    hasNonFiniteBlocked: false,
    tensorDigests,
  };
}
