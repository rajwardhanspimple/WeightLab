import {
  ByotCheckpointProvenance,
  ByotExpertActivationMetric,
  byotPairedActivationsForLayer,
  byotReapForLayer,
  ByotTelemetry,
  ByotTelemetryError,
  isByotV2,
  resolveByotBinaryBlob,
  verifyByotProvenance,
} from './byotTelemetry';
import {
  buildSidecarCommand,
  VerifiedEvalReceipt,
  verifyCheckpointProvenanceMatch,
} from './evalReceipt';
import {
  decodeTensorBytesToFloat32,
  getDtypeSpecForName,
} from './quantCodecs';
import {
  CrossArchAlignmentMethod,
  extractMoEArchitecture,
  getExpertSliceByteRange,
  makeExpertIdKey,
  makeExpertSliceKey,
  MoEArchitectureInfo,
  MoEExpertStatus,
  MoELayerRecord,
  MoEProjectionKey,
  resolveMoEProjectionTensor,
} from './moeEngine';
import { decodePackedFp4, TensorDataUnavailableError } from './tensorIO';
import {
  ByteSliceSource,
  CompositeByteSegment,
  TensorRecord,
  UnifiedModel,
} from './types';
import { mulberry32 } from './weightMath';

export class AuthenticTelemetryRequiredError extends Error {
  readonly sidecarCommand: string;
  readonly layerIndex: number;

  constructor(message: string, sidecarCommand: string, layerIndex: number) {
    super(message);
    this.name = 'AuthenticTelemetryRequiredError';
    this.sidecarCommand = sidecarCommand;
    this.layerIndex = layerIndex;
  }
}

// ============================================================================
// PART 1: EXPERT EVALUATOR (KL-DIVERGENCE AGAINST BASELINE MODEL)
// ============================================================================

export type ExpertKLGrade = 'optimal' | 'aligned' | 'drifting' | 'degrading';

export interface KLMetrics {
  klForward: number; // D_KL(P_base || Q_expert) >= 0
  klReverse: number; // D_KL(Q_expert || P_base) >= 0
  jsDivergence: number; // Symmetric Jensen-Shannon divergence [0, ln(2)]
}

export interface ExpertKLEvalMetric {
  layerIndex: number;
  expertIndex: number;
  rank: number; // 1 = best performance (lowest KL / closest to baseline), N = worst
  klDivergence: number; // D_KL(P_base || Q_expert)
  klReverse: number; // D_KL(Q_expert || P_base)
  jsDivergence: number; // Symmetric JS divergence
  cosineSimilarity: number; // [-1, 1] output vector alignment vs baseline
  rmsRatio: number; // expertOutputRms / baselineOutputRms
  expertOutputRms: number;
  baseOutputRms: number;
  performanceScore: number; // 0..100 (higher = stronger fidelity & stability)
  grade: ExpertKLGrade;
  isDegrading: boolean;
  isModified: boolean;
  status?: MoEExpertStatus;
  reason: string;
  baseHist: number[]; // 10-bin normalized output distribution for compact visualization
  expertHist: number[];
}

export interface SubmatrixProbeConfig {
  probeTokens: number;
  probeDim: number;
  probeHidden: number;
  weightsPerProjection: number;
  totalMatrixWeightsPerProjection: number;
  coveragePct: number;
  isSyntheticStimulus: boolean;
  evidenceSource?: 'byot_v2' | 'eval_receipt' | 'synthetic_fallback';
  provenanceSummary?: string;
  diagnosticWarnings?: string[];
  methodologyNote: string;
}

export interface LayerKLEvaluationReport {
  modelFileName: string;
  baselineLabel: string;
  baselineMode: 'self_base' | 'same_arch_moe' | 'cross_arch_dense';
  layerIndex: number;
  baselineLayerIndex: number;
  expertCount: number;
  evaluatedAt: number;
  durationMs: number;
  meanKL: number;
  maxKL: number;
  minKL: number;
  degradingCount: number;
  driftingCount: number;
  optimalCount: number;
  bestExpertIndex: number;
  worstExpertIndex: number;
  probeConfig: SubmatrixProbeConfig;
  experts: ExpertKLEvalMetric[]; // Sorted by rank (1..N)
  expertByIndex: Map<number, ExpertKLEvalMetric>;
}

const PROBE_TOKENS = 8;
const PROBE_DIM = 32;
const PROBE_HIDDEN = 16;
const PROBE_WEIGHT_COUNT = PROBE_DIM * PROBE_HIDDEN; // 512 weights per projection -> 288 B in NVFP4!
const KL_EPS = 1e-7;
const HIST_BINS = 10;

/**
 * Pure mathematically exact KL-divergence (forward & reverse) and Jensen-Shannon divergence
 * over two non-negative vectors (auto-normalized with Laplace epsilon smoothing).
 */
export function computeKLAndJSDivergence(pRaw: Float32Array, qRaw: Float32Array): KLMetrics {
  const n = Math.min(pRaw.length, qRaw.length);
  if (n === 0) return { klForward: 0, klReverse: 0, jsDivergence: 0 };

  let sumP = 0;
  let sumQ = 0;
  for (let i = 0; i < n; i++) {
    const pv = Number.isFinite(pRaw[i]) && pRaw[i] > 0 ? pRaw[i] : 0;
    const qv = Number.isFinite(qRaw[i]) && qRaw[i] > 0 ? qRaw[i] : 0;
    sumP += pv + KL_EPS;
    sumQ += qv + KL_EPS;
  }

  let klForward = 0;
  let klReverse = 0;
  let jsHalf = 0;
  const invP = sumP > 0 ? 1 / sumP : 1 / n;
  const invQ = sumQ > 0 ? 1 / sumQ : 1 / n;

  for (let i = 0; i < n; i++) {
    const p = ((Number.isFinite(pRaw[i]) && pRaw[i] > 0 ? pRaw[i] : 0) + KL_EPS) * invP;
    const q = ((Number.isFinite(qRaw[i]) && qRaw[i] > 0 ? qRaw[i] : 0) + KL_EPS) * invQ;
    const m = 0.5 * (p + q);
    klForward += p * Math.log(p / q);
    klReverse += q * Math.log(q / p);
    jsHalf += p * Math.log(p / m) + q * Math.log(q / m);
  }

  return {
    klForward: Math.max(0, Number.isFinite(klForward) ? klForward : 0),
    klReverse: Math.max(0, Number.isFinite(klReverse) ? klReverse : 0),
    jsDivergence: Math.max(0, Number.isFinite(jsHalf) ? 0.5 * jsHalf : 0),
  };
}

function logitsToSoftmaxProb(logits: Float32Array, temperature: number): Float32Array {
  const n = logits.length;
  const out = new Float32Array(n);
  if (n === 0) return out;
  const invT = 1 / Math.max(0.02, temperature);
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(logits[i]) ? logits[i] * invT : 0;
    if (v > maxVal) maxVal = v;
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(logits[i]) ? logits[i] * invT : 0;
    const e = Math.exp(Math.max(-40, Math.min(40, v - maxVal)));
    out[i] = e;
    sum += e;
  }
  if (sum <= 0 || !Number.isFinite(sum)) {
    out.fill(1 / n);
    return out;
  }
  const invSum = 1 / sum;
  for (let i = 0; i < n; i++) out[i] *= invSum;
  return out;
}

function buildCompactHistogram(logits: Float32Array, scale: number): number[] {
  const bins = new Array<number>(HIST_BINS).fill(0);
  if (logits.length === 0) return bins;
  const span = Math.max(0.05, scale * 2.4);
  for (let i = 0; i < logits.length; i++) {
    const v = Number.isFinite(logits[i]) ? logits[i] : 0;
    const norm = (v + span) / (2 * span);
    const idx = Math.max(0, Math.min(HIST_BINS - 1, Math.floor(norm * HIST_BINS)));
    bins[idx] += 1;
  }
  const inv = 1 / logits.length;
  for (let b = 0; b < HIST_BINS; b++) bins[b] = Number((bins[b] * inv).toFixed(4));
  return bins;
}

function buildDeterministicProbeInputs(layerIndex: number): Float32Array {
  const rng = mulberry32(((layerIndex + 17) * 2654435761) >>> 0);
  const X = new Float32Array(PROBE_TOKENS * PROBE_DIM);
  for (let t = 0; t < PROBE_TOKENS; t++) {
    let sumSq = 0;
    for (let d = 0; d < PROBE_DIM; d++) {
      // Structured multi-frequency + Gaussian-like activation probe
      const u1 = Math.max(1e-6, rng());
      const u2 = rng();
      const gauss = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      const val = gauss * 0.8 + Math.sin((t + 1) * (d + 1) * 0.31) * 0.35;
      X[t * PROBE_DIM + d] = val;
      sumSq += val * val;
    }
    const rms = Math.sqrt(sumSq / PROBE_DIM) || 1;
    for (let d = 0; d < PROBE_DIM; d++) {
      X[t * PROBE_DIM + d] /= rms;
    }
  }
  return X;
}

function runProbeSwiGLU(
  X: Float32Array,
  gateW: Float32Array,
  upW: Float32Array,
  downW: Float32Array,
): { outputs: Float32Array; rms: number; hasNonFinite: boolean } {
  const outputs = new Float32Array(PROBE_TOKENS * PROBE_DIM);
  const hidden = new Float32Array(PROBE_HIDDEN);
  let hasNonFinite = false;
  let sumSq = 0;

  for (let t = 0; t < PROBE_TOKENS; t++) {
    const xBase = t * PROBE_DIM;
    for (let h = 0; h < PROBE_HIDDEN; h++) {
      let g = 0;
      let u = 0;
      const wBase = h * PROBE_DIM;
      for (let d = 0; d < PROBE_DIM; d++) {
        const xv = X[xBase + d];
        const gw = wBase + d < gateW.length ? gateW[wBase + d] : 0;
        const uw = wBase + d < upW.length ? upW[wBase + d] : 0;
        if (!Number.isFinite(gw) || !Number.isFinite(uw)) {
          hasNonFinite = true;
        } else {
          g += gw * xv;
          u += uw * xv;
        }
      }
      // SiLU(g) * u
      const silu = g / (1 + Math.exp(-Math.max(-20, Math.min(20, g))));
      hidden[h] = silu * u;
    }

    for (let d = 0; d < PROBE_DIM; d++) {
      let y = 0;
      const dBase = d * PROBE_HIDDEN;
      for (let h = 0; h < PROBE_HIDDEN; h++) {
        const dw = dBase + h < downW.length ? downW[dBase + h] : 0;
        if (!Number.isFinite(dw)) {
          hasNonFinite = true;
        } else {
          y += dw * hidden[h];
        }
      }
      if (!Number.isFinite(y)) {
        hasNonFinite = true;
        outputs[xBase + d] = 0;
      } else {
        outputs[xBase + d] = y;
        sumSq += y * y;
      }
    }
  }

  const rms = Math.sqrt(sumSq / Math.max(1, outputs.length));
  return { outputs, rms, hasNonFinite };
}

async function readHeadSliceFromSegments(
  segments: CompositeByteSegment[],
  start: number,
  length: number,
): Promise<Uint8Array> {
  const end = start + length;
  const out = new Uint8Array(length);
  let outPos = 0;
  let cursor = 0;
  for (const seg of segments) {
    const segLen = seg.kind === 'bytes' ? seg.bytes.byteLength : seg.length;
    const segEnd = cursor + segLen;
    if (segEnd > start && cursor < end) {
      const ovStart = Math.max(start, cursor);
      const ovEnd = Math.min(end, segEnd);
      const copyLen = ovEnd - ovStart;
      const localOff = ovStart - cursor;
      if (seg.kind === 'bytes') {
        out.set(seg.bytes.subarray(localOff, localOff + copyLen), outPos);
      } else if (seg.kind === 'slice') {
        const chunk = await seg.source.readSlice(seg.start + localOff, seg.start + localOff + copyLen);
        out.set(chunk.subarray(0, copyLen), outPos);
      }
      outPos += copyLen;
    }
    cursor = segEnd;
    if (cursor >= end) break;
  }
  return out;
}

function decodeProbeRowSlice(
  bytes: Uint8Array,
  dtype: string,
  wantCols: number,
): Float32Array {
  if (dtype === 'U8') {
    return decodePackedFp4(bytes, undefined, 1.0, wantCols);
  }
  return decodeTensorBytesToFloat32(bytes, dtype, wantCols, wantCols);
}

/**
 * Selects up to 4 evenly spaced contiguous index bands across `[0..total)` that always
 * include index `0` and index `total - 1` (when `origin === 0`). Used for both row and
 * column axes in `readRowStridedMatrixHead` so `gate`/`up` rows match `down` columns
 * (hidden axis) and `gate`/`up` columns match `down` rows (model-dimension axis).
 */
export function selectBandIndices(total: number, count: number, origin = 0): number[] {
  if (total <= 0 || count <= 0) return [];
  if (count >= total) return Array.from({ length: total }, (_, i) => i);
  if (count <= 1) {
    const normalized = ((origin % total) + total) % total;
    return [normalized];
  }
  const numBands = Math.min(4, count);
  const baseSize = Math.floor(count / numBands);
  const rem = count % numBands;
  const idx: number[] = [];
  let nextMin = 0;
  let remaining = count;
  for (let b = 0; b < numBands; b++) {
    const bandSize = baseSize + (b < rem ? 1 : 0);
    const maxStart = total - bandSize;
    const targetStart =
      b === 0
        ? 0
        : b === numBands - 1
          ? maxStart
          : Math.round((b * maxStart) / (numBands - 1));
    const start = Math.max(nextMin, Math.min(total - remaining, targetStart));
    for (let r = 0; r < bandSize; r++) {
      idx.push(start + r);
    }
    nextMin = start + bandSize;
    remaining -= bandSize;
  }
  const normalizedOrigin = ((origin % total) + total) % total;
  return normalizedOrigin > 0
    ? idx.map((v) => (v + normalizedOrigin) % total).sort((a, b) => a - b)
    : idx;
}

export async function readRowStridedMatrixHead(params: {
  tensor: TensorRecord;
  baseRelByteOffset: number;
  sliceByteLength: number;
  rawShapeRows: number;
  rawShapeCols: number;
  wantRows: number;
  wantCols: number;
  startRow?: number;
  startCol?: number;
  rowIndices?: number[];
  colIndices?: number[];
  readRange: (relStart: number, byteLen: number) => Promise<Uint8Array>;
}): Promise<Float32Array> {
  const {
    tensor,
    baseRelByteOffset,
    sliceByteLength,
    rawShapeRows,
    rawShapeCols,
    wantRows,
    wantCols,
    readRange,
  } = params;
  const out = new Float32Array(wantRows * wantCols);
  const isPackedU8 = tensor.dtype === 'U8';
  const spec = getDtypeSpecForName(tensor.dtype);
  const blockElems = isPackedU8 ? 2 : Math.max(1, spec.blockElements);
  const blockBytes = isPackedU8 ? 1 : Math.max(1, spec.bytesPerBlock);

  const totalRows = Math.max(1, rawShapeRows);
  const elemsPerRow = isPackedU8 ? Math.max(2, rawShapeCols * 2) : Math.max(1, rawShapeCols);
  let rowByteStride = isPackedU8
    ? Math.max(1, rawShapeCols)
    : Math.ceil(elemsPerRow / blockElems) * blockBytes;

  if (totalRows * rowByteStride > sliceByteLength && totalRows > 0) {
    const fitted = Math.floor(sliceByteLength / totalRows);
    rowByteStride = Math.max(blockBytes, Math.floor(fitted / blockBytes) * blockBytes);
  }

  const actualRows = Math.min(wantRows, totalRows);
  const actualCols = Math.min(wantCols, elemsPerRow);
  if (actualRows <= 0 || actualCols <= 0) return out;

  // Share the same 4-band contiguous index selection across both row and column axes so
  // gate/up rows align 1:1 with down columns (hidden neuron axis) and gate/up columns
  // align 1:1 with down rows (model-dimension axis). Contiguous row bands coalesce into
  // ~4-4.5 KiB reads without pulling wasted inter-row gaps.
  const rowIndices =
    params.rowIndices && params.rowIndices.length > 0
      ? params.rowIndices.filter((r) => r >= 0 && r < totalRows).slice(0, actualRows)
      : selectBandIndices(totalRows, actualRows, Math.max(0, params.startRow ?? 0) % totalRows);
  const colIndices =
    params.colIndices && params.colIndices.length > 0
      ? params.colIndices.filter((c) => c >= 0 && c < elemsPerRow).slice(0, actualCols)
      : selectBandIndices(elemsPerRow, actualCols, Math.max(0, params.startCol ?? 0) % elemsPerRow);
  if (rowIndices.length === 0 || colIndices.length === 0) return out;
  const firstCol = colIndices[0];
  const lastCol = colIndices[colIndices.length - 1];

  // Block-aligned absolute element/byte span of one sampled row's [firstCol..lastCol].
  // Elements are a contiguous stream in the slice, so element->byte mapping is global
  // (blocks may span row boundaries for block-quantized dtypes).
  const rowSpan = (r: number): { byteStart: number; byteEnd: number; alignedCol: number; decodeElems: number } => {
    const rowElemStart = r * elemsPerRow;
    const alignedAbs = Math.floor((rowElemStart + firstCol) / blockElems) * blockElems;
    const byteStart = (alignedAbs / blockElems) * blockBytes;
    const decodeElems = rowElemStart + lastCol - alignedAbs + 1;
    return {
      byteStart,
      byteEnd: byteStart + Math.ceil(decodeElems / blockElems) * blockBytes,
      alignedCol: alignedAbs - rowElemStart,
      decodeElems,
    };
  };

  // row slot lookup (rowIndices are ascending & unique when actualRows < totalRows)
  const rowSlot = new Map<number, number>();
  rowIndices.forEach((r, i) => rowSlot.set(r, i));

  // Decode only the quantization blocks touched by colIndices instead of decoding
  // every element across the full row span.
  const decodeRowFromSpan = (buf: Uint8Array, spanByteStart: number, rowIdx: number): void => {
    const slot = rowSlot.get(rowIdx) ?? 0;
    const rowElemStart = rowIdx * elemsPerRow;
    let lastBlkIdx = -1;
    let lastDecoded: Float32Array | null = null;
    for (let ci = 0; ci < colIndices.length; ci++) {
      const absElem = rowElemStart + colIndices[ci];
      const blkIdx = Math.floor(absElem / blockElems);
      if (blkIdx !== lastBlkIdx) {
        lastBlkIdx = blkIdx;
        const bufOff = blkIdx * blockBytes - spanByteStart;
        if (bufOff >= 0 && bufOff + blockBytes <= buf.byteLength) {
          const blkSlice = buf.subarray(bufOff, bufOff + blockBytes);
          lastDecoded = decodeProbeRowSlice(blkSlice, tensor.dtype, blockElems);
        } else {
          lastDecoded = null;
        }
      }
      if (lastDecoded) {
        const v = lastDecoded[absElem - blkIdx * blockElems];
        if (v !== undefined) out[slot * wantCols + ci] = v;
      }
    }
  };

  // Coalesce sampled rows only when the inter-row gap is <= 4 KiB so contiguous rows
  // within each band merge into a single compact read while inter-band gaps are skipped.
  const MAX_COALESCE_GAP_BYTES = 4 * 1024;
  const rowByteStart = (r: number): number => baseRelByteOffset + rowSpan(r).byteStart;
  const rowByteEnd = (r: number): number => baseRelByteOffset + rowSpan(r).byteEnd;

  let gi = 0;
  while (gi < rowIndices.length) {
    const groupStart = rowByteStart(rowIndices[gi]);
    let gj = gi;
    while (
      gj + 1 < rowIndices.length &&
      rowByteStart(rowIndices[gj + 1]) - rowByteEnd(rowIndices[gj]) <= MAX_COALESCE_GAP_BYTES
    ) {
      gj++;
    }
    const groupEnd = rowByteEnd(rowIndices[gj]);
    const byteLen = Math.max(0, Math.min(groupEnd, baseRelByteOffset + sliceByteLength) - groupStart);
    if (byteLen > 0) {
      const buf = await readRange(groupStart, byteLen);
      for (let k = gi; k <= gj; k++) decodeRowFromSpan(buf, groupStart - baseRelByteOffset, rowIndices[k]);
    }
    gi = gj + 1;
  }

  return out;
}

function hasExpertProjectionOverlay(
  layer: MoELayerRecord,
  projection: MoEProjectionKey,
  expertIndex: number,
  options?: {
    expertSliceOverlays?: Map<string, Uint8Array>;
    layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
    rawOverlays?: Map<string, Uint8Array>;
  },
): boolean {
  if (!options) return false;
  const { expertSliceOverlays, layerBinaryOverrides, rawOverlays } = options;
  if (
    (!expertSliceOverlays || expertSliceOverlays.size === 0) &&
    (!layerBinaryOverrides || layerBinaryOverrides.size === 0) &&
    (!rawOverlays || rawOverlays.size === 0)
  ) {
    return false;
  }
  const resolved = resolveMoEProjectionTensor(layer, projection, expertIndex);
  if (!resolved) return false;
  const { tensor } = resolved;
  const sliceKey = makeExpertSliceKey(tensor.name, expertIndex);
  return Boolean(
    expertSliceOverlays?.get(sliceKey) ||
      layerBinaryOverrides?.get(tensor.name) ||
      rawOverlays?.get(tensor.name),
  );
}

async function readFastExpertHeadFloats(
  layer: MoELayerRecord,
  projection: MoEProjectionKey,
  expertIndex: number,
  options?: {
    ignoreOverlays?: boolean;
    expertSliceOverlays?: Map<string, Uint8Array>;
    layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
    rawOverlays?: Map<string, Uint8Array>;
  },
): Promise<Float32Array> {
  const resolved = resolveMoEProjectionTensor(layer, projection, expertIndex);
  if (!resolved) return new Float32Array(PROBE_WEIGHT_COUNT);
  const { tensor, isPacked } = resolved;
  const range = getExpertSliceByteRange(tensor, expertIndex, isPacked ? layer.expertCount : 1);

  const wantRows = projection === 'down' ? PROBE_DIM : PROBE_HIDDEN;
  const wantCols = projection === 'down' ? PROBE_HIDDEN : PROBE_DIM;
  const shape2D =
    isPacked && tensor.logicalShape.length >= 3
      ? [tensor.logicalShape[1], tensor.logicalShape[2]]
      : tensor.logicalShape.length >= 2
        ? [tensor.logicalShape[0], tensor.logicalShape[1]]
        : projection === 'down'
          ? layer.expertDownShape
          : projection === 'up'
            ? layer.expertUpShape
            : layer.expertGateShape;

  const sliceKey = makeExpertSliceKey(tensor.name, expertIndex);
  const sparse = !options?.ignoreOverlays ? options?.expertSliceOverlays?.get(sliceKey) : undefined;
  const layerOver = !options?.ignoreOverlays ? options?.layerBinaryOverrides?.get(tensor.name) : undefined;
  const rawOver = !options?.ignoreOverlays ? options?.rawOverlays?.get(tensor.name) : undefined;

  if (!sparse && !layerOver && !rawOver && !tensor.rawBytes && !tensor.source) {
    throw new TensorDataUnavailableError(
      tensor.name,
      `Raw weight bytes or streaming source unavailable for MoE expert L${layer.layerIndex}:E${expertIndex} (${projection}).`,
    );
  }

  return readRowStridedMatrixHead({
    tensor,
    baseRelByteOffset: sparse ? 0 : range.relativeByteOffset,
    sliceByteLength: sparse ? sparse.byteLength : range.byteLength,
    rawShapeRows: shape2D[0] ?? wantRows,
    rawShapeCols: shape2D[1] ?? wantCols,
    wantRows,
    wantCols,
    readRange: async (relStart, byteLen) => {
      if (sparse) {
        return sparse.subarray(relStart, Math.min(sparse.byteLength, relStart + byteLen));
      }
      if (layerOver) {
        return readHeadSliceFromSegments(layerOver, relStart, byteLen);
      }
      if (rawOver && rawOver.byteLength >= relStart + byteLen) {
        return rawOver.subarray(relStart, relStart + byteLen);
      }
      if (tensor.rawBytes && tensor.rawBytes.byteLength >= relStart + byteLen) {
        return tensor.rawBytes.subarray(relStart, relStart + byteLen);
      }
      if (tensor.source) {
        const absStart = tensor.byteOffset + relStart;
        return tensor.source.readSlice(absStart, absStart + byteLen);
      }
      throw new TensorDataUnavailableError(
        tensor.name,
        `Requested slice [${relStart}..${relStart + byteLen}) exceeds available bytes.`,
      );
    },
  });
}

async function readDenseLayerHeadFloats(
  tensor: TensorRecord | undefined,
  projection: 'gate' | 'up' | 'down' = 'gate',
  clusterOffset = 0,
): Promise<Float32Array> {
  if (!tensor) return new Float32Array(PROBE_WEIGHT_COUNT);
  if (!tensor.rawBytes && !tensor.source) {
    throw new TensorDataUnavailableError(
      tensor.name,
      `Raw weight bytes or streaming source unavailable for dense projection ${projection}.`,
    );
  }

  const wantRows = projection === 'down' ? PROBE_DIM : PROBE_HIDDEN;
  const wantCols = projection === 'down' ? PROBE_HIDDEN : PROBE_DIM;
  const rawShapeRows = tensor.logicalShape.length >= 2 ? tensor.logicalShape[0] : wantRows;
  const rawShapeCols = tensor.logicalShape.length >= 2 ? tensor.logicalShape[1] : wantCols;
  const elemsPerRow = tensor.dtype === 'U8' ? rawShapeCols * 2 : rawShapeCols;

  const startRow =
    projection === 'down'
      ? 0
      : (clusterOffset * wantRows) % Math.max(1, rawShapeRows - wantRows + 1);
  const startCol =
    projection === 'down'
      ? (clusterOffset * wantCols) % Math.max(1, elemsPerRow - wantCols + 1)
      : 0;

  return readRowStridedMatrixHead({
    tensor,
    baseRelByteOffset: 0,
    sliceByteLength: tensor.byteLength,
    rawShapeRows,
    rawShapeCols,
    wantRows,
    wantCols,
    startRow,
    startCol,
    readRange: async (relStart, byteLen) => {
      if (tensor.rawBytes && tensor.rawBytes.byteLength >= relStart + byteLen) {
        return tensor.rawBytes.subarray(relStart, relStart + byteLen);
      }
      if (tensor.source) {
        const absStart = tensor.byteOffset + relStart;
        return tensor.source.readSlice(absStart, absStart + byteLen);
      }
      throw new TensorDataUnavailableError(
        tensor.name,
        `Requested dense slice [${relStart}..${relStart + byteLen}) exceeds available bytes.`,
      );
    },
  });
}

function findDenseLayerTensors(
  model: UnifiedModel,
  layerIndex: number,
): { gate?: TensorRecord; up?: TensorRecord; down?: TensorRecord } {
  const prefix = `blk.${layerIndex}.`;
  let gate: TensorRecord | undefined;
  let up: TensorRecord | undefined;
  let down: TensorRecord | undefined;
  for (const t of model.tensors) {
    if (!t.name.startsWith(prefix)) continue;
    const rest = t.name.slice(prefix.length);
    if (rest === 'ffn_gate.weight' || rest === 'mlp.gate_proj.weight') gate = t;
    else if (rest === 'ffn_up.weight' || rest === 'mlp.up_proj.weight') up = t;
    else if (rest === 'ffn_down.weight' || rest === 'mlp.down_proj.weight') down = t;
  }
  return { gate, up, down };
}

function computeCosineSimilarity(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < n; i++) {
    const av = Number.isFinite(a[i]) ? a[i] : 0;
    const bv = Number.isFinite(b[i]) ? b[i] : 0;
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  const denom = Math.sqrt(normA * normB);
  if (denom < 1e-12) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

function computeStd(arr: Float32Array): number {
  if (arr.length === 0) return 0;
  let mean = 0;
  for (let i = 0; i < arr.length; i++) mean += arr[i];
  mean /= arr.length;
  let v = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - mean;
    v += d * d;
  }
  return Math.sqrt(v / arr.length);
}

function vectorRms(v: ArrayLike<number>): number {
  if (v.length === 0) return 0;
  let sq = 0;
  for (let i = 0; i < v.length; i++) {
    const x = Number.isFinite(v[i]) ? v[i] : 0;
    sq += x * x;
  }
  return Math.sqrt(sq / v.length);
}

function vectorCosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  let dot = 0;
  let sqA = 0;
  let sqB = 0;
  for (let i = 0; i < n; i++) {
    const av = Number.isFinite(a[i]) ? a[i] : 0;
    const bv = Number.isFinite(b[i]) ? b[i] : 0;
    dot += av * bv;
    sqA += av * av;
    sqB += bv * bv;
  }
  const denom = Math.sqrt(sqA * sqB);
  return denom > 1e-12 ? Math.max(-1, Math.min(1, dot / denom)) : 0;
}

function flattenMatrix(mat: number[][]): Float32Array {
  const rows = mat.length;
  const cols = rows > 0 ? mat[0].length : 0;
  const out = new Float32Array(rows * cols);
  let idx = 0;
  for (let r = 0; r < rows; r++) {
    const row = mat[r];
    for (let c = 0; c < cols; c++) out[idx++] = row[c];
  }
  return out;
}

async function resolveAuthenticLayerReport(params: {
  activeModel: UnifiedModel;
  targetLayer: MoELayerRecord;
  baselineLabel?: string;
  baselineModel: UnifiedModel | null;
  modifiedExperts?: Map<string, MoEExpertStatus>;
  byotTelemetry?: ByotTelemetry | null;
  evalReceipt?: VerifiedEvalReceipt | null;
  sidecarBlobs?: Map<string, Uint8Array | ByteSliceSource>;
  t0: number;
}): Promise<LayerKLEvaluationReport | null> {
  const {
    activeModel,
    targetLayer,
    baselineLabel,
    baselineModel,
    modifiedExperts,
    byotTelemetry,
    evalReceipt,
    sidecarBlobs,
    t0,
  } = params;

  const layerIndex = targetLayer.layerIndex;
  const expertCount = targetLayer.expertCount;
  const byotPaired = byotTelemetry ? byotPairedActivationsForLayer(byotTelemetry, layerIndex) : [];
  const receiptIdentityVerified =
    evalReceipt?.identityAvailable === true && evalReceipt?.identityPassed === true;
  const receiptLayer = receiptIdentityVerified
    ? evalReceipt.layerTelemetry.find((l) => l.layerIndex === layerIndex) ?? null
    : null;

  if (byotPaired.length === 0 && !receiptLayer) return null;

  const metricByExpert = new Map<number, ByotExpertActivationMetric>();
  const diagnosticWarnings: string[] = [];
  let tokenCount = 0;
  let featureDim = targetLayer.expertGateShape[1] || 0;
  let evidenceSource: 'byot_v2' | 'eval_receipt' = byotPaired.length > 0 ? 'byot_v2' : 'eval_receipt';

  // 1. Ingest BYOT v2 pairedActivations (per-expert metrics, inline samples, or binary blobs)
  for (const record of byotPaired) {
    if (record.expertMetrics && record.expertMetrics.length > 0) {
      for (const m of record.expertMetrics) {
        metricByExpert.set(m.expertIndex, m);
        tokenCount += m.routedTokens;
      }
      continue;
    }

    let candFlat: Float32Array | null = null;
    let baseFlat: Float32Array | null = null;
    if (record.samples) {
      candFlat = flattenMatrix(record.samples);
      tokenCount = Math.max(tokenCount, record.samples.length);
      featureDim = record.samples[0]?.length ?? featureDim;
    } else if (record.blobRef && sidecarBlobs) {
      const resolved = await resolveByotBinaryBlob(record.blobRef, sidecarBlobs);
      candFlat = resolved.values instanceof Float32Array ? resolved.values : Float32Array.from(resolved.values);
      tokenCount = Math.max(tokenCount, resolved.shape[0] ?? 1);
      featureDim = resolved.shape[1] ?? featureDim;
    }

    if (record.baselineSamples) {
      baseFlat = flattenMatrix(record.baselineSamples);
    } else if (record.baselineBlobRef && sidecarBlobs) {
      const resolved = await resolveByotBinaryBlob(record.baselineBlobRef, sidecarBlobs);
      baseFlat = resolved.values instanceof Float32Array ? resolved.values : Float32Array.from(resolved.values);
    }

    if (candFlat && candFlat.length > 0) {
      if (!baseFlat || baseFlat.length !== candFlat.length) {
        const warning =
          `BYOT v2 unpaired or length-mismatched activation rejected for layer ${layerIndex} (${record.tensorName}): ` +
          `candidate length=${candFlat.length}, baseline=${baseFlat ? `length ${baseFlat.length}` : 'missing'}. ` +
          `Refusing to compare candidate activations against themselves.`;
        diagnosticWarnings.push(warning);
        console.warn(`[WeightLab] ${warning}`);
        continue;
      }
      const refFlat = baseFlat;
      const baseRms = vectorRms(refFlat);
      const curRms = vectorRms(candFlat);
      const baseStd = Math.max(0.05, computeStd(refFlat));
      const temp = Math.max(0.14, baseStd * 1.35);
      const kl = computeKLAndJSDivergence(
        logitsToSoftmaxProb(refFlat, temp),
        logitsToSoftmaxProb(candFlat, temp),
      );
      const cos = vectorCosine(refFlat, candFlat);
      const baseHist = buildCompactHistogram(refFlat, baseStd);
      const expertHist = buildCompactHistogram(candFlat, baseStd);

      if (record.expertIndex !== undefined) {
        metricByExpert.set(record.expertIndex, {
          expertIndex: record.expertIndex,
          routedTokens: Math.max(1, tokenCount),
          meanOutputRms: curRms,
          baseOutputRms: baseRms,
          cosineSimilarity: cos,
          klForward: kl.klForward,
          klReverse: kl.klReverse,
          jsDivergence: kl.jsDivergence,
          baseHist,
          expertHist,
        });
      } else {
        // Layer-wide paired activation tensor: combine with REAP saliency/routedCounts if present.
        const reap = byotTelemetry ? byotReapForLayer(byotTelemetry, layerIndex) : null;
        for (let e = 0; e < expertCount; e++) {
          if (metricByExpert.has(e)) continue;
          const weightFactor = reap && e < reap.scores.length ? Math.max(0.1, reap.scores[e]) : 1.0;
          const routed = reap?.routedCounts && e < reap.routedCounts.length ? Math.round(reap.routedCounts[e]) : Math.max(1, tokenCount);
          const scaledKl = kl.klForward * (reap ? weightFactor : 1.0);
          metricByExpert.set(e, {
            expertIndex: e,
            routedTokens: routed,
            meanOutputRms: curRms,
            baseOutputRms: baseRms,
            cosineSimilarity: cos,
            klForward: scaledKl,
            klReverse: kl.klReverse * (reap ? weightFactor : 1.0),
            jsDivergence: Math.min(Math.LN2, kl.jsDivergence * (reap ? weightFactor : 1.0)),
            baseHist,
            expertHist,
          });
        }
      }
    }
  }

  // 2. Backfill from verified receipt layerTelemetry if present
  if (receiptLayer) {
    tokenCount = Math.max(tokenCount, receiptLayer.routedTokens);
    if (receiptLayer.expertMetrics) {
      for (const m of receiptLayer.expertMetrics) {
        if (!metricByExpert.has(m.expertIndex)) {
          metricByExpert.set(m.expertIndex, m);
        }
      }
    }
    const act = receiptLayer.activationSummary;
    for (let e = 0; e < expertCount; e++) {
      if (metricByExpert.has(e)) continue;
      const freq = receiptLayer.routingFrequencies?.[e] ?? 1 / Math.max(1, expertCount);
      metricByExpert.set(e, {
        expertIndex: e,
        routedTokens: Math.round(freq * receiptLayer.routedTokens),
        meanOutputRms: act.meanOutputRms,
        baseOutputRms: act.baseOutputRms,
        cosineSimilarity: act.meanCosineSimilarity,
        klForward: act.meanKlDivergence,
        klReverse: act.meanKlDivergence,
        jsDivergence: Math.min(Math.LN2, act.meanKlDivergence * 0.5),
      });
    }
  }

  if (metricByExpert.size === 0) {
    if (diagnosticWarnings.length > 0) {
      throw new ByotTelemetryError(diagnosticWarnings.join(' '));
    }
    return null;
  }

  // Fill any unrouted expert slots deterministically with zero-token baseline entries
  const fallbackMetrics: ExpertKLEvalMetric[] = [];
  let sumKL = 0;
  let maxKL = 0;
  let minKL = Infinity;

  const rawEntries: ByotExpertActivationMetric[] = [];
  for (let e = 0; e < expertCount; e++) {
    const m = metricByExpert.get(e) ?? {
      expertIndex: e,
      routedTokens: 0,
      meanOutputRms: 0,
      baseOutputRms: 0,
      cosineSimilarity: 1,
      klForward: 0,
      klReverse: 0,
      jsDivergence: 0,
    };
    rawEntries.push(m);
    sumKL += m.klForward;
    if (m.klForward > maxKL) maxKL = m.klForward;
    if (m.klForward < minKL) minKL = m.klForward;
  }
  const meanKL = rawEntries.length > 0 ? sumKL / rawEntries.length : 0;
  if (!Number.isFinite(minKL)) minKL = 0;

  let varKL = 0;
  for (const m of rawEntries) {
    const d = m.klForward - meanKL;
    varKL += d * d;
  }
  const stdKL = Math.sqrt(varKL / Math.max(1, rawEntries.length));
  const degradeCut = Math.max(0.28, meanKL + Math.max(0.08, stdKL * 1.15));
  const driftCut = Math.max(0.09, meanKL + Math.max(0.03, stdKL * 0.45));

  for (const m of rawEntries) {
    const eid = makeExpertIdKey(layerIndex, m.expertIndex);
    const status = modifiedExperts?.get(eid);
    const rmsRatio = m.baseOutputRms > 1e-8 ? m.meanOutputRms / m.baseOutputRms : (m.meanOutputRms > 1e-8 ? 2.0 : 1.0);
    const isCollapsed = status === 'ablated' || (m.routedTokens > 0 && (rmsRatio < 0.12 || m.meanOutputRms < 1e-7));
    const isExploding = rmsRatio > 2.35;

    const klScore = Math.exp(-m.klForward * 2.15) * 65;
    const cosScore = Math.max(0, (m.cosineSimilarity + 1) * 0.5) * 20;
    const rmsPenalty = Math.abs(Math.log(Math.max(0.05, Math.min(8, rmsRatio || 0.05))));
    const rmsScore = Math.exp(-rmsPenalty * 1.1) * 15;
    const performanceScore = Math.round(
      Math.max(0, Math.min(100, isCollapsed ? Math.min(12, klScore * 0.2) : klScore + cosScore + rmsScore)),
    );

    let grade: ExpertKLGrade;
    let reason: string;
    if (isCollapsed) {
      grade = 'degrading';
      reason = `Authentic telemetry: collapsed expert output (${m.routedTokens} tokens · RMS ${rmsRatio.toFixed(2)}× · D_KL ${m.klForward.toFixed(4)})`;
    } else if (isExploding || m.klForward >= degradeCut || m.cosineSimilarity < -0.25) {
      grade = 'degrading';
      reason = `Authentic telemetry: elevated activation drift (${m.routedTokens} tokens · D_KL ${m.klForward.toFixed(4)} · cos ${m.cosineSimilarity.toFixed(3)})`;
    } else if (m.klForward >= driftCut) {
      grade = 'drifting';
      reason = `Authentic telemetry: moderate drift (${m.routedTokens} tokens · D_KL ${m.klForward.toFixed(4)} · cos ${m.cosineSimilarity.toFixed(3)})`;
    } else if (m.klForward <= 0.02 && m.cosineSimilarity >= 0.92) {
      grade = 'optimal';
      reason = `Authentic telemetry: high-fidelity alignment (${m.routedTokens} tokens · D_KL ${m.klForward.toFixed(4)} · cos ${m.cosineSimilarity.toFixed(3)})`;
    } else {
      grade = 'aligned';
      reason = `Authentic telemetry: aligned activation profile (${m.routedTokens} tokens · D_KL ${m.klForward.toFixed(4)} · cos ${m.cosineSimilarity.toFixed(3)})`;
    }

    fallbackMetrics.push({
      layerIndex,
      expertIndex: m.expertIndex,
      rank: 1,
      klDivergence: Number(m.klForward.toFixed(6)),
      klReverse: Number(m.klReverse.toFixed(6)),
      jsDivergence: Number(m.jsDivergence.toFixed(6)),
      cosineSimilarity: Number(m.cosineSimilarity.toFixed(4)),
      rmsRatio: Number(rmsRatio.toFixed(4)),
      expertOutputRms: Number(m.meanOutputRms.toFixed(5)),
      baseOutputRms: Number(m.baseOutputRms.toFixed(5)),
      performanceScore,
      grade,
      isDegrading: grade === 'degrading',
      isModified: Boolean(status),
      status,
      reason,
      baseHist: m.baseHist ?? new Array(HIST_BINS).fill(0.1),
      expertHist: m.expertHist ?? new Array(HIST_BINS).fill(0.1),
    });
  }

  fallbackMetrics.sort((a, b) => {
    if (a.isDegrading !== b.isDegrading) return a.isDegrading ? 1 : -1;
    if (Math.abs(a.klDivergence - b.klDivergence) > 1e-6) return a.klDivergence - b.klDivergence;
    if (b.performanceScore !== a.performanceScore) return b.performanceScore - a.performanceScore;
    return a.expertIndex - b.expertIndex;
  });

  const expertByIndex = new Map<number, ExpertKLEvalMetric>();
  let degradingCount = 0;
  let driftingCount = 0;
  let optimalCount = 0;
  for (let i = 0; i < fallbackMetrics.length; i++) {
    fallbackMetrics[i].rank = i + 1;
    expertByIndex.set(fallbackMetrics[i].expertIndex, fallbackMetrics[i]);
    if (fallbackMetrics[i].grade === 'degrading') degradingCount++;
    else if (fallbackMetrics[i].grade === 'drifting') driftingCount++;
    else if (fallbackMetrics[i].grade === 'optimal') optimalCount++;
  }

  const datasetId =
    (byotTelemetry && isByotV2(byotTelemetry) ? byotTelemetry.provenance.dataset.datasetId : undefined) ??
    evalReceipt?.dataset ??
    'verified-cohort';
  const cfgSha =
    (byotTelemetry && isByotV2(byotTelemetry) ? byotTelemetry.provenance.checkpoint.configSha256 : undefined) ??
    evalReceipt?.checkpointProvenance?.candidate.configSha256 ??
    '';
  const provenanceSummary = `dataset=${datasetId}${cfgSha ? ` · configSha256=${cfgSha.slice(0, 12)}…` : ''}`;
  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const totalMatrixWeightsPerProjection = Math.max(
    1,
    (targetLayer.expertGateShape[0] || 1) * (targetLayer.expertGateShape[1] || 1),
  );

  return {
    modelFileName: activeModel.fileName,
    baselineLabel:
      baselineLabel ??
      (baselineModel ? baselineModel.fileName : `${datasetId} (Verified Sidecar Baseline)`),
    baselineMode: baselineModel && baselineModel.id !== activeModel.id ? 'same_arch_moe' : 'self_base',
    layerIndex,
    baselineLayerIndex: layerIndex,
    expertCount,
    evaluatedAt: Date.now(),
    durationMs: Math.max(1, Math.round(t1 - t0)),
    meanKL: Number(meanKL.toFixed(5)),
    maxKL: Number(maxKL.toFixed(5)),
    minKL: Number(minKL.toFixed(5)),
    degradingCount,
    driftingCount,
    optimalCount,
    bestExpertIndex: fallbackMetrics[0]?.expertIndex ?? 0,
    worstExpertIndex: fallbackMetrics[fallbackMetrics.length - 1]?.expertIndex ?? 0,
    probeConfig: {
      probeTokens: Math.max(1, tokenCount),
      probeDim: Math.max(1, featureDim),
      probeHidden: targetLayer.expertGateShape[0] || 0,
      weightsPerProjection: totalMatrixWeightsPerProjection,
      totalMatrixWeightsPerProjection,
      coveragePct: 100,
      isSyntheticStimulus: false,
      evidenceSource,
      provenanceSummary,
      ...(diagnosticWarnings.length > 0 ? { diagnosticWarnings } : {}),
      methodologyNote: `Authentic ${evidenceSource === 'byot_v2' ? 'BYOT v2 paired activations' : 'verified sidecar evaluation receipt'} (${provenanceSummary}, ${tokenCount.toLocaleString()} scored/routed token samples). No synthetic PRNG probes used.`,
    },
    experts: fallbackMetrics,
    expertByIndex,
  };
}

/**
 * Evaluates every expert in a selected MoE layer using authentic BYOT v2 `pairedActivations`
 * and/or verified sidecar evaluation receipts (`weightlab.expert-eval-report.v1`).
 *
 * Synthetic 32×16 PRNG+sine probe scoring is gated OFF by default (`allowSyntheticFallback = false`)
 * and throws `AuthenticTelemetryRequiredError` unless explicitly opted in.
 */
export async function evaluateLayerExpertsKL(params: {
  activeModel: UnifiedModel;
  moeArch: MoEArchitectureInfo;
  layerIndex: number;
  baselineModel: UnifiedModel | null;
  baselineLabel?: string;
  modifiedExperts?: Map<string, MoEExpertStatus>;
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
  byotTelemetry?: ByotTelemetry | null;
  evalReceipt?: VerifiedEvalReceipt | null;
  sidecarBlobs?: Map<string, Uint8Array | ByteSliceSource>;
  expectedCheckpointHashes?: Partial<ByotCheckpointProvenance> & { datasetSha256?: string };
  allowSyntheticFallback?: boolean;
}): Promise<LayerKLEvaluationReport> {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const {
    activeModel,
    moeArch,
    layerIndex,
    baselineModel,
    modifiedExperts,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
    byotTelemetry,
    evalReceipt,
    sidecarBlobs,
    expectedCheckpointHashes,
    allowSyntheticFallback = false,
  } = params;

  const targetLayer =
    moeArch.layers.find((l) => l.layerIndex === layerIndex) ?? moeArch.layers[0];
  if (!targetLayer) {
    throw new Error(`No MoE layer found for index ${layerIndex}`);
  }

  // Fail closed immediately if caller supplies expected SHA-256 provenance and artifact mismatches.
  if (expectedCheckpointHashes) {
    if (byotTelemetry) {
      verifyByotProvenance(byotTelemetry, {
        configSha256: expectedCheckpointHashes.configSha256,
        shardIndexSha256: expectedCheckpointHashes.shardIndexSha256,
        datasetSha256: expectedCheckpointHashes.datasetSha256,
        shardHashes: expectedCheckpointHashes.shardHashes,
      });
    }
    if (evalReceipt) {
      verifyCheckpointProvenanceMatch(evalReceipt, {
        configSha256: expectedCheckpointHashes.configSha256,
        shardIndexSha256: expectedCheckpointHashes.shardIndexSha256,
        datasetSha256: expectedCheckpointHashes.datasetSha256,
      });
    }
  }

  // Primary authentic evaluation path: BYOT v2 pairedActivations / verified evaluation receipt.
  const authenticReport = await resolveAuthenticLayerReport({
    activeModel,
    targetLayer,
    baselineLabel: params.baselineLabel,
    baselineModel,
    modifiedExperts,
    byotTelemetry,
    evalReceipt,
    sidecarBlobs,
    t0,
  });
  if (authenticReport) {
    return authenticReport;
  }

  if (!allowSyntheticFallback) {
    const cmd = buildSidecarCommand({ checkpointName: activeModel.fileName });
    throw new AuthenticTelemetryRequiredError(
      `Authentic BYOT v2 pairedActivations or a verified evaluation receipt is required for blk.${targetLayer.layerIndex}. Synthetic 32×16 probe scoring is disabled by default.`,
      cmd,
      targetLayer.layerIndex,
    );
  }

  const probeX = buildDeterministicProbeInputs(targetLayer.layerIndex);
  const expertCount = targetLayer.expertCount;

  // Determine baseline mode and aligned baseline layer
  let baselineMode: 'self_base' | 'same_arch_moe' | 'cross_arch_dense' = 'self_base';
  let baselineLayerIndex = targetLayer.layerIndex;
  let baselineMoELayer: MoELayerRecord | null = null;
  let denseBaselineOutput: { outputs: Float32Array; rms: number; std: number; prob: Float32Array; hist: number[] } | null = null;

  if (baselineModel && baselineModel.id !== activeModel.id) {
    const baseMoE = extractMoEArchitecture(baselineModel);
    if (baseMoE && baseMoE.layers.length > 0) {
      baselineMode = 'same_arch_moe';
      const rel = targetLayer.layerIndex / Math.max(1, moeArch.layerCount - 1);
      const mappedIdx = Math.round(rel * Math.max(0, baseMoE.layers.length - 1));
      baselineMoELayer = baseMoE.layers[mappedIdx] ?? baseMoE.layers[0];
      baselineLayerIndex = baselineMoELayer.layerIndex;
    } else {
      baselineMode = 'cross_arch_dense';
      const baseSummary = extractModelStructuralSummary(baselineModel);
      const baseLayers = Math.max(1, baseSummary.layerCount);
      const rel = targetLayer.layerIndex / Math.max(1, moeArch.layerCount - 1);
      baselineLayerIndex = Math.round(rel * Math.max(0, baseLayers - 1));
      const denseTensors = findDenseLayerTensors(baselineModel, baselineLayerIndex);
      const [gW, uW, dW] = await Promise.all([
        readDenseLayerHeadFloats(denseTensors.gate, 'gate', 0),
        readDenseLayerHeadFloats(denseTensors.up, 'up', 0),
        readDenseLayerHeadFloats(denseTensors.down, 'down', 0),
      ]);
      const denseRes = runProbeSwiGLU(probeX, gW, uW, dW);
      const std = Math.max(0.05, computeStd(denseRes.outputs));
      const temp = Math.max(0.14, std * 1.35);
      denseBaselineOutput = {
        outputs: denseRes.outputs,
        rms: denseRes.rms,
        std,
        prob: logitsToSoftmaxProb(denseRes.outputs, temp),
        hist: buildCompactHistogram(denseRes.outputs, std),
      };
    }
  }

  interface RawEvalItem {
    expertIndex: number;
    klForward: number;
    klReverse: number;
    jsDivergence: number;
    cosineSimilarity: number;
    rmsRatio: number;
    expertOutputRms: number;
    baseOutputRms: number;
    hasNonFinite: boolean;
    isModified: boolean;
    status?: MoEExpertStatus;
    baseHist: number[];
    expertHist: number[];
  }

  const rawItems: RawEvalItem[] = new Array(expertCount);

  // Batch in groups of 16 so disk reads overlap cleanly without thrashing
  const BATCH = 16;
  for (let start = 0; start < expertCount; start += BATCH) {
    const end = Math.min(expertCount, start + BATCH);
    const jobs: Promise<void>[] = [];
    for (let e = start; e < end; e++) {
      jobs.push(
        (async () => {
          const [curG, curU, curD] = await Promise.all([
            readFastExpertHeadFloats(targetLayer, 'gate', e, {
              expertSliceOverlays,
              layerBinaryOverrides,
              rawOverlays,
            }),
            readFastExpertHeadFloats(targetLayer, 'up', e, {
              expertSliceOverlays,
              layerBinaryOverrides,
              rawOverlays,
            }),
            readFastExpertHeadFloats(targetLayer, 'down', e, {
              expertSliceOverlays,
              layerBinaryOverrides,
              rawOverlays,
            }),
          ]);
          const curRes = runProbeSwiGLU(probeX, curG, curU, curD);

          let baseOutputs: Float32Array;
          let baseRms: number;
          let baseStd: number;
          let baseProb: Float32Array;
          let baseHist: number[];

          if (baselineMode === 'cross_arch_dense' && denseBaselineOutput) {
            baseOutputs = denseBaselineOutput.outputs;
            baseRms = denseBaselineOutput.rms;
            baseStd = denseBaselineOutput.std;
            baseProb = denseBaselineOutput.prob;
            baseHist = denseBaselineOutput.hist;
          } else if (baselineMode === 'self_base') {
            const overlayOpts = { expertSliceOverlays, layerBinaryOverrides, rawOverlays };
            const hasGateOverlay = hasExpertProjectionOverlay(targetLayer, 'gate', e, overlayOpts);
            const hasUpOverlay = hasExpertProjectionOverlay(targetLayer, 'up', e, overlayOpts);
            const hasDownOverlay = hasExpertProjectionOverlay(targetLayer, 'down', e, overlayOpts);

            let bRes = curRes;
            if (hasGateOverlay || hasUpOverlay || hasDownOverlay) {
              const [bG, bU, bD] = await Promise.all([
                hasGateOverlay
                  ? readFastExpertHeadFloats(targetLayer, 'gate', e, { ignoreOverlays: true })
                  : Promise.resolve(curG),
                hasUpOverlay
                  ? readFastExpertHeadFloats(targetLayer, 'up', e, { ignoreOverlays: true })
                  : Promise.resolve(curU),
                hasDownOverlay
                  ? readFastExpertHeadFloats(targetLayer, 'down', e, { ignoreOverlays: true })
                  : Promise.resolve(curD),
              ]);
              bRes = runProbeSwiGLU(probeX, bG, bU, bD);
            }
            baseOutputs = bRes.outputs;
            baseRms = bRes.rms;
            baseStd = Math.max(0.05, computeStd(baseOutputs));
            const temp = Math.max(0.14, baseStd * 1.35);
            baseProb = logitsToSoftmaxProb(baseOutputs, temp);
            baseHist = buildCompactHistogram(baseOutputs, baseStd);
          } else {
            const baseLayer = baselineMode === 'same_arch_moe' && baselineMoELayer ? baselineMoELayer : targetLayer;
            const baseSlot = e % Math.max(1, baseLayer.expertCount);
            const [bG, bU, bD] = await Promise.all([
              readFastExpertHeadFloats(baseLayer, 'gate', baseSlot, { ignoreOverlays: true }),
              readFastExpertHeadFloats(baseLayer, 'up', baseSlot, { ignoreOverlays: true }),
              readFastExpertHeadFloats(baseLayer, 'down', baseSlot, { ignoreOverlays: true }),
            ]);
            const bRes = runProbeSwiGLU(probeX, bG, bU, bD);
            baseOutputs = bRes.outputs;
            baseRms = bRes.rms;
            baseStd = Math.max(0.05, computeStd(baseOutputs));
            const temp = Math.max(0.14, baseStd * 1.35);
            baseProb = logitsToSoftmaxProb(baseOutputs, temp);
            baseHist = buildCompactHistogram(baseOutputs, baseStd);
          }

          const temp = Math.max(0.14, baseStd * 1.35);
          const curProb = logitsToSoftmaxProb(curRes.outputs, temp);
          const kl = computeKLAndJSDivergence(baseProb, curProb);
          const cos = computeCosineSimilarity(baseOutputs, curRes.outputs);
          const rmsRatio = baseRms > 1e-8 ? curRes.rms / baseRms : curRes.rms > 1e-8 ? 2.0 : 1.0;

          const eid = makeExpertIdKey(targetLayer.layerIndex, e);
          const status = modifiedExperts?.get(eid);

          rawItems[e] = {
            expertIndex: e,
            klForward: kl.klForward,
            klReverse: kl.klReverse,
            jsDivergence: kl.jsDivergence,
            cosineSimilarity: cos,
            rmsRatio,
            expertOutputRms: curRes.rms,
            baseOutputRms: baseRms,
            hasNonFinite: curRes.hasNonFinite,
            isModified: Boolean(status),
            status,
            baseHist,
            expertHist: buildCompactHistogram(curRes.outputs, baseStd),
          };
        })(),
      );
    }
    await Promise.all(jobs);
  }

  // Layer-wide KL statistics for adaptive cross-model grading
  let sumKL = 0;
  let maxKL = 0;
  let minKL = Infinity;
  for (const item of rawItems) {
    sumKL += item.klForward;
    if (item.klForward > maxKL) maxKL = item.klForward;
    if (item.klForward < minKL) minKL = item.klForward;
  }
  const meanKL = rawItems.length > 0 ? sumKL / rawItems.length : 0;
  if (!Number.isFinite(minKL)) minKL = 0;

  let varKL = 0;
  for (const item of rawItems) {
    const d = item.klForward - meanKL;
    varKL += d * d;
  }
  const stdKL = Math.sqrt(varKL / Math.max(1, rawItems.length));

  const metrics: ExpertKLEvalMetric[] = rawItems.map((item) => {
    const isCollapsed = item.status === 'ablated' || item.rmsRatio < 0.12 || item.expertOutputRms < 1e-7;
    const isExploding = item.hasNonFinite || item.rmsRatio > 2.35;

    // Performance score 0..100: combines low KL, positive cosine similarity, and stable RMS ratio
    const klScore = Math.exp(-item.klForward * 2.15) * 65;
    const cosScore = Math.max(0, (item.cosineSimilarity + 1) * 0.5) * 20;
    const rmsPenalty = Math.abs(Math.log(Math.max(0.05, Math.min(8, item.rmsRatio || 0.05))));
    const rmsScore = Math.exp(-rmsPenalty * 1.1) * 15;
    let performanceScore = Math.round(
      Math.max(0, Math.min(100, isCollapsed || item.hasNonFinite ? Math.min(12, klScore * 0.2) : klScore + cosScore + rmsScore)),
    );
    if (baselineMode === 'self_base' && item.klForward < 1e-6 && !item.isModified) {
      performanceScore = 100;
    }

    let grade: ExpertKLGrade;
    let reason: string;

    if (item.hasNonFinite) {
      grade = 'degrading';
      reason = 'Non-finite NaN/Inf weights corrupting expert output distribution';
    } else if (isCollapsed) {
      grade = 'degrading';
      reason = `Collapsed / ablated output distribution (RMS ${item.rmsRatio.toFixed(2)}× baseline · D_KL ${item.klForward.toFixed(3)})`;
    } else if (isExploding) {
      grade = 'degrading';
      reason = `Output energy spike (${item.rmsRatio.toFixed(2)}× baseline RMS · D_KL ${item.klForward.toFixed(3)})`;
    } else if (baselineMode === 'self_base') {
      if (item.klForward <= 1e-5) {
        grade = 'optimal';
        reason = 'Bit-identical distribution to original baseline checkpoint';
      } else if (item.klForward <= 0.09 && item.rmsRatio >= 0.72 && item.rmsRatio <= 1.38) {
        grade = 'aligned';
        reason = `Controlled weight delta (D_KL ${item.klForward.toFixed(4)} · cos ${item.cosineSimilarity.toFixed(2)})`;
      } else if (item.klForward <= 0.28) {
        grade = 'drifting';
        reason = `Noticeable distribution shift vs original base (D_KL ${item.klForward.toFixed(3)})`;
      } else {
        grade = 'degrading';
        reason = `High KL divergence vs baseline (D_KL ${item.klForward.toFixed(3)} · RMS ${item.rmsRatio.toFixed(2)}×)`;
      }
    } else {
      const degradeCut = Math.max(0.32, meanKL + Math.max(0.08, stdKL * 1.15));
      const driftCut = meanKL + Math.max(0.03, stdKL * 0.45);
      const optimalCut = Math.max(0.04, meanKL - stdKL * 0.55);

      if (item.klForward >= degradeCut || item.cosineSimilarity < -0.28) {
        grade = 'degrading';
        reason = `Severe distribution drift vs baseline (D_KL ${item.klForward.toFixed(3)} · cos ${item.cosineSimilarity.toFixed(2)})`;
      } else if (item.klForward >= driftCut) {
        grade = 'drifting';
        reason = `Elevated KL divergence above layer mean (${meanKL.toFixed(3)})`;
      } else if (item.klForward <= optimalCut && item.cosineSimilarity >= 0.05) {
        grade = 'optimal';
        reason = `Top baseline alignment (D_KL ${item.klForward.toFixed(3)} · cos ${item.cosineSimilarity.toFixed(2)})`;
      } else {
        grade = 'aligned';
        reason = `Healthy alignment near baseline layer distribution`;
      }
    }

    return {
      layerIndex: targetLayer.layerIndex,
      expertIndex: item.expertIndex,
      rank: 1,
      klDivergence: Number(item.klForward.toFixed(6)),
      klReverse: Number(item.klReverse.toFixed(6)),
      jsDivergence: Number(item.jsDivergence.toFixed(6)),
      cosineSimilarity: Number(item.cosineSimilarity.toFixed(4)),
      rmsRatio: Number(item.rmsRatio.toFixed(4)),
      expertOutputRms: Number(item.expertOutputRms.toFixed(5)),
      baseOutputRms: Number(item.baseOutputRms.toFixed(5)),
      performanceScore,
      grade,
      isDegrading: grade === 'degrading',
      isModified: item.isModified,
      status: item.status,
      reason,
      baseHist: item.baseHist,
      expertHist: item.expertHist,
    };
  });

  // Sort best-to-worst (lowest KL / highest performanceScore first) to assign ranks 1..N
  metrics.sort((a, b) => {
    if (a.isDegrading !== b.isDegrading) return a.isDegrading ? 1 : -1;
    if (Math.abs(a.klDivergence - b.klDivergence) > 1e-6) return a.klDivergence - b.klDivergence;
    if (b.performanceScore !== a.performanceScore) return b.performanceScore - a.performanceScore;
    return a.expertIndex - b.expertIndex;
  });

  const expertByIndex = new Map<number, ExpertKLEvalMetric>();
  let degradingCount = 0;
  let driftingCount = 0;
  let optimalCount = 0;
  for (let i = 0; i < metrics.length; i++) {
    metrics[i].rank = i + 1;
    expertByIndex.set(metrics[i].expertIndex, metrics[i]);
    if (metrics[i].grade === 'degrading') degradingCount++;
    else if (metrics[i].grade === 'drifting') driftingCount++;
    else if (metrics[i].grade === 'optimal') optimalCount++;
  }

  const bestExpertIndex = metrics[0]?.expertIndex ?? 0;
  const worstExpertIndex = metrics[metrics.length - 1]?.expertIndex ?? 0;
  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const totalMatrixWeightsPerProjection = Math.max(
    1,
    (targetLayer.expertGateShape[0] || PROBE_HIDDEN) * (targetLayer.expertGateShape[1] || PROBE_DIM),
  );
  const coveragePct = Number(
    ((PROBE_WEIGHT_COUNT / totalMatrixWeightsPerProjection) * 100).toFixed(4),
  );

  return {
    modelFileName: activeModel.fileName,
    baselineLabel:
      params.baselineLabel ??
      (baselineModel ? baselineModel.fileName : `${activeModel.fileName} (Original Untouched Base)`),
    baselineMode,
    layerIndex: targetLayer.layerIndex,
    baselineLayerIndex,
    expertCount,
    evaluatedAt: Date.now(),
    durationMs: Math.max(1, Math.round(t1 - t0)),
    meanKL: Number(meanKL.toFixed(5)),
    maxKL: Number(maxKL.toFixed(5)),
    minKL: Number(minKL.toFixed(5)),
    degradingCount,
    driftingCount,
    optimalCount,
    bestExpertIndex,
    worstExpertIndex,
    probeConfig: {
      probeTokens: PROBE_TOKENS,
      probeDim: PROBE_DIM,
      probeHidden: PROBE_HIDDEN,
      weightsPerProjection: PROBE_WEIGHT_COUNT,
      totalMatrixWeightsPerProjection,
      coveragePct,
      isSyntheticStimulus: true,
      evidenceSource: 'synthetic_fallback',
      methodologyNote: `Submatrix SwiGLU probe over ${PROBE_TOKENS} synthetic PRNG+sine vectors and a ${PROBE_HIDDEN}×${PROBE_DIM} (${PROBE_WEIGHT_COUNT}-weight, ${coveragePct}% of ${totalMatrixWeightsPerProjection.toLocaleString()}) 4-band contiguous sample using shared hidden and model-dimension index sets across gate, up, and down projections — heuristic relative drift proxy, not a full-matrix token-corpus forward pass. Evidence class: synthetic (deterministic PRNG+sine probes through real weights; not calibrated token activations).`,
    },
    experts: metrics,
    expertByIndex,
  };
}

/** Alias matching specification naming (`evaluateLayerKL`). */
export const evaluateLayerKL = evaluateLayerExpertsKL;

// ============================================================================
// PART 2: STRUCTURAL COMPATIBILITY CHECKER & ARCHITECTURE SCORE (0-100)
// ============================================================================

export type CompatibilityVerdict =
  | 'direct_swap'
  | 'safe_interpolate'
  | 'subspace_bridge'
  | 'incompatible';

export interface LayerStructuralSpec {
  layerIndex: number;
  isMoE: boolean;
  expertCount: number; // 1 for dense FFN
  hasSwiGLU: boolean; // gate + up + down present
  hiddenDim: number;
  ffnDim: number; // per-expert FFN dim for MoE, or full FFN dim for Dense
  attnQDim: number;
  attnKVDim: number;
  gqaRatio: number;
  hasQKNorm: boolean;
  hasRouter: boolean;
  dtype: string;
  totalLayerBytes: number;
}

export interface ModelStructuralSummary {
  modelId: string;
  fileName: string;
  arch: string;
  isMoE: boolean;
  layerCount: number;
  expertsPerLayer: number;
  hiddenDim: number;
  ffnDim: number;
  attnQDim: number;
  attnKVDim: number;
  hasQKNorm: boolean;
  dtype: string;
  layers: LayerStructuralSpec[];
}

export interface ComponentCompatibilityGuide {
  component: 'FFN / Experts' | 'Attention QKV' | 'Norms & QK-Norm';
  verdict: CompatibilityVerdict;
  note: string;
}

export interface LayerCompatibilityResult {
  targetLayerIndex: number;
  compareLayerIndex: number;
  architectureScore: number; // 0..100
  verdict: CompatibilityVerdict;
  breakdown: {
    topologyScore: number; // max 25
    hiddenDimScore: number; // max 25
    ffnDimScore: number; // max 15
    attentionScore: number; // max 15
    precisionScore: number; // max 10
    depthAlignScore: number; // max 10
  };
  targetSpec: LayerStructuralSpec;
  compareSpec: LayerStructuralSpec;
  recommendedAction: string;
  recommendedBridge: CrossArchAlignmentMethod | 'exact_binary' | 'interpolate_blend' | 'none';
  recommendedAlpha: number;
  components: ComponentCompatibilityGuide[];
}

export interface ModelStructuralCompatibilityReport {
  activeModel: ModelStructuralSummary;
  compareModel: ModelStructuralSummary;
  overallScore: number; // 0..100
  verdict: CompatibilityVerdict;
  summaryHeadline: string;
  guidanceNotes: string[];
  directSwapLayers: number;
  safeInterpolateLayers: number;
  subspaceBridgeLayers: number;
  incompatibleLayers: number;
  averageBreakdown: {
    topologyScore: number;
    hiddenDimScore: number;
    ffnDimScore: number;
    attentionScore: number;
    precisionScore: number;
    depthAlignScore: number;
  };
  layers: LayerCompatibilityResult[];
}

function readMetaInt(model: UnifiedModel, suffix: string): number | null {
  for (const m of model.metadata) {
    if (m.isDeleted) continue;
    if (m.key === suffix || m.key.endsWith(`.${suffix}`)) {
      const v = Number(m.value);
      if (Number.isFinite(v) && v > 0) return Math.round(v);
    }
  }
  return null;
}

function quantFamily(dtype: string): 'fp4' | 'q4' | 'q6_q8' | 'float' | 'other' {
  const u = dtype.toUpperCase();
  if (u === 'NVFP4' || u === 'MXFP4' || u === 'FP4') return 'fp4';
  if (u.startsWith('Q4') || u.startsWith('IQ4')) return 'q4';
  if (u.startsWith('Q5') || u.startsWith('Q6') || u.startsWith('Q8')) return 'q6_q8';
  if (u === 'F32' || u === 'F16' || u === 'BF16') return 'float';
  return 'other';
}

/**
 * Extracts per-layer structural specifications for any model (Dense or MoE, GGUF or SafeTensors).
 */
export function extractModelStructuralSummary(model: UnifiedModel): ModelStructuralSummary {
  const metaExperts = readMetaInt(model, 'expert_count') ?? 1;
  const metaHidden = readMetaInt(model, 'embedding_length') ?? 0;
  const metaFfn = readMetaInt(model, 'expert_feed_forward_length') ?? readMetaInt(model, 'feed_forward_length') ?? 0;

  interface Bucket {
    gateExps?: TensorRecord;
    upExps?: TensorRecord;
    downExps?: TensorRecord;
    gateDense?: TensorRecord;
    upDense?: TensorRecord;
    downDense?: TensorRecord;
    router?: TensorRecord;
    attnQ?: TensorRecord;
    attnK?: TensorRecord;
    attnV?: TensorRecord;
    attnNorm?: TensorRecord;
    hasQKNorm: boolean;
    splitExpertIndices: Set<number>;
    totalBytes: number;
  }

  const buckets = new Map<number, Bucket>();
  const getBucket = (idx: number): Bucket => {
    let b = buckets.get(idx);
    if (!b) {
      b = { hasQKNorm: false, splitExpertIndices: new Set<number>(), totalBytes: 0 };
      buckets.set(idx, b);
    }
    return b;
  };

  for (const t of model.tensors) {
    const match = t.name.match(/^(?:blk|layers|model\.layers)\.(\d+)\.(.+)$/);
    if (!match) continue;
    const layerIdx = Number.parseInt(match[1], 10);
    const rest = match[2];
    const b = getBucket(layerIdx);
    b.totalBytes += t.byteLength;

    if (rest.includes('ffn_gate_exps') || rest.includes('experts.gate_proj')) b.gateExps = t;
    else if (rest.includes('ffn_up_exps') || rest.includes('experts.up_proj')) b.upExps = t;
    else if (rest.includes('ffn_down_exps') || rest.includes('experts.down_proj')) b.downExps = t;
    else if (rest === 'ffn_gate_inp.weight' || rest.includes('mlp.gate.weight')) b.router = t;
    else if (rest === 'ffn_gate.weight' || rest === 'mlp.gate_proj.weight') b.gateDense = t;
    else if (rest === 'ffn_up.weight' || rest === 'mlp.up_proj.weight') b.upDense = t;
    else if (rest === 'ffn_down.weight' || rest === 'mlp.down_proj.weight') b.downDense = t;
    else if (rest === 'attn_q.weight' || rest === 'self_attn.q_proj.weight') b.attnQ = t;
    else if (rest === 'attn_k.weight' || rest === 'self_attn.k_proj.weight') b.attnK = t;
    else if (rest === 'attn_v.weight' || rest === 'self_attn.v_proj.weight') b.attnV = t;
    else if (rest === 'attn_norm.weight' || rest === 'input_layernorm.weight') b.attnNorm = t;
    else if (rest.includes('attn_q_norm') || rest.includes('attn_k_norm') || rest.includes('q_norm') || rest.includes('k_norm')) {
      b.hasQKNorm = true;
    } else {
      const splitM = rest.match(/ffn_(gate|up|down)\.(\d+)\.weight/);
      if (splitM) {
        const eIdx = Number.parseInt(splitM[2], 10);
        b.splitExpertIndices.add(eIdx);
        if (splitM[1] === 'gate' && !b.gateDense) b.gateDense = t;
        if (splitM[1] === 'up' && !b.upDense) b.upDense = t;
        if (splitM[1] === 'down' && !b.downDense) b.downDense = t;
      }
    }
  }

  const sortedIndices = Array.from(buckets.keys()).sort((a, b) => a - b);
  const layers: LayerStructuralSpec[] = sortedIndices.map((layerIndex) => {
    const b = buckets.get(layerIndex)!;
    const isMoE = Boolean(b.gateExps || b.upExps || b.downExps || b.splitExpertIndices.size > 1);
    const expertCount = isMoE
      ? (b.gateExps && b.gateExps.logicalShape.length === 3
          ? b.gateExps.logicalShape[0]
          : b.splitExpertIndices.size > 1
            ? b.splitExpertIndices.size
            : Math.max(2, metaExperts))
      : 1;

    const gateRef = b.gateExps ?? b.gateDense;
    const upRef = b.upExps ?? b.upDense;
    const downRef = b.downExps ?? b.downDense;
    const hasSwiGLU = Boolean(gateRef && upRef && downRef);

    // Derive hiddenDim & ffnDim cleanly from tensor shapes
    let hiddenDim = metaHidden;
    let ffnDim = metaFfn;
    if (b.attnNorm && b.attnNorm.logicalShape.length >= 1) {
      hiddenDim = b.attnNorm.logicalShape[b.attnNorm.logicalShape.length - 1];
    } else if (b.attnQ && b.attnQ.logicalShape.length >= 2) {
      hiddenDim = b.attnQ.logicalShape[b.attnQ.logicalShape.length - 1];
    }

    if (gateRef) {
      const sh = gateRef.logicalShape;
      if (sh.length === 3) {
        // [E, ffn, hidden] or [E, hidden, ffn]
        const a = sh[1];
        const c = sh[2];
        if (hiddenDim > 0 && a === hiddenDim) {
          ffnDim = c;
        } else if (hiddenDim > 0 && c === hiddenDim) {
          ffnDim = a;
        } else {
          ffnDim = a;
          hiddenDim = hiddenDim || c;
        }
      } else if (sh.length >= 2) {
        const a = sh[sh.length - 2];
        const c = sh[sh.length - 1];
        if (hiddenDim > 0 && a === hiddenDim) {
          ffnDim = c;
        } else if (hiddenDim > 0 && c === hiddenDim) {
          ffnDim = a;
        } else {
          ffnDim = Math.max(a, c);
          hiddenDim = hiddenDim || Math.min(a, c);
        }
      }
    }

    if (hiddenDim <= 0) hiddenDim = 512;
    if (ffnDim <= 0) ffnDim = hiddenDim * 2;

    const attnQDim =
      b.attnQ && b.attnQ.logicalShape.length >= 2 ? b.attnQ.logicalShape[0] : hiddenDim;
    const attnKVDim =
      b.attnK && b.attnK.logicalShape.length >= 2 ? b.attnK.logicalShape[0] : attnQDim;
    const gqaRatio = attnKVDim > 0 ? Math.max(1, Math.round((attnQDim / attnKVDim) * 10) / 10) : 1;
    const dtype = gateRef?.dtype ?? b.attnQ?.dtype ?? 'F16';

    return {
      layerIndex,
      isMoE,
      expertCount,
      hasSwiGLU,
      hiddenDim,
      ffnDim,
      attnQDim,
      attnKVDim,
      gqaRatio,
      hasQKNorm: b.hasQKNorm,
      hasRouter: Boolean(b.router),
      dtype,
      totalLayerBytes: b.totalBytes,
    };
  });

  const sample = layers[0];
  return {
    modelId: model.id,
    fileName: model.fileName,
    arch: model.arch,
    isMoE: layers.some((l) => l.isMoE),
    layerCount: layers.length,
    expertsPerLayer: sample?.expertCount ?? 1,
    hiddenDim: sample?.hiddenDim ?? metaHidden,
    ffnDim: sample?.ffnDim ?? metaFfn,
    attnQDim: sample?.attnQDim ?? metaHidden,
    attnKVDim: sample?.attnKVDim ?? metaHidden,
    hasQKNorm: layers.some((l) => l.hasQKNorm),
    dtype: sample?.dtype ?? 'F16',
    layers,
  };
}

/**
 * Calculates the 0-100 Architecture Score and actionable swap/interpolation guidance
 * for any specific (targetLayer, compareLayer) pair across two models.
 */
export function evaluateLayerPairCompatibility(
  targetSpec: LayerStructuralSpec,
  compareSpec: LayerStructuralSpec,
  targetTotalLayers: number,
  compareTotalLayers: number,
): LayerCompatibilityResult {
  // 1. Topology & FFN Parity (max 25 pts)
  let topologyScore = 6;
  if (targetSpec.hasSwiGLU && compareSpec.hasSwiGLU) {
    if (targetSpec.isMoE === compareSpec.isMoE) {
      if (!targetSpec.isMoE || targetSpec.expertCount === compareSpec.expertCount) {
        topologyScore = 25;
      } else {
        const expRatio = Math.min(targetSpec.expertCount, compareSpec.expertCount) /
          Math.max(1, Math.max(targetSpec.expertCount, compareSpec.expertCount));
        topologyScore = Math.round(14 + 8 * expRatio);
      }
    } else {
      // Dense SwiGLU <-> MoE SwiGLU (e.g. Inkling 26B <-> Qwen4-35B-A3B)
      // Coupled SwiGLU neuron cluster extraction is mathematically sound!
      topologyScore = 14;
    }
  } else if (targetSpec.isMoE === compareSpec.isMoE) {
    topologyScore = 10;
  }

  // 2. Hidden Dimension Compatibility (max 25 pts)
  const hMin = Math.min(targetSpec.hiddenDim, compareSpec.hiddenDim);
  const hMax = Math.max(1, Math.max(targetSpec.hiddenDim, compareSpec.hiddenDim));
  const hiddenRatio = hMin / hMax;
  const exactHidden = targetSpec.hiddenDim === compareSpec.hiddenDim;
  const hiddenDimScore = exactHidden ? 25 : Math.round(25 * Math.pow(hiddenRatio, 0.8));

  // 3. FFN / Expert Intermediate Compatibility (max 15 pts)
  const fMin = Math.min(targetSpec.ffnDim, compareSpec.ffnDim);
  const fMax = Math.max(1, Math.max(targetSpec.ffnDim, compareSpec.ffnDim));
  const exactFfn = targetSpec.ffnDim === compareSpec.ffnDim;
  let ffnDimScore: number;
  if (exactFfn) {
    ffnDimScore = 15;
  } else if (targetSpec.isMoE !== compareSpec.isMoE && targetSpec.hasSwiGLU && compareSpec.hasSwiGLU && fMax >= fMin * 4) {
    // Dense FFN (e.g. 29440) cleanly partitions into multiple expert-sized SwiGLU clusters (e.g. 896)
    ffnDimScore = 11;
  } else {
    ffnDimScore = Math.round(15 * (fMin / fMax));
  }

  // 4. Attention / GQA & QK-Norm Parity (max 15 pts)
  const qRatio = Math.min(targetSpec.attnQDim, compareSpec.attnQDim) /
    Math.max(1, Math.max(targetSpec.attnQDim, compareSpec.attnQDim));
  const kvRatio = Math.min(targetSpec.attnKVDim, compareSpec.attnKVDim) /
    Math.max(1, Math.max(targetSpec.attnKVDim, compareSpec.attnKVDim));
  const gqaMatch = Math.abs(targetSpec.gqaRatio - compareSpec.gqaRatio) < 0.15;
  const qkNormPts = targetSpec.hasQKNorm === compareSpec.hasQKNorm ? 4 : 1;
  const attentionScore = Math.min(
    15,
    Math.round(qRatio * 6 + kvRatio * 4 + (gqaMatch ? 1 : 0) + qkNormPts),
  );

  // 5. Precision / Quantization Parity (max 10 pts)
  const exactDtype = targetSpec.dtype.toUpperCase() === compareSpec.dtype.toUpperCase();
  const famA = quantFamily(targetSpec.dtype);
  const famB = quantFamily(compareSpec.dtype);
  let precisionScore = 5;
  if (exactDtype) precisionScore = 10;
  else if ((famA === 'fp4' && famB === 'q4') || (famA === 'q4' && famB === 'fp4') || famA === famB) {
    precisionScore = 7;
  } else if (famA === 'float' || famB === 'float') {
    precisionScore = 6;
  }

  // 6. Relative Layer Depth Alignment (max 10 pts)
  const relT = targetTotalLayers > 1 ? targetSpec.layerIndex / (targetTotalLayers - 1) : 0;
  const relC = compareTotalLayers > 1 ? compareSpec.layerIndex / (compareTotalLayers - 1) : 0;
  const depthDiff = Math.abs(relT - relC);
  const depthAlignScore = Math.round(10 * Math.max(0, 1 - depthDiff * 1.45));

  const architectureScore = Math.max(
    0,
    Math.min(
      100,
      topologyScore + hiddenDimScore + ffnDimScore + attentionScore + precisionScore + depthAlignScore,
    ),
  );

  // Verdict logic
  const exactSameFfnShape =
    exactHidden &&
    exactFfn &&
    targetSpec.isMoE === compareSpec.isMoE &&
    targetSpec.expertCount === compareSpec.expertCount;

  let verdict: CompatibilityVerdict;
  let recommendedAction: string;
  let recommendedBridge: CrossArchAlignmentMethod | 'exact_binary' | 'interpolate_blend' | 'none';
  let recommendedAlpha: number;

  if (architectureScore >= 88 && exactSameFfnShape && exactDtype && depthAlignScore >= 7) {
    verdict = 'direct_swap';
    recommendedAction = 'Safe for zero-loss 1:1 binary layer/expert swap or direct SLERP interpolation.';
    recommendedBridge = 'exact_binary';
    recommendedAlpha = 1.0;
  } else if (architectureScore >= 70 && exactHidden && targetSpec.isMoE === compareSpec.isMoE && depthAlignScore >= 5) {
    verdict = 'safe_interpolate';
    recommendedAction = exactDtype
      ? 'Safe to interpolate (blend α 0.35–0.70) with RMS energy matching.'
      : `Compatible dimensions with dtype shift (${compareSpec.dtype} → ${targetSpec.dtype}); dequantize & interpolate safely.`;
    recommendedBridge = 'interpolate_blend';
    recommendedAlpha = 0.5;
  } else if (
    architectureScore >= 45 &&
    targetSpec.hasSwiGLU &&
    compareSpec.hasSwiGLU &&
    depthAlignScore >= 4
  ) {
    verdict = 'subspace_bridge';
    recommendedAction =
      'Incompatible raw tensor shapes — safely transfer specific FFN experts via Coupled SwiGLU + SVD/Procrustes bridge (keep Attention untouched).';
    recommendedBridge = 'coupled_svd_procrustes';
    recommendedAlpha = 0.55;
  } else {
    verdict = 'incompatible';
    recommendedAction =
      depthAlignScore < 4
        ? `Severe layer depth mismatch (blk.${targetSpec.layerIndex} vs blk.${compareSpec.layerIndex}) — align relative depth before transferring.`
        : 'Incompatible tensor geometry/capacity — do not swap or interpolate directly.';
    recommendedBridge = 'none';
    recommendedAlpha = 0.0;
  }

  // Component-level guide so users know which sub-tensors in a layer are safe
  const ffnVerdict: CompatibilityVerdict =
    exactSameFfnShape && exactDtype && depthAlignScore >= 7
      ? 'direct_swap'
      : exactHidden && exactFfn && depthAlignScore >= 5
        ? 'safe_interpolate'
        : targetSpec.hasSwiGLU && compareSpec.hasSwiGLU && architectureScore >= 45 && depthAlignScore >= 4
          ? 'subspace_bridge'
          : 'incompatible';

  const attnExact =
    exactHidden &&
    targetSpec.attnQDim === compareSpec.attnQDim &&
    targetSpec.attnKVDim === compareSpec.attnKVDim &&
    targetSpec.hasQKNorm === compareSpec.hasQKNorm;
  const attnVerdict: CompatibilityVerdict =
    attnExact && exactDtype && depthAlignScore >= 7
      ? 'direct_swap'
      : attnExact && depthAlignScore >= 5
        ? 'safe_interpolate'
        : 'incompatible';

  const normVerdict: CompatibilityVerdict =
    exactHidden && targetSpec.hasQKNorm === compareSpec.hasQKNorm && depthAlignScore >= 6
      ? exactDtype
        ? 'direct_swap'
        : 'safe_interpolate'
      : 'incompatible';

  const components: ComponentCompatibilityGuide[] = [
    {
      component: 'FFN / Experts',
      verdict: ffnVerdict,
      note:
        ffnVerdict === 'direct_swap'
          ? `Exact ${targetSpec.expertCount}E × ${targetSpec.ffnDim}×${targetSpec.hiddenDim} (${targetSpec.dtype}) — zero-loss swap`
          : ffnVerdict === 'safe_interpolate'
            ? `Matched FFN dims — dequantize ${compareSpec.dtype}→${targetSpec.dtype} & blend`
            : ffnVerdict === 'subspace_bridge'
              ? `Bridge ${compareSpec.isMoE ? `${compareSpec.expertCount}E` : 'Dense'} ${compareSpec.ffnDim}×${compareSpec.hiddenDim} → ${targetSpec.ffnDim}×${targetSpec.hiddenDim} via Coupled SwiGLU + SVD`
              : `FFN dimensions or depth too divergent (${compareSpec.ffnDim} vs ${targetSpec.ffnDim})`,
    },
    {
      component: 'Attention QKV',
      verdict: attnVerdict,
      note:
        attnVerdict === 'direct_swap'
          ? `Matched Q=${targetSpec.attnQDim}, KV=${targetSpec.attnKVDim} (GQA ${targetSpec.gqaRatio}:1)`
          : attnVerdict === 'safe_interpolate'
            ? `Matched QKV geometry — safe to interpolate after dequantization`
            : `DO NOT SWAP: Q/KV or QK-Norm mismatch (${compareSpec.attnQDim}/${compareSpec.attnKVDim} vs ${targetSpec.attnQDim}/${targetSpec.attnKVDim})`,
    },
    {
      component: 'Norms & QK-Norm',
      verdict: normVerdict,
      note:
        normVerdict === 'incompatible'
          ? `Incompatible hidden width (${compareSpec.hiddenDim} vs ${targetSpec.hiddenDim}) or QK-Norm parity`
          : `Matched RMSNorm width (${targetSpec.hiddenDim}d)`,
    },
  ];

  return {
    targetLayerIndex: targetSpec.layerIndex,
    compareLayerIndex: compareSpec.layerIndex,
    architectureScore,
    verdict,
    breakdown: {
      topologyScore,
      hiddenDimScore,
      ffnDimScore,
      attentionScore,
      precisionScore,
      depthAlignScore,
    },
    targetSpec,
    compareSpec,
    recommendedAction,
    recommendedBridge,
    recommendedAlpha,
    components,
  };
}

/**
 * Computes a complete model-to-model structural compatibility report across all
 * depth-aligned layers of activeModel vs compareModel.
 */
export function evaluateModelStructuralCompatibility(
  activeModel: UnifiedModel,
  compareModel: UnifiedModel,
): ModelStructuralCompatibilityReport {
  const activeSummary = extractModelStructuralSummary(activeModel);
  const compareSummary = extractModelStructuralSummary(compareModel);

  const layerResults: LayerCompatibilityResult[] = [];
  let sumScore = 0;
  let directSwapLayers = 0;
  let safeInterpolateLayers = 0;
  let subspaceBridgeLayers = 0;
  let incompatibleLayers = 0;

  const avgBreakdown = {
    topologyScore: 0,
    hiddenDimScore: 0,
    ffnDimScore: 0,
    attentionScore: 0,
    precisionScore: 0,
    depthAlignScore: 0,
  };

  const targetCount = activeSummary.layers.length;
  const compareCount = compareSummary.layers.length;

  for (let i = 0; i < targetCount; i++) {
    const tSpec = activeSummary.layers[i];
    const rel = targetCount > 1 ? i / (targetCount - 1) : 0;
    const cIdx = compareCount > 1 ? Math.round(rel * (compareCount - 1)) : 0;
    const cSpec = compareSummary.layers[cIdx];
    if (!cSpec) continue;

    const res = evaluateLayerPairCompatibility(tSpec, cSpec, targetCount, compareCount);
    layerResults.push(res);
    sumScore += res.architectureScore;
    avgBreakdown.topologyScore += res.breakdown.topologyScore;
    avgBreakdown.hiddenDimScore += res.breakdown.hiddenDimScore;
    avgBreakdown.ffnDimScore += res.breakdown.ffnDimScore;
    avgBreakdown.attentionScore += res.breakdown.attentionScore;
    avgBreakdown.precisionScore += res.breakdown.precisionScore;
    avgBreakdown.depthAlignScore += res.breakdown.depthAlignScore;

    if (res.verdict === 'direct_swap') directSwapLayers++;
    else if (res.verdict === 'safe_interpolate') safeInterpolateLayers++;
    else if (res.verdict === 'subspace_bridge') subspaceBridgeLayers++;
    else incompatibleLayers++;
  }

  const n = Math.max(1, layerResults.length);
  avgBreakdown.topologyScore = Math.round((avgBreakdown.topologyScore / n) * 10) / 10;
  avgBreakdown.hiddenDimScore = Math.round((avgBreakdown.hiddenDimScore / n) * 10) / 10;
  avgBreakdown.ffnDimScore = Math.round((avgBreakdown.ffnDimScore / n) * 10) / 10;
  avgBreakdown.attentionScore = Math.round((avgBreakdown.attentionScore / n) * 10) / 10;
  avgBreakdown.precisionScore = Math.round((avgBreakdown.precisionScore / n) * 10) / 10;
  avgBreakdown.depthAlignScore = Math.round((avgBreakdown.depthAlignScore / n) * 10) / 10;

  // Apply mild global layer-depth ratio penalty if one model is drastically shallower (e.g. 48L vs 4L)
  const layerDepthRatio =
    Math.min(Math.max(1, targetCount), Math.max(1, compareCount)) /
    Math.max(1, Math.max(targetCount, compareCount));
  const depthMultiplier = layerDepthRatio >= 0.5 ? 1.0 : 0.72 + 0.56 * layerDepthRatio;
  const overallScore = Math.max(0, Math.min(100, Math.round((sumScore / n) * depthMultiplier)));

  let verdict: CompatibilityVerdict;
  if (overallScore >= 88 && directSwapLayers >= Math.ceil(n * 0.8)) {
    verdict = 'direct_swap';
  } else if (overallScore >= 70 && directSwapLayers + safeInterpolateLayers >= Math.ceil(n * 0.7)) {
    verdict = 'safe_interpolate';
  } else if (overallScore >= 45 && subspaceBridgeLayers + safeInterpolateLayers + directSwapLayers > 0) {
    verdict = 'subspace_bridge';
  } else {
    verdict = 'incompatible';
  }

  const guidanceNotes: string[] = [];
  if (verdict === 'direct_swap') {
    guidanceNotes.push(
      `Exact architectural twin (${activeSummary.layerCount}L · h=${activeSummary.hiddenDim} · ${activeSummary.expertsPerLayer}E×${activeSummary.ffnDim}): all ${directSwapLayers} layers support 1:1 binary swap or SLERP interpolation.`,
    );
  } else if (verdict === 'safe_interpolate') {
    guidanceNotes.push(
      `Matched hidden dimension (${activeSummary.hiddenDim}d) across ${safeInterpolateLayers + directSwapLayers} layers; dequantize & blend safely with RMS energy matching.`,
    );
  } else if (verdict === 'subspace_bridge') {
    guidanceNotes.push(
      `Cross-architecture pair (${activeSummary.arch} h=${activeSummary.hiddenDim} vs ${compareSummary.arch} h=${compareSummary.hiddenDim}): raw binary swap & attention mixing will corrupt routing.`,
    );
    guidanceNotes.push(
      `Safe path: transplant specific FFN experts only at depth-aligned layers (blk.L ↔ blk.L) using Coupled SwiGLU + SVD/Procrustes subspace bridge (α = 0.40–0.65).`,
    );
  } else {
    guidanceNotes.push(
      `Severe structural divergence (${activeSummary.layerCount}L h=${activeSummary.hiddenDim} vs ${compareSummary.layerCount}L h=${compareSummary.hiddenDim}): direct layer swapping or interpolation is unsafe.`,
    );
  }

  if (activeSummary.hasQKNorm !== compareSummary.hasQKNorm) {
    guidanceNotes.push(
      `QK-Norm mismatch (${activeSummary.fileName} ${activeSummary.hasQKNorm ? 'uses' : 'lacks'} QK-Norm; ${compareSummary.fileName} ${compareSummary.hasQKNorm ? 'uses' : 'lacks'} QK-Norm) — never swap attention Q/K weights.`,
    );
  }
  if (activeSummary.dtype.toUpperCase() !== compareSummary.dtype.toUpperCase()) {
    guidanceNotes.push(
      `Precision conversion required (${compareSummary.dtype} → ${activeSummary.dtype}) during dequantize/requantize transfer.`,
    );
  }

  const summaryHeadline =
    verdict === 'direct_swap'
      ? 'Direct Binary Swap & Interpolation Safe'
      : verdict === 'safe_interpolate'
        ? 'Safe to Interpolate (Requantize + RMS Match)'
        : verdict === 'subspace_bridge'
          ? 'Cross-Arch Subspace Bridge Only (Specific FFN Experts)'
          : 'Structurally Incompatible for Direct Swap';

  return {
    activeModel: activeSummary,
    compareModel: compareSummary,
    overallScore,
    verdict,
    summaryHeadline,
    guidanceNotes,
    directSwapLayers,
    safeInterpolateLayers,
    subspaceBridgeLayers,
    incompatibleLayers,
    averageBreakdown: avgBreakdown,
    layers: layerResults,
  };
}

// ============================================================================
// PART 3: CROSS-LAYER KL-DIVERGENCE TREND ANALYZER
// ============================================================================

export type DepthZone = 'early' | 'middle' | 'deep';

export interface CrossLayerKLTrendPoint {
  layerIndex: number;
  baselineLayerIndex: number;
  depthZone: DepthZone;
  meanKL: number;
  maxKL: number;
  p90KL: number;
  avgCosine: number;
  avgRmsRatio: number;
  sampledExperts: number;
  degradingCount: number;
  degradingRatio: number; // 0..1
  modifiedCount: number;
  swappedCount: number; // pasted or cross_arch_mixed
  isHotspot: boolean;
}

export interface DepthZoneSummary {
  zone: DepthZone;
  label: string;
  layerStart: number;
  layerEnd: number;
  meanKL: number;
  maxKL: number;
  degradingRatePct: number;
  modifiedLayers: number;
}

export interface CrossLayerKLTrendReport {
  modelFileName: string;
  baselineLabel: string;
  baselineMode: 'self_base' | 'same_arch_moe' | 'cross_arch_dense';
  layerCount: number;
  evaluatedAt: number;
  durationMs: number;
  overallMeanKL: number;
  overallMaxKL: number;
  degradingThreshold: number;
  peakDegradationLayer: number;
  worstDepthZone: DepthZone;
  hotspotLayers: CrossLayerKLTrendPoint[]; // Top degrading blocks sorted by meanKL desc
  swappedLayerIndices: number[];
  depthZones: DepthZoneSummary[];
  points: CrossLayerKLTrendPoint[];
}

function classifyDepthZone(layerIndex: number, layerCount: number): DepthZone {
  if (layerCount <= 2) return 'early';
  const rel = layerIndex / Math.max(1, layerCount - 1);
  if (rel < 0.34) return 'early';
  if (rel < 0.67) return 'middle';
  return 'deep';
}

/**
 * Computes a fast cross-layer KL-divergence trend across ALL transformer blocks (blk.0 .. blk.N-1)
 * to identify which specific depth or block consistently contributes to degradation during swaps.
 * Always includes every modified/swapped expert in each layer alongside a deterministic sample.
 */
export async function evaluateCrossLayerKLTrend(params: {
  activeModel: UnifiedModel;
  moeArch: MoEArchitectureInfo;
  baselineModel: UnifiedModel | null;
  baselineLabel?: string;
  samplePerLayer?: number;
  modifiedExperts?: Map<string, MoEExpertStatus>;
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
  byotTelemetry?: ByotTelemetry | null;
  evalReceipt?: VerifiedEvalReceipt | null;
  sidecarBlobs?: Map<string, Uint8Array | ByteSliceSource>;
  expectedCheckpointHashes?: Partial<ByotCheckpointProvenance> & { datasetSha256?: string };
  allowSyntheticFallback?: boolean;
}): Promise<CrossLayerKLTrendReport> {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const {
    activeModel,
    moeArch,
    baselineModel,
    modifiedExperts,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
    byotTelemetry,
    evalReceipt,
    sidecarBlobs,
    expectedCheckpointHashes,
    allowSyntheticFallback = false,
  } = params;

  if (expectedCheckpointHashes) {
    if (byotTelemetry) {
      verifyByotProvenance(byotTelemetry, {
        configSha256: expectedCheckpointHashes.configSha256,
        shardIndexSha256: expectedCheckpointHashes.shardIndexSha256,
        datasetSha256: expectedCheckpointHashes.datasetSha256,
        shardHashes: expectedCheckpointHashes.shardHashes,
      });
    }
    if (evalReceipt) {
      verifyCheckpointProvenanceMatch(evalReceipt, {
        configSha256: expectedCheckpointHashes.configSha256,
        shardIndexSha256: expectedCheckpointHashes.shardIndexSha256,
        datasetSha256: expectedCheckpointHashes.datasetSha256,
      });
    }
  }

  // Authentic cross-layer path when BYOT v2 or verified evaluation receipt is present
  const hasAuthenticByot = Boolean(byotTelemetry && isByotV2(byotTelemetry) && (byotTelemetry.pairedActivations?.length ?? 0) > 0);
  const hasAuthenticReceipt = Boolean(
    evalReceipt &&
      evalReceipt.identityAvailable === true &&
      evalReceipt.identityPassed === true &&
      evalReceipt.layerTelemetry.length > 0,
  );
  if (hasAuthenticByot || hasAuthenticReceipt) {
    const layerCount = moeArch.layers.length;
    const points: CrossLayerKLTrendPoint[] = [];
    for (let li = 0; li < layerCount; li++) {
      const layer = moeArch.layers[li];
      const rep = await resolveAuthenticLayerReport({
        activeModel,
        targetLayer: layer,
        baselineLabel: params.baselineLabel,
        baselineModel,
        modifiedExperts,
        byotTelemetry,
        evalReceipt,
        sidecarBlobs,
        t0,
      });
      const depthZone = classifyDepthZone(li, layerCount);
      if (rep) {
        const modifiedCount = rep.experts.filter((e) => e.isModified).length;
        const swappedCount = rep.experts.filter((e) => e.status === 'pasted' || e.status === 'cross_arch_mixed').length;
        const sortedKls = rep.experts.map((e) => e.klDivergence).sort((a, b) => a - b);
        const p90Idx = sortedKls.length > 0 ? Math.min(sortedKls.length - 1, Math.floor(sortedKls.length * 0.9)) : 0;
        const avgCosine = rep.experts.length > 0
          ? rep.experts.reduce((s, e) => s + e.cosineSimilarity, 0) / rep.experts.length
          : 1;
        const avgRmsRatio = rep.experts.length > 0
          ? rep.experts.reduce((s, e) => s + e.rmsRatio, 0) / rep.experts.length
          : 1;
        points.push({
          layerIndex: layer.layerIndex,
          baselineLayerIndex: layer.layerIndex,
          depthZone,
          meanKL: rep.meanKL,
          maxKL: rep.maxKL,
          p90KL: sortedKls[p90Idx] ?? 0,
          avgCosine,
          avgRmsRatio,
          sampledExperts: rep.expertCount,
          degradingCount: rep.degradingCount,
          degradingRatio: rep.expertCount > 0 ? rep.degradingCount / rep.expertCount : 0,
          modifiedCount,
          swappedCount,
          isHotspot: false,
        });
      } else {
        points.push({
          layerIndex: layer.layerIndex,
          baselineLayerIndex: layer.layerIndex,
          depthZone,
          meanKL: 0,
          maxKL: 0,
          p90KL: 0,
          avgCosine: 1,
          avgRmsRatio: 1,
          sampledExperts: 0,
          degradingCount: 0,
          degradingRatio: 0,
          modifiedCount: 0,
          swappedCount: 0,
          isHotspot: false,
        });
      }
    }
    const overallMeanKL = points.length > 0 ? points.reduce((s, p) => s + p.meanKL, 0) / points.length : 0;
    const overallMaxKL = points.reduce((m, p) => Math.max(m, p.maxKL), 0);
    let peakIdx = points[0]?.layerIndex ?? 0;
    let peakVal = -1;
    let varMean = 0;
    for (const pt of points) {
      const d = pt.meanKL - overallMeanKL;
      varMean += d * d;
      if (pt.meanKL > peakVal) {
        peakVal = pt.meanKL;
        peakIdx = pt.layerIndex;
      }
    }
    const stdMean = Math.sqrt(varMean / Math.max(1, points.length));
    const degradingThreshold = Math.max(0.08, overallMeanKL + Math.max(0.03, stdMean * 1.1));
    for (const pt of points) {
      if (pt.meanKL >= degradingThreshold || pt.maxKL >= 0.28) pt.isHotspot = true;
    }
    const hotspotLayers = [...points].filter((p) => p.isHotspot).sort((a, b) => b.meanKL - a.meanKL).slice(0, 6);
    const swappedLayerIndices = points.filter((p) => p.modifiedCount > 0).map((p) => p.layerIndex);
    const zonesOrder: { zone: DepthZone; label: string }[] = [
      { zone: 'early', label: 'Early' },
      { zone: 'middle', label: 'Middle' },
      { zone: 'deep', label: 'Deep' },
    ];
    const depthZones: DepthZoneSummary[] = zonesOrder
      .map(({ zone, label }) => {
        const zPts = points.filter((p) => p.depthZone === zone);
        if (zPts.length === 0) return null;
        return {
          zone,
          label,
          layerStart: zPts[0].layerIndex,
          layerEnd: zPts[zPts.length - 1].layerIndex,
          meanKL: Number((zPts.reduce((s, p) => s + p.meanKL, 0) / zPts.length).toFixed(4)),
          maxKL: Number(Math.max(...zPts.map((p) => p.maxKL)).toFixed(4)),
          degradingRatePct: Math.round((zPts.reduce((s, p) => s + p.degradingRatio, 0) / zPts.length) * 100),
          modifiedLayers: zPts.filter((p) => p.modifiedCount > 0).length,
        };
      })
      .filter((z): z is DepthZoneSummary => z !== null);
    let worstDepthZone: DepthZone = 'early';
    let worstZoneKL = -1;
    for (const z of depthZones) {
      if (z.meanKL > worstZoneKL) {
        worstZoneKL = z.meanKL;
        worstDepthZone = z.zone;
      }
    }
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    return {
      modelFileName: activeModel.fileName,
      baselineLabel: params.baselineLabel ?? evalReceipt?.dataset ?? 'Verified Sidecar Telemetry',
      baselineMode: baselineModel && baselineModel.id !== activeModel.id ? 'same_arch_moe' : 'self_base',
      layerCount,
      evaluatedAt: Date.now(),
      durationMs: Math.max(1, Math.round(t1 - t0)),
      overallMeanKL: Number(overallMeanKL.toFixed(5)),
      overallMaxKL: Number(overallMaxKL.toFixed(5)),
      degradingThreshold: Number(degradingThreshold.toFixed(4)),
      peakDegradationLayer: peakIdx,
      worstDepthZone,
      hotspotLayers,
      swappedLayerIndices,
      depthZones,
      points,
    };
  }

  if (!allowSyntheticFallback) {
    const cmd = buildSidecarCommand({ checkpointName: activeModel.fileName });
    throw new AuthenticTelemetryRequiredError(
      'Authentic multi-layer BYOT v2 telemetry or a verified evaluation receipt is required for cross-layer KL trend evaluation. Synthetic 32×16 probes are disabled by default.',
      cmd,
      moeArch.layers[0]?.layerIndex ?? 0,
    );
  }
  const samplePerLayer = Math.max(4, Math.min(16, params.samplePerLayer ?? 8));
  const layerCount = moeArch.layers.length;

  let baselineMode: 'self_base' | 'same_arch_moe' | 'cross_arch_dense' = 'self_base';
  let baselineMoE: MoEArchitectureInfo | null = null;
  let baselineDenseSummary: ModelStructuralSummary | null = null;

  if (baselineModel && baselineModel.id !== activeModel.id) {
    baselineMoE = extractMoEArchitecture(baselineModel);
    if (baselineMoE && baselineMoE.layers.length > 0) {
      baselineMode = 'same_arch_moe';
    } else {
      baselineMode = 'cross_arch_dense';
      baselineDenseSummary = extractModelStructuralSummary(baselineModel);
    }
  }

  // Group modified experts by layer so swapped/edited slots are ALWAYS probed
  const modifiedByLayer = new Map<number, { idx: number; status: MoEExpertStatus }[]>();
  if (modifiedExperts) {
    for (const [eid, status] of modifiedExperts.entries()) {
      const m = eid.match(/^L(\d+):E(\d+)$/);
      if (!m) continue;
      const lIdx = Number.parseInt(m[1], 10);
      const eIdx = Number.parseInt(m[2], 10);
      const arr = modifiedByLayer.get(lIdx) ?? [];
      arr.push({ idx: eIdx, status });
      modifiedByLayer.set(lIdx, arr);
    }
  }

  const points: CrossLayerKLTrendPoint[] = new Array(layerCount);

  // Process layers in parallel batches of 8 for fast streaming (~60-120ms for 48L)
  const LAYER_BATCH = 8;
  for (let startL = 0; startL < layerCount; startL += LAYER_BATCH) {
    const endL = Math.min(layerCount, startL + LAYER_BATCH);
    const jobs: Promise<void>[] = [];

    for (let li = startL; li < endL; li++) {
      jobs.push(
        (async () => {
          const layer = moeArch.layers[li];
          const probeX = buildDeterministicProbeInputs(layer.layerIndex);
          const rel = layerCount > 1 ? li / (layerCount - 1) : 0;

          let baselineLayerIndex = layer.layerIndex;
          let baseMoELayer: MoELayerRecord | null = null;
          let denseBase: { outputs: Float32Array; rms: number; std: number; prob: Float32Array } | null = null;

          if (baselineMode === 'same_arch_moe' && baselineMoE) {
            const mapped = Math.round(rel * Math.max(0, baselineMoE.layers.length - 1));
            baseMoELayer = baselineMoE.layers[mapped] ?? baselineMoE.layers[0];
            baselineLayerIndex = baseMoELayer.layerIndex;
          } else if (baselineMode === 'cross_arch_dense' && baselineModel && baselineDenseSummary) {
            baselineLayerIndex = Math.round(rel * Math.max(0, baselineDenseSummary.layerCount - 1));
            const dt = findDenseLayerTensors(baselineModel, baselineLayerIndex);
            const [gW, uW, dW] = await Promise.all([
              readDenseLayerHeadFloats(dt.gate, 'gate', 0),
              readDenseLayerHeadFloats(dt.up, 'up', 0),
              readDenseLayerHeadFloats(dt.down, 'down', 0),
            ]);
            const dRes = runProbeSwiGLU(probeX, gW, uW, dW);
            const std = Math.max(0.05, computeStd(dRes.outputs));
            const temp = Math.max(0.14, std * 1.35);
            denseBase = {
              outputs: dRes.outputs,
              rms: dRes.rms,
              std,
              prob: logitsToSoftmaxProb(dRes.outputs, temp),
            };
          }

          // Build deterministic expert sample set + all modified experts in this layer
          const sampleSet = new Set<number>();
          const modList = modifiedByLayer.get(layer.layerIndex) ?? [];
          for (const mod of modList) {
            if (mod.idx >= 0 && mod.idx < layer.expertCount) sampleSet.add(mod.idx);
          }
          const stride = Math.max(1, Math.floor(layer.expertCount / samplePerLayer));
          for (let k = 0; k < samplePerLayer && sampleSet.size < Math.min(layer.expertCount, samplePerLayer + modList.length); k++) {
            const eIdx = (k * stride + ((layer.layerIndex * 5) % stride)) % layer.expertCount;
            sampleSet.add(eIdx);
          }
          const expertIndices = Array.from(sampleSet);

          const klValues: number[] = [];
          let sumCos = 0;
          let sumRmsRatio = 0;
          let degradingCount = 0;

          await Promise.all(
            expertIndices.map(async (e) => {
              const [curG, curU, curD] = await Promise.all([
                readFastExpertHeadFloats(layer, 'gate', e, {
                  expertSliceOverlays,
                  layerBinaryOverrides,
                  rawOverlays,
                }),
                readFastExpertHeadFloats(layer, 'up', e, {
                  expertSliceOverlays,
                  layerBinaryOverrides,
                  rawOverlays,
                }),
                readFastExpertHeadFloats(layer, 'down', e, {
                  expertSliceOverlays,
                  layerBinaryOverrides,
                  rawOverlays,
                }),
              ]);
              const curRes = runProbeSwiGLU(probeX, curG, curU, curD);

              let baseOut: Float32Array;
              let baseRms: number;
              let baseStd: number;
              let baseProb: Float32Array;

              if (baselineMode === 'cross_arch_dense' && denseBase) {
                baseOut = denseBase.outputs;
                baseRms = denseBase.rms;
                baseStd = denseBase.std;
                baseProb = denseBase.prob;
              } else if (baselineMode === 'self_base') {
                const overlayOpts = { expertSliceOverlays, layerBinaryOverrides, rawOverlays };
                const hasGateOverlay = hasExpertProjectionOverlay(layer, 'gate', e, overlayOpts);
                const hasUpOverlay = hasExpertProjectionOverlay(layer, 'up', e, overlayOpts);
                const hasDownOverlay = hasExpertProjectionOverlay(layer, 'down', e, overlayOpts);

                let bRes = curRes;
                if (hasGateOverlay || hasUpOverlay || hasDownOverlay) {
                  const [bG, bU, bD] = await Promise.all([
                    hasGateOverlay
                      ? readFastExpertHeadFloats(layer, 'gate', e, { ignoreOverlays: true })
                      : Promise.resolve(curG),
                    hasUpOverlay
                      ? readFastExpertHeadFloats(layer, 'up', e, { ignoreOverlays: true })
                      : Promise.resolve(curU),
                    hasDownOverlay
                      ? readFastExpertHeadFloats(layer, 'down', e, { ignoreOverlays: true })
                      : Promise.resolve(curD),
                  ]);
                  bRes = runProbeSwiGLU(probeX, bG, bU, bD);
                }
                baseOut = bRes.outputs;
                baseRms = bRes.rms;
                baseStd = Math.max(0.05, computeStd(baseOut));
                baseProb = logitsToSoftmaxProb(baseOut, Math.max(0.14, baseStd * 1.35));
              } else {
                const bLayer = baselineMode === 'same_arch_moe' && baseMoELayer ? baseMoELayer : layer;
                const bSlot = e % Math.max(1, bLayer.expertCount);
                const [bG, bU, bD] = await Promise.all([
                  readFastExpertHeadFloats(bLayer, 'gate', bSlot, { ignoreOverlays: true }),
                  readFastExpertHeadFloats(bLayer, 'up', bSlot, { ignoreOverlays: true }),
                  readFastExpertHeadFloats(bLayer, 'down', bSlot, { ignoreOverlays: true }),
                ]);
                const bRes = runProbeSwiGLU(probeX, bG, bU, bD);
                baseOut = bRes.outputs;
                baseRms = bRes.rms;
                baseStd = Math.max(0.05, computeStd(baseOut));
                baseProb = logitsToSoftmaxProb(baseOut, Math.max(0.14, baseStd * 1.35));
              }

              const curProb = logitsToSoftmaxProb(curRes.outputs, Math.max(0.14, baseStd * 1.35));
              const kl = computeKLAndJSDivergence(baseProb, curProb);
              const cos = computeCosineSimilarity(baseOut, curRes.outputs);
              const rmsRatio = baseRms > 1e-8 ? curRes.rms / baseRms : curRes.rms > 1e-8 ? 2.0 : 1.0;

              klValues.push(kl.klForward);
              sumCos += cos;
              sumRmsRatio += rmsRatio;

              const status = modifiedExperts?.get(makeExpertIdKey(layer.layerIndex, e));
              const collapsed = status === 'ablated' || rmsRatio < 0.12 || curRes.rms < 1e-7;
              const exploding = curRes.hasNonFinite || rmsRatio > 2.35;
              const klDegradingCut = baselineMode === 'self_base' ? 0.25 : 0.95;
              if (collapsed || exploding || kl.klForward >= klDegradingCut || cos < -0.28) {
                degradingCount++;
              }
            }),
          );

          klValues.sort((a, b) => a - b);
          const n = Math.max(1, klValues.length);
          const meanKL = klValues.reduce((a, b) => a + b, 0) / n;
          const maxKL = klValues[klValues.length - 1] ?? 0;
          const p90KL = klValues[Math.min(klValues.length - 1, Math.floor(klValues.length * 0.9))] ?? maxKL;
          const swappedCount = modList.filter(
            (m) => m.status === 'pasted' || m.status === 'cross_arch_mixed',
          ).length;

          points[li] = {
            layerIndex: layer.layerIndex,
            baselineLayerIndex,
            depthZone: classifyDepthZone(li, layerCount),
            meanKL: Number(meanKL.toFixed(5)),
            maxKL: Number(maxKL.toFixed(5)),
            p90KL: Number(p90KL.toFixed(5)),
            avgCosine: Number((sumCos / n).toFixed(4)),
            avgRmsRatio: Number((sumRmsRatio / n).toFixed(4)),
            sampledExperts: n,
            degradingCount,
            degradingRatio: Number((degradingCount / n).toFixed(3)),
            modifiedCount: modList.length,
            swappedCount,
            isHotspot: false,
          };
        })(),
      );
    }

    await Promise.all(jobs);
  }

  let sumMean = 0;
  let overallMaxKL = 0;
  let peakIdx = 0;
  let peakScore = -1;

  for (const pt of points) {
    sumMean += pt.meanKL;
    if (pt.maxKL > overallMaxKL) overallMaxKL = pt.maxKL;
    const severity = pt.meanKL * 0.7 + pt.maxKL * 0.3;
    if (severity > peakScore) {
      peakScore = severity;
      peakIdx = pt.layerIndex;
    }
  }
  const overallMeanKL = points.length > 0 ? sumMean / points.length : 0;
  let varMean = 0;
  for (const pt of points) {
    const d = pt.meanKL - overallMeanKL;
    varMean += d * d;
  }
  const stdMean = Math.sqrt(varMean / Math.max(1, points.length));
  const degradingThreshold =
    baselineMode === 'self_base'
      ? Math.max(0.02, overallMeanKL + stdMean * 1.1)
      : Math.max(0.32, overallMeanKL + Math.max(0.05, stdMean * 1.05));

  for (const pt of points) {
    if (pt.meanKL >= degradingThreshold || (baselineMode === 'self_base' && pt.maxKL >= 0.08)) {
      pt.isHotspot = true;
    }
  }

  const hotspotLayers = [...points]
    .filter((p) => p.isHotspot)
    .sort((a, b) => b.meanKL - a.meanKL || b.maxKL - a.maxKL)
    .slice(0, 6);

  // If no layer crossed threshold on a uniform self_base, keep hotspots empty (clean!)
  const swappedLayerIndices = points
    .filter((p) => p.modifiedCount > 0)
    .map((p) => p.layerIndex);

  // Compute Early / Middle / Deep zone summaries
  const zonesOrder: { zone: DepthZone; label: string }[] = [
    { zone: 'early', label: 'Early' },
    { zone: 'middle', label: 'Middle' },
    { zone: 'deep', label: 'Deep' },
  ];
  const depthZones: DepthZoneSummary[] = zonesOrder
    .map(({ zone, label }) => {
      const zPts = points.filter((p) => p.depthZone === zone);
      if (zPts.length === 0) return null;
      const zMean = zPts.reduce((s, p) => s + p.meanKL, 0) / zPts.length;
      const zMax = Math.max(...zPts.map((p) => p.maxKL));
      const zDegRate =
        (zPts.reduce((s, p) => s + p.degradingRatio, 0) / zPts.length) * 100;
      const modLayers = zPts.filter((p) => p.modifiedCount > 0).length;
      return {
        zone,
        label,
        layerStart: zPts[0].layerIndex,
        layerEnd: zPts[zPts.length - 1].layerIndex,
        meanKL: Number(zMean.toFixed(4)),
        maxKL: Number(zMax.toFixed(4)),
        degradingRatePct: Math.round(zDegRate),
        modifiedLayers: modLayers,
      };
    })
    .filter((z): z is DepthZoneSummary => z !== null);

  let worstDepthZone: DepthZone = 'early';
  let worstZoneKL = -1;
  for (const z of depthZones) {
    if (z.meanKL > worstZoneKL) {
      worstZoneKL = z.meanKL;
      worstDepthZone = z.zone;
    }
  }

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  return {
    modelFileName: activeModel.fileName,
    baselineLabel:
      params.baselineLabel ??
      (baselineModel ? baselineModel.fileName : `${activeModel.fileName} (Original Untouched Base)`),
    baselineMode,
    layerCount,
    evaluatedAt: Date.now(),
    durationMs: Math.max(1, Math.round(t1 - t0)),
    overallMeanKL: Number(overallMeanKL.toFixed(5)),
    overallMaxKL: Number(overallMaxKL.toFixed(5)),
    degradingThreshold: Number(degradingThreshold.toFixed(4)),
    peakDegradationLayer: peakIdx,
    worstDepthZone,
    hotspotLayers,
    swappedLayerIndices,
    depthZones,
    points,
  };
}

// ============================================================================
// PART 4: SWAP CONFIDENCE SCORE & LATENT SPACE MISMATCH PRE-FLIGHT REPORT
// ============================================================================

export type SwapConfidenceLevel = 'high' | 'moderate' | 'guarded' | 'low';
export type MismatchSeverity = 'critical' | 'warning' | 'info';

export interface LatentMismatchFlag {
  id: string;
  severity: MismatchSeverity;
  category:
    | 'residual_basis'
    | 'sparsity_manifold'
    | 'attention_qknorm'
    | 'rope_phase'
    | 'latent_alignment'
    | 'energy_scale'
    | 'quantization';
  title: string;
  detail: string;
  mitigation: string;
}

export interface LatentSpaceProbeMetrics {
  latentCosine: number; // [-1, 1] mean SwiGLU latent output cosine across anchor depths
  latentNormRatio: number; // compareRMS / activeRMS
  signAgreementPct: number; // 0..100 % of output channels with matching sign polarity
  residualSubspaceRetentionPct: number; // min(hA,hB)/max(hA,hB) * 100
  ropeBaseActive: number | null;
  ropeBaseCompare: number | null;
  contextActive: number | null;
  contextCompare: number | null;
}

export interface LayerSwapConfidenceEntry {
  targetLayerIndex: number;
  compareLayerIndex: number;
  confidenceScore: number; // 0..100
  architectureScore: number;
  latentCosine: number;
  normRatio: number;
  riskLevel: 'low' | 'moderate' | 'high';
}

export interface SwapConfidenceReport {
  generatedAt: number;
  activeModelFileName: string;
  activeArch: string;
  compareModelFileName: string;
  compareArch: string;
  targetLayerIndex: number;
  compareLayerIndex: number;
  swapConfidenceScore: number; // 0..100 heuristic pre-swap index (unvalidated composite)
  confidenceLevel: SwapConfidenceLevel;
  preflightDecision: string;
  structuralScore: number; // from Architecture Score
  latentAlignmentScore: number; // 0..100 heuristic submatrix probe composite
  isHeuristicUnvalidated: true;
  methodologyDisclaimer: string;
  criticalFlagCount: number;
  warningFlagCount: number;
  latentMetrics: LatentSpaceProbeMetrics;
  mismatchFlags: LatentMismatchFlag[];
  recommendedBridge: CrossArchAlignmentMethod | 'exact_binary' | 'interpolate_blend' | 'none';
  recommendedAlpha: number;
  anchorLayers: LayerSwapConfidenceEntry[];
}

function readMetaNumberFloat(model: UnifiedModel, suffix: string): number | null {
  for (const m of model.metadata) {
    if (m.isDeleted) continue;
    if (m.key === suffix || m.key.endsWith(`.${suffix}`)) {
      const v = Number(m.value);
      if (Number.isFinite(v) && v > 0) return v;
    }
  }
  return null;
}

async function probeModelLayerLatentOutput(
  model: UnifiedModel,
  moeArch: MoEArchitectureInfo | null,
  layerIndex: number,
  probeX: Float32Array,
): Promise<{ outputs: Float32Array; rms: number }> {
  if (moeArch) {
    const layer = moeArch.layers.find((l) => l.layerIndex === layerIndex) ?? moeArch.layers[0];
    if (layer) {
      // Average latent output across top-4 representative experts for stable layer manifold estimate
      const slots = layer.topKIndices.length >= 4
        ? layer.topKIndices.slice(0, 4)
        : [0, 1, 2, 3].map((i) => i % Math.max(1, layer.expertCount));
      const acc = new Float32Array(PROBE_TOKENS * PROBE_DIM);
      await Promise.all(
        slots.map(async (slot) => {
          const [g, u, d] = await Promise.all([
            readFastExpertHeadFloats(layer, 'gate', slot, { ignoreOverlays: true }),
            readFastExpertHeadFloats(layer, 'up', slot, { ignoreOverlays: true }),
            readFastExpertHeadFloats(layer, 'down', slot, { ignoreOverlays: true }),
          ]);
          const res = runProbeSwiGLU(probeX, g, u, d);
          for (let i = 0; i < acc.length; i++) acc[i] += res.outputs[i] / slots.length;
        }),
      );
      let sumSq = 0;
      for (let i = 0; i < acc.length; i++) sumSq += acc[i] * acc[i];
      return { outputs: acc, rms: Math.sqrt(sumSq / Math.max(1, acc.length)) };
    }
  }

  const denseT = findDenseLayerTensors(model, layerIndex);
  const [gW, uW, dW] = await Promise.all([
    readDenseLayerHeadFloats(denseT.gate, 'gate', 0),
    readDenseLayerHeadFloats(denseT.up, 'up', 0),
    readDenseLayerHeadFloats(denseT.down, 'down', 0),
  ]);
  const res = runProbeSwiGLU(probeX, gW, uW, dW);
  return { outputs: res.outputs, rms: res.rms };
}

function computeSignAgreementPct(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 50;
  let agree = 0;
  for (let i = 0; i < n; i++) {
    if ((a[i] >= 0 && b[i] >= 0) || (a[i] < 0 && b[i] < 0)) agree++;
  }
  return Math.round((agree / n) * 100);
}

/**
 * Generates a pre-swap 'Swap Confidence Score' report (0-100) by combining structural
 * architecture compatibility with live latent space activation probes across anchor depths.
 * Explicitly flags residual basis collapse, QK-Norm/GQA manifold divergence, RoPE phase shifts,
 * dense-to-MoE sparsity shifts, and latent polarity/energy mismatches before swapping.
 */
export async function generateSwapConfidenceReport(params: {
  activeModel: UnifiedModel;
  compareModel: UnifiedModel;
  structuralReport?: ModelStructuralCompatibilityReport;
  targetLayerIndex?: number;
  compareLayerIndex?: number;
}): Promise<SwapConfidenceReport> {
  const { activeModel, compareModel } = params;
  const structural =
    params.structuralReport ?? evaluateModelStructuralCompatibility(activeModel, compareModel);

  const activeSummary = structural.activeModel;
  const compareSummary = structural.compareModel;
  const activeMoE = extractMoEArchitecture(activeModel);
  const compareMoE = extractMoEArchitecture(compareModel);

  const targetLayerIndex = Math.max(
    0,
    Math.min(Math.max(0, activeSummary.layerCount - 1), params.targetLayerIndex ?? 0),
  );
  const defaultCompareLayer = Math.round(
    (targetLayerIndex / Math.max(1, activeSummary.layerCount - 1)) *
      Math.max(0, compareSummary.layerCount - 1),
  );
  const compareLayerIndex = Math.max(
    0,
    Math.min(Math.max(0, compareSummary.layerCount - 1), params.compareLayerIndex ?? defaultCompareLayer),
  );

  // Pair compatibility for the focused swap pair
  const tSpec =
    activeSummary.layers.find((l) => l.layerIndex === targetLayerIndex) ?? activeSummary.layers[0];
  const cSpec =
    compareSummary.layers.find((l) => l.layerIndex === compareLayerIndex) ?? compareSummary.layers[0];
  const pairCompat =
    tSpec && cSpec
      ? evaluateLayerPairCompatibility(
          tSpec,
          cSpec,
          activeSummary.layerCount,
          compareSummary.layerCount,
        )
      : structural.layers[0];

  // Probe 4 depth anchors (Early, Early-Mid, Late-Mid, Deep) + focused layer if distinct
  const anchorFracs = [0, 0.33, 0.66, 1.0];
  const anchorPairs: { tL: number; cL: number }[] = [];
  const seen = new Set<string>();
  const addAnchor = (tL: number, cL: number) => {
    const k = `${tL}:${cL}`;
    if (!seen.has(k)) {
      seen.add(k);
      anchorPairs.push({ tL, cL });
    }
  };
  addAnchor(targetLayerIndex, compareLayerIndex);
  for (const f of anchorFracs) {
    const tL = Math.round(f * Math.max(0, activeSummary.layerCount - 1));
    const cL = Math.round(f * Math.max(0, compareSummary.layerCount - 1));
    addAnchor(tL, cL);
  }

  const anchorLayers: LayerSwapConfidenceEntry[] = [];
  let sumCos = 0;
  let sumNormRatio = 0;
  let sumSignPct = 0;

  await Promise.all(
    anchorPairs.map(async ({ tL, cL }) => {
      const probeX = buildDeterministicProbeInputs(tL);
      const [actOut, cmpOut] = await Promise.all([
        probeModelLayerLatentOutput(activeModel, activeMoE, tL, probeX),
        probeModelLayerLatentOutput(compareModel, compareMoE, cL, probeX),
      ]);
      const cos = computeCosineSimilarity(actOut.outputs, cmpOut.outputs);
      const normRatio =
        actOut.rms > 1e-8 ? cmpOut.rms / actOut.rms : cmpOut.rms > 1e-8 ? 2.0 : 1.0;
      const signPct = computeSignAgreementPct(actOut.outputs, cmpOut.outputs);

      const tS = activeSummary.layers.find((l) => l.layerIndex === tL) ?? activeSummary.layers[0];
      const cS = compareSummary.layers.find((l) => l.layerIndex === cL) ?? compareSummary.layers[0];
      const pRes =
        tS && cS
          ? evaluateLayerPairCompatibility(
              tS,
              cS,
              activeSummary.layerCount,
              compareSummary.layerCount,
            )
          : pairCompat;

      const cosPts = Math.max(0, Math.min(1, (cos + 0.35) / 1.35));
      const normPenalty = Math.abs(Math.log(Math.max(0.15, Math.min(6, normRatio))));
      const normPts = Math.exp(-normPenalty * 1.1);
      const layerLatentScore = Math.round(cosPts * 55 + normPts * 25 + (signPct / 100) * 20);
      const layerConf = Math.max(
        0,
        Math.min(100, Math.round(pRes.architectureScore * 0.62 + layerLatentScore * 0.38)),
      );

      sumCos += cos;
      sumNormRatio += normRatio;
      sumSignPct += signPct;

      anchorLayers.push({
        targetLayerIndex: tL,
        compareLayerIndex: cL,
        confidenceScore: layerConf,
        architectureScore: pRes.architectureScore,
        latentCosine: Number(cos.toFixed(3)),
        normRatio: Number(normRatio.toFixed(2)),
        riskLevel: layerConf >= 75 ? 'low' : layerConf >= 48 ? 'moderate' : 'high',
      });
    }),
  );

  anchorLayers.sort((a, b) => a.targetLayerIndex - b.targetLayerIndex);

  const nAnchors = Math.max(1, anchorLayers.length);
  const latentCosine = Number((sumCos / nAnchors).toFixed(3));
  const latentNormRatio = Number((sumNormRatio / nAnchors).toFixed(2));
  const signAgreementPct = Math.round(sumSignPct / nAnchors);

  const hA = activeSummary.hiddenDim;
  const hB = compareSummary.hiddenDim;
  const residualSubspaceRetentionPct = Math.round(
    (Math.min(hA, hB) / Math.max(1, Math.max(hA, hB))) * 100,
  );

  const ropeBaseActive = readMetaNumberFloat(activeModel, 'rope.freq_base');
  const ropeBaseCompare = readMetaNumberFloat(compareModel, 'rope.freq_base');
  const contextActive = readMetaInt(activeModel, 'context_length');
  const contextCompare = readMetaInt(compareModel, 'context_length');

  // Build explicit Latent Space Mismatch Flags
  const mismatchFlags: LatentMismatchFlag[] = [];

  // 1. Residual Stream Basis & Dimensionality Mismatch
  if (hA !== hB) {
    const dropPct = 100 - residualSubspaceRetentionPct;
    mismatchFlags.push({
      id: 'residual_basis_mismatch',
      severity: 'critical',
      category: 'residual_basis',
      title: `Residual Space Width Mismatch (${hB}d → ${hA}d)`,
      detail: `${compareSummary.arch} operates in a ${hB}-dim residual manifold while ${activeSummary.arch} uses ${hA}-dim (${residualSubspaceRetentionPct}% linear overlap, ${dropPct}% subspace compression required). Raw byte copy will scramble hidden basis coordinates.`,
      mitigation:
        'Use Coupled SwiGLU + SVD/Procrustes subspace projection (α = 0.40–0.60) on specific FFN experts only.',
    });
  } else {
    mismatchFlags.push({
      id: 'residual_basis_match',
      severity: 'info',
      category: 'residual_basis',
      title: `Matched Residual Stream Basis (${hA}d)`,
      detail: `Both models share identical ${hA}-dim residual width, allowing direct basis-aligned transfer.`,
      mitigation: 'Direct binary copy or SLERP interpolation preserves coordinate basis.',
    });
  }

  // 2. Dense vs Sparse MoE Sparsity Manifold Shift
  if (activeSummary.isMoE !== compareSummary.isMoE) {
    mismatchFlags.push({
      id: 'dense_moe_manifold_shift',
      severity: 'warning',
      category: 'sparsity_manifold',
      title: `Dense-to-Sparse MoE Routing Manifold Shift`,
      detail: `${compareSummary.fileName} is Dense (${compareSummary.ffnDim} active FFN neurons/token) whereas ${activeSummary.fileName} routes Top-K across ${activeSummary.expertsPerLayer} sparse experts (${activeSummary.ffnDim} neurons/expert). Uncalibrated dense weights over-activate router-gated subspaces.`,
      mitigation:
        'Extract coupled (gate, up, down) neuron clusters and apply target-expert RMS energy matching.',
    });
  }

  // 3. QK-Norm & GQA Attention Manifold Divergence
  if (activeSummary.hasQKNorm !== compareSummary.hasQKNorm) {
    mismatchFlags.push({
      id: 'qknorm_manifold_asymmetry',
      severity: 'warning',
      category: 'attention_qknorm',
      title: `QK-Norm & Attention Manifold Asymmetry`,
      detail: `${activeSummary.fileName} ${activeSummary.hasQKNorm ? 'enforces' : 'omits'} per-head QK-Norm while ${compareSummary.fileName} ${compareSummary.hasQKNorm ? 'enforces' : 'omits'} it (Q=${activeSummary.attnQDim}/KV=${activeSummary.attnKVDim} vs Q=${compareSummary.attnQDim}/KV=${compareSummary.attnKVDim}). Attention residual statistics differ across layers.`,
      mitigation:
        'Restrict swaps strictly to FFN expert projections; never transplant attention Q/K/V or router weights.',
    });
  }

  // 4. RoPE Frequency Base Phase Shift
  if (
    ropeBaseActive !== null &&
    ropeBaseCompare !== null &&
    Math.abs(ropeBaseActive - ropeBaseCompare) / Math.max(ropeBaseActive, ropeBaseCompare) > 0.1
  ) {
    mismatchFlags.push({
      id: 'rope_theta_divergence',
      severity: 'warning',
      category: 'rope_phase',
      title: `RoPE Positional Frequency Shift (θ ${ropeBaseCompare.toLocaleString()} vs ${ropeBaseActive.toLocaleString()})`,
      detail: `Different rotary base frequencies rotate positional latent subspaces at different rates across middle and deep layers.`,
      mitigation: 'Prefer conservative blend α ≤ 0.50 in middle/deep blocks and verify long-context KL drift.',
    });
  }

  // 5. Real Measured Latent Cosine & Polarity Orthogonality
  if (latentCosine < 0.22 || signAgreementPct < 58) {
    mismatchFlags.push({
      id: 'latent_polarity_orthogonality',
      severity: hA !== hB ? 'critical' : 'warning',
      category: 'latent_alignment',
      title: `Uncorrelated Latent Polarity (cos ${latentCosine.toFixed(2)} · ${signAgreementPct}% sign match)`,
      detail: `Direct SwiGLU probe activations show near-orthogonal latent orientation between checkpoints; naive linear averaging will cause destructive sign cancellation.`,
      mitigation:
        'Enable TIES Sign-Consensus Trim or Procrustes sign alignment before blending expert weights.',
    });
  }

  // 6. Real Measured Latent Output Energy / Norm Skew
  if (latentNormRatio < 0.72 || latentNormRatio > 1.38) {
    mismatchFlags.push({
      id: 'latent_energy_skew',
      severity: 'warning',
      category: 'energy_scale',
      title: `Latent Output Energy Skew (${latentNormRatio.toFixed(2)}× RMS ratio)`,
      detail: `Donor SwiGLU output magnitude differs by ${Math.round(Math.abs(latentNormRatio - 1) * 100)}% from target expert scale, risking residual stream saturation.`,
      mitigation: 'Apply Frobenius RMS normalization to match target expert norm before requantizing.',
    });
  }

  // 7. Layer Depth / Capacity Mismatch
  const depthRatio =
    Math.min(activeSummary.layerCount, compareSummary.layerCount) /
    Math.max(1, Math.max(activeSummary.layerCount, compareSummary.layerCount));
  if (depthRatio < 0.6) {
    mismatchFlags.push({
      id: 'depth_capacity_collapse',
      severity: 'critical',
      category: 'residual_basis',
      title: `Severe Network Depth Divergence (${compareSummary.layerCount}L vs ${activeSummary.layerCount}L)`,
      detail: `Layer representations evolve over incompatible depth horizons; semantic features do not align cleanly across blocks.`,
      mitigation: 'Avoid cross-swapping experts from drastically shallower checkpoints.',
    });
  }

  // 8. Quantization Codec / Noise Floor Parity
  if (activeSummary.dtype.toUpperCase() !== compareSummary.dtype.toUpperCase()) {
    mismatchFlags.push({
      id: 'quant_codec_conversion',
      severity: 'warning',
      category: 'quantization',
      title: `Quantization Codec Conversion (${compareSummary.dtype} → ${activeSummary.dtype})`,
      detail: `Dequantize/re-quantize round-trip introduces micro-block rounding error across weight scales.`,
      mitigation: 'Keep blend α ≤ 0.65 and verify post-swap KL divergence in the KL Evaluator tab.',
    });
  }

  // Compute composite Latent Alignment Score (0..100)
  const subspaceScore = (residualSubspaceRetentionPct / 100) * 32;
  const cosNorm = Math.max(0, Math.min(1, (latentCosine + 0.25) / 1.25));
  const cosPts = cosNorm * 24;
  const signPts = Math.max(0, Math.min(1, (signAgreementPct - 45) / 55)) * 16;
  const normDrift = Math.abs(Math.log(Math.max(0.2, Math.min(5, latentNormRatio))));
  const energyPts = Math.exp(-normDrift * 1.15) * 14;
  const manifoldBonus =
    (activeSummary.isMoE === compareSummary.isMoE ? 7 : 2) +
    (activeSummary.hasQKNorm === compareSummary.hasQKNorm ? 7 : 2);

  const latentAlignmentScore = Math.max(
    0,
    Math.min(100, Math.round(subspaceScore + cosPts + signPts + energyPts + manifoldBonus)),
  );

  // Pair structural score blended with global structural score & latent alignment
  const effectiveStructural = Math.round(
    structural.overallScore * 0.55 + (pairCompat?.architectureScore ?? structural.overallScore) * 0.45,
  );

  let swapConfidenceScore = Math.max(
    0,
    Math.min(100, Math.round(effectiveStructural * 0.54 + latentAlignmentScore * 0.46)),
  );

  // Cap confidence when critical residual/depth flags are present so users never see false-green "GO"
  const criticalFlagCount = mismatchFlags.filter((f) => f.severity === 'critical').length;
  const warningFlagCount = mismatchFlags.filter((f) => f.severity === 'warning').length;
  if (criticalFlagCount >= 2) {
    swapConfidenceScore = Math.min(swapConfidenceScore, 52);
  } else if (criticalFlagCount === 1) {
    swapConfidenceScore = Math.min(swapConfidenceScore, 64);
  }
  if (depthRatio < 0.25) {
    swapConfidenceScore = Math.min(swapConfidenceScore, 28);
  }

  let confidenceLevel: SwapConfidenceLevel;
  let preflightDecision: string;
  if (swapConfidenceScore >= 78 && criticalFlagCount === 0) {
    confidenceLevel = 'high';
    preflightDecision = 'Shape-Compatible Candidate — Heuristic Pre-Flight (Verify Post-Swap Output)';
  } else if (swapConfidenceScore >= 56) {
    confidenceLevel = 'moderate';
    preflightDecision = 'CAUTION — Heuristic Subspace Bridge & RMS Calibration Candidate';
  } else if (swapConfidenceScore >= 36) {
    confidenceLevel = 'guarded';
    preflightDecision = 'GUARDED — Structural/Submatrix Mismatch Flagged (Heuristic Estimate)';
  } else {
    confidenceLevel = 'low';
    preflightDecision = 'HOLD — High Structural/Dimension Mismatch (Swap Not Recommended)';
  }

  return {
    generatedAt: Date.now(),
    activeModelFileName: activeSummary.fileName,
    activeArch: activeSummary.arch,
    compareModelFileName: compareSummary.fileName,
    compareArch: compareSummary.arch,
    targetLayerIndex,
    compareLayerIndex,
    swapConfidenceScore,
    confidenceLevel,
    preflightDecision,
    structuralScore: effectiveStructural,
    latentAlignmentScore,
    isHeuristicUnvalidated: true,
    methodologyDisclaimer:
      'Unvalidated heuristic composite combining tensor shape rules with a 16×32 synthetic submatrix probe (8 PRNG+sine vectors). Never empirically calibrated against a real post-swap language-modeling evaluation.',
    criticalFlagCount,
    warningFlagCount,
    latentMetrics: {
      latentCosine,
      latentNormRatio,
      signAgreementPct,
      residualSubspaceRetentionPct,
      ropeBaseActive,
      ropeBaseCompare,
      contextActive,
      contextCompare,
    },
    mismatchFlags,
    recommendedBridge: pairCompat?.recommendedBridge ?? 'none',
    recommendedAlpha: pairCompat?.recommendedAlpha ?? 0,
    anchorLayers,
  };
}

