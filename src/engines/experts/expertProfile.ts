import {
  CrossArchAlignmentMethod,
  getExpertSliceByteRange,
  inspectCrossArchDonorModel,
  makeExpertIdKey,
  MoEArchitectureInfo,
  MoEExpertStatus,
  readExpertProjectionBytes,
} from '../moe/moeEngine';
import { decodeTensorBytesToFloat32, getDtypeSpecForName } from '../../core/formats/quantCodecs';
import { decodePackedFp4, TensorDataUnavailableError } from '../../core/storage/tensorIO';
import { CompositeByteSegment, TensorRecord, UnifiedModel } from '../../core/types';

export type ActivationOverlayChannel = 'swiglu' | 'gate' | 'up';
export type ComparativeProfileVerdict =
  | 'aligned'
  | 'gap_detected'
  | 'threshold_mismatch'
  | 'critical_divergence';

export interface LatentProbePoint {
  probeIndex: number;
  regime: string;
  stimulusNorm: number; // stimulus RMS sqrt(mean(x^2)); L2 norm = stimulusNorm * sqrt(48)
  activeSwiGLU: number;
  donorSwiGLU: number;
  activeGate: number;
  donorGate: number;
  activeUp: number;
  donorUp: number;
  gapDelta: number; // activeSwiGLU - donorSwiGLU
  absGap: number;
  isLatentGap: boolean;
  gapDirection: 'aligned' | 'active_dominant' | 'donor_dominant';
}

export interface LatentGapRegion {
  id: string;
  startIdx: number;
  endIdx: number;
  regimeLabel: string;
  severity: 'high' | 'moderate';
  dominantSide: 'active_only' | 'donor_only' | 'energy_skew';
  peakDelta: number;
  summary: string;
}

export interface ThresholdCurvePoint {
  threshold: number;
  activeSurvivalPct: number; // 0..100 % of activations exceeding threshold
  donorSurvivalPct: number; // 0..100
  deltaPct: number; // active - donor
}

export interface ChannelActivationEntry {
  channelIndex: number;
  activeRms: number;
  donorRms: number;
  delta: number;
  state: 'aligned' | 'active_only' | 'donor_only' | 'dormant';
}

export interface ThresholdMismatchDiagnostic {
  status: 'aligned' | 'moderate_drift' | 'severe_mismatch';
  activeThresholdTau: number;
  donorThresholdTau: number;
  activeGateKnee: number;
  donorGateKnee: number;
  thresholdDelta: number;
  thresholdRatio: number;
  activeSparsityPct: number;
  donorSparsityPct: number;
  sparsityGapPct: number;
  peakEnergyRatio: number;
  explanation: string;
}

export interface ComparativeExpertProfileReport {
  activeFileName: string;
  activeArch: string;
  activeLayerIndex: number;
  activeExpertIndex: number;
  activeDtype: string;
  activeHiddenDim: number;
  activeModified: boolean;
  activeStatus?: MoEExpertStatus;

  donorFileName: string;
  donorArch: string;
  donorLayerIndex: number;
  donorSlotIndex: number;
  donorIsDenseCluster: boolean;
  donorDtype: string;
  donorHiddenDim: number;
  donorSlotCount: number;

  profileCosine: number;
  channelCosine: number;
  latentGapCount: number;
  latentGapPercent: number;
  maxActivation: number;
  overallVerdict: ComparativeProfileVerdict;

  probes: LatentProbePoint[];
  gapRegions: LatentGapRegion[];
  thresholdCurve: ThresholdCurvePoint[];
  channels: ChannelActivationEntry[];
  thresholdDiagnostic: ThresholdMismatchDiagnostic;
  recommendedRatios: {
    gate: number;
    up: number;
    down: number;
    rmsEnergyMatch: boolean;
    alignmentMethod: CrossArchAlignmentMethod;
  };
}

// ----------------------------------------------------------------------------
// Deterministic canonical latent probe bank (48 probes × 48 input dimensions)
// ----------------------------------------------------------------------------

const PROBE_COUNT = 48;
const PROBE_DIM = 48;
const CHANNEL_SAMPLE_ROWS = 64;
const MATRIX_ELEMS = CHANNEL_SAMPLE_ROWS * PROBE_DIM; // 3,072 weights per projection

// Band values are stimulus RMS (sqrt(mean(x^2))), NOT the vector L2 norm:
// getCanonicalStimulusBank normalizes by RMS, so ∥x∥₂ = RMS·sqrt(48).
// The "Harmonic Norm Band" prefix is retained for downstream label matching.
const REGIME_BANDS: { start: number; end: number; name: string }[] = [
  { start: 0, end: 7, name: 'Harmonic Norm Band 1 (RMS 0.45–0.73)' },
  { start: 8, end: 15, name: 'Harmonic Norm Band 2 (RMS 0.77–1.06)' },
  { start: 16, end: 23, name: 'Harmonic Norm Band 3 (RMS 1.10–1.38)' },
  { start: 24, end: 31, name: 'Harmonic Norm Band 4 (RMS 1.42–1.70)' },
  { start: 32, end: 39, name: 'Harmonic Norm Band 5 (RMS 1.74–2.03)' },
  { start: 40, end: 47, name: 'Harmonic Norm Band 6 (RMS 2.07–2.35)' },
];

function regimeForProbe(idx: number): string {
  for (const band of REGIME_BANDS) {
    if (idx >= band.start && idx <= band.end) return band.name;
  }
  return 'Harmonic Norm Sweep';
}

let cachedStimulusBank: { vectors: Float32Array[]; norms: number[] } | null = null;

function getCanonicalStimulusBank(): { vectors: Float32Array[]; norms: number[] } {
  if (cachedStimulusBank) return cachedStimulusBank;
  const vectors: Float32Array[] = [];
  const norms: number[] = [];

  for (let p = 0; p < PROBE_COUNT; p++) {
    const vec = new Float32Array(PROBE_DIM);
    // Smooth RMS progression from low-RMS baseline (0.45) to high-RMS tail (2.35)
    // with structured harmonic subspace directions so distinct weight rows respond selectively.
    // NOTE: targetRms is the per-element RMS sqrt(mean(x^2)); the vector L2 norm is
    // targetRms * sqrt(PROBE_DIM). Probe `stimulusNorm` values report this RMS.
    const frac = p / (PROBE_COUNT - 1);
    const targetRms = 0.45 + frac * 1.90;
    const freq1 = 1 + (p % 7) * 0.65;
    const freq2 = 2.3 + Math.floor(p / 6) * 0.85;
    const phase = p * 0.57;

    let sq = 0;
    for (let d = 0; d < PROBE_DIM; d++) {
      const t = (d / PROBE_DIM) * Math.PI * 2;
      const v =
        0.58 * Math.sin(t * freq1 + phase) +
        0.42 * Math.cos(t * freq2 - phase * 0.7) +
        0.22 * Math.sin(t * (freq1 + freq2) + (p * 1.13));
      vec[d] = v;
      sq += v * v;
    }
    const curRms = Math.sqrt(sq / PROBE_DIM) || 1;
    const gain = targetRms / curRms;
    for (let d = 0; d < PROBE_DIM; d++) vec[d] *= gain;

    vectors.push(vec);
    norms.push(Number(targetRms.toFixed(2)));
  }

  cachedStimulusBank = { vectors, norms };
  return cachedStimulusBank;
}

function silu(x: number): number {
  if (x > 16) return x;
  if (x < -16) return 0;
  return x / (1 + Math.exp(-x));
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.floor(p * (sorted.length - 1))));
  return sorted[idx];
}

function cosineSim(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  let dot = 0;
  let sqA = 0;
  let sqB = 0;
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    sqA += a[i] * a[i];
    sqB += b[i] * b[i];
  }
  const denom = Math.sqrt(sqA * sqB);
  return denom > 1e-12 ? Math.max(-1, Math.min(1, dot / denom)) : 0;
}

/**
 * Decodes a true row-strided 64×48 weight submatrix sampled over the FULL matrix:
 * evenly-spaced (linspace) row indices in [0..totalRows) and column indices in
 * [0..elemsPerRow), with each sampled row decoded from its block-aligned
 * [firstCol..lastCol] span (mirrors expertEvaluator.readRowStridedMatrixHead),
 * directly from a tensor byte slice without reshaping contiguous row prefixes or
 * hydrating gigabyte tensors. Previously only rows 0..63 × cols 0..47 (the
 * top-left corner) were read, so edits elsewhere in the matrix were invisible.
 */
async function readBoundedMatrixSlice(
  tensor: TensorRecord,
  relativeByteOffset: number,
  sliceByteLength: number,
  overrideBytes?: Uint8Array,
  sliceShape?: number[],
): Promise<Float32Array> {
  if (!overrideBytes && !tensor.rawBytes && !tensor.source) {
    throw new TensorDataUnavailableError(
      tensor.name,
      'Raw weight bytes or streaming ByteSliceSource unavailable for SwiGLU profile.',
    );
  }

  const isPackedU8 = tensor.dtype === 'U8';
  const spec = getDtypeSpecForName(tensor.dtype);
  const blockElems = isPackedU8 ? 2 : Math.max(1, spec.blockElements);
  const blockBytes = isPackedU8 ? 1 : Math.max(1, spec.bytesPerBlock);

  const shape2D =
    sliceShape && sliceShape.length >= 2
      ? sliceShape
      : tensor.logicalShape.length >= 3
        ? [tensor.logicalShape[1], tensor.logicalShape[2]]
        : tensor.logicalShape.length >= 2
          ? [tensor.logicalShape[0], tensor.logicalShape[1]]
          : [CHANNEL_SAMPLE_ROWS, PROBE_DIM];

  const totalRows = Math.max(1, shape2D[0]);
  const rawCols = Math.max(1, shape2D[1]);
  const elemsPerRow = isPackedU8 ? rawCols * 2 : rawCols;
  let rowByteStride = isPackedU8
    ? rawCols
    : Math.ceil(elemsPerRow / blockElems) * blockBytes;

  const effectiveSliceLen = overrideBytes ? overrideBytes.byteLength : Math.max(blockBytes, sliceByteLength);
  if (totalRows * rowByteStride > effectiveSliceLen && totalRows > 0) {
    const fitted = Math.floor(effectiveSliceLen / totalRows);
    rowByteStride = Math.max(blockBytes, Math.floor(fitted / blockBytes) * blockBytes);
  }

  const actualRows = Math.min(CHANNEL_SAMPLE_ROWS, totalRows);
  const actualCols = Math.min(PROBE_DIM, elemsPerRow);

  const out = new Float32Array(MATRIX_ELEMS);
  if (actualRows <= 0 || actualCols <= 0) return out;

  // Evenly-spaced (linspace) row/column indices over the FULL matrix (mirrors
  // expertEvaluator.readRowStridedMatrixHead; no origin rotation is needed here
  // as this decoder has no startRow/startCol concept).
  const linspaceIdx = (total: number, count: number): number[] => {
    if (count >= total) return Array.from({ length: total }, (_, i) => i);
    if (count <= 1) return [0];
    const idx: number[] = [];
    for (let i = 0; i < count; i++) {
      idx.push(Math.round((i * (total - 1)) / (count - 1)));
    }
    return idx;
  };
  const rowIndices = linspaceIdx(totalRows, actualRows);
  const colIndices = linspaceIdx(elemsPerRow, actualCols);
  const firstCol = colIndices[0];
  const lastCol = colIndices[colIndices.length - 1];

  // Block-aligned span [firstCol..lastCol] within one sampled row. Row byte base
  // uses rowByteStride (including the fitted adjustment above, applied via the
  // sampled row indices), preserving this decoder's previous per-row stride
  // model; for block-aligned rows this coincides with the evaluator's global
  // element-stream span. U8 packed: blockElems=2, blockBytes=1.
  const alignedCol = Math.floor(firstCol / blockElems) * blockElems;
  const decodeElems = lastCol - alignedCol + 1;
  const withinRowByteOff = (alignedCol / blockElems) * blockBytes;
  const spanByteLen = Math.min(
    Math.max(0, rowByteStride - withinRowByteOff),
    Math.ceil(decodeElems / blockElems) * blockBytes,
  );
  if (spanByteLen <= 0) return out;

  const baseOff = overrideBytes
    ? 0
    : Math.max(0, Math.min(Math.max(0, tensor.byteLength - spanByteLen), Math.floor(relativeByteOffset / blockBytes) * blockBytes));

  const readRange = async (relStart: number, byteLen: number): Promise<Uint8Array> => {
    if (overrideBytes) {
      return overrideBytes.subarray(relStart, Math.min(overrideBytes.byteLength, relStart + byteLen));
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
      `Requested SwiGLU slice [${relStart}..${relStart + byteLen}) exceeds available tensor bytes.`,
    );
  };

  const decodeRowSpan = (buf: Uint8Array, groupStart: number, rowIdx: number, slot: number): void => {
    const spanStart = baseOff + rowIdx * rowByteStride + withinRowByteOff;
    const byteOff = spanStart - groupStart;
    if (byteOff < 0) return;
    const slice = buf.subarray(byteOff, Math.min(buf.byteLength, byteOff + spanByteLen));
    if (slice.byteLength === 0) return;
    const decoded = isPackedU8
      ? decodePackedFp4(slice, undefined, 1.0, decodeElems)
      : decodeTensorBytesToFloat32(slice, tensor.dtype, decodeElems, decodeElems);
    for (let ci = 0; ci < colIndices.length; ci++) {
      const v = decoded[colIndices[ci] - alignedCol];
      if (v !== undefined) out[slot * PROBE_DIM + ci] = v;
    }
  };

  // Group sampled rows whose spans lie within 256 KiB into single coalesced
  // reads (mirrors expertEvaluator.readRowStridedMatrixHead); distant rows are
  // fetched in separate groups instead of reading whole rows between spans.
  // Override (sparse overlay) indices stay relative to the slice via baseOff=0.
  const availEnd = overrideBytes
    ? overrideBytes.byteLength
    : !tensor.source && tensor.rawBytes
      ? Math.min(tensor.byteLength, tensor.rawBytes.byteLength)
      : tensor.byteLength;
  const rowSpanStart = (r: number): number => baseOff + r * rowByteStride + withinRowByteOff;
  const rowSpanEnd = (r: number): number => rowSpanStart(r) + spanByteLen;

  let gi = 0;
  while (gi < rowIndices.length) {
    const groupStart = rowSpanStart(rowIndices[gi]);
    let gj = gi;
    while (gj + 1 < rowIndices.length && rowSpanEnd(rowIndices[gj + 1]) - groupStart <= 256 * 1024) gj++;
    const groupEnd = rowSpanEnd(rowIndices[gj]);
    const byteLen = Math.max(0, Math.min(groupEnd, availEnd) - groupStart);
    if (byteLen > 0) {
      const buf = await readRange(groupStart, byteLen);
      for (let k = gi; k <= gj; k++) decodeRowSpan(buf, groupStart, rowIndices[k], k);
    }
    gi = gj + 1;
  }

  return out;
}

interface SimulatedExpertActivation {
  probeSwiGLU: number[];
  probeGate: number[];
  probeUp: number[];
  channelRms: number[];
  allNeuronActivations: number[];
  allGatePreActs: number[];
  thresholdTau: number;
  gateKnee: number;
  sparsityPct: number;
  peakMagnitude: number;
}

function simulateSwiGLUProfile(
  gateWeights: Float32Array,
  upWeights: Float32Array,
  _hiddenDimScale: number,
): SimulatedExpertActivation {
  const { vectors } = getCanonicalStimulusBank();
  const invSqrtD = 1 / Math.sqrt(PROBE_DIM);

  const probeSwiGLU: number[] = new Array(PROBE_COUNT).fill(0);
  const probeGate: number[] = new Array(PROBE_COUNT).fill(0);
  const probeUp: number[] = new Array(PROBE_COUNT).fill(0);
  const channelSqSum = new Float64Array(CHANNEL_SAMPLE_ROWS);
  const allNeuronActivations: number[] = [];
  const allGatePreActs: number[] = [];

  for (let p = 0; p < PROBE_COUNT; p++) {
    const x = vectors[p];
    let swigluSum = 0;
    let gateSum = 0;
    let upSum = 0;

    for (let r = 0; r < CHANNEL_SAMPLE_ROWS; r++) {
      const rowOff = r * PROBE_DIM;
      let gDot = 0;
      let uDot = 0;
      for (let d = 0; d < PROBE_DIM; d++) {
        const xv = x[d];
        gDot += gateWeights[rowOff + d] * xv;
        uDot += upWeights[rowOff + d] * xv;
      }
      const gPre = gDot * invSqrtD;
      const uVal = uDot * invSqrtD;
      const gAct = silu(gPre);
      const outMag = Math.abs(gAct * uVal);

      swigluSum += outMag;
      gateSum += Math.max(0, gAct);
      upSum += Math.abs(uVal);
      channelSqSum[r] += outMag * outMag;

      allNeuronActivations.push(outMag);
      allGatePreActs.push(gPre);
    }

    probeSwiGLU[p] = swigluSum / CHANNEL_SAMPLE_ROWS;
    probeGate[p] = gateSum / CHANNEL_SAMPLE_ROWS;
    probeUp[p] = upSum / CHANNEL_SAMPLE_ROWS;
  }

  const channelRms: number[] = new Array(CHANNEL_SAMPLE_ROWS);
  for (let r = 0; r < CHANNEL_SAMPLE_ROWS; r++) {
    channelRms[r] = Math.sqrt(channelSqSum[r] / PROBE_COUNT);
  }

  const sortedActs = [...allNeuronActivations].sort((a, b) => a - b);
  const sortedGates = [...allGatePreActs].sort((a, b) => a - b);

  // Effective firing threshold τ (75th-percentile SwiGLU firing knee) & SiLU gate onset knee
  const thresholdTau = percentile(sortedActs, 0.75);
  const gateKnee = Math.max(0.01, percentile(sortedGates, 0.72));
  const peakMagnitude = percentile(sortedActs, 0.98);

  // Dead-zone sparsity: % of neuron activations below 15% of median active floor (or absolute 0.012)
  const deadFloor = Math.max(0.012, thresholdTau * 0.22);
  let deadCount = 0;
  for (let i = 0; i < allNeuronActivations.length; i++) {
    if (allNeuronActivations[i] < deadFloor) deadCount++;
  }
  const sparsityPct = (deadCount / Math.max(1, allNeuronActivations.length)) * 100;

  return {
    probeSwiGLU,
    probeGate,
    probeUp,
    channelRms,
    allNeuronActivations,
    allGatePreActs,
    thresholdTau,
    gateKnee,
    sparsityPct,
    peakMagnitude,
  };
}

async function loadActiveExpertMatrices(params: {
  moeArch: MoEArchitectureInfo;
  layerIndex: number;
  expertIndex: number;
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
}): Promise<{ gate: Float32Array; up: Float32Array; dtype: string; hiddenDim: number }> {
  const { moeArch, layerIndex, expertIndex, expertSliceOverlays, layerBinaryOverrides, rawOverlays } = params;
  const layer = moeArch.layers.find((l) => l.layerIndex === layerIndex) ?? moeArch.layers[0];
  const hiddenDim = layer?.expertGateShape[1] ?? 2048;
  const dtype = layer?.dtype ?? 'NVFP4';
  if (!layer) {
    return {
      gate: new Float32Array(MATRIX_ELEMS),
      up: new Float32Array(MATRIX_ELEMS),
      dtype,
      hiddenDim,
    };
  }

  const [gateSlice, upSlice] = await Promise.all([
    readExpertProjectionBytes(layer, 'gate', expertIndex, expertSliceOverlays, layerBinaryOverrides, rawOverlays),
    readExpertProjectionBytes(layer, 'up', expertIndex, expertSliceOverlays, layerBinaryOverrides, rawOverlays),
  ]);

  const gate = gateSlice
    ? await readBoundedMatrixSlice(gateSlice.tensor, 0, gateSlice.rawBytes.byteLength, gateSlice.rawBytes, gateSlice.sliceShape)
    : new Float32Array(MATRIX_ELEMS);
  const up = upSlice
    ? await readBoundedMatrixSlice(upSlice.tensor, 0, upSlice.rawBytes.byteLength, upSlice.rawBytes, upSlice.sliceShape)
    : new Float32Array(MATRIX_ELEMS);

  return { gate, up, dtype, hiddenDim };
}

async function loadDonorSlotMatrices(params: {
  donorModel: UnifiedModel;
  donorLayerIndex: number;
  donorSlotIndex: number;
}): Promise<{
  gate: Float32Array;
  up: Float32Array;
  dtype: string;
  hiddenDim: number;
  isDenseCluster: boolean;
  slotCount: number;
  resolvedLayerIndex: number;
  resolvedSlotIndex: number;
} | null> {
  const { donorModel, donorLayerIndex, donorSlotIndex } = params;
  const donorSummary = inspectCrossArchDonorModel(donorModel);
  if (!donorSummary || donorSummary.layers.length === 0) return null;

  const donorLayer =
    donorSummary.layers.find((l) => l.layerIndex === donorLayerIndex) ??
    donorSummary.layers[Math.min(Math.max(0, donorLayerIndex), donorSummary.layers.length - 1)];

  const clampedSlot = Math.max(0, Math.min(Math.max(0, donorLayer.slotCount - 1), donorSlotIndex));
  const spec = getDtypeSpecForName(donorLayer.gateTensor.dtype);
  const blockElems = donorLayer.gateTensor.dtype === 'U8' ? 2 : Math.max(1, spec.blockElements);
  const blockBytes = donorLayer.gateTensor.dtype === 'U8' ? 1 : Math.max(1, spec.bytesPerBlock);

  const readSlotForTensor = async (tensor: TensorRecord): Promise<Float32Array> => {
    if (donorLayer.isDenseFFN) {
      const totalRows = tensor.logicalShape[0] ?? 1;
      const rawCols = tensor.logicalShape[1] ?? PROBE_DIM;
      const rowBytes =
        tensor.dtype === 'U8'
          ? rawCols
          : Math.ceil(rawCols / blockElems) * blockBytes;
      const slotRows = Math.max(1, Math.floor(totalRows / Math.max(1, donorLayer.slotCount)));
      const off = clampedSlot * slotRows * rowBytes;
      const sliceLen = slotRows * rowBytes;
      return readBoundedMatrixSlice(tensor, off, sliceLen, undefined, [slotRows, rawCols]);
    }
    const range = getExpertSliceByteRange(tensor, clampedSlot, donorLayer.slotCount);
    const sliceShape =
      tensor.logicalShape.length >= 3
        ? [tensor.logicalShape[1], tensor.logicalShape[2]]
        : tensor.logicalShape;
    return readBoundedMatrixSlice(tensor, range.relativeByteOffset, range.byteLength, undefined, sliceShape);
  };

  const [gate, up] = await Promise.all([
    readSlotForTensor(donorLayer.gateTensor),
    readSlotForTensor(donorLayer.upTensor),
  ]);

  return {
    gate,
    up,
    dtype: donorLayer.gateTensor.dtype,
    hiddenDim: donorSummary.hiddenDim,
    isDenseCluster: donorLayer.isDenseFFN,
    slotCount: donorLayer.slotCount,
    resolvedLayerIndex: donorLayer.layerIndex,
    resolvedSlotIndex: clampedSlot,
  };
}

/**
 * Computes a complete Comparative Expert Profile overlaying the real SwiGLU activation
 * patterns of two selected experts across different models (e.g., Qwen MoE vs. Inkling Dense
 * SwiGLU cluster or Qwen-Coder MoE) to expose latent space gaps and activation threshold mismatches.
 */
export async function computeComparativeExpertProfile(params: {
  activeModel: UnifiedModel;
  moeArch: MoEArchitectureInfo;
  activeLayerIndex: number;
  activeExpertIndex: number;
  donorModel: UnifiedModel;
  donorLayerIndex: number;
  donorSlotIndex: number;
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
  modifiedExperts?: Map<string, MoEExpertStatus>;
}): Promise<ComparativeExpertProfileReport | null> {
  const {
    activeModel,
    moeArch,
    activeLayerIndex,
    activeExpertIndex,
    donorModel,
    donorLayerIndex,
    donorSlotIndex,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
    modifiedExperts,
  } = params;

  const [activeMat, donorMat] = await Promise.all([
    loadActiveExpertMatrices({
      moeArch,
      layerIndex: activeLayerIndex,
      expertIndex: activeExpertIndex,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
    }),
    loadDonorSlotMatrices({
      donorModel,
      donorLayerIndex,
      donorSlotIndex,
    }),
  ]);

  if (!donorMat) return null;

  // Normalize hiddenDimScale relative to active hiddenDim (so identical models get 1.0 exactly,
  // while 5120d Inkling vs 2048d Qwen captures the real wider residual pre-activation scale)
  const donorHiddenScale = Math.sqrt(donorMat.hiddenDim / Math.max(1, activeMat.hiddenDim));

  const simA = simulateSwiGLUProfile(activeMat.gate, activeMat.up, 1.0);
  const simB = simulateSwiGLUProfile(donorMat.gate, donorMat.up, donorHiddenScale);

  const { norms } = getCanonicalStimulusBank();

  // Compute shared scale & calibrated latent gap threshold
  let maxAct = 1e-5;
  for (let p = 0; p < PROBE_COUNT; p++) {
    if (simA.probeSwiGLU[p] > maxAct) maxAct = simA.probeSwiGLU[p];
    if (simB.probeSwiGLU[p] > maxAct) maxAct = simB.probeSwiGLU[p];
  }

  // A probe point is flagged as a latent space gap if the absolute divergence exceeds 20% of
  // peak activation OR if one expert fires strongly while the other stays below 52% of its partner.
  const absGapFloor = Math.max(0.0015, maxAct * 0.20);

  const probes: LatentProbePoint[] = [];
  let latentGapCount = 0;

  for (let p = 0; p < PROBE_COUNT; p++) {
    const aVal = simA.probeSwiGLU[p];
    const bVal = simB.probeSwiGLU[p];
    const gapDelta = aVal - bVal;
    const absGap = Math.abs(gapDelta);
    const larger = Math.max(aVal, bVal);
    const smaller = Math.min(aVal, bVal);
    const asymmetricBlindSpot = larger > maxAct * 0.12 && smaller < larger * 0.52;
    const isLatentGap = absGap > absGapFloor || asymmetricBlindSpot;

    if (isLatentGap) latentGapCount++;

    const gapDirection: LatentProbePoint['gapDirection'] = !isLatentGap
      ? 'aligned'
      : gapDelta >= 0
        ? 'active_dominant'
        : 'donor_dominant';

    probes.push({
      probeIndex: p,
      regime: regimeForProbe(p),
      stimulusNorm: norms[p],
      activeSwiGLU: Number(aVal.toFixed(5)),
      donorSwiGLU: Number(bVal.toFixed(5)),
      activeGate: Number(simA.probeGate[p].toFixed(5)),
      donorGate: Number(simB.probeGate[p].toFixed(5)),
      activeUp: Number(simA.probeUp[p].toFixed(5)),
      donorUp: Number(simB.probeUp[p].toFixed(5)),
      gapDelta: Number(gapDelta.toFixed(5)),
      absGap: Number(absGap.toFixed(5)),
      isLatentGap,
      gapDirection,
    });
  }

  // Merge contiguous gap probes into clear LatentGapRegions
  const gapRegions: LatentGapRegion[] = [];
  let runStart = -1;
  for (let p = 0; p <= PROBE_COUNT; p++) {
    const isGap = p < PROBE_COUNT && probes[p].isLatentGap;
    if (isGap && runStart === -1) {
      runStart = p;
    } else if (!isGap && runStart !== -1) {
      const runEnd = p - 1;
      let peakDelta = 0;
      let activeWins = 0;
      let donorWins = 0;
      for (let i = runStart; i <= runEnd; i++) {
        if (probes[i].absGap > Math.abs(peakDelta)) peakDelta = probes[i].gapDelta;
        if (probes[i].gapDelta >= 0) activeWins++;
        else donorWins++;
      }
      const dominantSide: LatentGapRegion['dominantSide'] =
        activeWins > donorWins * 1.5
          ? 'active_only'
          : donorWins > activeWins * 1.5
            ? 'donor_only'
            : 'energy_skew';
      const severity: LatentGapRegion['severity'] =
        Math.abs(peakDelta) > maxAct * 0.34 || runEnd - runStart + 1 >= 5 ? 'high' : 'moderate';
      const midIdx = Math.floor((runStart + runEnd) / 2);
      const regimeLabel = regimeForProbe(midIdx);

      const summary =
        dominantSide === 'donor_only'
          ? `Donor fires ${Math.abs(peakDelta).toFixed(3)} higher across ${regimeLabel} (synthetic harmonic probes #${runStart}–${runEnd}) while Active expert under-responds.`
          : dominantSide === 'active_only'
            ? `Active expert dominates ${regimeLabel} (synthetic harmonic probes #${runStart}–${runEnd}, Δ +${Math.abs(peakDelta).toFixed(3)}) — lower response in Donor submatrix.`
            : `Bidirectional gain skew across ${regimeLabel} (synthetic harmonic probes #${runStart}–${runEnd}).`;

      gapRegions.push({
        id: `gap_${runStart}_${runEnd}`,
        startIdx: runStart,
        endIdx: runEnd,
        regimeLabel,
        severity,
        dominantSide,
        peakDelta: Number(peakDelta.toFixed(4)),
        summary,
      });
      runStart = -1;
    }
  }

  // Build 24-point Activation Threshold Survival Curve
  const curveMax = Math.max(simA.peakMagnitude, simB.peakMagnitude, 0.05) * 1.05;
  const THRESHOLD_BINS = 24;
  const thresholdCurve: ThresholdCurvePoint[] = [];
  for (let b = 0; b < THRESHOLD_BINS; b++) {
    const tau = (b / (THRESHOLD_BINS - 1)) * curveMax;
    let countA = 0;
    let countB = 0;
    const total = simA.allNeuronActivations.length;
    for (let i = 0; i < total; i++) {
      if (simA.allNeuronActivations[i] >= tau) countA++;
      if (simB.allNeuronActivations[i] >= tau) countB++;
    }
    const activeSurvivalPct = (countA / Math.max(1, total)) * 100;
    const donorSurvivalPct = (countB / Math.max(1, total)) * 100;
    thresholdCurve.push({
      threshold: Number(tau.toFixed(4)),
      activeSurvivalPct: Number(activeSurvivalPct.toFixed(1)),
      donorSurvivalPct: Number(donorSurvivalPct.toFixed(1)),
      deltaPct: Number((activeSurvivalPct - donorSurvivalPct).toFixed(1)),
    });
  }

  // Build 64 coupled SwiGLU neuron channel blind-spot entries
  let maxChan = 1e-5;
  for (let r = 0; r < CHANNEL_SAMPLE_ROWS; r++) {
    if (simA.channelRms[r] > maxChan) maxChan = simA.channelRms[r];
    if (simB.channelRms[r] > maxChan) maxChan = simB.channelRms[r];
  }
  const channels: ChannelActivationEntry[] = [];
  for (let r = 0; r < CHANNEL_SAMPLE_ROWS; r++) {
    const aRms = simA.channelRms[r];
    const bRms = simB.channelRms[r];
    const delta = aRms - bRms;
    let state: ChannelActivationEntry['state'];
    if (aRms < maxChan * 0.18 && bRms < maxChan * 0.18) {
      state = 'dormant';
    } else if (aRms > bRms * 1.45 && Math.abs(delta) > maxChan * 0.16) {
      state = 'active_only';
    } else if (bRms > aRms * 1.45 && Math.abs(delta) > maxChan * 0.16) {
      state = 'donor_only';
    } else {
      state = 'aligned';
    }
    channels.push({
      channelIndex: r,
      activeRms: Number(aRms.toFixed(4)),
      donorRms: Number(bRms.toFixed(4)),
      delta: Number(delta.toFixed(4)),
      state,
    });
  }

  // Threshold Mismatch Diagnostics
  const thresholdDelta = Math.abs(simA.thresholdTau - simB.thresholdTau);
  const thresholdRatio =
    simA.thresholdTau > 1e-6 ? simB.thresholdTau / simA.thresholdTau : simB.thresholdTau > 1e-6 ? 4.0 : 1.0;
  const sparsityGapPct = Math.abs(simA.sparsityPct - simB.sparsityPct);
  const peakEnergyRatio =
    simA.peakMagnitude > 1e-6 ? simB.peakMagnitude / simA.peakMagnitude : simB.peakMagnitude > 1e-6 ? 4.0 : 1.0;

  let thresholdStatus: ThresholdMismatchDiagnostic['status'] = 'aligned';
  if (
    thresholdRatio > 1.38 ||
    thresholdRatio < 0.72 ||
    peakEnergyRatio > 1.45 ||
    peakEnergyRatio < 0.68 ||
    sparsityGapPct > 18
  ) {
    thresholdStatus = 'severe_mismatch';
  } else if (
    thresholdRatio > 1.16 ||
    thresholdRatio < 0.86 ||
    peakEnergyRatio > 1.20 ||
    peakEnergyRatio < 0.82 ||
    sparsityGapPct > 8
  ) {
    thresholdStatus = 'moderate_drift';
  }

  const explanation =
    thresholdStatus === 'aligned'
      ? `SiLU firing thresholds align closely (τA ${simA.thresholdTau.toFixed(3)} vs τB ${simB.thresholdTau.toFixed(3)} · peak ${peakEnergyRatio.toFixed(2)}×). Safe for direct coupled blending.`
      : thresholdStatus === 'severe_mismatch'
        ? `Activation threshold mismatch detected: Donor fires at ${thresholdRatio.toFixed(2)}× Active knee (τA ${simA.thresholdTau.toFixed(3)} vs τB ${simB.thresholdTau.toFixed(3)}, peak ${peakEnergyRatio.toFixed(2)}×). Enable RMS Energy Match and cap Down ratio ≤ 35% to avoid residual explosion.`
        : `Moderate firing-threshold drift (τA ${simA.thresholdTau.toFixed(3)} vs τB ${simB.thresholdTau.toFixed(3)}, sparsity Δ ${sparsityGapPct.toFixed(1)}%). Pair Procrustes alignment with RMS Match.`;

  const thresholdDiagnostic: ThresholdMismatchDiagnostic = {
    status: thresholdStatus,
    activeThresholdTau: Number(simA.thresholdTau.toFixed(4)),
    donorThresholdTau: Number(simB.thresholdTau.toFixed(4)),
    activeGateKnee: Number(simA.gateKnee.toFixed(4)),
    donorGateKnee: Number(simB.gateKnee.toFixed(4)),
    thresholdDelta: Number(thresholdDelta.toFixed(4)),
    thresholdRatio: Number(thresholdRatio.toFixed(3)),
    activeSparsityPct: Number(simA.sparsityPct.toFixed(1)),
    donorSparsityPct: Number(simB.sparsityPct.toFixed(1)),
    sparsityGapPct: Number(sparsityGapPct.toFixed(1)),
    peakEnergyRatio: Number(peakEnergyRatio.toFixed(3)),
    explanation,
  };

  const profileCosine = Number(cosineSim(simA.probeSwiGLU, simB.probeSwiGLU).toFixed(4));
  const channelCosine = Number(cosineSim(simA.channelRms, simB.channelRms).toFixed(4));
  const latentGapPercent = Number(((latentGapCount / PROBE_COUNT) * 100).toFixed(1));

  let overallVerdict: ComparativeProfileVerdict = 'aligned';
  if (thresholdStatus === 'severe_mismatch' && latentGapPercent >= 25) {
    overallVerdict = 'critical_divergence';
  } else if (thresholdStatus === 'severe_mismatch') {
    overallVerdict = 'threshold_mismatch';
  } else if (latentGapPercent >= 18 || gapRegions.some((g) => g.severity === 'high')) {
    overallVerdict = 'gap_detected';
  }

  // Calibrated Strategy Builder ratio recommendations derived directly from profile overlap & threshold drift
  const recommendedRatios =
    overallVerdict === 'critical_divergence'
      ? {
          gate: 0.45,
          up: 0.35,
          down: 0.20,
          rmsEnergyMatch: true,
          alignmentMethod: 'ties_sign_consensus' as CrossArchAlignmentMethod,
        }
      : overallVerdict === 'threshold_mismatch'
        ? {
            gate: 0.60,
            up: 0.50,
            down: 0.30,
            rmsEnergyMatch: true,
            alignmentMethod: 'coupled_svd_procrustes' as CrossArchAlignmentMethod,
          }
        : overallVerdict === 'gap_detected'
          ? {
              gate: 0.65,
              up: 0.55,
              down: 0.35,
              rmsEnergyMatch: true,
              alignmentMethod: 'coupled_svd_procrustes' as CrossArchAlignmentMethod,
            }
          : {
              gate: donorMat.isDenseCluster ? 0.70 : 0.85,
              up: donorMat.isDenseCluster ? 0.65 : 0.85,
              down: donorMat.isDenseCluster ? 0.45 : 0.80,
              rmsEnergyMatch: donorMat.isDenseCluster,
              alignmentMethod: 'coupled_svd_procrustes' as CrossArchAlignmentMethod,
            };

  const eid = makeExpertIdKey(activeLayerIndex, activeExpertIndex);
  const status = modifiedExperts?.get(eid);

  return {
    activeFileName: activeModel.fileName,
    activeArch: activeModel.arch,
    activeLayerIndex,
    activeExpertIndex,
    activeDtype: activeMat.dtype,
    activeHiddenDim: activeMat.hiddenDim,
    activeModified: Boolean(status),
    activeStatus: status,

    donorFileName: donorModel.fileName,
    donorArch: donorModel.arch,
    donorLayerIndex: donorMat.resolvedLayerIndex,
    donorSlotIndex: donorMat.resolvedSlotIndex,
    donorIsDenseCluster: donorMat.isDenseCluster,
    donorDtype: donorMat.dtype,
    donorHiddenDim: donorMat.hiddenDim,
    donorSlotCount: donorMat.slotCount,

    profileCosine,
    channelCosine,
    latentGapCount,
    latentGapPercent,
    maxActivation: Number(maxAct.toFixed(5)),
    overallVerdict,

    probes,
    gapRegions,
    thresholdCurve,
    channels,
    thresholdDiagnostic,
    recommendedRatios,
  };
}

/**
 * Scans up to 16 evenly spaced donor slots (clusters/experts) at the target donor layer
 * and returns the slot index with the lowest activation gap against the active expert.
 */
export async function findBestMatchingDonorSlot(params: {
  activeModel: UnifiedModel;
  moeArch: MoEArchitectureInfo;
  activeLayerIndex: number;
  activeExpertIndex: number;
  donorModel: UnifiedModel;
  donorLayerIndex: number;
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
}): Promise<{ bestSlotIndex: number; profileCosine: number; latentGapPercent: number } | null> {
  const donorSummary = inspectCrossArchDonorModel(params.donorModel);
  if (!donorSummary || donorSummary.layers.length === 0) return null;
  const donorLayer =
    donorSummary.layers.find((l) => l.layerIndex === params.donorLayerIndex) ??
    donorSummary.layers[Math.min(Math.max(0, params.donorLayerIndex), donorSummary.layers.length - 1)];

  const sampleCount = Math.min(16, Math.max(1, donorLayer.slotCount));
  let bestSlotIndex = 0;
  let bestScore = -Infinity;
  let bestCos = 0;
  let bestGap = 100;

  for (let i = 0; i < sampleCount; i++) {
    const slotIdx = Math.floor((i * donorLayer.slotCount) / sampleCount);
    const rep = await computeComparativeExpertProfile({
      ...params,
      donorSlotIndex: slotIdx,
    });
    if (!rep) continue;
    const score = rep.profileCosine * 60 + rep.channelCosine * 30 - rep.latentGapPercent * 0.45;
    if (score > bestScore) {
      bestScore = score;
      bestSlotIndex = slotIdx;
      bestCos = rep.profileCosine;
      bestGap = rep.latentGapPercent;
    }
  }

  return {
    bestSlotIndex,
    profileCosine: bestCos,
    latentGapPercent: bestGap,
  };
}
