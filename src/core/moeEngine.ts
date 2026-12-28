import {
  byotPairedActivationsForTensor,
  type ByotTelemetry,
  type DecodedByotPairedActivations,
} from './byotTelemetry';
import { applyNeuronPermutation, hungarianAssignment } from './expertMatching';
import {
  rectangularProcrustes,
  transportTaskVector,
  type ProcrustesTransportMode,
} from './procrustesTransport';
import {
  decodeTensorBytesToFloat32,
  dequantizeBlock,
  encodeFloat32ToTensorBytes,
  encodeFloat32ToTensorBytesWithCertificates,
  getDtypeSpecForName,
  summarizeQuantCertificates,
  type BlockQuantCertificate,
  type Fp4ScaleSearchOptions,
  type QuantCertificateSummary,
  type ScaleSearchTier,
} from './quantCodecs';
import { readTensorColumnBands } from './tensorIO';
import {
  ByteSliceSource,
  CompositeByteSegment,
  TensorRecord,
  UnifiedModel,
} from './types';
import { mulberry32, sha256Hex } from './weightMath';
import {
  calibrateTransplantedRouterRow,
  type CrossArchRouterCalibrationInput,
  type CrossArchRouterCalibrationReceipt,
} from './routerCalibration';
import type {
  CompiledExpertStrategyPlan,
  ResolvedStrategyOperation,
  StrategyDonorId,
} from './expertStrategy';

export type { CrossArchRouterCalibrationInput, CrossArchRouterCalibrationReceipt };

/**
 * Phase 4 (WP 4.1) scale-search tier, plumbed through the MoE edit path.
 * Lane A landed `options?: Fp4ScaleSearchOptions` (`{ scaleSearch?: 'fast' |
 * 'exhaustive' }`) on both `encodeFloat32ToTensorBytes` and
 * `encodeFloat32ToTensorBytesWithCertificates` in quantCodecs.ts; these
 * re-exports keep that single source of truth. Default (omitted/`'fast'`) is
 * byte-identical to the pre-Phase-4 encoders.
 */
export type { Fp4ScaleSearchOptions, ScaleSearchTier };
export type ScaleSearchOptions = Fp4ScaleSearchOptions;

export type MoEProjectionKey = 'gate' | 'up' | 'down' | 'router';
export type MoESharedRoleKey =
  | 'shared_gate_projection'
  | 'shared_up'
  | 'shared_down'
  | 'shared_router_gate';

export interface MoESharedExpertTensor {
  role: MoESharedRoleKey;
  tensor: TensorRecord;
}
export type MoEExpertStatus = 'edited' | 'pasted' | 'ablated' | 'cross_arch_mixed';
export type MoELayoutMode = 'stack' | 'cylinder' | 'layer-focus';
export type MoEColorMode = 'router' | 'health' | 'edits' | 'rms';
export type MoEExpertHealthGrade = 'best' | 'healthy' | 'redundant' | 'degrading' | 'n-a';
export type CrossArchAlignmentMethod =
  | 'calibrated_procrustes_hungarian'
  | 'coupled_svd_procrustes'
  | 'ties_sign_consensus'
  | 'salience_subspace_fold';

export interface CrossArchAlignmentReceipt {
  method: CrossArchAlignmentMethod;
  transportMode?: ProcrustesTransportMode;
  basisCorrespondence:
    | 'verified_calibrated_procrustes_hungarian'
    | 'unverified_degenerate_calibration'
    | 'uncalibrated_legacy';
  rankUsed?: number;
  outputRankUsed?: number;
  verificationRefusalReason?: string;
  alignmentResidual?: number;
  orthogonalityError?: number;
  outputAlignmentResidual?: number;
  outputOrthogonalityError?: number;
  hungarianTotalCost?: number;
  matchedNeurons?: number;
  calibrationDataset?: string;
  sourceCheckpoint?: string;
  targetCheckpoint?: string;
  tokenCount?: number;
  tensorSha256: {
    gate: string;
    up: string;
    down: string;
    combined: string;
  };
  targetShapes: {
    gate: [number, number];
    up: [number, number];
    down: [number, number];
  };
  targetDtype: string;
}

export interface MoEExpertBinaryDiff {
  layerIndex: number;
  expertIndex: number;
  changedBytes: number;
  totalBytes: number;
  byteDiffPct: number;
  l2Delta: number;
  baseSha256: string;
  currentSha256: string;
  origin: MoEExpertStatus;
  touchedProjections: MoEProjectionKey[];
  measuredRms?: number;
  measuredRouterRms?: number;
  updatedAt: number;
}

export interface MoETransferProvenance {
  id: string;
  kind: 'single_expert_paste' | 'full_layer_copy' | 'cross_arch_mix';
  sourceModelFileName: string;
  sourceArch: string;
  sourceLayerIndex: number;
  sourceSlotIndex?: number;
  targetLayerIndex: number;
  targetExpertIndex?: number;
  targetExpertEnd?: number;
  alignmentMethod: 'exact_binary' | 'blended' | 'adapted_requant' | CrossArchAlignmentMethod;
  blendAlpha: number;
  projections: MoEProjectionKey[];
  byteLength: number;
  sha256: string;
  validated: boolean;
  recordedAt: number;
  alignmentReceipt?: CrossArchAlignmentReceipt;
}

export interface MoEExpertHealthMetric {
  layerIndex: number;
  expertIndex: number;
  reapScore: number; // Router-weighted norm saliency (0..1)
  hopeUniqueness: number; // Cooperative uniqueness vs sibling Top-K experts (0..1)
  kurtosisRisk: number; // Heavy-tail outlier / instability risk (0..1)
  swigluBalance: number; // Gate/Up/Down energy harmony (0..1)
  qualityScore: number | null; // Composite 0..100, or null when unmeasured
  grade: MoEExpertHealthGrade;
  reason: string;
}

export interface MoEHealthReport {
  totalExperts: number;
  bestCount: number;
  healthyCount: number;
  redundantCount: number;
  degradingCount: number;
  unmeasuredCount: number;
  avgQuality: number | null;
  topBestExperts: MoEExpertHealthMetric[];
  topWorstExperts: MoEExpertHealthMetric[];
  expertMap: Map<string, MoEExpertHealthMetric>;
}

export interface CrossArchDonorLayerInfo {
  layerIndex: number;
  isDenseFFN: boolean;
  hiddenDim: number;
  ffnDim: number;
  slotCount: number; // 128 for Qwen MoE, or partitioned SwiGLU neuron clusters (e.g. 32) for Dense Inkling
  dtype: string;
  gateTensor: TensorRecord;
  upTensor: TensorRecord;
  downTensor: TensorRecord;
}

export interface CrossArchDonorSummary {
  modelId: string;
  fileName: string;
  arch: string;
  isDenseFFN: boolean;
  hiddenDim: number;
  ffnDim: number;
  layerCount: number;
  slotsPerLayer: number;
  dtype: string;
  layers: CrossArchDonorLayerInfo[];
}

export interface MoELayerRecord {
  layerIndex: number;
  expertCount: number;
  expertsUsed: number;
  routerTensor?: TensorRecord;
  gateTensor?: TensorRecord;
  upTensor?: TensorRecord;
  downTensor?: TensorRecord;
  perExpertGateTensors?: Map<number, TensorRecord>;
  perExpertUpTensors?: Map<number, TensorRecord>;
  perExpertDownTensors?: Map<number, TensorRecord>;
  sharedExpertTensors?: MoESharedExpertTensor[];
  expertGateShape: [number, number];
  expertUpShape: [number, number];
  expertDownShape: [number, number];
  dtype: string;
  bytesPerExpertProjection: Record<MoEProjectionKey, number>;
  totalBytesPerExpert: number;
  routerScores: Float32Array;
  topKIndices: number[];
  expertRms: Float32Array;
  isMeasured: boolean;
  isSyntheticDemo?: boolean;
  hasMeasuredRoutingSidecar?: boolean;
  expertRmsKind?: 'router_derived' | 'ffn_weight' | 'unavailable';
  realMetricKind?: 'hf_router_bias' | 'hf_router_weight_l2' | 'measured_routing_sidecar';
  realMetricsSourceTensor?: string;
}

export interface MoEArchitectureInfo {
  modelId: string;
  modelFileName: string;
  arch: string;
  layerCount: number;
  expertsPerLayer: number;
  expertsUsed: number;
  totalExperts: number;
  totalMoEBytes: number;
  dtype: string;
  metricsSource: 'hf_real' | 'synthetic_demo';
  metricsLabel: string;
  layers: MoELayerRecord[];
}

export interface MoEExpertBinarySlice {
  projection: MoEProjectionKey;
  sourceTensorName: string;
  dtype: string;
  shape: number[];
  rawBytes: Uint8Array;
  sha256: string;
}

export interface MoELayerBinarySourceRef {
  tensorName: string;
  dtype: string;
  logicalShape: number[];
  byteLength: number;
  byteOffset: number;
  source?: ByteSliceSource;
  rawBytes?: Uint8Array;
  compositeSegments?: CompositeByteSegment[];
  sparseExpertOverrides?: Map<number, Uint8Array>;
}

export interface MoEClipboardPayload {
  kind: 'single_expert' | 'full_layer';
  id: string;
  copiedAt: number;
  sourceModelFileName: string;
  sourceArch: string;
  sourceLayerIndex: number;
  sourceExpertIndex?: number;
  expertCount: number;
  dtype: string;
  totalBytes: number;
  fingerprintSha256: string;
  slices?: Partial<Record<MoEProjectionKey, MoEExpertBinarySlice>>;
  layerSources?: Partial<Record<MoEProjectionKey, MoELayerBinarySourceRef>>;
}

export type MoEExpertEditOp =
  | { kind: 'scale'; factor: number }
  | { kind: 'ablate' }
  | { kind: 'prune_threshold'; threshold: number }
  | { kind: 'prune_percent'; percent: number }
  | { kind: 'clamp'; min: number; max: number }
  | { kind: 'gaussian_noise'; sigma: number; seed?: number }
  | { kind: 'patch_byte'; byteIndex: number; newByteValue: number };

export interface MoE3DSceneData {
  totalExperts: number;
  visibleExperts: number;
  layoutMode: MoELayoutMode;
  colorMode: MoEColorMode;
  selectedLayer: number;
  selectedExpert: number;
  positions: Float32Array;
  scales: Float32Array;
  colors: Float32Array;
  layerIndices: Int32Array;
  expertIndices: Int32Array;
  isActiveTopK: Uint8Array;
  changedBeaconPositions: Float32Array;
  changedBeaconColors: Float32Array;
  changedExpertCount: number;
  routerHubPositions: Float32Array;
  routerHubLayers: Int32Array;
  sharedPillarPositions: Float32Array;
  sharedPillarLayers: Int32Array;
  sharedPillarRoles: MoESharedRoleKey[];
  sharedPillarTensors: TensorRecord[];
  routeLinePositions: Float32Array;
  routeLineColors: Float32Array;
  /** Maps makeExpertIdKey(layerIndex, expertIndex) -> instanced mesh index */
  expertInstanceLookup: Map<string, number>;
  /** Maps layerIndex -> router hub index */
  layerHubLookup: Map<number, number>;
  /** Maps layerIndex -> base Y coordinate of the layer */
  layerBaseY: Map<number, number>;
  /** Per rendered layer, instanced indices of active Top-K experts */
  layerTopKInstances: Int32Array[];
  bounds: {
    min: [number, number, number];
    max: [number, number, number];
    center: [number, number, number];
    radius: number;
  };
}

export interface MoECompatibilityReport {
  mode: 'exact_binary' | 'adapted_requant' | 'incompatible';
  summary: string;
  perProjection: Record<MoEProjectionKey, 'exact' | 'adapt' | 'missing'>;
}

import { makeExpertIdKey, makeExpertSliceKey, parseExpertSliceKey } from './moeKeys';
export { makeExpertIdKey, makeExpertSliceKey, parseExpertSliceKey };

function readMetaNumber(model: UnifiedModel, suffix: string): number | null {
  for (const entry of model.metadata) {
    if (entry.isDeleted) continue;
    if (entry.key === suffix || entry.key.endsWith(`.${suffix}`)) {
      const n = Number(entry.value);
      if (Number.isFinite(n) && n > 0) return n;
    }
  }
  return null;
}

/**
 * Compute exact byte offset and byte length of one expert slice inside a packed 3D tensor
 * ([E, rows, cols]) or router 2D tensor ([E, hidden]).
 */
export function getExpertSliceByteRange(
  tensor: TensorRecord,
  expertIndex: number,
  expertCountOverride?: number,
): {
  relativeByteOffset: number;
  byteLength: number;
  elementCount: number;
  sliceShape: number[];
} {
  const shape = tensor.logicalShape;
  const isPacked3D = shape.length >= 3;
  const isRouter2D = shape.length === 2 && tensor.role === 'ffn_router';
  const numExperts = Math.max(1, expertCountOverride ?? (isPacked3D || isRouter2D ? shape[0] : 1));
  const clampedExpert = Math.max(0, Math.min(numExperts - 1, expertIndex));

  if (!isPacked3D && !isRouter2D) {
    return {
      relativeByteOffset: 0,
      byteLength: tensor.byteLength,
      elementCount: tensor.elementCount,
      sliceShape: [...shape],
    };
  }

  const isTransposedRouter =
    isRouter2D && shape.length === 2 && shape[1] === numExperts && shape[0] !== numExperts;
  const sliceShape = isTransposedRouter ? [shape[0]] : shape.slice(1);
  const sliceElems = sliceShape.reduce((a, b) => a * b, 1);
  const spec = getDtypeSpecForName(tensor.dtype);
  const blockElems = Math.max(1, spec.blockElements);
  const blockBytes = Math.max(1, spec.bytesPerBlock);
  const sliceBytes = Math.ceil(sliceElems / blockElems) * blockBytes;
  const relativeByteOffset = clampedExpert * sliceBytes;
  const clampedLen = Math.max(0, Math.min(sliceBytes, tensor.byteLength - relativeByteOffset));

  return {
    relativeByteOffset,
    byteLength: clampedLen,
    elementCount: sliceElems,
    sliceShape,
  };
}

/**
 * Inspect any UnifiedModel and extract its complete Mixture-of-Experts topology
 * (packed 3D *_exps tensors OR per-expert ffn_gate.E.weight tensors + router gates).
 * Returns null for dense non-MoE models.
 */
export function extractMoEArchitecture(
  model: UnifiedModel,
  modifiedExperts?: Map<string, MoEExpertStatus>,
  expertBinaryDiffs?: Map<string, MoEExpertBinaryDiff>,
): MoEArchitectureInfo | null {
  const metaExpertCount = readMetaNumber(model, 'expert_count');
  const metaExpertsUsed = readMetaNumber(model, 'expert_used_count') ?? 2;

  const layerMap = new Map<
    number,
    {
      routerTensor?: TensorRecord;
      gateTensor?: TensorRecord;
      upTensor?: TensorRecord;
      downTensor?: TensorRecord;
      perExpertGateTensors: Map<number, TensorRecord>;
      perExpertUpTensors: Map<number, TensorRecord>;
      perExpertDownTensors: Map<number, TensorRecord>;
      sharedExpertTensors: MoESharedExpertTensor[];
    }
  >();

  const ensureLayer = (layerIdx: number) => {
    let entry = layerMap.get(layerIdx);
    if (!entry) {
      entry = {
        perExpertGateTensors: new Map(),
        perExpertUpTensors: new Map(),
        perExpertDownTensors: new Map(),
        sharedExpertTensors: [],
      };
      layerMap.set(layerIdx, entry);
    }
    return entry;
  };

  let detectedPackedExperts = 0;
  let detectedSplitExperts = 0;

  for (const t of model.tensors) {
    if (t.layerIndex === null || t.layerIndex < 0 || t.layerIndex >= 9000) continue;
    // Skip quantization scale sidecars so they never shadow actual weight matrices
    if (/(?:weight_scale|input_scale|_scale_2|_scale_inv|\.scale)$/i.test(t.name)) continue;
    const l = ensureLayer(t.layerIndex);

    // Always-active shared expert tensors (never counted as routed slots)
    if (/shared_expert_gate(?:\.weight)?$/i.test(t.name)) {
      l.sharedExpertTensors.push({ role: 'shared_router_gate', tensor: t });
      continue;
    }
    const sharedProjMatch = t.name.match(
      /(?:shared_experts?\.(gate|up|down)_proj|ffn_(gate|up|down)_shexp)(?:\.weight)?$/i,
    );
    if (sharedProjMatch) {
      const token = (sharedProjMatch[1] ?? sharedProjMatch[2] ?? '').toLowerCase();
      const role: MoESharedRoleKey =
        token === 'gate'
          ? 'shared_gate_projection'
          : token === 'up'
            ? 'shared_up'
            : 'shared_down';
      l.sharedExpertTensors.push({ role, tensor: t });
      continue;
    }

    // Packed 3D expert tensors (GGUF *_exps, HF experts.*, ERGO feed_forward.{up,down}_proj)
    if (
      /ffn_gate_exps|experts\.gate_proj|experts\.w1\.weight|feed_forward\.gate_proj\.weight|w1\.weight/i.test(t.name) &&
      t.logicalShape.length >= 3
    ) {
      l.gateTensor = t;
      detectedPackedExperts = Math.max(detectedPackedExperts, t.logicalShape[0]);
      continue;
    }
    if (
      /ffn_up_exps|experts\.up_proj|experts\.w3\.weight|feed_forward\.up_proj\.weight|w3\.weight/i.test(t.name) &&
      t.logicalShape.length >= 3
    ) {
      l.upTensor = t;
      detectedPackedExperts = Math.max(detectedPackedExperts, t.logicalShape[0]);
      continue;
    }
    if (
      /ffn_down_exps|experts\.down_proj|experts\.w2\.weight|feed_forward\.down_proj\.weight|w2\.weight/i.test(t.name) &&
      t.logicalShape.length >= 3
    ) {
      l.downTensor = t;
      detectedPackedExperts = Math.max(detectedPackedExperts, t.logicalShape[0]);
      continue;
    }
    if (
      (t.role === 'ffn_router' ||
        /ffn_gate_inp|(?:mlp|ffn|block_sparse_moe|feed_forward)\.(?:gate|gate_kernel|router)(?:\.weight)?$/i.test(t.name)) &&
      !/bias|correction/i.test(t.name) &&
      t.logicalShape.length >= 2
    ) {
      l.routerTensor = t;
      continue;
    }

    // Per-expert split tensors (e.g. blk.0.ffn_gate.3.weight or layers.0.mlp.experts.3.gate_proj.weight)
    const splitMatch = t.name.match(/(?:ffn_(gate|up|down)|experts\.(\d+)\.(gate|up|down|w1|w2|w3))(?:\.(\d+))?/i);
    if (splitMatch) {
      const kindToken = (splitMatch[1] ?? splitMatch[3] ?? '').toLowerCase();
      const kindRaw =
        kindToken === 'w1' ? 'gate' : kindToken === 'w3' ? 'up' : kindToken === 'w2' ? 'down' : kindToken;
      const expStr = splitMatch[2] ?? splitMatch[4];
      if (expStr !== undefined && (kindRaw === 'gate' || kindRaw === 'up' || kindRaw === 'down')) {
        const eIdx = Number.parseInt(expStr, 10);
        if (Number.isFinite(eIdx) && eIdx >= 0) {
          detectedSplitExperts = Math.max(detectedSplitExperts, eIdx + 1);
          if (kindRaw === 'gate') l.perExpertGateTensors.set(eIdx, t);
          else if (kindRaw === 'up') l.perExpertUpTensors.set(eIdx, t);
          else l.perExpertDownTensors.set(eIdx, t);
        }
      }
    }
  }

  const expertsPerLayer = Math.max(metaExpertCount ?? 0, detectedPackedExperts, detectedSplitExperts);
  if (expertsPerLayer < 2) return null;

  const sortedLayerIndices = Array.from(layerMap.keys())
    .filter((lIdx) => {
      const entry = layerMap.get(lIdx)!;
      return Boolean(
        entry.gateTensor ||
          entry.upTensor ||
          entry.downTensor ||
          entry.perExpertGateTensors.size > 0 ||
          entry.perExpertUpTensors.size > 0 ||
          entry.perExpertDownTensors.size > 0,
      );
    })
    .sort((a, b) => a - b);

  if (sortedLayerIndices.length === 0) return null;

  const expertsUsed = Math.max(1, Math.min(expertsPerLayer, metaExpertsUsed));
  let totalMoEBytes = 0;
  let primaryDtype = 'NVFP4';
  let realProfiledLayers = 0;

  const layers: MoELayerRecord[] = sortedLayerIndices.map((layerIndex) => {
    const entry = layerMap.get(layerIndex)!;
    const gateT = entry.gateTensor ?? entry.perExpertGateTensors.get(0);
    const upT = entry.upTensor ?? entry.perExpertUpTensors.get(0);
    const downT = entry.downTensor ?? entry.perExpertDownTensors.get(0);
    const routerT = entry.routerTensor;

    const dtype = gateT?.dtype ?? upT?.dtype ?? downT?.dtype ?? 'F16';
    primaryDtype = dtype;

    const gateRange = gateT
      ? getExpertSliceByteRange(gateT, 0, entry.gateTensor ? expertsPerLayer : 1)
      : { byteLength: 0, sliceShape: [0, 0] };
    const upRange = upT
      ? getExpertSliceByteRange(upT, 0, entry.upTensor ? expertsPerLayer : 1)
      : { byteLength: 0, sliceShape: [0, 0] };
    const downRange = downT
      ? getExpertSliceByteRange(downT, 0, entry.downTensor ? expertsPerLayer : 1)
      : { byteLength: 0, sliceShape: [0, 0] };
    const routerRange = routerT
      ? getExpertSliceByteRange(routerT, 0, expertsPerLayer)
      : { byteLength: 0, sliceShape: [0] };

    const bytesPerExpertProjection: Record<MoEProjectionKey, number> = {
      gate: gateRange.byteLength,
      up: upRange.byteLength,
      down: downRange.byteLength,
      router: routerRange.byteLength,
    };
    const totalBytesPerExpert =
      bytesPerExpertProjection.gate +
      bytesPerExpertProjection.up +
      bytesPerExpertProjection.down +
      bytesPerExpertProjection.router;

    totalMoEBytes +=
      (entry.gateTensor?.byteLength ?? bytesPerExpertProjection.gate * expertsPerLayer) +
      (entry.upTensor?.byteLength ?? bytesPerExpertProjection.up * expertsPerLayer) +
      (entry.downTensor?.byteLength ?? bytesPerExpertProjection.down * expertsPerLayer) +
      (routerT?.byteLength ?? 0);

    const routerScores = new Float32Array(expertsPerLayer);
    const expertRms = new Float32Array(expertsPerLayer);
    const scored: { e: number; score: number }[] = [];

    const realLayer = model.realMoEMetrics?.layers[layerIndex];
    let realMetricKind: 'hf_router_bias' | 'hf_router_weight_l2' | 'measured_routing_sidecar' | undefined;
    let realMetricsSourceTensor: string | undefined;
    let expertRmsKind: 'router_derived' | 'ffn_weight' | 'unavailable' = 'unavailable';
    let isMeasured = false;
    let isSyntheticDemo = false;
    let hasMeasuredRoutingSidecar = false;

    if (realLayer && realLayer.routerScores.length === expertsPerLayer) {
      // 100% REAL Hugging Face static router priors (zero PRNG, zero fake edit multipliers)
      isMeasured = true;
      isSyntheticDemo = false;
      hasMeasuredRoutingSidecar = Boolean(
        realLayer.hasMeasuredRoutingSidecar || realLayer.metricKind === 'measured_routing_sidecar',
      );
      realProfiledLayers++;
      realMetricKind = realLayer.metricKind;
      realMetricsSourceTensor = realLayer.sourceTensor;
      const hasRealRms = Array.isArray(realLayer.expertRms) && realLayer.expertRms.length === expertsPerLayer;
      expertRmsKind = realLayer.expertRmsKind ?? (hasRealRms ? 'router_derived' : 'unavailable');
      // Prevent unit mismatch: diff.measuredRouterRms is a 2D router weight matrix row L2 norm,
      // so it can ONLY be normalized by realLayer.maxRaw when realLayer is also 2D router weight L2 norm
      // (never divide 2D router weight L2 norm by maxRaw of a 1D bias tensor!).
      const canNormalizeRouterRms =
        realLayer.metricKind === 'hf_router_weight_l2' && realLayer.maxRaw > 0;
      for (let e = 0; e < expertsPerLayer; e++) {
        const rawScore = realLayer.routerScores[e] ?? 0;
        const rawRms = hasRealRms ? (realLayer.expertRms![e] ?? 0) : 0;
        const idKey = makeExpertIdKey(layerIndex, e);
        const status = modifiedExperts?.get(idKey);
        const diff = expertBinaryDiffs?.get(idKey);
        const adjustedScore =
          status === 'ablated'
            ? 0.0
            : canNormalizeRouterRms && diff?.measuredRouterRms !== undefined
              ? Math.min(1, diff.measuredRouterRms / realLayer.maxRaw)
              : rawScore;
        routerScores[e] = adjustedScore;
        if (status === 'ablated') {
          expertRms[e] = 0.0;
        } else if (expertRmsKind === 'router_derived' && diff?.measuredRouterRms !== undefined) {
          // Keep router-derived RMS in consistent router gate row RMS units across all experts in the layer
          expertRms[e] = diff.measuredRouterRms;
        } else if (expertRmsKind === 'ffn_weight' && diff?.measuredRms !== undefined) {
          // Keep FFN weight RMS in consistent FFN weight RMS units across all experts in the layer
          expertRms[e] = diff.measuredRms;
        } else {
          expertRms[e] = hasRealRms ? rawRms : 0;
        }
        scored.push({ e, score: adjustedScore });
      }
    } else if (model.realMoEMetrics) {
      // US-004: Unmeasured HF layer — explicitly flag isMeasured=false and NEVER copy/rotate another layer's router scores
      isMeasured = false;
      isSyntheticDemo = false;
      hasMeasuredRoutingSidecar = false;
      expertRmsKind = 'unavailable';
    } else {
      // Offline synthetic fixture — NEVER mark synthetic demo router scores as isMeasured=true!
      isMeasured = false;
      isSyntheticDemo = true;
      expertRmsKind = 'ffn_weight';
      const previewSeedBytes = routerT?.previewBytes ?? gateT?.previewBytes;
      const baseSeed =
        (layerIndex + 1) * 2654435761 ^
        (previewSeedBytes && previewSeedBytes.byteLength >= 4
          ? (previewSeedBytes[0] |
              (previewSeedBytes[1] << 8) |
              (previewSeedBytes[2] << 16) |
              (previewSeedBytes[3] << 24))
          : model.fileName.length * 9187);
      const rng = mulberry32(baseSeed >>> 0);
      const baseRms = gateT?.previewRms ?? upT?.previewRms ?? 0.14;

      for (let e = 0; e < expertsPerLayer; e++) {
        const raw = Math.pow(rng(), 1.65);
        const simRms = baseRms * (0.72 + rng() * 0.56);
        const idKey = makeExpertIdKey(layerIndex, e);
        const status = modifiedExperts?.get(idKey);
        const diff = expertBinaryDiffs?.get(idKey);
        const adjustedScore =
          status === 'ablated'
            ? 0.0
            : diff?.measuredRouterRms !== undefined
              ? Math.min(1, diff.measuredRouterRms)
              : raw;
        routerScores[e] = adjustedScore;
        if (status === 'ablated') {
          expertRms[e] = 0.0;
        } else if (diff?.measuredRms !== undefined) {
          expertRms[e] = diff.measuredRms;
        } else {
          expertRms[e] = simRms;
        }
        scored.push({ e, score: adjustedScore });
      }
    }

    scored.sort((a, b) => b.score - a.score);
    const topKIndices = scored.length > 0 ? scored.slice(0, expertsUsed).map((s) => s.e) : [];

    const toPair = (sh: number[]): [number, number] =>
      sh.length >= 2 ? [sh[sh.length - 2], sh[sh.length - 1]] : [1, sh[0] ?? 1];

    return {
      layerIndex,
      expertCount: expertsPerLayer,
      expertsUsed,
      routerTensor: routerT,
      gateTensor: entry.gateTensor,
      upTensor: entry.upTensor,
      downTensor: entry.downTensor,
      perExpertGateTensors: entry.perExpertGateTensors.size > 0 ? entry.perExpertGateTensors : undefined,
      perExpertUpTensors: entry.perExpertUpTensors.size > 0 ? entry.perExpertUpTensors : undefined,
      perExpertDownTensors: entry.perExpertDownTensors.size > 0 ? entry.perExpertDownTensors : undefined,
      sharedExpertTensors: entry.sharedExpertTensors.length > 0 ? entry.sharedExpertTensors : undefined,
      expertGateShape: toPair(gateRange.sliceShape),
      expertUpShape: toPair(upRange.sliceShape),
      expertDownShape: toPair(downRange.sliceShape),
      dtype,
      bytesPerExpertProjection,
      totalBytesPerExpert,
      routerScores,
      topKIndices,
      expertRms,
      isMeasured,
      isSyntheticDemo,
      hasMeasuredRoutingSidecar,
      expertRmsKind,
      realMetricKind,
      realMetricsSourceTensor,
    };
  });

  const metricsSource: 'hf_real' | 'synthetic_demo' = realProfiledLayers > 0 ? 'hf_real' : 'synthetic_demo';
  const metricsLabel =
    realProfiledLayers > 0
      ? model.realMoEMetrics?.sourceLabel ?? `Live HF Router Metrics · ${realProfiledLayers}/${layers.length}L`
      : 'Synthetic Demo Metrics';

  return {
    modelId: model.id,
    modelFileName: model.fileName,
    arch: model.arch,
    layerCount: layers.length,
    expertsPerLayer,
    expertsUsed,
    totalExperts: layers.length * expertsPerLayer,
    totalMoEBytes,
    dtype: primaryDtype,
    metricsSource,
    metricsLabel,
    layers,
  };
}

export function resolveMoEProjectionTensor(
  layer: MoELayerRecord,
  projection: MoEProjectionKey,
  expertIndex: number,
): { tensor: TensorRecord; isPacked: boolean } | null {
  if (projection === 'router') {
    return layer.routerTensor ? { tensor: layer.routerTensor, isPacked: true } : null;
  }
  if (projection === 'gate') {
    if (layer.gateTensor) return { tensor: layer.gateTensor, isPacked: true };
    const split = layer.perExpertGateTensors?.get(expertIndex);
    return split ? { tensor: split, isPacked: false } : null;
  }
  if (projection === 'up') {
    if (layer.upTensor) return { tensor: layer.upTensor, isPacked: true };
    const split = layer.perExpertUpTensors?.get(expertIndex);
    return split ? { tensor: split, isPacked: false } : null;
  }
  if (layer.downTensor) return { tensor: layer.downTensor, isPacked: true };
  const split = layer.perExpertDownTensors?.get(expertIndex);
  return split ? { tensor: split, isPacked: false } : null;
}

/**
 * Read a single slice of bytes from a CompositeByteSegment[] list (used when a full layer
 * was transplanted zero-copy via layerBinaryOverrides).
 */
async function readSliceFromSegments(
  segments: CompositeByteSegment[],
  start: number,
  end: number,
): Promise<Uint8Array> {
  const length = Math.max(0, end - start);
  const out = new Uint8Array(length);
  let outPos = 0;
  let segCursor = 0;

  for (const seg of segments) {
    const segLen = seg.kind === 'bytes' ? seg.bytes.byteLength : seg.length;
    const segEnd = segCursor + segLen;
    if (segEnd > start && segCursor < end) {
      const overlapStart = Math.max(start, segCursor);
      const overlapEnd = Math.min(end, segEnd);
      const copyLen = overlapEnd - overlapStart;
      const localOff = overlapStart - segCursor;
      if (seg.kind === 'bytes') {
        out.set(seg.bytes.subarray(localOff, localOff + copyLen), outPos);
      } else if (seg.kind === 'slice') {
        const chunk = await seg.source.readSlice(seg.start + localOff, seg.start + localOff + copyLen);
        out.set(chunk.subarray(0, copyLen), outPos);
      }
      // zeros segment leaves out zeroed
      outPos += copyLen;
    }
    segCursor = segEnd;
    if (segCursor >= end) break;
  }
  return out;
}

export async function readFullTensorBytes(
  tensor: TensorRecord,
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>,
  rawOverlays?: Map<string, Uint8Array>,
): Promise<Uint8Array | null> {
  const layerOver = layerBinaryOverrides?.get(tensor.name);
  if (layerOver) return readSliceFromSegments(layerOver, 0, tensor.byteLength);
  const fullRawOver = rawOverlays?.get(tensor.name);
  if (fullRawOver && fullRawOver.byteLength >= tensor.byteLength) return fullRawOver;
  if (tensor.rawBytes && tensor.rawBytes.byteLength >= tensor.byteLength) return tensor.rawBytes;
  if (tensor.source) return tensor.source.readSlice(tensor.byteOffset, tensor.byteOffset + tensor.byteLength);
  return null;
}

export function gatherTransposedRouterColumn(
  fullMatrixBytes: Uint8Array,
  H: number,
  E: number,
  elemBytes: number,
  expertIndex: number,
): Uint8Array {
  const clampedExp = Math.max(0, Math.min(E - 1, expertIndex));
  const rowStrideBytes = E * elemBytes;
  const gathered = new Uint8Array(H * elemBytes);
  for (let h = 0; h < H; h++) {
    const srcOff = h * rowStrideBytes + clampedExp * elemBytes;
    if (srcOff + elemBytes <= fullMatrixBytes.byteLength) {
      gathered.set(fullMatrixBytes.subarray(srcOff, srcOff + elemBytes), h * elemBytes);
    }
  }
  return gathered;
}

export async function runWithConcurrency<T, R>(
  items: readonly T[],
  concurrency: number,
  worker: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  if (items.length === 0) return [];
  const results: R[] = new Array(items.length);
  const n = Math.max(1, Math.min(concurrency, items.length));
  let cursor = 0;
  await Promise.all(
    Array.from({ length: n }, async () => {
      while (cursor < items.length) {
        const idx = cursor++;
        results[idx] = await worker(items[idx], idx);
      }
    }),
  );
  return results;
}

/**
 * Read the exact raw binary bytes for a single expert's projection (gate / up / down / router),
 * checking sparse expert overlays -> full-layer binary overrides -> rawOverlays -> disk stream.
 */
export async function readExpertProjectionBytes(
  layer: MoELayerRecord,
  projection: MoEProjectionKey,
  expertIndex: number,
  expertSliceOverlays?: Map<string, Uint8Array>,
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>,
  rawOverlays?: Map<string, Uint8Array>,
  maxReadBytes?: number,
): Promise<{
  tensor: TensorRecord;
  rawBytes: Uint8Array;
  scaleBytes?: Uint8Array;
  sliceShape: number[];
  elementCount: number;
  relativeByteOffset: number;
} | null> {
  const resolved = resolveMoEProjectionTensor(layer, projection, expertIndex);
  if (!resolved) return null;
  const { tensor, isPacked } = resolved;
  const range = getExpertSliceByteRange(tensor, expertIndex, isPacked ? layer.expertCount : 1);

  const sliceKey = makeExpertSliceKey(tensor.name, expertIndex);
  const sparseOver = expertSliceOverlays?.get(sliceKey);
  if (sparseOver) {
    return {
      tensor,
      rawBytes: new Uint8Array(sparseOver),
      sliceShape: range.sliceShape,
      elementCount: range.elementCount,
      relativeByteOffset: range.relativeByteOffset,
    };
  }

  // UB-012: Transposed [H, E] router matrices (e.g. ERGO gate_kernel [8192, 256]) must gather strided column `expertIndex`
  const isTransposedRouter =
    projection === 'router' &&
    tensor.logicalShape.length === 2 &&
    tensor.logicalShape[1] === layer.expertCount &&
    tensor.logicalShape[0] !== layer.expertCount;

  if (isTransposedRouter) {
    const H = tensor.logicalShape[0];
    const E = tensor.logicalShape[1];
    const spec = getDtypeSpecForName(tensor.dtype);
    const elemBytes = Math.max(1, spec.bytesPerBlock);
    if (spec.blockElements === 1) {
      const fullMatrixBytes = await readFullTensorBytes(tensor, layerBinaryOverrides, rawOverlays);
      if (!fullMatrixBytes) return null;
      const clampedExp = Math.max(0, Math.min(E - 1, expertIndex));
      return {
        tensor,
        rawBytes: gatherTransposedRouterColumn(fullMatrixBytes, H, E, elemBytes, clampedExp),
        sliceShape: [H],
        elementCount: H,
        relativeByteOffset: clampedExp * elemBytes,
      };
    }
  }

  const layerOver = layerBinaryOverrides?.get(tensor.name);
  if (layerOver) {
    const rawBytes = await readSliceFromSegments(
      layerOver,
      range.relativeByteOffset,
      range.relativeByteOffset + range.byteLength,
    );
    return {
      tensor,
      rawBytes,
      sliceShape: range.sliceShape,
      elementCount: range.elementCount,
      relativeByteOffset: range.relativeByteOffset,
    };
  }

  const fullRawOver = rawOverlays?.get(tensor.name);
  if (fullRawOver && fullRawOver.byteLength >= range.relativeByteOffset + range.byteLength) {
    return {
      tensor,
      rawBytes: fullRawOver.slice(range.relativeByteOffset, range.relativeByteOffset + range.byteLength),
      sliceShape: range.sliceShape,
      elementCount: range.elementCount,
      relativeByteOffset: range.relativeByteOffset,
    };
  }

  if (tensor.rawBytes && tensor.rawBytes.byteLength >= range.relativeByteOffset + range.byteLength) {
    return {
      tensor,
      rawBytes: tensor.rawBytes.slice(range.relativeByteOffset, range.relativeByteOffset + range.byteLength),
      sliceShape: range.sliceShape,
      elementCount: range.elementCount,
      relativeByteOffset: range.relativeByteOffset,
    };
  }

  if (tensor.source) {
    const start = tensor.byteOffset + range.relativeByteOffset;
    const readLen =
      maxReadBytes !== undefined && maxReadBytes > 0
        ? Math.min(range.byteLength, maxReadBytes)
        : range.byteLength;
    const [rawBytes, scaleBytes] = await Promise.all([
      tensor.source.readSlice(start, start + readLen),
      tensor.dtype.toUpperCase() === 'U8' && tensor.source.readScaleSlice
        ? tensor.source.readScaleSlice(start, start + readLen)
        : Promise.resolve(null),
    ]);
    return {
      tensor,
      rawBytes,
      scaleBytes: scaleBytes && scaleBytes.byteLength > 0 ? scaleBytes : undefined,
      sliceShape: range.sliceShape,
      elementCount: range.elementCount,
      relativeByteOffset: range.relativeByteOffset,
    };
  }

  return null;
}

/**
 * Capture an exact, SHA-256 verified binary snapshot of a single expert across Gate, Up, Down & Router
 * for pasting into another expert slot or another model.
 */
export async function captureSingleExpertClipboard(
  arch: MoEArchitectureInfo,
  layerIndex: number,
  expertIndex: number,
  expertSliceOverlays?: Map<string, Uint8Array>,
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>,
  rawOverlays?: Map<string, Uint8Array>,
): Promise<MoEClipboardPayload> {
  const layer = arch.layers.find((l) => l.layerIndex === layerIndex);
  if (!layer) throw new Error(`MoE layer blk.${layerIndex} not found.`);

  const projections: MoEProjectionKey[] = ['gate', 'up', 'down', 'router'];
  const slices: Partial<Record<MoEProjectionKey, MoEExpertBinarySlice>> = {};
  let totalBytes = 0;
  const hashChunks: Uint8Array[] = [];

  for (const proj of projections) {
    const res = await readExpertProjectionBytes(
      layer,
      proj,
      expertIndex,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
    );
    if (!res) continue;
    const digest = await sha256Hex(res.rawBytes);
    slices[proj] = {
      projection: proj,
      sourceTensorName: res.tensor.name,
      dtype: res.tensor.dtype,
      shape: res.sliceShape,
      rawBytes: res.rawBytes,
      sha256: digest,
    };
    totalBytes += res.rawBytes.byteLength;
    hashChunks.push(new TextEncoder().encode(`${proj}:${digest};`));
  }

  const combinedMeta = new Uint8Array(hashChunks.reduce((acc, c) => acc + c.byteLength, 0));
  let off = 0;
  for (const c of hashChunks) {
    combinedMeta.set(c, off);
    off += c.byteLength;
  }
  const fingerprintSha256 = await sha256Hex(combinedMeta);

  return {
    kind: 'single_expert',
    id: `moe_exp_${Date.now()}_${layerIndex}_${expertIndex}`,
    copiedAt: Date.now(),
    sourceModelFileName: arch.modelFileName,
    sourceArch: arch.arch,
    sourceLayerIndex: layerIndex,
    sourceExpertIndex: expertIndex,
    expertCount: layer.expertCount,
    dtype: layer.dtype,
    totalBytes,
    fingerprintSha256,
    slices,
  };
}

/**
 * Capture an entire MoE layer's binary references (zero-RAM for disk-streamed multi-GB checkpoints,
 * preserving any in-memory sparse expert edits) for cross-model layer binary transplant.
 */
export async function captureFullLayerClipboard(
  arch: MoEArchitectureInfo,
  layerIndex: number,
  expertSliceOverlays?: Map<string, Uint8Array>,
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>,
  rawOverlays?: Map<string, Uint8Array>,
): Promise<MoEClipboardPayload> {
  const layer = arch.layers.find((l) => l.layerIndex === layerIndex);
  if (!layer) throw new Error(`MoE layer blk.${layerIndex} not found.`);

  const layerSources: Partial<Record<MoEProjectionKey, MoELayerBinarySourceRef>> = {};
  const projections: MoEProjectionKey[] = ['gate', 'up', 'down', 'router'];
  let totalBytes = 0;
  const sampleParts: Uint8Array[] = [];

  for (const proj of projections) {
    const resolved = resolveMoEProjectionTensor(layer, proj, 0);
    if (!resolved || !resolved.isPacked) continue;
    const t = resolved.tensor;
    const sparseForTensor = new Map<number, Uint8Array>();
    if (expertSliceOverlays) {
      for (const [k, v] of expertSliceOverlays.entries()) {
        const parsed = parseExpertSliceKey(k);
        if (parsed && parsed.tensorName === t.name) {
          sparseForTensor.set(parsed.expertIndex, new Uint8Array(v));
        }
      }
    }

    const overFull = rawOverlays?.get(t.name);
    const layerOver = layerBinaryOverrides?.get(t.name);
    layerSources[proj] = {
      tensorName: t.name,
      dtype: t.dtype,
      logicalShape: [...t.logicalShape],
      byteLength: t.byteLength,
      byteOffset: t.byteOffset,
      source: t.source,
      rawBytes: overFull ? new Uint8Array(overFull) : t.rawBytes ? new Uint8Array(t.rawBytes) : undefined,
      compositeSegments: layerOver
        ? layerOver.map((seg) =>
            seg.kind === 'bytes' ? { kind: 'bytes', bytes: new Uint8Array(seg.bytes) } : { ...seg },
          )
        : undefined,
      sparseExpertOverrides: sparseForTensor.size > 0 ? sparseForTensor : undefined,
    };
    totalBytes += t.byteLength;

    // Sample head + tail blocks for a deterministic SHA-256 fingerprint without loading 380 MB into RAM
    const headBytes = await readExpertProjectionBytes(
      layer,
      proj,
      0,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
    );
    if (headBytes) {
      sampleParts.push(headBytes.rawBytes.subarray(0, Math.min(4096, headBytes.rawBytes.byteLength)));
    }
  }

  const sampleBuf = new Uint8Array(sampleParts.reduce((a, b) => a + b.byteLength, 0));
  let pos = 0;
  for (const p of sampleParts) {
    sampleBuf.set(p, pos);
    pos += p.byteLength;
  }
  const fingerprintSha256 = await sha256Hex(sampleBuf);

  return {
    kind: 'full_layer',
    id: `moe_layer_${Date.now()}_${layerIndex}`,
    copiedAt: Date.now(),
    sourceModelFileName: arch.modelFileName,
    sourceArch: arch.arch,
    sourceLayerIndex: layerIndex,
    expertCount: layer.expertCount,
    dtype: layer.dtype,
    totalBytes,
    fingerprintSha256,
    layerSources,
  };
}

/**
 * Evaluate binary compatibility between a copied expert/layer clipboard payload
 * and the currently selected target MoE model layer.
 */
export function evaluateClipboardCompatibility(
  clipboard: MoEClipboardPayload | null,
  targetArch: MoEArchitectureInfo | null,
  targetLayerIndex: number,
): MoECompatibilityReport {
  const empty: Record<MoEProjectionKey, 'exact' | 'adapt' | 'missing'> = {
    gate: 'missing',
    up: 'missing',
    down: 'missing',
    router: 'missing',
  };
  if (!clipboard || !targetArch) {
    return { mode: 'incompatible', summary: 'No active MoE target or clipboard payload.', perProjection: empty };
  }
  const targetLayer = targetArch.layers.find((l) => l.layerIndex === targetLayerIndex);
  if (!targetLayer) {
    return { mode: 'incompatible', summary: `Target layer blk.${targetLayerIndex} does not exist.`, perProjection: empty };
  }

  const perProjection: Record<MoEProjectionKey, 'exact' | 'adapt' | 'missing'> = { ...empty };
  let exactCount = 0;
  let adaptCount = 0;

  const projections: MoEProjectionKey[] = ['gate', 'up', 'down', 'router'];
  for (const proj of projections) {
    const resolvedTarget = resolveMoEProjectionTensor(targetLayer, proj, 0);
    if (!resolvedTarget) {
      perProjection[proj] = 'missing';
      continue;
    }

    if (clipboard.kind === 'single_expert') {
      const src = clipboard.slices?.[proj];
      if (!src) {
        perProjection[proj] = 'missing';
        continue;
      }
      const targetRange = getExpertSliceByteRange(
        resolvedTarget.tensor,
        0,
        resolvedTarget.isPacked ? targetLayer.expertCount : 1,
      );
      const sameDtype = src.dtype.toUpperCase() === resolvedTarget.tensor.dtype.toUpperCase();
      const sameBytes = src.rawBytes.byteLength === targetRange.byteLength;
      const sameShape = src.shape.join('x') === targetRange.sliceShape.join('x');
      if (sameDtype && sameBytes && sameShape) {
        perProjection[proj] = 'exact';
        exactCount++;
      } else {
        perProjection[proj] = 'adapt';
        adaptCount++;
      }
    } else {
      const srcRef = clipboard.layerSources?.[proj];
      if (!srcRef) {
        perProjection[proj] = 'missing';
        continue;
      }
      const sameDtype = srcRef.dtype.toUpperCase() === resolvedTarget.tensor.dtype.toUpperCase();
      const sameBytes = srcRef.byteLength === resolvedTarget.tensor.byteLength;
      const sameShape = srcRef.logicalShape.join('x') === resolvedTarget.tensor.logicalShape.join('x');
      if (sameDtype && sameBytes && sameShape) {
        perProjection[proj] = 'exact';
        exactCount++;
      } else {
        perProjection[proj] = 'adapt';
        adaptCount++;
      }
    }
  }

  if (exactCount > 0 && adaptCount === 0) {
    return {
      mode: 'exact_binary',
      summary: `Exact Binary Match (${clipboard.dtype} · zero re-quantization loss)`,
      perProjection,
    };
  }
  if (exactCount + adaptCount > 0) {
    return {
      mode: 'adapted_requant',
      summary: `Cross-Model Adapt (${clipboard.dtype} → ${targetLayer.dtype} via decode + re-quantize)`,
      perProjection,
    };
  }
  return { mode: 'incompatible', summary: 'No matching MoE projection tensors in target layer.', perProjection };
}

/**
 * Apply a surgical edit operation directly to a single expert's raw binary slice
 * (re-encoding bit-exact into NVFP4 / Q4_K / F32 / etc., or patching an exact raw byte).
 */
export function transformExpertBinarySlice(
  rawBytes: Uint8Array,
  dtype: string,
  sliceShape: number[],
  op: MoEExpertEditOp,
  options?: ScaleSearchOptions,
): {
  nextBytes: Uint8Array;
  nextFloats: Float32Array;
  affectedCount: number;
  maxAbsDelta: number;
  hasNonFinite: boolean;
  summary: string;
  certificates?: BlockQuantCertificate[];
  certificateSummary?: QuantCertificateSummary;
} {
  const elemCount = sliceShape.reduce((a, b) => a * b, 1);
  const upper = dtype.toUpperCase();
  const spec = getDtypeSpecForName(upper);

  if (op.kind === 'patch_byte') {
    const safeIdx = Math.max(0, Math.min(rawBytes.byteLength - 1, Math.floor(op.byteIndex)));
    const clampedByte = Math.max(0, Math.min(255, Math.round(op.newByteValue))) & 0xff;
    const oldByte = rawBytes[safeIdx];
    const nextBytes = new Uint8Array(rawBytes);
    nextBytes[safeIdx] = clampedByte;

    const beforeFloats = decodeTensorBytesToFloat32(rawBytes, upper, elemCount);
    const nextFloats = new Float32Array(beforeFloats);

    const blockIdx = Math.floor(safeIdx / Math.max(1, spec.bytesPerBlock));
    const blockStartByte = blockIdx * spec.bytesPerBlock;
    const blockStartElem = blockIdx * spec.blockElements;
    const blockSlice = nextBytes.subarray(
      blockStartByte,
      Math.min(nextBytes.byteLength, blockStartByte + spec.bytesPerBlock),
    );
    const reBlock =
      spec.blockElements > 1
        ? dequantizeBlock(blockSlice, upper)
        : decodeTensorBytesToFloat32(blockSlice, upper, 1);

    let affectedCount = 0;
    let maxAbsDelta = 0;
    let hasNonFinite = false;
    for (let i = 0; i < reBlock.length && blockStartElem + i < nextFloats.length; i++) {
      const idx = blockStartElem + i;
      const nv = reBlock[i];
      if (!Number.isFinite(nv)) hasNonFinite = true;
      const d = Math.abs(nv - beforeFloats[idx]);
      if (d > 0) {
        affectedCount++;
        if (Number.isFinite(d) && d > maxAbsDelta) maxAbsDelta = d;
      }
      nextFloats[idx] = nv;
    }

    const oldHex = oldByte.toString(16).toUpperCase().padStart(2, '0');
    const newHex = clampedByte.toString(16).toUpperCase().padStart(2, '0');
    return {
      nextBytes,
      nextFloats,
      affectedCount: Math.max(oldByte === clampedByte ? 0 : 1, affectedCount),
      maxAbsDelta,
      hasNonFinite,
      summary: `Patched raw byte #${safeIdx} 0x${oldHex} → 0x${newHex}`,
    };
  }

  // UB-002: Refuse float-domain transforms on packed FP4/U8 SafeTensors payloads (requires sidecar scale co-update)
  if (upper === 'U8') {
    if (op.kind === 'ablate') {
      const nextBytes = new Uint8Array(rawBytes.byteLength);
      let changed = 0;
      for (let i = 0; i < rawBytes.byteLength; i++) {
        if (rawBytes[i] !== 0) changed++;
      }
      return {
        nextBytes,
        nextFloats: new Float32Array(elemCount),
        affectedCount: changed * 2,
        maxAbsDelta: changed > 0 ? 6.0 : 0,
        hasNonFinite: false,
        summary: 'Zero-ablated packed FP4/U8 expert',
      };
    }
    throw new Error(
      `Float-domain transform "${op.kind}" is unsupported on packed FP4/U8 tensor without sidecar scale co-updates. Use ablate or patch_byte instead.`,
    );
  }

  const beforeFloats = decodeTensorBytesToFloat32(rawBytes, upper, elemCount);
  const edited = new Float32Array(beforeFloats);
  let summary = '';

  if (op.kind === 'ablate') {
    edited.fill(0);
    summary = 'Zero-ablated expert';
  } else if (op.kind === 'scale') {
    for (let i = 0; i < edited.length; i++) edited[i] *= op.factor;
    summary = `Scaled expert × ${op.factor}`;
  } else if (op.kind === 'clamp') {
    const lo = Math.min(op.min, op.max);
    const hi = Math.max(op.min, op.max);
    for (let i = 0; i < edited.length; i++) {
      if (edited[i] < lo) edited[i] = lo;
      else if (edited[i] > hi) edited[i] = hi;
    }
    summary = `Clamped expert to [${lo}, ${hi}]`;
  } else if (op.kind === 'prune_threshold') {
    const thr = Math.abs(op.threshold);
    for (let i = 0; i < edited.length; i++) {
      if (Math.abs(edited[i]) < thr) edited[i] = 0;
    }
    summary = `Pruned |w| < ${thr}`;
  } else if (op.kind === 'prune_percent') {
    const pct = Math.max(0, Math.min(100, op.percent));
    if (pct > 0 && edited.length > 0) {
      // Exact-percent by rank with index tie-break (sampled-threshold pruning
      // over/under-shoots whenever magnitudes tie at the cutoff, e.g. FP4 levels).
      const order = Array.from({ length: edited.length }, (_, i) => i);
      order.sort((a, b) => Math.abs(edited[a]) - Math.abs(edited[b]) || a - b);
      const nPrune = Math.floor((pct / 100) * edited.length);
      for (let i = 0; i < nPrune; i++) edited[order[i]] = 0;
    }
    summary = `Pruned bottom ${pct}% magnitudes`;
  } else if (op.kind === 'gaussian_noise') {
    const rng = mulberry32((op.seed ?? 4219) >>> 0);
    const sigma = Math.abs(op.sigma);
    for (let i = 0; i < edited.length; i++) {
      const u1 = Math.max(1e-7, rng());
      const u2 = rng();
      const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      edited[i] += z * sigma;
    }
    summary = `Injected Gaussian noise σ=${sigma}`;
  }

  // `patch_byte` and packed-U8 paths above never reach here (no re-encode),
  // so the tier only affects this float-transform encode. Default = 'fast'.
  const encoded = encodeFloat32ToTensorBytesWithCertificates(edited, upper, {
    ...options,
    includeDecoded: edited.length === elemCount,
  });
  const nextBytes = encoded.bytes;
  const certificateSummary = summarizeQuantCertificates(encoded.certificates, {
    searchTier: options?.scaleSearch,
  });
  if (certificateSummary) {
    // Phase 1 quantization certificate summary (aggregate over blocks).
    const tierTag = options?.scaleSearch === 'exhaustive' ? ' (exhaustive)' : '';
    summary += ` · cert MSE ${certificateSummary.mseAgg.toExponential(2)}${tierTag}${certificateSummary.clipCount > 0 ? ` clip ${certificateSummary.clipCount}` : ''}`;
  }
  const nextFloats =
    encoded.decoded && encoded.decoded.length === elemCount
      ? encoded.decoded
      : decodeTensorBytesToFloat32(nextBytes, upper, elemCount);

  let affectedCount = 0;
  let maxAbsDelta = 0;
  let hasNonFinite = false;
  for (let i = 0; i < nextFloats.length; i++) {
    const nv = nextFloats[i];
    if (!Number.isFinite(nv)) hasNonFinite = true;
    const d = Math.abs(nv - beforeFloats[i]);
    if (d > 1e-9) {
      affectedCount++;
      if (Number.isFinite(d) && d > maxAbsDelta) maxAbsDelta = d;
    }
  }

  return {
    nextBytes,
    nextFloats,
    affectedCount,
    maxAbsDelta,
    hasNonFinite,
    summary,
    certificates: encoded.certificates.length > 0 ? encoded.certificates : undefined,
    certificateSummary,
  };
}

/**
 * Splice a copied single-expert binary slice into a target expert slot:
 * - When blendAlpha === 1 && dtype/shape/bytes match: verbatim zero-loss raw byte splice.
 * - Otherwise: decodes, blends/adapts shape, and re-encodes into target dtype cleanly.
 */
export function adaptOrSpliceExpertBytes(
  srcSlice: MoEExpertBinarySlice,
  targetDtype: string,
  targetShape: number[],
  existingTargetBytes?: Uint8Array,
  blendAlpha = 1.0,
  options?: ScaleSearchOptions,
): {
  nextBytes: Uint8Array;
  mode: 'exact_binary' | 'blended' | 'adapted_requant';
  affectedCount: number;
  maxAbsDelta: number;
  certificates?: BlockQuantCertificate[];
  certificateSummary?: QuantCertificateSummary;
} {
  const upperTarget = targetDtype.toUpperCase();
  const upperSrc = srcSlice.dtype.toUpperCase();
  const targetElems = targetShape.reduce((a, b) => a * b, 1);
  const spec = getDtypeSpecForName(upperTarget);
  const targetByteLen = Math.ceil(targetElems / Math.max(1, spec.blockElements)) * Math.max(1, spec.bytesPerBlock);
  const alpha = Math.max(0, Math.min(1, blendAlpha));

  // Verbatim zero-loss binary splice!
  if (
    alpha >= 0.9999 &&
    upperSrc === upperTarget &&
    srcSlice.rawBytes.byteLength === targetByteLen &&
    srcSlice.shape.join('x') === targetShape.join('x')
  ) {
    const nextBytes = new Uint8Array(srcSlice.rawBytes);
    let diffBytes = 0;
    if (existingTargetBytes && existingTargetBytes.byteLength === nextBytes.byteLength) {
      for (let i = 0; i < nextBytes.byteLength; i++) {
        if (nextBytes[i] !== existingTargetBytes[i]) diffBytes++;
      }
    } else {
      diffBytes = nextBytes.byteLength;
    }
    return {
      nextBytes,
      mode: 'exact_binary',
      affectedCount: diffBytes > 0 ? targetElems : 0,
      maxAbsDelta: diffBytes > 0 ? 1.0 : 0,
    };
  }

  // Decode source + existing target -> shape-adapt / blend -> re-encode to target dtype
  const srcElems = srcSlice.shape.reduce((a, b) => a * b, 1);
  const srcFloats = decodeTensorBytesToFloat32(srcSlice.rawBytes, upperSrc, srcElems);
  const dstBase =
    existingTargetBytes && existingTargetBytes.byteLength > 0
      ? decodeTensorBytesToFloat32(existingTargetBytes, upperTarget, targetElems)
      : new Float32Array(targetElems);

  const out = new Float32Array(targetElems);
  const srcRows = srcSlice.shape.length >= 2 ? srcSlice.shape[0] : 1;
  const srcCols = srcSlice.shape.length >= 2 ? srcSlice.shape[1] : srcElems;
  const dstRows = targetShape.length >= 2 ? targetShape[0] : 1;
  const dstCols = targetShape.length >= 2 ? targetShape[1] : targetElems;

  // Shape adaptation by crop / zero-pad only. (Previously indices wrapped modulo
  // srcRows/srcCols, toroidally repeating source weights to fill larger targets —
  // fabricated data presented as adaptation. Out-of-range cells contribute 0.)
  for (let r = 0; r < dstRows; r++) {
    const dstRowOff = r * dstCols;
    const srcRowOff = r * srcCols;
    for (let c = 0; c < dstCols; c++) {
      const sv = r < srcRows && c < srcCols ? (srcFloats[srcRowOff + c] ?? 0) : 0;
      const dv = dstBase[dstRowOff + c] ?? 0;
      out[dstRowOff + c] = dv * (1 - alpha) + sv * alpha;
    }
  }

  // Verbatim splice above ignores the tier (no encode); here the certificate
  // encoder produces byte-identical bytes and attaches structured certificates.
  const encoded = encodeFloat32ToTensorBytesWithCertificates(out, upperTarget, {
    ...options,
    includeDecoded: out.length === targetElems,
  });
  const nextBytes = encoded.bytes;
  const certificateSummary = summarizeQuantCertificates(encoded.certificates, {
    searchTier: options?.scaleSearch,
  });
  const reDecoded =
    encoded.decoded && encoded.decoded.length === targetElems
      ? encoded.decoded
      : decodeTensorBytesToFloat32(nextBytes, upperTarget, targetElems);
  let affectedCount = 0;
  let maxAbsDelta = 0;
  for (let i = 0; i < reDecoded.length; i++) {
    const d = Math.abs(reDecoded[i] - dstBase[i]);
    if (d > 1e-8) {
      affectedCount++;
      if (Number.isFinite(d) && d > maxAbsDelta) maxAbsDelta = d;
    }
  }

  return {
    nextBytes,
    mode: upperSrc === upperTarget && srcSlice.shape.join('x') === targetShape.join('x') ? 'blended' : 'adapted_requant',
    affectedCount,
    maxAbsDelta,
    certificates: encoded.certificates.length > 0 ? encoded.certificates : undefined,
    certificateSummary,
  };
}

/**
 * Build zero-copy CompositeByteSegment[] for a packed 3D tensor with sparse expert overlays
 * or a transplanted layer binary override so streaming GGUF/SafeTensors export stays zero-RAM!
 */
export interface ExpertOverlayBytePatch {
  offset: number;
  bytes: Uint8Array;
}

/**
 * Expand sparse per-expert overlays for a tensor into exact tensor-relative byte patches.
 * - For 2D `[E, H]` row-expert routers, computes exact slot byte offset `slot * sliceBytes`
 *   without clamping `expertIndex` to 0.
 * - For transposed 2D `[H, E]` routers (e.g. ERGO `gate_kernel [H, E]`), expands each
 *   gathered column overlay into strided per-row element patches at `(h * E + slot) * elemBytes`.
 * - For packed 3D `[E, rows, cols]` and per-expert 2D tensors, emits the contiguous slice patch.
 */
export function buildExpertOverlayBytePatches(
  tensor: TensorRecord,
  expertSliceOverlays: Map<string, Uint8Array>,
  expertCountOverride?: number,
): ExpertOverlayBytePatch[] {
  const patchByStart = new Map<number, Uint8Array>();
  const shape = tensor.logicalShape;
  const isRouter2D = shape.length === 2 && tensor.role === 'ffn_router';
  const routerSpec = isRouter2D ? getDtypeSpecForName(tensor.dtype) : null;
  const elemBytes = routerSpec ? Math.max(1, routerSpec.bytesPerBlock) : 1;

  for (const [key, bytes] of expertSliceOverlays.entries()) {
    const parsed = parseExpertSliceKey(key);
    if (!parsed || parsed.tensorName !== tensor.name) continue;

    if (isRouter2D && routerSpec) {
      const [d0, d1] = shape;
      const isExplicitTransposed =
        expertCountOverride !== undefined &&
        expertCountOverride > 0 &&
        d1 === expertCountOverride &&
        d0 !== expertCountOverride;
      const isInferredTransposed =
        expertCountOverride === undefined &&
        d0 !== d1 &&
        parsed.expertIndex >= 0 &&
        parsed.expertIndex < d1 &&
        routerSpec.blockElements === 1 &&
        bytes.byteLength === d0 * elemBytes;

      if ((isExplicitTransposed || isInferredTransposed) && routerSpec.blockElements === 1) {
        const H = d0;
        const E = d1;
        if (
          parsed.expertIndex >= 0 &&
          parsed.expertIndex < E &&
          bytes.byteLength === H * elemBytes
        ) {
          for (let h = 0; h < H; h++) {
            const off = (h * E + parsed.expertIndex) * elemBytes;
            if (off >= 0 && off + elemBytes <= tensor.byteLength) {
              patchByStart.set(off, bytes.subarray(h * elemBytes, (h + 1) * elemBytes));
            }
          }
        }
        continue;
      }

      // Row-expert 2D [E, H] router: never clamp expertIndex to 0 via an incorrect expertCountOverride=1.
      const resolvedRouterExperts =
        expertCountOverride !== undefined && expertCountOverride === d0 ? expertCountOverride : d0;
      if (parsed.expertIndex < 0 || parsed.expertIndex >= resolvedRouterExperts) {
        continue;
      }
      const range = getExpertSliceByteRange(tensor, parsed.expertIndex, resolvedRouterExperts);
      if (
        bytes.byteLength === range.byteLength &&
        range.relativeByteOffset >= 0 &&
        range.relativeByteOffset + bytes.byteLength <= tensor.byteLength
      ) {
        patchByStart.set(range.relativeByteOffset, bytes);
      }
      continue;
    }

    const range = getExpertSliceByteRange(tensor, parsed.expertIndex, expertCountOverride);
    if (
      bytes.byteLength === range.byteLength &&
      range.relativeByteOffset >= 0 &&
      range.relativeByteOffset + bytes.byteLength <= tensor.byteLength
    ) {
      patchByStart.set(range.relativeByteOffset, bytes);
    }
  }

  return Array.from(patchByStart.entries())
    .map(([offset, bytes]) => ({ offset, bytes }))
    .sort((a, b) => a.offset - b.offset);
}

export function buildCompositeSegmentsWithExpertPatches(
  tensor: TensorRecord,
  expertSliceOverlays: Map<string, Uint8Array>,
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>,
  expertCountOverride?: number,
): CompositeByteSegment[] | null {
  const layerOver = layerBinaryOverrides?.get(tensor.name);

  const patches = buildExpertOverlayBytePatches(tensor, expertSliceOverlays, expertCountOverride).map(
    ({ offset, bytes }) => ({ start: offset, bytes }),
  );

  if (patches.length === 0 && !layerOver) return null;
  if (patches.length === 0 && layerOver) return layerOver;

  // Base source is either the tensor's disk slice or rawBytes
  const baseSegments: CompositeByteSegment[] = layerOver
    ? layerOver
    : tensor.rawBytes
      ? [{ kind: 'bytes', bytes: tensor.rawBytes }]
      : tensor.source
        ? [{ kind: 'slice', source: tensor.source, start: tensor.byteOffset, length: tensor.byteLength }]
        : [{ kind: 'zeros', length: tensor.byteLength }];

  // Splice sparse expert patches over baseSegments
  const result: CompositeByteSegment[] = [];
  let cursor = 0;

  const appendBaseRange = (rangeStart: number, rangeEnd: number) => {
    if (rangeEnd <= rangeStart) return;
    let segCursor = 0;
    for (const seg of baseSegments) {
      const segLen = seg.kind === 'bytes' ? seg.bytes.byteLength : seg.length;
      const segEnd = segCursor + segLen;
      if (segEnd > rangeStart && segCursor < rangeEnd) {
        const oStart = Math.max(rangeStart, segCursor);
        const oEnd = Math.min(rangeEnd, segEnd);
        const len = oEnd - oStart;
        const localOff = oStart - segCursor;
        if (seg.kind === 'bytes') {
          result.push({ kind: 'bytes', bytes: seg.bytes.subarray(localOff, localOff + len) });
        } else if (seg.kind === 'slice') {
          result.push({ kind: 'slice', source: seg.source, start: seg.start + localOff, length: len });
        } else {
          result.push({ kind: 'zeros', length: len });
        }
      }
      segCursor = segEnd;
      if (segCursor >= rangeEnd) break;
    }
  };

  for (const p of patches) {
    if (p.start < cursor) continue;
    if (p.start > cursor) {
      appendBaseRange(cursor, p.start);
    }
    const clampedLen = Math.min(p.bytes.byteLength, tensor.byteLength - p.start);
    if (clampedLen > 0) {
      result.push({ kind: 'bytes', bytes: clampedLen === p.bytes.byteLength ? p.bytes : p.bytes.subarray(0, clampedLen) });
      cursor = p.start + clampedLen;
    }
  }
  if (cursor < tensor.byteLength) {
    appendBaseRange(cursor, tensor.byteLength);
  }

  return result;
}

/**
 * Computes the selected X/Z monolith scale for an expert instance from its base unselected scale.
 */
export function getMoESelectedScaleXZ(
  layoutMode: MoELayoutMode,
  baseScaleX: number,
  isActiveTopK: boolean,
): number {
  if (layoutMode === 'stack') {
    return baseScaleX * (0.92 / (isActiveTopK ? 0.82 : 0.68));
  }
  if (layoutMode === 'cylinder') {
    return baseScaleX * (0.95 / (isActiveTopK ? 0.76 : 0.58));
  }
  return 1.32;
}

/**
 * Builds active Top-K routing pathway line arrays for the current selection in O(activeTopK).
 */
export function buildMoERoutingLines(
  sceneData: Pick<
    MoE3DSceneData,
    'layoutMode' | 'positions' | 'scales' | 'expertIndices' | 'routerHubPositions' | 'routerHubLayers' | 'layerTopKInstances'
  >,
  selectedLayer: number,
  selectedExpert: number,
  showRoutingArcs: boolean,
): { positions: Float32Array; colors: Float32Array } {
  if (!showRoutingArcs) {
    return { positions: new Float32Array(0), colors: new Float32Array(0) };
  }
  const { layoutMode, positions, scales, expertIndices, routerHubPositions, routerHubLayers, layerTopKInstances } =
    sceneData;
  const totalL = routerHubLayers.length;
  const arcLift = layoutMode === 'layer-focus' ? 0.7 : 0.48;

  let arcCount = 0;
  for (let li = 0; li < totalL; li++) {
    const layerIdx = routerHubLayers[li];
    if (
      layoutMode === 'layer-focus' ||
      layerIdx === selectedLayer ||
      (totalL <= 12 ? true : li % 4 === 0)
    ) {
      arcCount += layerTopKInstances[li]?.length ?? 0;
    }
  }

  const routePositions = new Float32Array(arcCount * 12);
  const routeColors = new Float32Array(arcCount * 12);
  let out = 0;

  for (let li = 0; li < totalL; li++) {
    const layerIdx = routerHubLayers[li];
    if (
      !(
        layoutMode === 'layer-focus' ||
        layerIdx === selectedLayer ||
        (totalL <= 12 ? true : li % 4 === 0)
      )
    ) {
      continue;
    }
    const topKInstances = layerTopKInstances[li];
    if (!topKInstances || topKInstances.length === 0) continue;

    const isSelLayer = layerIdx === selectedLayer;
    const hubX = routerHubPositions[li * 3];
    const hubY = routerHubPositions[li * 3 + 1];
    const hubZ = routerHubPositions[li * 3 + 2];

    for (let k = 0; k < topKInstances.length; k++) {
      const instIdx = topKInstances[k];
      const x = positions[instIdx * 3];
      const ey = positions[instIdx * 3 + 1];
      const z = positions[instIdx * 3 + 2];
      const sy = scales[instIdx * 3 + 1];
      const isSelected = isSelLayer && expertIndices[instIdx] === selectedExpert;

      const topY = ey + sy * 0.5;
      const midX = (hubX + x) * 0.5;
      const midY = Math.max(hubY, topY) + arcLift;
      const midZ = (hubZ + z) * 0.5;
      const cr = isSelected ? 0.18 : isSelLayer ? 0.96 : 0.12;
      const cg = isSelected ? 0.94 : isSelLayer ? 0.72 : 0.68;
      const cb = isSelected ? 1.0 : isSelLayer ? 0.22 : 0.74;

      routePositions[out] = hubX;
      routePositions[out + 1] = hubY;
      routePositions[out + 2] = hubZ;
      routePositions[out + 3] = midX;
      routePositions[out + 4] = midY;
      routePositions[out + 5] = midZ;
      routePositions[out + 6] = midX;
      routePositions[out + 7] = midY;
      routePositions[out + 8] = midZ;
      routePositions[out + 9] = x;
      routePositions[out + 10] = topY;
      routePositions[out + 11] = z;

      routeColors[out] = cr;
      routeColors[out + 1] = cg;
      routeColors[out + 2] = cb;
      routeColors[out + 3] = cr;
      routeColors[out + 4] = cg;
      routeColors[out + 5] = cb;
      routeColors[out + 6] = cr;
      routeColors[out + 7] = cg;
      routeColors[out + 8] = cb;
      routeColors[out + 9] = cr;
      routeColors[out + 10] = cg;
      routeColors[out + 11] = cb;

      out += 12;
    }
  }

  return { positions: routePositions, colors: routeColors };
}

/**
 * Deterministic 3D All-Experts spatial layout builder.
 * Places 100% of all experts (e.g. 48 layers x 128 experts = 6,144 experts) in 3D space
 * alongside per-layer Router Gate hubs and active Top-K routing pathways.
 */
export function buildMoE3DSceneData(
  arch: MoEArchitectureInfo,
  options: {
    layoutMode: MoELayoutMode;
    colorMode: MoEColorMode;
    selectedLayer?: number;
    selectedExpert?: number;
    showRoutingArcs?: boolean;
    modifiedExperts: Map<string, MoEExpertStatus>;
    healthReport?: MoEHealthReport | null;
  },
): MoE3DSceneData {
  const {
    layoutMode,
    colorMode,
    selectedLayer = -1,
    selectedExpert = -1,
    showRoutingArcs = true,
    modifiedExperts,
    healthReport,
  } = options;

  const activeLayers =
    layoutMode === 'layer-focus'
      ? arch.layers.filter((l) => l.layerIndex === selectedLayer)
      : arch.layers;

  const layersToRender = activeLayers.length > 0 ? activeLayers : arch.layers.slice(0, 1);
  const visibleExperts = layersToRender.reduce((acc, l) => acc + l.expertCount, 0);

  const positions = new Float32Array(visibleExperts * 3);
  const scales = new Float32Array(visibleExperts * 3);
  const colors = new Float32Array(visibleExperts * 3);
  const layerIndices = new Int32Array(visibleExperts);
  const expertIndices = new Int32Array(visibleExperts);
  const isActiveTopK = new Uint8Array(visibleExperts);

  const hubCount = layersToRender.length;
  const routerHubPositions = new Float32Array(hubCount * 3);
  const routerHubLayers = new Int32Array(hubCount);
  const expertInstanceLookup = new Map<string, number>();
  const layerHubLookup = new Map<number, number>();
  const layerBaseY = new Map<number, number>();
  const layerTopKInstances: Int32Array[] = new Array(hubCount);

  const beaconPosList: number[] = [];
  const beaconColList: number[] = [];
  const sharedPosList: number[] = [];
  const sharedLayerList: number[] = [];
  const sharedRoleList: MoESharedRoleKey[] = [];
  const sharedTensorList: TensorRecord[] = [];

  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity;
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;

  const expandBounds = (x: number, y: number, z: number) => {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  };

  const totalL = layersToRender.length;
  const layerGap =
    layoutMode === 'cylinder'
      ? totalL > 32
        ? Math.max(0.74, 46 / totalL)
        : 1.55
      : totalL > 32
        ? Math.max(0.66, 42 / totalL)
        : 1.35;
  const yCenterOffset = ((totalL - 1) * layerGap) * 0.5;

  let cursor = 0;

  for (let li = 0; li < totalL; li++) {
    const layer = layersToRender[li];
    const E = layer.expertCount;
    const topKSet = new Set(layer.topKIndices);
    const y = layoutMode === 'layer-focus' ? 0 : li * layerGap - yCenterOffset;

    // Grid geometry for stack / layer-focus
    const gridCols = Math.ceil(Math.sqrt(E * 2));
    const gridRows = Math.ceil(E / gridCols);
    const stackSpacingX = E > 400 ? 0.72 : E > 200 ? 0.92 : 1.08;
    const stackSpacingZ = E > 400 ? 0.76 : E > 200 ? 0.96 : 1.12;
    const stackHalfW = (gridCols - 1) * 0.5 * stackSpacingX;

    // Router hub coordinate (always placed cleanly outside expert grid even for 384E/896E)
    let hubX = 0;
    let hubY = y;
    let hubZ = 0;
    if (layoutMode === 'stack') {
      hubX = -stackHalfW - 2.4;
      hubZ = 0;
    } else if (layoutMode === 'cylinder') {
      hubX = 0;
      hubZ = 0;
    } else {
      hubX = 0;
      hubY = 4.2;
      hubZ = 0;
    }

    routerHubPositions[li * 3] = hubX;
    routerHubPositions[li * 3 + 1] = hubY;
    routerHubPositions[li * 3 + 2] = hubZ;
    routerHubLayers[li] = layer.layerIndex;
    layerHubLookup.set(layer.layerIndex, li);
    layerBaseY.set(layer.layerIndex, y);
    expandBounds(hubX, hubY, hubZ);

    // Emit distinct central core pillars for always-active shared experts (slot === null)
    const sharedList = layer.sharedExpertTensors ?? [];
    if (sharedList.length > 0) {
      const nShared = sharedList.length;
      const coreBaseX = layoutMode === 'stack' ? hubX - 1.55 : 0;
      const coreBaseZ = 0;
      const coreR = nShared === 1 ? 0 : layoutMode === 'layer-focus' ? 1.55 : 0.72;
      for (let si = 0; si < nShared; si++) {
        const ang = (si / nShared) * Math.PI * 2 - Math.PI / 4;
        const sxPos = coreBaseX + Math.cos(ang) * coreR;
        const syPos = y + (layoutMode === 'layer-focus' ? 0.92 : 0.52);
        const szPos = coreBaseZ + Math.sin(ang) * coreR;
        sharedPosList.push(sxPos, syPos, szPos);
        sharedLayerList.push(layer.layerIndex);
        sharedRoleList.push(sharedList[si].role);
        sharedTensorList.push(sharedList[si].tensor);
        expandBounds(sxPos, syPos, szPos);
      }
    }

    const layerActiveInstances: number[] = [];

    for (let e = 0; e < E; e++) {
      const score = layer.routerScores[e] ?? 0;
      const rms = layer.expertRms[e] ?? 0;
      const active = topKSet.has(e);
      const isSelected = layer.layerIndex === selectedLayer && e === selectedExpert;
      const modStatus = modifiedExperts.get(makeExpertIdKey(layer.layerIndex, e));

      let x = 0;
      let ey = y;
      let z = 0;
      let sx = 0.72;
      let sy = 0.42;
      let sz = 0.72;

      if (layoutMode === 'stack') {
        const col = e % gridCols;
        const row = Math.floor(e / gridCols);
        x = (col - (gridCols - 1) * 0.5) * stackSpacingX + 1.0;
        z = (row - (gridRows - 1) * 0.5) * stackSpacingZ;
        const maxH = Math.min(0.92, layerGap * 0.78);
        const heightBoost = active ? maxH * (0.62 + score * 0.38) : maxH * (0.26 + score * 0.28);
        sy = Math.max(0.16, Math.min(maxH, heightBoost));
        ey = y + sy * 0.5;
        const unit = stackSpacingX / 1.08;
        sx = (isSelected ? 0.92 : active ? 0.82 : 0.68) * unit;
        sz = (isSelected ? 0.92 : active ? 0.82 : 0.68) * unit;
      } else if (layoutMode === 'cylinder') {
        // Dual concentric ring per layer scaled cleanly for 128E..896E
        const innerCount = Math.ceil(E / 2);
        const isInner = e < innerCount;
        const ringIdx = isInner ? e : e - innerCount;
        const ringCount = isInner ? innerCount : E - innerCount;
        const angle = (ringIdx / Math.max(1, ringCount)) * Math.PI * 2 + (isInner ? 0 : Math.PI / Math.max(1, ringCount));
        const innerR = E > 400 ? 15.0 : E > 160 ? 12.2 : 10.5;
        const outerR = E > 400 ? 19.2 : E > 160 ? 15.8 : 13.8;
        const radius = isInner ? innerR : outerR;
        x = Math.cos(angle) * radius;
        z = Math.sin(angle) * radius;
        const maxH = Math.min(1.05, layerGap * 0.78);
        const heightBoost = active ? maxH * (0.62 + score * 0.38) : maxH * (0.28 + score * 0.26);
        sy = Math.max(0.18, Math.min(maxH, heightBoost));
        ey = y + sy * 0.5;
        const unit = E > 400 ? 0.52 : E > 160 ? 0.76 : 1.0;
        sx = (isSelected ? 0.95 : active ? 0.76 : 0.58) * unit;
        sz = (isSelected ? 0.95 : active ? 0.76 : 0.58) * unit;
      } else {
        // Layer Focus: generous exploded gallery of all 128 experts as detailed monoliths
        const col = e % gridCols;
        const row = Math.floor(e / gridCols);
        const spacingX = 1.75;
        const spacingZ = 1.85;
        x = (col - (gridCols - 1) * 0.5) * spacingX;
        z = (row - (gridRows - 1) * 0.5) * spacingZ;
        const heightBoost = active ? 1.55 + score * 1.9 : 0.55 + rms * 4.2;
        sy = Math.max(0.32, Math.min(3.6, heightBoost));
        ey = sy * 0.5;
        sx = isSelected ? 1.32 : active ? 1.15 : 0.95;
        sz = isSelected ? 1.32 : active ? 1.15 : 0.95;
      }

      // Compute RGB color
      let r = 0.14;
      let g = 0.42;
      let b = 0.48;
      const healthMetric = healthReport?.expertMap.get(makeExpertIdKey(layer.layerIndex, e));

      if (isSelected) {
        // Crisp bright cyan highlight for currently selected expert
        r = 0.16;
        g = 0.92;
        b = 1.0;
      } else if (modStatus === 'cross_arch_mixed') {
        // Electric violet-cyan for cross-architecture mixed experts (e.g. Inkling -> Qwen)
        r = 0.68;
        g = 0.34;
        b = 0.99;
      } else if (modStatus === 'pasted') {
        // Vivid magenta for cross-model pasted binary experts
        r = 0.92;
        g = 0.32;
        b = 0.94;
      } else if (modStatus === 'edited') {
        // Warm amber for edited experts
        r = 0.98;
        g = 0.68;
        b = 0.16;
      } else if (modStatus === 'ablated') {
        // Muted crimson for zero-ablated experts
        r = 0.84;
        g = 0.22;
        b = 0.3;
      } else if (colorMode === 'health' && healthMetric) {
        if (healthMetric.grade === 'best') {
          r = 0.1;
          g = 0.9;
          b = 0.54;
        } else if (healthMetric.grade === 'degrading') {
          r = 0.96;
          g = 0.22;
          b = 0.28;
        } else if (healthMetric.grade === 'redundant') {
          r = 0.18;
          g = 0.22;
          b = 0.3;
        } else if (healthMetric.grade === 'n-a') {
          r = 0.14;
          g = 0.18;
          b = 0.25;
        } else {
          r = 0.08;
          g = 0.36;
          b = 0.48;
        }
      } else if (colorMode === 'edits') {
        // Deep ghosted backdrop so binary-changed experts pop unmistakably
        r = active ? 0.1 : 0.05;
        g = active ? 0.18 : 0.09;
        b = active ? 0.24 : 0.14;
      } else if (colorMode === 'rms') {
        const norm = Math.max(0, Math.min(1, (rms - 0.06) / 0.22));
        r = 0.08 + norm * 0.88;
        g = 0.28 + (1 - Math.abs(norm - 0.5) * 1.4) * 0.52;
        b = 0.62 * (1 - norm) + 0.12;
      } else {
        // Default: Router Affinity / Top-K Active mode
        if (active) {
          // Active Top-K experts glow crisp emerald matching legend (#34D399)
          r = 0.06 + score * 0.14;
          g = 0.68 + score * 0.26;
          b = 0.46 + score * 0.16;
        } else {
          // Dormant experts in deep calm slate-teal so active, edited, and pasted experts stand out cleanly
          r = 0.05 + score * 0.04;
          g = 0.11 + score * 0.09;
          b = 0.17 + score * 0.11;
        }
      }

      // Emit a 3D binary-delta beacon above every expert whose binary weights differ from original base
      if (modStatus) {
        const beaconLift = layoutMode === 'layer-focus' ? 0.72 : 0.42;
        beaconPosList.push(x, ey + sy * 0.5 + beaconLift, z);
        if (modStatus === 'cross_arch_mixed') {
          beaconColList.push(0.72, 0.42, 1.0);
        } else if (modStatus === 'pasted') {
          beaconColList.push(0.95, 0.36, 0.96);
        } else if (modStatus === 'ablated') {
          beaconColList.push(0.96, 0.28, 0.36);
        } else {
          beaconColList.push(1.0, 0.72, 0.16);
        }
      }

      positions[cursor * 3] = x;
      positions[cursor * 3 + 1] = ey;
      positions[cursor * 3 + 2] = z;
      scales[cursor * 3] = sx;
      scales[cursor * 3 + 1] = sy;
      scales[cursor * 3 + 2] = sz;
      colors[cursor * 3] = r;
      colors[cursor * 3 + 1] = g;
      colors[cursor * 3 + 2] = b;
      layerIndices[cursor] = layer.layerIndex;
      expertIndices[cursor] = e;
      isActiveTopK[cursor] = active ? 1 : 0;
      expertInstanceLookup.set(makeExpertIdKey(layer.layerIndex, e), cursor);
      if (active) layerActiveInstances.push(cursor);

      expandBounds(x, ey, z);

      cursor++;
    }

    layerTopKInstances[li] = Int32Array.from(layerActiveInstances);
  }

  if (!Number.isFinite(minX)) {
    minX = -10;
    minY = -10;
    minZ = -10;
    maxX = 10;
    maxY = 10;
    maxZ = 10;
  }

  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const dx = maxX - minX;
  const dy = maxY - minY;
  const dz = maxZ - minZ;
  const radius = Math.max(8, Math.sqrt(dx * dx + dy * dy + dz * dz) * 0.5);

  const routing = buildMoERoutingLines(
    {
      layoutMode,
      positions,
      scales,
      expertIndices,
      routerHubPositions,
      routerHubLayers,
      layerTopKInstances,
    },
    selectedLayer,
    selectedExpert,
    showRoutingArcs,
  );

  return {
    totalExperts: arch.totalExperts,
    visibleExperts,
    layoutMode,
    colorMode,
    selectedLayer,
    selectedExpert,
    positions,
    scales,
    colors,
    layerIndices,
    expertIndices,
    isActiveTopK,
    changedBeaconPositions: new Float32Array(beaconPosList),
    changedBeaconColors: new Float32Array(beaconColList),
    changedExpertCount: beaconPosList.length / 3,
    routerHubPositions,
    routerHubLayers,
    sharedPillarPositions: new Float32Array(sharedPosList),
    sharedPillarLayers: Int32Array.from(sharedLayerList),
    sharedPillarRoles: sharedRoleList,
    sharedPillarTensors: sharedTensorList,
    routeLinePositions: routing.positions,
    routeLineColors: routing.colors,
    expertInstanceLookup,
    layerHubLookup,
    layerBaseY,
    layerTopKInstances,
    bounds: {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      center: [cx, cy, cz],
      radius,
    },
  };
}

export interface PreReadExpertProjection {
  tensor: TensorRecord;
  rawBytes: Uint8Array;
  elementCount: number;
}

export interface ComputeExpertBinaryDiffPreRead {
  base?: Partial<Record<MoEProjectionKey, PreReadExpertProjection | Uint8Array | null>>;
  current?: Partial<Record<MoEProjectionKey, PreReadExpertProjection | Uint8Array | null>>;
}

export async function computeExpertBinaryDiff(
  layer: MoELayerRecord,
  expertIndex: number,
  origin: MoEExpertStatus,
  expertSliceOverlays?: Map<string, Uint8Array>,
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>,
  rawOverlays?: Map<string, Uint8Array>,
  preRead?: ComputeExpertBinaryDiffPreRead,
): Promise<MoEExpertBinaryDiff> {
  const projections: MoEProjectionKey[] = ['gate', 'up', 'down', 'router'];
  const sumSqFinite = (a: Float32Array): [number, number] => {
    let s = 0;
    let c = 0;
    for (let i = 0; i < a.length; i++) {
      const v = a[i];
      if (Number.isFinite(v)) {
        s += v * v;
        c++;
      }
    }
    return [s, c];
  };

  const projResults = await Promise.all(
    projections.map(async (proj) => {
      const resolved = resolveMoEProjectionTensor(layer, proj, expertIndex);
      const norm = (entry: PreReadExpertProjection | Uint8Array | null | undefined): PreReadExpertProjection | null | undefined => {
        if (!(entry instanceof Uint8Array)) return entry;
        if (!resolved) return null;
        const { tensor, isPacked } = resolved;
        const isT = proj === 'router' && tensor.logicalShape.length === 2 && tensor.logicalShape[1] === layer.expertCount && tensor.logicalShape[0] !== layer.expertCount;
        return {
          tensor,
          rawBytes: entry,
          elementCount: isT ? tensor.logicalShape[0] : getExpertSliceByteRange(tensor, expertIndex, isPacked ? layer.expertCount : 1).elementCount,
        };
      };
      const preBase = norm(preRead?.base?.[proj]);
      const preCur = norm(preRead?.current?.[proj]);
      const tName = resolved?.tensor.name;
      const hasOver = Boolean(
        tName && (expertSliceOverlays?.has(makeExpertSliceKey(tName, expertIndex)) || layerBinaryOverrides?.has(tName) || rawOverlays?.has(tName)),
      );

      let baseRead: PreReadExpertProjection | null;
      let curRead: PreReadExpertProjection | null;
      if (preCur === undefined && !hasOver) {
        baseRead = preBase !== undefined ? preBase : await readExpertProjectionBytes(layer, proj, expertIndex);
        curRead = baseRead;
      } else {
        [baseRead, curRead] = await Promise.all([
          preBase !== undefined ? Promise.resolve(preBase) : readExpertProjectionBytes(layer, proj, expertIndex),
          preCur !== undefined ? Promise.resolve(preCur) : readExpertProjectionBytes(layer, proj, expertIndex, expertSliceOverlays, layerBinaryOverrides, rawOverlays),
        ]);
      }
      if (!baseRead || !curRead) return null;

      const baseBytes = baseRead.rawBytes;
      const curBytes = curRead.rawBytes;
      const len = Math.min(baseBytes.byteLength, curBytes.byteLength);
      const projTotalBytes = Math.max(baseBytes.byteLength, curBytes.byteLength);
      let projDiff = Math.abs(baseBytes.byteLength - curBytes.byteLength);
      if (baseBytes !== curBytes) {
        for (let i = 0; i < len; i++) if (baseBytes[i] !== curBytes[i]) projDiff++;
      }

      const sampleElems = Math.min(16384, baseRead.elementCount);
      const spec = getDtypeSpecForName(baseRead.tensor.dtype);
      const sampleBytes = Math.min(len, Math.ceil(sampleElems / Math.max(1, spec.blockElements)) * Math.max(1, spec.bytesPerBlock));
      const canDecodeFloat = curRead.tensor.dtype !== 'U8';
      const cf = (projDiff > 0 || proj !== 'router') && canDecodeFloat
        ? decodeTensorBytesToFloat32(curBytes.subarray(0, sampleBytes), curRead.tensor.dtype, sampleElems)
        : new Float32Array(0);

      const [ffnSumSq, ffnCount] = proj !== 'router' ? sumSqFinite(cf) : [0, 0];
      let sumSqDiff = 0;
      let sampleCount = 0;
      let routerSumSq = 0;
      let routerCount = 0;
      if (projDiff > 0 && canDecodeFloat) {
        const bf = decodeTensorBytesToFloat32(baseBytes.subarray(0, sampleBytes), baseRead.tensor.dtype, sampleElems);
        for (let i = 0, n = Math.min(bf.length, cf.length); i < n; i++) {
          const d = cf[i] - bf[i];
          if (Number.isFinite(d)) {
            sumSqDiff += d * d;
            sampleCount++;
          }
        }
        if (proj === 'router') [routerSumSq, routerCount] = sumSqFinite(cf);
      }

      const basePrefix = baseBytes.subarray(0, Math.min(65536, baseBytes.byteLength));
      const curPrefix = curBytes.subarray(0, Math.min(65536, curBytes.byteLength));
      const [baseHex, curHex] =
        baseBytes === curBytes
          ? await sha256Hex(basePrefix).then((h) => [h, h] as const)
          : await Promise.all([sha256Hex(basePrefix), sha256Hex(curPrefix)]);

      return { proj, projTotalBytes, projDiff, ffnSumSq, ffnCount, sumSqDiff, sampleCount, routerSumSq, routerCount, baseHash: `${proj}:${baseHex}`, curHash: `${proj}:${curHex}` };
    }),
  );

  let changedBytes = 0;
  let totalBytes = 0;
  let sumSqDiff = 0;
  let sampleCount = 0;
  const touchedProjections: MoEProjectionKey[] = [];
  const baseHashes: string[] = [];
  const curHashes: string[] = [];

  let ffnSumSq = 0;
  let ffnCount = 0;
  let routerSumSq = 0;
  let routerCount = 0;

  for (const r of projResults) {
    if (!r) continue;
    totalBytes += r.projTotalBytes;
    ffnSumSq += r.ffnSumSq;
    ffnCount += r.ffnCount;
    if (r.projDiff > 0) {
      changedBytes += r.projDiff;
      touchedProjections.push(r.proj);
      sumSqDiff += r.sumSqDiff;
      sampleCount += r.sampleCount;
      routerSumSq += r.routerSumSq;
      routerCount += r.routerCount;
    }
    baseHashes.push(r.baseHash);
    curHashes.push(r.curHash);
  }

  const enc = new TextEncoder();
  const [baseSha256, currentSha256] = await Promise.all([
    sha256Hex(enc.encode(baseHashes.join(';'))),
    sha256Hex(enc.encode(curHashes.join(';'))),
  ]);
  const byteDiffPct = totalBytes > 0 ? (changedBytes / totalBytes) * 100 : 0;
  const l2Delta = sampleCount > 0 ? Math.sqrt(sumSqDiff / sampleCount) : 0;
  const measuredRms = origin === 'ablated' ? 0 : ffnCount > 0 ? Math.sqrt(ffnSumSq / ffnCount) : undefined;
  const measuredRouterRms = routerCount > 0 ? Math.sqrt(routerSumSq / routerCount) : undefined;

  return {
    layerIndex: layer.layerIndex,
    expertIndex,
    changedBytes,
    totalBytes,
    byteDiffPct,
    l2Delta,
    baseSha256,
    currentSha256,
    origin,
    touchedProjections,
    measuredRms,
    measuredRouterRms,
    updatedAt: Date.now(),
  };
}

/**
 * Research-backed MoE Expert Quality & Bad-Expert Diagnostic Engine:
 * Combines REAP (Router-weighted Expert Activation/Norm Saliency),
 * HOPE cooperative uniqueness, SwiGLU gate/up/down energy harmony,
 * and heavy-tail Kurtosis outlier / collapse risk to pinpoint:
 * - Best / Core Specialist experts
 * - Redundant / Underutilized experts (safe to prune)
 * - Degrading / Harmful experts (outlier spikes, norm collapse, or destabilizing noise)
 */
export function analyzeMoEExpertHealth(
  arch: MoEArchitectureInfo,
  modifiedExperts?: Map<string, MoEExpertStatus>,
  expertBinaryDiffs?: Map<string, MoEExpertBinaryDiff>,
): MoEHealthReport {
  const allMetrics: MoEExpertHealthMetric[] = [];
  const expertMap = new Map<string, MoEExpertHealthMetric>();

  let bestCount = 0;
  let healthyCount = 0;
  let redundantCount = 0;
  let degradingCount = 0;
  let unmeasuredCount = 0;
  let qualitySum = 0;
  let measuredExpertCount = 0;

  for (const layer of arch.layers) {
    const E = layer.expertCount;
    const topKSet = new Set(layer.topKIndices);
    const hasRms = layer.expertRmsKind !== 'unavailable' && layer.expertRms.some((v) => v > 1e-8);
    const meanRms = hasRms
      ? layer.expertRms.reduce((acc, v) => acc + v, 0) / Math.max(1, layer.expertRms.length)
      : 0;
    let rmsVar = 0;
    if (hasRms) {
      for (let e = 0; e < E; e++) {
        const d = (layer.expertRms[e] ?? meanRms) - meanRms;
        rmsVar += d * d;
      }
    }
    const rmsStd = hasRms ? Math.sqrt(rmsVar / Math.max(1, E)) : 0;

    let scoreMean = 0;
    let minScore = Infinity;
    let maxScore = -Infinity;
    for (let e = 0; e < E; e++) {
      const s = layer.routerScores[e] ?? 0;
      scoreMean += s;
      if (s < minScore) minScore = s;
      if (s > maxScore) maxScore = s;
    }
    scoreMean /= Math.max(1, E);
    let scoreVar = 0;
    for (let e = 0; e < E; e++) {
      const d = (layer.routerScores[e] ?? 0) - scoreMean;
      scoreVar += d * d;
    }
    const scoreStd = Math.sqrt(scoreVar / Math.max(1, E));
    const scoreSpan = Number.isFinite(maxScore - minScore) ? maxScore - minScore : 0;

    // Within-layer empirical percentile rank p_e in [0, 1] (tie-averaged) for distribution-invariant saliency
    const rankPercentile = new Float32Array(E);
    if (E > 1 && scoreStd > 1e-6) {
      const order = Array.from({ length: E }, (_, idx) => idx).sort(
        (a, b) => (layer.routerScores[a] ?? 0) - (layer.routerScores[b] ?? 0),
      );
      let i = 0;
      while (i < E) {
        let j = i;
        const val = layer.routerScores[order[i]] ?? 0;
        while (j + 1 < E && Math.abs((layer.routerScores[order[j + 1]] ?? 0) - val) <= 1e-7) {
          j++;
        }
        const avgRank = (i + j) * 0.5;
        const pct = avgRank / (E - 1);
        for (let k = i; k <= j; k++) {
          rankPercentile[order[k]] = pct;
        }
        i = j + 1;
      }
    } else {
      rankPercentile.fill(0.5);
    }

    for (let e = 0; e < E; e++) {
      const idKey = makeExpertIdKey(layer.layerIndex, e);
      const status = modifiedExperts?.get(idKey);
      const diff = expertBinaryDiffs?.get(idKey);

      // Unmeasured HF layers return qualityScore: null and grade: 'n-a', and are excluded from counts & averages
      if (!layer.isMeasured && !layer.isSyntheticDemo && status !== 'ablated') {
        const metric: MoEExpertHealthMetric = {
          layerIndex: layer.layerIndex,
          expertIndex: e,
          reapScore: 0,
          hopeUniqueness: 0,
          kurtosisRisk: 0,
          swigluBalance: 0,
          qualityScore: null,
          grade: 'n-a',
          reason: 'Layer router metrics not yet streamed (run Deep Spectral Audit to measure weights directly).',
        };
        unmeasuredCount++;
        allMetrics.push(metric);
        expertMap.set(idKey, metric);
        continue;
      }

      const isSim = Boolean(layer.isSyntheticDemo || arch.metricsSource === 'synthetic_demo');
      const simPrefix = isSim ? '[Synthetic Demo Prior — Not Measured] ' : '';
      const routerScore = layer.routerScores[e] ?? 0;
      const rms = hasRms ? (layer.expertRms[e] ?? meanRms) : 0;
      const isTopK = topKSet.has(e);

      const signedZScore = scoreStd > 1e-6 ? (routerScore - scoreMean) / scoreStd : 0;
      const signedZRms = rmsStd > 1e-6 ? (rms - meanRms) / rmsStd : 0;
      const absZScore = Math.abs(signedZScore);
      const absZRms = Math.abs(signedZRms);
      const pct = rankPercentile[e];
      const zSig = 1 / (1 + Math.exp(-Math.max(-10, Math.min(10, 1.45 * signedZScore))));

      // Distribution-aware router saliency: preserves raw unstretched priors while mapping narrow live HF
      // bias priors (sigmoid(b - mean) ~ 0.44..0.52) and unstretched gate L2 ratios (0.25..1.00) onto [0, 1]
      let routerSaliency = routerScore;
      if (scoreStd > 1e-6) {
        if (layer.realMetricKind === 'hf_router_bias' || scoreSpan < 0.42) {
          routerSaliency = 0.50 * pct + 0.50 * zSig;
        } else if (minScore > 0.14) {
          routerSaliency = 0.35 * routerScore + 0.35 * pct + 0.30 * zSig;
        } else {
          routerSaliency = 0.72 * routerScore + 0.28 * pct;
        }
      }

      // 1. REAP Saliency: router saliency * normalized energy (or router saliency directly when FFN/router RMS unavailable)
      const isRouterDerivedRms = layer.expertRmsKind === 'router_derived';
      let normEnergy = 1.0;
      if (hasRms && meanRms > 1e-6) {
        const rawRatio = Math.min(1.8, rms / meanRms);
        if (rmsStd > 1e-8 && rmsStd / meanRms < 0.28) {
          const zEnergy = Math.max(0.35, Math.min(1.8, 1.0 + 0.34 * signedZRms));
          normEnergy = 0.50 * rawRatio + 0.50 * zEnergy;
        } else {
          normEnergy = rawRatio;
        }
      }
      const reapScore = Math.max(
        0,
        Math.min(1, routerSaliency * (hasRms ? 0.45 + 0.55 * normEnergy : 1.0)),
      );

      // 2. Deterministic separation proxy using SIGNED z-scores (positive specialization raises distinctiveness;
      //    negative tail drift lowers it instead of rewarding dormant experts with Math.abs(-z))
      const posZScore = Math.max(0, signedZScore);
      const posZRms = Math.max(0, signedZRms);
      const negTailDrift = Math.max(0, -signedZScore - 0.35);
      const rawDistinct = Math.max(
        0.15,
        Math.min(
          0.98,
          0.32 + 0.34 * Math.min(2, posZScore) + 0.16 * Math.min(2, posZRms) - 0.14 * Math.min(2, negTailDrift),
        ),
      );
      const hopeUniqueness =
        status === 'cross_arch_mixed'
          ? Math.min(1, rawDistinct * 0.55 + 0.45)
          : status === 'ablated'
            ? 0
            : Math.min(1, isTopK ? rawDistinct * 0.72 + 0.25 : rawDistinct * 0.85);

      // 3. Deterministic energy/routing instability risk from true variance & tail collapse (ZERO PRNG)
      //    For router_derived RMS (where routerScore = rms / maxRms), positive norm is Top-K routing strength,
      //    not an FFN weight spike, unless extreme (>3.6 sigma).
      let kurtosisRisk = 0;
      const anomalyZ = hasRms ? absZRms : absZScore;
      if (status === 'ablated') {
        kurtosisRisk = 0.92;
      } else {
        let energyDeviation = 0;
        if (hasRms && meanRms > 1e-6) {
          const rawZ = Math.abs(rms - meanRms) / Math.max(rmsStd, meanRms * 0.06);
          if (isRouterDerivedRms && signedZRms > 0) {
            energyDeviation = isTopK ? Math.max(0, rawZ - 2.2) : Math.max(0, rawZ - 1.2);
          } else {
            energyDeviation = rawZ;
          }
        } else {
          energyDeviation =
            signedZScore <= -2.1 ? absZScore * 0.92 : Math.max(0, absZScore - 1.1);
        }
        const hardCollapse =
          !isTopK && routerScore < Math.max(0.02, scoreMean * 0.15) && normEnergy < 0.85;
        const softTailCollapse =
          !isTopK && E >= 16 && signedZScore <= -2.45 && pct <= 0.02
            ? Math.min(0.32, (-signedZScore - 2.2) * 0.24)
            : 0;
        const collapsePenalty = hardCollapse ? 0.52 : softTailCollapse;
        kurtosisRisk = Math.max(
          0,
          Math.min(1, Math.max(0, (energyDeviation - 1.7) * 0.31) + collapsePenalty),
        );
        if (diff && diff.l2Delta > 0.45) {
          kurtosisRisk = Math.min(1, kurtosisRisk + 0.28);
        }
      }

      // 4. Energy balance proxy: do not penalize Top-K router_derived norm specialists for having normEnergy > 1
      const energyImbalance =
        isRouterDerivedRms && normEnergy > 1.0
          ? Math.max(0, normEnergy - 1.45) * 0.35
          : Math.abs(normEnergy - 1.0) * 0.65;
      const swigluBalance =
        status === 'ablated'
          ? 0.05
          : Math.max(0.15, Math.min(1, 1 - energyImbalance - kurtosisRisk * 0.25));

      // Composite Quality Score (0..100); reserve 0..7 for zero-ablated dead experts
      const rawScore =
        reapScore * 46 +
        hopeUniqueness * 26 +
        swigluBalance * 28 -
        kurtosisRisk * 34;
      const minNonAblatedScore = status === 'ablated' ? 0 : 8;
      const qualityScore = Math.max(minNonAblatedScore, Math.min(100, Math.round(rawScore)));

      let grade: MoEExpertHealthGrade = 'healthy';
      let reason = `${simPrefix}Balanced REAP static prior and stable energy profile.`;

      if (status === 'ablated') {
        grade = 'degrading';
        reason = 'Zero-ablated expert (dead output — replace or revert if routed).';
      } else if (kurtosisRisk >= 0.64 || qualityScore < 26) {
        grade = 'degrading';
        reason =
          kurtosisRisk >= 0.64
            ? `${simPrefix}Severe norm/prior anomaly (z=${anomalyZ.toFixed(1)}σ) — inspect with Deep Spectral Audit.`
            : `${simPrefix}Collapsed REAP static prior and low energy harmony — inspect or replace.`;
      } else if (qualityScore >= 72 && isTopK) {
        grade = 'best';
        reason = `${simPrefix}Top-K static prior specialist: REAP (${reapScore.toFixed(2)}) & distinct prior profile (${hopeUniqueness.toFixed(2)}).`;
      } else if (qualityScore < 44 && !isTopK) {
        grade = 'redundant';
        reason = isSim
          ? `${simPrefix}Simulated low REAP prior (${reapScore.toFixed(2)}) in procedural fixture (not a real pruning candidate).`
          : `Low static REAP prior (${reapScore.toFixed(2)}) — verify with token-corpus activation before pruning.`;
      }

      if (grade === 'best') bestCount++;
      else if (grade === 'degrading') degradingCount++;
      else if (grade === 'redundant') redundantCount++;
      else healthyCount++;

      qualitySum += qualityScore;
      measuredExpertCount++;
      const metric: MoEExpertHealthMetric = {
        layerIndex: layer.layerIndex,
        expertIndex: e,
        reapScore,
        hopeUniqueness,
        kurtosisRisk,
        swigluBalance,
        qualityScore,
        grade,
        reason,
      };
      allMetrics.push(metric);
      expertMap.set(idKey, metric);
    }
  }

  const measuredMetrics = allMetrics.filter(
    (m): m is MoEExpertHealthMetric & { qualityScore: number } =>
      m.qualityScore !== null && m.grade !== 'n-a',
  );
  const sortedDesc = [...measuredMetrics].sort((a, b) => b.qualityScore - a.qualityScore);
  const sortedAsc = [...measuredMetrics].sort((a, b) => a.qualityScore - b.qualityScore);

  return {
    totalExperts: allMetrics.length,
    bestCount,
    healthyCount,
    redundantCount,
    degradingCount,
    unmeasuredCount,
    avgQuality: measuredExpertCount > 0 ? Math.round(qualitySum / measuredExpertCount) : null,
    topBestExperts: sortedDesc.slice(0, 12),
    topWorstExperts: sortedAsc.slice(0, 12),
    expertMap,
  };
}

/**
 * Inspect ANY UnifiedModel (Dense SwiGLU like Inkling-2-Mini 26B OR Sparse MoE like Qwen4-35B-A3B)
 * as a donor source for cross-architecture specific-expert extraction & mixing without MergeKit.
 */
export function inspectCrossArchDonorModel(model: UnifiedModel): CrossArchDonorSummary | null {
  // First check if it's already an MoE architecture
  const moe = extractMoEArchitecture(model);
  if (moe) {
    const layers: CrossArchDonorLayerInfo[] = [];
    for (const l of moe.layers) {
      if (!l.gateTensor || !l.upTensor || !l.downTensor) continue;
      layers.push({
        layerIndex: l.layerIndex,
        isDenseFFN: false,
        hiddenDim: l.expertGateShape[1],
        ffnDim: l.expertGateShape[0],
        slotCount: l.expertCount,
        dtype: l.dtype,
        gateTensor: l.gateTensor,
        upTensor: l.upTensor,
        downTensor: l.downTensor,
      });
    }
    if (layers.length === 0) return null;
    return {
      modelId: model.id,
      fileName: model.fileName,
      arch: model.arch,
      isDenseFFN: false,
      hiddenDim: layers[0].hiddenDim,
      ffnDim: layers[0].ffnDim,
      layerCount: layers.length,
      slotsPerLayer: layers[0].slotCount,
      dtype: layers[0].dtype,
      layers,
    };
  }

  // Dense SwiGLU FFN architecture (e.g. Inkling-2-Mini 26B: ffn_gate [29440x5120], ffn_up [29440x5120], ffn_down [5120x29440])
  const denseLayers = new Map<
    number,
    { gate?: TensorRecord; up?: TensorRecord; down?: TensorRecord }
  >();

  for (const t of model.tensors) {
    if (t.layerIndex === null || t.layerIndex < 0 || t.layerIndex >= 9000) continue;
    if (t.logicalShape.length !== 2) continue;
    let entry = denseLayers.get(t.layerIndex);
    if (!entry) {
      entry = {};
      denseLayers.set(t.layerIndex, entry);
    }
    if (/ffn_gate\.weight$|gate_proj\.weight$/i.test(t.name)) entry.gate = t;
    else if (/ffn_up\.weight$|up_proj\.weight$/i.test(t.name)) entry.up = t;
    else if (/ffn_down\.weight$|down_proj\.weight$/i.test(t.name)) entry.down = t;
  }

  const sortedIndices = Array.from(denseLayers.keys())
    .filter((idx) => {
      const e = denseLayers.get(idx)!;
      return Boolean(e.gate && e.up && e.down);
    })
    .sort((a, b) => a - b);

  if (sortedIndices.length === 0) return null;

  const layers: CrossArchDonorLayerInfo[] = sortedIndices.map((layerIndex) => {
    const e = denseLayers.get(layerIndex)!;
    const ffnDim = e.gate!.logicalShape[0];
    const hiddenDim = e.gate!.logicalShape[1];
    // Partition dense SwiGLU FFN into coupled neuron clusters (~896 neurons/cluster -> 32 clusters on 29,440d Inkling!)
    const clusterSize = Math.min(ffnDim, 896);
    const slotCount = Math.max(1, Math.floor(ffnDim / Math.max(1, clusterSize)));
    return {
      layerIndex,
      isDenseFFN: true,
      hiddenDim,
      ffnDim,
      slotCount,
      dtype: e.gate!.dtype,
      gateTensor: e.gate!,
      upTensor: e.up!,
      downTensor: e.down!,
    };
  });

  return {
    modelId: model.id,
    fileName: model.fileName,
    arch: model.arch,
    isDenseFFN: true,
    hiddenDim: layers[0].hiddenDim,
    ffnDim: layers[0].ffnDim,
    layerCount: layers.length,
    slotsPerLayer: layers[0].slotCount,
    dtype: layers[0].dtype,
    layers,
  };
}

/**
 * Read a contiguous row window [rowStart .. rowStart+rowCount) from a 2D tensor via zero-RAM ByteSliceSource.
 */
async function readTensorRowWindowFloats(
  tensor: TensorRecord,
  rowStart: number,
  rowCount: number,
): Promise<Float32Array> {
  const rows = tensor.logicalShape[0];
  const cols = tensor.logicalShape[1];
  const clampedStart = Math.max(0, Math.min(rows - 1, rowStart));
  const actualRows = Math.max(1, Math.min(rowCount, rows - clampedStart));
  const elemStart = clampedStart * cols;
  const elemCount = actualRows * cols;

  const spec = getDtypeSpecForName(tensor.dtype);
  const blockElems = Math.max(1, spec.blockElements);
  const blockBytes = Math.max(1, spec.bytesPerBlock);
  const firstBlock = Math.floor(elemStart / blockElems);
  const lastBlock = Math.ceil((elemStart + elemCount) / blockElems);
  const byteStart = firstBlock * blockBytes;
  const byteEnd = Math.min(tensor.byteLength, lastBlock * blockBytes);
  const decodeElems = (lastBlock - firstBlock) * blockElems;

  let rawSlice: Uint8Array;
  if (tensor.rawBytes && tensor.rawBytes.byteLength >= byteEnd) {
    rawSlice = tensor.rawBytes.subarray(byteStart, byteEnd);
  } else if (tensor.source) {
    rawSlice = await tensor.source.readSlice(tensor.byteOffset + byteStart, tensor.byteOffset + byteEnd);
  } else {
    return new Float32Array(elemCount);
  }

  const decoded = decodeTensorBytesToFloat32(rawSlice, tensor.dtype, decodeElems);
  const localOffset = elemStart - firstBlock * blockElems;
  return decoded.slice(localOffset, localOffset + elemCount);
}

/**
 * Read a column window [colStart .. colStart+colCount) across ALL rows of a 2D tensor,
 * returning row-major [rows x colCount]. Used for dense down_proj [hidden x ffn] donor
 * extraction, where only a coupled neuron-column cluster is needed — reading whole row
 * windows and wrapping hidden rows modulo the window size fabricates repeated weights.
 */
export async function readTensorColumnWindowFloats(
  tensor: TensorRecord,
  colStart: number,
  colCount: number,
): Promise<Float32Array> {
  const rows = tensor.logicalShape[0];
  const cols = tensor.logicalShape[1];
  const safeColStart = Math.max(0, Math.min(cols - 1, colStart));
  const safeColCount = Math.max(0, Math.min(colCount, cols - safeColStart));
  const out = new Float32Array(rows * safeColCount);
  if (rows <= 0 || safeColCount <= 0) return out;
  if (!tensor.source && !(tensor.rawBytes && tensor.rawBytes.byteLength > 0)) {
    return out;
  }

  const [band] = await readTensorColumnBands(tensor, [{ colStart: safeColStart, colCount: safeColCount }]);
  if (band.rowByteStride === 0) return out;

  for (let r = 0; r < rows; r++) {
    const rowOff = r * band.rowByteStride;
    const rowByteLen = band.rowMeta ? band.rowMeta.byteLengths[r] : band.rowByteStride;
    if (rowByteLen <= 0) continue;
    const decodeElems = band.rowMeta ? band.rowMeta.decodeElements[r] : band.decodeElementsPerRow;
    const localOffset = band.rowMeta ? band.rowMeta.localElementOffsets[r] : band.localElementOffset;
    const rawSlice = band.rawBytes.subarray(rowOff, rowOff + rowByteLen);
    const decoded = decodeTensorBytesToFloat32(rawSlice, tensor.dtype, decodeElems);
    out.set(decoded.subarray(localOffset, localOffset + safeColCount), r * safeColCount);
  }
  return out;
}

/**
 * Deterministic subspace projection matrix action (shared linear map for every row):
 * Projects a row vector v of length d_src -> d_dst.
 *  - 'salience_subspace_fold': disjoint block folding (rows have disjoint support).
 *  - 'coupled_svd_procrustes' / 'ties_sign_consensus': fixed 4-tap stride fold with
 *    Walsh-like signs (historical method id retained for saved strategies; this is NOT
 *    an SVD/Procrustes solve — see transplantCrossArchExpert coupled-sign handling).
 */
function projectHiddenVectorOrthonormal(
  src: Float32Array,
  srcOffset: number,
  dSrc: number,
  dst: Float32Array,
  dstOffset: number,
  dDst: number,
  method: CrossArchAlignmentMethod,
): void {
  if (dSrc === dDst) {
    for (let j = 0; j < dDst; j++) {
      dst[dstOffset + j] = src[srcOffset + j];
    }
    return;
  }

  if (method === 'salience_subspace_fold') {
    // Energy-matched block folding across hidden channels
    const ratio = dSrc / dDst;
    const invNorm = 1 / Math.sqrt(Math.max(1, ratio));
    for (let j = 0; j < dDst; j++) {
      const start = Math.floor(j * ratio);
      const end = Math.max(start + 1, Math.min(dSrc, Math.floor((j + 1) * ratio)));
      let acc = 0;
      for (let k = start; k < end; k++) {
        // Alternating phase sign preserves mean-zero variance across folded bins
        const sign = (k & 1) === 0 ? 1 : -1;
        acc += src[srcOffset + k] * sign;
      }
      dst[dstOffset + j] = acc * invNorm;
    }
    return;
  }

  // Deterministic 4-tap stride fold (shared across all rows/projections so SwiGLU
  // coupling is preserved): each output tap mixes 4 source coordinates with a
  // Walsh-like sign pattern. Overlapping taps mean this is not an orthogonal map.
  const taps = 4;
  const scale = 1 / Math.sqrt(taps);
  const stride1 = Math.max(1, Math.floor(dSrc / dDst));
  const stride2 = Math.max(1, Math.floor((dSrc * 37) / 100));
  const stride3 = Math.max(1, Math.floor((dSrc * 71) / 100));

  for (let j = 0; j < dDst; j++) {
    const i0 = (j * stride1) % dSrc;
    const i1 = (i0 + stride2) % dSrc;
    const i2 = (i0 + stride3) % dSrc;
    const i3 = (dSrc - 1 - i0) % dSrc;
    const v =
      (src[srcOffset + i0] +
        ((j & 1) === 0 ? 1 : -1) * src[srcOffset + i1] +
        ((j & 2) === 0 ? 1 : -1) * src[srcOffset + i2] -
        src[srcOffset + i3]) *
      scale;
    dst[dstOffset + j] = v;
  }

}

/**
 * Native Cross-Architecture Specific-Expert Extraction & Mixing (NO MergeKit!).
 * Extracts a coupled SwiGLU expert (gate, up, down) from ANY donor architecture
 * (e.g., dense Inkling-2-Mini 26B [29440x5120] OR sparse Qwen4-35B-A3B [128, 896, 2048]),
 * bridges mismatched hidden/intermediate dimensions via coupled SwiGLU neuron extraction and
 * deterministic hidden-dimension folding (the 'coupled_svd_procrustes' method id is retained for
 * compatibility; this is NOT an SVD/Procrustes/CCA solve — see projectHiddenVectorOrthonormal),
 * TIES Sign-Consensus, or Salience Folding, matches Frobenius RMS energy to prevent perplexity shock,
 * and re-encodes bit-exact into the target model's native dtype (NVFP4, Q4_K, F16, etc.)!
 */
/**
 * Linear-time O(n) in-place k-th order statistic selection (3-way Dutch National Flag
 * Quickselect with median-of-three pivot). Matches `Float64Array.prototype.sort()[k]`
 * bit-for-bit, including duplicate-heavy arrays and NaN ordering (NaN sorts last).
 */
export function selectKthSmallest(arr: Float64Array, k: number): number {
  const n = arr.length;
  if (n === 0) return NaN;
  const target = Math.max(0, Math.min(n - 1, k));
  const swap = (a: number, b: number) => {
    const t = arr[a];
    arr[a] = arr[b];
    arr[b] = t;
  };
  let validEnd = n;
  for (let i = 0; i < validEnd; ) {
    if (Number.isNaN(arr[i])) swap(i, --validEnd);
    else i++;
  }
  if (target >= validEnd) return NaN;

  let left = 0;
  let right = validEnd - 1;
  while (left < right) {
    const mid = (left + right) >>> 1;
    if (arr[mid] < arr[left]) swap(left, mid);
    if (arr[right] < arr[left]) swap(left, right);
    if (arr[right] < arr[mid]) swap(mid, right);
    const pivot = arr[mid];
    let lt = left;
    let i = left;
    let gt = right;
    while (i <= gt) {
      const v = arr[i];
      if (v < pivot) swap(i++, lt++);
      else if (v > pivot) swap(i, gt--);
      else i++;
    }
    if (target < lt) right = lt - 1;
    else if (target > gt) left = gt + 1;
    else return pivot;
  }
  return arr[left];
}

export interface CrossArchProjectionAlphas {
  gate?: number;
  up?: number;
  down?: number;
}

export interface CrossArchCalibrationInput {
  srcAct: Float32Array;
  tgtAct: Float32Array;
  tokens: number;
  dSrc: number;
  dTgt: number;
  srcOutAct?: Float32Array;
  tgtOutAct?: Float32Array;
  dSrcOut?: number;
  dTgtOut?: number;
  calibrationDataset?: string;
  sourceCheckpoint?: string;
  targetCheckpoint?: string;
  layerIndex?: number;
}

export interface PairedActivationBinding {
  expectedLayerIndex?: number;
  expectedSourceCheckpointIds?: readonly string[];
  expectedTargetCheckpointIds?: readonly string[];
}

export const HUNGARIAN_NEURON_MAX_DIM = 2048;

function checkpointMatchesAny(actual: string, expectedIds: readonly string[]): boolean {
  const norm = actual.trim();
  return expectedIds.some((id) => id.trim() === norm);
}

export function resolveValidatedPairedActivations(
  srcHiddenDim: number,
  targetHiddenDim: number,
  byotTelemetry?: ByotTelemetry | null,
  pairedActivations?: CrossArchCalibrationInput | DecodedByotPairedActivations | null,
  binding?: PairedActivationBinding,
): CrossArchCalibrationInput {
  let resolved: CrossArchCalibrationInput | null = null;
  if (pairedActivations) {
    resolved = pairedActivations;
  } else if (byotTelemetry) {
    const decoded = byotPairedActivationsForTensor(byotTelemetry);
    if (decoded) resolved = decoded;
  }
  if (!resolved) {
    throw new Error(
      'Calibrated Procrustes + Hungarian alignment requires authentic paired source and target BYOT activations ' +
        '(sourceSamples & targetSamples). Silent fallback to legacy stride folding is disabled.',
    );
  }
  if (binding?.expectedLayerIndex !== undefined && resolved.layerIndex !== undefined) {
    if (resolved.layerIndex !== binding.expectedLayerIndex) {
      throw new Error(
        `Paired calibration layerIndex (${resolved.layerIndex}) does not match target layerIndex (${binding.expectedLayerIndex}).`,
      );
    }
  }
  if (
    binding?.expectedSourceCheckpointIds &&
    binding.expectedSourceCheckpointIds.length > 0 &&
    resolved.sourceCheckpoint !== undefined &&
    resolved.sourceCheckpoint.trim().length > 0
  ) {
    if (!checkpointMatchesAny(resolved.sourceCheckpoint, binding.expectedSourceCheckpointIds)) {
      throw new Error(
        `Paired calibration sourceCheckpoint (${JSON.stringify(resolved.sourceCheckpoint)}) does not match donor checkpoint (${binding.expectedSourceCheckpointIds.join(' | ')}).`,
      );
    }
  }
  if (
    binding?.expectedTargetCheckpointIds &&
    binding.expectedTargetCheckpointIds.length > 0 &&
    resolved.targetCheckpoint !== undefined &&
    resolved.targetCheckpoint.trim().length > 0
  ) {
    if (!checkpointMatchesAny(resolved.targetCheckpoint, binding.expectedTargetCheckpointIds)) {
      throw new Error(
        `Paired calibration targetCheckpoint (${JSON.stringify(resolved.targetCheckpoint)}) does not match target checkpoint (${binding.expectedTargetCheckpointIds.join(' | ')}).`,
      );
    }
  }
  const { srcAct, tgtAct, tokens, dSrc, dTgt } = resolved;
  if (!Number.isInteger(tokens) || tokens < 1) {
    throw new Error(`Calibrated alignment requires at least 1 paired calibration token, got ${tokens}.`);
  }
  if (dSrc !== srcHiddenDim) {
    throw new Error(
      `Paired calibration source width (${dSrc}) does not match donor hidden width (${srcHiddenDim}).`,
    );
  }
  if (dTgt !== targetHiddenDim) {
    throw new Error(
      `Paired calibration target width (${dTgt}) does not match target hidden width (${targetHiddenDim}).`,
    );
  }
  if (srcAct.length !== tokens * dSrc || tgtAct.length !== tokens * dTgt) {
    throw new Error(
      `Paired calibration tensor lengths (${srcAct.length}, ${tgtAct.length}) disagree with [${tokens}x${dSrc}] / [${tokens}x${dTgt}].`,
    );
  }
  for (let i = 0; i < srcAct.length; i++) {
    if (!Number.isFinite(srcAct[i]!)) {
      throw new Error(`Paired calibration source activation contains non-finite value at index ${i}.`);
    }
  }
  for (let i = 0; i < tgtAct.length; i++) {
    if (!Number.isFinite(tgtAct[i]!)) {
      throw new Error(`Paired calibration target activation contains non-finite value at index ${i}.`);
    }
  }
  if (resolved.srcOutAct || resolved.tgtOutAct) {
    if (!resolved.srcOutAct || !resolved.tgtOutAct) {
      throw new Error('Paired calibration output activations must provide both source and target arrays.');
    }
    const dSrcOut = resolved.dSrcOut ?? srcHiddenDim;
    const dTgtOut = resolved.dTgtOut ?? targetHiddenDim;
    if (dSrcOut !== srcHiddenDim || dTgtOut !== targetHiddenDim) {
      throw new Error(
        `Paired calibration output widths (${dSrcOut} -> ${dTgtOut}) must match hidden widths (${srcHiddenDim} -> ${targetHiddenDim}).`,
      );
    }
    if (resolved.srcOutAct.length !== tokens * dSrcOut || resolved.tgtOutAct.length !== tokens * dTgtOut) {
      throw new Error('Paired calibration output activation lengths do not match token count and hidden widths.');
    }
    for (let i = 0; i < resolved.srcOutAct.length; i++) {
      if (!Number.isFinite(resolved.srcOutAct[i]!)) {
        throw new Error(`Paired calibration source output activation contains non-finite value at index ${i}.`);
      }
    }
    for (let i = 0; i < resolved.tgtOutAct.length; i++) {
      if (!Number.isFinite(resolved.tgtOutAct[i]!)) {
        throw new Error(`Paired calibration target output activation contains non-finite value at index ${i}.`);
      }
    }
  }
  return resolved;
}

/**
 * Computes coupled SwiGLU neuron cosine distance between donor neuron `sIdx`
 * and target neuron `tIdx` using the concatenated (gate_row, up_row, down_col)
 * signature so gate, up, and down remain strictly coupled.
 */
function hasNonZeroEnergy(arr: ArrayLike<number>): boolean {
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i]!;
    if (v !== 0 && Number.isFinite(v)) return true;
  }
  return false;
}

function coupledNeuronCost(
  srcGate: Float32Array,
  srcUp: Float32Array,
  srcDownT: Float32Array,
  sIdx: number,
  tgtGate: Float32Array,
  tgtUp: Float32Array,
  tgtDownT: Float32Array,
  tIdx: number,
  hiddenDim: number,
): number {
  const sOff = sIdx * hiddenDim;
  const tOff = tIdx * hiddenDim;
  let dot = 0;
  let nS = 0;
  let nT = 0;
  for (let j = 0; j < hiddenDim; j++) {
    const sg = srcGate[sOff + j]!;
    const su = srcUp[sOff + j]!;
    const sd = srcDownT[sOff + j]!;
    const tg = tgtGate[tOff + j]!;
    const tu = tgtUp[tOff + j]!;
    const td = tgtDownT[tOff + j]!;
    dot += sg * tg + su * tu + sd * td;
    nS += sg * sg + su * su + sd * sd;
    nT += tg * tg + tu * tu + td * td;
  }
  if (nS === 0 && nT === 0) return 0;
  if (nS === 0 || nT === 0) return 1;
  const cos = Math.max(-1, Math.min(1, dot / (Math.sqrt(nS) * Math.sqrt(nT))));
  return 1 - cos;
}

export async function transplantCrossArchExpert(options: {
  donorModel: UnifiedModel;
  donorLayerIndex: number;
  donorSlotIndex: number;
  targetLayer: MoELayerRecord;
  targetExpertIndex: number;
  alignmentMethod: CrossArchAlignmentMethod;
  blendAlpha: number;
  projectionAlphas?: CrossArchProjectionAlphas;
  rmsEnergyMatch?: boolean;
  tiesTrimPercent?: number;
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
  scaleSearch?: ScaleSearchTier;
  byotTelemetry?: ByotTelemetry | null;
  pairedActivations?: CrossArchCalibrationInput | DecodedByotPairedActivations | null;
  transportMode?: ProcrustesTransportMode;
  targetModel?: UnifiedModel | null;
  targetCheckpointId?: string;
  neuronMatching?: 'hungarian' | 'identity';
  routerCalibration?: CrossArchRouterCalibrationInput;
  targetSourceSHA256?: string;
}): Promise<{
  nextProjectionBytes: Partial<Record<MoEProjectionKey, Uint8Array>>;
  targetBeforeBytes?: Partial<Record<MoEProjectionKey, Uint8Array>>;
  affectedCount: number;
  maxAbsDelta: number;
  totalBytes: number;
  combinedSha256: string;
  bridgeLabel: string;
  alignmentReceipt: CrossArchAlignmentReceipt;
  routerCalibration: CrossArchRouterCalibrationReceipt;
}> {
  const {
    donorModel,
    donorLayerIndex,
    donorSlotIndex,
    targetLayer,
    targetExpertIndex,
    alignmentMethod,
    blendAlpha,
    projectionAlphas,
    rmsEnergyMatch = true,
    tiesTrimPercent = 30,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
    scaleSearch,
    byotTelemetry,
    pairedActivations,
    transportMode,
    targetModel,
    targetCheckpointId,
    neuronMatching,
    routerCalibration: routerCalibrationInput,
    targetSourceSHA256,
  } = options;
  const scaleSearchOptions: ScaleSearchOptions | undefined = scaleSearch ? { scaleSearch } : undefined;

  const donorSummary = inspectCrossArchDonorModel(donorModel);
  if (!donorSummary) {
    throw new Error(`Donor checkpoint "${donorModel.fileName}" has no compatible SwiGLU FFN or MoE tensors.`);
  }

  const donorLayer =
    donorSummary.layers.find((l) => l.layerIndex === donorLayerIndex) ??
    donorSummary.layers[Math.min(donorLayerIndex, donorSummary.layers.length - 1)];

  const targetFfnDim = targetLayer.expertGateShape[0];
  const targetHiddenDim = targetLayer.expertGateShape[1];
  const srcHiddenDim = donorLayer.hiddenDim;
  const clampAlpha = (v: number | undefined, fallback: number) =>
    Math.max(0.0, Math.min(1.0, v !== undefined && Number.isFinite(v) ? v : fallback));
  const baseAlpha = Math.max(0.0, Math.min(1.0, blendAlpha));
  const gateAlpha = clampAlpha(projectionAlphas?.gate, baseAlpha);
  const upAlpha = clampAlpha(projectionAlphas?.up, baseAlpha);
  const downAlpha = clampAlpha(projectionAlphas?.down, baseAlpha);

  // Step 1 & 2: Extract coupled SwiGLU donor rows (gate, up, down) and target expert's
  // existing Gate, Up, Down matrices concurrently without loading 14 GB into RAM!
  let srcGate: Float32Array;
  let srcUp: Float32Array;
  let srcDownT: Float32Array; // Stored as [ffnSlice, srcHiddenDim] for coupled neuron alignment
  let srcFfnRows = targetFfnDim;
  let donorRouterRow: Float32Array | null = null;

  const targetReadsPromise = Promise.all(
    (['gate', 'up', 'down'] as const).map((p) =>
      readExpertProjectionBytes(targetLayer, p, targetExpertIndex, expertSliceOverlays, layerBinaryOverrides, rawOverlays),
    ),
  );

  let targetGateRead: Awaited<ReturnType<typeof readExpertProjectionBytes>>;
  let targetUpRead: Awaited<ReturnType<typeof readExpertProjectionBytes>>;
  let targetDownRead: Awaited<ReturnType<typeof readExpertProjectionBytes>>;

  if (!donorLayer.isDenseFFN) {
    // Donor is an MoE checkpoint -> read exact single expert slice concurrently with target reads
    const donorMoe = extractMoEArchitecture(donorModel)!;
    const dLayer =
      donorMoe.layers.find((l) => l.layerIndex === donorLayer.layerIndex) ?? donorMoe.layers[0];
    const safeSlot = Math.max(0, Math.min(dLayer.expertCount - 1, donorSlotIndex));
    const shouldReadDonorRouter = Boolean(
      routerCalibrationInput && dLayer.routerTensor && dLayer.routerTensor.logicalShape.length === 2,
    );
    const [[gRead, uRead, dRead, rRead], [tGate, tUp, tDown]] = await Promise.all([
      Promise.all([
        readExpertProjectionBytes(dLayer, 'gate', safeSlot),
        readExpertProjectionBytes(dLayer, 'up', safeSlot),
        readExpertProjectionBytes(dLayer, 'down', safeSlot),
        shouldReadDonorRouter ? readExpertProjectionBytes(dLayer, 'router', safeSlot) : Promise.resolve(null),
      ]),
      targetReadsPromise,
    ]);
    if (!gRead || !uRead || !dRead) {
      throw new Error(`Failed to read donor MoE expert L${donorLayer.layerIndex}·E${safeSlot}`);
    }
    targetGateRead = tGate;
    targetUpRead = tUp;
    targetDownRead = tDown;
    if (rRead && rRead.elementCount === srcHiddenDim) {
      donorRouterRow = decodeTensorBytesToFloat32(rRead.rawBytes, rRead.tensor.dtype, rRead.elementCount);
    }
    srcFfnRows = dLayer.expertGateShape[0];
    srcGate = decodeTensorBytesToFloat32(gRead.rawBytes, gRead.tensor.dtype, gRead.elementCount);
    srcUp = decodeTensorBytesToFloat32(uRead.rawBytes, uRead.tensor.dtype, uRead.elementCount);
    const rawDown = decodeTensorBytesToFloat32(dRead.rawBytes, dRead.tensor.dtype, dRead.elementCount);
    // Transpose down [srcHiddenDim x srcFfnRows] -> [srcFfnRows x srcHiddenDim]
    srcDownT = new Float32Array(srcFfnRows * srcHiddenDim);
    for (let h = 0; h < srcHiddenDim; h++) {
      const rowOff = h * srcFfnRows;
      for (let k = 0; k < srcFfnRows; k++) {
        srcDownT[k * srcHiddenDim + h] = rawDown[rowOff + k];
      }
    }
  } else {
    // Donor is a DENSE SwiGLU FFN model (e.g. Inkling-2-Mini 26B [29440x5120])!
    // Extract a coupled cluster of targetFfnDim paired (gate_row, up_row, down_col) neurons!
    const clusterSize = Math.min(donorLayer.ffnDim, targetFfnDim);
    const safeSlot = Math.max(0, Math.min(donorLayer.slotCount - 1, donorSlotIndex));
    const rowStart = Math.min(donorLayer.ffnDim - clusterSize, safeSlot * clusterSize);
    srcFfnRows = clusterSize;

    // Dense down [srcHiddenDim x ffnDim]: read the coupled neuron COLUMNS across all
    // hidden rows concurrently with gate, up, and target reads.
    const [[gFloats, uFloats, downColWindow], [tGate, tUp, tDown]] = await Promise.all([
      Promise.all([
        readTensorRowWindowFloats(donorLayer.gateTensor, rowStart, clusterSize),
        readTensorRowWindowFloats(donorLayer.upTensor, rowStart, clusterSize),
        readTensorColumnWindowFloats(donorLayer.downTensor, rowStart, clusterSize),
      ]),
      targetReadsPromise,
    ]);
    srcGate = gFloats;
    srcUp = uFloats;
    targetGateRead = tGate;
    targetUpRead = tUp;
    targetDownRead = tDown;
    srcDownT = new Float32Array(srcFfnRows * srcHiddenDim);
    for (let k = 0; k < srcFfnRows; k++) {
      const dstOff = k * srcHiddenDim;
      for (let h = 0; h < srcHiddenDim; h++) {
        srcDownT[dstOff + h] = downColWindow[h * clusterSize + k] ?? 0;
      }
    }
  }

  if (!targetGateRead || !targetUpRead || !targetDownRead) {
    throw new Error(`Target MoE expert L${targetLayer.layerIndex}·E${targetExpertIndex} tensors unavailable.`);
  }

  const tgtGateF = decodeTensorBytesToFloat32(
    targetGateRead.rawBytes,
    targetGateRead.tensor.dtype,
    targetGateRead.elementCount,
  );
  const tgtUpF = decodeTensorBytesToFloat32(
    targetUpRead.rawBytes,
    targetUpRead.tensor.dtype,
    targetUpRead.elementCount,
  );
  const tgtDownF = decodeTensorBytesToFloat32(
    targetDownRead.rawBytes,
    targetDownRead.tensor.dtype,
    targetDownRead.elementCount,
  );

  // Step 3: Project each coupled SwiGLU neuron (gate_k, up_k, down_k) into target hiddenDim
  let alignedGate: Float32Array = new Float32Array(targetFfnDim * targetHiddenDim);
  let alignedUp: Float32Array = new Float32Array(targetFfnDim * targetHiddenDim);
  let alignedDownT: Float32Array = new Float32Array(targetFfnDim * targetHiddenDim);

  let calibratedReceiptMeta:
    | {
        transportMode: ProcrustesTransportMode;
        rankUsed: number;
        outputRankUsed?: number;
        verificationRefusalReason?: string;
        alignmentResidual: number;
        orthogonalityError: number;
        outputAlignmentResidual?: number;
        outputOrthogonalityError?: number;
        hungarianTotalCost: number;
        matchedNeurons: number;
        calibrationDataset?: string;
        sourceCheckpoint?: string;
        targetCheckpoint?: string;
        tokenCount: number;
      }
    | undefined;
  let calibrationVerified = false;

  if (alignmentMethod === 'calibrated_procrustes_hungarian') {
    const expectedSourceCheckpointIds = [donorModel.id, donorModel.fileName, donorModel.arch].filter(
      (v): v is string => typeof v === 'string' && v.trim().length > 0,
    );
    const expectedTargetCheckpointIds = [
      targetCheckpointId,
      targetModel?.id,
      targetModel?.fileName,
      targetModel?.arch,
    ].filter((v): v is string => typeof v === 'string' && v.trim().length > 0);
    const cal = resolveValidatedPairedActivations(
      srcHiddenDim,
      targetHiddenDim,
      byotTelemetry,
      pairedActivations,
      {
        expectedLayerIndex: targetLayer.layerIndex,
        expectedSourceCheckpointIds,
        expectedTargetCheckpointIds,
      },
    );
    const effectiveMode: ProcrustesTransportMode =
      transportMode ?? (srcHiddenDim > targetHiddenDim ? 'whitened' : 'orthogonal');

    const inFit = rectangularProcrustes(cal.srcAct, cal.tgtAct, cal.tokens, srcHiddenDim, targetHiddenDim, {
      mode: effectiveMode,
    });
    const outFit =
      cal.srcOutAct && cal.tgtOutAct
        ? rectangularProcrustes(cal.srcOutAct, cal.tgtOutAct, cal.tokens, srcHiddenDim, targetHiddenDim, {
            mode: effectiveMode,
          })
        : inFit;

    // Transport donor gate/up [srcFfnRows x srcHiddenDim] -> [srcFfnRows x targetHiddenDim]
    // and donor downT [srcFfnRows x srcHiddenDim] -> [srcFfnRows x targetHiddenDim] using
    // the direct 'identity' bypass on the FFN neuron axis (never allocating an N x N matrix):
    //   W_gate_tgt = W_gate_src @ T_in
    //   W_up_tgt   = W_up_src   @ T_in
    //   W_down_tgt^T = (T_out^T @ W_down_src)^T = W_down_src^T @ T_out = srcDownT @ T_out
    const projGate64 = transportTaskVector(srcGate, srcFfnRows, srcHiddenDim, inFit.T, 'identity');
    const projUp64 = transportTaskVector(srcUp, srcFfnRows, srcHiddenDim, inFit.T, 'identity');
    const projDownT64 = transportTaskVector(srcDownT, srcFfnRows, srcHiddenDim, outFit.T, 'identity');

    const projGateF32 = Float32Array.from(projGate64);
    const projUpF32 = Float32Array.from(projUp64);
    const projDownTF32 = Float32Array.from(projDownT64);

    // Transpose tgtDownF [targetHiddenDim x targetFfnDim] -> [targetFfnDim x targetHiddenDim].
    const tgtDownTF32 = new Float32Array(targetFfnDim * targetHiddenDim);
    for (let h = 0; h < targetHiddenDim; h++) {
      const hOff = h * targetFfnDim;
      for (let k = 0; k < targetFfnDim; k++) {
        tgtDownTF32[k * targetHiddenDim + h] = tgtDownF[hOff + k]!;
      }
    }

    // Coupled SwiGLU neuron matching: ONE shared permutation across gate rows, up rows,
    // and down columns. Bypass dense O(N^2) Hungarian cost allocation when identity mode
    // is explicitly requested or FFN width exceeds HUNGARIAN_NEURON_MAX_DIM (2048).
    const useIdentityMatching =
      neuronMatching === 'identity' || Math.max(srcFfnRows, targetFfnDim) > HUNGARIAN_NEURON_MAX_DIM;

    let colToRow: number[];
    let hungarianTotalCost = 0;
    if (useIdentityMatching) {
      const matched = Math.min(srcFfnRows, targetFfnDim);
      colToRow = new Array<number>(targetFfnDim);
      for (let t = 0; t < targetFfnDim; t++) {
        if (t < matched) {
          colToRow[t] = t;
          hungarianTotalCost += coupledNeuronCost(
            projGateF32,
            projUpF32,
            projDownTF32,
            t,
            tgtGateF,
            tgtUpF,
            tgtDownTF32,
            t,
            targetHiddenDim,
          );
        } else {
          colToRow[t] = -1;
        }
      }
    } else {
      const cost = new Float64Array(srcFfnRows * targetFfnDim);
      for (let s = 0; s < srcFfnRows; s++) {
        for (let t = 0; t < targetFfnDim; t++) {
          cost[s * targetFfnDim + t] = coupledNeuronCost(
            projGateF32,
            projUpF32,
            projDownTF32,
            s,
            tgtGateF,
            tgtUpF,
            tgtDownTF32,
            t,
            targetHiddenDim,
          );
        }
      }
      const assignment = hungarianAssignment(cost, srcFfnRows, targetFfnDim);
      colToRow = assignment.colToRow;
      hungarianTotalCost = assignment.totalCost;
    }

    let matchedNeurons = 0;

    if (useIdentityMatching && srcFfnRows === targetFfnDim) {
      // Direct zero-copy identity bypass for equal-width identity matching.
      matchedNeurons = targetFfnDim;
      alignedGate = projGateF32;
      alignedUp = projUpF32;
      alignedDownT = projDownTF32;
    } else if (srcFfnRows === targetFfnDim) {
      // Full bijection: perm[t] = matched source neuron index for target slot t.
      const perm = colToRow.slice();
      matchedNeurons = targetFfnDim;
      alignedGate = applyNeuronPermutation(projGateF32, targetFfnDim, targetHiddenDim, perm);
      alignedUp = applyNeuronPermutation(projUpF32, targetFfnDim, targetHiddenDim, perm);
      alignedDownT = applyNeuronPermutation(projDownTF32, targetFfnDim, targetHiddenDim, perm);
    } else if (srcFfnRows > targetFfnDim) {
      // Every target slot is matched to a distinct source neuron.
      // Gather the matched source subset in ascending source order, then apply
      // ONE shared permutation via applyNeuronPermutation to place each into its
      // assigned target slot.
      const selectedSrc = colToRow.slice().sort((a, b) => a - b);
      const srcToLocal = new Map<number, number>();
      selectedSrc.forEach((sIdx, localIdx) => srcToLocal.set(sIdx, localIdx));
      const subGate = new Float32Array(targetFfnDim * targetHiddenDim);
      const subUp = new Float32Array(targetFfnDim * targetHiddenDim);
      const subDownT = new Float32Array(targetFfnDim * targetHiddenDim);
      for (let i = 0; i < targetFfnDim; i++) {
        const sIdx = selectedSrc[i]!;
        subGate.set(projGateF32.subarray(sIdx * targetHiddenDim, (sIdx + 1) * targetHiddenDim), i * targetHiddenDim);
        subUp.set(projUpF32.subarray(sIdx * targetHiddenDim, (sIdx + 1) * targetHiddenDim), i * targetHiddenDim);
        subDownT.set(projDownTF32.subarray(sIdx * targetHiddenDim, (sIdx + 1) * targetHiddenDim), i * targetHiddenDim);
      }
      const perm = colToRow.map((sIdx) => srcToLocal.get(sIdx)!);
      matchedNeurons = targetFfnDim;
      alignedGate = applyNeuronPermutation(subGate, targetFfnDim, targetHiddenDim, perm);
      alignedUp = applyNeuronPermutation(subUp, targetFfnDim, targetHiddenDim, perm);
      alignedDownT = applyNeuronPermutation(subDownT, targetFfnDim, targetHiddenDim, perm);
    } else {
      // Fewer source neurons than target slots: build a target-sized buffer where
      // matched slots receive their assigned source neuron via ONE shared permutation,
      // and unmatched target slots retain their existing target weights (zero delta).
      const paddedGate = new Float32Array(targetFfnDim * targetHiddenDim);
      const paddedUp = new Float32Array(targetFfnDim * targetHiddenDim);
      const paddedDownT = new Float32Array(targetFfnDim * targetHiddenDim);
      paddedGate.set(projGateF32, 0);
      paddedUp.set(projUpF32, 0);
      paddedDownT.set(projDownTF32, 0);
      let nextFill = srcFfnRows;
      const perm = new Array<number>(targetFfnDim);
      for (let t = 0; t < targetFfnDim; t++) {
        const sIdx = colToRow[t]!;
        if (sIdx >= 0) {
          perm[t] = sIdx;
          matchedNeurons++;
        } else {
          const fillSlot = nextFill++;
          paddedGate.set(tgtGateF.subarray(t * targetHiddenDim, (t + 1) * targetHiddenDim), fillSlot * targetHiddenDim);
          paddedUp.set(tgtUpF.subarray(t * targetHiddenDim, (t + 1) * targetHiddenDim), fillSlot * targetHiddenDim);
          paddedDownT.set(
            tgtDownTF32.subarray(t * targetHiddenDim, (t + 1) * targetHiddenDim),
            fillSlot * targetHiddenDim,
          );
          perm[t] = fillSlot;
        }
      }
      alignedGate = applyNeuronPermutation(paddedGate, targetFfnDim, targetHiddenDim, perm);
      alignedUp = applyNeuronPermutation(paddedUp, targetFfnDim, targetHiddenDim, perm);
      alignedDownT = applyNeuronPermutation(paddedDownT, targetFfnDim, targetHiddenDim, perm);
    }

    const inRank = inFit.rankUsed ?? 0;
    const outRank = outFit.rankUsed ?? 0;
    const hasInputEnergy = hasNonZeroEnergy(cal.srcAct) && hasNonZeroEnergy(cal.tgtAct);
    const hasOutputEnergy =
      cal.srcOutAct && cal.tgtOutAct
        ? hasNonZeroEnergy(cal.srcOutAct) && hasNonZeroEnergy(cal.tgtOutAct)
        : true;
    const hasFiniteResiduals = Number.isFinite(inFit.residual) && Number.isFinite(outFit.residual);
    const hasPositiveRank = inRank > 0 && outRank > 0;
    calibrationVerified = hasInputEnergy && hasOutputEnergy && hasFiniteResiduals && hasPositiveRank;

    let verificationRefusalReason: string | undefined;
    if (!calibrationVerified) {
      if (!hasInputEnergy) {
        verificationRefusalReason =
          'Degenerate all-zero paired input calibration activations cannot verify basis correspondence.';
      } else if (!hasOutputEnergy) {
        verificationRefusalReason =
          'Degenerate all-zero paired output calibration activations cannot verify basis correspondence.';
      } else if (!hasPositiveRank) {
        verificationRefusalReason =
          `Zero-rank calibrated Procrustes fit (rankUsed=${inRank}${outFit !== inFit ? `, outputRankUsed=${outRank}` : ''}) cannot verify basis correspondence.`;
      } else {
        verificationRefusalReason = 'Non-finite calibrated Procrustes residual cannot verify basis correspondence.';
      }
    }

    calibratedReceiptMeta = {
      transportMode: effectiveMode,
      rankUsed: inRank,
      ...(outFit !== inFit ? { outputRankUsed: outRank } : {}),
      ...(verificationRefusalReason ? { verificationRefusalReason } : {}),
      alignmentResidual: inFit.residual,
      orthogonalityError: inFit.orthogonalityError,
      ...(outFit !== inFit
        ? {
            outputAlignmentResidual: outFit.residual,
            outputOrthogonalityError: outFit.orthogonalityError,
          }
        : {}),
      hungarianTotalCost,
      matchedNeurons,
      calibrationDataset: cal.calibrationDataset,
      sourceCheckpoint: cal.sourceCheckpoint,
      targetCheckpoint: cal.targetCheckpoint,
      tokenCount: cal.tokens,
    };
  } else {
    // Legacy uncalibrated path: compute coupled SwiGLU neuron importance ranking
    // if srcFfnRows !== targetFfnDim and project via projectHiddenVectorOrthonormal.
    const neuronOrder: number[] = [];
    if (srcFfnRows > targetFfnDim) {
      const scored: { k: number; imp: number }[] = [];
      for (let k = 0; k < srcFfnRows; k++) {
        let gNorm = 0;
        let uNorm = 0;
        const off = k * srcHiddenDim;
        const step = Math.max(1, Math.floor(srcHiddenDim / 64));
        for (let h = 0; h < srcHiddenDim; h += step) {
          gNorm += srcGate[off + h] * srcGate[off + h];
          uNorm += srcUp[off + h] * srcUp[off + h];
        }
        scored.push({ k, imp: Math.sqrt(gNorm * uNorm) });
      }
      scored.sort((a, b) => b.imp - a.imp);
      for (let i = 0; i < targetFfnDim; i++) neuronOrder.push(scored[i].k);
    } else {
      // Shape adaptation by zero-pad only (matching adaptOrSpliceExpertBytes):
      // rows k >= srcFfnRows stay zero instead of wrapping modulo srcFfnRows.
      for (let i = 0; i < srcFfnRows; i++) neuronOrder.push(i);
    }

    for (let k = 0; k < neuronOrder.length; k++) {
      const sk = neuronOrder[k];
      const srcOff = sk * srcHiddenDim;
      const dstOff = k * targetHiddenDim;
      projectHiddenVectorOrthonormal(srcGate, srcOff, srcHiddenDim, alignedGate, dstOff, targetHiddenDim, alignmentMethod);
      projectHiddenVectorOrthonormal(srcUp, srcOff, srcHiddenDim, alignedUp, dstOff, targetHiddenDim, alignmentMethod);
      projectHiddenVectorOrthonormal(srcDownT, srcOff, srcHiddenDim, alignedDownT, dstOff, targetHiddenDim, alignmentMethod);

      // SwiGLU-preserving sign alignment: SiLU(g·x) * (u·x) * d is invariant under
      // negating (up, down) together, whereas SiLU(-z) !== -SiLU(z) so gate must
      // remain unnegated. Choose the sign from the alignedUp dot product with target.
      if (alignmentMethod === 'coupled_svd_procrustes') {
        let dot = 0;
        for (let j = 0; j < targetHiddenDim; j++) {
          dot += alignedUp[dstOff + j] * tgtUpF[dstOff + j];
        }
        if (dot < 0) {
          for (let j = 0; j < targetHiddenDim; j++) {
            alignedUp[dstOff + j] = -alignedUp[dstOff + j];
            alignedDownT[dstOff + j] = -alignedDownT[dstOff + j];
          }
        }
      }
    }
  }

  // Transpose alignedDownT [targetFfnDim x targetHiddenDim] -> [targetHiddenDim x targetFfnDim]
  const alignedDown = new Float32Array(targetHiddenDim * targetFfnDim);
  for (let k = 0; k < targetFfnDim; k++) {
    const srcOff = k * targetHiddenDim;
    for (let h = 0; h < targetHiddenDim; h++) {
      alignedDown[h * targetFfnDim + k] = alignedDownT[srcOff + h];
    }
  }

  // Step 4: RMS Frobenius Energy Matching + TIES-Trim / Per-Projection Custom Ratio Blending
  const mixMatchedMatrix = (targetF: Float32Array, donorF: Float32Array, projAlpha: number): Float32Array => {
    const n = targetF.length;
    if (projAlpha <= 1e-6) {
      return new Float32Array(targetF);
    }
    let rmsScale = 1.0;
    const step = Math.max(1, Math.floor(n / 16384));
    if (rmsEnergyMatch) {
      let tSq = 0;
      let dSq = 0;
      for (let i = 0; i < n; i += step) {
        tSq += targetF[i] * targetF[i];
        dSq += donorF[i] * donorF[i];
      }
      rmsScale = dSq > 1e-12 && tSq > 1e-12 ? Math.sqrt(tSq / dSq) : 1.0;
    }

    // Single-donor TIES adaptation (Yadav et al., NeurIPS 2023): with one task
    // vector the elect-sign step degenerates to sign(delta), so TIES reduces to
    // TRIM the donor delta to its top-k% magnitudes (exact rank, index tie-break)
    // and apply target + alpha * trimmedDelta. No ad-hoc opposite-sign damping.
    let tiesKeep: Uint8Array | null = null;
    if (alignmentMethod === 'ties_sign_consensus') {
      const trimPct = Math.max(0, Math.min(90, tiesTrimPercent));
      const nKeep = Math.floor(((100 - trimPct) / 100) * n);
      tiesKeep = new Uint8Array(n);
      if (nKeep >= n) {
        tiesKeep.fill(1);
      } else if (nKeep > 0) {
        const work = new Float64Array(n);
        for (let i = 0; i < n; i++) work[i] = Math.abs(donorF[i] * rmsScale - targetF[i]);
        const thr = selectKthSmallest(work, n - nKeep);
        let greater = 0;
        for (let i = 0; i < n; i++) {
          const m = Math.abs(donorF[i] * rmsScale - targetF[i]);
          if (m > thr) {
            tiesKeep[i] = 1;
            greater++;
          }
        }
        let quota = nKeep - greater;
        for (let i = 0; i < n && quota > 0; i++) {
          const m = Math.abs(donorF[i] * rmsScale - targetF[i]);
          if (m === thr) {
            tiesKeep[i] = 1;
            quota--;
          }
        }
      }
    }

    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const tv = targetF[i];
      const dv = donorF[i] * rmsScale;
      if (tiesKeep) {
        out[i] = tiesKeep[i] ? tv + (dv - tv) * projAlpha : tv;
      } else {
        out[i] = tv * (1 - projAlpha) + dv * projAlpha;
      }
    }
    return out;
  };

  const mixedGate = mixMatchedMatrix(tgtGateF, alignedGate, gateAlpha);
  const mixedUp = mixMatchedMatrix(tgtUpF, alignedUp, upAlpha);
  const mixedDown = mixMatchedMatrix(tgtDownF, alignedDown, downAlpha);

  const nextGateBytes = encodeFloat32ToTensorBytes(mixedGate, targetGateRead.tensor.dtype, scaleSearchOptions);
  const nextUpBytes = encodeFloat32ToTensorBytes(mixedUp, targetUpRead.tensor.dtype, scaleSearchOptions);
  const nextDownBytes = encodeFloat32ToTensorBytes(mixedDown, targetDownRead.tensor.dtype, scaleSearchOptions);

  let affectedCount = 0;
  let maxAbsDelta = 0;
  const checkDelta = (before: Float32Array, after: Float32Array) => {
    const step = Math.max(1, Math.floor(before.length / 16384));
    let localChanged = 0;
    for (let i = 0; i < before.length; i += step) {
      const d = Math.abs(after[i] - before[i]);
      if (d > 1e-7) {
        localChanged++;
        if (d > maxAbsDelta) maxAbsDelta = d;
      }
    }
    affectedCount += localChanged * step;
  };
  checkDelta(tgtGateF, mixedGate);
  checkDelta(tgtUpF, mixedUp);
  checkDelta(tgtDownF, mixedDown);

  // Step 5: Optional activation-calibrated router row projection & ridge calibration.
  // Fails closed and leaves router untouched whenever authentic activations are omitted,
  // non-finite, or dimension-mismatched.
  const targetRouterTensor = targetLayer.routerTensor;
  let routerOrientation: 'row-expert' | 'transposed-expert' | 'unavailable' = 'unavailable';
  if (targetRouterTensor && targetRouterTensor.logicalShape.length === 2) {
    const [d0, d1] = targetRouterTensor.logicalShape;
    if (d0 === targetLayer.expertCount && d1 === targetHiddenDim) {
      routerOrientation = 'row-expert';
    } else if (d1 === targetLayer.expertCount && d0 === targetHiddenDim && d0 !== d1) {
      routerOrientation = 'transposed-expert';
    }
  }

  let targetSlotRawBytes: Uint8Array | null = null;
  let targetRouterRows: Float32Array[] | null = null;
  if (routerOrientation !== 'unavailable' && targetRouterTensor) {
    if (!routerCalibrationInput) {
      const slotRead = await readExpertProjectionBytes(
        targetLayer,
        'router',
        targetExpertIndex,
        expertSliceOverlays,
        layerBinaryOverrides,
        rawOverlays,
      );
      if (slotRead && slotRead.elementCount === targetHiddenDim) {
        targetSlotRawBytes = slotRead.rawBytes;
      }
    } else {
      // Single contiguous read of the full router tensor, applying active overlays in memory
      // and slicing all E rows for both [E, H] and transposed [H, E] layouts.
      const E = targetLayer.expertCount;
      let needsFullRead = false;
      for (let e = 0; e < E; e++) {
        if (!expertSliceOverlays?.has(makeExpertSliceKey(targetRouterTensor.name, e))) {
          needsFullRead = true;
          break;
        }
      }

      let fullRouterBytes: Uint8Array | null = null;
      if (needsFullRead) {
        fullRouterBytes = await readFullTensorBytes(targetRouterTensor, layerBinaryOverrides, rawOverlays);
      }

      const spec = getDtypeSpecForName(targetRouterTensor.dtype);
      const elemBytes = Math.max(1, spec.bytesPerBlock);
      const isTransposedDirect = routerOrientation === 'transposed-expert' && spec.blockElements === 1;
      const H = targetRouterTensor.logicalShape[0];

      const rows: Float32Array[] = [];
      let allRowsOk = true;
      for (let e = 0; e < E; e++) {
        let rowBytes: Uint8Array | null = null;
        let rowElems = targetHiddenDim;

        const sparseOver = expertSliceOverlays?.get(makeExpertSliceKey(targetRouterTensor.name, e));
        if (sparseOver) {
          rowBytes = new Uint8Array(sparseOver);
        } else if (fullRouterBytes) {
          if (isTransposedDirect) {
            rowBytes = gatherTransposedRouterColumn(fullRouterBytes, H, E, elemBytes, e);
            rowElems = H;
          } else {
            const range = getExpertSliceByteRange(targetRouterTensor, e, E);
            rowElems = range.elementCount;
            if (range.relativeByteOffset + range.byteLength <= fullRouterBytes.byteLength) {
              rowBytes = fullRouterBytes.slice(range.relativeByteOffset, range.relativeByteOffset + range.byteLength);
            }
          }
        }

        if (!rowBytes || rowElems !== targetHiddenDim) {
          allRowsOk = false;
          if (e === targetExpertIndex && rowBytes && rowElems === targetHiddenDim) {
            targetSlotRawBytes = rowBytes;
          }
          break;
        }
        if (e === targetExpertIndex) {
          targetSlotRawBytes = rowBytes;
        }
        rows.push(decodeTensorBytesToFloat32(rowBytes, targetRouterTensor.dtype, rowElems));
      }

      if (allRowsOk && targetSlotRawBytes) {
        targetRouterRows = rows;
      }
    }
  }

  const routerCalResult = await calibrateTransplantedRouterRow({
    layerIndex: targetLayer.layerIndex,
    targetExpertIndex,
    expertCount: targetLayer.expertCount,
    targetTopK: targetLayer.expertsUsed,
    targetHiddenDim,
    srcHiddenDim,
    donorIsDenseFFN: donorLayer.isDenseFFN,
    routerTensorName: targetRouterTensor?.name ?? null,
    routerDtype: targetRouterTensor?.dtype ?? null,
    routerOrientation,
    targetRouterRows,
    targetSlotRawBytes,
    donorRouterRow,
    sourceSHA256: targetSourceSHA256 ?? null,
    calibration: routerCalibrationInput,
    scaleSearchOptions,
  });

  if (routerCalResult.beforeFloats && routerCalResult.afterFloats) {
    checkDelta(routerCalResult.beforeFloats, routerCalResult.afterFloats);
  }

  // Full-payload provenance digests (previously only the first 64 KiB of each
  // projection was hashed, so tail corruption went undetected in transfer records).
  const [gHash, uHash, dHash, computedRouterHash] = await Promise.all([
    sha256Hex(nextGateBytes),
    sha256Hex(nextUpBytes),
    sha256Hex(nextDownBytes),
    routerCalResult.nextRouterBytes && !routerCalResult.receipt.afterRowSha256
      ? sha256Hex(routerCalResult.nextRouterBytes)
      : Promise.resolve(undefined),
  ]);
  const nextProjectionBytes: Partial<Record<MoEProjectionKey, Uint8Array>> = {
    gate: nextGateBytes,
    up: nextUpBytes,
    down: nextDownBytes,
  };
  const targetBeforeBytes: Partial<Record<MoEProjectionKey, Uint8Array>> = {
    gate: targetGateRead.rawBytes,
    up: targetUpRead.rawBytes,
    down: targetDownRead.rawBytes,
  };
  if (targetSlotRawBytes) {
    targetBeforeBytes.router = targetSlotRawBytes;
  }
  let totalBytes = nextGateBytes.byteLength + nextUpBytes.byteLength + nextDownBytes.byteLength;
  let combinedPayload = `${gHash}:${uHash}:${dHash}`;
  if (routerCalResult.nextRouterBytes) {
    nextProjectionBytes.router = routerCalResult.nextRouterBytes;
    totalBytes += routerCalResult.nextRouterBytes.byteLength;
    const rHash = routerCalResult.receipt.afterRowSha256 ?? computedRouterHash!;
    combinedPayload += `:${rHash}`;
  }
  const combinedSha256 = await sha256Hex(new TextEncoder().encode(combinedPayload));

  const bridgeLabel = `${donorSummary.arch} [${donorLayer.ffnDim}×${srcHiddenDim}] → ${targetLayer.dtype} [${targetFfnDim}×${targetHiddenDim}] (${alignmentMethod})`;

  const alignmentReceipt: CrossArchAlignmentReceipt = {
    method: alignmentMethod,
    basisCorrespondence: calibratedReceiptMeta
      ? calibrationVerified
        ? 'verified_calibrated_procrustes_hungarian'
        : 'unverified_degenerate_calibration'
      : 'uncalibrated_legacy',
    ...(calibratedReceiptMeta ?? {}),
    tensorSha256: {
      gate: gHash,
      up: uHash,
      down: dHash,
      combined: combinedSha256,
    },
    targetShapes: {
      gate: [targetFfnDim, targetHiddenDim],
      up: [targetFfnDim, targetHiddenDim],
      down: [targetHiddenDim, targetFfnDim],
    },
    targetDtype: targetGateRead.tensor.dtype,
  };

  return {
    nextProjectionBytes,
    targetBeforeBytes,
    affectedCount,
    maxAbsDelta,
    totalBytes,
    combinedSha256,
    bridgeLabel,
    alignmentReceipt,
    routerCalibration: routerCalResult.receipt,
  };
}

export interface StageCrossArchOverlaysResult {
  committed: boolean;
  nextSlices: Map<string, Uint8Array>;
  beforeSlices: Map<string, Uint8Array | undefined>;
  afterSlices: Map<string, Uint8Array | undefined>;
  projections: MoEProjectionKey[];
  primaryTensorName: string;
  toastType: 'success' | 'error';
  toastMessage?: string;
}

/**
 * Atomically stage cross-architecture transplant projection bytes into `expertSliceOverlays`.
 * When `calibrationRequested` is true and router calibration failed closed or was rejected,
 * leaves gate/up/down/router overlays completely untouched and signals an `'error'` toast.
 */
export function stageCrossArchTransplantOverlays(params: {
  targetLayer: MoELayerRecord;
  targetExpertIndex: number;
  calibrationRequested: boolean;
  result: {
    nextProjectionBytes: Partial<Record<MoEProjectionKey, Uint8Array>>;
    routerCalibration: CrossArchRouterCalibrationReceipt;
  };
  expertSliceOverlays: Map<string, Uint8Array>;
}): StageCrossArchOverlaysResult {
  const { targetLayer, targetExpertIndex, calibrationRequested, result, expertSliceOverlays } = params;
  const defaultPrimaryTensorName = `blk.${targetLayer.layerIndex}.ffn_gate_exps.weight`;

  if (
    calibrationRequested &&
    (result.routerCalibration.status === 'failed_closed' ||
      result.routerCalibration.status === 'rejected' ||
      !result.routerCalibration.routerUpdated ||
      !result.nextProjectionBytes.router)
  ) {
    return {
      committed: false,
      nextSlices: expertSliceOverlays,
      beforeSlices: new Map(),
      afterSlices: new Map(),
      projections: [],
      primaryTensorName: defaultPrimaryTensorName,
      toastType: 'error',
      toastMessage: `Router calibration ${result.routerCalibration.status} — transplant aborted atomically: ${result.routerCalibration.reason}`,
    };
  }

  const beforeSlices = new Map<string, Uint8Array | undefined>();
  const afterSlices = new Map<string, Uint8Array | undefined>();
  const nextSlices = new Map(expertSliceOverlays);
  const projections: MoEProjectionKey[] = result.nextProjectionBytes.router
    ? ['gate', 'up', 'down', 'router']
    : ['gate', 'up', 'down'];
  let primaryTensorName = defaultPrimaryTensorName;

  for (const proj of projections) {
    const bytes = result.nextProjectionBytes[proj];
    const res = resolveMoEProjectionTensor(targetLayer, proj, targetExpertIndex);
    if (!bytes || !res) continue;
    if (proj !== 'router') {
      primaryTensorName = res.tensor.name;
    }
    const sliceKey = makeExpertSliceKey(res.tensor.name, targetExpertIndex);
    beforeSlices.set(sliceKey, expertSliceOverlays.get(sliceKey));
    afterSlices.set(sliceKey, bytes);
    nextSlices.set(sliceKey, bytes);
  }

  return {
    committed: true,
    nextSlices,
    beforeSlices,
    afterSlices,
    projections,
    primaryTensorName,
    toastType: 'success',
  };
}

export interface ExecuteMoeStrategyProgress {
  completed: number;
  total: number;
  targetLayerIndex: number;
  targetExpertIndex: number;
}

export interface ExecuteMoeStrategyOptions {
  concurrency?: number;
  signal?: AbortSignal;
  onProgress?: (progress: ExecuteMoeStrategyProgress) => void;
}

export interface ExecuteCompiledStrategyResult {
  beforeSlices: Map<string, Uint8Array | undefined>;
  afterSlices: Map<string, Uint8Array | undefined>;
  beforeMod: Map<string, MoEExpertStatus | undefined>;
  afterMod: Map<string, MoEExpertStatus | undefined>;
  nextSlices: Map<string, Uint8Array>;
  nextMod: Map<string, MoEExpertStatus>;
  nextDiffs: Map<string, MoEExpertBinaryDiff>;
  newTransfers: MoETransferProvenance[];
  totalBytes: number;
  totalAffected: number;
  maxDelta: number;
  primaryTensorName: string;
  layersTouched: number[];
}

export async function executeCompiledStrategyOperations(params: {
  plan: CompiledExpertStrategyPlan;
  moeArchitecture: MoEArchitectureInfo;
  getOrLoadDonorModel: (donorDemoId: StrategyDonorId) => Promise<UnifiedModel>;
  expertSliceOverlays: Map<string, Uint8Array>;
  modifiedExperts: Map<string, MoEExpertStatus>;
  expertBinaryDiffs: Map<string, MoEExpertBinaryDiff>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
  seqRefCurrent?: number;
  options?: ExecuteMoeStrategyOptions;
}): Promise<ExecuteCompiledStrategyResult> {
  const {
    plan,
    moeArchitecture,
    getOrLoadDonorModel,
    expertSliceOverlays,
    modifiedExperts,
    expertBinaryDiffs,
    layerBinaryOverrides,
    rawOverlays,
    seqRefCurrent = 0,
    options,
  } = params;

  const signal = options?.signal;
  const checkAbort = () => {
    if (signal?.aborted) {
      const err = new Error('Strategy execution aborted.');
      err.name = 'AbortError';
      throw err;
    }
  };
  checkAbort();

  const projections: MoEProjectionKey[] = ['gate', 'up', 'down'];
  const allProjs: MoEProjectionKey[] = ['gate', 'up', 'down', 'router'];
  const layerByIndex = new Map(moeArchitecture.layers.map((l) => [l.layerIndex, l]));

  type ExecItem = { op: ResolvedStrategyOperation; opIndex: number; targetLayer: MoELayerRecord; slotKey: string };
  const executableOps: ExecItem[] = [];
  const slotGroups = new Map<string, ExecItem[]>();
  for (const op of plan.operations) {
    const targetLayer = layerByIndex.get(op.targetLayerIndex);
    if (!targetLayer) continue;
    const slotKey = makeExpertIdKey(op.targetLayerIndex, op.targetExpertIndex);
    const entry: ExecItem = { op, opIndex: executableOps.length, targetLayer, slotKey };
    executableOps.push(entry);
    const g = slotGroups.get(slotKey);
    if (g) g.push(entry);
    else slotGroups.set(slotKey, [entry]);
  }

  const beforeSlices = new Map<string, Uint8Array | undefined>();
  const afterSlices = new Map<string, Uint8Array | undefined>();
  const beforeMod = new Map<string, MoEExpertStatus | undefined>();
  const afterMod = new Map<string, MoEExpertStatus | undefined>();
  const nextSlices = new Map(expertSliceOverlays);
  const nextMod = new Map(modifiedExperts);
  const nextDiffs = new Map(expertBinaryDiffs);
  const donorCache = new Map<StrategyDonorId, Promise<UnifiedModel>>();
  const loadDonor = (id: StrategyDonorId) => {
    let p = donorCache.get(id);
    if (!p) donorCache.set(id, (p = getOrLoadDonorModel(id)));
    return p;
  };

  const orderedTransfers: (MoETransferProvenance | undefined)[] = new Array(executableOps.length);
  const orderedPrimaryNames: (string | undefined)[] = new Array(executableOps.length);
  const touchedLayerSet = new Set<number>();
  let totalBytes = 0;
  let totalAffected = 0;
  let maxDelta = 0;
  let completed = 0;

  const hasOverlay = (layer: MoELayerRecord, proj: MoEProjectionKey, idx: number) => {
    const n = resolveMoEProjectionTensor(layer, proj, idx)?.tensor.name;
    return Boolean(n && (nextSlices.has(makeExpertSliceKey(n, idx)) || layerBinaryOverrides?.has(n) || rawOverlays?.has(n)));
  };

  await runWithConcurrency(Array.from(slotGroups.values()), Math.max(1, Math.min(8, Math.floor(options?.concurrency ?? 6))), async (group) => {
    for (const { op, opIndex, targetLayer, slotKey } of group) {
      checkAbort();
      const donorModel = await loadDonor(op.donorDemoId);
      checkAbort();

      const hadPrior: Partial<Record<MoEProjectionKey, boolean>> = {};
      for (const p of allProjs) hadPrior[p] = hasOverlay(targetLayer, p, op.targetExpertIndex);

      const result = await transplantCrossArchExpert({
        donorModel,
        donorLayerIndex: op.donorLayerIndex,
        donorSlotIndex: op.donorSlotIndex,
        targetLayer,
        targetExpertIndex: op.targetExpertIndex,
        alignmentMethod: op.alignmentMethod,
        blendAlpha: op.effectiveAlpha,
        projectionAlphas: { gate: op.gateRatio, up: op.upRatio, down: op.downRatio },
        rmsEnergyMatch: op.rmsEnergyMatch,
        tiesTrimPercent: op.tiesTrimPercent,
        expertSliceOverlays: nextSlices,
        layerBinaryOverrides,
        rawOverlays,
      });
      checkAbort();

      for (const proj of result.nextProjectionBytes.router ? allProjs : projections) {
        const bytes = result.nextProjectionBytes[proj];
        const res = resolveMoEProjectionTensor(targetLayer, proj, op.targetExpertIndex);
        if (!bytes || !res) continue;
        if (proj !== 'router') orderedPrimaryNames[opIndex] = res.tensor.name;
        const sliceKey = makeExpertSliceKey(res.tensor.name, op.targetExpertIndex);
        if (!beforeSlices.has(sliceKey)) beforeSlices.set(sliceKey, expertSliceOverlays.get(sliceKey));
        afterSlices.set(sliceKey, bytes);
        nextSlices.set(sliceKey, bytes);
      }
      if (!beforeMod.has(slotKey)) beforeMod.set(slotKey, modifiedExperts.get(slotKey));
      afterMod.set(slotKey, 'cross_arch_mixed');
      nextMod.set(slotKey, 'cross_arch_mixed');

      const basePre: NonNullable<ComputeExpertBinaryDiffPreRead['base']> = {};
      for (const proj of allProjs) {
        if (!hadPrior[proj] && result.targetBeforeBytes?.[proj]) basePre[proj] = result.targetBeforeBytes[proj];
      }
      const diff = await computeExpertBinaryDiff(
        targetLayer,
        op.targetExpertIndex,
        'cross_arch_mixed',
        nextSlices,
        layerBinaryOverrides,
        rawOverlays,
        { base: basePre, current: result.nextProjectionBytes },
      );
      checkAbort();
      nextDiffs.set(slotKey, diff);

      orderedTransfers[opIndex] = {
        id: `tr_strat_${Date.now()}_${seqRefCurrent}_${op.targetLayerIndex}_${op.targetExpertIndex}`,
        kind: 'cross_arch_mix',
        sourceModelFileName: donorModel.fileName,
        sourceArch: donorModel.arch,
        sourceLayerIndex: op.donorLayerIndex,
        sourceSlotIndex: op.donorSlotIndex,
        targetLayerIndex: op.targetLayerIndex,
        targetExpertIndex: op.targetExpertIndex,
        alignmentMethod: op.alignmentMethod,
        blendAlpha: op.effectiveAlpha,
        projections,
        byteLength: result.totalBytes,
        sha256: result.combinedSha256,
        validated: true,
        recordedAt: Date.now(),
      };
      totalBytes += result.totalBytes;
      totalAffected += result.affectedCount;
      if (result.maxAbsDelta > maxDelta) maxDelta = result.maxAbsDelta;
      touchedLayerSet.add(op.targetLayerIndex);

      options?.onProgress?.({
        completed: ++completed,
        total: executableOps.length,
        targetLayerIndex: op.targetLayerIndex,
        targetExpertIndex: op.targetExpertIndex,
      });
    }
  });
  checkAbort();

  let primaryTensorName = `blk.${plan.operations[0]?.targetLayerIndex ?? 0}.ffn_gate_exps.weight`;
  for (const name of orderedPrimaryNames) if (name) primaryTensorName = name;

  return {
    beforeSlices,
    afterSlices,
    beforeMod,
    afterMod,
    nextSlices,
    nextMod,
    nextDiffs,
    newTransfers: orderedTransfers.filter((t): t is MoETransferProvenance => Boolean(t)),
    totalBytes,
    totalAffected,
    maxDelta,
    primaryTensorName,
    layersTouched: Array.from(touchedLayerSet).sort((a, b) => a - b),
  };
}

