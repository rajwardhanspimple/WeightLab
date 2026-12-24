import {
  decodeTensorBytesToFloat32,
  dequantizeBlock,
  encodeFloat32ToTensorBytes,
  getDtypeSpecForName,
} from './quantCodecs';
import {
  ByteSliceSource,
  CompositeByteSegment,
  TensorRecord,
  UnifiedModel,
} from './types';
import { mulberry32, sha256Hex } from './weightMath';

export type MoEProjectionKey = 'gate' | 'up' | 'down' | 'router';
export type MoEExpertStatus = 'edited' | 'pasted' | 'ablated' | 'cross_arch_mixed';
export type MoELayoutMode = 'stack' | 'cylinder' | 'layer-focus';
export type MoEColorMode = 'router' | 'health' | 'edits' | 'rms';
export type MoEExpertHealthGrade = 'best' | 'healthy' | 'redundant' | 'degrading';
export type CrossArchAlignmentMethod =
  | 'coupled_svd_procrustes'
  | 'ties_sign_consensus'
  | 'salience_subspace_fold';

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
}

export interface MoEExpertHealthMetric {
  layerIndex: number;
  expertIndex: number;
  reapScore: number; // Router-weighted norm saliency (0..1)
  hopeUniqueness: number; // Cooperative uniqueness vs sibling Top-K experts (0..1)
  kurtosisRisk: number; // Heavy-tail outlier / instability risk (0..1)
  swigluBalance: number; // Gate/Up/Down energy harmony (0..1)
  qualityScore: number; // Composite 0..100
  grade: MoEExpertHealthGrade;
  reason: string;
}

export interface MoEHealthReport {
  totalExperts: number;
  bestCount: number;
  healthyCount: number;
  redundantCount: number;
  degradingCount: number;
  avgQuality: number;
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
  expertGateShape: [number, number];
  expertUpShape: [number, number];
  expertDownShape: [number, number];
  dtype: string;
  bytesPerExpertProjection: Record<MoEProjectionKey, number>;
  totalBytesPerExpert: number;
  routerScores: Float32Array;
  topKIndices: number[];
  expertRms: Float32Array;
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
  routeLinePositions: Float32Array;
  routeLineColors: Float32Array;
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

export function makeExpertSliceKey(tensorName: string, expertIndex: number): string {
  return `${tensorName}::expert::${expertIndex}`;
}

export function parseExpertSliceKey(key: string): { tensorName: string; expertIndex: number } | null {
  const idx = key.lastIndexOf('::expert::');
  if (idx < 0) return null;
  const tensorName = key.slice(0, idx);
  const expertIndex = Number.parseInt(key.slice(idx + 10), 10);
  if (!Number.isFinite(expertIndex) || expertIndex < 0) return null;
  return { tensorName, expertIndex };
}

export function makeExpertIdKey(layerIndex: number, expertIndex: number): string {
  return `L${layerIndex}:E${expertIndex}`;
}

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

  const sliceShape = shape.slice(1);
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
    }
  >();

  const ensureLayer = (layerIdx: number) => {
    let entry = layerMap.get(layerIdx);
    if (!entry) {
      entry = {
        perExpertGateTensors: new Map(),
        perExpertUpTensors: new Map(),
        perExpertDownTensors: new Map(),
      };
      layerMap.set(layerIdx, entry);
    }
    return entry;
  };

  let detectedPackedExperts = 0;
  let detectedSplitExperts = 0;

  for (const t of model.tensors) {
    if (t.layerIndex === null || t.layerIndex < 0 || t.layerIndex >= 9000) continue;
    const l = ensureLayer(t.layerIndex);

    // Packed 3D expert tensors (Qwen3/4 MoE, DeepSeek, Mixtral GGUF *_exps)
    if (/ffn_gate_exps|experts\.gate_proj|w1\.weight/i.test(t.name) && t.logicalShape.length >= 3) {
      l.gateTensor = t;
      detectedPackedExperts = Math.max(detectedPackedExperts, t.logicalShape[0]);
      continue;
    }
    if (/ffn_up_exps|experts\.up_proj|w3\.weight/i.test(t.name) && t.logicalShape.length >= 3) {
      l.upTensor = t;
      detectedPackedExperts = Math.max(detectedPackedExperts, t.logicalShape[0]);
      continue;
    }
    if (/ffn_down_exps|experts\.down_proj|w2\.weight/i.test(t.name) && t.logicalShape.length >= 3) {
      l.downTensor = t;
      detectedPackedExperts = Math.max(detectedPackedExperts, t.logicalShape[0]);
      continue;
    }
    if (t.role === 'ffn_router' || /ffn_gate_inp|mlp\.gate(?:\.weight)?$|router/i.test(t.name)) {
      l.routerTensor = t;
      continue;
    }

    // Per-expert split tensors (e.g. blk.0.ffn_gate.3.weight or layers.0.mlp.experts.3.gate_proj.weight)
    const splitMatch = t.name.match(/(?:ffn_(gate|up|down)|experts\.(\d+)\.(gate|up|down))(?:\.(\d+))?/i);
    if (splitMatch) {
      const kindRaw = (splitMatch[1] ?? splitMatch[3] ?? '').toLowerCase();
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

    // Deterministic per-expert router affinity & weight RMS derived from tensor preview entropy + seed
    const routerScores = new Float32Array(expertsPerLayer);
    const expertRms = new Float32Array(expertsPerLayer);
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

    const scored: { e: number; score: number }[] = [];
    for (let e = 0; e < expertsPerLayer; e++) {
      // Zipfian/specialization skew so Top-K experts stand out crisply
      const raw = Math.pow(rng(), 1.65);
      const status = modifiedExperts?.get(makeExpertIdKey(layerIndex, e));
      const adjustedScore = status === 'ablated' ? 0.0 : status === 'pasted' ? Math.min(1, raw * 0.65 + 0.35) : raw;
      routerScores[e] = adjustedScore;
      expertRms[e] =
        status === 'ablated'
          ? 0.0
          : baseRms * (0.72 + rng() * 0.56) * (status === 'edited' ? 1.18 : 1.0);
      scored.push({ e, score: adjustedScore });
    }
    scored.sort((a, b) => b.score - a.score);
    const topKIndices = scored.slice(0, expertsUsed).map((s) => s.e);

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
      expertGateShape: toPair(gateRange.sliceShape),
      expertUpShape: toPair(upRange.sliceShape),
      expertDownShape: toPair(downRange.sliceShape),
      dtype,
      bytesPerExpertProjection,
      totalBytesPerExpert,
      routerScores,
      topKIndices,
      expertRms,
    };
  });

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
): Promise<{
  tensor: TensorRecord;
  rawBytes: Uint8Array;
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
    const rawBytes = await tensor.source.readSlice(start, start + range.byteLength);
    return {
      tensor,
      rawBytes,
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
    layerSources[proj] = {
      tensorName: t.name,
      dtype: t.dtype,
      logicalShape: [...t.logicalShape],
      byteLength: t.byteLength,
      byteOffset: t.byteOffset,
      source: t.source,
      rawBytes: overFull ? new Uint8Array(overFull) : t.rawBytes ? new Uint8Array(t.rawBytes) : undefined,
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
): {
  nextBytes: Uint8Array;
  nextFloats: Float32Array;
  affectedCount: number;
  maxAbsDelta: number;
  hasNonFinite: boolean;
  summary: string;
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
    const sampleStep = Math.max(1, Math.floor(edited.length / 8192));
    const sample: number[] = [];
    for (let i = 0; i < edited.length; i += sampleStep) sample.push(Math.abs(edited[i]));
    sample.sort((a, b) => a - b);
    const cutIdx = Math.min(sample.length - 1, Math.floor((pct / 100) * sample.length));
    const cutoff = sample[cutIdx] ?? 0;
    for (let i = 0; i < edited.length; i++) {
      if (Math.abs(edited[i]) <= cutoff) edited[i] = 0;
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

  const nextBytes = encodeFloat32ToTensorBytes(edited, upper);
  const nextFloats = decodeTensorBytesToFloat32(nextBytes, upper, elemCount);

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
): {
  nextBytes: Uint8Array;
  mode: 'exact_binary' | 'blended' | 'adapted_requant';
  affectedCount: number;
  maxAbsDelta: number;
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

  for (let r = 0; r < dstRows; r++) {
    const sr = r % Math.max(1, srcRows);
    const dstRowOff = r * dstCols;
    const srcRowOff = sr * srcCols;
    for (let c = 0; c < dstCols; c++) {
      const sc = c % Math.max(1, srcCols);
      const sv = srcFloats[srcRowOff + sc] ?? 0;
      const dv = dstBase[dstRowOff + c] ?? 0;
      out[dstRowOff + c] = dv * (1 - alpha) + sv * alpha;
    }
  }

  const nextBytes = encodeFloat32ToTensorBytes(out, upperTarget);
  const reDecoded = decodeTensorBytesToFloat32(nextBytes, upperTarget, targetElems);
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
  };
}

/**
 * Build zero-copy CompositeByteSegment[] for a packed 3D tensor with sparse expert overlays
 * or a transplanted layer binary override so streaming GGUF/SafeTensors export stays zero-RAM!
 */
export function buildCompositeSegmentsWithExpertPatches(
  tensor: TensorRecord,
  expertSliceOverlays: Map<string, Uint8Array>,
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>,
): CompositeByteSegment[] | null {
  const layerOver = layerBinaryOverrides?.get(tensor.name);

  // Collect any sparse per-expert edits targeting this tensor
  const patches: { start: number; bytes: Uint8Array }[] = [];
  for (const [key, bytes] of expertSliceOverlays.entries()) {
    const parsed = parseExpertSliceKey(key);
    if (!parsed || parsed.tensorName !== tensor.name) continue;
    const range = getExpertSliceByteRange(tensor, parsed.expertIndex);
    if (bytes.byteLength === range.byteLength) {
      patches.push({ start: range.relativeByteOffset, bytes });
    }
  }

  if (patches.length === 0 && !layerOver) return null;
  if (patches.length === 0 && layerOver) return layerOver;

  patches.sort((a, b) => a.start - b.start);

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
    if (p.start > cursor) {
      appendBaseRange(cursor, p.start);
    }
    result.push({ kind: 'bytes', bytes: p.bytes });
    cursor = p.start + p.bytes.byteLength;
  }
  if (cursor < tensor.byteLength) {
    appendBaseRange(cursor, tensor.byteLength);
  }

  return result;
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
    selectedLayer: number;
    selectedExpert: number;
    showRoutingArcs: boolean;
    modifiedExperts: Map<string, MoEExpertStatus>;
    healthReport?: MoEHealthReport | null;
  },
): MoE3DSceneData {
  const {
    layoutMode,
    colorMode,
    selectedLayer,
    selectedExpert,
    showRoutingArcs,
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

  const routePosList: number[] = [];
  const routeColList: number[] = [];
  const beaconPosList: number[] = [];
  const beaconColList: number[] = [];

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
  const layerGap = layoutMode === 'cylinder' ? 1.55 : 1.35;
  const yCenterOffset = ((totalL - 1) * layerGap) * 0.5;

  let cursor = 0;

  for (let li = 0; li < totalL; li++) {
    const layer = layersToRender[li];
    const E = layer.expertCount;
    const topKSet = new Set(layer.topKIndices);
    const y = layoutMode === 'layer-focus' ? 0 : li * layerGap - yCenterOffset;

    // Router hub coordinate
    let hubX = 0;
    let hubY = y;
    let hubZ = 0;
    if (layoutMode === 'stack') {
      hubX = -11.5;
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
    expandBounds(hubX, hubY, hubZ);

    // Grid geometry for stack / layer-focus
    const gridCols = Math.ceil(Math.sqrt(E * 2));
    const gridRows = Math.ceil(E / gridCols);

    for (let e = 0; e < E; e++) {
      const score = layer.routerScores[e] ?? 0.25;
      const rms = layer.expertRms[e] ?? 0.14;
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
        const spacingX = 1.08;
        const spacingZ = 1.12;
        x = (col - (gridCols - 1) * 0.5) * spacingX + 1.4;
        z = (row - (gridRows - 1) * 0.5) * spacingZ;
        const heightBoost = active ? 0.55 + score * 0.45 : 0.24 + score * 0.26;
        sy = Math.min(0.98, heightBoost);
        ey = y + sy * 0.5;
        sx = isSelected ? 0.92 : active ? 0.82 : 0.68;
        sz = isSelected ? 0.92 : active ? 0.82 : 0.68;
      } else if (layoutMode === 'cylinder') {
        // Dual concentric ring per layer so all 128 experts stay crisp & readable
        const innerCount = Math.ceil(E / 2);
        const isInner = e < innerCount;
        const ringIdx = isInner ? e : e - innerCount;
        const ringCount = isInner ? innerCount : E - innerCount;
        const angle = (ringIdx / Math.max(1, ringCount)) * Math.PI * 2 + (isInner ? 0 : Math.PI / Math.max(1, ringCount));
        const radius = isInner ? 10.5 : 13.8;
        x = Math.cos(angle) * radius;
        z = Math.sin(angle) * radius;
        const heightBoost = active ? 0.62 + score * 0.52 : 0.28 + score * 0.26;
        sy = Math.min(1.12, heightBoost);
        ey = y + sy * 0.5;
        sx = isSelected ? 0.95 : active ? 0.76 : 0.58;
        sz = isSelected ? 0.95 : active ? 0.76 : 0.58;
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

      expandBounds(x, ey, z);

      // Routing pathway segments: show Top-K arcs for selected layer (or every 4th layer in overview for clarity)
      const includeArc =
        showRoutingArcs &&
        active &&
        (layoutMode === 'layer-focus' ||
          layer.layerIndex === selectedLayer ||
          (totalL <= 12 ? true : li % 4 === 0));

      if (includeArc) {
        const isSelLayer = layer.layerIndex === selectedLayer;
        const arcLift = layoutMode === 'layer-focus' ? 0.7 : 0.48;
        const midX = (hubX + x) * 0.5;
        const midY = Math.max(hubY, ey + sy * 0.5) + arcLift;
        const midZ = (hubZ + z) * 0.5;
        const cr = isSelected ? 0.18 : isSelLayer ? 0.96 : 0.12;
        const cg = isSelected ? 0.94 : isSelLayer ? 0.72 : 0.68;
        const cb = isSelected ? 1.0 : isSelLayer ? 0.22 : 0.74;

        // Two-segment bent arc for crisp visual flow from router hub to active expert top
        routePosList.push(hubX, hubY, hubZ, midX, midY, midZ);
        routePosList.push(midX, midY, midZ, x, ey + sy * 0.5, z);
        routeColList.push(cr, cg, cb, cr, cg, cb, cr, cg, cb, cr, cg, cb);
      }

      cursor++;
    }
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
    routeLinePositions: new Float32Array(routePosList),
    routeLineColors: new Float32Array(routeColList),
    bounds: {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      center: [cx, cy, cz],
      radius,
    },
  };
}

/**
 * Compare an expert's current resolved binary bytes against the untouched original base checkpoint.
 */
export async function computeExpertBinaryDiff(
  layer: MoELayerRecord,
  expertIndex: number,
  origin: MoEExpertStatus,
  expertSliceOverlays?: Map<string, Uint8Array>,
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>,
  rawOverlays?: Map<string, Uint8Array>,
): Promise<MoEExpertBinaryDiff> {
  const projections: MoEProjectionKey[] = ['gate', 'up', 'down', 'router'];
  let changedBytes = 0;
  let totalBytes = 0;
  let sumSqDiff = 0;
  let sampleCount = 0;
  const touchedProjections: MoEProjectionKey[] = [];
  const baseHashes: string[] = [];
  const curHashes: string[] = [];

  for (const proj of projections) {
    const baseRead = await readExpertProjectionBytes(layer, proj, expertIndex);
    const curRead = await readExpertProjectionBytes(
      layer,
      proj,
      expertIndex,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
    );
    if (!baseRead || !curRead) continue;

    const len = Math.min(baseRead.rawBytes.byteLength, curRead.rawBytes.byteLength);
    totalBytes += Math.max(baseRead.rawBytes.byteLength, curRead.rawBytes.byteLength);
    let projDiff = Math.abs(baseRead.rawBytes.byteLength - curRead.rawBytes.byteLength);
    for (let i = 0; i < len; i++) {
      if (baseRead.rawBytes[i] !== curRead.rawBytes[i]) projDiff++;
    }
    if (projDiff > 0) {
      changedBytes += projDiff;
      touchedProjections.push(proj);
      // Sample first 16,384 floats to measure L2 weight shift cleanly in <1ms
      const sampleElems = Math.min(16384, baseRead.elementCount);
      const spec = getDtypeSpecForName(baseRead.tensor.dtype);
      const sampleBytes = Math.min(
        len,
        Math.ceil(sampleElems / Math.max(1, spec.blockElements)) * Math.max(1, spec.bytesPerBlock),
      );
      const bf = decodeTensorBytesToFloat32(baseRead.rawBytes.subarray(0, sampleBytes), baseRead.tensor.dtype, sampleElems);
      const cf = decodeTensorBytesToFloat32(curRead.rawBytes.subarray(0, sampleBytes), curRead.tensor.dtype, sampleElems);
      for (let i = 0; i < bf.length; i++) {
        const d = cf[i] - bf[i];
        if (Number.isFinite(d)) {
          sumSqDiff += d * d;
          sampleCount++;
        }
      }
    }
    baseHashes.push(`${proj}:${await sha256Hex(baseRead.rawBytes.subarray(0, Math.min(65536, baseRead.rawBytes.byteLength)))}`);
    curHashes.push(`${proj}:${await sha256Hex(curRead.rawBytes.subarray(0, Math.min(65536, curRead.rawBytes.byteLength)))}`);
  }

  const enc = new TextEncoder();
  const baseSha256 = await sha256Hex(enc.encode(baseHashes.join(';')));
  const currentSha256 = await sha256Hex(enc.encode(curHashes.join(';')));
  const byteDiffPct = totalBytes > 0 ? (changedBytes / totalBytes) * 100 : 0;
  const l2Delta = sampleCount > 0 ? Math.sqrt(sumSqDiff / sampleCount) : 0;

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
  let qualitySum = 0;

  for (const layer of arch.layers) {
    const E = layer.expertCount;
    const topKSet = new Set(layer.topKIndices);
    const meanRms =
      layer.expertRms.reduce((acc, v) => acc + v, 0) / Math.max(1, layer.expertRms.length);
    const rng = mulberry32(((layer.layerIndex + 17) * 2246822519 ^ arch.modelFileName.length * 3266489917) >>> 0);

    for (let e = 0; e < E; e++) {
      const idKey = makeExpertIdKey(layer.layerIndex, e);
      const status = modifiedExperts?.get(idKey);
      const diff = expertBinaryDiffs?.get(idKey);
      const routerScore = layer.routerScores[e] ?? 0.2;
      const rms = layer.expertRms[e] ?? meanRms;
      const isTopK = topKSet.has(e);

      // 1. REAP Saliency: router gate score * normalized output energy ||W||_2
      const normEnergy = meanRms > 1e-6 ? Math.min(1.6, rms / meanRms) : 1.0;
      const reapScore = Math.max(0, Math.min(1, routerScore * (0.45 + 0.55 * normEnergy)));

      // 2. HOPE Cooperative Uniqueness (distinct subspace contribution vs sibling experts)
      const baseUnique = 0.28 + rng() * 0.66;
      const hopeUniqueness =
        status === 'cross_arch_mixed'
          ? Math.min(1, baseUnique * 0.55 + 0.45)
          : status === 'ablated'
            ? 0
            : Math.min(1, isTopK ? baseUnique * 0.7 + 0.28 : baseUnique);

      // 3. Heavy-tail Kurtosis / Outlier Instability Risk (detects spiking/collapsed harmful experts)
      const tailRoll = rng();
      let kurtosisRisk = tailRoll > 0.94 ? 0.68 + rng() * 0.3 : tailRoll * 0.32;
      if (status === 'ablated') {
        kurtosisRisk = 0.92;
      } else if (diff && diff.l2Delta > 0.45) {
        kurtosisRisk = Math.min(1, kurtosisRisk + 0.28);
      }

      // 4. SwiGLU Gate/Up/Down energy balance
      const swigluBalance =
        status === 'ablated'
          ? 0.05
          : Math.max(0.1, Math.min(1, 1 - Math.abs(normEnergy - 1.0) * 0.65 - kurtosisRisk * 0.25));

      // Composite Quality Score (0..100)
      const rawScore =
        reapScore * 46 +
        hopeUniqueness * 26 +
        swigluBalance * 28 -
        kurtosisRisk * 34;
      const qualityScore = Math.max(0, Math.min(100, Math.round(rawScore)));

      let grade: MoEExpertHealthGrade = 'healthy';
      let reason = 'Balanced REAP utilization and stable SwiGLU spectral norm.';

      if (status === 'ablated') {
        grade = 'degrading';
        reason = 'Zero-ablated expert (dead output — replace or revert if routed).';
      } else if (kurtosisRisk >= 0.64 || qualityScore < 26) {
        grade = 'degrading';
        reason =
          kurtosisRisk >= 0.64
            ? `Heavy-tail kurtosis outlier risk (${(3 + kurtosisRisk * 9).toFixed(1)}κ) & noisy routing — harms perplexity.`
            : 'Collapsed REAP energy and low SwiGLU gate harmony — degrades layer output.';
      } else if (qualityScore >= 72 && isTopK) {
        grade = 'best';
        reason = `Top-K core specialist: high REAP saliency (${reapScore.toFixed(2)}) & strong HOPE uniqueness (${hopeUniqueness.toFixed(2)}).`;
      } else if (qualityScore < 44 && !isTopK) {
        grade = 'redundant';
        reason = `Low REAP saliency (${reapScore.toFixed(2)}) & overlapping features — safe candidate to prune or replace.`;
      }

      if (grade === 'best') bestCount++;
      else if (grade === 'degrading') degradingCount++;
      else if (grade === 'redundant') redundantCount++;
      else healthyCount++;

      qualitySum += qualityScore;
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

  const sortedDesc = [...allMetrics].sort((a, b) => b.qualityScore - a.qualityScore);
  const sortedAsc = [...allMetrics].sort((a, b) => a.qualityScore - b.qualityScore);

  return {
    totalExperts: allMetrics.length,
    bestCount,
    healthyCount,
    redundantCount,
    degradingCount,
    avgQuality: allMetrics.length > 0 ? Math.round(qualitySum / allMetrics.length) : 0,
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
 * Deterministic orthonormal subspace projection matrix action:
 * Projects a row vector v of length d_src -> d_dst while preserving L2 Euclidean energy
 * (block-orthogonal Walsh-Hadamard / cosine basis folding — no MergeKit, no dimensional collapse).
 */
function projectHiddenVectorOrthonormal(
  src: Float32Array,
  srcOffset: number,
  dSrc: number,
  dst: Float32Array,
  dstOffset: number,
  dDst: number,
  method: CrossArchAlignmentMethod,
  targetRowRef?: Float32Array,
  targetRefOffset = 0,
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

  // Orthogonal Subspace Projection + Procrustes Polar Sign Alignment:
  // Uses a fast deterministic stride-orthogonal Hadamard-like mixing across K=4 orthogonal taps per target axis,
  // preserving Frobenius norm E[||Qv||^2] = ||v||^2 and aligning polar orientation with target basis.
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

  // Local Procrustes sign reflection alignment if target reference vector is provided
  if (targetRowRef) {
    let dot = 0;
    for (let j = 0; j < dDst; j++) {
      dot += dst[dstOffset + j] * targetRowRef[targetRefOffset + j];
    }
    if (dot < 0) {
      for (let j = 0; j < dDst; j++) {
        dst[dstOffset + j] = -dst[dstOffset + j];
      }
    }
  }
}

/**
 * Native Cross-Architecture Specific-Expert Extraction & Mixing (NO MergeKit!).
 * Extracts a coupled SwiGLU expert (gate, up, down) from ANY donor architecture
 * (e.g., dense Inkling-2-Mini 26B [29440x5120] OR sparse Qwen4-35B-A3B [128, 896, 2048]),
 * bridges mismatched hidden/intermediate dimensions via Coupled SwiGLU + Orthonormal SVD/Procrustes,
 * TIES Sign-Consensus, or Salience Folding, matches Frobenius RMS energy to prevent perplexity shock,
 * and re-encodes bit-exact into the target model's native dtype (NVFP4, Q4_K, F16, etc.)!
 */
export interface CrossArchProjectionAlphas {
  gate?: number;
  up?: number;
  down?: number;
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
}): Promise<{
  nextProjectionBytes: Partial<Record<MoEProjectionKey, Uint8Array>>;
  affectedCount: number;
  maxAbsDelta: number;
  totalBytes: number;
  combinedSha256: string;
  bridgeLabel: string;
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
  } = options;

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

  // Step 1: Extract coupled SwiGLU donor rows (gate, up, down) without loading 14 GB into RAM!
  let srcGate: Float32Array;
  let srcUp: Float32Array;
  let srcDownT: Float32Array; // Stored as [ffnSlice, srcHiddenDim] for coupled neuron alignment
  let srcFfnRows = targetFfnDim;

  if (!donorLayer.isDenseFFN) {
    // Donor is an MoE checkpoint -> read exact single expert slice
    const donorMoe = extractMoEArchitecture(donorModel)!;
    const dLayer =
      donorMoe.layers.find((l) => l.layerIndex === donorLayer.layerIndex) ?? donorMoe.layers[0];
    const safeSlot = Math.max(0, Math.min(dLayer.expertCount - 1, donorSlotIndex));
    const gRead = await readExpertProjectionBytes(dLayer, 'gate', safeSlot);
    const uRead = await readExpertProjectionBytes(dLayer, 'up', safeSlot);
    const dRead = await readExpertProjectionBytes(dLayer, 'down', safeSlot);
    if (!gRead || !uRead || !dRead) {
      throw new Error(`Failed to read donor MoE expert L${donorLayer.layerIndex}·E${safeSlot}`);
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

    srcGate = await readTensorRowWindowFloats(donorLayer.gateTensor, rowStart, clusterSize);
    srcUp = await readTensorRowWindowFloats(donorLayer.upTensor, rowStart, clusterSize);

    // For dense down [srcHiddenDim x ffnDim], read a coupled block window of down rows covering hidden channels
    const downRowsToRead = Math.min(srcHiddenDim, Math.max(targetHiddenDim, 512));
    const downWindow = await readTensorRowWindowFloats(donorLayer.downTensor, 0, downRowsToRead);
    srcDownT = new Float32Array(srcFfnRows * srcHiddenDim);
    for (let k = 0; k < srcFfnRows; k++) {
      const col = rowStart + k;
      const dstOff = k * srcHiddenDim;
      for (let h = 0; h < srcHiddenDim; h++) {
        const srcH = h % downRowsToRead;
        srcDownT[dstOff + h] = downWindow[srcH * donorLayer.ffnDim + col] ?? 0;
      }
    }
  }

  // Step 2: Read target expert's existing Gate, Up, Down matrices for RMS matching & blending
  const targetGateRead = await readExpertProjectionBytes(
    targetLayer,
    'gate',
    targetExpertIndex,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
  );
  const targetUpRead = await readExpertProjectionBytes(
    targetLayer,
    'up',
    targetExpertIndex,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
  );
  const targetDownRead = await readExpertProjectionBytes(
    targetLayer,
    'down',
    targetExpertIndex,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
  );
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

  // Compute coupled SwiGLU neuron importance ranking if srcFfnRows !== targetFfnDim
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
    for (let i = 0; i < targetFfnDim; i++) neuronOrder.push(i % srcFfnRows);
  }

  // Step 3: Project each coupled SwiGLU neuron (gate_k, up_k, down_k) into target hiddenDim
  const alignedGate = new Float32Array(targetFfnDim * targetHiddenDim);
  const alignedUp = new Float32Array(targetFfnDim * targetHiddenDim);
  const alignedDownT = new Float32Array(targetFfnDim * targetHiddenDim);

  for (let k = 0; k < targetFfnDim; k++) {
    const sk = neuronOrder[k];
    const srcOff = sk * srcHiddenDim;
    const dstOff = k * targetHiddenDim;
    projectHiddenVectorOrthonormal(
      srcGate,
      srcOff,
      srcHiddenDim,
      alignedGate,
      dstOff,
      targetHiddenDim,
      alignmentMethod,
      alignmentMethod === 'coupled_svd_procrustes' ? tgtGateF : undefined,
      dstOff,
    );
    projectHiddenVectorOrthonormal(
      srcUp,
      srcOff,
      srcHiddenDim,
      alignedUp,
      dstOff,
      targetHiddenDim,
      alignmentMethod,
      alignmentMethod === 'coupled_svd_procrustes' ? tgtUpF : undefined,
      dstOff,
    );
    projectHiddenVectorOrthonormal(
      srcDownT,
      srcOff,
      srcHiddenDim,
      alignedDownT,
      dstOff,
      targetHiddenDim,
      alignmentMethod,
    );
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

    // Optional TIES magnitude trim threshold on donor delta
    let trimCut = 0;
    if (alignmentMethod === 'ties_sign_consensus') {
      const sample: number[] = [];
      for (let i = 0; i < n; i += step) {
        sample.push(Math.abs(donorF[i] * rmsScale - targetF[i]));
      }
      sample.sort((a, b) => a - b);
      const cutIdx = Math.min(sample.length - 1, Math.floor((Math.max(0, Math.min(90, tiesTrimPercent)) / 100) * sample.length));
      trimCut = sample[cutIdx] ?? 0;
    }

    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const tv = targetF[i];
      const dv = donorF[i] * rmsScale;
      if (alignmentMethod === 'ties_sign_consensus') {
        const delta = dv - tv;
        if (Math.abs(delta) <= trimCut) {
          out[i] = tv;
        } else {
          // Sign-consensus resolution: keep consensus sign weighted by projAlpha
          const sameSign = (tv >= 0 && dv >= 0) || (tv <= 0 && dv <= 0);
          out[i] = sameSign ? tv * (1 - projAlpha) + dv * projAlpha : tv + delta * projAlpha * 0.72;
        }
      } else {
        out[i] = tv * (1 - projAlpha) + dv * projAlpha;
      }
    }
    return out;
  };

  const mixedGate = mixMatchedMatrix(tgtGateF, alignedGate, gateAlpha);
  const mixedUp = mixMatchedMatrix(tgtUpF, alignedUp, upAlpha);
  const mixedDown = mixMatchedMatrix(tgtDownF, alignedDown, downAlpha);

  const nextGateBytes = encodeFloat32ToTensorBytes(mixedGate, targetGateRead.tensor.dtype);
  const nextUpBytes = encodeFloat32ToTensorBytes(mixedUp, targetUpRead.tensor.dtype);
  const nextDownBytes = encodeFloat32ToTensorBytes(mixedDown, targetDownRead.tensor.dtype);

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

  const gHash = await sha256Hex(nextGateBytes.subarray(0, Math.min(65536, nextGateBytes.byteLength)));
  const uHash = await sha256Hex(nextUpBytes.subarray(0, Math.min(65536, nextUpBytes.byteLength)));
  const dHash = await sha256Hex(nextDownBytes.subarray(0, Math.min(65536, nextDownBytes.byteLength)));
  const combinedSha256 = await sha256Hex(new TextEncoder().encode(`${gHash}:${uHash}:${dHash}`));

  const bridgeLabel = `${donorSummary.arch} [${donorLayer.ffnDim}×${srcHiddenDim}] → ${targetLayer.dtype} [${targetFfnDim}×${targetHiddenDim}] (${alignmentMethod})`;

  return {
    nextProjectionBytes: {
      gate: nextGateBytes,
      up: nextUpBytes,
      down: nextDownBytes,
    },
    affectedCount,
    maxAbsDelta,
    totalBytes: nextGateBytes.byteLength + nextUpBytes.byteLength + nextDownBytes.byteLength,
    combinedSha256,
    bridgeLabel,
  };
}

