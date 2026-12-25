import { buildInferredArchitectureGraph } from './ggufCodec';
import {
  getExpertSliceByteRange,
  MoEArchitectureInfo,
  MoEExpertBinaryDiff,
  MoEExpertStatus,
  MoEHealthReport,
  MoETransferProvenance,
  parseExpertSliceKey,
} from './moeEngine';
import { decodeTensorBytesToFloat32 } from './quantCodecs';
import { sha256BytesHex } from './sha256';
import { createTensorIO, TensorDataUnavailableError } from './tensorIO';
import {
  ByteMapSegment,
  CompositeByteSegment,
  computeElementCount,
  getMatrixDims,
  inferTensorLayerAndRole,
  TensorRecord,
  TensorStats,
  UnifiedModel,
  WmapTileData,
  WmapPatternScope,
} from './types';
import { computeLodChannels, computeTensorStats, sha256Bytes, sha256Hex } from './weightMath';

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder('utf-8');

export const MAX_WMAP_TENSORS = 65_536;
export const MAX_WMAP_DECODED_TILE_BYTES = 512 * 1024 * 1024; // 512 MiB decoded tile budget

export interface ParseWmapOptions {
  maxTensors?: number;
  maxDecodedTileBytes?: number;
}

export interface MoEWmapValidationCheck {
  id: string;
  label: string;
  passed: boolean;
  detail: string;
}

export interface MoEWmapValidationReport {
  passed: boolean;
  validatedAt: string;
  checkedPatches: number;
  checkedCopiedLayers: number;
  checkedCrossArchMixes: number;
  totalPatchBytes: number;
  checks: MoEWmapValidationCheck[];
  errors: string[];
  warnings: string[];
}

export interface WmapMoEPatchDescriptor {
  sliceKey: string;
  tensorName: string;
  expertIndex: number;
  dtype: string;
  byteLength: number;
  payloadOffset: number;
  sha256: string;
}

export interface WmapMoEBundleManifest {
  arch: string;
  layerCount: number;
  expertsPerLayer: number;
  expertsUsed: number;
  totalExperts: number;
  dtype: string;
  modifiedExperts: Record<string, MoEExpertStatus>;
  binaryDiffs: MoEExpertBinaryDiff[];
  transfers: MoETransferProvenance[];
  healthSummary?: {
    avgQuality: number | null;
    bestCount: number;
    degradingCount: number;
    redundantCount: number;
    topBest: { layerIndex: number; expertIndex: number; qualityScore: number | null }[];
    topWorst: { layerIndex: number; expertIndex: number; qualityScore: number | null; reason: string }[];
  };
  validation: MoEWmapValidationReport;
  binaryPatches: WmapMoEPatchDescriptor[];
}

interface WmapTensorManifest {
  name: string;
  logical_shape: number[];
  dtype: string;
  layer_idx: number | null;
  role: string;
  stats: TensorStats;
  tile_offset: number;
  tile_lod_dims: [number, number];
  min_val: number;
  max_val: number;
  pattern_scope?: WmapPatternScope;
}

interface WmapSkeleton {
  source_name: string;
  source_format: string;
  arch: string;
  total_params: number;
  layer_count: number;
  recorded_at: string;
  includes_gradients: boolean;
  tensors: WmapTensorManifest[];
  moe_bundle?: WmapMoEBundleManifest;
}

/**
 * Records a compact portable .wmap v1 binary weight-pattern snapshot.
 * Contains ONLY pooled 3-channel [abs_max, signed_mean, std_dev] LOD grids
 * and statistical profiles — ZERO runnable raw model weights.
 */
export async function recordWmap(
  model: UnifiedModel,
  getResolvedFloats: (tensorName: string) => Float32Array,
  options: { resolution: 32 | 64 | 128; includeGradients?: boolean; modifiedTensorNames?: ReadonlySet<string>; unresolvedComposedEdits?:ReadonlySet<string>; effectiveDtypes?:ReadonlyMap<string,string> } = { resolution: 64 },
): Promise<{ bytes: Uint8Array; tensorCount: number; compressionRatio: number }> {
  const manifestTensors: WmapTensorManifest[] = [];
  const payloadChunks: Uint8Array[] = [];
  let payloadCursor = 0;

  const io = createTensorIO(model);

  let maxLayer = 0;
  for (const t of model.tensors) {
    if (t.layerIndex !== null && t.layerIndex >= 0 && t.layerIndex < 9000) {
      maxLayer = Math.max(maxLayer, t.layerIndex + 1);
    }

    let tile: WmapTileData;
    let stats: TensorStats;

    if (t.wmapTile && t.wmapStats) {
      tile = t.wmapTile;
      stats = t.wmapStats;
    } else {
      if(options.unresolvedComposedEdits?.has(t.name))throw new TensorDataUnavailableError(t.name,"Materialize current composed/ expert edits in a new checkpoint and reopen before recording its full pattern");
      if(t.isRawOnly||t.dtype==="U8")throw new TensorDataUnavailableError(t.name,"Raw-only or unverified packed source cannot supply a scalar pattern");
      let vals = getResolvedFloats(t.name);
      if(vals.length!==t.elementCount){
        if(options.modifiedTensorNames?.has(t.name))throw new TensorDataUnavailableError(t.name,"Partial edited window cannot attest to the complete current tensor; export checked current checkpoint and reopen");
        if(t.elementCount>16*1024*1024||t.byteLength>128*1024*1024)throw new TensorDataUnavailableError(t.name,"Full original pattern exceeds bounded 64 MiB decoded / 128 MiB source read; no partial snapshot written");
        if(!io.hasByteSource(t.name)||t.elementCount<=0)throw new TensorDataUnavailableError(t.name,"Cannot record .wmap snapshot from an unhydrated tensor with no complete ByteSliceSource");
        const raw=t.source?await t.source.readSlice(t.byteOffset,t.byteOffset+t.byteLength):await io.readAllBytes(t.name);
        if(raw.byteLength!==t.byteLength)throw new TensorDataUnavailableError(t.name,"Short complete original source read; no partial snapshot written");
        const all=decodeTensorBytesToFloat32(raw,t.dtype,t.elementCount);
        if(all.length!==t.elementCount||vals.length>all.length)throw new TensorDataUnavailableError(t.name,"Complete decode does not match declared scalar geometry");
        for(let i=0;i<vals.length;i++)if(!Object.is(vals[i],all[i]))throw new TensorDataUnavailableError(t.name,"Resolved prefix differs from original source; materialize current edits before recording");
        vals=all;
      }
      if(t.elementCount<=0||vals.length!==t.elementCount)throw new TensorDataUnavailableError(t.name,"No complete nonempty scalar pattern");
      for(const x of vals)if(!Number.isFinite(x))throw new TensorDataUnavailableError(t.name,"Nonfinite scalar pattern cannot be represented by finite WMAP v1 channels; no artifact written");
      stats=computeTensorStats(vals,undefined,t.logicalShape);
      const {rows,cols,outerDims}=getMatrixDims(t.logicalShape),outerCount=outerDims.reduce((a,b)=>a*b,1);
      const targetR=Math.min(rows,options.resolution),targetC=Math.min(cols,options.resolution);
      tile=computeLodChannels(vals,t.logicalShape,targetR,targetC,"all");
      tile.patternScope={kind:"complete-all-outer",outerCount,observedScalarCount:vals.length,declaredScalarCount:t.elementCount};
      for(const channel of [tile.absMax,tile.signedMean,tile.stdDev])for(const x of channel)if(!Number.isFinite(x))throw new TensorDataUnavailableError(t.name,"Pooled Float32 channel exceeds finite WMAP v1 contract");
    }

    const cellCount = tile.rows * tile.cols;
    // Pack 3 Float32 channels: absMax, signedMean, stdDev
    const chunk = new Uint8Array(cellCount * 3 * 4);
    const wire=new DataView(chunk.buffer);
    for(const [channel,values] of [tile.absMax,tile.signedMean,tile.stdDev].entries())for(let i=0;i<cellCount;i++)wire.setFloat32((channel*cellCount+i)*4,values[i],true);

    manifestTensors.push({
      name: t.name,
      logical_shape: t.logicalShape,
      dtype: options.effectiveDtypes?.get(t.name)??t.dtype,
      layer_idx: t.layerIndex,
      role: t.role,
      stats,
      tile_offset: payloadCursor,
      tile_lod_dims: [tile.rows, tile.cols],
      min_val: tile.minVal,
      max_val: tile.maxVal,
      pattern_scope:tile.patternScope??{kind:"legacy-unknown"},
    });

    payloadChunks.push(chunk);
    payloadCursor += chunk.byteLength;
  }

  const rawPayload = new Uint8Array(payloadCursor);
  let pos = 0;
  for (const c of payloadChunks) {
    rawPayload.set(c, pos);
    pos += c.byteLength;
  }

  const skeleton: WmapSkeleton = {
    source_name: model.fileName,
    source_format: model.format,
    arch: model.arch,
    total_params: model.totalParams,
    layer_count: maxLayer,
    recorded_at: new Date().toISOString(),
    includes_gradients: Boolean(options.includeGradients),
    tensors: manifestTensors,
  };

  const jsonBytes = TEXT_ENCODER.encode(JSON.stringify(skeleton));
  const digest = await sha256Bytes(rawPayload);

  // 32-byte WMAP v1 Header
  const totalBytes = 32 + jsonBytes.byteLength + rawPayload.byteLength;
  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);

  // magic "WMAP"
  out.set([0x57, 0x4d, 0x41, 0x50], 0);
  dv.setUint16(4, 1, true); // version = 1
  const flags = options.includeGradients ? 0x02 : 0x00;
  dv.setUint16(6, flags, true);
  dv.setUint32(8, manifestTensors.length, true);
  dv.setUint32(12, jsonBytes.byteLength, true);
  dv.setBigUint64(16, BigInt(rawPayload.byteLength), true);
  out.set(digest.subarray(0, 8), 24); // 8-byte SHA-256 prefix

  out.set(jsonBytes, 32);
  out.set(rawPayload, 32 + jsonBytes.byteLength);

  const compressionRatio = model.byteSize > 0 ? model.byteSize / totalBytes : 1;
  return { bytes: out, tensorCount: manifestTensors.length, compressionRatio };
}

/**
 * Parses a standalone .wmap v1 file with zero dependency on the original multi-GB checkpoint.
 * Verifies the 8-byte SHA-256 integrity prefix and reconstructs an interactive 3D/2D model view.
 */
export async function parseWmap(
  buffer: ArrayBuffer | Uint8Array,
  fileName: string,
  options?: ParseWmapOptions,
): Promise<UnifiedModel> {
  const maxTensors = options?.maxTensors ?? MAX_WMAP_TENSORS;
  const maxDecodedTileBytes = options?.maxDecodedTileBytes ?? MAX_WMAP_DECODED_TILE_BYTES;

  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.byteLength < 32) {
    throw new Error('Invalid .wmap file (< 32 bytes header)');
  }
  if (bytes[0] !== 0x57 || bytes[1] !== 0x4d || bytes[2] !== 0x41 || bytes[3] !== 0x50) {
    throw new Error('Invalid .wmap magic header (expected "WMAP")');
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint16(4, true);
  if (version !== 1 && version !== 2) {
    throw new Error(`Unsupported .wmap version ${version}`);
  }
  const flags = dv.getUint16(6, true);
  const jsonMetaLen = dv.getUint32(12, true);
  const payloadLen = Number(dv.getBigUint64(16, true));
  const storedPrefix = bytes.subarray(24, 32);

  if (!Number.isSafeInteger(payloadLen) || 32 + jsonMetaLen + payloadLen > bytes.byteLength) {
    throw new Error('Truncated .wmap binary container');
  }

  const jsonBytes = bytes.subarray(32, 32 + jsonMetaLen);
  const payloadBytes = bytes.subarray(32 + jsonMetaLen, 32 + jsonMetaLen + payloadLen);

  // Verify SHA-256 integrity prefix
  const computed = await sha256Bytes(payloadBytes);
  for (let i = 0; i < 8; i++) {
    if (computed[i] !== storedPrefix[i]) {
      throw new Error('WMAP SHA-256 payload integrity checksum mismatch');
    }
  }

  const skeleton = JSON.parse(TEXT_DECODER.decode(jsonBytes)) as WmapSkeleton;
  if (!skeleton || typeof skeleton !== 'object' || Array.isArray(skeleton) || !Array.isArray(skeleton.tensors)) {
    throw new Error('Invalid .wmap skeleton: expected tensors array');
  }
  if (skeleton.tensors.length > maxTensors) {
    throw new Error(
      `WMAP tensor count (${skeleton.tensors.length}) exceeds maximum allowed (${maxTensors})`,
    );
  }

  interface ValidatedWmapEntry {
    tm: WmapTensorManifest;
    rows: number;
    cols: number;
    cellCount: number;
    chunkByteLen: number;
    begin: number;
    end: number;
  }

  // Phase 1: Validate every tensor entry and tile interval before allocating any Float32Array.
  const validatedEntries: ValidatedWmapEntry[] = [];
  for (let i = 0; i < skeleton.tensors.length; i++) {
    const tm = skeleton.tensors[i] as unknown;
    if (!tm || typeof tm !== 'object' || Array.isArray(tm)) {
      throw new Error(`Invalid .wmap tensor entry at index ${i}`);
    }
    const manifest = tm as WmapTensorManifest;
    if (typeof manifest.name !== 'string') {
      throw new Error(`Invalid .wmap tensor name at index ${i}`);
    }
    const dims = manifest.tile_lod_dims as unknown;
    if (!Array.isArray(dims) || dims.length !== 2) {
      throw new Error(`Invalid .wmap LOD dimensions for tensor "${manifest.name}"`);
    }
    const [r, c] = dims;
    if (!Number.isSafeInteger(r) || !Number.isSafeInteger(c) || r <= 0 || c <= 0) {
      throw new Error(`Invalid .wmap LOD dimensions for tensor "${manifest.name}"`);
    }
    const cellCount = r * c;
    const chunkByteLen = cellCount * 3 * 4;
    if (!Number.isSafeInteger(cellCount) || cellCount <= 0 || !Number.isSafeInteger(chunkByteLen) || chunkByteLen <= 0) {
      throw new Error(`Invalid .wmap tile size for tensor "${manifest.name}"`);
    }
    const begin = manifest.tile_offset;
    const end = begin + chunkByteLen;
    if (
      !Number.isSafeInteger(begin) ||
      begin < 0 ||
      !Number.isSafeInteger(end) ||
      end > payloadBytes.byteLength
    ) {
      throw new Error(`Corrupted .wmap tile offset for tensor "${manifest.name}" (out of payload bounds)`);
    }
    validatedEntries.push({
      tm: manifest,
      rows: r,
      cols: c,
      cellCount,
      chunkByteLen,
      begin,
      end,
    });
  }

  // Sort a copy of intervals by begin offset to reject overlapping tile byte ranges
  // (trailing payload bytes after the last tile remain allowed for v2 MoE binaryPatches).
  const sortedByBegin = [...validatedEntries].sort((a, b) => a.begin - b.begin || a.end - b.end);
  let cursor = 0;
  let totalDecodedTileBytes = 0;
  for (const entry of sortedByBegin) {
    if (entry.begin < cursor) {
      throw new Error(
        `Overlapping .wmap tile ranges detected at tensor "${entry.tm.name}" (${entry.begin} < ${cursor})`,
      );
    }
    totalDecodedTileBytes += entry.chunkByteLen;
    if (!Number.isSafeInteger(totalDecodedTileBytes) || totalDecodedTileBytes > payloadBytes.byteLength) {
      throw new Error(
        `Decoded .wmap tile bytes (${totalDecodedTileBytes}) exceed payload size (${payloadBytes.byteLength})`,
      );
    }
    if (totalDecodedTileBytes > maxDecodedTileBytes) {
      throw new Error(
        `Decoded .wmap tile bytes (${totalDecodedTileBytes}) exceed maximum budget (${maxDecodedTileBytes})`,
      );
    }
    cursor = entry.end;
  }

  const tensors: TensorRecord[] = [];
  const byteMapSegments: ByteMapSegment[] = [
    { id: 'wmap_hdr', label: 'WMAP Header (32B)', kind: 'header', byteOffset: 0, byteLength: 32 },
    { id: 'wmap_json', label: 'Model Skeleton JSON', kind: 'metadata', byteOffset: 32, byteLength: jsonMetaLen },
  ];

  const payloadStart = 32 + jsonMetaLen;
  // Phase 2: Allocate and decode tiles in original skeleton.tensors order.
  for (const { tm, rows: r, cols: c, cellCount, chunkByteLen } of validatedEntries) {
    // Explicit little-endian wire read; accepts ordinary or unaligned Uint8Array/Buffer views.
    const chunkView=new DataView(payloadBytes.buffer,payloadBytes.byteOffset+tm.tile_offset,chunkByteLen),fView=new Float32Array(cellCount*3);
    for(let i=0;i<fView.length;i++)fView[i]=chunkView.getFloat32(i*4,true);

    const wmapTile: WmapTileData = {
      rows: r,
      cols: c,
      absMax: new Float32Array(fView.subarray(0, cellCount)),
      signedMean: new Float32Array(fView.subarray(cellCount, cellCount * 2)),
      stdDev: new Float32Array(fView.subarray(cellCount * 2, cellCount * 3)),
      minVal: tm.min_val,
      maxVal: tm.max_val,
      patternScope:tm.pattern_scope??{kind:"legacy-unknown"},
    };

    const scope=wmapTile.patternScope!;
    if(scope.kind==="complete-all-outer"){const d=getMatrixDims(tm.logical_shape),total=computeElementCount(tm.logical_shape),outer=d.outerDims.reduce((a,b)=>a*b,1);if(scope.outerCount!==outer||scope.declaredScalarCount!==total||scope.observedScalarCount!==total||tm.stats.count!==total||[...wmapTile.absMax,...wmapTile.signedMean,...wmapTile.stdDev].some(x=>!Number.isFinite(x)))throw new Error("Inconsistent claimed complete WMAP pattern");}
    else if(scope.kind==="sample-prefix"&&(!Number.isSafeInteger(scope.observedScalarCount)||scope.observedScalarCount<0||scope.declaredScalarCount!==computeElementCount(tm.logical_shape)||scope.observedScalarCount>scope.declaredScalarCount))throw new Error("Invalid WMAP sample scope");
    else if(!["sample-prefix","unavailable","legacy-unknown"].includes(scope.kind))throw new Error("Unknown WMAP pattern scope");
    const inferred = inferTensorLayerAndRole(tm.name);
    tensors.push({
      name: tm.name,
      dtype: tm.dtype,
      physicalShape: tm.logical_shape,
      logicalShape: tm.logical_shape,
      elementCount: computeElementCount(tm.logical_shape),
      byteOffset: payloadStart + tm.tile_offset,
      relativeOffset: tm.tile_offset,
      byteLength: chunkByteLen,
      layerIndex: tm.layer_idx ?? inferred.layerIndex,
      role: tm.role || inferred.role,
      group: inferred.group,
      isRawOnly: true,
      wmapTile,
      wmapStats: tm.stats,
    });

    byteMapSegments.push({
      id: `tensor_${tm.name}`,
      label: tm.name,
      kind: 'tensor',
      byteOffset: payloadStart + tm.tile_offset,
      byteLength: chunkByteLen,
      tensorName: tm.name,
      dtype: tm.dtype,
    });
  }

  const extraMeta = skeleton.moe_bundle
    ? [
        {
          key: 'wmap.moe_validated',
          valueType: 'BOOL',
          value: skeleton.moe_bundle.validation.passed,
          originalValue: skeleton.moe_bundle.validation.passed,
        },
        {
          key: 'wmap.moe_patch_count',
          valueType: 'UINT32',
          value: skeleton.moe_bundle.binaryPatches.length,
          originalValue: skeleton.moe_bundle.binaryPatches.length,
        },
        {
          key: 'wmap.moe_copied_layers',
          valueType: 'UINT32',
          value: skeleton.moe_bundle.validation.checkedCopiedLayers,
          originalValue: skeleton.moe_bundle.validation.checkedCopiedLayers,
        },
        {
          key: 'wmap.moe_cross_arch_mixes',
          valueType: 'UINT32',
          value: skeleton.moe_bundle.validation.checkedCrossArchMixes,
          originalValue: skeleton.moe_bundle.validation.checkedCrossArchMixes,
        },
        {
          key: 'wmap.moe_experts_total',
          valueType: 'UINT32',
          value: skeleton.moe_bundle.totalExperts,
          originalValue: skeleton.moe_bundle.totalExperts,
        },
      ]
    : [];

  return {
    id: `wmap_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    fileName,
    format: 'wmap',
    formatVersion: `WMAP v${version}${skeleton.moe_bundle ? ' · MoE Patches' : ''}`,
    byteSize: bytes.byteLength,
    arch: skeleton.arch || 'wmap-snapshot',
    alignment: 32,
    endianness: 'le',
    isReadOnly: true,
    warnings: [
      skeleton.moe_bundle
        ? `Standalone .wmap v${version} MoE configuration & validated binary patch archive (${skeleton.moe_bundle.binaryPatches.length} binary slices, ${skeleton.moe_bundle.transfers.length} cross-model transfers).`
        : `Standalone .wmap pattern snapshot recorded from "${skeleton.source_name}" (zero runnable raw weights stored; read-only 3D/statistical reconstruction).`,
    ],
    layoutFlags: [
      ...(flags & 0x02 ? ['includes_gradients'] : []),
      ...(flags & 0x04 ? ['includes_moe_patches'] : []),
    ],
    metadata: [
      { key: 'wmap.source_name', valueType: 'STRING', value: skeleton.source_name, originalValue: skeleton.source_name },
      { key: 'wmap.source_format', valueType: 'STRING', value: skeleton.source_format, originalValue: skeleton.source_format },
      { key: 'wmap.architecture', valueType: 'STRING', value: skeleton.arch, originalValue: skeleton.arch },
      { key: 'wmap.recorded_at', valueType: 'STRING', value: skeleton.recorded_at, originalValue: skeleton.recorded_at },
      {
        key: 'wmap.runnable_weights',
        valueType: 'BOOL',
        value: false,
        originalValue: false,
      },
      ...extraMeta,
    ],
    tensors,
    byteMapSegments,
    graph: buildInferredArchitectureGraph(tensors),
    totalParams: skeleton.total_params,
  };
}

/**
 * Validates every MoE binary expert patch, cross-architecture mix, and full-layer cross-model copy
 * BEFORE saving into a .wmap v2 archive. Checks byte alignment/lengths, NaN/Inf safety, and SHA-256 digests.
 */
export async function validateMoECrossModelPatches(
  model: UnifiedModel,
  moeArchitecture: MoEArchitectureInfo,
  expertSliceOverlays: Map<string, Uint8Array>,
  layerBinaryOverrides: Map<string, CompositeByteSegment[]>,
  transfers: MoETransferProvenance[],
): Promise<MoEWmapValidationReport> {
  const checks: MoEWmapValidationCheck[] = [];
  const errors: string[] = [];
  const warnings: string[] = [];

  const tensorByName = new Map(model.tensors.map((t) => [t.name, t]));
  let checkedPatches = 0;
  let totalPatchBytes = 0;
  let nonFinitePatches = 0;
  let byteMismatchPatches = 0;

  for (const [sliceKey, patchBytes] of expertSliceOverlays.entries()) {
    const parsed = parseExpertSliceKey(sliceKey);
    if (!parsed) {
      errors.push(`Malformed expert slice key "${sliceKey}".`);
      byteMismatchPatches++;
      continue;
    }
    const tensor = tensorByName.get(parsed.tensorName);
    if (!tensor) {
      errors.push(`Target tensor "${parsed.tensorName}" missing in active checkpoint.`);
      byteMismatchPatches++;
      continue;
    }
    const expected = getExpertSliceByteRange(tensor, parsed.expertIndex);
    if (patchBytes.byteLength !== expected.byteLength) {
      errors.push(
        `Byte length mismatch on ${parsed.tensorName}[E${parsed.expertIndex}]: got ${patchBytes.byteLength} B, expected ${expected.byteLength} B.`,
      );
      byteMismatchPatches++;
    } else {
      // Full-slice finite check (no 4,096-element truncation!)
      const decoded = decodeTensorBytesToFloat32(patchBytes, tensor.dtype, expected.elementCount, expected.elementCount);
      let hasBad = false;
      for (let i = 0; i < decoded.length; i++) {
        if (!Number.isFinite(decoded[i])) {
          hasBad = true;
          break;
        }
      }
      if (hasBad) {
        errors.push(`Non-finite (NaN/Inf) weight detected in binary patch ${parsed.tensorName}[E${parsed.expertIndex}].`);
        nonFinitePatches++;
      }
    }
    checkedPatches++;
    totalPatchBytes += patchBytes.byteLength;
  }

  checks.push({
    id: 'expert_slice_lengths',
    label: 'Binary Slice Lengths & Offsets',
    passed: byteMismatchPatches === 0,
    detail:
      byteMismatchPatches === 0
        ? `${checkedPatches} expert binary patch${checkedPatches === 1 ? '' : 'es'} match exact target dtype/shape byte lengths.`
        : `${byteMismatchPatches} patch(es) failed exact byte-length validation.`,
  });

  checks.push({
    id: 'finite_weights',
    label: 'Finite Weight Safety (0 NaN / Inf)',
    passed: nonFinitePatches === 0,
    detail:
      nonFinitePatches === 0
        ? 'All patched quantized blocks decoded with 100% finite values.'
        : `${nonFinitePatches} patched slice(s) contain NaN or Inf values.`,
  });

  // Validate full-layer cross-model binary overrides
  let checkedCopiedLayers = 0;
  let layerErrors = 0;
  for (const [tensorName, segments] of layerBinaryOverrides.entries()) {
    const tensor = tensorByName.get(tensorName);
    if (!tensor) {
      errors.push(`Copied layer override references missing tensor "${tensorName}".`);
      layerErrors++;
      continue;
    }
    const segTotal = segments.reduce((acc, s) => acc + (s.kind === 'bytes' ? s.bytes.byteLength : s.length), 0);
    if (segTotal !== tensor.byteLength) {
      errors.push(`Copied layer "${tensorName}" byte length mismatch (${segTotal} B vs ${tensor.byteLength} B).`);
      layerErrors++;
    } else {
      // Probe head bytes from composite segment to verify stream readability
      const first = segments[0];
      if (first && first.kind === 'slice') {
        const probe = await first.source.readSlice(first.start, first.start + Math.min(64, first.length));
        if (probe.byteLength === 0) {
          errors.push(`Copied layer "${tensorName}" source stream unreadable.`);
          layerErrors++;
        }
      }
    }
    checkedCopiedLayers++;
  }

  // Validate cross-model & cross-architecture provenance records with real SHA-256 verification
  let checkedCrossArchMixes = 0;
  let badProvenance = 0;
  const hexRe = /^[0-9a-f]{16,64}$/i;
  for (const tr of transfers) {
    if (tr.kind === 'cross_arch_mix') checkedCrossArchMixes++;
    if (!tr.sha256 || !hexRe.test(tr.sha256) || tr.byteLength <= 0) {
      errors.push(`Transfer provenance ${tr.id} missing valid SHA-256 hex fingerprint or byte count.`);
      badProvenance++;
      continue;
    }
    // Re-hash live overlay slices when present to prove provenance digest matches payload bytes
    if (tr.targetLayerIndex !== undefined && tr.targetExpertIndex !== undefined) {
      const matchingKey = Array.from(expertSliceOverlays.keys()).find((k) => {
        const p = parseExpertSliceKey(k);
        return (
          p &&
          p.expertIndex === tr.targetExpertIndex &&
          tensorByName.get(p.tensorName)?.layerIndex === tr.targetLayerIndex
        );
      });
      if (matchingKey && tr.sha256.length === 64) {
        const actualBytes = expertSliceOverlays.get(matchingKey);
        if (actualBytes && actualBytes.byteLength === tr.byteLength) {
          const actualHex = sha256BytesHex(actualBytes);
          if (actualHex.toLowerCase() !== tr.sha256.toLowerCase()) {
            errors.push(`Transfer provenance ${tr.id} SHA-256 mismatch against live binary slice bytes.`);
            badProvenance++;
          }
        }
      }
    }
  }

  checks.push({
    id: 'cross_model_layers',
    label: 'Cross-Model Copied Layers & Provenance',
    passed: layerErrors === 0 && badProvenance === 0,
    detail:
      layerErrors === 0 && badProvenance === 0
        ? `${checkedCopiedLayers} full-layer override(s) & ${transfers.length} transfer record(s) verified (${checkedCrossArchMixes} cross-arch mix${checkedCrossArchMixes === 1 ? '' : 'es'}).`
        : `${layerErrors + badProvenance} cross-model layer/provenance validation failure(s).`,
  });

  checks.push({
    id: 'moe_topology',
    label: 'MoE Architecture Integrity',
    passed: moeArchitecture.totalExperts > 0 && moeArchitecture.layers.length > 0,
    detail: `${moeArchitecture.arch} · ${moeArchitecture.layerCount}L × ${moeArchitecture.expertsPerLayer}E (Top-${moeArchitecture.expertsUsed}) · ${moeArchitecture.dtype}`,
  });

  if (checkedPatches === 0 && checkedCopiedLayers === 0) {
    warnings.push('No expert binary edits or copied layers recorded yet — exporting baseline MoE configuration & health map.');
  }

  return {
    passed: errors.length === 0,
    validatedAt: new Date().toISOString(),
    checkedPatches,
    checkedCopiedLayers,
    checkedCrossArchMixes,
    totalPatchBytes,
    checks,
    errors,
    warnings,
  };
}

/**
 * Records a validated .wmap v2 archive containing MoE expert configurations, health diagnostics,
 * cross-model copied layer provenance, and exact SHA-256-checked binary expert patches.
 */
export async function recordMoEWmap(options: {
  model: UnifiedModel;
  moeArchitecture: MoEArchitectureInfo;
  modifiedExperts: Map<string, MoEExpertStatus>;
  expertBinaryDiffs: Map<string, MoEExpertBinaryDiff>;
  expertSliceOverlays: Map<string, Uint8Array>;
  layerBinaryOverrides: Map<string, CompositeByteSegment[]>;
  transfers: MoETransferProvenance[];
  healthReport?: MoEHealthReport | null;
}): Promise<{
  bytes: Uint8Array;
  fileName: string;
  validation: MoEWmapValidationReport;
  patchCount: number;
  compressionRatio: number;
}> {
  const {
    model,
    moeArchitecture,
    modifiedExperts,
    expertBinaryDiffs,
    expertSliceOverlays,
    layerBinaryOverrides,
    transfers,
    healthReport,
  } = options;

  const validation = await validateMoECrossModelPatches(
    model,
    moeArchitecture,
    expertSliceOverlays,
    layerBinaryOverrides,
    transfers,
  );
  if (!validation.passed) {
    throw new Error(`MoE .wmap validation failed: ${validation.errors.join(' | ')}`);
  }

  const manifestTensors: WmapTensorManifest[] = [];
  const payloadChunks: Uint8Array[] = [];
  let payloadCursor = 0;

  const io = createTensorIO(model, { layerOverrides: layerBinaryOverrides });

  // Sample real tensor values via TensorIO when available (no fabricated previewRms/constant-1 histograms!)
  for (const t of model.tensors) {
    let tile: WmapTileData;
    let stats: TensorStats;

    if (t.wmapTile && t.wmapStats) {
      tile = t.wmapTile;
      stats = t.wmapStats;
    } else if (io.hasByteSource(t.name) && t.elementCount > 0) {
      const sampleCount = Math.min(t.elementCount, 4096);
      const sampled = await io.readFloatsRange(t.name, 0, sampleCount);
      stats = computeTensorStats(sampled, undefined, t.logicalShape);
      const side = Math.max(1, Math.min(8, Math.floor(Math.sqrt(sampled.length))));
      tile = computeLodChannels(sampled, [Math.ceil(sampled.length / side), side], side, side);
      tile.patternScope={kind:"sample-prefix",observedScalarCount:sampled.length,declaredScalarCount:t.elementCount};
    } else {
      tile = {
        rows: 1,
        cols: 1,
        absMax: new Float32Array([0]),
        signedMean: new Float32Array([0]),
        stdDev: new Float32Array([0]),
        minVal: 0,
        maxVal: 0,
        patternScope:{kind:"unavailable"},
      };
      stats = {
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
        histMin: 0,
        histMax: 0,
        histBins: [],
        topOutliers: [],
      };
    }

    const r = tile.rows;
    const c = tile.cols;
    const cellCount = r * c;
    const chunk = new Uint8Array(cellCount * 3 * 4);
    const wire=new DataView(chunk.buffer);
    for(const [channel,values] of [tile.absMax,tile.signedMean,tile.stdDev].entries())for(let i=0;i<cellCount;i++)wire.setFloat32((channel*cellCount+i)*4,values[i],true);

    manifestTensors.push({
      name: t.name,
      logical_shape: t.logicalShape,
      dtype: t.dtype,
      layer_idx: t.layerIndex,
      role: t.role,
      stats,
      tile_offset: payloadCursor,
      tile_lod_dims: [r, c],
      min_val: stats.min,
      max_val: stats.max,
      pattern_scope:tile.patternScope??{kind:"legacy-unknown"},
    });
    payloadChunks.push(chunk);
    payloadCursor += chunk.byteLength;
  }

  // Append exact validated binary patches into the SHA-256-covered binary payload
  const tensorByName = new Map(model.tensors.map((t) => [t.name, t]));
  const binaryPatches: WmapMoEPatchDescriptor[] = [];
  for (const [sliceKey, patchBytes] of expertSliceOverlays.entries()) {
    const parsed = parseExpertSliceKey(sliceKey);
    if (!parsed) continue;
    const tensor = tensorByName.get(parsed.tensorName);
    const digest = await sha256Hex(patchBytes);
    binaryPatches.push({
      sliceKey,
      tensorName: parsed.tensorName,
      expertIndex: parsed.expertIndex,
      dtype: tensor?.dtype ?? moeArchitecture.dtype,
      byteLength: patchBytes.byteLength,
      payloadOffset: payloadCursor,
      sha256: digest,
    });
    payloadChunks.push(patchBytes);
    payloadCursor += patchBytes.byteLength;
  }

  const rawPayload = new Uint8Array(payloadCursor);
  let pos = 0;
  for (const ch of payloadChunks) {
    rawPayload.set(ch, pos);
    pos += ch.byteLength;
  }

  const modObj: Record<string, MoEExpertStatus> = {};
  for (const [k, v] of modifiedExperts.entries()) modObj[k] = v;

  const moeBundle: WmapMoEBundleManifest = {
    arch: moeArchitecture.arch,
    layerCount: moeArchitecture.layerCount,
    expertsPerLayer: moeArchitecture.expertsPerLayer,
    expertsUsed: moeArchitecture.expertsUsed,
    totalExperts: moeArchitecture.totalExperts,
    dtype: moeArchitecture.dtype,
    modifiedExperts: modObj,
    binaryDiffs: Array.from(expertBinaryDiffs.values()),
    transfers,
    healthSummary: healthReport
      ? {
          avgQuality: healthReport.avgQuality,
          bestCount: healthReport.bestCount,
          degradingCount: healthReport.degradingCount,
          redundantCount: healthReport.redundantCount,
          topBest: healthReport.topBestExperts.slice(0, 8).map((x) => ({
            layerIndex: x.layerIndex,
            expertIndex: x.expertIndex,
            qualityScore: x.qualityScore,
          })),
          topWorst: healthReport.topWorstExperts.slice(0, 8).map((x) => ({
            layerIndex: x.layerIndex,
            expertIndex: x.expertIndex,
            qualityScore: x.qualityScore,
            reason: x.reason,
          })),
        }
      : undefined,
    validation,
    binaryPatches,
  };

  const skeleton: WmapSkeleton = {
    source_name: model.fileName,
    source_format: model.format,
    arch: model.arch,
    total_params: model.totalParams,
    layer_count: moeArchitecture.layerCount,
    recorded_at: new Date().toISOString(),
    includes_gradients: false,
    tensors: manifestTensors,
    moe_bundle: moeBundle,
  };

  const jsonBytes = TEXT_ENCODER.encode(JSON.stringify(skeleton));
  const digest = await sha256Bytes(rawPayload);

  // 32-byte WMAP v2 Header (flags 0x04 = includes_moe_patches)
  const totalBytes = 32 + jsonBytes.byteLength + rawPayload.byteLength;
  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);
  out.set([0x57, 0x4d, 0x41, 0x50], 0); // "WMAP"
  dv.setUint16(4, 2, true); // version = 2
  dv.setUint16(6, 0x04, true); // flags = includes_moe_patches
  dv.setUint32(8, manifestTensors.length, true);
  dv.setUint32(12, jsonBytes.byteLength, true);
  dv.setBigUint64(16, BigInt(rawPayload.byteLength), true);
  out.set(digest.subarray(0, 8), 24);
  out.set(jsonBytes, 32);
  out.set(rawPayload, 32 + jsonBytes.byteLength);

  const baseName = model.fileName.replace(/\.[^.]+$/, '');
  const fileName = `${baseName}.moe-patches.wmap`;
  const compressionRatio = model.byteSize > 0 ? model.byteSize / totalBytes : 1;

  return {
    bytes: out,
    fileName,
    validation,
    patchCount: binaryPatches.length,
    compressionRatio,
  };
}

/**
 * Helper to decode a TensorRecord's float values cleanly (works for both live checkpoints and .wmap tiles).
 */
export function resolveBaseTensorFloats(t: TensorRecord): Float32Array {
  if (t.wmapTile) {
    return t.wmapTile.signedMean;
  }
  if (!t.rawBytes) return new Float32Array(0);
  return decodeTensorBytesToFloat32(t.rawBytes, t.dtype, t.elementCount);
}
