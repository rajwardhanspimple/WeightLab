import { CompositeByteSliceSource, streamByteSource } from './byteSource';
import { decodeTensorBytesToFloat32, f8E4M3ToF32, getDtypeSpecForName } from '../formats/quantCodecs';
import {
  CompositeByteSegment,
  dtypeNameToGGMLType,
  getGGMLTypeSpec,
  TensorRecord,
  UnifiedModel,
} from '../types';

export const FP4_E2M1_TABLE = new Float32Array([
  0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]);

export class TensorDataUnavailableError extends Error {
  readonly tensorName: string;
  readonly reason: string;

  constructor(tensorName: string, reason = 'Raw weight bytes or streaming slice source are unavailable') {
    super(`Tensor "${tensorName}" data unavailable: ${reason}`);
    this.name = 'TensorDataUnavailableError';
    this.tensorName = tensorName;
    this.reason = reason;
  }
}

export interface PackedFp4Link {
  weightTensor: TensorRecord;
  scaleTensor?: TensorRecord;
  scale2Tensor?: TensorRecord;
  blockElements: number;
  hasRealScales: boolean;
}

export function isPackedFp4Tensor(
  tensor: TensorRecord,
  tensorMapOrModel?: Map<string, TensorRecord> | Record<string, TensorRecord> | UnifiedModel,
): boolean {
  const dt = tensor.dtype.toUpperCase();
  if (dt === 'NVFP4' || dt === 'MXFP4') return true;
  if (dt !== 'U8') return false;
  if (tensor.role === 'quant_scale') return false;

  if (tensorMapOrModel) {
    const linked = linkPackedFp4Record(tensor, tensorMapOrModel);
    if (linked?.scaleTensor || linked?.scale2Tensor) return true;
  }
  return /(?:^|\.)(?:weight|gate_proj|up_proj|down_proj|ffn_gate|ffn_up|ffn_down|w1|w2|w3|q_proj|k_proj|v_proj|o_proj)(?:\.weight)?$/i.test(
    tensor.name,
  ) && tensor.logicalShape.length >= 2;
}

function lookupTensor(
  map: Map<string, TensorRecord> | Record<string, TensorRecord>,
  name: string,
): TensorRecord | undefined {
  if (map instanceof Map) return map.get(name);
  return map[name];
}

export function linkPackedFp4Record(
  first: TensorRecord | UnifiedModel,
  second?: Map<string, TensorRecord> | Record<string, TensorRecord> | TensorRecord | UnifiedModel,
): PackedFp4Link | null {
  let tensor: TensorRecord;
  let tensorMap: Map<string, TensorRecord> | Record<string, TensorRecord> | null = null;

  if ('tensors' in first && Array.isArray(first.tensors)) {
    // Overload: (model: UnifiedModel, tensor: TensorRecord)
    if (!second || !('name' in second) || !('dtype' in second)) return null;
    tensor = second as TensorRecord;
    const m = new Map<string, TensorRecord>();
    for (const t of first.tensors) m.set(t.name, t);
    tensorMap = m;
  } else {
    // Overload: (tensor: TensorRecord, tensorMap: Map | Record | UnifiedModel)
    tensor = first as TensorRecord;
    const secondUnknown = second as unknown;
    if (
      secondUnknown &&
      typeof secondUnknown === 'object' &&
      'tensors' in secondUnknown &&
      Array.isArray((secondUnknown as UnifiedModel).tensors)
    ) {
      const m = new Map<string, TensorRecord>();
      for (const t of (secondUnknown as UnifiedModel).tensors) m.set(t.name, t);
      tensorMap = m;
    } else if (second && !(second as TensorRecord).logicalShape) {
      tensorMap = second as Map<string, TensorRecord> | Record<string, TensorRecord>;
    }
  }

  if (tensor.dtype.toUpperCase() !== 'U8' || tensor.role === 'quant_scale') {
    return null;
  }
  if (!tensorMap) return null;

  const base = tensor.name.replace(/\.weight$/i, '');
  const scaleCandidates = [
    `${tensor.name}_scale`,
    `${base}.weight_scale`,
    `${base}.weight_scale_inv`,
    `${base}.scale`,
    `${base}.scale_inv`,
  ];
  const scale2Candidates = [
    `${tensor.name}_scale_2`,
    `${base}.weight_scale_2`,
    `${base}.scale_2`,
    `${base}.input_scale`,
  ];

  let scaleTensor: TensorRecord | undefined;
  for (const c of scaleCandidates) {
    const found = lookupTensor(tensorMap, c);
    if (found) {
      scaleTensor = found;
      break;
    }
  }
  let scale2Tensor: TensorRecord | undefined;
  for (const c of scale2Candidates) {
    const found = lookupTensor(tensorMap, c);
    if (found) {
      scale2Tensor = found;
      break;
    }
  }

  if (!scaleTensor && !scale2Tensor) {
    return null;
  }

  // NVIDIA ModelOpt NVFP4 stores 2 FP4 nibbles per U8 byte, with 16 FP4 weights (8 bytes) per F8_E4M3 scale
  let blockElements = 16;
  if (scaleTensor && scaleTensor.elementCount > 0) {
    const totalFp4Weights = tensor.byteLength * 2;
    const ratio = Math.round(totalFp4Weights / scaleTensor.elementCount);
    if (ratio === 16 || ratio === 32 || ratio === 64 || ratio === 128) {
      blockElements = ratio;
    }
  }

  return {
    weightTensor: tensor,
    scaleTensor,
    scale2Tensor,
    blockElements,
    hasRealScales: Boolean(scaleTensor || scale2Tensor),
  };
}

export const linkPackedFp4 = linkPackedFp4Record;

/**
 * Decodes packed ModelOpt/NVFP4 U8 bytes (2 E2M1 nibbles per byte) using REAL per-block
 * F8_E4M3 scales (if present) and global F32 scale_2 (if present).
 * Never invents hardcoded 0.05 or 0.06 magic multipliers.
 */
export function decodePackedFp4(
  packedBytes: Uint8Array,
  scaleBytes?: Uint8Array | Float32Array | null,
  scale2 = 1.0,
  blockElements = 16,
  scaleDtype: string = 'F8_E4M3',
  offsetInBlock = 0,
): Float32Array {
  const numWeights = packedBytes.byteLength * 2;
  const out = new Float32Array(numWeights);
  if (numWeights === 0) return out;

  const safeBlock = Math.max(2, blockElements);
  const gScale = Number.isFinite(scale2) ? scale2 : 1.0;

  let decodedScales: Float32Array | null = null;
  if (scaleBytes instanceof Float32Array) {
    decodedScales = scaleBytes;
  } else if (scaleBytes instanceof Uint8Array && scaleBytes.byteLength > 0) {
    const upper = scaleDtype.toUpperCase();
    if (upper === 'F8_E4M3' || upper === 'FP8_E4M3' || upper === 'E4M3') {
      decodedScales = new Float32Array(scaleBytes.byteLength);
      for (let i = 0; i < scaleBytes.byteLength; i++) {
        const s = f8E4M3ToF32(scaleBytes[i]);
        decodedScales[i] = Number.isFinite(s) ? s : 0;
      }
    } else {
      const width = getDtypeBlockGeometry(upper).bytesPerBlock;
      decodedScales = decodeTensorBytesToFloat32(scaleBytes, upper, Math.floor(scaleBytes.byteLength / width));
    }
  }

  for (let b = 0; b < packedBytes.byteLength; b++) {
    const byte = packedBytes[b];
    const wIdx0 = b * 2;
    const wIdx1 = wIdx0 + 1;
    const blk0 = Math.floor((offsetInBlock + wIdx0) / safeBlock);
    const blk1 = Math.floor((offsetInBlock + wIdx1) / safeBlock);
    const s0 = decodedScales && blk0 < decodedScales.length ? decodedScales[blk0] : 1.0;
    const s1 = decodedScales && blk1 < decodedScales.length ? decodedScales[blk1] : 1.0;

    out[wIdx0] = FP4_E2M1_TABLE[byte & 0x0f] * s0 * gScale;
    out[wIdx1] = FP4_E2M1_TABLE[(byte >>> 4) & 0x0f] * s1 * gScale;
  }

  return out;
}

export function getDtypeBlockGeometry(dtype: string): { blockElements: number; bytesPerBlock: number } {
  const upper = dtype.toUpperCase();
  const ggmlId = dtypeNameToGGMLType(upper);
  if (ggmlId !== undefined) {
    const spec = getGGMLTypeSpec(ggmlId);
    if (spec.blockElements > 0 && spec.bytesPerBlock > 0) {
      return { blockElements: spec.blockElements, bytesPerBlock: spec.bytesPerBlock };
    }
  }
  switch (upper) {
    case 'F32':
    case 'I32':
    case 'U32':
      return { blockElements: 1, bytesPerBlock: 4 };
    case 'F16':
    case 'BF16':
    case 'I16':
    case 'U16':
      return { blockElements: 1, bytesPerBlock: 2 };
    case 'F64':
    case 'I64':
    case 'U64':
      return { blockElements: 1, bytesPerBlock: 8 };
    case 'I8':
    case 'U8':
    case 'BOOL':
    case 'F8_E4M3':
    case 'F8_E5M2':
      return { blockElements: 1, bytesPerBlock: 1 };
    default:
      return { blockElements: 1, bytesPerBlock: 4 };
  }
}

export interface TensorIOOptions {
  rawOverlays?: Map<string, Uint8Array>;
  floatOverlays?: Map<string, Float32Array>;
  promotedDtypes?: Map<string, string>;
  layerOverrides?: Map<string, CompositeByteSegment[]>;
}

export class TensorIO {
  readonly model: UnifiedModel;
  private readonly tensorMap: Map<string, TensorRecord>;
  private readonly rawOverlays?: Map<string, Uint8Array>;
  private readonly floatOverlays?: Map<string, Float32Array>;
  private readonly promotedDtypes?: Map<string, string>;
  private readonly layerOverrides?: Map<string, CompositeByteSegment[]>;

  constructor(model: UnifiedModel, options?: TensorIOOptions) {
    this.model = model;
    this.tensorMap = new Map();
    for (const t of model.tensors) {
      this.tensorMap.set(t.name, t);
    }
    this.rawOverlays = options?.rawOverlays;
    this.floatOverlays = options?.floatOverlays;
    this.promotedDtypes = options?.promotedDtypes;
    this.layerOverrides = options?.layerOverrides;
  }

  getTensorMap(): Map<string, TensorRecord> {
    return this.tensorMap;
  }

  getTensorRecord(name: string): TensorRecord | undefined {
    return this.tensorMap.get(name);
  }

  tensor(name: string): TensorRecord {
    const t = this.tensorMap.get(name);
    if (!t) {
      throw new TensorDataUnavailableError(name, 'Tensor does not exist in model');
    }
    return t;
  }

  getEffectiveDtype(name: string): string {
    return this.promotedDtypes?.get(name) ?? this.tensor(name).dtype;
  }

  hasByteSource(name: string): boolean {
    const t = this.tensorMap.get(name);
    if (!t) return false;
    if (this.rawOverlays?.has(name)) return true;
    if (this.layerOverrides?.has(name)) return true;
    if (t.rawBytes && t.rawBytes.byteLength > 0) return true;
    if (t.source) return true;
    return false;
  }

  async readBytes(name: string, start = 0, end?: number): Promise<Uint8Array> {
    const t = this.tensor(name);
    if (this.model.endianness === 'be' && this.model.format === 'gguf') {
      throw new TensorDataUnavailableError(name, 'Big-endian GGUF tensor decoding is read-only/unsupported');
    }

    const layerSegs = this.layerOverrides?.get(name);
    if (layerSegs && layerSegs.length > 0) {
      const comp = new CompositeByteSliceSource(layerSegs, `${name}.override`);
      const s = Math.max(0, Math.min(comp.size, start));
      const e = Math.max(s, Math.min(comp.size, end ?? comp.size));
      return comp.readSlice(s, e);
    }

    const overlay = this.rawOverlays?.get(name);
    if (overlay) {
      const s = Math.max(0, Math.min(overlay.byteLength, start));
      const e = Math.max(s, Math.min(overlay.byteLength, end ?? overlay.byteLength));
      return overlay.slice(s, e);
    }

    if (t.rawBytes && t.rawBytes.byteLength > 0) {
      const s = Math.max(0, Math.min(t.rawBytes.byteLength, start));
      const e = Math.max(s, Math.min(t.rawBytes.byteLength, end ?? t.rawBytes.byteLength));
      return t.rawBytes.slice(s, e);
    }

    if (t.source) {
      const total = t.byteLength;
      const s = Math.max(0, Math.min(total, start));
      const e = Math.max(s, Math.min(total, end ?? total));
      if (e <= s) return new Uint8Array(0);
      const bytes = await t.source.readSlice(t.byteOffset + s, t.byteOffset + e);
      if (bytes.byteLength < e - s) {
        throw new TensorDataUnavailableError(
          name,
          `Short read from byte source: requested ${e - s} bytes at [${s}, ${e}), received ${bytes.byteLength}`,
        );
      }
      return bytes;
    }

    throw new TensorDataUnavailableError(name, 'No hydrated rawBytes, overlay, or streaming ByteSliceSource available');
  }

  async readAllBytes(name: string): Promise<Uint8Array> {
    const t = this.tensor(name);
    return this.readBytes(name, 0, t.byteLength);
  }

  async *streamBytes(name: string, chunkBytes = 4 * 1024 * 1024): AsyncGenerator<Uint8Array, void, void> {
    const t = this.tensor(name);
    const layerSegs = this.layerOverrides?.get(name);
    if (layerSegs && layerSegs.length > 0) {
      const comp = new CompositeByteSliceSource(layerSegs, `${name}.override`);
      yield* streamByteSource(comp, chunkBytes);
      return;
    }
    const overlay = this.rawOverlays?.get(name);
    const raw = overlay ?? t.rawBytes;
    if (raw && raw.byteLength > 0) {
      for (let off = 0; off < raw.byteLength; off += chunkBytes) {
        yield raw.subarray(off, Math.min(raw.byteLength, off + chunkBytes));
      }
      return;
    }
    if (t.source) {
      yield* streamByteSource(t.source, chunkBytes, t.byteOffset, t.byteOffset + t.byteLength);
      return;
    }
    throw new TensorDataUnavailableError(name, 'Cannot stream unhydrated tensor with no ByteSliceSource');
  }

  async readPackedFp4Range(
    tensor: TensorRecord,
    startWeight: number,
    weightCount: number,
    link?: PackedFp4Link | null,
  ): Promise<Float32Array> {
    const maxWeights = tensor.byteLength * 2;
    const sWeight = Math.max(0, Math.min(maxWeights, startWeight));
    const count = Math.max(0, Math.min(maxWeights - sWeight, weightCount));
    if (count === 0) return new Float32Array(0);

    const startByte = Math.floor(sWeight / 2);
    const endByte = Math.min(tensor.byteLength, Math.ceil((sWeight + count) / 2));
    const packedSlice = await this.readBytes(tensor.name, startByte, endByte);

    const fp4Link = link ?? linkPackedFp4Record(tensor, this.tensorMap);
    const blockElems = fp4Link?.blockElements ?? 16;

    let scale2 = 1.0;
    if (fp4Link?.scale2Tensor && this.hasByteSource(fp4Link.scale2Tensor.name)) {
      const s2Bytes = await this.readBytes(fp4Link.scale2Tensor.name, 0, Math.min(8, fp4Link.scale2Tensor.byteLength));
      const s2Vals = decodeTensorBytesToFloat32(s2Bytes, fp4Link.scale2Tensor.dtype, 1);
      if (s2Vals.length > 0 && Number.isFinite(s2Vals[0]) && s2Vals[0] !== 0) {
        scale2 = s2Vals[0];
      }
    }

    let scaleSlice: Uint8Array | null = null;
    let scaleDtype = 'F8_E4M3';
    if (fp4Link?.scaleTensor && this.hasByteSource(fp4Link.scaleTensor.name)) {
      scaleDtype = fp4Link.scaleTensor.dtype;
      const geom = getDtypeBlockGeometry(scaleDtype);
      const firstScaleBlock = Math.floor((startByte * 2) / blockElems);
      const lastScaleBlock = Math.floor(((endByte * 2) - 1) / blockElems);
      const scaleByteStart = firstScaleBlock * geom.bytesPerBlock;
      const scaleByteEnd = Math.min(fp4Link.scaleTensor.byteLength, (lastScaleBlock + 1) * geom.bytesPerBlock);
      if (scaleByteEnd > scaleByteStart) {
        scaleSlice = await this.readBytes(fp4Link.scaleTensor.name, scaleByteStart, scaleByteEnd);
      }
    }

    // The first byte can start partway through a scale block. The odd
    // nibble, if any, is discarded only after both nibbles are scaled.
    const alignedStartWeight = startByte * 2;
    const decoded = decodePackedFp4(
      packedSlice, scaleSlice, scale2, blockElems, scaleDtype, alignedStartWeight % blockElems,
    );
    const dropPrefix = sWeight - alignedStartWeight;
    return decoded.slice(dropPrefix, dropPrefix + count);
  }

  async readFloatsRange(name: string, startElement: number, count: number): Promise<Float32Array> {
    const t = this.tensor(name);
    const dtype = this.getEffectiveDtype(name);

    // Check if U8 packed ModelOpt NVFP4 with sidecar scales (2 FP4 weights per U8 byte)
    const fp4Link = dtype.toUpperCase() === 'U8' ? linkPackedFp4Record(t, this.tensorMap) : null;
    const totalElements = fp4Link ? t.byteLength * 2 : t.elementCount;

    const safeStart = Math.max(0, Math.min(totalElements, startElement));
    const safeCount = Math.max(0, Math.min(totalElements - safeStart, count));
    if (safeCount === 0) return new Float32Array(0);

    const floatOver = this.floatOverlays?.get(name);
    if (floatOver && safeStart + safeCount <= floatOver.length) {
      return floatOver.slice(safeStart, safeStart + safeCount);
    }

    if (t.wmapTile) {
      const mean = t.wmapTile.signedMean;
      const wStart = Math.max(0, Math.min(mean.length, safeStart));
      const wCount = Math.max(0, Math.min(mean.length - wStart, safeCount));
      return wCount === 0 ? new Float32Array(0) : mean.slice(wStart, wStart + wCount);
    }

    if (fp4Link) {
      return this.readPackedFp4Range(t, safeStart, safeCount, fp4Link);
    }

    const { blockElements, bytesPerBlock } = getDtypeBlockGeometry(dtype);
    const startBlock = Math.floor(safeStart / blockElements);
    const endBlock = Math.ceil((safeStart + safeCount) / blockElements);
    const byteStart = startBlock * bytesPerBlock;
    const byteEnd = Math.min(t.byteLength, endBlock * bytesPerBlock);

    const rawSlice = await this.readBytes(name, byteStart, byteEnd);
    const blockElementCount = (endBlock - startBlock) * blockElements;
    const decoded = decodeTensorBytesToFloat32(rawSlice, dtype, blockElementCount, blockElementCount);

    const offsetInFirstBlock = safeStart - startBlock * blockElements;
    return decoded.slice(offsetInFirstBlock, offsetInFirstBlock + safeCount);
  }

  async readAllFloats(name: string): Promise<Float32Array> {
    const t = this.tensor(name);
    const packed = this.getEffectiveDtype(name).toUpperCase() === 'U8' && linkPackedFp4Record(t, this.tensorMap);
    return this.readFloatsRange(name, 0, packed ? t.byteLength * 2 : t.elementCount);
  }

  async readRowSlice(name: string, rowIndex: number, colStart: number, colCount: number): Promise<Float32Array> {
    const t = this.tensor(name);
    const cols = t.logicalShape.length >= 2 ? t.logicalShape[t.logicalShape.length - 1] : t.elementCount;
    const fp4Link = t.dtype.toUpperCase() === 'U8' ? linkPackedFp4Record(t, this.tensorMap) : null;
    const logicalCols = fp4Link ? cols * 2 : cols;
    const safeColStart = Math.max(0, Math.min(logicalCols, colStart));
    const safeColCount = Math.max(0, Math.min(logicalCols - safeColStart, colCount));
    const flatStart = rowIndex * logicalCols + safeColStart;
    return this.readFloatsRange(name, flatStart, safeColCount);
  }
}

export function createTensorIO(model: UnifiedModel, options?: TensorIOOptions): TensorIO {
  return new TensorIO(model, options);
}

export async function decodeTensorRange(
  io: TensorIO,
  tensorOrName: TensorRecord | string,
  startElement: number,
  count: number,
): Promise<Float32Array> {
  const name = typeof tensorOrName === 'string' ? tensorOrName : tensorOrName.name;
  return io.readFloatsRange(name, startElement, count);
}

/** Default 8 MiB row-slab budget (within 4–8 MiB and strictly below MAX_HF_SLICE_BYTES = 16 MiB). */
export const DEFAULT_COLUMN_SLAB_BYTES = 8 * 1024 * 1024;
/** Hard 8 MiB cap per readSlice call so requests stay strictly below MAX_HF_SLICE_BYTES (16 MiB). */
export const MAX_COLUMN_SLAB_BYTES = 8 * 1024 * 1024;

export interface TensorColumnWindow {
  colStart: number;
  colCount: number;
}

export interface TensorColumnBandResult {
  /** Compact packed row-major bytes for the requested column band across all rows. */
  rawBytes: Uint8Array;
  /** Number of rows read (tensor.logicalShape[0]). */
  rows: number;
  /** Total columns in the source 2D tensor (tensor.logicalShape[1]). */
  cols: number;
  /** Clamped starting column index. */
  colStart: number;
  /** Clamped column count. */
  colCount: number;
  /** Byte offset within row 0 where this window's first block starts (relative to tensor.byteOffset). */
  colByteOffset: number;
  /** Fixed byte stride per row in rawBytes. */
  rowByteStride: number;
  /** Element offset inside the first decoded block of row 0 (constant across rows when rowAligned is true). */
  localElementOffset: number;
  /** Number of decoded elements per row's block span (constant across rows when rowAligned is true). */
  decodeElementsPerRow: number;
  /** True when cols % blockElements === 0 (every row starts on an exact block boundary). */
  rowAligned: boolean;
  /** Present only when rowAligned is false (a quantization block straddles a row boundary). */
  rowMeta?: {
    byteLengths: Uint32Array;
    localElementOffsets: Uint16Array;
    decodeElements: Uint32Array;
  };
}

export interface ReadTensorColumnBandsOptions {
  /** Optional full-tensor byte overlay (e.g. rawOverlays.get(tensor.name)). */
  rawOverlay?: Uint8Array;
  /** Optional explicit row count fallback when tensor.logicalShape[0] is absent. */
  rows?: number;
  /** Optional explicit column count fallback when tensor.logicalShape[1] is absent. */
  cols?: number;
  /** Slab budget in bytes (clamped to [1, MAX_COLUMN_SLAB_BYTES], default 8 MiB). */
  slabBudgetBytes?: number;
}

async function readBoundedTensorSlice(
  tensor: TensorRecord,
  relStart: number,
  relEnd: number,
  maxChunkBytes: number,
): Promise<Uint8Array> {
  const source = tensor.source;
  if (!source) {
    throw new TensorDataUnavailableError(
      tensor.name,
      'No hydrated rawBytes, overlay, or streaming ByteSliceSource available',
    );
  }
  const expectedBytes = Math.max(0, relEnd - relStart);
  if (expectedBytes === 0) return new Uint8Array(0);

  if (expectedBytes <= maxChunkBytes) {
    const chunk = await source.readSlice(tensor.byteOffset + relStart, tensor.byteOffset + relEnd);
    if (chunk.byteLength < expectedBytes) {
      throw new TensorDataUnavailableError(
        tensor.name,
        `Short read from byte source: requested ${expectedBytes} bytes at [${relStart}, ${relEnd}), received ${chunk.byteLength}`,
      );
    }
    return chunk.byteLength === expectedBytes ? chunk : chunk.subarray(0, expectedBytes);
  }

  const out = new Uint8Array(expectedBytes);
  for (let off = 0; off < expectedBytes; off += maxChunkBytes) {
    const chunkLen = Math.min(maxChunkBytes, expectedBytes - off);
    const s = relStart + off;
    const e = s + chunkLen;
    const chunk = await source.readSlice(tensor.byteOffset + s, tensor.byteOffset + e);
    if (chunk.byteLength < chunkLen) {
      throw new TensorDataUnavailableError(
        tensor.name,
        `Short read from byte source: requested ${chunkLen} bytes at [${s}, ${e}), received ${chunk.byteLength}`,
      );
    }
    out.set(chunk.subarray(0, chunkLen), off);
  }
  return out;
}

/**
 * Strictly reads an exact contiguous byte range [relStart, relEnd) relative to tensor.byteOffset
 * in bounded chunks (<= MAX_COLUMN_SLAB_BYTES). Rejects truncated tensors, incomplete in-memory
 * buffers without a backing source, and short reads instead of silently zero-padding.
 */
export async function readTensorByteRange(
  tensor: TensorRecord,
  relStart: number,
  relEnd: number,
  options?: { rawOverlay?: Uint8Array; maxChunkBytes?: number },
): Promise<Uint8Array> {
  if (relStart < 0 || relEnd < relStart) {
    throw new TensorDataUnavailableError(
      tensor.name,
      `Invalid byte range [${relStart}, ${relEnd}) requested`,
    );
  }
  const expectedBytes = relEnd - relStart;
  if (expectedBytes === 0) return new Uint8Array(0);

  if (tensor.byteLength < relEnd) {
    throw new TensorDataUnavailableError(
      tensor.name,
      `Incomplete tensor bytes: requested range [${relStart}, ${relEnd}) exceeds tensor.byteLength (${tensor.byteLength})`,
    );
  }

  const srcBuf = options?.rawOverlay ?? tensor.rawBytes;
  if (srcBuf && srcBuf.byteLength >= relEnd) {
    return srcBuf.slice(relStart, relEnd);
  }

  if (!tensor.source) {
    throw new TensorDataUnavailableError(
      tensor.name,
      srcBuf
        ? `Incomplete in-memory tensor bytes: requested range [${relStart}, ${relEnd}), buffer has ${srcBuf.byteLength} bytes and no streaming ByteSliceSource`
        : 'No hydrated rawBytes, overlay, or streaming ByteSliceSource available',
    );
  }

  const maxChunkBytes = Math.max(
    1,
    Math.min(MAX_COLUMN_SLAB_BYTES, Math.floor(options?.maxChunkBytes ?? DEFAULT_COLUMN_SLAB_BYTES)),
  );
  return readBoundedTensorSlice(tensor, relStart, relEnd, maxChunkBytes);
}

/**
 * Reads one or more column windows [colStart .. colStart + colCount) across all rows of a
 * 2D tensor using bounded contiguous row-slab reads (4–8 MiB, strictly below MAX_HF_SLICE_BYTES).
 *
 * - Preserves the zero-I/O in-memory fast path when `rawOverlay` or `tensor.rawBytes` holds
 *   the required tensor bytes.
 * - Reads multiple column windows in a single shared slab pass over `tensor.source`.
 * - Preserves exact block-aligned byte offsets and lengths for all quantized and float dtypes.
 */
export async function readTensorColumnBands(
  tensor: TensorRecord,
  windows: readonly TensorColumnWindow[],
  options?: ReadTensorColumnBandsOptions,
): Promise<TensorColumnBandResult[]> {
  if (windows.length === 0) return [];

  const rows = Math.max(0, Math.floor(tensor.logicalShape[0] ?? options?.rows ?? 0));
  const cols = Math.max(0, Math.floor(tensor.logicalShape[1] ?? options?.cols ?? 0));
  const spec = getDtypeSpecForName(tensor.dtype);
  const blockElems = Math.max(1, spec.blockElements);
  const blockBytes = Math.max(1, spec.bytesPerBlock);
  const rowAligned = cols % blockElems === 0;

  const results: TensorColumnBandResult[] = windows.map((w) => {
    if (rows <= 0 || cols <= 0) {
      return {
        rawBytes: new Uint8Array(0),
        rows,
        cols,
        colStart: 0,
        colCount: 0,
        colByteOffset: 0,
        rowByteStride: 0,
        localElementOffset: 0,
        decodeElementsPerRow: 0,
        rowAligned,
      };
    }

    const safeColStart = Math.max(0, Math.min(cols - 1, Math.floor(w.colStart)));
    const safeColCount = Math.max(0, Math.min(Math.floor(w.colCount), cols - safeColStart));
    if (safeColCount <= 0) {
      return {
        rawBytes: new Uint8Array(0),
        rows,
        cols,
        colStart: safeColStart,
        colCount: 0,
        colByteOffset: Math.floor(safeColStart / blockElems) * blockBytes,
        rowByteStride: 0,
        localElementOffset: safeColStart % blockElems,
        decodeElementsPerRow: 0,
        rowAligned,
      };
    }

    const colBlockStart = Math.floor(safeColStart / blockElems);
    const colBlockEnd = Math.ceil((safeColStart + safeColCount) / blockElems);
    const colByteOffset = colBlockStart * blockBytes;

    if (rowAligned) {
      const blocksPerRow = colBlockEnd - colBlockStart;
      const rowByteStride = blocksPerRow * blockBytes;
      return {
        rawBytes: new Uint8Array(rows * rowByteStride),
        rows,
        cols,
        colStart: safeColStart,
        colCount: safeColCount,
        colByteOffset,
        rowByteStride,
        localElementOffset: safeColStart - colBlockStart * blockElems,
        decodeElementsPerRow: blocksPerRow * blockElems,
        rowAligned: true,
      };
    }

    const maxBlocksPerRow = Math.ceil((safeColCount + blockElems - 1) / blockElems);
    const rowByteStride = maxBlocksPerRow * blockBytes;
    return {
      rawBytes: new Uint8Array(rows * rowByteStride),
      rows,
      cols,
      colStart: safeColStart,
      colCount: safeColCount,
      colByteOffset,
      rowByteStride,
      localElementOffset: safeColStart - colBlockStart * blockElems,
      decodeElementsPerRow: (colBlockEnd - colBlockStart) * blockElems,
      rowAligned: false,
      rowMeta: {
        byteLengths: new Uint32Array(rows),
        localElementOffsets: new Uint16Array(rows),
        decodeElements: new Uint32Array(rows),
      },
    };
  });

  const active = results.filter((r) => r.rows > 0 && r.colCount > 0 && r.rowByteStride > 0);
  if (active.length === 0) return results;

  const effectiveBudget = Math.max(
    1,
    Math.min(MAX_COLUMN_SLAB_BYTES, Math.floor(options?.slabBudgetBytes ?? DEFAULT_COLUMN_SLAB_BYTES)),
  );
  const srcBuf = options?.rawOverlay ?? tensor.rawBytes;

  if (rowAligned) {
    const fullRowBytes = (cols / blockElems) * blockBytes;
    let minColByteOffset = Infinity;
    let maxColByteEnd = 0;
    for (const w of active) {
      if (w.colByteOffset < minColByteOffset) minColByteOffset = w.colByteOffset;
      const end = w.colByteOffset + w.rowByteStride;
      if (end > maxColByteEnd) maxColByteEnd = end;
    }

    const requiredMaxEndByte = (rows - 1) * fullRowBytes + maxColByteEnd;
    if (tensor.byteLength < requiredMaxEndByte) {
      throw new TensorDataUnavailableError(
        tensor.name,
        `Incomplete tensor bytes: required ${requiredMaxEndByte} bytes for [${rows}x${cols}] ${tensor.dtype} column band, but tensor.byteLength is ${tensor.byteLength}`,
      );
    }

    if (srcBuf && srcBuf.byteLength >= requiredMaxEndByte) {
      for (const w of active) {
        for (let r = 0; r < rows; r++) {
          const off = r * fullRowBytes + w.colByteOffset;
          const end = off + w.rowByteStride;
          if (end > srcBuf.byteLength) {
            throw new TensorDataUnavailableError(
              tensor.name,
              `Incomplete tensor buffer: row ${r} requires bytes [${off}, ${end}), buffer has ${srcBuf.byteLength}`,
            );
          }
          w.rawBytes.set(srcBuf.subarray(off, end), r * w.rowByteStride);
        }
      }
      return results;
    }

    if (!tensor.source) {
      throw new TensorDataUnavailableError(
        tensor.name,
        srcBuf
          ? `Incomplete in-memory tensor bytes: required ${requiredMaxEndByte} bytes, buffer has ${srcBuf.byteLength} bytes and no streaming ByteSliceSource`
          : 'No hydrated rawBytes, overlay, or streaming ByteSliceSource available',
      );
    }

    const rowsPerSlab = Math.max(1, Math.floor(effectiveBudget / Math.max(1, fullRowBytes)));
    for (let r0 = 0; r0 < rows; r0 += rowsPerSlab) {
      const rEnd = Math.min(rows, r0 + rowsPerSlab);
      const slabRelStart = r0 * fullRowBytes + minColByteOffset;
      const slabRelEnd = (rEnd - 1) * fullRowBytes + maxColByteEnd;
      if (slabRelEnd <= slabRelStart) continue;

      if (rEnd - r0 === 1 && slabRelEnd - slabRelStart > effectiveBudget) {
        // Defensive fallback for an extreme single row spanning > effectiveBudget bytes.
        for (const w of active) {
          const wStart = r0 * fullRowBytes + w.colByteOffset;
          const wEnd = wStart + w.rowByteStride;
          const chunk = await readBoundedTensorSlice(tensor, wStart, wEnd, effectiveBudget);
          w.rawBytes.set(chunk.subarray(0, w.rowByteStride), r0 * w.rowByteStride);
        }
        continue;
      }

      const slab = await readBoundedTensorSlice(tensor, slabRelStart, slabRelEnd, effectiveBudget);
      for (const w of active) {
        const relWinOffset = w.colByteOffset - minColByteOffset;
        for (let r = r0; r < rEnd; r++) {
          const srcOff = (r - r0) * fullRowBytes + relWinOffset;
          if (srcOff + w.rowByteStride > slab.byteLength) {
            throw new TensorDataUnavailableError(
              tensor.name,
              `Short read from byte source: row ${r} requires ${w.rowByteStride} bytes at slab offset ${srcOff}, slab has ${slab.byteLength}`,
            );
          }
          w.rawBytes.set(slab.subarray(srcOff, srcOff + w.rowByteStride), r * w.rowByteStride);
        }
      }
    }

    return results;
  }

  // Unaligned row stride path (cols % blockElems !== 0): quantization blocks straddle row boundaries.
  let minColStart = Infinity;
  let maxColEnd = 0;
  for (const w of active) {
    if (w.colStart < minColStart) minColStart = w.colStart;
    const end = w.colStart + w.colCount;
    if (end > maxColEnd) maxColEnd = end;
  }

  const requiredMaxEndByte = Math.ceil(((rows - 1) * cols + maxColEnd) / blockElems) * blockBytes;
  if (tensor.byteLength < requiredMaxEndByte) {
    throw new TensorDataUnavailableError(
      tensor.name,
      `Incomplete tensor bytes: required ${requiredMaxEndByte} bytes for [${rows}x${cols}] ${tensor.dtype} column band, but tensor.byteLength is ${tensor.byteLength}`,
    );
  }

  if (srcBuf && srcBuf.byteLength >= requiredMaxEndByte) {
    for (const w of active) {
      const meta = w.rowMeta!;
      for (let r = 0; r < rows; r++) {
        const elemStart = r * cols + w.colStart;
        const firstBlock = Math.floor(elemStart / blockElems);
        const lastBlock = Math.ceil((elemStart + w.colCount) / blockElems);
        const byteStart = firstBlock * blockBytes;
        const byteEnd = lastBlock * blockBytes;
        const byteLen = byteEnd - byteStart;
        if (byteEnd > srcBuf.byteLength) {
          throw new TensorDataUnavailableError(
            tensor.name,
            `Incomplete tensor buffer: row ${r} requires bytes [${byteStart}, ${byteEnd}), buffer has ${srcBuf.byteLength}`,
          );
        }
        meta.byteLengths[r] = byteLen;
        meta.localElementOffsets[r] = elemStart - firstBlock * blockElems;
        meta.decodeElements[r] = (lastBlock - firstBlock) * blockElems;
        if (byteLen > 0) {
          w.rawBytes.set(srcBuf.subarray(byteStart, byteEnd), r * w.rowByteStride);
        }
      }
    }
    return results;
  }

  if (!tensor.source) {
    throw new TensorDataUnavailableError(
      tensor.name,
      srcBuf
        ? `Incomplete in-memory tensor bytes: required ${requiredMaxEndByte} bytes, buffer has ${srcBuf.byteLength} bytes and no streaming ByteSliceSource`
        : 'No hydrated rawBytes, overlay, or streaming ByteSliceSource available',
    );
  }

  const approxRowBytes = Math.ceil((cols * blockBytes) / blockElems) + blockBytes;
  const rowsPerSlab = Math.max(1, Math.floor(effectiveBudget / Math.max(1, approxRowBytes)));

  let r0 = 0;
  while (r0 < rows) {
    let rEnd = Math.min(rows, r0 + rowsPerSlab);
    let slabRelStart = Math.floor((r0 * cols + minColStart) / blockElems) * blockBytes;
    let slabRelEnd = Math.ceil(((rEnd - 1) * cols + maxColEnd) / blockElems) * blockBytes;
    while (rEnd - r0 > 1 && slabRelEnd - slabRelStart > effectiveBudget) {
      rEnd -= 1;
      slabRelEnd = Math.ceil(((rEnd - 1) * cols + maxColEnd) / blockElems) * blockBytes;
    }

    if (slabRelEnd > slabRelStart) {
      const slab = await readBoundedTensorSlice(tensor, slabRelStart, slabRelEnd, effectiveBudget);
      for (const w of active) {
        const meta = w.rowMeta!;
        for (let r = r0; r < rEnd; r++) {
          const elemStart = r * cols + w.colStart;
          const firstBlock = Math.floor(elemStart / blockElems);
          const lastBlock = Math.ceil((elemStart + w.colCount) / blockElems);
          const byteStart = firstBlock * blockBytes;
          const byteEnd = lastBlock * blockBytes;
          const byteLen = byteEnd - byteStart;
          meta.byteLengths[r] = byteLen;
          meta.localElementOffsets[r] = elemStart - firstBlock * blockElems;
          meta.decodeElements[r] = (lastBlock - firstBlock) * blockElems;
          if (byteLen > 0) {
            const srcOff = byteStart - slabRelStart;
            if (srcOff + byteLen > slab.byteLength) {
              throw new TensorDataUnavailableError(
                tensor.name,
                `Short read from byte source: row ${r} requires ${byteLen} bytes at slab offset ${srcOff}, slab has ${slab.byteLength}`,
              );
            }
            w.rawBytes.set(slab.subarray(srcOff, srcOff + byteLen), r * w.rowByteStride);
          }
        }
      }
    }
    r0 = rEnd;
  }

  return results;
}
