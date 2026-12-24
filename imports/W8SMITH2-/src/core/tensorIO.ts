import { CompositeByteSliceSource, streamByteSource } from './byteSource';
import { decodeTensorBytesToFloat32, f8E4M3ToF32 } from './quantCodecs';
import {
  CompositeByteSegment,
  dtypeNameToGGMLType,
  getGGMLTypeSpec,
  TensorRecord,
  UnifiedModel,
} from './types';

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
      decodedScales = decodeTensorBytesToFloat32(scaleBytes, upper, scaleBytes.byteLength);
    }
  }

  for (let b = 0; b < packedBytes.byteLength; b++) {
    const byte = packedBytes[b];
    const wIdx0 = b * 2;
    const wIdx1 = wIdx0 + 1;
    const blk0 = Math.floor(wIdx0 / safeBlock);
    const blk1 = Math.floor(wIdx1 / safeBlock);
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
    let firstScaleBlock = 0;
    if (fp4Link?.scaleTensor && this.hasByteSource(fp4Link.scaleTensor.name)) {
      scaleDtype = fp4Link.scaleTensor.dtype;
      const geom = getDtypeBlockGeometry(scaleDtype);
      firstScaleBlock = Math.floor((startByte * 2) / blockElems);
      const lastScaleBlock = Math.floor(((endByte * 2) - 1) / blockElems);
      const scaleByteStart = firstScaleBlock * geom.bytesPerBlock;
      const scaleByteEnd = Math.min(fp4Link.scaleTensor.byteLength, (lastScaleBlock + 1) * geom.bytesPerBlock);
      if (scaleByteEnd > scaleByteStart) {
        scaleSlice = await this.readBytes(fp4Link.scaleTensor.name, scaleByteStart, scaleByteEnd);
      }
    }

    // Align decoded buffer to startByte*2
    const alignedStartWeight = startByte * 2;
    const localBlockOffset = Math.floor(alignedStartWeight / blockElems) - firstScaleBlock;
    const decoded = decodePackedFp4(
      packedSlice,
      scaleSlice && localBlockOffset === 0 ? scaleSlice : scaleSlice,
      scale2,
      blockElems,
      scaleDtype,
    );

    const dropPrefix = sWeight - alignedStartWeight;
    return decoded.slice(dropPrefix, dropPrefix + count);
  }

  async readFloatsRange(name: string, startElement: number, count: number): Promise<Float32Array> {
    const t = this.tensor(name);
    const dtype = this.getEffectiveDtype(name);

    const floatOver = this.floatOverlays?.get(name);
    if (floatOver && startElement + count <= floatOver.length) {
      return floatOver.slice(startElement, startElement + count);
    }

    // Check if U8 packed ModelOpt NVFP4 with sidecar scales
    const fp4Link = dtype.toUpperCase() === 'U8' ? linkPackedFp4Record(t, this.tensorMap) : null;
    if (fp4Link) {
      return this.readPackedFp4Range(t, startElement, count, fp4Link);
    }

    const safeStart = Math.max(0, Math.min(t.elementCount, startElement));
    const safeCount = Math.max(0, Math.min(t.elementCount - safeStart, count));
    if (safeCount === 0) return new Float32Array(0);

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
    return this.readFloatsRange(name, 0, t.elementCount);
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
