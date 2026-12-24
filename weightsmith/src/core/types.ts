export type ModelFormat = 'gguf' | 'safetensors' | 'onnx' | 'npy' | 'wmap' | 'moex';

export enum GGMLType {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  // 4, 5 removed (Q4_2, Q4_3)
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  I8 = 24,
  I16 = 25,
  I32 = 26,
  I64 = 27,
  F64 = 28,
  IQ1_M = 29,
  BF16 = 30,
  TQ1_0 = 34,
  TQ2_0 = 35,
  MXFP4 = 39,
  NVFP4 = 40,
  Q1_0 = 41,
  Q2_0 = 42,
  F8_E4M3 = 43,
}

export enum GGUFValueType {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
}

export interface GGMLTypeSpec {
  id: number;
  name: string;
  blockElements: number;
  bytesPerBlock: number;
  bpw: number;
  category: 'float' | 'int' | 'legacy_quant' | 'k_quant' | 'i_quant' | 'fp4_ternary' | 'removed' | 'unknown';
  supportsBitEdit: boolean;
  supportsBlockEdit: boolean;
  supportsRequantize: boolean;
}

export const GGML_TYPE_SPECS: Record<number, GGMLTypeSpec> = {
  [GGMLType.F32]: { id: 0, name: 'F32', blockElements: 1, bytesPerBlock: 4, bpw: 32, category: 'float', supportsBitEdit: true, supportsBlockEdit: false, supportsRequantize: true },
  [GGMLType.F16]: { id: 1, name: 'F16', blockElements: 1, bytesPerBlock: 2, bpw: 16, category: 'float', supportsBitEdit: true, supportsBlockEdit: false, supportsRequantize: true },
  [GGMLType.Q4_0]: { id: 2, name: 'Q4_0', blockElements: 32, bytesPerBlock: 18, bpw: 4.5, category: 'legacy_quant', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.Q4_1]: { id: 3, name: 'Q4_1', blockElements: 32, bytesPerBlock: 20, bpw: 5.0, category: 'legacy_quant', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  4: { id: 4, name: 'Q4_2 (removed)', blockElements: 0, bytesPerBlock: 0, bpw: 0, category: 'removed', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  5: { id: 5, name: 'Q4_3 (removed)', blockElements: 0, bytesPerBlock: 0, bpw: 0, category: 'removed', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.Q5_0]: { id: 6, name: 'Q5_0', blockElements: 32, bytesPerBlock: 22, bpw: 5.5, category: 'legacy_quant', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.Q5_1]: { id: 7, name: 'Q5_1', blockElements: 32, bytesPerBlock: 24, bpw: 6.0, category: 'legacy_quant', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.Q8_0]: { id: 8, name: 'Q8_0', blockElements: 32, bytesPerBlock: 34, bpw: 8.5, category: 'legacy_quant', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.Q8_1]: { id: 9, name: 'Q8_1', blockElements: 32, bytesPerBlock: 36, bpw: 9.0, category: 'legacy_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.Q2_K]: { id: 10, name: 'Q2_K', blockElements: 256, bytesPerBlock: 84, bpw: 2.625, category: 'k_quant', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.Q3_K]: { id: 11, name: 'Q3_K', blockElements: 256, bytesPerBlock: 110, bpw: 3.4375, category: 'k_quant', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.Q4_K]: { id: 12, name: 'Q4_K', blockElements: 256, bytesPerBlock: 144, bpw: 4.5, category: 'k_quant', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.Q5_K]: { id: 13, name: 'Q5_K', blockElements: 256, bytesPerBlock: 176, bpw: 5.5, category: 'k_quant', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.Q6_K]: { id: 14, name: 'Q6_K', blockElements: 256, bytesPerBlock: 210, bpw: 6.5625, category: 'k_quant', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.Q8_K]: { id: 15, name: 'Q8_K', blockElements: 256, bytesPerBlock: 292, bpw: 9.125, category: 'k_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.IQ2_XXS]: { id: 16, name: 'IQ2_XXS', blockElements: 256, bytesPerBlock: 66, bpw: 2.0625, category: 'i_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.IQ2_XS]: { id: 17, name: 'IQ2_XS', blockElements: 256, bytesPerBlock: 74, bpw: 2.3125, category: 'i_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.IQ3_XXS]: { id: 18, name: 'IQ3_XXS', blockElements: 256, bytesPerBlock: 98, bpw: 3.0625, category: 'i_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.IQ1_S]: { id: 19, name: 'IQ1_S', blockElements: 256, bytesPerBlock: 50, bpw: 1.5625, category: 'i_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.IQ4_NL]: { id: 20, name: 'IQ4_NL', blockElements: 32, bytesPerBlock: 18, bpw: 4.5, category: 'i_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.IQ3_S]: { id: 21, name: 'IQ3_S', blockElements: 256, bytesPerBlock: 110, bpw: 3.4375, category: 'i_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.IQ2_S]: { id: 22, name: 'IQ2_S', blockElements: 256, bytesPerBlock: 82, bpw: 2.5625, category: 'i_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.IQ4_XS]: { id: 23, name: 'IQ4_XS', blockElements: 256, bytesPerBlock: 136, bpw: 4.25, category: 'i_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.I8]: { id: 24, name: 'I8', blockElements: 1, bytesPerBlock: 1, bpw: 8, category: 'int', supportsBitEdit: true, supportsBlockEdit: false, supportsRequantize: true },
  [GGMLType.I16]: { id: 25, name: 'I16', blockElements: 1, bytesPerBlock: 2, bpw: 16, category: 'int', supportsBitEdit: true, supportsBlockEdit: false, supportsRequantize: true },
  [GGMLType.I32]: { id: 26, name: 'I32', blockElements: 1, bytesPerBlock: 4, bpw: 32, category: 'int', supportsBitEdit: true, supportsBlockEdit: false, supportsRequantize: true },
  [GGMLType.I64]: { id: 27, name: 'I64', blockElements: 1, bytesPerBlock: 8, bpw: 64, category: 'int', supportsBitEdit: true, supportsBlockEdit: false, supportsRequantize: true },
  [GGMLType.F64]: { id: 28, name: 'F64', blockElements: 1, bytesPerBlock: 8, bpw: 64, category: 'float', supportsBitEdit: true, supportsBlockEdit: false, supportsRequantize: true },
  [GGMLType.IQ1_M]: { id: 29, name: 'IQ1_M', blockElements: 256, bytesPerBlock: 56, bpw: 1.75, category: 'i_quant', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.BF16]: { id: 30, name: 'BF16', blockElements: 1, bytesPerBlock: 2, bpw: 16, category: 'float', supportsBitEdit: true, supportsBlockEdit: false, supportsRequantize: true },
  [GGMLType.TQ1_0]: { id: 34, name: 'TQ1_0', blockElements: 256, bytesPerBlock: 54, bpw: 1.6875, category: 'fp4_ternary', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.TQ2_0]: { id: 35, name: 'TQ2_0', blockElements: 256, bytesPerBlock: 66, bpw: 2.0625, category: 'fp4_ternary', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.MXFP4]: { id: 39, name: 'MXFP4', blockElements: 32, bytesPerBlock: 17, bpw: 4.25, category: 'fp4_ternary', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.NVFP4]: { id: 40, name: 'NVFP4', blockElements: 64, bytesPerBlock: 36, bpw: 4.5, category: 'fp4_ternary', supportsBitEdit: false, supportsBlockEdit: true, supportsRequantize: true },
  [GGMLType.Q1_0]: { id: 41, name: 'Q1_0', blockElements: 128, bytesPerBlock: 18, bpw: 1.125, category: 'fp4_ternary', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.Q2_0]: { id: 42, name: 'Q2_0', blockElements: 64, bytesPerBlock: 18, bpw: 2.25, category: 'fp4_ternary', supportsBitEdit: false, supportsBlockEdit: false, supportsRequantize: false },
  [GGMLType.F8_E4M3]: { id: 43, name: 'F8_E4M3', blockElements: 1, bytesPerBlock: 1, bpw: 8, category: 'float', supportsBitEdit: true, supportsBlockEdit: false, supportsRequantize: true },
};

export function getGGMLTypeSpec(typeId: number): GGMLTypeSpec {
  return (
    GGML_TYPE_SPECS[typeId] ?? {
      id: typeId,
      name: `UNKNOWN_${typeId}`,
      blockElements: 0,
      bytesPerBlock: 0,
      bpw: 0,
      category: 'unknown',
      supportsBitEdit: false,
      supportsBlockEdit: false,
      supportsRequantize: false,
    }
  );
}

export function dtypeNameToGGMLType(dtype: string): number | undefined {
  const upper = dtype.toUpperCase();
  for (const spec of Object.values(GGML_TYPE_SPECS)) {
    if (spec.name === upper) return spec.id;
  }
  return undefined;
}

/**
 * GGUF stores ne[0] as the fastest-varying (innermost) dimension,
 * exact reverse of NumPy / PyTorch row-major order.
 */
export function ggufNeToLogicalShape(ne: number[]): number[] {
  if (ne.length === 0) return [1];
  return [...ne].reverse();
}

export function logicalShapeToGgufNe(logicalShape: number[]): number[] {
  if (logicalShape.length === 0) return [1];
  return [...logicalShape].reverse();
}

export function computeElementCount(shape: number[]): number {
  if (shape.length === 0) return 0;
  return shape.reduce((acc, d) => acc * d, 1);
}

export function getMatrixDims(logicalShape: number[]): { rows: number; cols: number; outerDims: number[] } {
  if (logicalShape.length === 0) return { rows: 1, cols: 1, outerDims: [] };
  if (logicalShape.length === 1) return { rows: 1, cols: logicalShape[0], outerDims: [] };
  const cols = logicalShape[logicalShape.length - 1];
  const rows = logicalShape[logicalShape.length - 2];
  const outerDims = logicalShape.slice(0, logicalShape.length - 2);
  return { rows, cols, outerDims };
}

export function inferTensorLayerAndRole(name: string): { layerIndex: number | null; role: string; group: string } {
  const blkMatch = name.match(/(?:blk|layers|h|block)\.(\d+)\.(.+)/i);
  if (blkMatch) {
    const layerIndex = parseInt(blkMatch[1], 10);
    const tail = blkMatch[2].replace(/\.(weight|bias)$/i, '');
    let role = tail;
    if (/attn_q_norm|q_norm/i.test(tail)) role = 'attn_q_norm';
    else if (/attn_k_norm|k_norm/i.test(tail)) role = 'attn_k_norm';
    else if (/attn_norm|input_layernorm/i.test(tail)) role = 'attn_norm';
    else if (/ffn_norm|post_attention_layernorm/i.test(tail)) role = 'ffn_norm';
    else if (/ffn_gate_inp|mlp\.gate(?:\.|$)|router/i.test(tail)) role = 'ffn_router';
    else if (/attn_q|q_proj/i.test(tail)) role = 'attn_q';
    else if (/attn_k|k_proj/i.test(tail)) role = 'attn_k';
    else if (/attn_v|v_proj/i.test(tail)) role = 'attn_v';
    else if (/attn_output|o_proj/i.test(tail)) role = 'attn_output';
    else if (/ffn_gate|gate_proj/i.test(tail)) role = 'ffn_gate';
    else if (/ffn_up|up_proj|fc1/i.test(tail)) role = 'ffn_up';
    else if (/ffn_down|down_proj|fc2/i.test(tail)) role = 'ffn_down';
    return { layerIndex, role, group: `blk.${layerIndex}` };
  }
  if (/token_embd|embed_tokens|patch_embed|wte/i.test(name)) {
    return { layerIndex: -1, role: 'embedding', group: 'Embedding' };
  }
  if (/output_norm|final_norm|ln_f/i.test(name)) {
    return { layerIndex: 9998, role: 'output_norm', group: 'Output Head' };
  }
  if (/^(output|lm_head|head|classifier)/i.test(name)) {
    return { layerIndex: 9999, role: 'output', group: 'Output Head' };
  }
  const parts = name.split('.');
  return {
    layerIndex: null,
    role: parts[parts.length - 1] || name,
    group: parts.length > 1 ? parts[0] : 'Root',
  };
}

export interface MetadataEntry {
  key: string;
  valueType: string; // e.g. 'STRING', 'UINT32', 'FLOAT32', 'BOOL', 'ARRAY', etc.
  ggufTypeId?: number;
  arrayElemTypeId?: number;
  value: string | number | boolean | (string | number | boolean)[];
  originalValue?: string | number | boolean | (string | number | boolean)[];
  isModified?: boolean;
  isAdded?: boolean;
  isDeleted?: boolean;
}

export interface ByteMapSegment {
  id: string;
  label: string;
  kind: 'header' | 'metadata' | 'tensor_table' | 'padding' | 'tensor';
  byteOffset: number;
  byteLength: number;
  tensorName?: string;
  dtype?: string;
}

export interface WmapTileData {
  rows: number;
  cols: number;
  absMax: Float32Array;
  signedMean: Float32Array;
  stdDev: Float32Array;
  minVal: number;
  maxVal: number;
}

export interface TensorStats {
  count: number;
  min: number;
  max: number;
  mean: number;
  std: number;
  rms: number;
  l1Norm: number;
  l2Norm: number;
  zeroCount: number;
  sparsity: number;
  nanCount: number;
  infCount: number;
  quantiles: {
    p1: number;
    p5: number;
    p50: number;
    p95: number;
    p99: number;
  };
  histMin: number;
  histMax: number;
  histBins: number[];
  baselineBins?: number[];
  topOutliers: [number, number, number][]; // [row, col, value]
}

export interface ByteSliceSource {
  readonly name: string;
  readonly size: number;
  readSlice(start: number, end: number): Promise<Uint8Array>;
  sliceBlob?(start: number, end: number): Blob;
}

export function createFileByteSource(file: File): ByteSliceSource {
  return {
    name: file.name,
    size: file.size,
    async readSlice(start: number, end: number): Promise<Uint8Array> {
      const clampedStart = Math.max(0, Math.min(file.size, start));
      const clampedEnd = Math.max(clampedStart, Math.min(file.size, end));
      const buf = await file.slice(clampedStart, clampedEnd).arrayBuffer();
      return new Uint8Array(buf);
    },
    sliceBlob(start: number, end: number): Blob {
      const clampedStart = Math.max(0, Math.min(file.size, start));
      const clampedEnd = Math.max(clampedStart, Math.min(file.size, end));
      return file.slice(clampedStart, clampedEnd);
    },
  };
}

export function createMemoryByteSource(bytes: Uint8Array, name: string): ByteSliceSource {
  return {
    name,
    size: bytes.byteLength,
    async readSlice(start: number, end: number): Promise<Uint8Array> {
      const clampedStart = Math.max(0, Math.min(bytes.byteLength, start));
      const clampedEnd = Math.max(clampedStart, Math.min(bytes.byteLength, end));
      return bytes.slice(clampedStart, clampedEnd);
    },
    sliceBlob(start: number, end: number): Blob {
      const clampedStart = Math.max(0, Math.min(bytes.byteLength, start));
      const clampedEnd = Math.max(clampedStart, Math.min(bytes.byteLength, end));
      const slice = bytes.slice(clampedStart, clampedEnd);
      return new Blob([slice.buffer]);
    },
  };
}

export function createBlobByteSource(blob: Blob, name: string): ByteSliceSource {
  return {
    name,
    size: blob.size,
    async readSlice(start: number, end: number): Promise<Uint8Array> {
      const clampedStart = Math.max(0, Math.min(blob.size, start));
      const clampedEnd = Math.max(clampedStart, Math.min(blob.size, end));
      const buf = await blob.slice(clampedStart, clampedEnd).arrayBuffer();
      return new Uint8Array(buf);
    },
    sliceBlob(start: number, end: number): Blob {
      const clampedStart = Math.max(0, Math.min(blob.size, start));
      const clampedEnd = Math.max(clampedStart, Math.min(blob.size, end));
      return blob.slice(clampedStart, clampedEnd);
    },
  };
}

export type CompositeByteSegment =
  | { kind: 'bytes'; bytes: Uint8Array }
  | { kind: 'zeros'; length: number }
  | { kind: 'slice'; source: ByteSliceSource; start: number; length: number };

/**
 * Virtual zero-copy composite ByteSliceSource combining modified buffers, padding,
 * and untouched disk slices without allocating a contiguous multi-GB ArrayBuffer.
 */
export function createCompositeByteSource(segments: CompositeByteSegment[], name: string): ByteSliceSource {
  const offsets: number[] = [];
  let total = 0;
  for (const seg of segments) {
    offsets.push(total);
    total += seg.kind === 'bytes' ? seg.bytes.byteLength : seg.length;
  }

  return {
    name,
    size: total,
    async readSlice(start: number, end: number): Promise<Uint8Array> {
      const s = Math.max(0, Math.min(total, start));
      const e = Math.max(s, Math.min(total, end));
      const len = e - s;
      const out = new Uint8Array(len);
      if (len === 0) return out;

      // Binary search first segment containing s
      let lo = 0;
      let hi = segments.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (offsets[mid] <= s) lo = mid;
        else hi = mid - 1;
      }

      let writePos = 0;
      let cursor = s;
      for (let i = lo; i < segments.length && cursor < e; i++) {
        const seg = segments[i];
        const segStart = offsets[i];
        const segLen = seg.kind === 'bytes' ? seg.bytes.byteLength : seg.length;
        const segEnd = segStart + segLen;
        if (segEnd <= cursor) continue;
        const localStart = cursor - segStart;
        const take = Math.min(e - cursor, segLen - localStart);

        if (seg.kind === 'bytes') {
          out.set(seg.bytes.subarray(localStart, localStart + take), writePos);
        } else if (seg.kind === 'slice') {
          const chunk = await seg.source.readSlice(seg.start + localStart, seg.start + localStart + take);
          out.set(chunk.subarray(0, take), writePos);
        }
        // 'zeros' already zero-initialized in out
        writePos += take;
        cursor += take;
      }
      return out;
    },
  };
}

export interface TensorRecord {
  name: string;
  dtype: string;
  ggmlTypeId?: number;
  physicalShape: number[]; // GGUF ne[] or native shape
  logicalShape: number[]; // Row-major [..., rows, cols]
  elementCount: number;
  byteOffset: number; // Absolute file byte offset for raw data
  relativeOffset: number; // Offset within data section
  byteLength: number;
  layerIndex: number | null;
  role: string;
  group: string;
  isRawOnly: boolean;
  rawBytes?: Uint8Array;
  source?: ByteSliceSource;
  sourceShardName?: string;
  isDiskBacked?: boolean;
  previewBytes?: Uint8Array;
  previewRms?: number;
  wmapTile?: WmapTileData;
  wmapStats?: TensorStats;
}

export interface GraphNode {
  id: string;
  label: string;
  opType: string;
  group: string;
  layerIndex: number | null;
  tensorNames: string[];
  paramCount: number;
  x: number;
  y: number;
}

export interface GraphEdge {
  from: string;
  to: string;
  label?: string;
}

export interface UnifiedModel {
  id: string;
  fileName: string;
  format: ModelFormat;
  formatVersion: string;
  byteSize: number;
  arch: string;
  alignment: number;
  endianness: 'le' | 'be';
  isReadOnly: boolean;
  warnings: string[];
  layoutFlags: string[];
  metadata: MetadataEntry[];
  tensors: TensorRecord[];
  byteMapSegments: ByteMapSegment[];
  graph: {
    nodes: GraphNode[];
    edges: GraphEdge[];
  };
  totalParams: number;
  isDiskBacked?: boolean;
  sourceFiles?: { name: string; size: number; source: ByteSliceSource }[];
  dataSectionOffset?: number;
  rawSource?: {
    onnxUnknownFields?: Uint8Array[];
    onnxNodesRaw?: Uint8Array[];
    onnxGraphUnknownFields?: Uint8Array[];
    onnxGraphName?: string;
    onnxMeta?: {
      irVersion?: number;
      producerName?: string;
      producerVersion?: string;
      domain?: string;
      modelVersion?: number;
      docString?: string;
    };
  };
}

export interface SliceRegion {
  rowStart: number;
  rowEnd: number; // inclusive
  colStart: number;
  colEnd: number; // inclusive
  outerIndex: number;
}

export type EditModeKind =
  | 'binary_bit'
  | 'binary_bytes'
  | 'float_op'
  | 'ablation'
  | 'gradient_step'
  | 'promote_dtype'
  | 'merge'
  | 'meta_kv'
  | 'moe_edit'
  | 'moe_paste';

export interface JournalEntry {
  id: string;
  seq: number;
  timestamp: number;
  tensorName: string;
  editMode: EditModeKind;
  summary: string;
  affectedCount: number;
  maxAbsDelta: number;
  hasNonFinite: boolean;
  beforeFloat?: Float32Array;
  afterFloat?: Float32Array;
  beforeRaw?: Uint8Array;
  afterRaw?: Uint8Array;
  beforePromotedDtype?: string | null;
  afterPromotedDtype?: string | null;
  beforeMetadata?: MetadataEntry[];
  afterMetadata?: MetadataEntry[];
  beforeExpertSlices?: Map<string, Uint8Array | undefined>;
  afterExpertSlices?: Map<string, Uint8Array | undefined>;
  beforeLayerOverrides?: Map<string, CompositeByteSegment[] | undefined>;
  afterLayerOverrides?: Map<string, CompositeByteSegment[] | undefined>;
  beforeModifiedExperts?: Map<string, 'edited' | 'pasted' | 'ablated' | 'cross_arch_mixed' | undefined>;
  afterModifiedExperts?: Map<string, 'edited' | 'pasted' | 'ablated' | 'cross_arch_mixed' | undefined>;
}

export interface IEEE754BitBreakdown {
  dtype: string;
  totalBits: number;
  signBits: number[];
  exponentBits: number[];
  mantissaBits: number[];
  rawHex: string;
  decodedValue: number;
  isNaN: boolean;
  isInf: boolean;
  isSubnormal: boolean;
  rawBytes: Uint8Array;
}

export interface BlockField {
  id: string;
  name: string;
  kind: 'scale' | 'min' | 'scales_packed' | 'high_bits' | 'nibble' | 'quant_i8' | 'raw_byte';
  byteOffsetInBlock: number;
  bitOffsetInByte?: number;
  bitLength: number;
  rawHex: string;
  decodedValue: number;
  editable: boolean;
  affectsSingleElement: boolean;
  elementIndexInBlock?: number;
}

export interface BlockInspectionResult {
  tensorName: string;
  dtype: string;
  row: number;
  col: number;
  flatIndex: number;
  physicalByteOffset: number;
  blockIndex: number;
  indexInBlock: number;
  blockElements: number;
  blockByteLength: number;
  blockBytes: Uint8Array;
  blockBytesHex: string;
  decodedValue: number;
  fields: BlockField[];
  blastRadiusCoords: [number, number][];
}

export interface DiffTensorSummary {
  name: string;
  shape: number[];
  dtypeA: string;
  dtypeB: string;
  cosineSimilarity: number;
  l2Delta: number;
  meanAbsDiff: number;
  maxAbsDiff: number;
  rmsA: number;
  rmsB: number;
  layerIndex: number | null;
  role: string;
}

export interface VerificationReport {
  passed: boolean;
  format: ModelFormat;
  exportedBytes: number;
  isStreamingExport?: boolean;
  sampledUntouchedCount?: number;
  invariantChecks: { name: string; passed: boolean; detail: string }[];
  untouchedTensorCount: number;
  verifiedUntouchedCount: number;
  modifiedTensorCount: number;
  hasNonFiniteBlocked: boolean;
  tensorDigests: {
    name: string;
    status: 'untouched_verified' | 'modified' | 'promoted' | 'mismatch';
    sha256Before: string;
    sha256After: string;
  }[];
}
