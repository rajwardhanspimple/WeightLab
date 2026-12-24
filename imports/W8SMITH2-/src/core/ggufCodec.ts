import {
  ByteMapSegment,
  ByteSliceSource,
  computeElementCount,
  dtypeNameToGGMLType,
  getGGMLTypeSpec,
  GGMLType,
  ggufNeToLogicalShape,
  GGUFValueType,
  GraphEdge,
  GraphNode,
  inferTensorLayerAndRole,
  logicalShapeToGgufNe,
  MetadataEntry,
  TensorRecord,
  UnifiedModel,
} from './types';

const TEXT_DECODER = new TextDecoder('utf-8');
const TEXT_ENCODER = new TextEncoder();

export const GGUF_VALUE_TYPE_NAMES: Record<number, string> = {
  [GGUFValueType.UINT8]: 'UINT8',
  [GGUFValueType.INT8]: 'INT8',
  [GGUFValueType.UINT16]: 'UINT16',
  [GGUFValueType.INT16]: 'INT16',
  [GGUFValueType.UINT32]: 'UINT32',
  [GGUFValueType.INT32]: 'INT32',
  [GGUFValueType.FLOAT32]: 'FLOAT32',
  [GGUFValueType.BOOL]: 'BOOL',
  [GGUFValueType.STRING]: 'STRING',
  [GGUFValueType.ARRAY]: 'ARRAY',
  [GGUFValueType.UINT64]: 'UINT64',
  [GGUFValueType.INT64]: 'INT64',
  [GGUFValueType.FLOAT64]: 'FLOAT64',
};

export function isPowerOfTwo(n: number): boolean {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

class HeaderEOFError extends Error {
  constructor(msg: string) {
    super(msg);
    this.name = 'HeaderEOFError';
  }
}

class BinaryReader {
  offset = 0;
  readonly dv: DataView;
  readonly bytes: Uint8Array;
  readonly littleEndian: boolean;

  constructor(bytes: Uint8Array, littleEndian = true) {
    this.bytes = bytes;
    this.dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.littleEndian = littleEndian;
  }

  ensure(n: number) {
    if (this.offset + n > this.bytes.byteLength) {
      throw new HeaderEOFError(`Unexpected EOF while reading ${n} bytes at offset ${this.offset}`);
    }
  }

  u8(): number {
    this.ensure(1);
    return this.bytes[this.offset++];
  }

  i8(): number {
    this.ensure(1);
    const v = this.dv.getInt8(this.offset);
    this.offset += 1;
    return v;
  }

  u16(): number {
    this.ensure(2);
    const v = this.dv.getUint16(this.offset, this.littleEndian);
    this.offset += 2;
    return v;
  }

  i16(): number {
    this.ensure(2);
    const v = this.dv.getInt16(this.offset, this.littleEndian);
    this.offset += 2;
    return v;
  }

  u32(): number {
    this.ensure(4);
    const v = this.dv.getUint32(this.offset, this.littleEndian);
    this.offset += 4;
    return v;
  }

  i32(): number {
    this.ensure(4);
    const v = this.dv.getInt32(this.offset, this.littleEndian);
    this.offset += 4;
    return v;
  }

  u64(): number {
    this.ensure(8);
    const v = this.dv.getBigUint64(this.offset, this.littleEndian);
    this.offset += 8;
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new Error(`GGUF uint64 value ${v.toString()} exceeds safe bounds`);
    }
    return Number(v);
  }

  i64(): number {
    this.ensure(8);
    const v = this.dv.getBigInt64(this.offset, this.littleEndian);
    this.offset += 8;
    return Number(v);
  }

  f32(): number {
    this.ensure(4);
    const v = this.dv.getFloat32(this.offset, this.littleEndian);
    this.offset += 4;
    return v;
  }

  f64(): number {
    this.ensure(8);
    const v = this.dv.getFloat64(this.offset, this.littleEndian);
    this.offset += 8;
    return v;
  }

  str(): string {
    const len = this.u64();
    if (len > this.bytes.byteLength - this.offset) {
      if (len <= 64 * 1024 * 1024) {
        throw new HeaderEOFError(`String length ${len} exceeds current header buffer at offset ${this.offset}`);
      }
      throw new Error(`Invalid GGUF string length ${len} at offset ${this.offset}`);
    }
    const slice = this.bytes.subarray(this.offset, this.offset + len);
    this.offset += len;
    return TEXT_DECODER.decode(slice);
  }
}

function readGGUFValue(
  reader: BinaryReader,
  valType: number,
  depth = 0,
): { value: string | number | boolean | (string | number | boolean)[]; arrayElemTypeId?: number } {
  switch (valType) {
    case GGUFValueType.UINT8:
      return { value: reader.u8() };
    case GGUFValueType.INT8:
      return { value: reader.i8() };
    case GGUFValueType.UINT16:
      return { value: reader.u16() };
    case GGUFValueType.INT16:
      return { value: reader.i16() };
    case GGUFValueType.UINT32:
      return { value: reader.u32() };
    case GGUFValueType.INT32:
      return { value: reader.i32() };
    case GGUFValueType.FLOAT32:
      return { value: reader.f32() };
    case GGUFValueType.BOOL:
      return { value: reader.u8() !== 0 };
    case GGUFValueType.STRING:
      return { value: reader.str() };
    case GGUFValueType.UINT64:
      return { value: reader.u64() };
    case GGUFValueType.INT64:
      return { value: reader.i64() };
    case GGUFValueType.FLOAT64:
      return { value: reader.f64() };
    case GGUFValueType.ARRAY: {
      if (depth > 0) {
        throw new Error('Nested GGUF ARRAY rejected per ggml C-reader invariant (invalid GGUF type 9)');
      }
      const elemType = reader.u32();
      if (elemType === GGUFValueType.ARRAY) {
        throw new Error('Nested GGUF ARRAY rejected per ggml C-reader invariant (invalid GGUF type 9)');
      }
      const count = reader.u64();
      if (count > 4_000_000) {
        throw new Error(`GGUF array count ${count} exceeds safe parse budget`);
      }
      const items: (string | number | boolean)[] = [];
      for (let i = 0; i < count; i++) {
        const res = readGGUFValue(reader, elemType, depth + 1);
        items.push(res.value as string | number | boolean);
      }
      return { value: items, arrayElemTypeId: elemType };
    }
    default:
      throw new Error(`Unknown GGUF metadata value type: ${valType}`);
  }
}

export function buildInferredArchitectureGraph(tensors: TensorRecord[]): { nodes: GraphNode[]; edges: GraphEdge[] } {
  const groups = new Map<string, { label: string; layerIndex: number | null; tensorNames: string[]; paramCount: number }>();

  for (const t of tensors) {
    let key = t.group;
    let label = t.group;
    if (t.layerIndex !== null && t.layerIndex >= 0 && t.layerIndex < 9000) {
      const isAttn = t.role.startsWith('attn');
      key = `blk.${t.layerIndex}.${isAttn ? 'attn' : 'ffn'}`;
      label = `Block ${t.layerIndex} · ${isAttn ? 'Attention' : 'FFN / MLP'}`;
    } else if (t.role === 'embedding') {
      key = 'embedding';
      label = 'Token / Patch Embedding';
    } else if (t.role === 'output_norm') {
      key = 'output_norm';
      label = 'Output Normalization';
    } else if (t.role === 'output') {
      key = 'output_head';
      label = 'Output Projection Head';
    }

    const existing = groups.get(key);
    if (existing) {
      existing.tensorNames.push(t.name);
      existing.paramCount += t.elementCount;
    } else {
      groups.set(key, {
        label,
        layerIndex: t.layerIndex,
        tensorNames: [t.name],
        paramCount: t.elementCount,
      });
    }
  }

  const ordered = Array.from(groups.entries()).sort((a, b) => {
    const la = a[1].layerIndex ?? 5000;
    const lb = b[1].layerIndex ?? 5000;
    if (la !== lb) return la - lb;
    return a[0].localeCompare(b[0]);
  });

  const nodes: GraphNode[] = ordered.map(([id, info], idx) => {
    const col = idx % 2;
    const row = Math.floor(idx / 2);
    return {
      id,
      label: info.label,
      opType: id.includes('attn') ? 'MultiHeadAttention' : id.includes('ffn') ? 'SwiGLU / MLP' : id.includes('embed') ? 'Embedding' : 'Linear / Norm',
      group: id.startsWith('blk.') ? id.split('.').slice(0, 2).join('.') : info.label,
      layerIndex: info.layerIndex,
      tensorNames: info.tensorNames,
      paramCount: info.paramCount,
      x: 100 + col * 320,
      y: 60 + row * 116,
    };
  });

  const edges: GraphEdge[] = [];
  for (let i = 0; i < nodes.length - 1; i++) {
    edges.push({
      from: nodes[i].id,
      to: nodes[i + 1].id,
    });
  }

  return { nodes, edges };
}

function parseGGUFInternal(
  headerBytes: Uint8Array,
  totalFileSize: number,
  fileName: string,
  source?: ByteSliceSource,
): UnifiedModel {
  if (headerBytes.byteLength < 24) {
    throw new Error('File too small to be a valid GGUF container (< 24 bytes)');
  }

  // Magic "GGUF" = 0x47 0x47 0x55 0x46
  if (headerBytes[0] !== 0x47 || headerBytes[1] !== 0x47 || headerBytes[2] !== 0x55 || headerBytes[3] !== 0x46) {
    throw new Error('Invalid GGUF magic header (expected "GGUF")');
  }

  const dv = new DataView(headerBytes.buffer, headerBytes.byteOffset, headerBytes.byteLength);
  let rawVersion = dv.getUint32(4, true);
  let littleEndian = true;
  const warnings: string[] = [];

  // Big-endian heuristic matching gguf-py (#3957)
  if ((rawVersion & 0xffff) === 0 && rawVersion !== 0) {
    const swapped = dv.getUint32(4, false);
    if (swapped === 2 || swapped === 3) {
      littleEndian = false;
      rawVersion = swapped;
      warnings.push(
        'Big-endian GGUF detected (read-only mode): tensor payloads cannot be safely decoded or re-encoded with little-endian block decoders.',
      );
    }
  }

  if (rawVersion !== 2 && rawVersion !== 3) {
    throw new Error(`Unsupported GGUF version ${rawVersion} (only v2 and v3 are supported; v1 is rejected).`);
  }

  const reader = new BinaryReader(headerBytes, littleEndian);
  reader.offset = 8;
  const tensorCount = reader.u64();
  const metadataKvCount = reader.u64();

  if (tensorCount > 500_000 || metadataKvCount > 500_000) {
    throw new Error(`Implausible GGUF counts (tensors=${tensorCount}, kv=${metadataKvCount})`);
  }

  const byteMapSegments: ByteMapSegment[] = [
    { id: 'hdr', label: 'GGUF Header', kind: 'header', byteOffset: 0, byteLength: 24 },
  ];

  const metaStart = reader.offset;
  const metadata: MetadataEntry[] = [];
  let alignment = 32;
  let arch = 'transformer';
  const layoutFlags: string[] = [];

  for (let i = 0; i < metadataKvCount; i++) {
    const key = reader.str();
    const valType = reader.u32();
    const { value, arrayElemTypeId } = readGGUFValue(reader, valType);

    if (key === 'general.alignment') {
      if (valType !== GGUFValueType.UINT32 || typeof value !== 'number' || !isPowerOfTwo(value)) {
        throw new Error(
          `Invalid general.alignment (${String(value)}): must be UINT32 non-zero power of two per gguf.cpp`,
        );
      }
      alignment = value;
    }
    if (key === 'general.architecture' && typeof value === 'string') {
      arch = value;
    }
    if ((key === 'llama.tensor_data_layout' || key === 'falcon.tensor_data_layout') && typeof value === 'string') {
      layoutFlags.push(`${key}=${value}`);
      warnings.push(`Permuted tensor layout flagged: ${key}="${value}"`);
    }

    metadata.push({
      key,
      valueType: GGUF_VALUE_TYPE_NAMES[valType] ?? `TYPE_${valType}`,
      ggufTypeId: valType,
      arrayElemTypeId,
      value,
      originalValue: Array.isArray(value) ? [...value] : value,
    });
  }

  const metaEnd = reader.offset;
  if (metaEnd > metaStart) {
    byteMapSegments.push({
      id: 'meta',
      label: `Metadata KV (${metadata.length})`,
      kind: 'metadata',
      byteOffset: metaStart,
      byteLength: metaEnd - metaStart,
    });
  }

  const tableStart = reader.offset;
  interface RawTensorInfo {
    name: string;
    ne: number[];
    typeId: number;
    relOffset: number;
  }
  const rawInfos: RawTensorInfo[] = [];

  for (let i = 0; i < tensorCount; i++) {
    const name = reader.str();
    const nameBytes = TEXT_ENCODER.encode(name).byteLength;
    if (nameBytes > 64) {
      warnings.push(`Tensor "${name}" exceeds GGML_MAX_NAME (64 bytes).`);
    }
    const nDims = reader.u32();
    if (nDims > 8) {
      throw new Error(`Invalid tensor dimension count ${nDims} for "${name}"`);
    }
    const ne: number[] = [];
    for (let d = 0; d < nDims; d++) {
      ne.push(reader.u64());
    }
    const typeId = reader.u32();
    const relOffset = reader.u64();
    rawInfos.push({ name, ne, typeId, relOffset });
  }

  const tableEnd = reader.offset;
  if (tableEnd > tableStart) {
    byteMapSegments.push({
      id: 'tensor_table',
      label: `Tensor Info Table (${rawInfos.length})`,
      kind: 'tensor_table',
      byteOffset: tableStart,
      byteLength: tableEnd - tableStart,
    });
  }

  // Zero-tensor files are valid without trailing alignment padding
  const dataStart =
    tensorCount === 0
      ? tableEnd
      : Math.ceil(tableEnd / alignment) * alignment;

  if (dataStart > tableEnd && dataStart <= totalFileSize) {
    byteMapSegments.push({
      id: 'padding',
      label: `Alignment Padding (${alignment}B)`,
      kind: 'padding',
      byteOffset: tableEnd,
      byteLength: dataStart - tableEnd,
    });
  }

  // Sort copy by relOffset so unknown types can compute offset-delta length
  const sortedOffsets = [...rawInfos].sort((a, b) => a.relOffset - b.relOffset);
  const nextOffsetByName = new Map<string, number>();
  for (let i = 0; i < sortedOffsets.length; i++) {
    const cur = sortedOffsets[i];
    const nextOff = i + 1 < sortedOffsets.length ? sortedOffsets[i + 1].relOffset : Math.max(0, totalFileSize - dataStart);
    nextOffsetByName.set(cur.name, Math.max(0, nextOff - cur.relOffset));
  }

  const tensors: TensorRecord[] = [];
  let totalParams = 0;
  const isDiskBacked = Boolean(source);

  for (const info of rawInfos) {
    const spec = getGGMLTypeSpec(info.typeId);
    const logicalShape = ggufNeToLogicalShape(info.ne);
    const elementCount = computeElementCount(logicalShape);
    totalParams += elementCount;

    let byteLength = 0;
    let isRawOnly = false;

    if (spec.category === 'removed') {
      throw new Error(`Tensor "${info.name}" uses removed GGML type ${spec.name} (id=${info.typeId}).`);
    } else if (spec.category === 'unknown' || spec.bytesPerBlock === 0) {
      // Unknown future ggml_type fallback via offset delta
      byteLength = nextOffsetByName.get(info.name) ?? 0;
      isRawOnly = true;
      warnings.push(`Tensor "${info.name}" uses unknown ggml_type ${info.typeId}; opened in raw-only fallback mode.`);
    } else {
      if (info.ne.length > 0 && info.ne[0] % spec.blockElements !== 0) {
        warnings.push(`Tensor "${info.name}" ne[0]=${info.ne[0]} is not a multiple of block size ${spec.blockElements}.`);
      }
      const nBlocks = Math.ceil(elementCount / spec.blockElements);
      byteLength = nBlocks * spec.bytesPerBlock;
      if (
        spec.category === 'i_quant' ||
        spec.id === GGMLType.Q8_1 ||
        spec.id === GGMLType.Q8_K ||
        spec.id === GGMLType.TQ1_0 ||
        spec.id === GGMLType.TQ2_0 ||
        spec.id === GGMLType.Q1_0 ||
        spec.id === GGMLType.Q2_0
      ) {
        isRawOnly = true;
      }
    }

    const absOffset = dataStart + info.relOffset;
    // Strict CVE-2026-133610 OOB bounds check against full 64-bit file size
    if (absOffset < 0 || byteLength < 0 || absOffset + byteLength > totalFileSize) {
      throw new Error(
        `Out-of-bounds tensor "${info.name}": offset ${absOffset} + size ${byteLength} exceeds file size ${totalFileSize}`,
      );
    }

    const { layerIndex, role, group } = inferTensorLayerAndRole(info.name);
    const rawSlice = isDiskBacked ? undefined : headerBytes.slice(absOffset, absOffset + byteLength);

    tensors.push({
      name: info.name,
      dtype: spec.name,
      ggmlTypeId: info.typeId,
      physicalShape: info.ne,
      logicalShape,
      elementCount,
      byteOffset: absOffset,
      relativeOffset: info.relOffset,
      byteLength,
      layerIndex,
      role,
      group,
      isRawOnly,
      rawBytes: rawSlice,
      source,
      sourceShardName: source?.name,
      isDiskBacked,
    });

    byteMapSegments.push({
      id: `tensor_${info.name}`,
      label: info.name,
      kind: 'tensor',
      byteOffset: absOffset,
      byteLength,
      tensorName: info.name,
      dtype: spec.name,
    });
  }

  return {
    id: `gguf_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    fileName,
    format: 'gguf',
    formatVersion: `GGUF v${rawVersion}`,
    byteSize: totalFileSize,
    arch,
    alignment,
    endianness: littleEndian ? 'le' : 'be',
    isReadOnly: !littleEndian,
    warnings,
    layoutFlags,
    metadata,
    tensors,
    byteMapSegments,
    graph: buildInferredArchitectureGraph(tensors),
    totalParams,
    isDiskBacked,
    sourceFiles: source ? [{ name: fileName, size: totalFileSize, source }] : undefined,
    dataSectionOffset: dataStart,
  };
}

export function parseGGUF(buffer: ArrayBuffer | Uint8Array, fileName: string): UnifiedModel {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  return parseGGUFInternal(bytes, bytes.byteLength, fileName);
}

/**
 * Zero-RAM streaming GGUF v2/v3 parser for multi-GB LLMs (2 GB – 100 GB+).
 * Reads ONLY the header + metadata KV + tensor info table via ByteSliceSource.readSlice(),
 * never loading tensor payloads into RAM until inspected on demand.
 */
export async function parseGGUFStreaming(source: ByteSliceSource, fileName: string): Promise<UnifiedModel> {
  if (source.size < 24) {
    throw new Error('File too small to be a valid GGUF container (< 24 bytes)');
  }
  const MAX_HEADER_WINDOW = 128 * 1024 * 1024; // 128 MB cap (fits 256K+ vocab tokenizers comfortably)
  let windowBytes = Math.min(source.size, 64 * 1024); // Start with fast 64 KB header probe; doubles cleanly for large tokenizers

  while (true) {
    const headerSlice = await source.readSlice(0, windowBytes);
    try {
      return parseGGUFInternal(headerSlice, source.size, fileName, source);
    } catch (err) {
      if (err instanceof HeaderEOFError && windowBytes < source.size && windowBytes < MAX_HEADER_WINDOW) {
        windowBytes = Math.min(source.size, Math.min(MAX_HEADER_WINDOW, windowBytes * 2));
        continue;
      }
      throw err;
    }
  }
}

class BinaryWriter {
  private chunks: Uint8Array[] = [];
  totalLength = 0;

  push(bytes: Uint8Array) {
    this.chunks.push(bytes);
    this.totalLength += bytes.byteLength;
  }

  u8(v: number) {
    this.push(new Uint8Array([v & 0xff]));
  }

  i8(v: number) {
    const b = new Uint8Array(1);
    new DataView(b.buffer).setInt8(0, v);
    this.push(b);
  }

  u16(v: number) {
    const b = new Uint8Array(2);
    new DataView(b.buffer).setUint16(0, v, true);
    this.push(b);
  }

  i16(v: number) {
    const b = new Uint8Array(2);
    new DataView(b.buffer).setInt16(0, v, true);
    this.push(b);
  }

  u32(v: number) {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v >>> 0, true);
    this.push(b);
  }

  i32(v: number) {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setInt32(0, v | 0, true);
    this.push(b);
  }

  u64(v: number) {
    const b = new Uint8Array(8);
    const safe = Number.isFinite(v) ? Math.max(0, Math.floor(v)) : 0;
    new DataView(b.buffer).setBigUint64(0, BigInt(safe), true);
    this.push(b);
  }

  i64(v: number) {
    const b = new Uint8Array(8);
    const safe = Number.isFinite(v) ? Math.trunc(v) : 0;
    new DataView(b.buffer).setBigInt64(0, BigInt(safe), true);
    this.push(b);
  }

  f32(v: number) {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setFloat32(0, v, true);
    this.push(b);
  }

  f64(v: number) {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setFloat64(0, v, true);
    this.push(b);
  }

  str(s: string) {
    const encoded = TEXT_ENCODER.encode(s);
    this.u64(encoded.byteLength);
    this.push(encoded);
  }

  padTo(alignment: number) {
    const rem = this.totalLength % alignment;
    if (rem !== 0) {
      this.push(new Uint8Array(alignment - rem));
    }
  }

  toUint8Array(): Uint8Array {
    const out = new Uint8Array(this.totalLength);
    let pos = 0;
    for (const c of this.chunks) {
      out.set(c, pos);
      pos += c.byteLength;
    }
    return out;
  }
}

function writeGGUFValue(writer: BinaryWriter, valType: number, value: unknown, arrayElemTypeId?: number) {
  switch (valType) {
    case GGUFValueType.UINT8:
      writer.u8(Number(value));
      return;
    case GGUFValueType.INT8:
      writer.i8(Number(value));
      return;
    case GGUFValueType.UINT16:
      writer.u16(Number(value));
      return;
    case GGUFValueType.INT16:
      writer.i16(Number(value));
      return;
    case GGUFValueType.UINT32:
      writer.u32(Number(value));
      return;
    case GGUFValueType.INT32:
      writer.i32(Number(value));
      return;
    case GGUFValueType.FLOAT32:
      writer.f32(Number(value));
      return;
    case GGUFValueType.BOOL:
      writer.u8(value ? 1 : 0);
      return;
    case GGUFValueType.STRING:
      writer.str(String(value));
      return;
    case GGUFValueType.UINT64:
      writer.u64(Number(value));
      return;
    case GGUFValueType.INT64:
      writer.i64(Number(value));
      return;
    case GGUFValueType.FLOAT64:
      writer.f64(Number(value));
      return;
    case GGUFValueType.ARRAY: {
      if (!Array.isArray(value)) {
        throw new Error('GGUF ARRAY value must be an array');
      }
      const elemType = arrayElemTypeId ?? GGUFValueType.STRING;
      // Strict gguf.cpp invariant: NEVER emit nested arrays
      if (elemType === GGUFValueType.ARRAY || value.some((v) => Array.isArray(v))) {
        throw new Error('Cannot serialize nested GGUF ARRAY (forbidden by gguf.cpp)');
      }
      writer.u32(elemType);
      writer.u64(value.length);
      for (const item of value) {
        writeGGUFValue(writer, elemType, item);
      }
      return;
    }
    default:
      writer.str(String(value));
  }
}

export interface SerializableTensor {
  name: string;
  dtype: string;
  ggmlTypeId?: number;
  logicalShape: number[];
  rawBytes: Uint8Array;
}

export interface StreamingSerializableTensor {
  name: string;
  dtype: string;
  ggmlTypeId?: number;
  logicalShape: number[];
  byteLength: number;
  rawBytes?: Uint8Array;
  source?: ByteSliceSource;
  sourceByteOffset?: number;
}

export function buildGGUFHeaderBytes(
  metadata: MetadataEntry[],
  tensors: { name: string; dtype: string; ggmlTypeId?: number; logicalShape: number[]; byteLength: number }[],
  alignment = 32,
): {
  headerBytes: Uint8Array;
  alignment: number;
  tensorRelOffsets: number[];
  dataSectionOffset: number;
  totalBytes: number;
} {
  if (!isPowerOfTwo(alignment)) {
    throw new Error(`GGUF alignment (${alignment}) must be a non-zero power of two`);
  }

  const activeMeta = metadata.filter((m) => !m.isDeleted);
  for (const m of activeMeta) {
    if (m.key === 'general.alignment') {
      const n = Number(m.value);
      if (!isPowerOfTwo(n)) {
        throw new Error(`Invalid general.alignment=${m.value}; must be non-zero power of two`);
      }
      alignment = n;
    }
  }

  for (const t of tensors) {
    if (TEXT_ENCODER.encode(t.name).byteLength > 64) {
      throw new Error(`Tensor name "${t.name}" exceeds GGML_MAX_NAME (64 bytes)`);
    }
    const typeId = t.ggmlTypeId ?? dtypeNameToGGMLType(t.dtype) ?? GGMLType.F32;
    const spec = getGGMLTypeSpec(typeId);
    if (spec.blockElements > 0 && spec.bytesPerBlock > 0) {
      const elemCount = t.logicalShape.reduce((acc, d) => acc * d, 1);
      const expectedBytes = Math.ceil(elemCount / spec.blockElements) * spec.bytesPerBlock;
      if (t.byteLength !== expectedBytes) {
        throw new Error(
          `GGUF tensor "${t.name}" (${spec.name}, shape [${t.logicalShape.join('×')}]) byteLength=${t.byteLength} does not match expected ${expectedBytes} bytes`,
        );
      }
    }
  }

  const writer = new BinaryWriter();
  writer.push(new Uint8Array([0x47, 0x47, 0x55, 0x46]));
  writer.u32(3);
  writer.u64(tensors.length);
  writer.u64(activeMeta.length);

  for (const m of activeMeta) {
    writer.str(m.key);
    let typeId = m.ggufTypeId;
    if (typeId === undefined) {
      const vt = (m.valueType || '').toUpperCase();
      if (m.key === 'general.alignment') typeId = GGUFValueType.UINT32;
      else if (vt === 'UINT8') typeId = GGUFValueType.UINT8;
      else if (vt === 'INT8') typeId = GGUFValueType.INT8;
      else if (vt === 'UINT16') typeId = GGUFValueType.UINT16;
      else if (vt === 'INT16') typeId = GGUFValueType.INT16;
      else if (vt === 'UINT32') typeId = GGUFValueType.UINT32;
      else if (vt === 'INT32') typeId = GGUFValueType.INT32;
      else if (vt === 'UINT64') typeId = GGUFValueType.UINT64;
      else if (vt === 'INT64') typeId = GGUFValueType.INT64;
      else if (vt === 'FLOAT32') typeId = GGUFValueType.FLOAT32;
      else if (vt === 'FLOAT64') typeId = GGUFValueType.FLOAT64;
      else if (vt === 'BOOL') typeId = GGUFValueType.BOOL;
      else if (vt === 'ARRAY') typeId = GGUFValueType.ARRAY;
      else typeId = GGUFValueType.STRING;
    }
    writer.u32(typeId);
    writeGGUFValue(writer, typeId, m.value, m.arrayElemTypeId);
  }

  let currentRelOffset = 0;
  const tensorRelOffsets: number[] = [];
  for (const t of tensors) {
    const alignedOff = Math.ceil(currentRelOffset / alignment) * alignment;
    tensorRelOffsets.push(alignedOff);
    currentRelOffset = alignedOff + t.byteLength;
  }

  for (let i = 0; i < tensors.length; i++) {
    const t = tensors[i];
    writer.str(t.name);
    const ne = logicalShapeToGgufNe(t.logicalShape);
    writer.u32(ne.length);
    for (const d of ne) writer.u64(d);
    const typeId = t.ggmlTypeId ?? dtypeNameToGGMLType(t.dtype) ?? GGMLType.F32;
    writer.u32(typeId);
    writer.u64(tensorRelOffsets[i]);
  }

  if (tensors.length > 0) {
    writer.padTo(alignment);
  }

  const headerBytes = writer.toUint8Array();
  const dataSectionOffset = headerBytes.byteLength;
  const totalBytes = dataSectionOffset + currentRelOffset;
  return { headerBytes, alignment, tensorRelOffsets, dataSectionOffset, totalBytes };
}

/**
 * Zero-RAM multi-GB GGUF streaming serializer:
 * emits BlobPart[] combining newly written header + patched tensors with zero-copy File.slice() references!
 */
export function serializeGGUFStreamingParts(
  metadata: MetadataEntry[],
  tensors: StreamingSerializableTensor[],
  alignment = 32,
): {
  headerBytes: Uint8Array;
  parts: BlobPart[];
  totalBytes: number;
  dataSectionOffset: number;
} {
  const { headerBytes, tensorRelOffsets, dataSectionOffset, totalBytes } = buildGGUFHeaderBytes(
    metadata,
    tensors,
    alignment,
  );

  const parts: BlobPart[] = [];
  const headerCopy = new Uint8Array(headerBytes.byteLength);
  headerCopy.set(headerBytes);
  parts.push(headerCopy.buffer);

  let cursor = dataSectionOffset;
  for (let i = 0; i < tensors.length; i++) {
    const t = tensors[i];
    const targetPos = dataSectionOffset + tensorRelOffsets[i];
    if (targetPos > cursor) {
      parts.push(new Uint8Array(targetPos - cursor).buffer);
      cursor = targetPos;
    }
    if (t.rawBytes) {
      const copy = new Uint8Array(t.rawBytes.byteLength);
      copy.set(t.rawBytes);
      parts.push(copy.buffer);
    } else if (t.source && t.source.sliceBlob && t.sourceByteOffset !== undefined) {
      parts.push(t.source.sliceBlob(t.sourceByteOffset, t.sourceByteOffset + t.byteLength));
    } else {
      throw new Error(`Missing rawBytes or ByteSliceSource for tensor "${t.name}"`);
    }
    cursor += t.byteLength;
  }

  return { headerBytes, parts, totalBytes, dataSectionOffset };
}

export function serializeGGUF(
  metadata: MetadataEntry[],
  tensors: SerializableTensor[],
  alignment = 32,
): Uint8Array {
  const { headerBytes, tensorRelOffsets, dataSectionOffset, totalBytes } = buildGGUFHeaderBytes(
    metadata,
    tensors.map((t) => ({
      name: t.name,
      dtype: t.dtype,
      ggmlTypeId: t.ggmlTypeId,
      logicalShape: t.logicalShape,
      byteLength: t.rawBytes.byteLength,
    })),
    alignment,
  );

  const out = new Uint8Array(totalBytes);
  out.set(headerBytes, 0);
  for (let i = 0; i < tensors.length; i++) {
    out.set(tensors[i].rawBytes, dataSectionOffset + tensorRelOffsets[i]);
  }
  return out;
}
