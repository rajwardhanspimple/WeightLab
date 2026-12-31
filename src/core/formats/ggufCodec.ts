import { buildStoredAtlasGraph } from "../storage/storageTopology.js";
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
} from '../types';

// A length-delimited string has no transport BOM. U+FEFF is literal content.
const TEXT_DECODER = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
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

  integer64Value(signed: boolean): number | string {
    this.ensure(8);
    const v = signed ? this.dv.getBigInt64(this.offset, this.littleEndian) : this.dv.getBigUint64(this.offset, this.littleEndian);
    this.offset += 8;
    // Metadata values can exceed the safe integer range; decimal strings retain every bit.
    return v >= BigInt(Number.MIN_SAFE_INTEGER) && v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v.toString();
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
      return { value: reader.integer64Value(false) };
    case GGUFValueType.INT64:
      return { value: reader.integer64Value(true) };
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

export function buildInferredArchitectureGraph(tensors: TensorRecord[]): { nodes: GraphNode[]; edges: GraphEdge[]; evidence: "stored-name-scope" } {
  return buildStoredAtlasGraph(tensors);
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
  const metadataKeys = new Set<string>();
  let alignment = 32;
  let arch = 'transformer';
  const layoutFlags: string[] = [];

  for (let i = 0; i < metadataKvCount; i++) {
    const key = reader.str();
    if (metadataKeys.has(key)) throw new Error('Duplicate GGUF metadata key: '+key);
    metadataKeys.add(key);
    const valType = reader.u32();
    const valueStart = reader.offset;
    const { value, arrayElemTypeId } = readGGUFValue(reader, valType);
    const ggufOriginalWire = littleEndian ? { typeId: valType, arrayElemTypeId, bytes: headerBytes.slice(valueStart, reader.offset) } : undefined;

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
      ggufOriginalWire,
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
  const tensorNames = new Set<string>();

  for (let i = 0; i < tensorCount; i++) {
    const name = reader.str();
    if (tensorNames.has(name)) throw Error('Duplicate GGUF tensor: ' + name);
    tensorNames.add(name);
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
    if (!Number.isSafeInteger(elementCount)) throw Error('Unsafe GGUF element count for ' + info.name);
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

    if (byteLength > (nextOffsetByName.get(info.name) ?? 0) && info.relOffset + byteLength <= totalFileSize - dataStart) {
      throw Error('Overlapping GGUF tensor data: ' + info.name);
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

  integer64(v: bigint, signed: boolean) {
    const b = new Uint8Array(8);
    const dv = new DataView(b.buffer);
    if (signed) dv.setBigInt64(0, v, true); else dv.setBigUint64(0, v, true);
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
    if (TEXT_DECODER.decode(encoded) !== s) throw new Error("GGUF string contains an unpaired UTF-16 surrogate");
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

type GGUFMetaValue = MetadataEntry['value'];

export function equalGGUFMetadataValue(a: GGUFMetaValue | undefined, b: GGUFMetaValue | undefined): boolean {
  if (Array.isArray(a) || Array.isArray(b)) return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v,i)=>Object.is(v,b[i]));
  return Object.is(a,b);
}

export function ggufMetadataType(m: MetadataEntry): number {
  if (m.ggufTypeId !== undefined) return m.ggufTypeId;
  if (m.key === 'general.alignment') return GGUFValueType.UINT32;
  const vt = (m.valueType || '').toUpperCase();
  const found=Object.entries(GGUF_VALUE_TYPE_NAMES).find(([,name])=>name===vt);
  return found?Number(found[0]):GGUFValueType.STRING;
}

function exactInteger(value: unknown, signed: boolean, bits: number): bigint {
  if (!(typeof value === 'number' && Number.isSafeInteger(value)) && !(typeof value === 'string' && /^-?\d+$/.test(value))) {
    throw new Error('GGUF integer metadata requires an exact integer');
  }
  const v = BigInt(value as number | string);
  const limit = 1n << BigInt(signed ? bits-1 : bits);
  if (v < (signed ? -limit : 0n) || v >= limit) throw new Error('GGUF integer metadata out of range');
  return v;
}

/** Canonical decoded value for an intentional edit; notably F32 rounds once and 64-bit integers retain exact decimal form. */
export function normalizedGGUFMetadataValue(type: number, value: unknown, arrayElemTypeId?: number): GGUFMetaValue {
  switch (type) {
    case GGUFValueType.UINT8: return Number(exactInteger(value,false,8));
    case GGUFValueType.INT8: return Number(exactInteger(value,true,8));
    case GGUFValueType.UINT16: return Number(exactInteger(value,false,16));
    case GGUFValueType.INT16: return Number(exactInteger(value,true,16));
    case GGUFValueType.UINT32: return Number(exactInteger(value,false,32));
    case GGUFValueType.INT32: return Number(exactInteger(value,true,32));
    case GGUFValueType.UINT64:
    case GGUFValueType.INT64: {
      const v=exactInteger(value,type===GGUFValueType.INT64,64);
      return v>=BigInt(Number.MIN_SAFE_INTEGER)&&v<=BigInt(Number.MAX_SAFE_INTEGER)?Number(v):v.toString();
    }
    case GGUFValueType.FLOAT32: {
      const n=Number(value), rounded=Math.fround(n);
      if(Number.isFinite(n)&&!Number.isFinite(rounded))throw new Error('GGUF FLOAT32 metadata overflows its stored type');
      if(typeof value!=='number'&&!Number.isFinite(n))throw new Error('GGUF FLOAT32 metadata requires a valid number');
      return rounded;
    }
    case GGUFValueType.FLOAT64: {
      const n=Number(value);
      if(typeof value!=='number'&&!Number.isFinite(n))throw new Error('GGUF FLOAT64 metadata requires a valid number');
      return n;
    }
    case GGUFValueType.BOOL: return Boolean(value);
    case GGUFValueType.STRING: return String(value);
    case GGUFValueType.ARRAY: {
      if (!Array.isArray(value)) throw new Error('GGUF ARRAY value must be an array');
      const elemType=arrayElemTypeId??GGUFValueType.STRING;
      if (elemType===GGUFValueType.ARRAY||value.some(Array.isArray)) throw new Error('Cannot serialize nested GGUF ARRAY (forbidden by gguf.cpp)');
      return value.map(item=>normalizedGGUFMetadataValue(elemType,item) as string|number|boolean);
    }
    default: throw new Error('Unknown GGUF metadata value type: '+type);
  }
}

function writeGGUFValue(writer: BinaryWriter, valType: number, value: unknown, arrayElemTypeId?: number) {
  const v=normalizedGGUFMetadataValue(valType,value,arrayElemTypeId);
  switch (valType) {
    case GGUFValueType.UINT8: writer.u8(Number(v)); return;
    case GGUFValueType.INT8: writer.i8(Number(v)); return;
    case GGUFValueType.UINT16: writer.u16(Number(v)); return;
    case GGUFValueType.INT16: writer.i16(Number(v)); return;
    case GGUFValueType.UINT32: writer.u32(Number(v)); return;
    case GGUFValueType.INT32: writer.i32(Number(v)); return;
    case GGUFValueType.FLOAT32: writer.f32(Number(v)); return;
    case GGUFValueType.FLOAT64: writer.f64(Number(v)); return;
    case GGUFValueType.BOOL: writer.u8(v?1:0); return;
    case GGUFValueType.STRING: writer.str(String(v)); return;
    case GGUFValueType.UINT64: writer.integer64(BigInt(v as number|string),false); return;
    case GGUFValueType.INT64: writer.integer64(BigInt(v as number|string),true); return;
    case GGUFValueType.ARRAY: {
      const items=v as (string|number|boolean)[];
      const elemType=arrayElemTypeId??GGUFValueType.STRING;
      writer.u32(elemType);writer.u64(items.length);
      for(const item of items)writeGGUFValue(writer,elemType,item);
      return;
    }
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

  const tensorTypes = new Map<string,number>();
  for (const t of tensors) {
    if (tensorTypes.has(t.name)) throw Error('Duplicate GGUF tensor: ' + t.name);
    if (TEXT_ENCODER.encode(t.name).byteLength > 64) {
      throw new Error(`Tensor name "${t.name}" exceeds GGML_MAX_NAME (64 bytes)`);
    }
    const typeId = t.ggmlTypeId ?? dtypeNameToGGMLType(t.dtype);
    if (typeId === undefined || !Number.isInteger(typeId) || typeId < 0 || typeId > 0xffffffff ||
        getGGMLTypeSpec(typeId).name !== t.dtype.toUpperCase()) {
      throw Error('Unsupported or inconsistent GGUF type for ' + t.name + ': ' + t.dtype);
    }
    tensorTypes.set(t.name, typeId);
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

  const writtenMetaKeys = new Set<string>();
  for (const m of activeMeta) {
    if(writtenMetaKeys.has(m.key))throw new Error('Duplicate GGUF metadata key: '+m.key);
    writtenMetaKeys.add(m.key);
    writer.str(m.key);
    const typeId=ggufMetadataType(m);
    writer.u32(typeId);
    const wire=m.ggufOriginalWire;
    if(wire && !m.isAdded && wire.typeId===typeId && wire.arrayElemTypeId===m.arrayElemTypeId && equalGGUFMetadataValue(m.value,m.originalValue)) {
      // Exact original value bytes preserve tokenizer strings, integer words, signed zero and NaN payloads.
      writer.push(wire.bytes);
    }else writeGGUFValue(writer,typeId,m.value,m.arrayElemTypeId);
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
    writer.u32(tensorTypes.get(t.name)!);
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
