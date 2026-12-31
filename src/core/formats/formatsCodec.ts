import {
  buildInferredArchitectureGraph,
  parseGGUF,
  parseGGUFStreaming,
  SerializableTensor,
  StreamingSerializableTensor,
} from './ggufCodec';
import {
  ByteMapSegment,
  ByteSliceSource,
  computeElementCount,
  createFileByteSource,
  DetectedModelFormat,
  GraphEdge,
  GraphNode,
  inferTensorLayerAndRole,
  MetadataEntry,
  TensorRecord,
  UnifiedModel,
} from '../types';

function checkedCount(shape: number[]): number {
  let count = 1;
  for (const dim of shape) {
    if (!Number.isSafeInteger(dim) || dim < 0 || !Number.isSafeInteger(count * dim)) {
      throw Error('Invalid tensor shape or unsafe element count');
    }
    count *= dim;
  }
  return count;
}

const TEXT_DECODER = new TextDecoder('utf-8', { fatal: true });
const ONNX_STRING_DECODER = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
const TEXT_ENCODER = new TextEncoder();

const MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024; // 100 MB cap

const SAFETENSORS_VALID_DTYPES = new Set([
  'BOOL', 'U8', 'I8', 'F8_E5M2', 'F8_E4M3', 'F4', 'F6_E3M2', 'F6_E2M3',
  'I16', 'U16', 'F16', 'BF16', 'I32', 'U32', 'F32', 'F64', 'I64', 'U64', 'C64',
]);

const SAFETENSORS_DTYPE_BITS: Record<string, number> = {
  BOOL: 8, U8: 8, I8: 8, F8_E5M2: 8, F8_E4M3: 8, F4: 4, F6_E3M2: 6, F6_E2M3: 6,
  I16: 16, U16: 16, F16: 16, BF16: 16, I32: 32, U32: 32, F32: 32,
  F64: 64, I64: 64, U64: 64, C64: 64,
};

/**
 * Validates *.safetensors.index.json shard filenames against path traversal attacks.
 */
export function validateShardPaths(weightMap: Record<string, string>): { valid: boolean; error?: string } {
  for (const [tensor, shardPath] of Object.entries(weightMap)) {
    if (
      typeof shardPath !== 'string' || !shardPath || shardPath.includes('..') ||
      shardPath.startsWith('/') ||
      shardPath.startsWith('\\') ||
      /^[a-zA-Z]:/.test(shardPath)
    ) {
      return {
        valid: false,
        error: `Rejected unsafe shard path "${shardPath}" for tensor "${tensor}" (path traversal blocked)`,
      };
    }
  }
  return { valid: true };
}

export interface ParseSafetensorsOptions {
  skipGraph?: boolean;
  buildGraph?: typeof buildInferredArchitectureGraph;
}

export interface ParseShardedSafetensorsOptions {
  concurrency?: number;
  buildGraph?: typeof buildInferredArchitectureGraph;
}

const DEFAULT_SHARD_PARSE_CONCURRENCY = 6;

// JSON.parse silently replaces duplicate keys. Scan validated JSON strings so
// escaped names, nested metadata and braces inside strings are handled alike.
function manifest(text: string): Record<string, unknown> {
  const value = JSON.parse(text);
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw Error('Expected a SafeTensors object');
  const keys: Set<string>[] = [];
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '{') keys.push(new Set());
    if (text[i] === '}') keys.pop();
    if (text[i] !== '"') continue;
    const start = i++;
    while (text[i] !== '"') {
      if (text[i] === '\\') i++;
      i++;
    }
    let next = i + 1;
    while (next < text.length && text.charCodeAt(next) <= 32) next++;
    if (text[next] !== ':') continue;
    const raw = text.slice(start+1,i);
    const key = raw.includes('\\') ? JSON.parse(text.slice(start,i+1)) : raw;
    const scope = keys[keys.length-1];
    if (scope.has(key)) throw Error('Duplicate SafeTensors key: '+key);
    scope.add(key);
  }
  return value;
}

function safeTensorSize(count: number, dtype: string): number {
  const bytes = count * SAFETENSORS_DTYPE_BITS[dtype] / 8;
  if (!Number.isSafeInteger(bytes)) throw Error('Invalid SafeTensors size or sub-byte alignment');
  return bytes;
}
function parseSafetensorsHeaderInternal(
  headerBytes: Uint8Array,
  headerLen: number,
  totalFileSize: number,
  fileName: string,
  fullBytes?: Uint8Array,
  source?: ByteSliceSource,
  options?: ParseSafetensorsOptions,
): UnifiedModel {
  const headerText = TEXT_DECODER.decode(headerBytes);
  const parsed = manifest(headerText);
  const dataStart = 8 + headerLen;
  const dataBytesTotal = totalFileSize - dataStart;

  const metadata: MetadataEntry[] = [];
  const rawMeta = parsed.__metadata__;
  if (rawMeta !== undefined) {
    if (!rawMeta || typeof rawMeta !== 'object' || Array.isArray(rawMeta)) {
      throw Error('SafeTensors __metadata__ must be a string map');
    }
    for (const [k, v] of Object.entries(rawMeta as Record<string, unknown>)) {
      if (typeof v !== 'string') {
        throw new Error(`SafeTensors __metadata__["${k}"] must be a string`);
      }
      metadata.push({
        key: k,
        valueType: 'STRING',
        value: v,
        originalValue: v,
      });
    }
  }

  const byteMapSegments: ByteMapSegment[] = [
    { id: 'hdr_len', label: 'Header Length (u64)', kind: 'header', byteOffset: 0, byteLength: 8 },
    { id: 'hdr_json', label: 'JSON Header Manifest', kind: 'metadata', byteOffset: 8, byteLength: headerLen },
  ];

  interface RawStEntry {
    name: string;
    dtype: string;
    shape: number[];
    begin: number;
    end: number;
  }
  const entries: RawStEntry[] = [];

  for (const [key, val] of Object.entries(parsed)) {
    if (key === '__metadata__') continue;
    const obj = val as { dtype?: string; shape?: number[]; data_offsets?: [number, number] };
    if (!obj || typeof obj.dtype !== 'string' || !Array.isArray(obj.shape) || !Array.isArray(obj.data_offsets)) {
      throw new Error(`Malformed SafeTensors entry for "${key}"`);
    }
    const dtypeUpper = obj.dtype.toUpperCase();
    if (!SAFETENSORS_VALID_DTYPES.has(dtypeUpper)) {
      throw new Error(`Unsupported SafeTensors dtype "${obj.dtype}" on tensor "${key}"`);
    }
    const [begin, end] = obj.data_offsets;
    if (obj.data_offsets.length !== 2 || !Number.isSafeInteger(begin) || !Number.isSafeInteger(end) ||
        begin < 0 || end < begin || end > dataBytesTotal) {
      throw new Error(`Out-of-bounds SafeTensors data_offsets [${begin}, ${end}] for "${key}"`);
    }
    entries.push({ name: key, dtype: dtypeUpper, shape: obj.shape, begin, end });
  }

  const sortedByBegin = [...entries].sort((a, b) => a.begin - b.begin || a.end - b.end);
  const warnings: string[] = [];
  let cursor = 0;
  for (const e of sortedByBegin) {
    if (e.begin < cursor) {
      throw new Error(`Overlapping SafeTensors offsets detected at "${e.name}" (${e.begin} < ${cursor})`);
    }
    if (e.begin > cursor) {
      throw Error(`Non-contiguous gap of ${e.begin - cursor} bytes before "${e.name}"`);
    }
    cursor = e.end;
  }

  if (cursor !== dataBytesTotal) throw Error('SafeTensors header does not cover the full payload');
  const isDiskBacked = Boolean(source);
  const tensors: TensorRecord[] = [];
  let totalParams = 0;
  for (const e of entries) {
    const elementCount = checkedCount(e.shape);
    totalParams += elementCount;
    const absOffset = dataStart + e.begin;
    const byteLength = e.end - e.begin;
    const expectedBytes = safeTensorSize(elementCount, e.dtype);
    if (byteLength !== expectedBytes) {
      throw Error(`SafeTensors byte length mismatch for "${e.name}" (${e.dtype}): got ${byteLength} bytes, expected ${expectedBytes}`);
    }
    const { layerIndex, role, group } = inferTensorLayerAndRole(e.name);
    tensors.push({
      name: e.name,
      dtype: e.dtype,
      physicalShape: e.shape,
      logicalShape: e.shape,
      elementCount,
      byteOffset: absOffset,
      relativeOffset: e.begin,
      byteLength,
      layerIndex,
      role,
      group,
      isRawOnly: ['F4', 'F6_E3M2', 'F6_E2M3', 'C64'].includes(e.dtype),
      rawBytes: fullBytes ? fullBytes.slice(absOffset, absOffset + byteLength) : undefined,
      source,
      sourceShardName: source?.name,
      isDiskBacked,
    });
    byteMapSegments.push({
      id: `tensor_${e.name}`,
      label: e.name,
      kind: 'tensor',
      byteOffset: absOffset,
      byteLength,
      tensorName: e.name,
      dtype: e.dtype,
    });
  }

  const archEntry = metadata.find((m) => m.key === 'architecture' || m.key === 'format');
  return {
    id: `st_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    fileName,
    format: 'safetensors',
    formatVersion: 'SafeTensors v1',
    byteSize: totalFileSize,
    arch: archEntry ? String(archEntry.value) : 'safetensors',
    alignment: 1,
    endianness: 'le',
    isReadOnly: false,
    warnings,
    layoutFlags: [],
    metadata,
    tensors,
    byteMapSegments,
    graph: options?.skipGraph
      ? { nodes: [], edges: [] }
      : (options?.buildGraph ?? buildInferredArchitectureGraph)(tensors),
    totalParams,
    isDiskBacked,
    sourceFiles: source ? [{ name: fileName, size: totalFileSize, source }] : undefined,
    dataSectionOffset: dataStart,
  };
}

export function parseSafetensors(buffer: ArrayBuffer | Uint8Array, fileName: string): UnifiedModel {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.byteLength < 10) {
    throw new Error('File too small to be a valid SafeTensors checkpoint');
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLenBig = dv.getBigUint64(0, true);
  if (headerLenBig > BigInt(MAX_SAFETENSORS_HEADER_BYTES)) {
    throw new Error(`SafeTensors header length ${headerLenBig.toString()} exceeds 100 MB safety cap`);
  }
  const headerLen = Number(headerLenBig);
  if (8 + headerLen > bytes.byteLength) {
    throw new Error(`SafeTensors header length ${headerLen} exceeds file size ${bytes.byteLength}`);
  }
  if (bytes[8] !== 0x7b) {
    throw new Error('Invalid SafeTensors header: byte 8 must be "{" (0x7B)');
  }

  return parseSafetensorsHeaderInternal(
    bytes.subarray(8, 8 + headerLen),
    headerLen,
    bytes.byteLength,
    fileName,
    bytes,
  );
}

/**
 * Zero-RAM streaming SafeTensors parser: reads ONLY 8-byte header length + JSON manifest.
 */
export async function parseSafetensorsStreaming(
  source: ByteSliceSource,
  fileName: string,
  options?: ParseSafetensorsOptions,
): Promise<UnifiedModel> {
  if (source.size < 10) {
    throw new Error('File too small to be a valid SafeTensors checkpoint');
  }
  const prefix = await source.readSlice(0, 9);
  const dv = new DataView(prefix.buffer, prefix.byteOffset, prefix.byteLength);
  const headerLenBig = dv.getBigUint64(0, true);
  if (headerLenBig > BigInt(MAX_SAFETENSORS_HEADER_BYTES)) {
    throw new Error(`SafeTensors header length ${headerLenBig.toString()} exceeds 100 MB safety cap`);
  }
  const headerLen = Number(headerLenBig);
  if (8 + headerLen > source.size) {
    throw new Error(`SafeTensors header length ${headerLen} exceeds file size ${source.size}`);
  }
  if (prefix[8] !== 0x7b) {
    throw new Error('Invalid SafeTensors header: byte 8 must be "{" (0x7B)');
  }
  const headerBytes = await source.readSlice(8, 8 + headerLen);
  return parseSafetensorsHeaderInternal(headerBytes, headerLen, source.size, fileName, undefined, source, options);
}

/**
 * Merges multiple sharded .safetensors files (+ optional model.safetensors.index.json)
 * into a single zero-RAM disk-backed UnifiedModel.
 */
export async function parseShardedSafetensorsStreaming(
  sources: ByteSliceSource[],
  indexJsonText?: string,
  options?: ParseShardedSafetensorsOptions,
): Promise<UnifiedModel> {
  if (sources.length === 0) {
    throw new Error('No SafeTensors shard files provided');
  }
  if (new Set(sources.map(s => s.name)).size !== sources.length) throw Error('Duplicate SafeTensors shard filename');
  if (sources.length === 1 && indexJsonText === undefined) {
    return parseSafetensorsStreaming(sources[0], sources[0].name, options);
  }

  const warnings: string[] = [];
  let missingShardsList: string[] = [];
  let index: Map<string,string> | undefined;
  if (indexJsonText !== undefined) {
    const idx = manifest(indexJsonText) as { weight_map?: Record<string, string> };
    if (!idx.weight_map || typeof idx.weight_map !== 'object' || Array.isArray(idx.weight_map)) {
      throw Error('SafeTensors index requires a weight_map object');
    }
    index = new Map(Object.entries(idx.weight_map));
    const check = validateShardPaths(idx.weight_map);
    if (!check.valid) {
      throw new Error(check.error ?? 'Unsafe shard path in safetensors.index.json');
    }
    const presentNames = new Set(sources.map((s) => s.name));
    const missingShards = new Set<string>();
    for (const shardName of Object.values(idx.weight_map)) {
      if (!presentNames.has(shardName)) missingShards.add(shardName);
    }
    if (missingShards.size > 0) {
      missingShardsList = Array.from(missingShards).sort((a, b) => a.localeCompare(b));
      const preview = missingShardsList.slice(0, 3).join(', ');
      const more = missingShardsList.length > 3 ? `, +${missingShardsList.length - 3} more` : '';
      warnings.push(
        `Index references ${missingShardsList.length} shard(s) not selected (${preview}${more}). Showing loaded shards.`,
      );
    }
  }

  const orderedSources = [...sources].sort((a, b) => a.name.localeCompare(b.name));
  const shardModels = new Array<UnifiedModel>(orderedSources.length);
  const concurrency = Math.max(
    1,
    Math.min(Math.floor(options?.concurrency ?? DEFAULT_SHARD_PARSE_CONCURRENCY), orderedSources.length),
  );
  let nextIdx = 0;
  let failed = false;
  await Promise.all(
    Array.from({ length: concurrency }, async () => {
      while (!failed && nextIdx < orderedSources.length) {
        const idx = nextIdx++;
        const src = orderedSources[idx];
        try {
          shardModels[idx] = await parseSafetensorsStreaming(src, src.name, { skipGraph: true });
        } catch (err) {
          failed = true;
          throw err;
        }
      }
    }),
  );

  const mergedTensors: TensorRecord[] = [];
  const owners = new Map<string,string>();
  const mergedMetaMap = new Map<string, MetadataEntry>();
  const byteMapSegments: ByteMapSegment[] = [];
  let totalParams = 0;
  let totalBytes = 0;
  let runningVirtualOffset = 0;

  for (const sm of shardModels) {
    for (const m of sm.metadata) {
      if (!mergedMetaMap.has(m.key)) mergedMetaMap.set(m.key, m);
    }
    for (const w of sm.warnings) warnings.push(`[${sm.fileName}] ${w}`);
    for (const t of sm.tensors) {
      if (owners.has(t.name)) throw Error(`Duplicate tensor "${t.name}" in ${owners.get(t.name)} and ${sm.fileName}`);
      if (index && index.get(t.name) !== sm.fileName) throw Error(`Index disagrees with ${sm.fileName} for "${t.name}"`);
      owners.set(t.name,sm.fileName);
      mergedTensors.push(t);
      totalParams += t.elementCount;
      byteMapSegments.push({
        id: `tensor_${sm.fileName}_${t.name}`,
        label: `${t.name} (${sm.fileName})`,
        kind: 'tensor',
        byteOffset: runningVirtualOffset + t.byteOffset,
        byteLength: t.byteLength,
        tensorName: t.name,
        dtype: t.dtype,
      });
    }
    runningVirtualOffset += sm.byteSize;
    totalBytes += sm.byteSize;
  }

  if (index) {
    const loaded = new Set(sources.map(s => s.name));
    for (const [name, shard] of index) {
      if (loaded.has(shard) && !owners.has(name)) throw Error(`Missing indexed tensor "${name}" in ${shard}`);
    }
  }

  mergedMetaMap.set('safetensors.shards', {
    key: 'safetensors.shards',
    valueType: 'STRING',
    value: `${orderedSources.length} shards (${orderedSources.map((s) => s.name).join(', ')})`,
  });

  const primaryName =
    orderedSources.length > 1
      ? `${orderedSources[0].name.replace(/-\d+-of-\d+\.safetensors$/i, '')} (${orderedSources.length} shards)`
      : orderedSources[0].name;

  return {
    id: `st_sharded_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    fileName: primaryName,
    format: 'safetensors',
    formatVersion: `SafeTensors v1 (${orderedSources.length} shards)`,
    byteSize: totalBytes,
    arch: shardModels[0]?.arch || 'safetensors',
    alignment: 1,
    endianness: 'le',
    isReadOnly: false,
    warnings,
    layoutFlags: [],
    metadata: Array.from(mergedMetaMap.values()),
    tensors: mergedTensors,
    byteMapSegments,
    graph: (options?.buildGraph ?? buildInferredArchitectureGraph)(mergedTensors),
    totalParams,
    isDiskBacked: true,
    sourceFiles: orderedSources.map((s) => ({ name: s.name, size: s.size, source: s })),
    ...(missingShardsList.length > 0 ? { missingShards: missingShardsList } : {}),
    ...(indexJsonText ? { shardIndexJson: indexJsonText } : {}),
  };
}

export function buildSafetensorsHeader(metadata: MetadataEntry[], tensors: (SerializableTensor | StreamingSerializableTensor)[]) {
  const header: Record<string, unknown> = Object.create(null);
  const meta: Record<string,string> = Object.create(null);
  for (const m of metadata) {
    if (m.isDeleted) continue;
    if (Object.hasOwn(meta,m.key)) throw Error('Duplicate SafeTensors metadata key: '+m.key);
    meta[m.key] = Array.isArray(m.value) ? JSON.stringify(m.value) : String(m.value);
  }
  if (Object.keys(meta).length) header.__metadata__ = meta;
  let offset = 0;
  for (const t of tensors) {
    const dtype = t.dtype.toUpperCase();
    if (t.name === '__metadata__' || Object.hasOwn(header,t.name)) {
      throw Error('Reserved or duplicate SafeTensors tensor name: '+t.name);
    }
    if (!SAFETENSORS_VALID_DTYPES.has(dtype)) {
      throw Error(`Cannot serialize quantized/unsupported dtype "${t.dtype}" for tensor "${t.name}" to SafeTensors. Promote to F16/BF16/F32 first.`);
    }
    const size = safeTensorSize(checkedCount(t.logicalShape),dtype);
    if (('byteLength' in t && t.byteLength !== size) || (t.rawBytes && t.rawBytes.length !== size) ||
        !Number.isSafeInteger(offset + size)) throw Error('SafeTensors byte length mismatch for '+t.name);
    header[t.name] = {dtype, shape:t.logicalShape, data_offsets:[offset,offset+size]};
    offset += size;
  }
  const json = TEXT_ENCODER.encode(JSON.stringify(header));
  if (json.length > MAX_SAFETENSORS_HEADER_BYTES) throw Error('SafeTensors header too large');
  const headerBytes = new Uint8Array(8+json.length);
  new DataView(headerBytes.buffer).setBigUint64(0, BigInt(json.length), true);
  headerBytes.set(json,8);
  return {headerBytes,offset};
}

export function serializeSafetensorsStreamingParts(
  metadata: MetadataEntry[],
  tensors: StreamingSerializableTensor[],
): {
  headerBytes: Uint8Array;
  parts: BlobPart[];
  totalBytes: number;
  dataSectionOffset: number;
} {
  const {headerBytes,offset} = buildSafetensorsHeader(metadata,tensors);
  const parts: BlobPart[] = [headerBytes.buffer];
  for (const t of tensors) {
    if (t.rawBytes) {
      const copy = new Uint8Array(t.rawBytes.byteLength);
      copy.set(t.rawBytes);
      parts.push(copy.buffer);
    } else if (t.source && t.source.sliceBlob && t.sourceByteOffset !== undefined) {
      const slice = t.source.sliceBlob(t.sourceByteOffset, t.sourceByteOffset + t.byteLength);
      if (slice.size !== t.byteLength) throw Error('Truncated SafeTensors source: '+t.name);
      parts.push(slice);
    } else {
      throw new Error(`Missing rawBytes or ByteSliceSource for tensor "${t.name}"`);
    }
  }

  return {
    headerBytes,
    parts,
    totalBytes: headerBytes.byteLength + offset,
    dataSectionOffset: headerBytes.byteLength,
  };
}

export function serializeSafetensors(metadata: MetadataEntry[], tensors: SerializableTensor[]): Uint8Array {
  const {headerBytes,offset} = buildSafetensorsHeader(metadata,tensors);
  const out = new Uint8Array(headerBytes.length+offset);
  out.set(headerBytes);
  let pos = headerBytes.length;
  for (const t of tensors) {
    out.set(t.rawBytes, pos);
    pos += t.rawBytes.byteLength;
  }
  return out;
}

// ============================================================================
// Pure TypeScript ONNX Protobuf Wire Codec (ModelProto / GraphProto / NodeProto / TensorProto)
// ============================================================================

const ONNX_DTYPE_MAP: Record<number, string> = {
  1: 'F32',
  2: 'U8',
  3: 'I8',
  4: 'U16',
  5: 'I16',
  6: 'I32',
  7: 'I64',
  9: 'BOOL',
  10: 'F16',
  11: 'F64',
  12: 'U32',
  13: 'U64',
  16: 'BF16',
  17: 'F8_E4M3',
  19: 'F8_E5M2',
};

const DTYPE_TO_ONNX: Record<string, number> = Object.fromEntries(
  Object.entries(ONNX_DTYPE_MAP).map(([k, v]) => [v, Number(k)]),
);

interface ProtoField {
  tag: number;
  wireType: number;
  varint?: bigint;
  fixed32?: Uint8Array;
  fixed64?: Uint8Array;
  bytes?: Uint8Array;
  rawSlice: Uint8Array;
}

function readVarint(buf: Uint8Array, pos: number): { value: bigint; next: number } {
  let result = 0n;
  let shift = 0n;
  let i = pos;
  while (i < buf.byteLength) {
    const b = buf[i++];
    if (shift === 63n && b > 1) throw Error('Malformed protobuf varint');
    result |= BigInt(b & 0x7f) << shift;
    if ((b & 0x80) === 0) return { value: result, next: i };
    shift += 7n;

  }
  throw new Error('Unexpected EOF reading protobuf varint');
}

function decodeProtoFields(buf: Uint8Array): ProtoField[] {
  const fields: ProtoField[] = [];
  let pos = 0;
  while (pos < buf.byteLength) {
    const start = pos;
    const key = readVarint(buf, pos);
    pos = key.next;
    const tag = Number(key.value >> 3n);
    const wireType = Number(key.value & 7n);
    if (tag <= 0) throw new Error(`Invalid protobuf field tag ${tag}`);

    if (wireType === 0) {
      const v = readVarint(buf, pos);
      pos = v.next;
      fields.push({ tag, wireType, varint: v.value, rawSlice: buf.subarray(start, pos) });
    } else if (wireType === 1) {
      if (pos + 8 > buf.byteLength) throw new Error('Protobuf fixed64 EOF');
      const slice = buf.subarray(pos, pos + 8);
      pos += 8;
      fields.push({ tag, wireType, fixed64: slice, rawSlice: buf.subarray(start, pos) });
    } else if (wireType === 2) {
      const len = readVarint(buf, pos);
      pos = len.next;
      const n = Number(len.value);
      if (pos + n > buf.byteLength) throw new Error('Protobuf length-delimited EOF');
      const slice = buf.subarray(pos, pos + n);
      pos += n;
      fields.push({ tag, wireType, bytes: slice, rawSlice: buf.subarray(start, pos) });
    } else if (wireType === 5) {
      if (pos + 4 > buf.byteLength) throw new Error('Protobuf fixed32 EOF');
      const slice = buf.subarray(pos, pos + 4);
      pos += 4;
      fields.push({ tag, wireType, fixed32: slice, rawSlice: buf.subarray(start, pos) });
    } else {
      throw new Error(`Unsupported protobuf wireType ${wireType}`);
    }
  }
  return fields;
}

function encodeVarint(v: bigint): Uint8Array {
  const out: number[] = [];
  let n = v < 0n ? BigInt.asUintN(64, v) : v;
  do {
    let byte = Number(n & 0x7fn);
    n >>= 7n;
    if (n !== 0n) byte |= 0x80;
    out.push(byte);
  } while (n !== 0n);
  return new Uint8Array(out);
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((acc, p) => acc + p.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function protoVarintField(tag: number, v: number | bigint): Uint8Array {
  return concatBytes([encodeVarint(BigInt((tag << 3) | 0)), encodeVarint(BigInt(v))]);
}

function protoBytesField(tag: number, payload: Uint8Array): Uint8Array {
  return concatBytes([
    encodeVarint(BigInt((tag << 3) | 2)),
    encodeVarint(BigInt(payload.byteLength)),
    payload,
  ]);
}

function protoStringField(tag: number, s: string): Uint8Array {
  const encoded=TEXT_ENCODER.encode(s);
  if(ONNX_STRING_DECODER.decode(encoded)!==s)throw new Error('ONNX string contains an unpaired UTF-16 surrogate');
  return protoBytesField(tag,encoded);
}

function decodeStringStringEntry(buf: Uint8Array): { key: string; value: string } {
  let key = '';
  let value = '';
  for (const f of decodeProtoFields(buf)) {
    if (f.tag === 1 && f.bytes) key = ONNX_STRING_DECODER.decode(f.bytes);
    if (f.tag === 2 && f.bytes) value = ONNX_STRING_DECODER.decode(f.bytes);
  }
  return { key, value };
}

function encodeStringStringEntry(key: string, value: string): Uint8Array {
  return concatBytes([protoStringField(1, key), protoStringField(2, value)]);
}

// TensorProto uses different protobuf fields for the same physical word width.
// Non-editable encodings retain their original ONNX type when written back.
const ONNX_RAW_TYPES: Record<number, [string, number]> = {
  14: ['ONNX_COMPLEX64',64], 15: ['ONNX_COMPLEX128',128],
  18: ['ONNX_E4M3FNUZ',8], 20: ['ONNX_E5M2FNUZ',8],
  21: ['ONNX_UINT4',4], 22: ['ONNX_INT4',4], 23: ['ONNX_FLOAT4E2M1',4],
  24: ['ONNX_E8M0',8], 25: ['ONNX_UINT2',2], 26: ['ONNX_INT2',2],
  27: ['ONNX_E2M3',6], 28: ['ONNX_E3M2',6],
};
for (const [id,[dtype]] of Object.entries(ONNX_RAW_TYPES)) DTYPE_TO_ONNX[dtype] = Number(id);

function onnxWidth(type: number): number {
  const bits = ONNX_RAW_TYPES[type]?.[1] ?? SAFETENSORS_DTYPE_BITS[ONNX_DTYPE_MAP[type]];
  if (!bits) throw Error(`Cannot preserve ONNX tensor type ${type}.`);
  return bits;
}

function forEachInteger(field: ProtoField, accept: (n: bigint) => void) {
  if (field.varint !== undefined) return accept(field.varint);
  if (!field.bytes) throw Error('Expected ONNX integer data');
  for (let pos = 0; pos < field.bytes.length;) {
    const {value, next} = readVarint(field.bytes, pos);
    accept(value);
    pos = next;
  }
}

function onnxPayload(fields: ProtoField[], type: number, size: number, count: number, name: string): Uint8Array {
  const invalid = () => Error(`Invalid ONNX initializer payload for "${name}"`);
  if (fields.length === 1 && fields[0].tag === 9 && fields[0].bytes?.length === size) {
    return new Uint8Array(fields[0].bytes);
  }
  const tag = type === 1 || type === 14 ? 4 : type === 11 || type === 15 ? 10 :
    type === 7 ? 7 : type === 12 || type === 13 ? 11 : 5;
  const width = Math.max(1, onnxWidth(type) / 8);
  const result = new Uint8Array(size);
  // TensorProto keeps one six-bit code per int32_data entry. raw_data
  // instead packs consecutive codes LSB first, including the partial last group.
  if (type === 27 || type === 28) {
    let index = 0;
    for (const field of fields) {
      if (field.tag !== 5) throw invalid();
      forEachInteger(field, code => {
        if (code > 63n || index >= count) throw invalid();
        const bit = 6 * index++;
        const byte = Math.floor(bit / 8);
        const shifted = Number(code) << (bit % 8);
        result[byte] |= shifted;
        if (bit % 8 > 2) result[byte+1] |= shifted >>> 8;
      });
    }
    if (index !== count) throw invalid();
    return result;
  }
  const view = new DataView(result.buffer);
  let cursor = 0;
  for (const field of fields) {
    if (field.tag !== tag) throw invalid();
    if (tag === 4 || tag === 10) {
      // Copy IEEE words directly, including NaN payloads and negative zero.
      const words = field.bytes ?? (tag === 4 ? field.fixed32 : field.fixed64);
      if (!words || words.length % (tag === 4 ? 4 : 8) || cursor + words.length > size) throw invalid();
      result.set(words,cursor);
      cursor += words.length;
    } else {
      forEachInteger(field, bits => {
        if (cursor + width > size) throw invalid();
        if (width === 8) view.setBigUint64(cursor, bits, true);
        else {
          // F16/BF16 and FP8 use the low bits of int32_data. INT2 and INT4
          // families store one packed byte per integer, not one numeric value.
          const value = tag === 5 ? Number(BigInt.asIntN(32,bits)) : Number(bits);
          const signed = type === 3 || type === 5 || type === 6;
          const limit = 2 ** (8 * width - (signed ? 1 : 0));
          if (value < (signed ? -limit : 0) || value >= limit || (type === 9 && value > 1)) throw invalid();
          if (width === 4) view.setUint32(cursor,value,true);
          else if (width === 2) view.setUint16(cursor,value,true);
          else result[cursor] = value;
        }
        cursor += width;
      });
    }
  }
  if (cursor !== size) throw invalid();
  return result;
}

function decodeTensorProto(buf: Uint8Array, absOffset: number, extras: Map<string, Uint8Array[]>): TensorRecord {
  const shape: number[] = [];
  const data: ProtoField[] = [];
  const retained: Uint8Array[] = [];
  let type = 0;
  let name = '';
  for (const field of decodeProtoFields(buf)) {
    if (field.tag === 1) forEachInteger(field, dim => shape.push(Number(dim)));
    else if (field.tag === 2) type = Number(field.varint);
    else if (field.tag === 8 && field.bytes) name = ONNX_STRING_DECODER.decode(field.bytes);
    else if ([4,5,6,7,9,10,11].includes(field.tag)) data.push(field);
    else if (field.tag === 3 || field.tag === 13 || (field.tag === 14 && field.varint !== 0n)) {
      throw Error('Segmented and external ONNX tensors require a self-contained checkpoint.');
    } else retained.push(new Uint8Array(field.rawSlice));
  }
  if (!name || extras.has(name)) throw Error(`Empty or duplicate ONNX initializer name "${name}"`);
  extras.set(name,retained);
  const elementCount = checkedCount(shape);
  const byteLength = Math.ceil(elementCount * onnxWidth(type) / 8);
  if (byteLength > buf.byteLength * 8) throw Error(`Truncated ONNX initializer "${name}"`);
  const rawBytes = onnxPayload(data,type,byteLength,elementCount,name);
  const payload = data[0]?.bytes ?? data[0]?.fixed32 ?? data[0]?.fixed64 ?? data[0]?.rawSlice;
  const byteOffset = absOffset + (payload ? payload.byteOffset - buf.byteOffset : 0);
  const {layerIndex, role, group} = inferTensorLayerAndRole(name);
  return {
    name, dtype: ONNX_DTYPE_MAP[type] ?? ONNX_RAW_TYPES[type][0],
    physicalShape: shape, logicalShape: shape, elementCount, byteOffset,
    relativeOffset: byteOffset, byteLength, layerIndex, role, group,
    isRawOnly: !!ONNX_RAW_TYPES[type], rawBytes,
  };
}

export function encodeTensorProto(t: SerializableTensor, retained: Uint8Array[] = []): Uint8Array {
  const type = DTYPE_TO_ONNX[t.dtype.toUpperCase()];
  if (!type) throw Error(`Cannot export ${t.dtype} bytes to ONNX. Convert to a supported type first.`);
  if (!t.name || Math.ceil(checkedCount(t.logicalShape) * onnxWidth(type) / 8) !== t.rawBytes.byteLength) {
    throw Error(`Invalid ONNX shape or payload for "${t.name}"`);
  }
  return concatBytes([
    ...t.logicalShape.map(d => protoVarintField(1,d)), protoVarintField(2,type),
    protoStringField(8,t.name), protoBytesField(9,t.rawBytes), ...retained,
  ]);
}

export function encodeNodeProto(node: { name: string; opType: string; inputs: string[]; outputs: string[] }): Uint8Array {
  const parts: Uint8Array[] = [];
  for (const inp of node.inputs) parts.push(protoStringField(1, inp));
  for (const out of node.outputs) parts.push(protoStringField(2, out));
  if (node.name) parts.push(protoStringField(3, node.name));
  parts.push(protoStringField(4, node.opType));
  return concatBytes(parts);
}

const ONNX_RESERVED_META_KEYS=new Set(['onnx.ir_version','onnx.producer_name','onnx.producer_version','onnx.domain','onnx.model_version','onnx.doc_string']);
function onnxSignedInt64(v:bigint):number|string{
  if(v<0n||v>0xffffffffffffffffn)throw new Error('ONNX int64 varint exceeds 64 bits');
  const n=BigInt.asIntN(64,v);
  return n>=BigInt(Number.MIN_SAFE_INTEGER)&&n<=BigInt(Number.MAX_SAFE_INTEGER)?Number(n):n.toString();
}
export function exactONNXInt64(v:unknown):bigint{
  if(!(typeof v==='number'&&Number.isSafeInteger(v))&&!(typeof v==='string'&&/^-?\d+$/.test(v)))throw new Error('ONNX metadata requires an exact int64');
  const n=BigInt(v as number|string);
  if(n<-(1n<<63n)||n>=(1n<<63n))throw new Error('ONNX int64 out of range');
  return n;
}
export function parseONNX(buffer: ArrayBuffer | Uint8Array, fileName: string): UnifiedModel {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const topFields = decodeProtoFields(bytes);

  const metadata: MetadataEntry[] = [];
  const onnxUnknownFields: Uint8Array[] = [];
  const onnxMeta: NonNullable<UnifiedModel['rawSource']>['onnxMeta'] = {};
  let graphBytes: Uint8Array | null = null;
  let irVersion = 8;

  for (const f of topFields) {
    if (f.tag === 1 && f.varint !== undefined) {
      if(f.varint>BigInt(Number.MAX_SAFE_INTEGER))throw new Error("ONNX ir_version exceeds supported safe integer range");
      irVersion = Number(f.varint);
      onnxMeta.irVersion = irVersion;
      metadata.push({ key: 'onnx.ir_version', valueType: 'INT64', value: irVersion, originalValue: irVersion });
    } else if (f.tag === 2 && f.bytes) {
      const s = ONNX_STRING_DECODER.decode(f.bytes);
      onnxMeta.producerName = s;
      metadata.push({ key: 'onnx.producer_name', valueType: 'STRING', value: s, originalValue: s });
    } else if (f.tag === 3 && f.bytes) {
      const s = ONNX_STRING_DECODER.decode(f.bytes);
      onnxMeta.producerVersion = s;
      metadata.push({ key: 'onnx.producer_version', valueType: 'STRING', value: s, originalValue: s });
    } else if (f.tag === 4 && f.bytes) {
      const s = ONNX_STRING_DECODER.decode(f.bytes);
      onnxMeta.domain = s;
      metadata.push({ key: 'onnx.domain', valueType: 'STRING', value: s, originalValue: s });
    } else if (f.tag === 5 && f.varint !== undefined) {
      const v = onnxSignedInt64(f.varint);
      onnxMeta.modelVersion = v;
      metadata.push({ key: 'onnx.model_version', valueType: 'INT64', value: v, originalValue: v });
    } else if (f.tag === 6 && f.bytes) {
      const s = ONNX_STRING_DECODER.decode(f.bytes);
      onnxMeta.docString = s;
      metadata.push({ key: 'onnx.doc_string', valueType: 'STRING', value: s, originalValue: s });
    } else if (f.tag === 7 && f.bytes) {
      if (graphBytes) throw Error('Multiple ONNX graphs');
      graphBytes = f.bytes;
    } else if (f.tag === 14 && f.bytes) {
      const kv = decodeStringStringEntry(f.bytes);
      if(ONNX_RESERVED_META_KEYS.has(kv.key))throw new Error('Ambiguous ONNX metadata property conflicts with built-in field: '+kv.key);
      metadata.push({ key: kv.key, valueType: 'STRING', value: kv.value, originalValue: kv.value });
    } else {
      onnxUnknownFields.push(new Uint8Array(f.rawSlice));
    }
  }

  if (!graphBytes) {
    throw new Error('Invalid ONNX file: missing GraphProto (field 7)');
  }
  const metadataKeys=new Set<string>();
  for(const m of metadata){if(metadataKeys.has(m.key))throw new Error('Duplicate or ambiguous ONNX metadata key: '+m.key);metadataKeys.add(m.key);}


  const onnxTensorFields = new Map<string, Uint8Array[]>();
  const graphFields = decodeProtoFields(graphBytes);
  const tensors: TensorRecord[] = [];
  const onnxNodesRaw: Uint8Array[] = [];
  const onnxGraphUnknownFields: Uint8Array[] = [];
  let onnxGraphName = 'main_graph';

  interface ParsedNode {
    id: string;
    name: string;
    opType: string;
    inputs: string[];
    outputs: string[];
  }
  const parsedNodes: ParsedNode[] = [];
  const nodeIds=new Set<string>();

  const byteMapSegments: ByteMapSegment[] = [
    { id: 'onnx_hdr', label: 'ModelProto Header & Graph', kind: 'header', byteOffset: 0, byteLength: Math.min(bytes.byteLength, 128) },
  ];

  let totalParams = 0;
  for (const gf of graphFields) {
    if (gf.tag === 1 && gf.bytes) {
      onnxNodesRaw.push(new Uint8Array(gf.rawSlice));
      const nf = decodeProtoFields(gf.bytes);
      const inputs: string[] = [];
      const outputs: string[] = [];
      let nName = '';
      let opType = 'Op';
      for (const f of nf) {
        if (f.tag === 1 && f.bytes) inputs.push(ONNX_STRING_DECODER.decode(f.bytes));
        else if (f.tag === 2 && f.bytes) outputs.push(ONNX_STRING_DECODER.decode(f.bytes));
        else if (f.tag === 3 && f.bytes) nName = ONNX_STRING_DECODER.decode(f.bytes);
        else if (f.tag === 4 && f.bytes) opType = ONNX_STRING_DECODER.decode(f.bytes);
      }
      const baseId=nName||(opType+"_"+parsedNodes.length);
      let uniqueId=baseId, seen=1;while(nodeIds.has(uniqueId))uniqueId=baseId+"#"+seen++;nodeIds.add(uniqueId);
      parsedNodes.push({
        id: uniqueId || `${opType}_${parsedNodes.length}`,
        name: nName || `${opType}_${parsedNodes.length}`,
        opType,
        inputs,
        outputs,
      });
    } else if (gf.tag === 2 && gf.bytes) {
      onnxGraphName = ONNX_STRING_DECODER.decode(gf.bytes);
    } else if (gf.tag === 5 && gf.bytes) {
      const absOff = gf.bytes.byteOffset - bytes.byteOffset;
      const t = decodeTensorProto(gf.bytes, absOff, onnxTensorFields);
      totalParams += t.elementCount;
      tensors.push(t);
      byteMapSegments.push({
        id: `tensor_${t.name}`,
        label: t.name,
        kind: 'tensor',
        byteOffset: t.byteOffset,
        byteLength: t.byteLength,
        tensorName: t.name,
        dtype: t.dtype,
      });
    } else {
      onnxGraphUnknownFields.push(new Uint8Array(gf.rawSlice));
    }
  }

  // Build authentic ONNX DAG from NodeProto edges
  const tensorSet = new Set(tensors.map((t) => t.name));
  const tensorMap = new Map(tensors.map((t) => [t.name, t]));
  const producerByOutput = new Map<string, string>();
  for (const n of parsedNodes) {
    for (const out of n.outputs) if(out)producerByOutput.set(out, n.id);
  }

  const graphNodes: GraphNode[] = parsedNodes.map((n, idx) => {
    const attached = n.inputs.filter((inp) => tensorSet.has(inp));
    const pCount = attached.reduce((sum, name) => sum + (tensorMap.get(name)?.elementCount ?? 0), 0);
    return {
      id: n.id,
      label: n.name,
      opType: n.opType,
      group: n.opType,
      layerIndex: idx,
      tensorNames: attached,
      paramCount: pCount,
      x: 120 + (idx % 2) * 300,
      y: 60 + Math.floor(idx / 2) * 116,
    };
  });

  const graphEdges: GraphEdge[] = [];
  for (const n of parsedNodes) {
    for (const inp of n.inputs) {
      if(!inp)continue;
      const fromId = producerByOutput.get(inp);
      if (fromId && fromId !== n.id) {
        graphEdges.push({ from: fromId, to: n.id, label: inp });
      }
    }
  }

  return {
    id: `onnx_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    fileName,
    format: 'onnx',
    formatVersion: `ONNX IR v${irVersion}`,
    byteSize: bytes.byteLength,
    arch: onnxGraphName,
    alignment: 1,
    endianness: 'le',
    isReadOnly: false,
    warnings: [],
    layoutFlags: [],
    metadata,
    tensors,
    byteMapSegments,
    graph: graphNodes.length > 0 ? { nodes: graphNodes, edges: graphEdges, evidence:"declared-onnx" } : buildInferredArchitectureGraph(tensors),
    totalParams,
    rawSource: {
      onnxUnknownFields,
      onnxNodesRaw,
      onnxTensorFields,
      onnxGraphUnknownFields,
      onnxGraphName,
      onnxMeta,
    },
  };
}

export function serializeONNX(
  model: UnifiedModel,
  metadata: MetadataEntry[],
  tensors: SerializableTensor[],
): Uint8Array {
  const activeMeta = metadata.filter((m) => !m.isDeleted);
  const metaMap = new Map(activeMeta.map((m) => [m.key, m.value]));

  const graphParts: Uint8Array[] = [];
  const names = new Set<string>();
  if (model.rawSource?.onnxNodesRaw) {
    for (const rawNode of model.rawSource.onnxNodesRaw) graphParts.push(rawNode);
  }
  graphParts.push(protoStringField(2, model.rawSource?.onnxGraphName ?? model.arch ?? 'main_graph'));
  for (const t of tensors) {
    if (names.has(t.name)) throw Error('Duplicate ONNX initializer: '+t.name);
    names.add(t.name);
    graphParts.push(protoBytesField(5, encodeTensorProto(t, model.rawSource?.onnxTensorFields?.get(t.name))));
  }
  if (model.rawSource?.onnxGraphUnknownFields) {
    for (const unk of model.rawSource.onnxGraphUnknownFields) graphParts.push(unk);
  }
  const graphPayload = concatBytes(graphParts);

  const modelParts: Uint8Array[] = [];
  const ir=exactONNXInt64(metaMap.get('onnx.ir_version')??model.rawSource?.onnxMeta?.irVersion??8);
  if(ir<0n||ir>BigInt(Number.MAX_SAFE_INTEGER))throw new Error('ONNX ir_version exceeds supported safe integer range');
  modelParts.push(protoVarintField(1,ir));
  if (metaMap.has('onnx.producer_name')) {
    modelParts.push(protoStringField(2, String(metaMap.get('onnx.producer_name'))));
  }
  if (metaMap.has('onnx.producer_version')) {
    modelParts.push(protoStringField(3, String(metaMap.get('onnx.producer_version'))));
  }
  if (metaMap.has('onnx.domain')) {
    modelParts.push(protoStringField(4, String(metaMap.get('onnx.domain'))));
  }
  if (metaMap.has('onnx.model_version')) {
    modelParts.push(protoVarintField(5,exactONNXInt64(metaMap.get('onnx.model_version'))));
  }
  if (metaMap.has('onnx.doc_string')) {
    modelParts.push(protoStringField(6, String(metaMap.get('onnx.doc_string'))));
  }
  modelParts.push(protoBytesField(7, graphPayload));

  for (const m of activeMeta) {
    if (!ONNX_RESERVED_META_KEYS.has(m.key)) {
      modelParts.push(protoBytesField(14, encodeStringStringEntry(m.key, String(m.value))));
    }
  }
  if (model.rawSource?.onnxUnknownFields) {
    for (const unk of model.rawSource.onnxUnknownFields) modelParts.push(unk);
  }

  return concatBytes(modelParts);
}

// ============================================================================
// NumPy .npy Binary Codec
// ============================================================================

const DTYPE_TO_NPY_DESCR: Record<string, string> = {
  F32: '<f4',
  F16: '<f2',
  F64: '<f8',
  I8: '|i1',
  U8: '|u1',
  BOOL: '|b1',
  I16: '<i2',
  U16: '<u2',
  I32: '<i4',
  U32: '<u4',
  I64: '<i8',
  U64: '<u8',
};

function parseNpyDescr(descr: string): { dtype: string; itemSize: number; isBigEndian: boolean } {
  const m = descr.match(/^([<>|=]?)([fiub])(\d+)$/);
  if (!m) {
    throw new Error(`Unsupported NumPy .npy dtype descriptor "${descr}"`);
  }
  const endian = m[1] || '=';
  const kind = m[2];
  const bytes = parseInt(m[3], 10);
  const isBigEndian = endian === '>';

  if (kind === 'f') {
    if (bytes === 2) return { dtype: 'F16', itemSize: 2, isBigEndian };
    if (bytes === 4) return { dtype: 'F32', itemSize: 4, isBigEndian };
    if (bytes === 8) return { dtype: 'F64', itemSize: 8, isBigEndian };
  } else if (kind === 'i') {
    if (bytes === 1) return { dtype: 'I8', itemSize: 1, isBigEndian: false };
    if (bytes === 2) return { dtype: 'I16', itemSize: 2, isBigEndian };
    if (bytes === 4) return { dtype: 'I32', itemSize: 4, isBigEndian };
    if (bytes === 8) return { dtype: 'I64', itemSize: 8, isBigEndian };
  } else if (kind === 'u') {
    if (bytes === 1) return { dtype: 'U8', itemSize: 1, isBigEndian: false };
    if (bytes === 2) return { dtype: 'U16', itemSize: 2, isBigEndian };
    if (bytes === 4) return { dtype: 'U32', itemSize: 4, isBigEndian };
    if (bytes === 8) return { dtype: 'U64', itemSize: 8, isBigEndian };
  } else if (kind === 'b' && bytes === 1) {
    return { dtype: 'BOOL', itemSize: 1, isBigEndian: false };
  }
  throw new Error(`Unsupported NumPy .npy dtype descriptor "${descr}"`);
}

function byteSwapElementsInPlace(buf: Uint8Array, itemSize: number): void {
  if (itemSize <= 1) return;
  for (let i = 0; i + itemSize <= buf.byteLength; i += itemSize) {
    for (let j = 0; j < itemSize >> 1; j++) {
      const tmp = buf[i + j];
      buf[i + j] = buf[i + itemSize - 1 - j];
      buf[i + itemSize - 1 - j] = tmp;
    }
  }
}

function transposeFortranToCOrder(raw: Uint8Array, shape: number[], itemSize: number): Uint8Array {
  if (shape.length <= 1) return raw;
  const totalElems = computeElementCount(shape);
  if (totalElems * itemSize > raw.byteLength) return raw;
  const out = new Uint8Array(totalElems * itemSize);

  // Compute C-order and Fortran-order strides in elements
  const rank = shape.length;
  const fStrides = new Array<number>(rank);
  fStrides[0] = 1;
  for (let d = 1; d < rank; d++) fStrides[d] = fStrides[d - 1] * shape[d - 1];

  const coords = new Array<number>(rank).fill(0);
  for (let cIdx = 0; cIdx < totalElems; cIdx++) {
    let fIdx = 0;
    for (let d = 0; d < rank; d++) fIdx += coords[d] * fStrides[d];
    const srcOff = fIdx * itemSize;
    const dstOff = cIdx * itemSize;
    for (let b = 0; b < itemSize; b++) out[dstOff + b] = raw[srcOff + b];

    // Increment multi-dimensional C-order coordinate
    for (let d = rank - 1; d >= 0; d--) {
      coords[d]++;
      if (coords[d] < shape[d]) break;
      coords[d] = 0;
    }
  }
  return out;
}

// Parse the three fields in a NumPy header without evaluating Python or
// inferring missing dimensions from the amount of data left in the file.
function npyHeader(text: string) {
  const invalid = () => Error('Invalid NumPy .npy header');
  if (!text.endsWith('\n')) throw invalid();
  const body = text.trim();
  if (!body.startsWith('{') || !body.endsWith('}')) throw invalid();
  const field = /\s*(['"])(descr|fortran_order|shape)\1\s*:\s*(?:(['"])([^'"]+)\3|(True|False)|\(([^()]*)\))\s*(,|(?=\}))/y;
  let descr: string | undefined, shape: number[] | undefined, isFortran: boolean | undefined;
  let pos = 1;
  for (let i = 0; i < 3; i++) {
    field.lastIndex = pos;
    const match = field.exec(body);
    if (!match) throw invalid();
    pos = field.lastIndex;
    if (match[2] === 'descr' && match[4]) descr = match[4];
    else if (match[2] === 'fortran_order' && match[5]) isFortran = match[5] === 'True';
    else if (match[2] === 'shape' && match[6] !== undefined) {
      const tuple = match[6].trim();
      const items = tuple ? tuple.split(',').map(d => d.trim()) : [];
      if (items.length === 1) throw invalid();
      if (items.at(-1) === '') items.pop();
      if (!items.every(d => /^(?:0|[1-9]\d*)$/.test(d))) throw invalid();
      shape = items.map(Number);
    } else throw invalid();
  }
  if (body.slice(pos).trim() !== '}' || !descr || !shape || isFortran === undefined) throw invalid();
  return {descr,shape,isFortran};
}

export function parseNpy(buffer: ArrayBuffer | Uint8Array, fileName: string): UnifiedModel {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (
    bytes.byteLength < 10 ||
    bytes[0] !== 0x93 ||
    bytes[1] !== 0x4e ||
    bytes[2] !== 0x55 ||
    bytes[3] !== 0x4d ||
    bytes[4] !== 0x50 ||
    bytes[5] !== 0x59
  ) {
    throw new Error('Invalid NumPy .npy magic header');
  }
  const major = bytes[6];
  const minor = bytes[7];
  if (![1,2,3].includes(major) || minor !== 0) throw Error('Unsupported NumPy .npy version');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let headerLen = 0;
  let headerStart = 10;
  if (major === 1) {
    headerLen = dv.getUint16(8, true);
    headerStart = 10;
  } else {
    if (bytes.byteLength < 12) {
      throw new Error('Truncated NumPy .npy v2+ header (< 12 bytes)');
    }
    headerLen = dv.getUint32(8, true);
    headerStart = 12;
  }
  const dataStart = headerStart + headerLen;
  if (dataStart > bytes.byteLength) {
    throw new Error('Truncated NumPy .npy header');
  }

  const {descr,shape,isFortran} = npyHeader(TEXT_DECODER.decode(bytes.subarray(headerStart,dataStart)));
  const { dtype, itemSize, isBigEndian } = parseNpyDescr(descr);
  const baseName = fileName.replace(/\.npy$/i, '') || 'array';
  const elementCount = checkedCount(shape);
  const expectedBytes = elementCount * itemSize;
  const actualBytes = bytes.byteLength - dataStart;
  if (actualBytes !== expectedBytes) {
    throw Error(`${actualBytes < expectedBytes ? 'Truncated' : 'Oversized'} NumPy .npy payload for "${baseName}": got ${actualBytes} bytes, expected ${expectedBytes}`);
  }
  // Buffer.slice() aliases the original input. Never swap its bytes in place.
  let rawSlice: Uint8Array = new Uint8Array(bytes.subarray(dataStart));

  const warnings: string[] = [];
  if (isBigEndian && itemSize > 1) {
    byteSwapElementsInPlace(rawSlice, itemSize);
    warnings.push(`Big-endian NumPy array (${descr}) normalized to little-endian ${dtype} in memory.`);
  }
  if (isFortran && shape.length >= 2) {
    rawSlice = transposeFortranToCOrder(rawSlice, shape, itemSize);
    warnings.push('Fortran column-major NumPy array transposed into C-order row-major layout.');
  }

  const tensor: TensorRecord = {
    name: baseName,
    dtype,
    physicalShape: shape,
    logicalShape: shape,
    elementCount,
    byteOffset: dataStart,
    relativeOffset: 0,
    byteLength: rawSlice.byteLength,
    layerIndex: 0,
    role: 'array',
    group: 'NumPy Array',
    isRawOnly: false,
    rawBytes: rawSlice,
  };

  return {
    id: `npy_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    fileName,
    format: 'npy',
    formatVersion: `NumPy v${major}.${minor}`,
    byteSize: bytes.byteLength,
    arch: 'numpy-tensor',
    alignment: 16,
    endianness: 'le',
    isReadOnly: false,
    warnings,
    layoutFlags: [],
    metadata: [
      { key: 'npy.descr', valueType: 'STRING', value: descr, originalValue: descr },
      { key: 'npy.fortran_order', valueType: 'BOOL', value: false, originalValue: isFortran },
    ],
    tensors: [tensor],
    byteMapSegments: [
      { id: 'npy_hdr', label: 'NumPy Header', kind: 'header', byteOffset: 0, byteLength: dataStart },
      { id: `tensor_${baseName}`, label: baseName, kind: 'tensor', byteOffset: dataStart, byteLength: rawSlice.byteLength, tensorName: baseName, dtype },
    ],
    graph: buildInferredArchitectureGraph([tensor]),
    totalParams: elementCount,
  };
}

export function supportsNpyDtype(dtype: string): boolean {
  return Object.hasOwn(DTYPE_TO_NPY_DESCR, dtype.toUpperCase());
}

export function serializeNpy(tensor: SerializableTensor): Uint8Array {
  const upper = tensor.dtype.toUpperCase();
  const descr = DTYPE_TO_NPY_DESCR[upper];
  if (!descr) {
    throw new Error(
      `Cannot serialize unsupported dtype "${tensor.dtype}" to NumPy .npy (promote to F16/F32/F64/integer first).`,
    );
  }
  if (checkedCount(tensor.logicalShape) * parseNpyDescr(descr).itemSize !== tensor.rawBytes.length) {
    throw Error('NumPy byte length mismatch for '+tensor.name);
  }
  const shapeTuple =
    tensor.logicalShape.length === 1
      ? `(${tensor.logicalShape[0]},)`
      : `(${tensor.logicalShape.join(', ')})`;
  const baseDict = `{'descr': '${descr}', 'fortran_order': False, 'shape': ${shapeTuple}, }`;
  const useV2 = baseDict.length + 1 > 65500;
  const prefixLen = useV2 ? 12 : 10;
  const unpaddedLen = prefixLen + baseDict.length + 1;
  const pad = (16 - (unpaddedLen % 16)) % 16;
  const dict = baseDict + ' '.repeat(pad) + '\n';
  const headerBytes = TEXT_ENCODER.encode(dict);
  const out = new Uint8Array(prefixLen + headerBytes.byteLength + tensor.rawBytes.byteLength);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, useV2 ? 0x02 : 0x01, 0x00], 0);
  const dv = new DataView(out.buffer);
  if (useV2) dv.setUint32(8, headerBytes.byteLength, true);
  else dv.setUint16(8, headerBytes.byteLength, true);
  out.set(headerBytes, prefixLen);
  out.set(tensor.rawBytes, prefixLen + headerBytes.byteLength);
  return out;
}

export const SUPPORTED_MODEL_FORMATS_LABEL = '.gguf, .safetensors, .onnx, .npy, .wmap, .moex';

export function formatUnsupportedModelError(fileName: string): string {
  return `Unsupported format for "${fileName}". Supported: ${SUPPORTED_MODEL_FORMATS_LABEL}.`;
}

export function describeStandaloneJsonError(fileName: string, jsonText: string): string {
  const isIndex = fileName.toLowerCase().endsWith('.index.json');
  const lead = `"${fileName}" is a SafeTensors shard index and cannot be opened alone. Select`;
  try {
    const wm = (JSON.parse(jsonText) as { weight_map?: Record<string, unknown> })?.weight_map;
    if (wm && typeof wm === 'object' && !Array.isArray(wm)) {
      const shards = Array.from(new Set(Object.values(wm).filter((v): v is string => typeof v === 'string' && v.trim().length > 0))).sort();
      const list = shards.length ? ` the referenced .safetensors shard(s) (${shards.slice(0, 5).join(', ')}${shards.length > 5 ? `, +${shards.length - 5} more` : ''})` : ' the corresponding .safetensors shards';
      return `${lead}${list} together with this index file.`;
    }
  } catch {
    if (isIndex) return `"${fileName}" is malformed SafeTensors index JSON. Select a valid .index.json with its .safetensors shards.`;
  }
  return isIndex
    ? `${lead} the corresponding .safetensors shards together with this index file.`
    : `Standalone JSON "${fileName}" is not a supported model checkpoint. Supported: ${SUPPORTED_MODEL_FORMATS_LABEL} (or .index.json with .safetensors shards).`;
}

const ONNX_LEN_TAGS = new Set([2, 3, 4, 6, 7, 8, 14, 20, 21, 22]);

function looksLikeOnnxProtobufHeader(bytes: Uint8Array, totalFileSize: number): boolean {
  if (bytes.byteLength < 2 || totalFileSize < 2) return false;
  let pos = 0, fields = 0, sawIr = false, sawGraph = false, trunc = false;
  const nextV = () => { try { return readVarint(bytes, pos); } catch { return null; } };
  while (pos < bytes.byteLength) {
    const k = nextV();
    if (!k) { if (pos > 0 && bytes.byteLength < totalFileSize) { trunc = true; break; } return false; }
    pos = k.next;
    const tag = Number(k.value >> 3n), wire = Number(k.value & 7n);
    if (tag <= 0 || tag > 100) return false;
    if (tag === 1 || tag === 5) {
      if (wire !== 0) return false;
      const v = nextV();
      if (!v) { if (bytes.byteLength < totalFileSize) { trunc = true; break; } return false; }
      if (tag === 1) { if (v.value < 1n || v.value > 1000n) return false; sawIr = true; }
      pos = v.next;
    } else if (ONNX_LEN_TAGS.has(tag)) {
      if (wire !== 2) return false;
      const l = nextV();
      if (!l) { if (bytes.byteLength < totalFileSize) { trunc = true; break; } return false; }
      pos = l.next;
      if (l.value < 0n || BigInt(pos) + l.value > BigInt(totalFileSize)) return false;
      if (tag === 7 && l.value > 0n) sawGraph = true;
      if (pos + Number(l.value) > bytes.byteLength) { fields++; trunc = true; break; }
      pos += Number(l.value);
    } else return false;
    fields++;
  }
  return sawGraph || (sawIr && (trunc || fields >= 2));
}

export function detectModelFormat(bytes: Uint8Array, fileName: string, totalFileSize = bytes.byteLength): DetectedModelFormat {
  if (bytes.byteLength >= 4) {
    if (bytes[0] === 0x47 && bytes[1] === 0x47 && bytes[2] === 0x55 && bytes[3] === 0x46) return 'gguf';
    if (bytes[0] === 0x4d && bytes[1] === 0x4f && bytes[2] === 0x45 && bytes[3] === 0x58) return 'moex';
    if (bytes[0] === 0x57 && bytes[1] === 0x4d && bytes[2] === 0x41 && bytes[3] === 0x50) return 'wmap';
    if (bytes[0] === 0x93 && bytes[1] === 0x4e && bytes[2] === 0x55 && bytes[3] === 0x4d) return 'npy';
  }
  if (bytes.byteLength >= 10 && bytes[8] === 0x7b) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const len = dv.getBigUint64(0, true);
    if (len > 0n && len <= BigInt(MAX_SAFETENSORS_HEADER_BYTES) && Number(len) + 8 <= totalFileSize) {
      return 'safetensors';
    }
  }
  const lower = fileName.toLowerCase();
  if (lower.endsWith('.gguf')) return 'gguf';
  if (lower.endsWith('.moex')) return 'moex';
  if (lower.endsWith('.safetensors')) return 'safetensors';
  if (lower.endsWith('.npy')) return 'npy';
  if (lower.endsWith('.wmap')) return 'wmap';
  if (lower.endsWith('.onnx')) return 'onnx';
  if (looksLikeOnnxProtobufHeader(bytes, totalFileSize)) return 'onnx';
  return 'unknown';
}

/**
 * Sniffs file format by reading ONLY the first 64 bytes via File.slice (zero-RAM for multi-GB files).
 */
export async function detectModelFormatFromFile(file: File): Promise<DetectedModelFormat> {
  const head = new Uint8Array(await file.slice(0, Math.min(64, file.size)).arrayBuffer());
  return detectModelFormat(head, file.name, file.size);
}

export async function parseShardedSafetensorsFiles(files: File[]): Promise<UnifiedModel> {
  const indexes = files.filter(f => f.name.toLowerCase().endsWith('.index.json'));
  if (indexes.length > 1) throw Error('Select only one SafeTensors index');
  const indexFile = indexes[0];
  const stFiles = files.filter((f) => f.name.toLowerCase().endsWith('.safetensors'));
  const indexText = indexFile ? await indexFile.text() : undefined;
  return parseShardedSafetensorsStreaming(
    stFiles.map((f) => createFileByteSource(f)),
    indexText,
  );
}

export { parseGGUF, parseGGUFStreaming };
