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
} from './types';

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
      shardPath.includes('..') ||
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

function checkedCount(shape: number[]): number {
  let count = 1;
  for (const d of shape) {
    if (!Number.isSafeInteger(d) || d < 0 || !Number.isSafeInteger(count * d)) {
      throw new Error('Invalid or unsafe tensor shape');
    }
    count *= d;
  }
  return count;
}

// JSON.parse keeps only the last occurrence of a key. Walk the already
// validated tokens so escaped spellings cannot hide a duplicate tensor.
function uniqueJson(text: string): unknown {
  const parsed = JSON.parse(text);
  const stack: Set<string>[] = [];
  const tokens = /[{}]|"(?:[^"\\]|\\.)*"(\s*:)?/g;
  for (const match of text.matchAll(tokens)) {
    if (match[0] === '{') stack.push(new Set());
    else if (match[0] === '}') stack.pop();
    else if (match[1]) {
      const key = JSON.parse(match[0].slice(0, -match[1].length));
      const keys = stack[stack.length - 1];
      if (keys.has(key)) throw new Error('Duplicate SafeTensors key: ' + key);
      keys.add(key);
    }
  }
  return parsed;
}

function parseSafetensorsHeaderInternal(
  headerBytes: Uint8Array,
  headerLen: number,
  totalFileSize: number,
  fileName: string,
  fullBytes?: Uint8Array,
  source?: ByteSliceSource,
): UnifiedModel {
  if (headerBytes.length !== headerLen || headerBytes[0] !== 123) throw new Error('Invalid SafeTensors header');
  const parsed = uniqueJson(ONNX_STRING_DECODER.decode(headerBytes)) as Record<string, unknown>;
  const dataStart = 8 + headerLen;
  const dataBytesTotal = totalFileSize - dataStart;

  const metadata: MetadataEntry[] = [];
  const rawMeta = parsed.__metadata__;
  if (rawMeta !== undefined) {
    if (!rawMeta || typeof rawMeta !== 'object' || Array.isArray(rawMeta)) throw new Error('Invalid SafeTensors metadata');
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
      throw new Error(`Non-contiguous gap of ${e.begin - cursor} bytes before "${e.name}"`);
    }
    cursor = e.end;
  }

  if (cursor !== dataBytesTotal) throw new Error('SafeTensors has unclaimed trailing data');
  const isDiskBacked = Boolean(source);
  const tensors: TensorRecord[] = [];
  let totalParams = 0;
  for (const e of entries) {
    const elementCount = checkedCount(e.shape);
    totalParams += elementCount;
    const absOffset = dataStart + e.begin;
    const byteLength = e.end - e.begin;
    const bitsPerElem = SAFETENSORS_DTYPE_BITS[e.dtype];
    if (bitsPerElem !== undefined) {
      const expectedBytes = Math.ceil((elementCount * bitsPerElem) / 8);
      if (byteLength !== expectedBytes) {
        throw new Error(
          `SafeTensors byte length mismatch for "${e.name}" (${e.dtype}, shape [${e.shape.join('×')}]): got ${byteLength} bytes, expected ${expectedBytes}`,
        );
      }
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
    graph: buildInferredArchitectureGraph(tensors),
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
export async function parseSafetensorsStreaming(source: ByteSliceSource, fileName: string): Promise<UnifiedModel> {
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
  return parseSafetensorsHeaderInternal(headerBytes, headerLen, source.size, fileName, undefined, source);
}

/**
 * Merges multiple sharded .safetensors files (+ optional model.safetensors.index.json)
 * into a single zero-RAM disk-backed UnifiedModel.
 */
export async function parseShardedSafetensorsStreaming(
  sources: ByteSliceSource[],
  indexJsonText?: string,
): Promise<UnifiedModel> {
  if (sources.length === 0) {
    throw new Error('No SafeTensors shard files provided');
  }
  if (sources.length === 1 && !indexJsonText) {
    return parseSafetensorsStreaming(sources[0], sources[0].name);
  }

  const warnings: string[] = [];
  let missingShardsList: string[] = [];
  if (indexJsonText) {
    const idx = uniqueJson(indexJsonText) as { weight_map?: Record<string, string> };
    if (idx.weight_map && typeof idx.weight_map === 'object') {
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
  }

  const orderedSources = [...sources].sort((a, b) => a.name.localeCompare(b.name));
  const shardModels: UnifiedModel[] = [];
  for (const src of orderedSources) {
    shardModels.push(await parseSafetensorsStreaming(src, src.name));
  }

  const owners = new Map<string, string>();
  const mergedTensors: TensorRecord[] = [];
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
      if (owners.has(t.name)) {
        throw new Error(`Duplicate tensor "${t.name}" in ${owners.get(t.name)} and ${sm.fileName}`);
      }
      owners.set(t.name, sm.fileName);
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
    graph: buildInferredArchitectureGraph(mergedTensors),
    totalParams,
    isDiskBacked: true,
    sourceFiles: orderedSources.map((s) => ({ name: s.name, size: s.size, source: s })),
    ...(missingShardsList.length > 0 ? { missingShards: missingShardsList } : {}),
    ...(indexJsonText ? { shardIndexJson: indexJsonText } : {}),
  };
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
  const headerObj: Record<string, unknown> = Object.create(null);
  const activeMeta = metadata.filter((m) => !m.isDeleted);
  if (activeMeta.length > 0) {
    const metaMap: Record<string, string> = Object.create(null);
    for (const m of activeMeta) {
      metaMap[m.key] = Array.isArray(m.value) ? JSON.stringify(m.value) : String(m.value);
    }
    headerObj.__metadata__ = metaMap;
  }

  let offset = 0;
  for (const t of tensors) {
    const upper = t.dtype.toUpperCase();
    if (!SAFETENSORS_VALID_DTYPES.has(upper)) {
      throw new Error(
        `Cannot serialize quantized/unsupported dtype "${t.dtype}" for tensor "${t.name}" to SafeTensors. Promote to F16/BF16/F32 first.`,
      );
    }
    if (t.name === '__metadata__' || Object.hasOwn(headerObj, t.name)) {
      throw new Error('Duplicate or reserved SafeTensors name: ' + t.name);
    }
    headerObj[t.name] = {
      dtype: upper,
      shape: t.logicalShape,
      data_offsets: [offset, offset + t.byteLength],
    };
    offset += t.byteLength;
  }

  const jsonBytes = TEXT_ENCODER.encode(JSON.stringify(headerObj));
  const headerBytes = new Uint8Array(8 + jsonBytes.byteLength);
  new DataView(headerBytes.buffer).setBigUint64(0, BigInt(jsonBytes.byteLength), true);
  headerBytes.set(jsonBytes, 8);

  const parts: BlobPart[] = [headerBytes.buffer];
  for (const t of tensors) {
    if (t.rawBytes) {
      const copy = new Uint8Array(t.rawBytes.byteLength);
      copy.set(t.rawBytes);
      parts.push(copy.buffer);
    } else if (t.source && t.source.sliceBlob && t.sourceByteOffset !== undefined) {
      parts.push(t.source.sliceBlob(t.sourceByteOffset, t.sourceByteOffset + t.byteLength));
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
  const headerObj: Record<string, unknown> = Object.create(null);
  const activeMeta = metadata.filter((m) => !m.isDeleted);
  if (activeMeta.length > 0) {
    const metaMap: Record<string, string> = Object.create(null);
    for (const m of activeMeta) {
      metaMap[m.key] = Array.isArray(m.value) ? JSON.stringify(m.value) : String(m.value);
    }
    headerObj.__metadata__ = metaMap;
  }

  let offset = 0;
  for (const t of tensors) {
    const upper = t.dtype.toUpperCase();
    if (!SAFETENSORS_VALID_DTYPES.has(upper)) {
      throw new Error(
        `Cannot serialize quantized/unsupported dtype "${t.dtype}" for tensor "${t.name}" to SafeTensors. Promote to F16/BF16/F32 first.`,
      );
    }
    if (t.name === '__metadata__' || Object.hasOwn(headerObj, t.name)) {
      throw new Error('Duplicate or reserved SafeTensors name: ' + t.name);
    }
    headerObj[t.name] = {
      dtype: upper,
      shape: t.logicalShape,
      data_offsets: [offset, offset + t.rawBytes.byteLength],
    };
    offset += t.rawBytes.byteLength;
  }

  const headerBytes = TEXT_ENCODER.encode(JSON.stringify(headerObj));
  const out = new Uint8Array(8 + headerBytes.byteLength + offset);
  const dv = new DataView(out.buffer);
  dv.setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);

  let pos = 8 + headerBytes.byteLength;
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
  14: 'C64',
  15: 'C128',
  16: 'BF16',
  17: 'F8_E4M3',
  18: 'F8_E4M3FNUZ',
  19: 'F8_E5M2',
  20: 'F8_E5M2FNUZ',
  21: 'U4',
  22: 'I4',
  23: 'F4',
  24: 'F8_E8M0',
  25: 'U2',
  26: 'I2',
};

const ONNX_RAW_BITS: Record<string, number> = {
  C64: 64, C128: 128, F8_E4M3FNUZ: 8, F8_E5M2FNUZ: 8,
  U4: 4, I4: 4, F4: 4, F8_E8M0: 8, U2: 2, I2: 2,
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
    if (shift === 63n && b > 1) throw new Error('Oversized protobuf varint');
    result |= BigInt(b & 0x7f) << shift;
    if ((b & 0x80) === 0) return { value: result, next: i };
    shift += 7n;
    if (shift > 70n) throw new Error('Malformed protobuf varint');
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

function* protoIntegers(field: ProtoField): Generator<bigint> {
  if (field.varint !== undefined) {
    yield field.varint;
  } else if (field.bytes) {
    for (let p = 0; p < field.bytes.length;) {
      const r = readVarint(field.bytes, p);
      yield r.value;
      p = r.next;
    }
  } else throw new Error('Invalid integer field in ONNX tensor');
}

function onnxSize(dtype: string, count: number): number {
  const bits = SAFETENSORS_DTYPE_BITS[dtype] ?? ONNX_RAW_BITS[dtype];
  const bytes = Math.ceil(count * bits / 8);
  if (!Number.isSafeInteger(bytes)) throw new Error('Unsupported ONNX dtype or unsafe tensor size: ' + dtype);
  return bytes;
}

function decodeTensorProto(buf: Uint8Array, absOffset: number): TensorRecord {
  const fields = decodeProtoFields(buf);
  const shape: number[] = [];
  let dataTypeId = 0;
  let name = '';
  const data: ProtoField[] = [];
  for (const f of fields) {
    if (f.tag === 1) {
      for (const d of protoIntegers(f)) shape.push(Number(d));
    } else if (f.tag === 2 && f.varint !== undefined) {
      dataTypeId = Number(f.varint);
    } else if (f.tag === 8 && f.bytes) {
      name = ONNX_STRING_DECODER.decode(f.bytes);
    } else if (f.tag === 3 || f.tag === 13 || (f.tag === 14 && f.varint !== 0n)) {
      throw new Error('Segmented or external ONNX tensor data cannot be preserved');
    } else if ([4, 5, 6, 7, 9, 10, 11].includes(f.tag)) {
      data.push(f);
    }
  }

  const dtype = ONNX_DTYPE_MAP[dataTypeId];
  if (!dtype) throw new Error(`Unsupported ONNX data type ${dataTypeId} for "${name}"`);
  const elementCount = checkedCount(shape);
  const size = onnxSize(dtype, elementCount);
  const mismatch = () => new Error(`Invalid ONNX payload for "${name}" (${dtype}, expected ${size} bytes)`);
  const first = data[0];
  const payload = first?.bytes ?? first?.fixed32 ?? first?.fixed64 ?? first?.rawSlice;
  const payloadAbsOffset = absOffset + (payload ? payload.byteOffset - buf.byteOffset : 0);

  let finalBytes: Uint8Array;
  if (first?.tag === 9) {
    if (data.length !== 1 || first.bytes?.length !== size) throw mismatch();
    finalBytes = new Uint8Array(first.bytes);
  } else {
    // TensorProto stores half words and packed sub-byte values as bit patterns
    // in int32_data. Keep all varints as bigint until the final width is known.
    const tag = [1, 14].includes(dataTypeId) ? 4 : [11, 15].includes(dataTypeId) ? 10 :
      dataTypeId === 7 ? 7 : [12, 13].includes(dataTypeId) ? 11 : 5;
    const width = tag === 4 ? 4 : tag === 10 || tag === 7 || dataTypeId === 13 ? 8 :
      [6, 12].includes(dataTypeId) ? 4 : [4, 5, 10, 16].includes(dataTypeId) ? 2 : 1;
    // Every encoded word consumes at least one byte. Do not allocate based on unchecked dimensions.
    if (size > buf.length * width) throw mismatch();
    finalBytes = new Uint8Array(size);
    const view = new DataView(finalBytes.buffer);
    let pos = 0;
    for (const f of data) {
      if (f.tag !== tag) throw mismatch();
      if (tag === 4 || tag === 10) {
        const bytes = f.bytes ?? (tag === 4 ? f.fixed32 : f.fixed64);
        if (!bytes || bytes.length % width || pos + bytes.length > size) throw mismatch();
        finalBytes.set(bytes, pos);
        pos += bytes.length;
      } else {
        for (const n of protoIntegers(f)) {
          if (pos + width > size) throw mismatch();
          if (width === 8) view.setBigUint64(pos, n, true);
          else {
            const value = tag === 5 ? Number(BigInt.asIntN(32, n)) : Number(n);
            if (tag === 11 && n > 0xffffffffn) throw mismatch();
            if (width === 4) view.setUint32(pos, value, true);
            else if (width === 2) view.setUint16(pos, value, true);
            else view.setUint8(pos, value);
          }
          pos += width;
        }
      }
    }
    if (pos !== size) throw mismatch();
  }
  const { layerIndex, role, group } = inferTensorLayerAndRole(name);
  return {
    name,
    dtype,
    physicalShape: shape,
    logicalShape: shape,
    elementCount,
    byteOffset: payloadAbsOffset,
    relativeOffset: payloadAbsOffset,
    byteLength: finalBytes.byteLength,
    layerIndex,
    role,
    group,
    isRawOnly: Object.hasOwn(ONNX_RAW_BITS, dtype),
    rawBytes: finalBytes,
  };
}

export function encodeTensorProto(t: SerializableTensor): Uint8Array {
  const parts: Uint8Array[] = [];
  for (const d of t.logicalShape) {
    parts.push(protoVarintField(1, d));
  }
  const dtype = t.dtype.toUpperCase();
  const dt = DTYPE_TO_ONNX[dtype];
  if (!dt) throw new Error(`Cannot store ${dtype} in ONNX. Convert "${t.name}" to a supported dtype first.`);
  if (t.rawBytes.length !== onnxSize(dtype, checkedCount(t.logicalShape))) {
    throw new Error('ONNX byte length mismatch for ' + t.name);
  }
  parts.push(protoVarintField(2, dt));
  parts.push(protoStringField(8, t.name));
  parts.push(protoBytesField(9, t.rawBytes));
  return concatBytes(parts);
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
  const initializerNames = new Set<string>();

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
      const t = decodeTensorProto(gf.bytes, absOff);
      if (initializerNames.has(t.name)) throw new Error('Duplicate ONNX initializer: ' + t.name);
      initializerNames.add(t.name);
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
  if (model.rawSource?.onnxNodesRaw) {
    for (const rawNode of model.rawSource.onnxNodesRaw) graphParts.push(rawNode);
  }
  graphParts.push(protoStringField(2, model.rawSource?.onnxGraphName ?? model.arch ?? 'main_graph'));
  for (const t of tensors) {
    graphParts.push(protoBytesField(5, encodeTensorProto(t)));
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
  if (major < 1 || major > 3 || minor !== 0) throw new Error('Unsupported NumPy version');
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

  if (bytes[dataStart - 1] !== 10 || dataStart % 16 !== 0) throw new Error('Invalid NumPy header padding');
  const header = ONNX_STRING_DECODER.decode(bytes.subarray(headerStart, dataStart)).trim();
  const invalid = () => new Error('Invalid NumPy header dictionary');
  if (!header.startsWith('{') || !header.endsWith('}')) throw invalid();
  // Accept any order and either quote style, but consume the whole dictionary.
  const field = /\s*(['"])(descr|shape|fortran_order)\1\s*:\s*(?:(['"])([^'"]+)\3|\(([^()]*)\)|(True|False))\s*(,|(?=\}))/y;
  const seen = new Set<string>();
  let descr = '';
  let shape: number[] = [];
  let isFortran = false;
  let pos = 1;
  while (header.slice(pos, -1).trim()) {
    field.lastIndex = pos;
    const m = field.exec(header);
    if (!m || seen.has(m[2])) throw invalid();
    pos = field.lastIndex;
    seen.add(m[2]);
    if (m[2] === 'descr' && m[4]) descr = m[4];
    else if (m[2] === 'fortran_order' && m[6]) isFortran = m[6] === 'True';
    else if (m[2] === 'shape' && m[5] !== undefined) {
      const tuple = m[5].trim();
      if (tuple) {
        if (!tuple.includes(',')) throw invalid();
        shape = tuple.replace(/,$/, '').split(',').map(s => {
          if (!/^\s*(0|[1-9]\d*)\s*$/.test(s)) throw invalid();
          return Number(s);
        });
      }
    } else throw invalid();
  }
  if (seen.size !== 3) throw invalid();
  const { dtype, itemSize, isBigEndian } = parseNpyDescr(descr);
  let rawSlice: Uint8Array = new Uint8Array(bytes.subarray(dataStart));
  const baseName = fileName.replace(/\.npy$/i, '') || 'array';
  const elementCount = checkedCount(shape);
  const expectedBytes = elementCount * itemSize;
  if (rawSlice.byteLength < expectedBytes) {
    throw new Error(
      `Truncated NumPy .npy payload for "${baseName}": got ${rawSlice.byteLength} bytes, expected ${expectedBytes}`,
    );
  }
  if (rawSlice.byteLength > expectedBytes) {
    throw new Error('NumPy payload exceeds declared shape');
  }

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

export function serializeNpy(tensor: SerializableTensor): Uint8Array {
  const upper = tensor.dtype.toUpperCase();
  const descr = DTYPE_TO_NPY_DESCR[upper];
  if (!descr) {
    throw new Error(
      `Cannot serialize unsupported dtype "${tensor.dtype}" to NumPy .npy (promote to F16/F32/F64/integer first).`,
    );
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
  const indexFile = files.find((f) => f.name.toLowerCase().endsWith('.index.json'));
  const stFiles = files.filter((f) => f.name.toLowerCase().endsWith('.safetensors'));
  const indexText = indexFile ? await indexFile.text() : undefined;
  return parseShardedSafetensorsStreaming(
    stFiles.map((f) => createFileByteSource(f)),
    indexText,
  );
}

export { parseGGUF, parseGGUFStreaming };
