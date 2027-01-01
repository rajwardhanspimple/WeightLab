import { parseExpertSliceKey } from '../../engines/moe/moeKeys';
import { decodeTensorBytesToFloat32, getDtypeSpecForName } from '../formats/quantCodecs';
import type { TensorRecord } from '../types';

/** One real tensor per plane. No synthesized bytes or repeated texture tiles. */
export const STACK_SIZE = 5;
export const PREVIEW_BYTES = 60;
export const EDIT_BYTES = 8;

export function hasExpertSliceOverlayForTensor(keys: Iterable<string>, tensorName: string): boolean {
  for (const key of keys) {
    if (parseExpertSliceKey(key)?.tensorName === tensorName) return true;
  }
  return false;
}

export function getBitPlaneLockReason(
  conflict: boolean,
  readOnly: boolean,
  layerOverride: boolean,
  expertOverlay: boolean,
  rawOnly: boolean,
  wmapTile: boolean,
  hydrating: boolean,
): string | null {
  if (conflict) return 'Conflicting MoE projection';
  if (readOnly) return 'Read-only model';
  if (layerOverride) return 'Layer binary override active';
  if (expertOverlay) return 'MoE 3D expert edit on this tensor';
  if (rawOnly) return 'Raw-only tensor';
  if (wmapTile) return 'Tiled .wmap tensor';
  if (hydrating) return 'Loading tensor bytes…';
  return null;
}

export function resolveSyncedBitCursor(byte: number | null, lower: number, length: number): number | null {
  return byte !== null && Number.isInteger(byte) && lower >= 0 && byte >= lower && byte < length ? byte * 8 : null;
}

export type NonFiniteKind = 'NaN' | 'Infinity' | 'NaN/Infinity';

export interface DecodedWeightPreview {
  label: string;
  before: number;
  after: number | null;
  beforeText: string;
  afterText: string | null;
  changed: boolean;
  isCurrentNonFinite: boolean;
  isProjectedNonFinite: boolean;
  targeted: boolean;
}

export interface BitFlipPreview {
  available: boolean;
  entries: DecodedWeightPreview[];
  currentNonFinite: NonFiniteKind | null;
  projectedNonFinite: NonFiniteKind | null;
}

export function formatPreviewFloat(v: number): string {
  if (Number.isNaN(v)) return 'NaN';
  if (!Number.isFinite(v)) return v > 0 ? '+Infinity' : '-Infinity';
  if (Object.is(v, -0)) return '-0';
  if (v === 0) return '0';
  const a = Math.abs(v);
  return a >= 1e5 || a < 1e-4 ? v.toExponential(4) : String(Number(v.toPrecision(6)));
}

export function classifyNonFinite(values: Iterable<number>): NonFiniteKind | null {
  let nan = false, inf = false;
  for (const v of values) {
    if (Number.isNaN(v)) nan = true;
    else if (!Number.isFinite(v)) inf = true;
    if (nan && inf) return 'NaN/Infinity';
  }
  return nan ? 'NaN' : inf ? 'Infinity' : null;
}

export function packedPairElementsInBlock(dtype: string, off: number): [number, number] | null {
  switch (dtype.toUpperCase()) {
    case 'NVFP4': {
      if (off < 4) return null;
      const q = off - 4, lo = ((q >> 3) << 4) + (q & 7);
      return [lo, lo + 8];
    }
    case 'MXFP4': return off >= 1 ? [off - 1, off + 15] : null;
    case 'Q4_0': return off >= 2 ? [off - 2, off + 14] : null;
    case 'Q4_K': {
      if (off < 16) return null;
      const q = off - 16, lo = ((q >> 5) << 6) + (q & 31);
      return [lo, lo + 32];
    }
    default: return null;
  }
}

const EMPTY_PREVIEW: BitFlipPreview = { available: false, entries: [], currentNonFinite: null, projectedNonFinite: null };

export function previewBitFlip(
  tensor: Pick<TensorRecord, 'elementCount' | 'isRawOnly' | 'wmapTile'>,
  dtype: string,
  raw: Uint8Array,
  byteIndex: number,
  bitFromLsb: number,
  editable: boolean,
  representativeElementIndex: number,
  isHeaderByte = false,
): BitFlipPreview {
  if (tensor.wmapTile || !Number.isSafeInteger(byteIndex) || byteIndex < 0 || byteIndex >= raw.length || bitFromLsb < 0 || bitFromLsb > 7) {
    return EMPTY_PREVIEW;
  }
  const upper = dtype.toUpperCase();
  const spec = getDtypeSpecForName(dtype);
  const blockBytes = Math.max(1, spec.bytesPerBlock);
  const blockElements = Math.max(1, spec.blockElements);
  const blockIndex = Math.floor(byteIndex / blockBytes);
  const off = byteIndex % blockBytes;
  const blockStart = blockIndex * blockBytes;
  const valid = Math.min(blockElements, Math.max(0, tensor.elementCount - blockIndex * blockElements));
  if (blockStart + blockBytes > raw.length || valid <= 0) return EMPTY_PREVIEW;

  const beforeBlock = raw.subarray(blockStart, blockStart + blockBytes);
  let afterBlock: Uint8Array | null = null;
  if (editable) {
    afterBlock = new Uint8Array(beforeBlock);
    afterBlock[off] ^= 1 << bitFromLsb;
  }

  if (upper === 'F64' || upper === 'I32' || upper === 'U32' || upper === 'I64' || upper === 'U64') {
    const read = (buf: Uint8Array): [number, string] => {
      const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
      if (upper === 'I64' || upper === 'U64') {
        const bi = upper === 'I64' ? dv.getBigInt64(0, true) : dv.getBigUint64(0, true);
        return [Number(bi), bi.toString()];
      }
      const n = upper === 'F64' ? dv.getFloat64(0, true) : upper === 'I32' ? dv.getInt32(0, true) : dv.getUint32(0, true);
      return [n, formatPreviewFloat(n)];
    };
    const [b, bText] = read(beforeBlock);
    const afterRes = afterBlock ? read(afterBlock) : null;
    const curNf = classifyNonFinite([b]);
    const projNf = afterRes ? classifyNonFinite([afterRes[0]]) : null;
    return {
      available: true,
      entries: [{
        label: 'Value', before: b, after: afterRes ? afterRes[0] : null,
        beforeText: bText, afterText: afterRes ? afterRes[1] : null,
        changed: afterRes !== null && (afterRes[1] !== bText || !Object.is(b, afterRes[0])),
        isCurrentNonFinite: curNf !== null, isProjectedNonFinite: projNf !== null, targeted: true,
      }],
      currentNonFinite: curNf, projectedNonFinite: projNf,
    };
  }
  if (tensor.isRawOnly) return EMPTY_PREVIEW;

  const bVals = decodeTensorBytesToFloat32(beforeBlock, upper, blockElements);
  if (!bVals.length) return EMPTY_PREVIEW;
  const aVals = afterBlock ? decodeTensorBytesToFloat32(afterBlock, upper, blockElements) : null;
  const mkEntry = (label: string, idx: number, targeted: boolean): DecodedWeightPreview => {
    const b = bVals[idx], a = aVals && idx < aVals.length ? aVals[idx] : null;
    return {
      label, before: b, after: a,
      beforeText: formatPreviewFloat(b), afterText: a !== null ? formatPreviewFloat(a) : null,
      changed: a !== null && !Object.is(b, a),
      isCurrentNonFinite: !Number.isFinite(b), isProjectedNonFinite: a !== null && !Number.isFinite(a), targeted,
    };
  };

  const pair = packedPairElementsInBlock(upper, off);
  if (pair) {
    const indices = pair.filter((i) => i >= 0 && i < valid && i < bVals.length);
    if (!indices.length) return EMPTY_PREVIEW;
    const entries = indices.map((el, pos) => mkEntry(`el ${el}`, el, pos === (bitFromLsb < 4 ? 0 : 1)));
    return {
      available: true, entries,
      currentNonFinite: classifyNonFinite(entries.map((e) => e.before)),
      projectedNonFinite: aVals ? classifyNonFinite(entries.map((e) => e.after!)) : null,
    };
  }

  const rep = Math.max(0, Math.min(valid - 1, bVals.length - 1, representativeElementIndex - blockIndex * blockElements));
  const entry = mkEntry(isHeaderByte ? `el ${rep}` : 'Value', rep, true);
  const limit = Math.min(valid, bVals.length);
  return {
    available: true, entries: [entry],
    currentNonFinite: classifyNonFinite(isHeaderByte ? bVals.subarray(0, limit) : [entry.before]),
    projectedNonFinite: aVals ? classifyNonFinite(isHeaderByte ? aVals.subarray(0, limit) : [entry.after!]) : null,
  };
}

export function binaryRows(bytes: Uint8Array, preview?: Uint8Array): string[] {
  const sample = (bytes.length ? bytes : preview)?.subarray(0, PREVIEW_BYTES);
  if (!sample?.length) return [];
  const width = Math.ceil(Math.sqrt(sample.length / 2.4));
  const rows: string[] = [];
  for (let i = 0; i < sample.length; i += width) {
    rows.push(Array.from(sample.subarray(i, i + width), binary).join(' '));
  }
  return rows;
}

export function binary(value: number): string {
  return value.toString(2).padStart(8, '0');
}

export function stackStart(selected: number, count: number) {
  return Math.max(0, Math.min(selected - Math.floor(STACK_SIZE / 2), count - STACK_SIZE));
}

/** The visible byte number is relative to the selected tensor, including in a partial load. */
export function pageStart(index: number, length: number): number {
  return Math.floor(Math.max(0, Math.min(index, length - 1)) / EDIT_BYTES) * EDIT_BYTES;
}

export type BinaryStackMode = 'Layers' | 'Tensors' | 'Experts';

export function availableStackModes(hasExperts: boolean): readonly BinaryStackMode[] {
  return hasExperts ? ['Layers', 'Tensors', 'Experts'] : ['Layers', 'Tensors'];
}

export function scopedByteLength(members: ReadonlyArray<{ byteLength: number }>): number {
  return members.reduce((sum, member) => sum + member.byteLength, 0);
}

export interface SlicePagerBounds {
  start: number;
  end: number;
  relStart: number;
  relEnd: number;
  relOffset: number;
  sliceLength: number;
}

export function slicePagerBounds(offset: number, lower: number, length: number): SlicePagerBounds {
  const sliceLength = Math.max(0, length - lower);
  const relOffset = Math.max(0, Math.min(offset - lower, Math.max(0, sliceLength - 1)));
  const relStart = pageStart(relOffset, sliceLength);
  const start = lower + relStart;
  const end = Math.min(length, start + EDIT_BYTES);
  const relEnd = Math.max(relStart, end - 1 - lower);
  return { start, end, relStart, relEnd, relOffset, sliceLength };
}

export function resolveRelativeByteOffset(
  relativeByte: number, lower: number, length: number,
): number | null {
  const sliceLength = length - lower;
  if (!Number.isInteger(relativeByte) || relativeByte < 0 || relativeByte >= sliceLength) {
    return null;
  }
  return lower + relativeByte;
}

export function canFlipByte(
  index: number, length: number, blockBytes: number, locked: boolean,
) {
  return !locked && Number.isSafeInteger(index) && index >= 0 && blockBytes > 0 &&
    (Math.floor(index / blockBytes) + 1) * blockBytes <= length;
}

export function clampBitCursor(
  storedCursor: number | undefined,
  lowerByte: number,
  lengthBytes: number,
  fallbackBit: number,
): number {
  const minBit = Math.max(0, Math.trunc(lowerByte)) * 8;
  const maxBit = Math.max(0, Math.trunc(lengthBytes)) * 8 - 1;
  if (maxBit < minBit) return minBit;
  const raw =
    storedCursor !== undefined && Number.isFinite(storedCursor)
      ? storedCursor
      : Number.isFinite(fallbackBit)
        ? fallbackBit
        : minBit;
  return Math.max(minBit, Math.min(maxBit, Math.trunc(raw)));
}
