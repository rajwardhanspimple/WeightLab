import type { ByteSliceSource, CompositeByteSegment } from './types';

export class FileByteSliceSource implements ByteSliceSource {
  readonly name: string;
  readonly size: number;
  private readonly file: Blob;

  constructor(file: Blob, name?: string) {
    this.file = file;
    this.name = name ?? ('name' in file && typeof (file as File).name === 'string' ? (file as File).name : 'blob.bin');
    this.size = file.size;
  }

  async readSlice(start: number, end: number): Promise<Uint8Array> {
    const s = Math.max(0, Math.min(this.size, start));
    const e = Math.max(s, Math.min(this.size, end));
    if (e <= s) return new Uint8Array(0);
    const buf = await this.file.slice(s, e).arrayBuffer();
    return new Uint8Array(buf);
  }

  sliceBlob(start: number, end: number): Blob {
    const s = Math.max(0, Math.min(this.size, start));
    const e = Math.max(s, Math.min(this.size, end));
    return this.file.slice(s, e);
  }
}

export class MemoryByteSliceSource implements ByteSliceSource {
  readonly name: string;
  readonly size: number;
  private readonly bytes: Uint8Array;

  constructor(bytes: Uint8Array, name = 'memory.bin') {
    this.bytes = bytes;
    this.name = name;
    this.size = bytes.byteLength;
  }

  async readSlice(start: number, end: number): Promise<Uint8Array> {
    const s = Math.max(0, Math.min(this.size, start));
    const e = Math.max(s, Math.min(this.size, end));
    return this.bytes.slice(s, e);
  }

  sliceBlob(start: number, end: number): Blob {
    const s = Math.max(0, Math.min(this.size, start));
    const e = Math.max(s, Math.min(this.size, end));
    return new Blob([toBlobPart(this.bytes.subarray(s, e))]);
  }
}

const SHARED_ZERO_BLOB_CHUNK = new Uint8Array(64 * 1024);

/**
 * Returns a BlobPart view over `bytes` without copying whenever backed by a
 * standard ArrayBuffer (falling back to a copy only for SharedArrayBuffer).
 */
export function toBlobPart(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  if (bytes.buffer instanceof ArrayBuffer) {
    return bytes as Uint8Array<ArrayBuffer>;
  }
  return new Uint8Array(bytes);
}

/**
 * Returns true iff every 'slice' segment in `segments` has a `sliceBlob` method.
 */
export function segmentsSupportBlobSlice(segments: CompositeByteSegment[]): boolean {
  for (const seg of segments) {
    if (seg.kind === 'slice' && seg.length > 0 && typeof seg.source.sliceBlob !== 'function') {
      return false;
    }
  }
  return true;
}

/**
 * Converts CompositeByteSegment[] directly into zero-copy BlobPart[] using
 * `source.sliceBlob` for 'slice' segments, direct Uint8Array views for 'bytes'
 * segments, and a shared zero-filled buffer for 'zeros' segments.
 */
export function buildBlobPartsFromCompositeSegments(segments: CompositeByteSegment[]): BlobPart[] {
  const parts: BlobPart[] = [];
  for (const seg of segments) {
    if (seg.kind === 'bytes') {
      if (seg.bytes.byteLength > 0) {
        parts.push(toBlobPart(seg.bytes));
      }
    } else if (seg.kind === 'slice') {
      if (seg.length <= 0) continue;
      if (typeof seg.source.sliceBlob !== 'function') {
        throw new Error(`ByteSliceSource "${seg.source.name}" does not support zero-copy sliceBlob`);
      }
      parts.push(seg.source.sliceBlob(seg.start, seg.start + seg.length));
    } else {
      let remaining = seg.length;
      while (remaining > 0) {
        const take = Math.min(remaining, SHARED_ZERO_BLOB_CHUNK.byteLength);
        parts.push(
          take === SHARED_ZERO_BLOB_CHUNK.byteLength
            ? SHARED_ZERO_BLOB_CHUNK
            : SHARED_ZERO_BLOB_CHUNK.subarray(0, take),
        );
        remaining -= take;
      }
    }
  }
  return parts;
}

/**
 * Builds a zero-copy Blob directly from CompositeByteSegment[].
 */
export function buildBlobFromCompositeSegments(
  segments: CompositeByteSegment[],
  type = 'application/octet-stream',
): Blob {
  return new Blob(buildBlobPartsFromCompositeSegments(segments), { type });
}

export class CompositeByteSliceSource implements ByteSliceSource {
  readonly name: string;
  readonly size: number;
  readonly segments: CompositeByteSegment[];
  private readonly offsets: number[];

  constructor(segments: CompositeByteSegment[], name = 'composite.bin') {
    this.name = name;
    this.segments = [];
    this.offsets = [];
    let total = 0;
    for (const seg of segments) {
      const len = seg.kind === 'bytes' ? seg.bytes.byteLength : seg.length;
      if (len <= 0) continue;
      this.segments.push(seg);
      this.offsets.push(total);
      total += len;
    }
    this.size = total;
  }

  async readSlice(start: number, end: number): Promise<Uint8Array> {
    const s = Math.max(0, Math.min(this.size, start));
    const e = Math.max(s, Math.min(this.size, end));
    const len = e - s;
    const out = new Uint8Array(len);
    if (len === 0 || this.segments.length === 0) return out;

    let lo = 0;
    let hi = this.segments.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.offsets[mid] <= s) lo = mid;
      else hi = mid - 1;
    }

    let writePos = 0;
    let cursor = s;
    for (let i = lo; i < this.segments.length && cursor < e; i++) {
      const seg = this.segments[i];
      const segStart = this.offsets[i];
      const segLen = seg.kind === 'bytes' ? seg.bytes.byteLength : seg.length;
      const segEnd = segStart + segLen;
      if (segEnd <= cursor) continue;
      const localStart = cursor - segStart;
      const take = Math.min(e - cursor, segLen - localStart);

      if (seg.kind === 'bytes') {
        out.set(seg.bytes.subarray(localStart, localStart + take), writePos);
      } else if (seg.kind === 'slice') {
        const chunk = await seg.source.readSlice(seg.start + localStart, seg.start + localStart + take);
        if (chunk.byteLength < take) {
          throw new Error(
            `Short read from "${seg.source.name}" at [${seg.start + localStart}, ${seg.start + localStart + take}): got ${chunk.byteLength} bytes, expected ${take}`,
          );
        }
        out.set(chunk.subarray(0, take), writePos);
      }
      // 'zeros' already zero-initialized in out
      writePos += take;
      cursor += take;
    }

    return out;
  }

  async *stream(chunkBytes = 4 * 1024 * 1024): AsyncGenerator<Uint8Array, void, void> {
    yield* streamByteSource(this, chunkBytes);
  }
}

export async function* streamByteSource(
  source: ByteSliceSource,
  chunkBytes = 4 * 1024 * 1024,
  start = 0,
  end = source.size,
): AsyncGenerator<Uint8Array, void, void> {
  const s = Math.max(0, Math.min(source.size, start));
  const e = Math.max(s, Math.min(source.size, end));
  const step = Math.max(1, chunkBytes);
  for (let pos = s; pos < e; pos += step) {
    const chunkEnd = Math.min(e, pos + step);
    const slice = await source.readSlice(pos, chunkEnd);
    yield slice;
  }
}

export function sliceCompositeSegments(
  segments: CompositeByteSegment[],
  start: number,
  end: number,
): CompositeByteSegment[] {
  if (end <= start) return [];
  const out: CompositeByteSegment[] = [];
  let cursor = 0;
  for (const seg of segments) {
    const segLen = seg.kind === 'bytes' ? seg.bytes.byteLength : seg.length;
    if (segLen <= 0) continue;
    const segStart = cursor;
    const segEnd = cursor + segLen;
    cursor = segEnd;
    if (segEnd <= start) continue;
    if (segStart >= end) break;

    const overlapStart = Math.max(start, segStart) - segStart;
    const overlapEnd = Math.min(end, segEnd) - segStart;
    const take = overlapEnd - overlapStart;
    if (take <= 0) continue;

    if (seg.kind === 'bytes') {
      out.push({ kind: 'bytes', bytes: seg.bytes.subarray(overlapStart, overlapEnd) });
    } else if (seg.kind === 'zeros') {
      out.push({ kind: 'zeros', length: take });
    } else {
      out.push({
        kind: 'slice',
        source: seg.source,
        start: seg.start + overlapStart,
        length: take,
      });
    }
  }
  return out;
}

export interface PriorityBytePatch {
  offset: number;
  bytes: Uint8Array;
  priority: number;
}

/**
 * Merges base segments with arbitrary overlapping byte patches using explicit priority
 * (higher priority wins on overlap; equal priority prefers later patch in input order).
 * Solves UB-025 so head/windowed float edits and expert-slice patches compose cleanly.
 */
export function buildPriorityTensorSegments(params: {
  totalLength: number;
  baseSegments: CompositeByteSegment[];
  patches: PriorityBytePatch[];
}): CompositeByteSegment[] {
  const { totalLength, baseSegments, patches } = params;
  if (totalLength <= 0) return [];

  const validPatches = patches
    .map((p, idx) => ({
      start: Math.max(0, Math.min(totalLength, p.offset)),
      end: Math.max(0, Math.min(totalLength, p.offset + p.bytes.byteLength)),
      offset: p.offset,
      bytes: p.bytes,
      priority: p.priority,
      order: idx,
    }))
    .filter((p) => p.end > p.start);

  if (validPatches.length === 0) {
    const sliced = sliceCompositeSegments(baseSegments, 0, totalLength);
    const covered = sliced.reduce((acc, s) => acc + (s.kind === 'bytes' ? s.bytes.byteLength : s.length), 0);
    if (covered < totalLength) {
      sliced.push({ kind: 'zeros', length: totalLength - covered });
    }
    return sliced;
  }

  const boundarySet = new Set<number>([0, totalLength]);
  for (const p of validPatches) {
    boundarySet.add(p.start);
    boundarySet.add(p.end);
  }
  const boundaries = Array.from(boundarySet).sort((a, b) => a - b);

  const result: CompositeByteSegment[] = [];
  for (let i = 0; i < boundaries.length - 1; i++) {
    const segStart = boundaries[i];
    const segEnd = boundaries[i + 1];
    if (segEnd <= segStart) continue;

    let winner: (typeof validPatches)[number] | null = null;
    for (const p of validPatches) {
      if (p.start <= segStart && p.end >= segEnd) {
        if (
          !winner ||
          p.priority > winner.priority ||
          (p.priority === winner.priority && p.order > winner.order)
        ) {
          winner = p;
        }
      }
    }

    if (winner) {
      const localStart = segStart - winner.offset;
      const localEnd = segEnd - winner.offset;
      result.push({ kind: 'bytes', bytes: winner.bytes.subarray(localStart, localEnd) });
    } else {
      const basePiece = sliceCompositeSegments(baseSegments, segStart, segEnd);
      const covered = basePiece.reduce((acc, s) => acc + (s.kind === 'bytes' ? s.bytes.byteLength : s.length), 0);
      result.push(...basePiece);
      if (covered < segEnd - segStart) {
        result.push({ kind: 'zeros', length: segEnd - segStart - covered });
      }
    }
  }

  return result;
}
