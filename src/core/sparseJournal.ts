import { isWideSourceScalar } from './quantCodecs';
import type { JournalEntry, SparseByteDelta, SparseFloatDelta } from './types';

export const DEFAULT_MAX_JOURNAL_BYTES = 64 * 1024 * 1024;
const ENTRY_OVERHEAD_BYTES = 256;

export function estimateJournalEntryBytes(entry: JournalEntry): number {
  let bytes = ENTRY_OVERHEAD_BYTES;
  if (entry.beforeFloat) bytes += entry.beforeFloat.byteLength;
  if (entry.afterFloat) bytes += entry.afterFloat.byteLength;
  if (entry.beforeRaw) bytes += entry.beforeRaw.byteLength;
  if (entry.afterRaw) bytes += entry.afterRaw.byteLength;
  if (entry.rawDelta) bytes += entry.rawDelta.before.byteLength + entry.rawDelta.after.byteLength;
  if (entry.floatDelta) bytes += entry.floatDelta.before.byteLength + entry.floatDelta.after.byteLength;
  if (entry.beforeExpertSlices) {
    for (const v of entry.beforeExpertSlices.values()) if (v) bytes += v.byteLength;
  }
  if (entry.afterExpertSlices) {
    for (const v of entry.afterExpertSlices.values()) if (v) bytes += v.byteLength;
  }
  if (entry.patchRecords) {
    for (const p of entry.patchRecords) if (p.afterBytes) bytes += p.afterBytes.byteLength;
  }
  return bytes;
}

export function enforceJournalByteBudget(
  entries: JournalEntry[],
  maxBytes: number = DEFAULT_MAX_JOURNAL_BYTES,
): { entries: JournalEntry[]; evictedCount: number; totalBytes: number } {
  const cap = Math.max(0, maxBytes);
  const kept: JournalEntry[] = [];
  let totalBytes = 0;
  for (let i = 0; i < entries.length; i++) {
    const entryBytes = estimateJournalEntryBytes(entries[i]);
    if (totalBytes + entryBytes > cap) {
      break;
    }
    kept.push(entries[i]);
    totalBytes += entryBytes;
  }
  return {
    entries: kept,
    evictedCount: entries.length - kept.length,
    totalBytes,
  };
}

export function applyRawDelta(target: Uint8Array, delta: SparseByteDelta, direction: 'undo' | 'redo'): void {
  const slice = direction === 'undo' ? delta.before : delta.after;
  if (slice.byteLength === 0 || delta.byteOffset < 0 || delta.byteOffset + slice.byteLength > target.byteLength) return;
  target.set(slice, delta.byteOffset);
}

export function applyFloatDelta(target: Float32Array, delta: SparseFloatDelta, direction: 'undo' | 'redo'): void {
  const slice = direction === 'undo' ? delta.before : delta.after;
  if (slice.length === 0 || delta.elementOffset < 0 || delta.elementOffset + slice.length > target.length) return;
  target.set(slice, delta.elementOffset);
}

export function countTensorNonFinite(dtype: string, floats: Float32Array, raw?: Uint8Array): number {
  const upper = dtype.toUpperCase();
  if (upper === 'F64' && raw) {
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    let count = 0;
    for (let k = 0; k + 8 <= raw.byteLength; k += 8) {
      if (!Number.isFinite(dv.getFloat64(k, true))) count++;
    }
    return count;
  }
  if (isWideSourceScalar(upper)) return 0;
  let count = 0;
  for (let i = 0; i < floats.length; i++) {
    if (!Number.isFinite(floats[i])) count++;
  }
  return count;
}

export function countF64RangeNonFinite(raw: Uint8Array, byteStart: number, byteLen: number): number {
  if (byteLen <= 0) return 0;
  const alignedStart = Math.floor(byteStart / 8) * 8;
  const alignedEnd = Math.min(raw.byteLength - (raw.byteLength % 8), Math.ceil((byteStart + byteLen) / 8) * 8);
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  let count = 0;
  for (let k = alignedStart; k + 8 <= alignedEnd; k += 8) {
    if (!Number.isFinite(dv.getFloat64(k, true))) count++;
  }
  return count;
}

export function countFloatSliceNonFinite(values: Float32Array): number {
  let count = 0;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) count++;
  }
  return count;
}
