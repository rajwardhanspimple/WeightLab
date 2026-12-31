import { Sha256, sha256BytesHex } from '../core/sha256';
import type { CompositeByteSegment, EditModeKind, PatchRecord } from '../core/types';

export type { PatchRecord };

/**
 * Phase-1 patch-set algebra (pure core).
 *
 * A {@link PatchRecord} describes one contiguous byte range inside one tensor
 * being replaced: the SHA-256 of the bytes before the patch and of the bytes
 * after it (over that patch's own range), plus a copy of the after-bytes.
 *
 * Semantics
 * ---------
 * - **Conflict** (`patchesConflict`): same tensor, overlapping (non-empty)
 *   ranges, and different `afterSha256`. Identical after-bytes over an overlap
 *   are *idempotent*, not a conflict. Empty ranges never conflict.
 *   The comparison is over each patch's whole-range hash, so two patches whose
 *   ranges only partially overlap are flagged whenever their whole-range
 *   hashes differ — even if the bytes inside the overlap itself agree. That is
 *   deliberately conservative (advisory): hashes over different extents are
 *   not comparable byte-truthfully, so we refuse rather than guess.
 * - **Merge** (`mergePatchSets`): partitions `incoming` against `base` (and
 *   against earlier accepted incoming records) into `merged` (base + accepted,
 *   deterministically sorted), `conflicts` (pairs `[existing, incoming]`),
 *   and `idempotent` (incoming records already represented by an identical
 *   after-hash overlap). A conflict wins over idempotence when both match.
 *   Inputs are never mutated; the returned `merged` array is a fresh array
 *   (records themselves are shared by reference).
 * - **Semantic conflicts** (`findSemanticConflicts`): *non-overlapping* patches
 *   (byte conflicts are handled above) that nevertheless share a
 *   `semanticDeps` tag — e.g. two projections of the same expert edited
 *   independently. Different tensors trivially never byte-overlap, so
 *   cross-tensor tag sharing is reported here.
 * - **Order hazards** (`detectOrderHazards`): input order is application
 *   order. For each patch, its predecessor is the most recent earlier patch
 *   on the same tensor whose range overlaps it. If the later patch's
 *   `beforeSha256` differs from that predecessor's `afterSha256`, the chain
 *   is broken (something else rewrote those bytes in between, or the patch
 *   was built against a stale snapshot) and one hazard is reported for that
 *   link. Caveat, as with conflicts: hash equality is exact only when the
 *   ranges coincide; partial overlaps are flagged conservatively.
 *
 * Deterministic order everywhere is `(tensorName, byteStart, id)`, compared
 * with plain code-unit ordering (no locale dependence).
 */

// PatchRecord is defined in ./types (with optional afterBytes for hash-only composite patches)
// and re-exported above.

export interface MergePatchSetsResult {
  merged: PatchRecord[];
  /** Pairs `[existing, incoming]` that conflict. */
  conflicts: PatchRecord[][];
  /** Incoming records already represented in the merged set (identical after-bytes). */
  idempotent: PatchRecord[];
}

export interface SemanticConflict {
  a: PatchRecord;
  b: PatchRecord;
  sharedDeps: string[];
}

export interface OrderHazard {
  earlier: PatchRecord;
  later: PatchRecord;
}

/** Deterministic `(tensorName, byteStart, id)` ordering (`byteEnd` breaks full ties). */
export function comparePatchRecords(a: PatchRecord, b: PatchRecord): number {
  if (a.tensorName !== b.tensorName) return a.tensorName < b.tensorName ? -1 : 1;
  if (a.byteStart !== b.byteStart) return a.byteStart - b.byteStart;
  if (a.id !== b.id) return a.id < b.id ? -1 : 1;
  return a.byteEnd - b.byteEnd;
}

function rangesOverlap(a: PatchRecord, b: PatchRecord): boolean {
  return a.byteStart < b.byteEnd && b.byteStart < a.byteEnd;
}

function isEmptyRange(p: PatchRecord): boolean {
  return p.byteEnd <= p.byteStart;
}

/** Same tensor, overlapping range, identical after-hash: replaying is a no-op. */
function isIdempotentWith(a: PatchRecord, b: PatchRecord): boolean {
  return (
    a.tensorName === b.tensorName &&
    !isEmptyRange(a) &&
    !isEmptyRange(b) &&
    rangesOverlap(a, b) &&
    a.afterSha256 === b.afterSha256
  );
}

/**
 * Build a patch record, hashing both byte ranges synchronously (SHA-256 hex).
 * `afterBytes` is copied so later caller mutation cannot rewrite history.
 * `beforeBytesAtRange` should be the bytes currently occupying
 * `[byteStart, byteStart + afterBytes.byteLength)`; pass an empty array when
 * the before-bytes are unknown (conflict detection only needs the after-hash,
 * but order-hazard checks then compare against the empty hash).
 */
export function makePatchRecord(
  id: string,
  tensorName: string,
  byteStart: number,
  afterBytes: Uint8Array,
  beforeBytesAtRange: Uint8Array,
  semanticDeps?: string[],
): PatchRecord & { afterBytes: Uint8Array } {
  if (!Number.isInteger(byteStart) || byteStart < 0) {
    throw new RangeError(`makePatchRecord: byteStart must be a non-negative integer, got ${byteStart}`);
  }
  const record: PatchRecord & { afterBytes: Uint8Array } = {
    id,
    tensorName,
    byteStart,
    byteEnd: byteStart + afterBytes.byteLength,
    beforeSha256: sha256BytesHex(beforeBytesAtRange),
    afterSha256: sha256BytesHex(afterBytes),
    afterBytes: new Uint8Array(afterBytes),
  };
  if (semanticDeps !== undefined) record.semanticDeps = [...semanticDeps];
  return record;
}

/**
 * Build a hash-only patch record (no materialized `afterBytes`), used for
 * whole-tensor composite-segment pastes where materializing multi-GB buffers
 * would exhaust RAM. `afterSha256` is authoritative for conflict & idempotence.
 */
export function makeHashOnlyPatchRecord(
  id: string,
  tensorName: string,
  byteStart: number,
  byteEnd: number,
  afterSha256: string,
  beforeSha256: string,
  semanticDeps?: string[],
): PatchRecord {
  if (!Number.isInteger(byteStart) || byteStart < 0) {
    throw new RangeError(`makeHashOnlyPatchRecord: byteStart must be a non-negative integer, got ${byteStart}`);
  }
  if (!Number.isInteger(byteEnd) || byteEnd < byteStart) {
    throw new RangeError(`makeHashOnlyPatchRecord: byteEnd (${byteEnd}) must be an integer >= byteStart (${byteStart})`);
  }
  const record: PatchRecord = {
    id,
    tensorName,
    byteStart,
    byteEnd,
    beforeSha256,
    afterSha256,
  };
  if (semanticDeps !== undefined) record.semanticDeps = [...semanticDeps];
  return record;
}

const DEFAULT_COMPOSITE_HASH_CHUNK_BYTES = 4 * 1024 * 1024;

/**
 * Compute a streaming SHA-256 digest over the logical byte stream defined by
 * `CompositeByteSegment[]` without materializing the whole tensor in RAM.
 *
 * Segmentation-invariant by construction: splitting the same logical byte
 * sequence into 1 segment or N segments produces the exact same hex digest.
 */
export async function computeCompositeSegmentsDigest(
  segments: readonly CompositeByteSegment[],
  chunkBytes = DEFAULT_COMPOSITE_HASH_CHUNK_BYTES,
): Promise<string> {
  const safeChunk = Math.max(1, Math.floor(chunkBytes));
  const hasher = new Sha256();
  let zeroBuf: Uint8Array | null = null;

  for (const seg of segments) {
    if (seg.kind === 'bytes') {
      if (seg.bytes.byteLength > 0) hasher.update(seg.bytes);
    } else if (seg.kind === 'slice') {
      let offset = 0;
      while (offset < seg.length) {
        const len = Math.min(safeChunk, seg.length - offset);
        const chunk = await seg.source.readSlice(seg.start + offset, seg.start + offset + len);
        if (chunk.byteLength > 0) hasher.update(chunk);
        offset += len;
      }
    } else if (seg.kind === 'zeros') {
      let remaining = seg.length;
      if (remaining > 0 && !zeroBuf) {
        zeroBuf = new Uint8Array(Math.min(safeChunk, remaining));
      }
      while (remaining > 0) {
        const len = Math.min(safeChunk, remaining);
        if (!zeroBuf || zeroBuf.byteLength < len) {
          zeroBuf = new Uint8Array(len);
        }
        hasher.update(len === zeroBuf.byteLength ? zeroBuf : zeroBuf.subarray(0, len));
        remaining -= len;
      }
    }
  }

  return hasher.toHex();
}

export interface PatchLedgerJournalEntryLike {
  seq?: number;
  tensorName?: string;
  editMode?: EditModeKind | string;
  patchRecords?: readonly PatchRecord[];
  revertedSemanticDeps?: readonly string[];
}

/**
 * Derive the active patch ledger deterministically from the journal history.
 *
 * Entries are replayed in ascending `seq` order (falling back to input order
 * when `seq` is omitted), so both newest-first UI journals and chronological
 * logs replay identically. Legacy entries without `patchRecords` contribute
 * nothing (grandfathered). `revert_tensor` entries clear prior patches on
 * `entry.tensorName`, and entries with `revertedSemanticDeps` clear prior
 * patches carrying any matching semantic dependency (such as `expert:L:E`),
 * so undoing a revert restores them cleanly.
 */
export function rebuildPatchLedger(entries: readonly PatchLedgerJournalEntryLike[]): PatchRecord[] {
  if (entries.length === 0) return [];
  const indexed = entries.map((entry, idx) => ({ entry, idx }));
  indexed.sort((a, b) => {
    const aHasSeq = typeof a.entry.seq === 'number';
    const bHasSeq = typeof b.entry.seq === 'number';
    if (aHasSeq && bHasSeq && a.entry.seq !== b.entry.seq) {
      return (a.entry.seq as number) - (b.entry.seq as number);
    }
    return a.idx - b.idx;
  });

  let ledger: PatchRecord[] = [];
  for (const { entry } of indexed) {
    if (entry.editMode === 'revert_tensor' && entry.tensorName) {
      ledger = ledger.filter((p) => p.tensorName !== entry.tensorName);
    }
    if (entry.revertedSemanticDeps && entry.revertedSemanticDeps.length > 0) {
      const depSet = new Set(entry.revertedSemanticDeps);
      ledger = ledger.filter((p) => !p.semanticDeps?.some((dep) => depSet.has(dep)));
    }
    if (entry.patchRecords && entry.patchRecords.length > 0) {
      ledger = mergePatchSets(ledger, [...entry.patchRecords]).merged;
    }
  }
  return ledger;
}

/**
 * True when two patches would write different bytes over a shared range of
 * the same tensor. Identical after-bytes are idempotent (no conflict), and
 * empty ranges never conflict.
 */
export function patchesConflict(a: PatchRecord, b: PatchRecord): boolean {
  if (a.tensorName !== b.tensorName) return false;
  if (isEmptyRange(a) || isEmptyRange(b)) return false;
  if (!rangesOverlap(a, b)) return false;
  return a.afterSha256 !== b.afterSha256;
}

/**
 * Merge `incoming` into `base`, partitioning incoming records into accepted
 * (`merged`), byte-conflicting pairs, and idempotent duplicates. Incoming
 * records are also checked against earlier *accepted* incoming records, so a
 * batch that conflicts with itself is reported instead of silently merged.
 * Output order is deterministic: `(tensorName, byteStart, id)`.
 */
export function mergePatchSets(base: PatchRecord[], incoming: PatchRecord[]): MergePatchSetsResult {
  const merged = [...base];
  const conflicts: PatchRecord[][] = [];
  const idempotent: PatchRecord[] = [];

  const sortedIncoming = [...incoming].sort(comparePatchRecords);
  for (const inc of sortedIncoming) {
    const existing = [...merged].sort(comparePatchRecords);
    const conflictPartner = existing.find((p) => patchesConflict(p, inc));
    if (conflictPartner) {
      conflicts.push([conflictPartner, inc]);
      continue;
    }
    if (existing.some((p) => isIdempotentWith(p, inc))) {
      idempotent.push(inc);
      continue;
    }
    merged.push(inc);
  }

  merged.sort(comparePatchRecords);
  conflicts.sort((x, y) => comparePatchRecords(x[1], y[1]) || comparePatchRecords(x[0], y[0]));
  idempotent.sort(comparePatchRecords);
  return { merged, conflicts, idempotent };
}

/**
 * Flag pairs of non-overlapping patches that share `semanticDeps` tags.
 * Overlapping pairs are skipped (byte-level handling owns them); pairs are
 * emitted in deterministic `(tensorName, byteStart, id)` order with
 * `sharedDeps` deduplicated and sorted.
 */
export function findSemanticConflicts(patches: PatchRecord[]): SemanticConflict[] {
  const sorted = [...patches].sort(comparePatchRecords);
  const result: SemanticConflict[] = [];
  for (let i = 0; i < sorted.length; i++) {
    for (let j = i + 1; j < sorted.length; j++) {
      const a = sorted[i];
      const b = sorted[j];
      if (a.tensorName === b.tensorName && rangesOverlap(a, b)) continue;
      if (!a.semanticDeps?.length || !b.semanticDeps?.length) continue;
      const bDeps = new Set(b.semanticDeps);
      const sharedDeps = [...new Set(a.semanticDeps.filter((d) => bDeps.has(d)))].sort((x, y) =>
        x < y ? -1 : x > y ? 1 : 0,
      );
      if (sharedDeps.length > 0) result.push({ a, b, sharedDeps });
    }
  }
  return result;
}

/**
 * Detect broken patch chains. Input order is application order: for each
 * patch, its predecessor is the most recent earlier overlapping patch on the
 * same tensor; if `later.beforeSha256 !== earlier.afterSha256` the bytes the
 * later patch expected are not what its predecessor wrote, so one hazard is
 * emitted for that link. Empty ranges never participate.
 */
export function detectOrderHazards(patches: PatchRecord[]): OrderHazard[] {
  const hazards: OrderHazard[] = [];
  for (let laterIdx = 0; laterIdx < patches.length; laterIdx++) {
    const later = patches[laterIdx];
    if (isEmptyRange(later)) continue;
    let predecessor: PatchRecord | null = null;
    for (let i = laterIdx - 1; i >= 0; i--) {
      const cand = patches[i];
      if (cand.tensorName !== later.tensorName || isEmptyRange(cand)) continue;
      if (rangesOverlap(cand, later)) {
        predecessor = cand;
        break;
      }
    }
    if (predecessor && later.beforeSha256 !== predecessor.afterSha256) {
      hazards.push({ earlier: predecessor, later });
    }
  }
  return hazards;
}
