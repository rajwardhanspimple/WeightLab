import assert from 'node:assert/strict';
import test from 'node:test';

import * as realPatchAlgebra from '../../../src/engines/patchAlgebra';
import {
  createTensorRevisionTracker,
  executePatchGuardedEdit,
  registerPatchRecords,
  type PatchAlgebraLike,
  type PatchLedgerRef,
  type ToastKind,
} from '../../../src/core/editing/patchEditGuard';
import {
  decodeTensorBytesToFloat32,
  encodeFloat32ToTensorBytes,
  encodeScalarFloatBytes,
} from '../../../src/core/formats/quantCodecs';
import type { PatchRecord } from '../../../src/core/types';

interface SimulatedJournalEntry {
  seq: number;
  tensorName: string;
  editMode: string;
  beforeFloat?: Float32Array;
  afterFloat?: Float32Array;
  beforeRaw: Uint8Array;
  afterRaw: Uint8Array;
  patchRecords?: PatchRecord[];
}

function makeDeferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeBytes(len: number, fill: number): Uint8Array {
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i++) out[i] = (fill + i * 5) & 0xff;
  return out;
}

test('registerPatchRecords fails closed when patchAlgebra is unavailable', () => {
  const ledgerRef: PatchLedgerRef = { current: [] };
  const toasts: { kind: ToastKind; text: string }[] = [];
  const rec = realPatchAlgebra.makePatchRecord('p1', 'w.0', 0, makeBytes(16, 2), makeBytes(16, 1));

  const ok = registerPatchRecords({
    records: [rec],
    ledgerRef,
    patchAlgebra: null,
    onToast: (kind, text) => toasts.push({ kind, text }),
  });

  assert.equal(ok, false, 'must never return true when patchAlgebra is not loaded');
  assert.equal(ledgerRef.current.length, 0, 'ledger must remain untouched');
  assert.equal(toasts.length, 1);
  assert.equal(toasts[0].kind, 'error');
  assert.match(toasts[0].text, /not loaded/i);
});

test('rapid overlapping edits during patchAlgebra load never bypass conflict checks or write prematurely', async () => {
  const deferred = makeDeferred<PatchAlgebraLike>();
  let loadedPa: PatchAlgebraLike | null = null;
  const loadPatchAlgebra = () =>
    deferred.promise.then((mod) => {
      loadedPa = mod;
      return mod;
    });

  const baseRaw = makeBytes(32, 0);
  const rawOverlays = new Map<string, Uint8Array>();
  const journal: SimulatedJournalEntry[] = [];
  const ledgerRef: PatchLedgerRef = { current: [] };
  const toasts: { kind: ToastKind; text: string }[] = [];
  let epoch = 0;
  let seq = 1;

  const triggerEdit = (id: string, afterRaw: Uint8Array) =>
    executePatchGuardedEdit({
      getLoadedPatchAlgebra: () => loadedPa,
      loadPatchAlgebra,
      ledgerRef,
      getEpoch: () => epoch,
      onToast: (kind, text) => toasts.push({ kind, text }),
      buildPatchRecords: (pa) => {
        const before = rawOverlays.get('blk.0.weight') ?? baseRaw;
        return [pa.makePatchRecord(id, 'blk.0.weight', 0, afterRaw, before)];
      },
      commit: (records) => {
        const before = new Uint8Array(rawOverlays.get('blk.0.weight') ?? baseRaw);
        rawOverlays.set('blk.0.weight', afterRaw);
        journal.unshift({
          seq: seq++,
          tensorName: 'blk.0.weight',
          editMode: 'float_op',
          beforeRaw: before,
          afterRaw,
          patchRecords: records,
        });
      },
    });

  const edit1Bytes = makeBytes(32, 10);
  const edit2Bytes = makeBytes(32, 20);

  // Fire two rapid overlapping edits before patchAlgebra finishes loading
  const p1 = triggerEdit('edit_1', edit1Bytes);
  const p2 = triggerEdit('edit_2', edit2Bytes);

  // Neither edit may write overlays, journal, or ledger before patchAlgebra loads
  assert.equal(rawOverlays.size, 0, 'overlays must not be written before patchAlgebra loads');
  assert.equal(journal.length, 0, 'journal must not be written before patchAlgebra loads');
  assert.equal(ledgerRef.current.length, 0, 'ledger must stay empty before patchAlgebra loads');

  // Resolve patchAlgebra
  deferred.resolve(realPatchAlgebra);
  const [res1, res2] = await Promise.all([p1, p2]);

  assert.equal(res1, true, 'first edit should commit once patchAlgebra loads');
  assert.equal(res2, false, 'second overlapping edit with different bytes must abort on conflict');
  assert.equal(journal.length, 1, 'only the first edit should be in the journal');
  assert.deepEqual(rawOverlays.get('blk.0.weight'), edit1Bytes, 'overlay must retain first edit bytes');
  assert.equal(ledgerRef.current.length, 1);
  assert.equal(ledgerRef.current[0].id, 'edit_1');
  assert.equal(toasts.some((t) => t.kind === 'warn' && /Patch conflict aborted/.test(t.text)), true);
});

test('rapid non-overlapping edits on distinct tensors both commit after patchAlgebra loads', async () => {
  const deferred = makeDeferred<PatchAlgebraLike>();
  let loadedPa: PatchAlgebraLike | null = null;
  const loadPatchAlgebra = () =>
    deferred.promise.then((mod) => {
      loadedPa = mod;
      return mod;
    });

  const rawOverlays = new Map<string, Uint8Array>();
  const journal: SimulatedJournalEntry[] = [];
  const ledgerRef: PatchLedgerRef = { current: [] };
  const toasts: { kind: ToastKind; text: string }[] = [];
  let seq = 1;

  const triggerEdit = (id: string, tensorName: string, afterRaw: Uint8Array) =>
    executePatchGuardedEdit({
      getLoadedPatchAlgebra: () => loadedPa,
      loadPatchAlgebra,
      ledgerRef,
      getEpoch: () => 0,
      onToast: (kind, text) => toasts.push({ kind, text }),
      buildPatchRecords: (pa) => [pa.makePatchRecord(id, tensorName, 0, afterRaw, makeBytes(16, 0))],
      commit: (records) => {
        rawOverlays.set(tensorName, afterRaw);
        journal.unshift({
          seq: seq++,
          tensorName,
          editMode: 'float_op',
          beforeRaw: makeBytes(16, 0),
          afterRaw,
          patchRecords: records,
        });
      },
    });

  const pA = triggerEdit('edit_a', 'tensor.a', makeBytes(16, 3));
  const pB = triggerEdit('edit_b', 'tensor.b', makeBytes(16, 4));

  deferred.resolve(realPatchAlgebra);
  const [resA, resB] = await Promise.all([pA, pB]);

  assert.equal(resA, true);
  assert.equal(resB, true);
  assert.equal(journal.length, 2);
  assert.equal(ledgerRef.current.length, 2);
  assert.equal(toasts.length, 0);
});

test('undo during patchAlgebra load cancels pending edit; undo after commit rebuilds ledger cleanly', async () => {
  const deferred = makeDeferred<PatchAlgebraLike>();
  let loadedPa: PatchAlgebraLike | null = null;
  const loadPatchAlgebra = () =>
    deferred.promise.then((mod) => {
      loadedPa = mod;
      return mod;
    });

  const baseRaw = makeBytes(32, 0);
  const rawOverlays = new Map<string, Uint8Array>();
  const journal: SimulatedJournalEntry[] = [];
  const ledgerRef: PatchLedgerRef = { current: [] };
  const toasts: { kind: ToastKind; text: string }[] = [];
  let epoch = 0;
  let seq = 1;

  const undo = () => {
    epoch += 1;
    if (journal.length === 0) return;
    const top = journal.shift()!;
    rawOverlays.set(top.tensorName, top.beforeRaw);
    ledgerRef.current = loadedPa ? loadedPa.rebuildPatchLedger(journal) : [];
  };

  const triggerEdit = (id: string, afterRaw: Uint8Array) =>
    executePatchGuardedEdit({
      getLoadedPatchAlgebra: () => loadedPa,
      loadPatchAlgebra,
      ledgerRef,
      getEpoch: () => epoch,
      onToast: (kind, text) => toasts.push({ kind, text }),
      buildPatchRecords: (pa) => {
        const before = rawOverlays.get('blk.0.weight') ?? baseRaw;
        return [pa.makePatchRecord(id, 'blk.0.weight', 0, afterRaw, before)];
      },
      commit: (records) => {
        const before = new Uint8Array(rawOverlays.get('blk.0.weight') ?? baseRaw);
        rawOverlays.set('blk.0.weight', afterRaw);
        journal.unshift({
          seq: seq++,
          tensorName: 'blk.0.weight',
          editMode: 'float_op',
          beforeRaw: before,
          afterRaw,
          patchRecords: records,
        });
      },
    });

  // 1. Trigger edit while patchAlgebra is loading, then immediately undo
  const pendingEdit = triggerEdit('cancelled_edit', makeBytes(32, 7));
  undo();
  deferred.resolve(realPatchAlgebra);

  const cancelledResult = await pendingEdit;
  assert.equal(cancelledResult, false, 'edit must abort when undo occurs while patchAlgebra is loading');
  assert.equal(journal.length, 0);
  assert.equal(rawOverlays.size, 0);
  assert.equal(ledgerRef.current.length, 0);

  // 2. Now patchAlgebra is loaded: commit edit A, then undo, then commit conflicting edit B
  const editABytes = makeBytes(32, 11);
  const editBBytes = makeBytes(32, 22);

  assert.equal(await triggerEdit('edit_A', editABytes), true);
  assert.equal(journal.length, 1);
  assert.equal(ledgerRef.current.length, 1);

  // Conflicting edit B while edit A is active must abort
  assert.equal(await triggerEdit('edit_B_conflict', editBBytes), false);
  assert.equal(journal.length, 1);
  assert.deepEqual(rawOverlays.get('blk.0.weight'), editABytes);

  // Undo edit A => ledger rebuilt empty => edit B succeeds
  undo();
  assert.equal(journal.length, 0);
  assert.equal(ledgerRef.current.length, 0);
  assert.deepEqual(rawOverlays.get('blk.0.weight'), baseRaw);

  assert.equal(await triggerEdit('edit_B_after_undo', editBBytes), true);
  assert.equal(journal.length, 1);
  assert.equal(ledgerRef.current.length, 1);
  assert.equal(ledgerRef.current[0].id, 'edit_B_after_undo');
  assert.deepEqual(rawOverlays.get('blk.0.weight'), editBBytes);
});

test('patchAlgebra import failure aborts edit without mutating state and allows clean retry on recovery', async () => {
  let shouldFail = true;
  let loadedPa: PatchAlgebraLike | null = null;
  const loadPatchAlgebra = async (): Promise<PatchAlgebraLike> => {
    if (shouldFail) {
      throw new Error('Failed to fetch patchAlgebra chunk');
    }
    loadedPa = realPatchAlgebra;
    return realPatchAlgebra;
  };

  const baseRaw = makeBytes(32, 0);
  const rawOverlays = new Map<string, Uint8Array>();
  const journal: SimulatedJournalEntry[] = [];
  const ledgerRef: PatchLedgerRef = { current: [] };
  const toasts: { kind: ToastKind; text: string }[] = [];
  let seq = 1;

  const triggerEdit = (id: string, afterRaw: Uint8Array) =>
    executePatchGuardedEdit({
      getLoadedPatchAlgebra: () => loadedPa,
      loadPatchAlgebra,
      ledgerRef,
      getEpoch: () => 0,
      onToast: (kind, text) => toasts.push({ kind, text }),
      buildPatchRecords: (pa) => [pa.makePatchRecord(id, 'blk.0.weight', 0, afterRaw, baseRaw)],
      commit: (records) => {
        rawOverlays.set('blk.0.weight', afterRaw);
        journal.unshift({
          seq: seq++,
          tensorName: 'blk.0.weight',
          editMode: 'float_op',
          beforeRaw: baseRaw,
          afterRaw,
          patchRecords: records,
        });
      },
    });

  // 1. Import failure: must abort, emit error toast, and leave all state untouched
  const failedRes = await triggerEdit('edit_fail', makeBytes(32, 5));
  assert.equal(failedRes, false);
  assert.equal(rawOverlays.size, 0, 'overlays must remain untouched on import failure');
  assert.equal(journal.length, 0, 'journal must remain untouched on import failure');
  assert.equal(ledgerRef.current.length, 0, 'ledger must remain untouched on import failure');
  assert.equal(toasts.length, 1);
  assert.equal(toasts[0].kind, 'error');
  assert.match(toasts[0].text, /Failed to load patch conflict verifier/);

  // 2. Recovery: retry succeeds and subsequent conflicting edit is still caught
  shouldFail = false;
  const okBytes = makeBytes(32, 9);
  assert.equal(await triggerEdit('edit_retry_ok', okBytes), true);
  assert.equal(journal.length, 1);
  assert.deepEqual(rawOverlays.get('blk.0.weight'), okBytes);
  assert.equal(ledgerRef.current.length, 1);

  assert.equal(await triggerEdit('edit_retry_conflict', makeBytes(32, 19)), false);
  assert.equal(journal.length, 1);
  assert.deepEqual(rawOverlays.get('blk.0.weight'), okBytes);
});

test('delayed bulk operation rejects stale work when a newer single-cell edit lands and keeps float/raw undo snapshots synchronized', async () => {
  const deferred = makeDeferred<PatchAlgebraLike>();
  let loadedPa: PatchAlgebraLike | null = null;
  const loadPatchAlgebra = () =>
    deferred.promise.then((mod) => {
      loadedPa = mod;
      return mod;
    });

  const tensorA = 'blk.0.attn_q.weight';
  const tensorB = 'blk.0.attn_k.weight';
  const baseFloats = new Map<string, Float32Array>([
    [tensorA, new Float32Array([1.0, 2.0, 3.0, 4.0])],
    [tensorB, new Float32Array([5.0, 6.0, 7.0, 8.0])],
  ]);
  const baseRaws = new Map<string, Uint8Array>([
    [tensorA, encodeFloat32ToTensorBytes(baseFloats.get(tensorA)!, 'F32')],
    [tensorB, encodeFloat32ToTensorBytes(baseFloats.get(tensorB)!, 'F32')],
  ]);

  const floatOverlays = new Map<string, Float32Array>();
  const rawOverlays = new Map<string, Uint8Array>();
  const journal: SimulatedJournalEntry[] = [];
  const ledgerRef: PatchLedgerRef = { current: [] };
  const revisions = createTensorRevisionTracker();
  const toasts: { kind: ToastKind; text: string }[] = [];
  let seq = 1;

  const getLatestFloats = (name: string): Float32Array =>
    floatOverlays.get(name) ?? baseFloats.get(name)!;
  const getLatestRaw = (name: string): Uint8Array =>
    rawOverlays.get(name) ?? baseRaws.get(name)!;

  const runDelayedBulkScale = (tensorName: string, factor: number) => {
    const cur = getLatestFloats(tensorName);
    const nextFloats = new Float32Array(cur.length);
    for (let i = 0; i < cur.length; i++) nextFloats[i] = cur[i] * factor;

    let floatBefore: Float32Array = new Float32Array(0);
    let rawBefore: Uint8Array = new Uint8Array(0);
    let rawAfter: Uint8Array = new Uint8Array(0);
    let reDecoded: Float32Array = new Float32Array(0);

    return executePatchGuardedEdit({
      getLoadedPatchAlgebra: () => loadedPa,
      loadPatchAlgebra,
      ledgerRef,
      getEpoch: () => revisions.get(tensorName),
      onToast: (kind, text) => toasts.push({ kind, text }),
      staleToastMessage: `Bulk edit on ${tensorName} was skipped because a newer edit occurred while loading the patch verifier.`,
      buildPatchRecords: (pa) => {
        floatBefore = new Float32Array(getLatestFloats(tensorName));
        rawBefore = new Uint8Array(getLatestRaw(tensorName));
        rawAfter = encodeFloat32ToTensorBytes(nextFloats, 'F32');
        reDecoded = decodeTensorBytesToFloat32(rawAfter, 'F32', nextFloats.length);
        return [pa.makePatchRecord(`bulk_${tensorName}_${seq}`, tensorName, 0, rawAfter, rawBefore)];
      },
      commit: (records) => {
        rawOverlays.set(tensorName, rawAfter);
        floatOverlays.set(tensorName, reDecoded);
        revisions.bump(tensorName);
        journal.unshift({
          seq: seq++,
          tensorName,
          editMode: 'float_op',
          beforeFloat: floatBefore,
          afterFloat: reDecoded,
          beforeRaw: rawBefore,
          afterRaw: rawAfter,
          patchRecords: records,
        });
      },
    });
  };

  const editSingleCell = (tensorName: string, idx: number, newValue: number) => {
    const floatBefore = new Float32Array(getLatestFloats(tensorName));
    const rawBefore = new Uint8Array(getLatestRaw(tensorName));
    const floatAfter = new Float32Array(floatBefore);
    const rawAfter = new Uint8Array(rawBefore);
    const encoded = encodeScalarFloatBytes(newValue, 'F32');
    rawAfter.set(encoded, idx * 4);
    floatAfter[idx] = decodeTensorBytesToFloat32(encoded, 'F32', 1)[0];

    rawOverlays.set(tensorName, rawAfter);
    floatOverlays.set(tensorName, floatAfter);
    revisions.bump(tensorName);
    journal.unshift({
      seq: seq++,
      tensorName,
      editMode: 'float_op',
      beforeFloat: floatBefore,
      afterFloat: floatAfter,
      beforeRaw: rawBefore,
      afterRaw: rawAfter,
    });
  };

  const undo = () => {
    revisions.bumpAll();
    const top = journal.shift();
    if (!top) return;
    if (top.beforeFloat) floatOverlays.set(top.tensorName, top.beforeFloat);
    rawOverlays.set(top.tensorName, top.beforeRaw);
    ledgerRef.current = loadedPa ? loadedPa.rebuildPatchLedger(journal) : [];
  };

  // 1. Start delayed bulk edits on tensorA (10x) and tensorB (2x) while patchAlgebra is loading
  const bulkAPromise = runDelayedBulkScale(tensorA, 10);
  const bulkBPromise = runDelayedBulkScale(tensorB, 2);

  // 2. While both bulk edits are in flight, a single-cell edit lands on tensorA[1] = 99.5
  editSingleCell(tensorA, 1, 99.5);

  // 3. Resolve patchAlgebra and await both delayed bulk operations
  deferred.resolve(realPatchAlgebra);
  const [bulkAResult, bulkBResult] = await Promise.all([bulkAPromise, bulkBPromise]);

  // Stale bulk edit on tensorA must be rejected; unrelated tensorB bulk edit must succeed
  assert.equal(bulkAResult, false, 'delayed bulk edit on tensorA must abort after newer single-cell edit');
  assert.equal(bulkBResult, true, 'delayed bulk edit on unrelated tensorB must not be cancelled');
  assert.equal(
    toasts.some((t) => t.kind === 'warn' && t.text.includes(tensorA)),
    true,
    'stale bulk edit should emit a warning toast',
  );

  // 4. Verify final cell values on tensorA preserve the single-cell edit in both float and raw overlays
  const expectedA = [1.0, 99.5, 3.0, 4.0];
  assert.deepEqual(Array.from(getLatestFloats(tensorA)), expectedA);
  assert.deepEqual(
    Array.from(decodeTensorBytesToFloat32(getLatestRaw(tensorA), 'F32', 4)),
    expectedA,
    'raw overlay on tensorA must decode to the exact same values as float overlay',
  );

  // Verify tensorB final values match its committed bulk scale
  const expectedB = [10.0, 12.0, 14.0, 16.0];
  assert.deepEqual(Array.from(getLatestFloats(tensorB)), expectedB);
  assert.deepEqual(
    Array.from(decodeTensorBytesToFloat32(getLatestRaw(tensorB), 'F32', 4)),
    expectedB,
  );

  // 5. Verify float and raw undo snapshots in the journal stay strictly synchronized
  const tensorAEntries = journal.filter((e) => e.tensorName === tensorA);
  assert.equal(tensorAEntries.length, 1, 'only the single-cell edit should exist in journal for tensorA');
  const cellEntry = tensorAEntries[0];
  assert.deepEqual(Array.from(cellEntry.beforeFloat!), [1.0, 2.0, 3.0, 4.0]);
  assert.deepEqual(
    Array.from(decodeTensorBytesToFloat32(cellEntry.beforeRaw, 'F32', 4)),
    Array.from(cellEntry.beforeFloat!),
    'beforeRaw undo snapshot must match beforeFloat',
  );
  assert.deepEqual(Array.from(cellEntry.afterFloat!), expectedA);
  assert.deepEqual(
    Array.from(decodeTensorBytesToFloat32(cellEntry.afterRaw, 'F32', 4)),
    Array.from(cellEntry.afterFloat!),
    'afterRaw snapshot must match afterFloat',
  );

  // 6. Undo tensorB (top of journal) then undo tensorA single-cell edit; verify both float & raw restore cleanly
  undo();
  assert.deepEqual(Array.from(getLatestFloats(tensorB)), [5.0, 6.0, 7.0, 8.0]);
  assert.deepEqual(Array.from(decodeTensorBytesToFloat32(getLatestRaw(tensorB), 'F32', 4)), [5.0, 6.0, 7.0, 8.0]);

  undo();
  assert.deepEqual(Array.from(getLatestFloats(tensorA)), [1.0, 2.0, 3.0, 4.0]);
  assert.deepEqual(Array.from(decodeTensorBytesToFloat32(getLatestRaw(tensorA), 'F32', 4)), [1.0, 2.0, 3.0, 4.0]);
});
