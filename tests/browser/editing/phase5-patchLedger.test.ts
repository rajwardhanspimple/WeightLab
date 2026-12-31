import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeCompositeSegmentsDigest,
  makeHashOnlyPatchRecord,
  makePatchRecord,
  mergePatchSets,
  rebuildPatchLedger,
  type PatchLedgerJournalEntryLike,
} from '../../../src/engines/patchAlgebra';
import { sha256BytesHex } from '../../../src/core/sha256';
import { createMemoryByteSource, type CompositeByteSegment, type PatchRecord } from '../../../src/core/types';
import { mulberry32 } from '../../../src/core/weightMath';

function makeBytes(len: number, fill: number): Uint8Array {
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i++) out[i] = (fill + i * 7) & 0xff;
  return out;
}

test('PL-1: edit A -> undo -> paste different bytes over A range succeeds with no abort', () => {
  const tensor = 'blk.0.ffn_gate_exps.weight';
  const before = makeBytes(64, 1);
  const editA = makeBytes(64, 2);
  const pasteB = makeBytes(64, 3);

  const patchA = makePatchRecord('edit_A', tensor, 0, editA, before, ['expert:0:0']);
  const patchB = makePatchRecord('paste_B', tensor, 0, pasteB, before, ['expert:0:0']);

  // Journal has edit A (newest-first)
  const journalAfterA: PatchLedgerJournalEntryLike[] = [
    { seq: 1, tensorName: tensor, editMode: 'moe_edit', patchRecords: [patchA] },
  ];
  const ledgerAfterA = rebuildPatchLedger(journalAfterA);
  assert.equal(mergePatchSets(ledgerAfterA, [patchB]).conflicts.length, 1);

  // Undo edit A => journal empty => rebuilt ledger is empty => paste B succeeds!
  const ledgerAfterUndo = rebuildPatchLedger([]);
  const res = mergePatchSets(ledgerAfterUndo, [patchB]);
  assert.equal(res.conflicts.length, 0);
  assert.equal(res.merged.length, 1);
  assert.equal(res.merged[0].id, 'paste_B');
});

test('PL-2: edit A -> undo -> redo restores ledger so conflicting paste aborts again', () => {
  const tensor = 'blk.0.ffn_up_exps.weight';
  const before = makeBytes(64, 10);
  const editA = makeBytes(64, 20);
  const pasteB = makeBytes(64, 30);

  const patchA = makePatchRecord('edit_A', tensor, 64, editA, before);
  const patchB = makePatchRecord('paste_B', tensor, 64, pasteB, before);

  const entryA: PatchLedgerJournalEntryLike = {
    seq: 1,
    tensorName: tensor,
    editMode: 'moe_edit',
    patchRecords: [patchA],
  };

  // After undo
  assert.equal(rebuildPatchLedger([]).length, 0);

  // After redo (entryA pushed back onto journal)
  const ledgerAfterRedo = rebuildPatchLedger([entryA]);
  const res = mergePatchSets(ledgerAfterRedo, [patchB]);
  assert.equal(res.conflicts.length, 1);
  assert.equal(res.conflicts[0][0].id, 'edit_A');
  assert.equal(res.conflicts[0][1].id, 'paste_B');
});

test('PL-3: computeCompositeSegmentsDigest is segmentation-invariant and detects byte changes', async () => {
  const full = new Uint8Array(200);
  for (let i = 0; i < 120; i++) full[i] = (i * 13 + 5) & 0xff;
  // bytes 120..160 stay 0 (zeros segment)
  for (let i = 160; i < 200; i++) full[i] = (i * 29 + 11) & 0xff;

  const expected = sha256BytesHex(full);
  const src = createMemoryByteSource(full, 'pl3-composite-fixture');

  // 1 segment (single bytes buffer)
  const seg1: CompositeByteSegment[] = [{ kind: 'bytes', bytes: full }];
  // 4 mixed segments (bytes + slice + zeros + slice) with tiny chunk size to exercise streaming
  const seg4: CompositeByteSegment[] = [
    { kind: 'bytes', bytes: full.subarray(0, 50) },
    { kind: 'slice', source: src, start: 50, length: 70 },
    { kind: 'zeros', length: 40 },
    { kind: 'slice', source: src, start: 160, length: 40 },
  ];

  const d1 = await computeCompositeSegmentsDigest(seg1, 17);
  const d4 = await computeCompositeSegmentsDigest(seg4, 17);
  assert.equal(d1, expected);
  assert.equal(d4, expected);

  // Flip 1 bit -> digest changes
  const altered = new Uint8Array(full);
  altered[99] ^= 0x01;
  const dAlt = await computeCompositeSegmentsDigest([{ kind: 'bytes', bytes: altered }], 17);
  assert.notEqual(dAlt, expected);

  // Hash-only patch record supports conflict & idempotence without materializing afterBytes
  const pLayer = makeHashOnlyPatchRecord('layer_1', 'blk.0.ffn_gate_exps.weight', 0, 200, d1, sha256BytesHex(new Uint8Array(200)));
  const pSame = makeHashOnlyPatchRecord('layer_2', 'blk.0.ffn_gate_exps.weight', 0, 200, d4, sha256BytesHex(new Uint8Array(200)));
  const pDiff = makeHashOnlyPatchRecord('layer_3', 'blk.0.ffn_gate_exps.weight', 0, 200, dAlt, sha256BytesHex(new Uint8Array(200)));

  assert.equal(pLayer.afterBytes, undefined);
  assert.equal(mergePatchSets([pLayer], [pSame]).idempotent.length, 1);
  assert.equal(mergePatchSets([pLayer], [pDiff]).conflicts.length, 1);
});

test('PL-4: seeded push/undo/redo/revert sequence keeps rebuilt ledger identical to authoritative state', () => {
  const rng = mulberry32(5204);
  const tensors = ['t0', 't1', 't2'];
  const journalNewestFirst: PatchLedgerJournalEntryLike[] = [];
  const redoStack: PatchLedgerJournalEntryLike[] = [];
  let seq = 1;

  for (let step = 0; step < 80; step++) {
    const r = rng();
    if (r < 0.55) {
      // Push a non-conflicting patch on a fresh slot
      const t = tensors[Math.floor(rng() * tensors.length)];
      const slot = seq;
      const patch = makePatchRecord(
        `p_${seq}`,
        t,
        slot * 16,
        makeBytes(16, seq),
        makeBytes(16, 0),
      );
      const currentLedger = rebuildPatchLedger(journalNewestFirst);
      const merged = mergePatchSets(currentLedger, [patch]);
      assert.equal(merged.conflicts.length, 0);
      journalNewestFirst.unshift({ seq: seq++, tensorName: t, editMode: 'moe_edit', patchRecords: [patch] });
      redoStack.length = 0;
    } else if (r < 0.72 && journalNewestFirst.length > 0) {
      // Undo
      const top = journalNewestFirst.shift()!;
      redoStack.unshift(top);
    } else if (r < 0.88 && redoStack.length > 0) {
      // Redo
      const top = redoStack.shift()!;
      journalNewestFirst.unshift(top);
    } else if (journalNewestFirst.length > 0) {
      // Revert a tensor
      const t = tensors[Math.floor(rng() * tensors.length)];
      journalNewestFirst.unshift({ seq: seq++, tensorName: t, editMode: 'revert_tensor' });
      redoStack.length = 0;
    }

    // Compare newest-first rebuild vs chronological rebuild
    const chronological = [...journalNewestFirst].reverse();
    const fromNewest = rebuildPatchLedger(journalNewestFirst);
    const fromChrono = rebuildPatchLedger(chronological);
    assert.deepEqual(
      fromNewest.map((p: PatchRecord) => [p.id, p.tensorName, p.byteStart, p.byteEnd, p.afterSha256]),
      fromChrono.map((p: PatchRecord) => [p.id, p.tensorName, p.byteStart, p.byteEnd, p.afterSha256]),
    );
  }
});

test('PL-5: model switch (cleared journal) and revert_tensor clear prior ledger entries', () => {
  const p0 = makePatchRecord('p0', 't0', 0, makeBytes(32, 1), makeBytes(32, 0));
  const p1 = makePatchRecord('p1', 't1', 0, makeBytes(32, 2), makeBytes(32, 0));

  const journal: PatchLedgerJournalEntryLike[] = [
    { seq: 3, tensorName: 't0', editMode: 'revert_tensor' },
    { seq: 2, tensorName: 't1', editMode: 'moe_edit', patchRecords: [p1] },
    { seq: 1, tensorName: 't0', editMode: 'moe_edit', patchRecords: [p0] },
  ];

  // t0 reverted, t1 still active
  const afterRevert = rebuildPatchLedger(journal);
  assert.deepEqual(
    afterRevert.map((p) => p.id),
    ['p1'],
  );

  // Undoing the revert restores t0
  const afterUndoRevert = rebuildPatchLedger(journal.slice(1));
  assert.deepEqual(
    afterUndoRevert.map((p) => p.id),
    ['p0', 'p1'],
  );

  // Model switch clears journal => empty ledger
  assert.deepEqual(rebuildPatchLedger([]), []);
});

test('PL-6: revert_moe_expert with revertedSemanticDeps clears only that expert and restores on undo', () => {
  const tensor = 'blk.0.ffn_gate_exps.weight';
  const pE0 = makePatchRecord('p_e0', tensor, 0, makeBytes(32, 1), makeBytes(32, 0), ['expert:0:0']);
  const pE1 = makePatchRecord('p_e1', tensor, 32, makeBytes(32, 2), makeBytes(32, 0), ['expert:0:1']);

  const journal: PatchLedgerJournalEntryLike[] = [
    { seq: 3, tensorName: 'blk.0.E0', editMode: 'revert_moe_expert', revertedSemanticDeps: ['expert:0:0'] },
    { seq: 2, tensorName: tensor, editMode: 'moe_edit', patchRecords: [pE1] },
    { seq: 1, tensorName: tensor, editMode: 'moe_edit', patchRecords: [pE0] },
  ];

  // After reverting L0:E0, only L0:E1 remains active in ledger
  assert.deepEqual(
    rebuildPatchLedger(journal).map((p) => p.id),
    ['p_e1'],
  );

  // Undoing the expert revert restores L0:E0
  assert.deepEqual(
    rebuildPatchLedger(journal.slice(1)).map((p) => p.id),
    ['p_e0', 'p_e1'],
  );
});
