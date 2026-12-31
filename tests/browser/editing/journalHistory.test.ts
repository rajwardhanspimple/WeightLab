import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyJournalOverlayStep,
  applyOverlayMapPatch,
  applyOverlayTransition,
  type OverlayHistoryState,
} from '../../../src/core/editing/journalHistory';
import { makePatchRecord, rebuildPatchLedger } from '../../../src/engines/patchAlgebra';
import type { JournalEntry } from '../../../src/core/types';

function emptyState(): OverlayHistoryState {
  return {
    floatOverlays: new Map(),
    rawOverlays: new Map(),
    promotedDtypes: new Map(),
    gradOverlays: new Map(),
    expertSliceOverlays: new Map(),
    layerBinaryOverrides: new Map(),
    modifiedExperts: new Map(),
    expertBinaryDiffs: new Map(),
  };
}

function deriveModifiedTensorNames(state: OverlayHistoryState): Set<string> {
  const set = new Set<string>();
  for (const k of state.floatOverlays.keys()) set.add(k);
  for (const k of state.rawOverlays.keys()) set.add(k);
  for (const k of state.promotedDtypes.keys()) set.add(k);
  for (const k of state.layerBinaryOverrides.keys()) set.add(k);
  for (const k of state.expertSliceOverlays.keys()) {
    const sep = k.indexOf('::expert::');
    if (sep > 0) set.add(k.slice(0, sep));
  }
  return set;
}

function makeEntry(partial: Partial<JournalEntry> & Pick<JournalEntry, 'tensorName' | 'editMode'>): JournalEntry {
  return {
    id: `je_${partial.seq ?? 1}`,
    seq: partial.seq ?? 1,
    timestamp: 1700000000000,
    summary: partial.summary ?? 'test edit',
    affectedCount: partial.affectedCount ?? 1,
    maxAbsDelta: partial.maxAbsDelta ?? 0.5,
    hasNonFinite: partial.hasNonFinite ?? false,
    ...partial,
  };
}

test('JH-1: single edit from baseline -> undo deletes overlay keys and clears modifiedTensorNames; redo restores exact bytes', () => {
  const tensor = 'blk.0.attn_norm.weight';
  const afterFloat = new Float32Array([0.7777, 0.2, 0.3, 0.4]);
  const afterRaw = new Uint8Array(afterFloat.buffer.slice(0));

  const entry = makeEntry({
    seq: 1,
    tensorName: tensor,
    editMode: 'float_op',
    beforeFloat: undefined,
    afterFloat,
    beforeRaw: undefined,
    afterRaw,
  });

  // Apply edit (equivalent to redo from empty baseline)
  const afterEdit = applyJournalOverlayStep(emptyState(), entry, 'redo');
  assert.equal(afterEdit.floatOverlays.has(tensor), true);
  assert.equal(afterEdit.rawOverlays.has(tensor), true);
  assert.equal(deriveModifiedTensorNames(afterEdit).size, 1);

  // Full undo deletes clean keys so modifiedTensorNames returns to 0
  const afterUndo = applyJournalOverlayStep(afterEdit, entry, 'undo');
  assert.equal(afterUndo.floatOverlays.has(tensor), false);
  assert.equal(afterUndo.rawOverlays.has(tensor), false);
  assert.equal(deriveModifiedTensorNames(afterUndo).size, 0);

  // Redo restores exact float and raw bytes
  const afterRedo = applyJournalOverlayStep(afterUndo, entry, 'redo');
  assert.deepEqual(Array.from(afterRedo.floatOverlays.get(tensor)!), Array.from(afterFloat));
  assert.deepEqual(Array.from(afterRedo.rawOverlays.get(tensor)!), Array.from(afterRaw));
  assert.equal(deriveModifiedTensorNames(afterRedo).size, 1);
});

test('JH-2: two sequential edits on same tensor -> first undo keeps tensor dirty, second undo clears it', () => {
  const tensor = 'blk.0.attn_norm.weight';
  const float1 = new Float32Array([0.5, 0.2]);
  const raw1 = new Uint8Array(float1.buffer.slice(0));
  const float2 = new Float32Array([0.9, 0.2]);
  const raw2 = new Uint8Array(float2.buffer.slice(0));

  const edit1 = makeEntry({
    seq: 1,
    tensorName: tensor,
    editMode: 'float_op',
    beforeFloat: undefined,
    afterFloat: float1,
    beforeRaw: undefined,
    afterRaw: raw1,
  });
  const edit2 = makeEntry({
    seq: 2,
    tensorName: tensor,
    editMode: 'float_op',
    beforeFloat: new Float32Array(float1),
    afterFloat: float2,
    beforeRaw: new Uint8Array(raw1),
    afterRaw: raw2,
  });

  const s1 = applyJournalOverlayStep(emptyState(), edit1, 'redo');
  const s2 = applyJournalOverlayStep(s1, edit2, 'redo');
  assert.deepEqual(Array.from(s2.floatOverlays.get(tensor)!), Array.from(float2));
  assert.equal(deriveModifiedTensorNames(s2).size, 1);

  // Undo edit 2 -> tensor stays dirty with edit 1 values
  const afterUndo2 = applyJournalOverlayStep(s2, edit2, 'undo');
  assert.equal(afterUndo2.floatOverlays.has(tensor), true);
  assert.equal(afterUndo2.rawOverlays.has(tensor), true);
  assert.deepEqual(Array.from(afterUndo2.floatOverlays.get(tensor)!), Array.from(float1));
  assert.deepEqual(Array.from(afterUndo2.rawOverlays.get(tensor)!), Array.from(raw1));
  assert.equal(deriveModifiedTensorNames(afterUndo2).size, 1);

  // Undo edit 1 -> overlay keys deleted, tensor no longer modified
  const afterUndo1 = applyJournalOverlayStep(afterUndo2, edit1, 'undo');
  assert.equal(afterUndo1.floatOverlays.has(tensor), false);
  assert.equal(afterUndo1.rawOverlays.has(tensor), false);
  assert.equal(deriveModifiedTensorNames(afterUndo1).size, 0);

  // Double redo restores edit 2 byte-for-byte
  const redo1 = applyJournalOverlayStep(afterUndo1, edit1, 'redo');
  const redo2 = applyJournalOverlayStep(redo1, edit2, 'redo');
  assert.deepEqual(Array.from(redo2.floatOverlays.get(tensor)!), Array.from(float2));
  assert.deepEqual(Array.from(redo2.rawOverlays.get(tensor)!), Array.from(raw2));
});

test('JH-3: promote_dtype on clean tensor clears overlays and promotedDtypes on undo, and restores on redo', () => {
  const tensor = 'blk.0.ffn_down.weight';
  const afterFloat = new Float32Array([1.0, 2.0]);
  const afterRaw = new Uint8Array(afterFloat.buffer.slice(0));

  const promote = makeEntry({
    seq: 1,
    tensorName: tensor,
    editMode: 'promote_dtype',
    beforeFloat: undefined,
    afterFloat,
    beforeRaw: undefined,
    afterRaw,
    beforePromotedDtype: null,
    afterPromotedDtype: 'F32',
  });

  const promoted = applyJournalOverlayStep(emptyState(), promote, 'redo');
  assert.equal(promoted.promotedDtypes.get(tensor), 'F32');
  assert.equal(deriveModifiedTensorNames(promoted).size, 1);

  const undone = applyJournalOverlayStep(promoted, promote, 'undo');
  assert.equal(undone.promotedDtypes.has(tensor), false);
  assert.equal(undone.floatOverlays.has(tensor), false);
  assert.equal(undone.rawOverlays.has(tensor), false);
  assert.equal(deriveModifiedTensorNames(undone).size, 0);

  const redone = applyJournalOverlayStep(undone, promote, 'redo');
  assert.equal(redone.promotedDtypes.get(tensor), 'F32');
  assert.deepEqual(Array.from(redone.rawOverlays.get(tensor)!), Array.from(afterRaw));
});

test('JH-4: gradient_edit supports sequential undo/redo and deletes clean gradOverlays key on full undo', () => {
  const tensor = 'blk.0.attn_q.weight';
  const grad1 = new Float32Array([0.1, -0.2]);
  const grad2 = new Float32Array([0.05, -0.1]);

  const gEdit1 = makeEntry({
    seq: 1,
    tensorName: tensor,
    editMode: 'gradient_edit',
    beforeGrad: undefined,
    afterGrad: grad1,
  });
  const gEdit2 = makeEntry({
    seq: 2,
    tensorName: tensor,
    editMode: 'gradient_edit',
    beforeGrad: new Float32Array(grad1),
    afterGrad: grad2,
  });

  const s1 = applyJournalOverlayStep(emptyState(), gEdit1, 'redo');
  assert.deepEqual(Array.from(s1.gradOverlays.get(tensor)!), Array.from(grad1));

  const s2 = applyJournalOverlayStep(s1, gEdit2, 'redo');
  assert.deepEqual(Array.from(s2.gradOverlays.get(tensor)!), Array.from(grad2));

  // Undo second gradient edit -> restores grad1
  const undo2 = applyJournalOverlayStep(s2, gEdit2, 'undo');
  assert.equal(undo2.gradOverlays.has(tensor), true);
  assert.deepEqual(Array.from(undo2.gradOverlays.get(tensor)!), Array.from(grad1));

  // Undo first gradient edit -> deletes clean gradOverlays key
  const undo1 = applyJournalOverlayStep(undo2, gEdit1, 'undo');
  assert.equal(undo1.gradOverlays.has(tensor), false);

  // Redo both -> restores grad2
  const redo1 = applyJournalOverlayStep(undo1, gEdit1, 'redo');
  const redo2 = applyJournalOverlayStep(redo1, gEdit2, 'redo');
  assert.deepEqual(Array.from(redo2.gradOverlays.get(tensor)!), Array.from(grad2));
});

test('JH-5: revert_moe_expert captures slices/status/diffs, rebuilds patchLedger, and supports full undo/redo', () => {
  const gateTensor = 'blk.0.ffn_gate_exps.weight';
  const e0SliceKey = `${gateTensor}::expert::0`;
  const e1SliceKey = `${gateTensor}::expert::1`;
  const e0Id = 'L0:E0';
  const e1Id = 'L0:E1';
  const e0Bytes = new Uint8Array([1, 2, 3, 4]);
  const e1Bytes = new Uint8Array([5, 6, 7, 8]);
  const baseBytes = new Uint8Array([0, 0, 0, 0]);
  const e0Diff = { byteDiffPct: 100 };
  const e1Diff = { byteDiffPct: 100 };

  const patchE0 = makePatchRecord('patch_e0', gateTensor, 0, e0Bytes, baseBytes, ['expert:0:0']);
  const patchE1 = makePatchRecord('patch_e1', gateTensor, 4, e1Bytes, baseBytes, ['expert:0:1']);

  const editE0 = makeEntry({
    seq: 1,
    tensorName: gateTensor,
    editMode: 'moe_edit',
    beforeExpertSlices: new Map([[e0SliceKey, undefined]]),
    afterExpertSlices: new Map([[e0SliceKey, e0Bytes]]),
    beforeModifiedExperts: new Map([[e0Id, undefined]]),
    afterModifiedExperts: new Map([[e0Id, 'edited']]),
    beforeExpertBinaryDiffs: new Map([[e0Id, undefined]]),
    afterExpertBinaryDiffs: new Map([[e0Id, e0Diff]]),
    patchRecords: [patchE0],
  });

  const editE1 = makeEntry({
    seq: 2,
    tensorName: gateTensor,
    editMode: 'moe_edit',
    beforeExpertSlices: new Map([[e1SliceKey, undefined]]),
    afterExpertSlices: new Map([[e1SliceKey, e1Bytes]]),
    beforeModifiedExperts: new Map([[e1Id, undefined]]),
    afterModifiedExperts: new Map([[e1Id, 'edited']]),
    beforeExpertBinaryDiffs: new Map([[e1Id, undefined]]),
    afterExpertBinaryDiffs: new Map([[e1Id, e1Diff]]),
    patchRecords: [patchE1],
  });

  const revertE0 = makeEntry({
    seq: 3,
    tensorName: 'blk.0.E0',
    editMode: 'revert_moe_expert',
    beforeExpertSlices: new Map([[e0SliceKey, e0Bytes]]),
    afterExpertSlices: new Map([[e0SliceKey, undefined]]),
    beforeModifiedExperts: new Map([[e0Id, 'edited']]),
    afterModifiedExperts: new Map([[e0Id, undefined]]),
    beforeExpertBinaryDiffs: new Map([[e0Id, e0Diff]]),
    afterExpertBinaryDiffs: new Map([[e0Id, undefined]]),
    revertedSemanticDeps: ['expert:0:0'],
  });

  const s1 = applyJournalOverlayStep(emptyState(), editE0, 'redo');
  const s2 = applyJournalOverlayStep(s1, editE1, 'redo');
  const afterRevert = applyJournalOverlayStep(s2, revertE0, 'redo');

  // E0 removed, E1 preserved
  assert.equal(afterRevert.expertSliceOverlays.has(e0SliceKey), false);
  assert.equal(afterRevert.modifiedExperts.has(e0Id), false);
  assert.equal(afterRevert.expertBinaryDiffs.has(e0Id), false);
  assert.deepEqual(Array.from(afterRevert.expertSliceOverlays.get(e1SliceKey)!), Array.from(e1Bytes));
  assert.equal(afterRevert.modifiedExperts.get(e1Id), 'edited');

  // Patch ledger clears only E0 and keeps E1
  const journalAfterRevert = [revertE0, editE1, editE0];
  assert.deepEqual(
    rebuildPatchLedger(journalAfterRevert).map((p) => p.id),
    ['patch_e1'],
  );

  // Undo revert -> E0 overlays, status, diff, and patch ledger restored
  const afterUndoRevert = applyJournalOverlayStep(afterRevert, revertE0, 'undo');
  assert.deepEqual(Array.from(afterUndoRevert.expertSliceOverlays.get(e0SliceKey)!), Array.from(e0Bytes));
  assert.equal(afterUndoRevert.modifiedExperts.get(e0Id), 'edited');
  assert.deepEqual(afterUndoRevert.expertBinaryDiffs.get(e0Id), e0Diff);
  assert.deepEqual(
    rebuildPatchLedger([editE1, editE0]).map((p) => p.id),
    ['patch_e0', 'patch_e1'],
  );

  // Redo revert -> E0 cleared again
  const afterRedoRevert = applyJournalOverlayStep(afterUndoRevert, revertE0, 'redo');
  assert.equal(afterRedoRevert.expertSliceOverlays.has(e0SliceKey), false);
  assert.equal(afterRedoRevert.modifiedExperts.has(e0Id), false);
  assert.equal(afterRedoRevert.expertBinaryDiffs.has(e0Id), false);
  assert.deepEqual(
    rebuildPatchLedger(journalAfterRevert).map((p) => p.id),
    ['patch_e1'],
  );
});

test('JH-6: applyOverlayTransition preserves Map identity when deleting absent key and applyOverlayMapPatch applies deletes/sets', () => {
  const m = new Map<string, number>([['a', 1]]);
  assert.equal(applyOverlayTransition(m, 'missing', undefined), m);

  const m2 = applyOverlayTransition(m, 'a', undefined);
  assert.notEqual(m2, m);
  assert.equal(m2.has('a'), false);

  const patched = applyOverlayMapPatch(
    new Map<string, number>([
      ['a', 1],
      ['b', 2],
    ]),
    new Map<string, number | undefined>([
      ['a', undefined],
      ['c', 3],
    ]),
  );
  assert.equal(patched.has('a'), false);
  assert.equal(patched.get('b'), 2);
  assert.equal(patched.get('c'), 3);
});
