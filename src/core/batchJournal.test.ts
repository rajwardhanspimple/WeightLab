import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyBatchTensorOverlayTransition,
  applyGradEditOverlayTransition,
  formatGradientOpSummary,
  isMicroLlamaDemoCompatible,
} from './batchJournal';
import { loadDemoGradientModel, loadDemoModel, loadDemoVariantB } from './demoModels';
import { makePatchRecord, rebuildPatchLedger } from './patchAlgebra';
import type { JournalBatchTensorSnapshot, JournalEntry, PatchRecord } from './types';

test('BJ-1: batch undo restores pre-batch overlays and deletes clean tensors; redo reapplies all 39', () => {
  const preExistingName = 'blk.0.attn_q.weight';
  const priorFloat = new Float32Array([1.5, -2.5]);
  const priorRaw = new Uint8Array([10, 20, 30, 40]);

  const batchTensors: JournalBatchTensorSnapshot[] = [];
  const floatOverlays = new Map<string, Float32Array>([[preExistingName, priorFloat]]);
  const rawOverlays = new Map<string, Uint8Array>([[preExistingName, priorRaw]]);

  for (let i = 0; i < 39; i++) {
    const tensorName = i === 0 ? preExistingName : `blk.${i}.weight`;
    const beforeHadFloatOverlay = i === 0;
    const beforeHadRawOverlay = i === 0;
    const beforeFloat = i === 0 ? new Float32Array(priorFloat) : new Float32Array([i, i + 1]);
    const afterFloat = new Float32Array([i + 100, i + 101]);
    const beforeRaw = i === 0 ? new Uint8Array(priorRaw) : new Uint8Array([i, 0, 0, 0]);
    const afterRaw = new Uint8Array([i, 1, 2, 3]);

    floatOverlays.set(tensorName, afterFloat);
    rawOverlays.set(tensorName, afterRaw);
    batchTensors.push({
      tensorName,
      beforeFloat,
      afterFloat,
      beforeRaw,
      afterRaw,
      beforeHadFloatOverlay,
      beforeHadRawOverlay,
      affectedCount: 2,
      maxAbsDelta: 100,
      hasNonFinite: false,
    });
  }

  assert.equal(floatOverlays.size, 39);
  assert.equal(rawOverlays.size, 39);

  // Single undo reverts all 39 tensors
  const undone = applyBatchTensorOverlayTransition(floatOverlays, rawOverlays, batchTensors, 'undo');
  assert.equal(undone.floatOverlays.size, 1);
  assert.equal(undone.rawOverlays.size, 1);
  assert.deepEqual(Array.from(undone.floatOverlays.get(preExistingName)!), Array.from(priorFloat));
  assert.deepEqual(Array.from(undone.rawOverlays.get(preExistingName)!), Array.from(priorRaw));
  assert.equal(undone.floatOverlays.has('blk.1.weight'), false);

  // Single redo reapplies all 39 tensors
  const redone = applyBatchTensorOverlayTransition(
    undone.floatOverlays,
    undone.rawOverlays,
    batchTensors,
    'redo',
  );
  assert.equal(redone.floatOverlays.size, 39);
  assert.equal(redone.rawOverlays.size, 39);
  assert.deepEqual(Array.from(redone.floatOverlays.get('blk.38.weight')!), [138, 139]);
});

test('BJ-2: rebuildPatchLedger keeps patch ledger consistent across batch undo, redo, and single-tensor revert', () => {
  const patchRecords: PatchRecord[] = [];
  for (let i = 0; i < 28; i++) {
    const tensorName = `blk.${i}.attn_q.weight`;
    patchRecords.push(
      makePatchRecord(
        `patch_gradient_step_${tensorName}_1_${i}`,
        tensorName,
        0,
        new Uint8Array([i + 1, 2, 3, 4]),
        new Uint8Array([0, 0, 0, 0]),
      ),
    );
  }

  const batchEntry: JournalEntry = {
    id: 'je_1_batch',
    seq: 1,
    timestamp: 1700000000000,
    tensorName: 'Batch (28 tensors)',
    editMode: 'gradient_step',
    summary: 'Offline gradient step across 28 tensors',
    affectedCount: 28 * 16,
    maxAbsDelta: 0.25,
    hasNonFinite: false,
    patchRecords,
  };

  // After batch commit: all 28 patch records are active
  const active = rebuildPatchLedger([batchEntry]);
  assert.equal(active.length, 28);

  // After single undo (journal empty): 0 patch records remain
  const afterUndo = rebuildPatchLedger([]);
  assert.equal(afterUndo.length, 0);

  // After reverting 1 tensor from the batch: 27 patch records remain
  const revertOne: JournalEntry = {
    id: 'je_2_revert',
    seq: 2,
    timestamp: 1700000000100,
    tensorName: 'blk.5.attn_q.weight',
    editMode: 'revert_tensor',
    summary: 'Reverted blk.5.attn_q.weight',
    affectedCount: 16,
    maxAbsDelta: 0.25,
    hasNonFinite: false,
  };
  const afterRevertOne = rebuildPatchLedger([revertOne, batchEntry]);
  assert.equal(afterRevertOne.length, 27);
  assert.equal(afterRevertOne.some((p) => p.tensorName === 'blk.5.attn_q.weight'), false);
});

test('BJ-3: grad_edit undo/redo and per-tensor revert preserve other gradient overlays', () => {
  const gradA = new Float32Array([0, 0, 0, 0]);
  const gradB = new Float32Array([0.1, -0.1, 0.2, -0.2]);

  const editA: JournalEntry = {
    id: 'je_1',
    seq: 1,
    timestamp: 1,
    tensorName: 'blk.0.attn_q.weight',
    editMode: 'grad_edit',
    summary: formatGradientOpSummary('blk.0.attn_q.weight', { kind: 'zero' }),
    affectedCount: 4,
    maxAbsDelta: 0.5,
    hasNonFinite: false,
    beforeGradFloat: undefined,
    afterGradFloat: gradA,
  };

  const editB: JournalEntry = {
    id: 'je_2',
    seq: 2,
    timestamp: 2,
    tensorName: 'blk.1.attn_q.weight',
    editMode: 'grad_edit',
    summary: formatGradientOpSummary('blk.1.attn_q.weight', { kind: 'clip', limit: 0.2 }),
    affectedCount: 4,
    maxAbsDelta: 0.3,
    hasNonFinite: false,
    beforeGradFloat: undefined,
    afterGradFloat: gradB,
  };

  const revertA: JournalEntry = {
    id: 'je_3',
    seq: 3,
    timestamp: 3,
    tensorName: 'blk.0.attn_q.weight',
    editMode: 'grad_edit',
    summary: 'Reverted gradient tensor blk.0.attn_q.weight to saved archive',
    affectedCount: 4,
    maxAbsDelta: 0.5,
    hasNonFinite: false,
    beforeGradFloat: gradA,
    afterGradFloat: undefined,
  };

  let overlays = new Map<string, Float32Array>();
  overlays = applyGradEditOverlayTransition(overlays, editA, 'redo');
  overlays = applyGradEditOverlayTransition(overlays, editB, 'redo');
  assert.equal(overlays.size, 2);

  // Revert only A; B must stay patched
  overlays = applyGradEditOverlayTransition(overlays, revertA, 'redo');
  assert.equal(overlays.has('blk.0.attn_q.weight'), false);
  assert.equal(overlays.has('blk.1.attn_q.weight'), true);
  assert.deepEqual(Array.from(overlays.get('blk.1.attn_q.weight')!), Array.from(gradB));

  // Undo revertA restores A's zeroed gradient while keeping B
  overlays = applyGradEditOverlayTransition(overlays, revertA, 'undo');
  assert.equal(overlays.size, 2);
  assert.deepEqual(Array.from(overlays.get('blk.0.attn_q.weight')!), [0, 0, 0, 0]);

  // Undo editB removes B, leaving A
  overlays = applyGradEditOverlayTransition(overlays, editB, 'undo');
  assert.equal(overlays.size, 1);
  assert.equal(overlays.has('blk.0.attn_q.weight'), true);
  assert.equal(overlays.has('blk.1.attn_q.weight'), false);

  // Undo editA clears A
  overlays = applyGradEditOverlayTransition(overlays, editA, 'undo');
  assert.equal(overlays.size, 0);

  assert.match(formatGradientOpSummary('t', { kind: 'mask_below', threshold: 0.02 }), /0\.02/);
  assert.match(formatGradientOpSummary('t', { kind: 'scale', factor: 0.5 }), /×0\.5/);
});

test('BJ-4: MicroLlama demo compatibility accurately distinguishes Inkling-26B from MicroLlama-4L', async () => {
  const inkling = await loadDemoModel('inkling_26b_nvfp4');
  const micro = await loadDemoModel('microllama_gguf');
  const variantB = loadDemoVariantB();
  const grads = loadDemoGradientModel();

  assert.equal(isMicroLlamaDemoCompatible(inkling), false);
  assert.equal(isMicroLlamaDemoCompatible(micro), true);

  // Confirm MicroLlama-4L matches 39 tensors in variantB and 28 tensors in grads
  const matchedB = micro.tensors.filter((ta) =>
    variantB.tensors.some(
      (tb) => tb.name === ta.name && tb.logicalShape.join('x') === ta.logicalShape.join('x'),
    ),
  );
  assert.equal(matchedB.length, 39);

  const matchedG = grads.tensors.filter((gt) =>
    micro.tensors.some(
      (wt) => wt.name === gt.name && wt.elementCount === gt.elementCount,
    ),
  );
  assert.equal(matchedG.length, 28);
});
