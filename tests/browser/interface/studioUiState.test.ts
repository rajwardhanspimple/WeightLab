import { test } from 'node:test';
import assert from 'node:assert/strict';
import { clampBitCursor } from '../../../src/core/visualization/binaryStack';
import {
  createInitialStudioUiState,
  resetModelSpecificStudioUiState,
} from '../../../src/core/interface/studioUiState';

test('createInitialStudioUiState returns expected defaults', () => {
  const state = createInitialStudioUiState();
  assert.equal(state.binaryStack.mode, null);
  assert.equal(state.binaryStack.isolated, false);
  assert.equal(state.binaryStack.flat, false);
  assert.equal(state.binaryStack.angle, -26);
  assert.equal(state.binaryStack.pitch, 58);
  assert.deepEqual(state.binaryStack.cursors, {});
  assert.equal(state.leftExplorer.query, '');
  assert.equal(state.leftExplorer.dtypeFilter, 'ALL');
  assert.equal(state.leftExplorer.roleCategory, 'all');
  assert.equal(state.leftExplorer.modifiedOnly, false);
  assert.equal(state.leftExplorer.showByteMap, false);
  assert.equal(state.rightInspector.tab, 'binary');
  assert.equal(state.rightInspector.bulkKind, 'scale');
  assert.equal(state.rightInspector.bulkFactor, '1.1');
});

test('resetModelSpecificStudioUiState resets model-specific fields and preserves user preferences', () => {
  const initial = createInitialStudioUiState();
  const customized = {
    binaryStack: {
      ...initial.binaryStack,
      mode: 'Experts' as const,
      layerKey: 'blk.0',
      slot: 3,
      projection: {
        layer: 0,
        slot: 3,
        role: 'gate' as const,
        source: 'model.gguf',
        name: 'blk.0.ffn_gate_exps.weight',
        dtype: 'F16',
        shape: [16, 16],
        byteStart: 512,
        byteLength: 512,
        address: {
          kind: 'contiguous' as const,
          firstByte: 512,
          byteLength: 512,
          shape: [16, 16],
          strideBytes: 2,
          wordBytes: 2,
          wordCount: 256,
        },
      },
      isolated: true,
      angle: 14,
      pitch: 44,
      flat: true,
      cursors: { 'token_embd.weight': 24 * 8, 'blk.0.attn_q.weight': 10 * 8 },
    },
    leftExplorer: {
      query: 'attn_q',
      dtypeFilter: 'NVFP4',
      roleCategory: 'attn' as const,
      modifiedOnly: true,
      showByteMap: true,
    },
    rightInspector: {
      ...initial.rightInspector,
      tab: 'float' as const,
      bulkKind: 'clamp' as const,
      bulkFactor: '2.5',
      bulkClampMin: '-0.25',
    },
  };

  const reset = resetModelSpecificStudioUiState(customized);

  // Model-specific fields are reset
  assert.equal(reset.binaryStack.mode, null);
  assert.equal(reset.binaryStack.layerKey, '');
  assert.equal(reset.binaryStack.slot, 0);
  assert.equal(reset.binaryStack.projection, undefined);
  assert.equal(reset.binaryStack.isolated, false);
  assert.deepEqual(reset.binaryStack.cursors, {});
  assert.equal(reset.leftExplorer.dtypeFilter, 'ALL');

  // User preferences are preserved
  assert.equal(reset.binaryStack.flat, true);
  assert.equal(reset.binaryStack.angle, 14);
  assert.equal(reset.binaryStack.pitch, 44);
  assert.equal(reset.leftExplorer.query, 'attn_q');
  assert.equal(reset.leftExplorer.roleCategory, 'attn');
  assert.equal(reset.leftExplorer.modifiedOnly, true);
  assert.equal(reset.leftExplorer.showByteMap, true);
  assert.equal(reset.rightInspector.tab, 'float');
  assert.equal(reset.rightInspector.bulkKind, 'clamp');
  assert.equal(reset.rightInspector.bulkFactor, '2.5');
  assert.equal(reset.rightInspector.bulkClampMin, '-0.25');
});

test('clampBitCursor clamps restored cursors to hydrated tensor and projection bounds', () => {
  // Exact in-range restored cursor
  assert.equal(clampBitCursor(24 * 8, 0, 64, 0), 24 * 8);
  // Out-of-bounds cursor clamped to last valid bit of smaller tensor
  assert.equal(clampBitCursor(100 * 8, 0, 16, 0), 16 * 8 - 1);
  // Below-lower cursor clamped to projection lower bound
  assert.equal(clampBitCursor(4 * 8, 32, 64, 32 * 8), 32 * 8);
  // Missing cursor uses clamped fallback
  assert.equal(clampBitCursor(undefined, 0, 64, 12 * 8), 12 * 8);
  assert.equal(clampBitCursor(undefined, 0, 8, 99 * 8), 8 * 8 - 1);
  // Empty/unhydrated tensor returns lower * 8 safely
  assert.equal(clampBitCursor(24 * 8, 0, 0, 0), 0);
  assert.equal(clampBitCursor(24 * 8, 16, 16, 16 * 8), 16 * 8);
});
