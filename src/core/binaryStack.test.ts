import {test} from 'node:test';
import assert from 'node:assert/strict';
import {
  binaryRows,
  canFlipByte,
  getBitPlaneLockReason,
  hasExpertSliceOverlayForTensor,
  pageStart,
  PREVIEW_BYTES,
  resolveSyncedBitCursor,
  stackStart,
} from './binaryStack';
import {makeExpertSliceKey} from './moeKeys';

test('stack shows physical bits MSB first, preferring edited bytes to previews', () => {
  const preview = Uint8Array.of(1, 128);
  assert.equal(binaryRows(new Uint8Array(), preview).join(' '), '00000001 10000000');
  assert.deepEqual(binaryRows(Uint8Array.of(255), preview), ['11111111']);
  assert.deepEqual(binaryRows(new Uint8Array()), []);
  assert.equal(binaryRows(new Uint8Array(5000)).join(' ').split(' ').length, PREVIEW_BYTES);
});

test('edge planes and sparse last byte pages remain reachable', () => {
  assert.equal(stackStart(0, 1), 0);
  assert.equal(stackStart(5, 12), 3);
  assert.equal(stackStart(11, 12), 7);
  assert.equal(pageStart(-1, 17), 0);
  assert.equal(pageStart(15, 17), 8);
  assert.equal(pageStart(99, 17), 16);
  assert.equal(pageStart(0, 0), 0);
});

test('only a fully loaded, unlocked physical block can be changed', () => {
  assert.equal(canFlipByte(3, 7, 4, false), true);
  for (const index of [-1, 0.5, 4, 6, 7, NaN]) {
    assert.equal(canFlipByte(index, 7, 4, false), false);
  }
  assert.equal(canFlipByte(0, 4, 4, true), false);
  assert.equal(canFlipByte(0, 4, 0, false), false);
});

test('MoE expert slice overlay locks are scoped per tensor', () => {
  const keys = [
    makeExpertSliceKey('blk.0.ffn_gate_exps.weight', 2),
    makeExpertSliceKey('blk.3.ffn_down_exps.weight', 0),
    'malformed-key-without-delimiter',
    'blk.0.attn_q_norm.weight::expert::not-a-number',
  ];
  assert.equal(hasExpertSliceOverlayForTensor(keys, 'blk.0.ffn_gate_exps.weight'), true);
  assert.equal(hasExpertSliceOverlayForTensor(keys, 'blk.3.ffn_down_exps.weight'), true);
  assert.equal(hasExpertSliceOverlayForTensor(keys, 'blk.0.attn_q_norm.weight'), false);
  assert.equal(hasExpertSliceOverlayForTensor(keys, 'blk.1.ffn_gate_exps.weight'), false);
  assert.equal(hasExpertSliceOverlayForTensor([], 'blk.0.ffn_gate_exps.weight'), false);
});

test('lock reason explains each lock cause and respects priority order', () => {
  assert.equal(getBitPlaneLockReason(false, false, false, false, false, false, false), null);

  assert.equal(getBitPlaneLockReason(true, false, false, false, false, false, false), 'Conflicting MoE projection');
  assert.equal(getBitPlaneLockReason(false, true, false, false, false, false, false), 'Read-only model');
  assert.equal(getBitPlaneLockReason(false, false, true, false, false, false, false), 'Layer binary override active');
  assert.equal(getBitPlaneLockReason(false, false, false, true, false, false, false), 'MoE 3D expert edit on this tensor');
  assert.equal(getBitPlaneLockReason(false, false, false, false, true, false, false), 'Raw-only tensor');
  assert.equal(getBitPlaneLockReason(false, false, false, false, false, true, false), 'Tiled .wmap tensor');
  assert.equal(getBitPlaneLockReason(false, false, false, false, false, false, true), 'Loading tensor bytes…');

  // Priority: conflict > readOnly > layerOverride > expertOverlay > rawOnly > wmapTile > hydrating
  assert.equal(
    getBitPlaneLockReason(true, true, true, true, true, true, true),
    'Conflicting MoE projection',
  );
  assert.equal(
    getBitPlaneLockReason(false, false, true, true, false, false, true),
    'Layer binary override active',
  );
  assert.equal(
    getBitPlaneLockReason(false, false, false, true, true, false, false),
    'MoE 3D expert edit on this tensor',
  );
});

test('synced bit cursor clamps to valid byte range and ignores out-of-slice coordinates', () => {
  // Full tensor slice [0, 64)
  assert.equal(resolveSyncedBitCursor(0, 0, 64), 0);
  assert.equal(resolveSyncedBitCursor(16, 0, 64), 128);
  assert.equal(resolveSyncedBitCursor(63, 0, 64), 504);
  assert.equal(resolveSyncedBitCursor(64, 0, 64), null);
  assert.equal(resolveSyncedBitCursor(-1, 0, 64), null);

  // Contiguous MoE projection slice [512, 1024)
  assert.equal(resolveSyncedBitCursor(16, 512, 1024), null);
  assert.equal(resolveSyncedBitCursor(511, 512, 1024), null);
  assert.equal(resolveSyncedBitCursor(512, 512, 1024), 4096);
  assert.equal(resolveSyncedBitCursor(700, 512, 1024), 5600);
  assert.equal(resolveSyncedBitCursor(1023, 512, 1024), 8184);
  assert.equal(resolveSyncedBitCursor(1024, 512, 1024), null);

  // Invalid / empty inputs
  assert.equal(resolveSyncedBitCursor(null, 0, 64), null);
  assert.equal(resolveSyncedBitCursor(NaN, 0, 64), null);
  assert.equal(resolveSyncedBitCursor(1.5, 0, 64), null);
  assert.equal(resolveSyncedBitCursor(0, 0, 0), null);
  assert.equal(resolveSyncedBitCursor(512, 512, 512), null);
});
