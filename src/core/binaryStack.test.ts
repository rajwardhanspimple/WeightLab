import {test} from 'node:test';
import assert from 'node:assert/strict';
import {binaryRows, canFlipByte, pageStart, PREVIEW_BYTES, stackStart} from './binaryStack';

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
