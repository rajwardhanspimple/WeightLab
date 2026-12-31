import assert from 'node:assert/strict';
import test from 'node:test';
import { wideWeights } from '../../../src/core/storage/tensorValues';

test('Explore compares exact wide integers even when their previews coincide', () => {
  const raw = new Uint8Array(17).subarray(1);
  const data = new DataView(raw.buffer, raw.byteOffset);
  data.setBigInt64(0, 9007199254740992n, true);
  data.setBigInt64(8, 9007199254740993n, true);
  const base = raw.slice();
  base[8] = 0;
  const weights = wideWeights('I64', raw, base);
  assert.equal(weights.label(1), '9007199254740993');
  assert.equal(weights.original(1), '9007199254740992');
  assert.equal(weights.changed(0), false);
  assert.equal(weights.changed(1), true);
  assert.equal(wideWeights('U64', new Uint8Array(8).fill(255)).label(0), '18446744073709551615');
});

test('Explore preserves the sign and exponent of F64 values outside Float32 range', () => {
  const raw = new Uint8Array(24);
  const data = new DataView(raw.buffer);
  data.setFloat64(0, 1e100, true);
  data.setFloat64(8, -1e-99, true);
  data.setFloat64(16, -0, true);
  const weights = wideWeights('F64', raw);
  assert.deepEqual([0, 1, 2].map(weights.label), ['1e+100', '-1e-99', '-0']);
  assert.equal(weights.changed(0), false);
});

test('Explore uses four-byte integer strides and never borrows a partial or missing word', () => {
  const raw = new Uint8Array(11).fill(255);
  const words = wideWeights('U32', raw, raw.slice(0, 4));
  assert.equal(words.label(1), '4294967295');
  assert.equal(words.original(1), undefined);
  assert.equal(words.changed(1), false);
  assert.equal(wideWeights('I32', raw).label(1), '-1');
  for (const i of [-1, 0.5, 2, NaN, Infinity]) assert.equal(words.label(i), 'Unavailable');
});
