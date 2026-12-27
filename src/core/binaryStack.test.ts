import {test} from 'node:test';
import assert from 'node:assert/strict';
import {
  availableStackModes, binaryRows, canFlipByte, pageStart, PREVIEW_BYTES,
  resolveRelativeByteOffset, scopedByteLength, slicePagerBounds, stackStart,
} from './binaryStack';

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

test('availableStackModes hides Experts on dense checkpoints and shows it on MoE checkpoints', () => {
  assert.deepEqual(availableStackModes(false), ['Layers', 'Tensors']);
  assert.deepEqual(availableStackModes(true), ['Layers', 'Tensors', 'Experts']);
});

test('scopedByteLength sums member byte lengths for a scoped layer', () => {
  assert.equal(scopedByteLength([]), 0);
  assert.equal(scopedByteLength([{byteLength: 1024}, {byteLength: 2048}, {byteLength: 512}]), 3584);
});

test('slicePagerBounds and resolveRelativeByteOffset keep expert projection bounds slice-relative', () => {
  const lower = 3096576;
  const sliceLen = 1032192;
  const length = lower + sliceLen;

  const firstPage = slicePagerBounds(lower, lower, length);
  assert.deepEqual(firstPage, {
    start: lower,
    end: lower + 8,
    relStart: 0,
    relEnd: 7,
    relOffset: 0,
    sliceLength: sliceLen,
  });

  const jumped = resolveRelativeByteOffset(16, lower, length);
  assert.equal(jumped, lower + 16);
  const thirdPage = slicePagerBounds(jumped!, lower, length);
  assert.equal(thirdPage.relStart, 16);
  assert.equal(thirdPage.relEnd, 23);
  assert.equal(thirdPage.start, lower + 16);
  assert.equal(thirdPage.end, lower + 24);

  assert.equal(resolveRelativeByteOffset(-1, lower, length), null);
  assert.equal(resolveRelativeByteOffset(sliceLen, lower, length), null);
  assert.equal(resolveRelativeByteOffset(1.5, lower, length), null);
  assert.equal(resolveRelativeByteOffset(sliceLen - 1, lower, length), length - 1);
});
