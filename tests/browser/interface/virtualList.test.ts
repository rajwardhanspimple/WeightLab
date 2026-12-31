import { test } from 'node:test';
import assert from 'node:assert/strict';
import { computeScrollTopForIndex, computeVirtualWindow } from '../../../src/core/interface/virtualList';

test('computeVirtualWindow bounds mounted rows to fewer than 40 on a 512-expert layer', () => {
  const win = computeVirtualWindow(512, 32, 0, 480, 5);
  assert.equal(win.startIndex, 0);
  assert.equal(win.endIndex, 20); // 15 visible + 5 overscan
  assert.ok(win.endIndex - win.startIndex < 40);
  assert.equal(win.topSpacerHeight, 0);
  assert.equal(win.bottomSpacerHeight, (512 - 20) * 32);
  assert.equal(win.totalHeight, 512 * 32);

  // Mid-list scroll
  const mid = computeVirtualWindow(512, 32, 256 * 32, 480, 5);
  assert.equal(mid.startIndex, 251);
  assert.equal(mid.endIndex, 276);
  assert.equal(mid.endIndex - mid.startIndex, 25);
  assert.ok(mid.endIndex - mid.startIndex < 40);
  assert.equal(mid.topSpacerHeight + (mid.endIndex - mid.startIndex) * 32 + mid.bottomSpacerHeight, mid.totalHeight);

  // End-of-list scroll clamps cleanly
  const end = computeVirtualWindow(512, 32, 999999, 480, 5);
  assert.equal(end.endIndex, 512);
  assert.equal(end.bottomSpacerHeight, 0);
  assert.ok(end.endIndex - end.startIndex < 40);
});

test('computeVirtualWindow handles empty and small lists', () => {
  const empty = computeVirtualWindow(0, 32, 0, 480, 5);
  assert.deepEqual(empty, {
    startIndex: 0,
    endIndex: 0,
    topSpacerHeight: 0,
    bottomSpacerHeight: 0,
    totalHeight: 0,
  });

  const small = computeVirtualWindow(8, 32, 0, 480, 5);
  assert.equal(small.startIndex, 0);
  assert.equal(small.endIndex, 8);
  assert.equal(small.topSpacerHeight, 0);
  assert.equal(small.bottomSpacerHeight, 0);
});

test('computeScrollTopForIndex brings out-of-view selected experts into view', () => {
  // Already visible
  assert.equal(computeScrollTopForIndex(3, 512, 32, 0, 480), null);
  // Below viewport
  assert.equal(computeScrollTopForIndex(300, 512, 32, 0, 480), 300 * 32 + 32 - 480);
  // Above viewport
  assert.equal(computeScrollTopForIndex(5, 512, 32, 200 * 32, 480), 5 * 32);
  // Invalid index
  assert.equal(computeScrollTopForIndex(-1, 512, 32, 0, 480), null);
  assert.equal(computeScrollTopForIndex(512, 512, 32, 0, 480), null);
});
