import assert from 'node:assert/strict';
import test from 'node:test';
import { capturePair, gradientReviewCells, sameGradientShape } from '../../../src/core/editing/gradientReview';

test('review ranks signed derivatives by magnitude and resolves every outer axis', () => {
  const gradients = new Float32Array(2 * 3 * 4 * 5);
  gradients[119] = -7;
  gradients[0] = 3;
  gradients[9] = -3;
  assert.deepEqual(gradientReviewCells([2, 3, 4, 5], gradients), [
    { outerIndex: 5, row: 3, col: 4, gradient: -7 },
    { outerIndex: 0, row: 0, col: 0, gradient: 3 },
    { outerIndex: 0, row: 1, col: 4, gradient: -3 },
  ]);
});

test('review retains the first five ties and handles scalars and vectors', () => {
  assert.deepEqual(gradientReviewCells([8], new Float32Array(8).fill(1)).map(c => c.col), [0,1,2,3,4]);
  assert.deepEqual(gradientReviewCells([], Float32Array.of(-2)), [
    { outerIndex: 0, row: 0, col: 0, gradient: -2 },
  ]);
});

test('no suggestions from partial, all-zero or nonfinite gradients or invalid shapes', () => {
  assert.equal(sameGradientShape([2, 3], [3, 2]), false);
  assert.equal(sameGradientShape([2, 3], [6]), false);
  assert.equal(sameGradientShape([2, 3], [2, 3]), true);
  for (const values of [[1], [0, 0], [1, NaN], [Infinity, -1]]) {
    assert.deepEqual(gradientReviewCells([2], Float32Array.from(values)), []);
  }
  assert.deepEqual(gradientReviewCells([0.5, 2], Float32Array.of(1)), []);
});

test('capture IDs pair the roles from one run and leave legacy files distinct', () => {
  const tagged = (role: string, id = 'a'.repeat(32)) => [
    { key: 'weightlab.kind', valueType: 'STRING', value: role },
    { key: 'weightlab.run', valueType: 'STRING', value: id },
  ];
  const state = tagged('state');
  assert.equal(capturePair(state, tagged('gradients')), 'paired');
  assert.equal(capturePair(state, tagged('gradients', 'b'.repeat(32))), 'mismatch');
  assert.equal(capturePair(state, tagged('signals')), 'mismatch');
  assert.equal(capturePair(state, []), 'mismatch');
  assert.equal(capturePair([], []), 'untagged');
});
