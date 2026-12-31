import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyNeuronPermutation,
  expertWeightSignature,
  greedyAssignment,
  hungarianAssignment,
  matchExpertsBySignature,
} from '../../../src/engines/experts/expertMatching';
import { mulberry32 } from '../../../src/core/weightMath';

/** Seeded random cost matrix (row-major). */
function randomCost(rows: number, cols: number, seed: number, lo = 0, hi = 1): Float64Array {
  const rng = mulberry32(seed);
  const cost = new Float64Array(rows * cols);
  for (let i = 0; i < cost.length; i++) cost[i] = lo + rng() * (hi - lo);
  return cost;
}

/** Assert a partial permutation: distinct cols, unmatched exactly on the larger side. */
function assertValidAssignment(
  rowToCol: number[],
  colToRow: number[],
  rows: number,
  cols: number,
): void {
  assert.equal(rowToCol.length, rows);
  assert.equal(colToRow.length, cols);
  const matched = Math.min(rows, cols);
  let pairCount = 0;
  for (let r = 0; r < rows; r++) {
    const c = rowToCol[r]!;
    if (c === -1) continue;
    pairCount++;
    assert.ok(c >= 0 && c < cols, `col ${c} in range`);
    assert.equal(colToRow[c], r, 'inverse mapping agrees');
  }
  assert.equal(pairCount, matched, 'smaller side fully matched');
  for (let c = 0; c < cols; c++) {
    const r = colToRow[c]!;
    if (r !== -1) assert.equal(rowToCol[r], c, 'inverse mapping agrees');
  }
}

function assignmentCost(cost: Float64Array, rows: number, cols: number, rowToCol: number[]): number {
  let total = 0;
  for (let r = 0; r < rows; r++) {
    const c = rowToCol[r]!;
    if (c >= 0) total += cost[r * cols + c]!;
  }
  return total;
}

/** Brute-force optimum over all injective assignments of the smaller side. */
function bruteForceOptimum(cost: Float64Array, rows: number, cols: number): number {
  let best = Infinity;
  if (rows <= cols) {
    const used = new Uint8Array(cols);
    const rec = (r: number, acc: number): void => {
      if (r === rows) {
        if (acc < best) best = acc;
        return;
      }
      for (let c = 0; c < cols; c++) {
        if (used[c]) continue;
        used[c] = 1;
        rec(r + 1, acc + cost[r * cols + c]!);
        used[c] = 0;
      }
    };
    rec(0, 0);
  } else {
    const used = new Uint8Array(rows);
    const rec = (c: number, acc: number): void => {
      if (c === cols) {
        if (acc < best) best = acc;
        return;
      }
      for (let r = 0; r < rows; r++) {
        if (used[r]) continue;
        used[r] = 1;
        rec(c + 1, acc + cost[r * cols + c]!);
        used[r] = 0;
      }
    };
    rec(0, 0);
  }
  return best;
}

test('MAT-1a: hungarian n=6 matches brute-force optimum (720 permutations)', () => {
  for (const seed of [11, 222, 3333]) {
    const n = 6;
    const cost = randomCost(n, n, seed);
    const res = hungarianAssignment(cost, n, n);
    assertValidAssignment(res.rowToCol, res.colToRow, n, n);
    const brute = bruteForceOptimum(cost, n, n);
    assert.ok(Math.abs(res.totalCost - brute) < 1e-9, `seed ${seed}: ${res.totalCost} vs ${brute}`);
    assert.ok(Math.abs(assignmentCost(cost, n, n, res.rowToCol) - res.totalCost) < 1e-12);
  }
});

test('MAT-1b: hungarian handles negative and all-positive costs (shift semantics)', () => {
  const neg = randomCost(5, 5, 42, -3, 2);
  const resNeg = hungarianAssignment(neg, 5, 5);
  assert.ok(Math.abs(resNeg.totalCost - bruteForceOptimum(neg, 5, 5)) < 1e-9);

  // All real costs > 0: dummy-cost trap — still matches min(n, m) real pairs.
  const shifted = randomCost(4, 6, 43, 5, 9);
  const resShifted = hungarianAssignment(shifted, 4, 6);
  assertValidAssignment(resShifted.rowToCol, resShifted.colToRow, 4, 6);
  assert.ok(Math.abs(resShifted.totalCost - bruteForceOptimum(shifted, 4, 6)) < 1e-9);
});

test('MAT-2a: rectangular 3x5 matches brute force, no dummy leakage', () => {
  const cost = randomCost(3, 5, 777);
  const res = hungarianAssignment(cost, 3, 5);
  assertValidAssignment(res.rowToCol, res.colToRow, 3, 5);
  assert.ok(Math.abs(res.totalCost - bruteForceOptimum(cost, 3, 5)) < 1e-9);
});

test('MAT-2b: rectangular 5x3 matches brute force (transpose path)', () => {
  const cost = randomCost(5, 3, 888);
  const res = hungarianAssignment(cost, 5, 3);
  assertValidAssignment(res.rowToCol, res.colToRow, 5, 3);
  assert.ok(Math.abs(res.totalCost - bruteForceOptimum(cost, 5, 3)) < 1e-9);
});

test('MAT-3: greedy is a valid assignment and never beats hungarian', () => {
  for (const seed of [5, 55, 555]) {
    const n = 12;
    const cost = randomCost(n, n, seed, -1, 3);
    const exact = hungarianAssignment(cost, n, n);
    const greedy = greedyAssignment(cost, n, n);
    assertValidAssignment(greedy.rowToCol, greedy.colToRow, n, n);
    assert.ok(
      exact.totalCost <= greedy.totalCost + 1e-9,
      `seed ${seed}: hungarian ${exact.totalCost} <= greedy ${greedy.totalCost}`,
    );
    assert.ok(Math.abs(exact.totalCost - assignmentCost(cost, n, n, exact.rowToCol)) < 1e-9);
  }
  // Rectangular greedy validity.
  const rect = randomCost(4, 7, 99);
  const g = greedyAssignment(rect, 4, 7);
  assertValidAssignment(g.rowToCol, g.colToRow, 4, 7);
});

test('MAT-4: hungarian/greedy reject non-finite costs and bad shapes', () => {
  const bad = new Float64Array([0, 1, Number.NaN, 2]);
  assert.throws(() => hungarianAssignment(bad, 2, 2), /finite/);
  assert.throws(() => greedyAssignment(bad, 2, 2), /finite/);
  const inf = new Float64Array([0, Infinity, 1, 2]);
  assert.throws(() => hungarianAssignment(inf, 2, 2), /finite/);
  assert.throws(() => hungarianAssignment(new Float64Array(3), 2, 2), /needs/);
  assert.throws(() => hungarianAssignment(new Float64Array(4), -1, 2), /rows/);
});

test('MAT-5a: matchExpertsBySignature recovers a known permutation under noise', () => {
  const rng = mulberry32(2024);
  const n = 12;
  const dim = 32;
  const sigA: Float32Array[] = [];
  for (let i = 0; i < n; i++) {
    const v = new Float32Array(dim);
    for (let j = 0; j < dim; j++) v[j] = rng() * 2 - 1;
    sigA.push(v);
  }
  // sigB[b] is derived from sigA[sourceOf[b]] with small noise.
  const sourceOf = [3, 0, 7, 1, 11, 5, 9, 2, 10, 4, 8, 6];
  const sigB: Float32Array[] = sourceOf.map((src) => {
    const v = new Float32Array(dim);
    for (let j = 0; j < dim; j++) v[j] = sigA[src]![j]! + (rng() - 0.5) * 0.02;
    return v;
  });

  const res = matchExpertsBySignature(sigA, sigB);
  assert.equal(res.method, 'hungarian');
  assert.deepEqual(res.unmatchedA, []);
  assert.deepEqual(res.unmatchedB, []);
  assert.equal(res.pairs.length, n);
  // Each pair (a, b) must satisfy sourceOf[b] === a.
  for (const p of res.pairs) assert.equal(sourceOf[p.b], p.a, `pair a=${p.a} b=${p.b}`);
  let sum = 0;
  for (const p of res.pairs) sum += p.distance;
  assert.ok(Math.abs(sum - res.totalCost) < 1e-12);

  // Cross-check total against an independently built cosine cost matrix.
  const cost = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let dot = 0;
      let na = 0;
      let nb = 0;
      for (let k = 0; k < dim; k++) {
        dot += sigA[i]![k]! * sigB[j]![k]!;
        na += sigA[i]![k]! * sigA[i]![k]!;
        nb += sigB[j]![k]! * sigB[j]![k]!;
      }
      cost[i * n + j] = 1 - dot / (Math.sqrt(na) * Math.sqrt(nb));
    }
  }
  assert.ok(Math.abs(res.totalCost - hungarianAssignment(cost, n, n).totalCost) < 1e-9);
});

test('MAT-5b: matchExpertsBySignature falls back to greedy above maxExactSize', () => {
  const rng = mulberry32(7);
  const mk = (): Float32Array[] =>
    Array.from({ length: 6 }, () => {
      const v = new Float32Array(8);
      for (let j = 0; j < 8; j++) v[j] = rng() * 2 - 1;
      return v;
    });
  const res = matchExpertsBySignature(mk(), mk(), { maxExactSize: 4 });
  assert.equal(res.method, 'greedy');
  assert.equal(res.pairs.length, 6);
});

test('MAT-5c: zero-vector distance rules (both-zero 0, one-zero 1)', () => {
  const zero = new Float32Array(4);
  const v = new Float32Array([1, 0, 0, 0]);
  const w = new Float32Array([0, 1, 0, 0]);
  // A0 is zero, B1 is zero -> they pair at cost 0; A1=v pairs with B0=v.
  const res = matchExpertsBySignature([zero, v], [v, zero]);
  assert.equal(res.method, 'hungarian');
  assert.deepEqual(
    res.pairs.map((p) => [p.a, p.b]),
    [
      [0, 1],
      [1, 0],
    ],
  );
  assert.ok(Math.abs(res.pairs[0]!.distance - 0) < 1e-12, 'both-zero cost 0');
  assert.ok(Math.abs(res.totalCost - 0) < 1e-12);

  // One-zero costs 1: zero sig must prefer the other zero over a nonzero sig.
  const res2 = matchExpertsBySignature([zero], [w, zero]);
  assert.deepEqual(res2.pairs, [{ a: 0, b: 1, distance: 0 }]);
  assert.deepEqual(res2.unmatchedB, [0]);

  // All-nonzero vs zero: distance exactly 1 (clamped formula, not 1-cos NaN).
  const res3 = matchExpertsBySignature([v], [zero]);
  assert.equal(res3.pairs.length, 1);
  assert.ok(Math.abs(res3.pairs[0]!.distance - 1) < 1e-12);
});

test('MAT-6: applyNeuronPermutation gathers row blocks by perm (shared-perm primitive)', () => {
  const rows = new Float32Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]); // 4 rows x 3
  const perm = [2, 0, 3, 1];
  const out = applyNeuronPermutation(rows, 4, 3, perm);
  assert.deepEqual(
    [...out],
    [6, 7, 8, 0, 1, 2, 9, 10, 11, 3, 4, 5],
    'out row i = in row perm[i]',
  );
  // Input untouched, output is a new array.
  assert.deepEqual([...rows], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
  assert.notEqual(out, rows);

  // Identity and inverse round-trip.
  const id = applyNeuronPermutation(rows, 4, 3, [0, 1, 2, 3]);
  assert.deepEqual([...id], [...rows]);
  const inv = [1, 3, 0, 2]; // inverse of perm as a gather: apply perm then inv restores
  const restored = applyNeuronPermutation(out, 4, 3, inv);
  assert.deepEqual([...restored], [...rows]);

  // Shared permutation across gate/up-style blocks: same perm on a second
  // matrix permutes its rows identically.
  const other = new Float32Array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
  assert.deepEqual(
    [...applyNeuronPermutation(other, 4, 3, perm)],
    [70, 80, 90, 10, 20, 30, 100, 110, 120, 40, 50, 60],
  );

  assert.throws(() => applyNeuronPermutation(rows, 4, 3, [0, 0, 1, 2]), /duplicate/);
  assert.throws(() => applyNeuronPermutation(rows, 4, 3, [0, 1, 2]), /perm/);
  assert.throws(() => applyNeuronPermutation(rows, 3, 3, [0, 1, 2]), /rows has/);
});

test('MAT-7: expertWeightSignature decodes, linspace-samples, L2-normalises', () => {
  const values = [3, 0, 4, 0, 0, 0, 0, 0];
  const bytes = new Uint8Array(new Float32Array(values).buffer);
  const sig = expertWeightSignature([bytes], 'F32', 8);
  assert.equal(sig.length, 8);
  const invNorm = 1 / 5; // sqrt(3^2 + 4^2)
  assert.ok(Math.abs(sig[0]! - 3 * invNorm) < 1e-6);
  assert.ok(Math.abs(sig[2]! - 4 * invNorm) < 1e-6);

  // Split chunks concatenate identically; downsampling is deterministic.
  const half = Math.floor(bytes.byteLength / 2);
  const split = expertWeightSignature([bytes.subarray(0, half), bytes.subarray(half)], 'F32', 8);
  assert.deepEqual([...split], [...sig]);
  const down = expertWeightSignature([bytes], 'F32', 4);
  assert.equal(down.length, 4);
  let norm2 = 0;
  for (const x of down) norm2 += x * x;
  assert.ok(Math.abs(Math.sqrt(norm2) - 1) < 1e-6, 'unit norm after sampling');

  // Zero input stays a zero vector of sampleDim length.
  const zeroSig = expertWeightSignature([new Uint8Array(16)], 'F32', 6);
  assert.deepEqual([...zeroSig], [0, 0, 0, 0, 0, 0]);
  const emptySig = expertWeightSignature([], 'F32', 5);
  assert.deepEqual([...emptySig], [0, 0, 0, 0, 0]);

  // Default sampleDim is 256.
  assert.equal(expertWeightSignature([bytes], 'F32').length, 256);
});

test('MAT-7b: U8 packed-FP4 signature uses unscaled E2M1 nibbles consistently', () => {
  // Byte 0x21: low nibble 1 -> 0.5, high nibble 2 -> 1.0 (E2M1 table).
  const sig = expertWeightSignature([new Uint8Array([0x21])], 'U8', 2);
  const expectedNorm = Math.sqrt(0.25 + 1);
  assert.ok(Math.abs(sig[0]! - 0.5 / expectedNorm) < 1e-6);
  assert.ok(Math.abs(sig[1]! - 1.0 / expectedNorm) < 1e-6);
  // Determinism: identical bytes give identical signatures.
  const again = expertWeightSignature([new Uint8Array([0x21])], 'U8', 2);
  assert.deepEqual([...again], [...sig]);
});

test('MAT-8: hungarian n=200 completes well under 2s', () => {
  const n = 200;
  const cost = randomCost(n, n, 31415);
  const t0 = performance.now();
  const res = hungarianAssignment(cost, n, n);
  const elapsedMs = performance.now() - t0;
  assertValidAssignment(res.rowToCol, res.colToRow, n, n);
  assert.ok(elapsedMs < 2000, `n=200 hungarian took ${elapsedMs.toFixed(1)}ms`);
});
