import test from 'node:test';
import assert from 'node:assert/strict';
import { bruteForceHope, hopeObjective, solveHopePruning } from '../../../src/engines/experts/hopeSolver';
import { mulberry32 } from '../../../src/core/weightMath';

/** Box-Muller Gaussian over a seeded mulberry32 stream (deterministic per seed). */
function gaussianStream(seed: number): () => number {
  const rng = mulberry32(seed);
  return () => {
    const u1 = Math.max(rng(), 1e-12);
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
}

/** Random PSD matrix F = A A^T + diag(d), A filled from seeded Gaussians. */
function randomPsd(E: number, seed: number): Float64Array {
  const g = gaussianStream(seed);
  const A = new Float64Array(E * E);
  for (let i = 0; i < E * E; i++) A[i] = g();
  const F = new Float64Array(E * E);
  for (let i = 0; i < E; i++) {
    for (let j = 0; j < E; j++) {
      let acc = 0;
      for (let k = 0; k < E; k++) acc += A[i * E + k]! * A[j * E + k]!;
      F[i * E + j] = acc;
    }
    F[i * E + i] += 0.5 + (i % 5) * 0.25;
  }
  return F;
}

test('HOPE (a): diagonal F prunes exactly the P smallest diagonals', () => {
  const E = 10;
  const diag = [7, 1, 9, 3, 5, 2, 8, 4, 6, 0];
  const F = new Float64Array(E * E);
  for (let i = 0; i < E; i++) F[i * E + i] = diag[i]!;
  const res = solveHopePruning(F, E, 3);
  // 3 smallest diagonals: 0 (idx 9), 1 (idx 1), 2 (idx 5)
  assert.deepEqual(res.prunedIndices, [1, 5, 9]);
  assert.equal(res.objective, 0 + 1 + 2);
  assert.equal(res.greedyObjective, 3);
  assert.equal(hopeObjective(F, E, res.prunedIndices), res.objective);
});

test('HOPE (b): solver objective matches brute-force optimum on random PSD F (E=12, P=4)', () => {
  const E = 12;
  const P = 4;
  const F = randomPsd(E, 42);
  const brute = bruteForceHope(F, E, P);
  const res = solveHopePruning(F, E, P);
  assert.equal(res.prunedIndices.length, P);
  // Objective only — sets may differ on ties.
  assert.ok(
    res.objective <= brute.objective + 1e-9,
    `solver ${res.objective} > brute optimum ${brute.objective}`,
  );
  assert.ok(
    Math.abs(res.objective - brute.objective) <= 1e-9 * (1 + Math.abs(brute.objective)),
    `solver ${res.objective} != brute ${brute.objective}`,
  );
  assert.ok(Math.abs(hopeObjective(F, E, res.prunedIndices) - res.objective) < 1e-9);
});

test('HOPE (c): cooperative pair (cheap alone, expensive jointly) is not pruned together', () => {
  // Experts 0 and 1: diag 4 (individually cheapest vs 6 elsewhere) but
  // F_01 = 3.9, so pruning both costs 4+4+2*3.9 = 15.8 (PSD block), while
  // pruning one of them plus a diag-6 expert costs only 10.
  const E = 6;
  const F = new Float64Array(E * E);
  const diag = [4, 4, 6, 6, 6, 6];
  for (let i = 0; i < E; i++) F[i * E + i] = diag[i]!;
  F[0 * E + 1] = 3.9;
  F[1 * E + 0] = 3.9;
  const brute = bruteForceHope(F, E, 2);
  assert.equal(brute.objective, 10);
  const res = solveHopePruning(F, E, 2);
  assert.ok(!(res.prunedIndices.includes(0) && res.prunedIndices.includes(1)),
    `solver pruned cooperative pair together: ${res.prunedIndices}`);
  assert.ok(Math.abs(res.objective - brute.objective) <= 1e-9 * (1 + Math.abs(brute.objective)));
});

test('HOPE (d): E=256, P=64 completes < 5s and beats greedy', () => {
  const E = 256;
  const P = 64;
  const F = randomPsd(E, 7);
  for (let i = 0; i < F.length; i++) F[i] /= E; // scale to O(1) entries
  const t0 = performance.now();
  const res = solveHopePruning(F, E, P);
  const elapsedMs = performance.now() - t0;
  assert.equal(res.prunedIndices.length, P);
  assert.ok(elapsedMs < 5000, `took ${elapsedMs.toFixed(0)}ms`);
  assert.ok(res.swapStable);
  // Independently verify every one-for-one move against the final assignment.
  const selected = new Set(res.prunedIndices);
  const sums = Array.from({length:E}, (_,i)=>res.prunedIndices.reduce((sum,j)=>sum+F[i*E+j]!,0));
  for (const i of selected) for (let j=0;j<E;j++) {
    if (selected.has(j)) continue;
    const delta = 2*(sums[j]!-sums[i]!-F[i*E+j]!)+F[i*E+i]!+F[j*E+j]!;
    assert.ok(delta >= -1e-8, `missed improving swap ${i} → ${j}`);
  }
  assert.ok(res.objective <= res.greedyObjective + 1e-9,
    `objective ${res.objective} > greedy ${res.greedyObjective}`);
  assert.ok(res.objective >= res.relaxationObjective - 1e-6,
    `integral ${res.objective} below relaxation ${res.relaxationObjective}`);
  console.log(`  HOPE E=256 P=64: ${elapsedMs.toFixed(0)}ms objective=${res.objective.toFixed(4)} greedy=${res.greedyObjective.toFixed(4)} relaxation=${res.relaxationObjective.toFixed(4)} iterations=${res.iterations} converged=${res.converged}`);
});

test('HOPE (e): edge cases — P=0, P=E, validation throws', () => {
  const E = 5;
  const F = randomPsd(E, 3);

  const r0 = solveHopePruning(F, E, 0);
  assert.deepEqual(r0.prunedIndices, []);
  assert.equal(r0.objective, 0);

  const rAll = solveHopePruning(F, E, E);
  assert.deepEqual(rAll.prunedIndices, [0, 1, 2, 3, 4]);
  assert.ok(Math.abs(rAll.objective - hopeObjective(F, E, [0, 1, 2, 3, 4])) < 1e-9);

  assert.throws(() => solveHopePruning(F, E, -1), RangeError);
  assert.throws(() => solveHopePruning(F, E, E + 1), RangeError);
  assert.throws(() => solveHopePruning(new Float64Array(E * E - 1), E, 2), RangeError);

  const withNaN = Float64Array.from(F);
  withNaN[7] = NaN;
  assert.throws(() => solveHopePruning(withNaN, E, 2), RangeError);
  const withInf = Float64Array.from(F);
  withInf[3] = Infinity;
  assert.throws(() => hopeObjective(withInf, E, [0]), RangeError);

  assert.throws(() => bruteForceHope(new Float64Array(25 * 25), 25, 3), RangeError);
  assert.deepEqual(bruteForceHope(F, E, 0), { indices: [], objective: 0 });
});
