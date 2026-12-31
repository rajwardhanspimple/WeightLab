import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { extractMoEArchitecture } from '../../../src/engines/moe/moeEngine';
import {
  computeSpectralMetricsFromMatrix,
  computeStableRank,
  estimateSpectralAlphaLarge,
  inspectExpertDeepHealth,
  SPECTRAL_ALPHA_MIN_TAIL,
} from '../../../src/engines/moe/moeHealthEngine';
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

/** Orthonormal columns (n x n, row-major) via modified Gram-Schmidt on seeded Gaussians. */
function seededOrthogonal(n: number, seed: number): Float64Array {
  const g = gaussianStream(seed);
  const m = new Float64Array(n * n);
  for (let i = 0; i < n * n; i++) m[i] = g();
  for (let col = 0; col < n; col++) {
    for (let pass = 0; pass < 2; pass++) {
      for (let prev = 0; prev < col; prev++) {
        let dot = 0;
        for (let i = 0; i < n; i++) dot += m[i * n + col]! * m[i * n + prev]!;
        for (let i = 0; i < n; i++) m[i * n + col]! -= dot * m[i * n + prev]!;
      }
    }
    let norm = 0;
    for (let i = 0; i < n; i++) norm += m[i * n + col]! * m[i * n + col]!;
    norm = Math.sqrt(norm);
    for (let i = 0; i < n; i++) m[i * n + col]! /= norm;
  }
  return m;
}

/** W = U diag(sigmas) V^T as Float32Array (n x n). */
function matrixWithSingularValues(sigmas: readonly number[], seedU: number, seedV: number): Float32Array {
  const n = sigmas.length;
  const u = seededOrthogonal(n, seedU);
  const v = seededOrthogonal(n, seedV);
  const w = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let acc = 0;
      for (let k = 0; k < n; k++) acc += u[i * n + k]! * sigmas[k]! * v[j * n + k]!;
      w[i * n + j] = acc;
    }
  }
  return w;
}

/** Reference Hill fit with the documented large-path tail rule (drop top-4, xmin = min remaining). */
function referenceHillAlpha(eigsDesc: readonly number[]): number {
  const tailAll = eigsDesc.slice(eigsDesc.length > 16 ? 4 : 0);
  const xmin = tailAll[tailAll.length - 1]!;
  const tail = tailAll.filter((lam) => lam > xmin * 1.0001);
  let logSum = 0;
  for (const lam of tail) logSum += Math.log(lam / xmin);
  return 1 + tail.length / logSum;
}

test('phase2-spectral (a): computeStableRank is ~1 for rank-1, ~n for identity, null for zero', () => {
  // Rank-1 outer product 48x48 -> stable rank exactly 1 in exact arithmetic.
  const g = gaussianStream(7);
  const n = 48;
  const u = Array.from({ length: n }, () => g());
  const v = Array.from({ length: n }, () => g());
  const rank1 = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) rank1[i * n + j] = u[i]! * v[j]!;
  const r1 = computeStableRank(rank1, n, n);
  assert.ok(r1.stableRank !== null, 'rank-1 stable rank must be non-null');
  assert.ok(
    Math.abs(r1.stableRank - 1) <= 0.05 * 1,
    `rank-1 stableRank must be within 5% of 1, got ${r1.stableRank} (sigma1=${r1.sigma1}, frob=${r1.frobenius})`,
  );

  // Identity 16x16 -> ||I||_F^2 = 16, sigma1 = 1 -> stable rank 16.
  const id = new Float32Array(16 * 16);
  for (let i = 0; i < 16; i++) id[i * 16 + i] = 1;
  const rid = computeStableRank(id, 16, 16);
  assert.ok(rid.stableRank !== null && Math.abs(rid.stableRank - 16) <= 0.05 * 16, `identity stableRank ~16, got ${rid.stableRank}`);
  assert.ok(Math.abs(rid.sigma1 - 1) < 1e-6, `identity sigma1=1, got ${rid.sigma1}`);
  assert.ok(Math.abs(rid.frobenius - 4) < 1e-9, `identity frobenius=4 exactly, got ${rid.frobenius}`);

  // Zero matrix -> null stable rank, no NaN.
  const zero = computeStableRank(new Float32Array(8 * 8), 8, 8);
  assert.equal(zero.stableRank, null);
  assert.equal(zero.sigma1, 0);
  assert.equal(zero.frobenius, 0);

  // Determinism under a fixed seed.
  const again = computeStableRank(rank1, n, n);
  assert.deepEqual(again, r1, 'same seed must reproduce identical stable-rank estimate');
});

test('phase2-spectral (b): legacy Gram alpha is gated honestly (tailCount<=16, unreliable, note + CI)', () => {
  assert.equal(SPECTRAL_ALPHA_MIN_TAIL, 50, 'WeightWatcher min_evals gate');
  const g = gaussianStream(42);
  const rows = 64;
  const cols = 64;
  const w = new Float32Array(rows * cols);
  for (let i = 0; i < w.length; i++) w[i] = g();
  const res = computeSpectralMetricsFromMatrix(w, rows, cols);
  assert.equal(res.alphaReliable, false, 'd<=16 Gram path can never reach the >=50 tail gate');
  assert.ok(res.tailCount <= 16, `tailCount must be <=16 on the legacy path, got ${res.tailCount}`);
  assert.ok(res.alphaNote && res.alphaNote.includes('Insufficient tail'), `alphaNote must warn, got: ${res.alphaNote}`);
  assert.ok(res.alphaNote!.includes('50'), 'alphaNote must cite the >=50 gate');
  // Existing fields unchanged in shape/semantics.
  assert.ok(Number.isFinite(res.alpha) && res.alpha >= 1 && res.alpha <= 10);
  assert.equal(res.singularValuesNorm.length, 12);
  // Bootstrap CI: present iff tailCount>=3, deterministic, well-formed when present.
  const res2 = computeSpectralMetricsFromMatrix(w, rows, cols);
  assert.deepEqual(res2.alphaCi90 ?? null, res.alphaCi90 ?? null, 'seeded bootstrap CI must be deterministic');
  if (res.tailCount >= 3) {
    assert.ok(res.alphaCi90, `tailCount=${res.tailCount} (>=3) must yield a CI`);
    assert.ok(res.alphaCi90[0] < res.alphaCi90[1], `CI must be ordered, got ${res.alphaCi90}`);
    assert.ok(res.alphaCi90[0] >= 1, `Hill CI lower bound >=1, got ${res.alphaCi90[0]}`);
  } else {
    assert.equal(res.alphaCi90 ?? null, null, 'tailCount<3 must yield null CI');
  }

  // Zero matrix: gated fields present and honest, legacy placeholder alpha untouched.
  const zeroRes = computeSpectralMetricsFromMatrix(new Float32Array(16 * 64), 16, 64);
  assert.equal(zeroRes.spectralZone, 'dead_zero');
  assert.equal(zeroRes.alpha, 0);
  assert.equal(zeroRes.tailCount, 0);
  assert.equal(zeroRes.alphaReliable, false);
  assert.equal(zeroRes.alphaCi90 ?? null, null);
  assert.ok(zeroRes.alphaNote && zeroRes.alphaNote.includes('Insufficient tail'));
});

test('phase2-spectral (c): estimateSpectralAlphaLarge recovers a known Pareto spectrum (128x128, gated tail)', () => {
  const n = 128;
  const alphaTrue = 2.5;
  // Eigenvalues from Pareto(alpha=2.5) by seeded inverse CDF, sorted descending.
  const rng = mulberry32(2024);
  const lambdas: number[] = [];
  for (let i = 0; i < n; i++) {
    const u = rng();
    lambdas.push(Math.pow(Math.max(1 - u, 1e-9), -1 / (alphaTrue - 1)));
  }
  lambdas.sort((a, b) => b - a);
  const sigmas = lambdas.map((lam) => Math.sqrt(lam));
  const w = matrixWithSingularValues(sigmas, 101, 202);

  const est = estimateSpectralAlphaLarge(w, n, n);
  assert.equal(est.method, 'direct', '128 <= 256 must take the exact direct Gram path');
  assert.ok(est.eigenvalues.length === n, `direct path must return all ${n} eigenvalues`);
  assert.ok(
    Math.abs(est.eigenvalues[0]! - lambdas[0]!) <= 0.05 * lambdas[0]!,
    `largest eigenvalue recovery: got ${est.eigenvalues[0]}, constructed ${lambdas[0]}`,
  );
  assert.ok(est.tailCount >= 50, `tailCount must reach the >=50 gate, got ${est.tailCount}`);
  assert.equal(est.alphaReliable, true);
  assert.ok(est.alpha !== null, 'alpha must be reported when the tail gate passes');
  const trueHill = referenceHillAlpha(lambdas);
  assert.ok(
    Math.abs(est.alpha - trueHill) <= 0.8,
    `recovered alpha ${est.alpha} must be within 0.8 of constructed-spectrum Hill alpha ${trueHill}`,
  );
  assert.ok(
    Math.abs(est.alpha - alphaTrue) <= 0.8,
    `recovered alpha ${est.alpha} must be within 0.8 of nominal Pareto alpha ${alphaTrue}`,
  );
  assert.ok(est.alphaCi90 && est.alphaCi90[0] <= est.alpha && est.alpha <= est.alphaCi90[1], `CI must bracket alpha, got ${est.alphaCi90} vs ${est.alpha}`);
  assert.equal(est.alphaNote, undefined, 'no insufficiency note when the gate passes');
  // Stable rank from the same spectrum: sum(lambda)/lambda_max.
  const exactSr = lambdas.reduce((a, b) => a + b, 0) / lambdas[0]!;
  assert.ok(est.stableRank !== null && Math.abs(est.stableRank - exactSr) <= 0.1 * exactSr, `stableRank ${est.stableRank} vs exact ${exactSr}`);

  // Flat spectrum (identity): degenerate tail -> alpha null, never a fabricated value.
  const id = new Float32Array(64 * 64);
  for (let i = 0; i < 64; i++) id[i * 64 + i] = 1;
  const flat = estimateSpectralAlphaLarge(id, 64, 64);
  assert.equal(flat.alpha, null, 'flat spectrum must not fabricate an alpha');
  assert.equal(flat.alphaReliable, false);
  assert.ok(flat.alphaNote && flat.alphaNote.includes('Degenerate'), `flat-spectrum note, got: ${flat.alphaNote}`);
});

test('phase2-spectral (c2): randomized-sketch path engages above the direct cap and stays gated', () => {
  // 264x264 diagonal spectrum sigma_i = (i+1)^-1/2 (lambda_i = 1/(i+1)); minDim 264 > 256 forces sketch.
  const n = 264;
  const w = new Float32Array(n * n);
  let exactFrobSq = 0;
  for (let i = 0; i < n; i++) {
    const sigma = 1 / Math.sqrt(i + 1);
    w[i * n + i] = sigma;
    exactFrobSq += sigma * sigma;
  }
  const est = estimateSpectralAlphaLarge(w, n, n);
  assert.equal(est.method, 'randomized-sketch');
  assert.equal(est.sketchWidth, 64, 'default sketch width 64');
  assert.ok(est.eigenvalues.length === 64, 'sketch returns q eigenvalues');
  assert.ok(est.tailCount >= 50, `sketched tail must be able to reach >=50, got ${est.tailCount}`);
  assert.equal(est.alphaReliable, true);
  assert.ok(est.alpha !== null && est.alpha >= 1.5 && est.alpha <= 3.5, `sketch alpha in loose band, got ${est.alpha}`);
  // Frobenius is exact over the given matrix even on the sketch path.
  assert.ok(Math.abs(est.frobenius - Math.sqrt(exactFrobSq)) < 1e-5, `exact frobenius on sketch path, got ${est.frobenius}`);
  // sigma1 (lambda1 ~ 1) is the sketch's most reliable value: stable rank within 25% of exact H_n/1.
  let harmonic = 0;
  for (let i = 1; i <= n; i++) harmonic += 1 / i;
  assert.ok(
    est.stableRank !== null && Math.abs(est.stableRank - harmonic) <= 0.25 * harmonic,
    `sketch stableRank ${est.stableRank} vs exact ${harmonic}`,
  );
});

test('phase2-spectral (d): inspectExpertDeepHealth scan carries the new additive fields (demo qwen expert)', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(qwen)!;
  const scan = await inspectExpertDeepHealth({ arch, layerIndex: 2, expertIndex: 0 });
  assert.ok(scan, 'healthy expert scan must succeed');
  assert.ok('stableRank' in scan && 'alphaReliable' in scan && 'alphaTailCount' in scan, 'new fields must be present');
  assert.ok(
    scan.stableRank !== null && Number.isFinite(scan.stableRank) && scan.stableRank >= 1,
    `healthy expert stableRank must be a finite number >=1, got ${scan.stableRank}`,
  );
  assert.equal(scan.alphaReliable, false, 'legacy d<=16 path is structurally unreliable');
  assert.ok(
    Number.isInteger(scan.alphaTailCount) && scan.alphaTailCount >= 0 && scan.alphaTailCount <= 16,
    `alphaTailCount in [0,16], got ${scan.alphaTailCount}`,
  );
  // Legacy fields unchanged.
  assert.ok(scan.weightWatcherAlpha >= 1 && scan.weightWatcherAlpha <= 10);
  assert.ok(scan.effectiveRankRatio > 0.3);
});
