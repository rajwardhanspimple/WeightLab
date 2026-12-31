import test from 'node:test';
import assert from 'node:assert/strict';
import {
  excessKurtosis,
  fuseRotationIntoGateUpDown,
  fwhtInPlace,
  fwhtNormalized,
  isPowerOfTwo,
  measureQuantizationBenefit,
  rotateRowsHadamard,
} from '../../../src/engines/quantization/fwhtRotation';
import { mulberry32 } from '../../../src/core/weightMath';

// WP 4.4 (CONTEXT.md Appendix E) — FWHT incoherence rotation EXPERIMENT.
// This lane implements/proves the pure math core only (no moeEngine wiring,
// no KL protocol over demo fixtures; that integration is a lead decision).
// Conventions pinned here:
//  - Unnormalized Sylvester H: H = H^T, H^2 = n*I. Normalized Q = H/sqrt(n):
//    orthogonal, symmetric, involution (Q^-1 = Q), norm-preserving.
//  - rotateRowsHadamard rotates each stored row as a vector. For a
//    non-power-of-two cols with { blockwise: true } it uses a greedy
//    largest-power-of-two block partition (block-diagonal orthogonal map).
//  - fuseRotationIntoGateUpDown rotates the hidden axis of gate/up rows
//    (input side) and of downT rows (= down columns, output side), which is
//    exact pre-quantization because Q is symmetric. Rotating the post-SiLU
//    intermediate space would NOT be fusible and is not done.
// Measured numbers (deterministic seeds below; NVFP4, cols=64, rows=16):
//  - Test (e) fixture (base sigma=0.5, one channel x20, seed 555):
//    plainMse=0.0114506 rotatedMse=0.00897026 (ratio 0.783),
//    plainKurtosis=67.41 rotatedKurtosis=-0.895.
//  - Probe grid over sigma in {0.1..2} x mult in {5,10,20,50,100} (single
//    outlier channel): ratio is sigma-invariant; x5 -> 0.97, x10 -> 0.96,
//    x20 -> 0.78 (win), x50 -> 1.05 (LOSS), x100 -> 1.70 (LOSS). NVFP4's
//    per-16 micro-scales localize a single extreme subblock, so spreading
//    an extreme outlier across all subblocks can hurt — the benefit is
//    NOT universal and must be measured per dtype/fixture.
//  - Four outlier channels (cols 0/16/32/48, one per NVFP4 subblock):
//    x20 -> ratio 0.694, x50 -> 0.808 (win: every plain subblock damaged).
//  - Test (d) fixture (rows=32, cols=64, sigma=1, channel 5 x20, seed 2024):
//    pooled excess kurtosis 92.06 -> -0.57 after rotation.

function normal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function randVec(rng: () => number, n: number, scale = 1): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = normal(rng) * scale;
  return out;
}

function norm2(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  assert.equal(a.length, b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

/** Independent population excess kurtosis (cross-checks the module helper). */
function localExcessKurtosis(values: ArrayLike<number>): number {
  const n = values.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += values[i];
  mean /= n;
  let m2 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = values[i] - mean;
    m2 += d * d;
    m4 += d * d * d * d;
  }
  m2 /= n;
  m4 /= n;
  return m2 === 0 ? 0 : m4 / (m2 * m2) - 3;
}

function rowOf(matrix: Float32Array, cols: number, r: number): Float32Array {
  return matrix.slice(r * cols, (r + 1) * cols);
}

test('(a) isPowerOfTwo + fwhtInPlace guards and H(Hx) = n*x (unnormalized)', () => {
  assert.equal(isPowerOfTwo(1), true);
  assert.equal(isPowerOfTwo(8), true);
  assert.equal(isPowerOfTwo(1024), true);
  assert.equal(isPowerOfTwo(0), false);
  assert.equal(isPowerOfTwo(48), false);
  assert.equal(isPowerOfTwo(-8), false);
  assert.equal(isPowerOfTwo(3.5), false);

  const rng = mulberry32(7);
  for (const n of [8, 64]) {
    const x = randVec(rng, n);
    const hx = new Float32Array(x);
    fwhtInPlace(hx);
    const hhx = new Float32Array(hx);
    fwhtInPlace(hhx);
    const expected = new Float32Array(n);
    for (let i = 0; i < n; i++) expected[i] = n * x[i];
    assert.ok(maxAbsDiff(hhx, expected) <= 1e-4 * n, `n=${n}: H(Hx)=${n}x`);

    // offset/n segment form transforms only that segment
    const buf = randVec(rng, n + 16);
    const seg = buf.slice(8, 8 + n);
    fwhtInPlace(buf, 8, n);
    const segRef = new Float32Array(seg);
    fwhtInPlace(segRef);
    assert.ok(maxAbsDiff(rowOf(buf, n + 16, 0).subarray(8, 8 + n) as Float32Array, segRef) <= 1e-6);
  }

  assert.throws(() => fwhtInPlace(new Float32Array(48)), RangeError);
  assert.throws(() => fwhtInPlace(new Float32Array(8), 4, 8), RangeError);
  assert.throws(() => fwhtNormalized(new Float32Array(48)), RangeError);
  assert.throws(() => fwhtNormalized(new Float32Array(0)), RangeError);
});

test('(a) normalized FWHT is an involution and preserves norm (n=8/64/1024)', () => {
  const rng = mulberry32(42);
  for (const n of [8, 64, 1024]) {
    const x = randVec(rng, n);
    const xCopy = new Float32Array(x);
    const qx = fwhtNormalized(x);
    assert.deepEqual(x, xCopy, 'fwhtNormalized must not mutate its input');
    const back = fwhtNormalized(qx);
    const tol = n >= 1024 ? 5e-4 : 1e-4;
    assert.ok(maxAbsDiff(back, x) <= tol, `n=${n}: Q(Qx)=x, maxDiff=${maxAbsDiff(back, x)}`);
    const relErr = Math.abs(norm2(qx) - norm2(x)) / norm2(x);
    assert.ok(relErr <= 1e-5, `n=${n}: norm preserved, relErr=${relErr}`);
    // unnormalized energy scaling also pinned: ||Hx||^2 = n*||x||^2
    const hx = new Float32Array(x);
    fwhtInPlace(hx);
    const energyRel = Math.abs(norm2(hx) ** 2 - n * norm2(x) ** 2) / (n * norm2(x) ** 2);
    assert.ok(energyRel <= 1e-4, `n=${n}: ||Hx||^2=n||x||^2`);
  }
});

test('(b) rotateRowsHadamard: pow2 full-row, non-pow2 blockwise, norm preserved', () => {
  const rng = mulberry32(99);

  // power-of-two cols: involution + per-row norm + input untouched
  const rows = 4;
  const cols = 64;
  const m = randVec(rng, rows * cols);
  const mCopy = new Float32Array(m);
  const rot = rotateRowsHadamard(m, rows, cols);
  assert.deepEqual(m, mCopy, 'input must not be mutated');
  for (let r = 0; r < rows; r++) {
    const before = norm2(rowOf(m, cols, r));
    const after = norm2(rowOf(rot, cols, r));
    assert.ok(Math.abs(after - before) / before <= 1e-5, `row ${r} norm`);
  }
  const back = rotateRowsHadamard(rot, rows, cols);
  assert.ok(maxAbsDiff(back, m) <= 1e-4, 'double rotation is identity');
  // blockwise flag on a pow2 cols is the same single-block transform
  assert.ok(maxAbsDiff(rotateRowsHadamard(m, rows, cols, { blockwise: true }), rot) <= 1e-6);

  // non-pow2 cols=48 -> blocks 32+16: block-diagonal orthogonal, still an
  // involution and norm-preserving, but not the identity.
  const rows2 = 3;
  const cols2 = 48;
  const m2 = randVec(rng, rows2 * cols2);
  const rot2 = rotateRowsHadamard(m2, rows2, cols2, { blockwise: true });
  assert.ok(maxAbsDiff(rot2, m2) > 1e-3, 'blockwise rotation must actually mix');
  for (let r = 0; r < rows2; r++) {
    const before = norm2(rowOf(m2, cols2, r));
    const after = norm2(rowOf(rot2, cols2, r));
    assert.ok(Math.abs(after - before) / before <= 1e-5, `blockwise row ${r} norm`);
  }
  const back2 = rotateRowsHadamard(rot2, rows2, cols2, { blockwise: true });
  assert.ok(maxAbsDiff(back2, m2) <= 1e-4, 'blockwise double rotation is identity');
  assert.throws(() => rotateRowsHadamard(m2, rows2, cols2), RangeError);
  assert.throws(() => rotateRowsHadamard(m2, rows2, cols2 + 1), RangeError);

  // large non-pow2 example from the spec: 5120 = 4096 + 1024
  const big = randVec(rng, 2 * 5120);
  const bigRot = rotateRowsHadamard(big, 2, 5120, { blockwise: true });
  for (let r = 0; r < 2; r++) {
    const before = norm2(rowOf(big, 5120, r));
    const after = norm2(rowOf(bigRot, 5120, r));
    assert.ok(Math.abs(after - before) / before <= 1e-4, `5120 row ${r} norm`);
  }
});

test('(c) fuseRotationIntoGateUpDown: exact pre-quantization functional identity', () => {
  const ffn = 8;
  const hidden = 64;
  const rng = mulberry32(12345);
  const gate = randVec(rng, ffn * hidden, 0.3);
  const up = randVec(rng, ffn * hidden, 0.3);
  const downT = randVec(rng, ffn * hidden, 0.3);
  const x = randVec(rng, hidden);
  const originals = [new Float32Array(gate), new Float32Array(up), new Float32Array(downT)];

  const silu = (v: number) => v / (1 + Math.exp(-v));
  const matVec = (mat: Float32Array, outRows: number, inCols: number, vec: ArrayLike<number>) => {
    const out = new Float32Array(outRows);
    for (let i = 0; i < outRows; i++) {
      let s = 0;
      for (let j = 0; j < inCols; j++) s += mat[i * inCols + j] * vec[j];
      out[i] = s;
    }
    return out;
  };
  // down is [hidden x ffn] conceptually; downT[k*hidden + i] = down[i][k]
  const downMatVec = (dT: Float32Array, h: ArrayLike<number>) => {
    const out = new Float32Array(hidden);
    for (let k = 0; k < ffn; k++) {
      for (let i = 0; i < hidden; i++) out[i] += dT[k * hidden + i] * h[k];
    }
    return out;
  };
  const swiglu = (g: Float32Array, u: Float32Array, vec: ArrayLike<number>) => {
    const gv = matVec(g, ffn, hidden, vec);
    const uv = matVec(u, ffn, hidden, vec);
    const h = new Float32Array(ffn);
    for (let k = 0; k < ffn; k++) h[k] = silu(gv[k]) * uv[k];
    return h;
  };

  const fused = fuseRotationIntoGateUpDown(gate, up, downT, ffn, hidden);
  assert.deepEqual(gate, originals[0], 'gate input not mutated');
  assert.deepEqual(up, originals[1], 'up input not mutated');
  assert.deepEqual(downT, originals[2], 'downT input not mutated');

  const hOrig = swiglu(gate, up, x);
  const yOrig = downMatVec(downT, hOrig);

  const xRot = fwhtNormalized(x); // Q x
  const hRot = swiglu(fused.gate, fused.up, xRot);
  // (Q g)·(Q x) = g·x per row => pre-activations and the SwiGLU product agree
  assert.ok(maxAbsDiff(hRot, hOrig) <= 1e-4, `h identity maxDiff=${maxAbsDiff(hRot, hOrig)}`);

  const yRot = downMatVec(fused.downT, hRot); // down' @ h'
  // down' = Q @ down => yRot = Q yOrig => Q yRot = yOrig (Q symmetric involution)
  const yBack = fwhtNormalized(yRot);
  assert.ok(maxAbsDiff(yBack, yOrig) <= 1e-4, `y identity maxDiff=${maxAbsDiff(yBack, yOrig)}`);
  assert.ok(norm2(yOrig) > 1e-3, 'fixture output must be non-trivial');

  // non-power-of-two hidden cannot full-row fuse
  assert.throws(
    () => fuseRotationIntoGateUpDown(new Float32Array(2 * 48), new Float32Array(2 * 48), new Float32Array(2 * 48), 2, 48),
    RangeError,
  );
});

test('(d) kurtosis reduction: one outlier channel (x20) is spread by rotation', () => {
  const rng = mulberry32(2024);
  const rows = 32;
  const cols = 64;
  const m = randVec(rng, rows * cols, 1);
  for (let r = 0; r < rows; r++) m[r * cols + 5] *= 20; // outlier channel

  const plain = localExcessKurtosis(m);
  assert.ok(Math.abs(plain - excessKurtosis(m)) <= 1e-9 * Math.max(1, Math.abs(plain)));

  const rotated = rotateRowsHadamard(m, rows, cols);
  const rotKurt = localExcessKurtosis(rotated);
  assert.ok(rotKurt < plain, `rotated kurtosis ${rotKurt} < plain ${plain}`);
  assert.ok(plain > 10, `fixture must be outlier-heavy, plain kurtosis=${plain}`);
  // each rotated entry is a linear combination of gaussians, so pooled
  // excess kurtosis should collapse toward ~0 from the plain value
  assert.ok(rotKurt < plain / 4, `strong reduction: plain=${plain} rotated=${rotKurt}`);
});

test('(e) measureQuantizationBenefit on outlier-heavy matrix (NVFP4): rotated MSE <= plain MSE', () => {
  const rng = mulberry32(555);
  const rows = 16;
  const cols = 64;
  const m = randVec(rng, rows * cols, 0.5);
  for (let r = 0; r < rows; r++) m[r * cols + 0] *= 20; // outlier channel
  const res = measureQuantizationBenefit(m, rows, cols, 'NVFP4');
  // eslint-disable-next-line no-console
  console.log(
    `[fwht] NVFP4 outlier fixture plainMse=${res.plainMse} rotatedMse=${res.rotatedMse} ` +
      `plainKurtosis=${res.plainKurtosis} rotatedKurtosis=${res.rotatedKurtosis}`,
  );
  assert.ok(res.rotatedKurtosis < res.plainKurtosis);
  assert.ok(res.rotatedMse <= res.plainMse, `rotatedMse=${res.rotatedMse} plainMse=${res.plainMse}`);
});
