import test from 'node:test';
import assert from 'node:assert/strict';
import { mulberry32 } from '../../../src/core/weightMath';
import {
  covarianceSqrt,
  estimateCovarianceFromDeltas,
  jacobiEigh,
  rectangularProcrustes,
  svdViaGram,
  transportTaskVector,
} from '../../../src/engines/translation/procrustesTransport';

/** Box-Muller Gaussian over a seeded mulberry32 stream (deterministic per seed). */
function gaussianStream(seed: number): () => number {
  const rng = mulberry32(seed);
  return () => {
    const u1 = Math.max(rng(), 1e-12);
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
}

function randomMatrix(rows: number, cols: number, seed: number): Float64Array {
  const g = gaussianStream(seed);
  const m = new Float64Array(rows * cols);
  for (let i = 0; i < m.length; i++) m[i] = g();
  return m;
}

function toF32(m: ArrayLike<number>): Float32Array {
  return Float32Array.from(m);
}

function matMul(A: ArrayLike<number>, rA: number, cA: number, B: ArrayLike<number>, cB: number): Float64Array {
  const rB = cA;
  assert.equal(B.length, rB * cB, 'matMul shape mismatch');
  const out = new Float64Array(rA * cB);
  for (let i = 0; i < rA; i++) {
    for (let k = 0; k < cA; k++) {
      const a = A[i * cA + k]!;
      if (a === 0) continue;
      for (let j = 0; j < cB; j++) out[i * cB + j]! += a * B[k * cB + j]!;
    }
  }
  return out;
}

function transpose(A: ArrayLike<number>, rows: number, cols: number): Float64Array {
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) out[j * rows + i] = A[i * cols + j]!;
  }
  return out;
}

function frobeniusNorm(A: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < A.length; i++) s += A[i]! * A[i]!;
  return Math.sqrt(s);
}

function frobeniusDiff(A: ArrayLike<number>, B: ArrayLike<number>): number {
  assert.equal(A.length, B.length, 'frobeniusDiff length mismatch');
  let s = 0;
  for (let i = 0; i < A.length; i++) {
    const d = A[i]! - B[i]!;
    s += d * d;
  }
  return Math.sqrt(s);
}

function identity(n: number): Float64Array {
  const m = new Float64Array(n * n);
  for (let i = 0; i < n; i++) m[i * n + i] = 1;
  return m;
}

/** Orthonormalise a list of equal-length vectors in place (modified Gram-Schmidt x2). */
function orthonormalizeVectors(vectors: Float64Array[], n: number): Float64Array[] {
  for (let col = 0; col < vectors.length; col++) {
    const v = vectors[col]!;
    for (let pass = 0; pass < 2; pass++) {
      for (let prev = 0; prev < col; prev++) {
        const b = vectors[prev]!;
        let dot = 0;
        for (let i = 0; i < n; i++) dot += v[i]! * b[i]!;
        for (let i = 0; i < n; i++) v[i]! -= dot * b[i]!;
      }
    }
    let normSq = 0;
    for (let i = 0; i < n; i++) normSq += v[i]! * v[i]!;
    const norm = Math.sqrt(normSq);
    assert.ok(norm > 1e-9, 'seeded Gram-Schmidt hit a degenerate vector');
    for (let i = 0; i < n; i++) v[i]! /= norm;
  }
  return vectors;
}

/**
 * Semi-orthogonal "true" map T [dSrc x dTgt] via Gram-Schmidt on seeded Gaussians:
 * orthonormal rows when dSrc <= dTgt, orthonormal columns when dSrc > dTgt.
 */
function semiOrthogonal(dSrc: number, dTgt: number, seed: number): Float64Array {
  const g = gaussianStream(seed);
  const T = new Float64Array(dSrc * dTgt);
  if (dSrc <= dTgt) {
    const rows: Float64Array[] = [];
    for (let i = 0; i < dSrc; i++) {
      const v = new Float64Array(dTgt);
      for (let j = 0; j < dTgt; j++) v[j] = g();
      rows.push(v);
    }
    orthonormalizeVectors(rows, dTgt);
    for (let i = 0; i < dSrc; i++) T.set(rows[i]!, i * dTgt);
  } else {
    const cols: Float64Array[] = [];
    for (let j = 0; j < dTgt; j++) {
      const v = new Float64Array(dSrc);
      for (let i = 0; i < dSrc; i++) v[i] = g();
      cols.push(v);
    }
    orthonormalizeVectors(cols, dSrc);
    for (let j = 0; j < dTgt; j++) {
      for (let i = 0; i < dSrc; i++) T[i * dTgt + j] = cols[j]![i]!;
    }
  }
  return T;
}

function addGaussianNoise(m: Float64Array, sigma: number, seed: number): Float64Array {
  const g = gaussianStream(seed);
  const out = new Float64Array(m);
  for (let i = 0; i < out.length; i++) out[i]! += sigma * g();
  return out;
}

/** V diag(values) V^T from jacobiEigh output (vectors stored column-wise). */
function reconstructEigh(values: Float64Array, vectors: Float64Array, d: number): Float64Array {
  const out = new Float64Array(d * d);
  for (let i = 0; i < d; i++) {
    for (let j = 0; j < d; j++) {
      let acc = 0;
      for (let l = 0; l < d; l++) acc += vectors[i * d + l]! * values[l]! * vectors[j * d + l]!;
      out[i * d + j] = acc;
    }
  }
  return out;
}

/** U diag(S) Vt from svdViaGram output. */
function reconstructSvd(U: Float64Array, S: Float64Array, Vt: Float64Array, rows: number, cols: number): Float64Array {
  const k = S.length;
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      let acc = 0;
      for (let l = 0; l < k; l++) acc += U[i * k + l]! * S[l]! * Vt[l * cols + j]!;
      out[i * cols + j] = acc;
    }
  }
  return out;
}

test('(a) jacobiEigh: diagonal matrix — values sorted descending, reconstruction exact', () => {
  const d = 4;
  const A = new Float64Array(d * d);
  const diag = [5, -1, 3, 0.5];
  for (let i = 0; i < d; i++) A[i * d + i] = diag[i]!;
  const { values, vectors } = jacobiEigh(A, d);
  assert.deepEqual([...values], [5, 3, 0.5, -1]);
  const reconErr = frobeniusDiff(reconstructEigh(values, vectors, d), A);
  console.log(`(a) diag reconstruction Frobenius err = ${reconErr.toExponential(2)}`);
  assert.ok(reconErr < 1e-9, `reconstruction err ${reconErr}`);
  const gramErr = frobeniusDiff(matMul(transpose(vectors, d, d), d, d, vectors, d), identity(d));
  assert.ok(gramErr < 1e-9, `V^T V - I err ${gramErr}`);
});

test('(a) jacobiEigh: dense symmetric (rotation-mixed) matrix — reconstruction + orthonormal V', () => {
  const d = 3;
  const A = new Float64Array([
    4, 1, 2,
    1, -1, 0.5,
    2, 0.5, 3,
  ]);
  const { values, vectors } = jacobiEigh(A, d);
  assert.ok(values[0]! >= values[1]! && values[1]! >= values[2]!, 'values descending');
  // Trace is invariant under orthogonal similarity.
  assert.ok(Math.abs(values[0]! + values[1]! + values[2]! - 6) < 1e-9, 'trace = sum of eigenvalues');
  const reconErr = frobeniusDiff(reconstructEigh(values, vectors, d), A);
  console.log(`(a) dense reconstruction Frobenius err = ${reconErr.toExponential(2)}; values = [${[...values].join(', ')}]`);
  assert.ok(reconErr < 1e-9, `reconstruction err ${reconErr}`);
  const gramErr = frobeniusDiff(matMul(transpose(vectors, d, d), d, d, vectors, d), identity(d));
  assert.ok(gramErr < 1e-9, `V^T V - I err ${gramErr}`);

  // Explicit rotation case: A = Q diag(4, 1, -2) Q^T for a 45-degree rotation in the (0,1) plane.
  const c = Math.SQRT1_2;
  const Q = new Float64Array([
    c, -c, 0,
    c, c, 0,
    0, 0, 1,
  ]);
  const Dmat = new Float64Array([
    4, 0, 0,
    0, 1, 0,
    0, 0, -2,
  ]);
  const A2 = matMul(matMul(Q, 3, 3, Dmat, 3), 3, 3, transpose(Q, 3, 3), 3);
  const r2 = jacobiEigh(A2, 3);
  const reconErr2 = frobeniusDiff(reconstructEigh(r2.values, r2.vectors, 3), A2);
  console.log(`(a) rotation-case reconstruction Frobenius err = ${reconErr2.toExponential(2)}; values = [${[...r2.values].join(', ')}]`);
  assert.ok(reconErr2 < 1e-9, `rotation reconstruction err ${reconErr2}`);
  assert.ok(Math.abs(r2.values[0]! - 4) < 1e-9 && Math.abs(r2.values[1]! - 1) < 1e-9 && Math.abs(r2.values[2]! + 2) < 1e-9);
});

test('(a) jacobiEigh: dimension cap d <= 256 is enforced', () => {
  assert.throws(() => jacobiEigh(new Float64Array(257 * 257), 257), RangeError);
  assert.throws(() => jacobiEigh(new Float64Array(4), 0), RangeError);
});

test('(b) svdViaGram: reconstruction U Sigma Vt ~= C for random 12x20 and 20x12', () => {
  for (const [rows, cols, seed] of [[12, 20, 101], [20, 12, 202]] as const) {
    const C = randomMatrix(rows, cols, seed);
    const { U, S, Vt, k } = svdViaGram(C, rows, cols);
    assert.equal(k, Math.min(rows, cols));
    assert.equal(U.length, rows * k);
    assert.equal(Vt.length, k * cols);
    for (let i = 1; i < k; i++) assert.ok(S[i - 1]! >= S[i]!, 'singular values descending');
    for (const s of S) assert.ok(s >= 0, 'singular values nonnegative');
    const err = frobeniusDiff(reconstructSvd(U, S, Vt, rows, cols), C);
    console.log(`(b) ${rows}x${cols} reconstruction Frobenius err = ${err.toExponential(2)} (||C||F = ${frobeniusNorm(C).toFixed(2)})`);
    assert.ok(err < 1e-9, `${rows}x${cols} reconstruction err ${err}`);
    const uErr = frobeniusDiff(matMul(transpose(U, rows, k), k, rows, U, k), identity(k));
    const vErr = frobeniusDiff(matMul(Vt, k, cols, transpose(Vt, k, cols), k), identity(k));
    console.log(`(b) ${rows}x${cols} U-col orthonormality err = ${uErr.toExponential(2)}, Vt-row err = ${vErr.toExponential(2)}`);
    assert.ok(uErr < 1e-9 && vErr < 1e-9, `factor orthonormality ${uErr}, ${vErr}`);
  }
});

test('(b) svdViaGram: rank-1 matrix — zero singular values completed to orthonormal factors', () => {
  const rows = 6;
  const cols = 8;
  const u = randomMatrix(rows, 1, 303);
  const v = randomMatrix(1, cols, 404);
  const C = matMul(u, rows, 1, v, cols);
  const { U, S, Vt, k } = svdViaGram(C, rows, cols);
  const err = frobeniusDiff(reconstructSvd(U, S, Vt, rows, cols), C);
  console.log(`(b) rank-1 reconstruction err = ${err.toExponential(2)}; S = [${[...S].map((s) => s.toExponential(1)).join(', ')}]`);
  // Reconstruction floor here is the Gram zero-singular floor (~1e-7): floored
  // sigma_i * u_i * (complement row)^T terms contribute at that scale, unlike
  // the full-rank cases above which reconstruct to ~1e-14.
  assert.ok(err < 1e-6, `rank-1 reconstruction err ${err}`);
  // Gram-route singular values have a ~sqrt(eps * ||C C^T||) floor for exact zeros.
  assert.ok(S[1]! < 1e-6, `trailing singular values are (near) zero, got ${S[1]}`);
  const vErr = frobeniusDiff(matMul(Vt, k, cols, transpose(Vt, k, cols), k), identity(k));
  const uErr = frobeniusDiff(matMul(transpose(U, rows, k), k, rows, U, k), identity(k));
  assert.ok(vErr < 1e-9 && uErr < 1e-9, `completed factors orthonormal: ${vErr}, ${uErr}`);
});

test('(c) rectangularProcrustes: widening 16 -> 24 recovers a row-orthonormal map (residual < 0.15)', () => {
  const tokens = 200;
  const dSrc = 16;
  const dTgt = 24;
  const HA = randomMatrix(tokens, dSrc, 11);
  const Ttrue = semiOrthogonal(dSrc, dTgt, 12);
  const HB = addGaussianNoise(matMul(HA, tokens, dSrc, Ttrue, dTgt), 0.05, 13);
  const { T, residual, orthogonalityError } = rectangularProcrustes(toF32(HA), toF32(HB), tokens, dSrc, dTgt);
  const mapErr = frobeniusDiff(T, Ttrue) / frobeniusNorm(Ttrue);
  console.log(
    `(c) 16->24 residual = ${residual.toFixed(4)}, orthogonalityError = ${orthogonalityError.toExponential(2)}, ` +
      `rel. map err vs T_true = ${mapErr.toFixed(4)}`,
  );
  assert.ok(residual < 0.15, `residual ${residual}`);
  assert.ok(orthogonalityError < 1e-9, `orthogonalityError ${orthogonalityError}`);
  assert.ok(mapErr < 0.25, `relative map recovery err ${mapErr}`);
});

test('(c) rectangularProcrustes: narrowing 24 -> 16 recovers a column-orthonormal map (residual < 0.15)', () => {
  // Tall case (dSrc > dTgt): `T = U V^T` (polar factor of H_src^T H_tgt) is the
  // least-squares minimiser only when H_src^T H_src is proportional to I, because
  // tr(T^T G T) is not constant over column-orthonormal T (unlike the widening
  // case). So the asserted fixture uses exactly isotropic source activations
  // (H_A^T H_A = tokens * I, columns orthonormalised then scaled). The
  // anisotropic-Gaussian diagnostic below is REPORTED, not asserted < 0.15:
  // at M=200 its sample-covariance fluctuation pushes the polar residual to
  // ~0.18 even though T_true itself attains ~0.05. That is a property of the
  // polar-factor definition in WP 3.4, surfaced here as numeric evidence.
  const tokens = 200;
  const dSrc = 24;
  const dTgt = 16;
  const Ttrue = semiOrthogonal(dSrc, dTgt, 22);

  // Isotropic source: orthonormal columns (length `tokens`), scaled by sqrt(tokens).
  const rawCols: Float64Array[] = [];
  const raw = randomMatrix(tokens, dSrc, 26);
  for (let j = 0; j < dSrc; j++) {
    const col = new Float64Array(tokens);
    for (let i = 0; i < tokens; i++) col[i] = raw[i * dSrc + j]!;
    rawCols.push(col);
  }
  orthonormalizeVectors(rawCols, tokens);
  const HA = new Float64Array(tokens * dSrc);
  const scale = Math.sqrt(tokens);
  for (let j = 0; j < dSrc; j++) {
    for (let i = 0; i < tokens; i++) HA[i * dSrc + j] = rawCols[j]![i]! * scale;
  }
  const HB = addGaussianNoise(matMul(HA, tokens, dSrc, Ttrue, dTgt), 0.05, 27);
  const { T, residual, orthogonalityError } = rectangularProcrustes(toF32(HA), toF32(HB), tokens, dSrc, dTgt);
  const mapErr = frobeniusDiff(T, Ttrue) / frobeniusNorm(Ttrue);
  console.log(
    `(c) 24->16 isotropic residual = ${residual.toFixed(4)}, orthogonalityError = ${orthogonalityError.toExponential(2)}, ` +
      `rel. map err vs T_true = ${mapErr.toFixed(4)}`,
  );
  assert.ok(residual < 0.15, `residual ${residual}`);
  assert.ok(orthogonalityError < 1e-9, `orthogonalityError ${orthogonalityError}`);
  assert.ok(mapErr < 0.25, `relative map recovery err ${mapErr}`);

  // Anisotropic diagnostic (reported only): iid Gaussian source at the same M/noise.
  const HAgauss = randomMatrix(tokens, dSrc, 21);
  const HBgauss = addGaussianNoise(matMul(HAgauss, tokens, dSrc, Ttrue, dTgt), 0.05, 23);
  const diag = rectangularProcrustes(toF32(HAgauss), toF32(HBgauss), tokens, dSrc, dTgt);
  console.log(
    `(c) 24->16 ANISOTROPIC diagnostic residual = ${diag.residual.toFixed(4)} (polar factor, not asserted < 0.15; ` +
      `T_true itself attains ~0.05)`,
  );
});

test('(d) transportTaskVector: expanding case preserves norm and satisfies the functional identity', () => {
  const tokens = 256;
  const dinA = 12;
  const dinB = 18;
  const doutA = 10;
  const doutB = 15;

  const HinA = randomMatrix(tokens, dinA, 31);
  const TinTrue = semiOrthogonal(dinA, dinB, 32);
  const HinB = addGaussianNoise(matMul(HinA, tokens, dinA, TinTrue, dinB), 0.01, 33);
  const WA = randomMatrix(doutA, dinA, 34); // [doutA x dinA], acts as H @ WA^T
  const HoutA = matMul(HinA, tokens, dinA, transpose(WA, doutA, dinA), doutA);
  const ToutTrue = semiOrthogonal(doutA, doutB, 35);
  const HoutB = addGaussianNoise(matMul(HoutA, tokens, doutA, ToutTrue, doutB), 0.01, 36);

  const TinEst = rectangularProcrustes(toF32(HinA), toF32(HinB), tokens, dinA, dinB);
  const ToutEst = rectangularProcrustes(toF32(HoutA), toF32(HoutB), tokens, doutA, doutB);
  console.log(
    `(d) TinEst residual = ${TinEst.residual.toFixed(4)} (orth ${TinEst.orthogonalityError.toExponential(1)}), ` +
      `ToutEst residual = ${ToutEst.residual.toFixed(4)} (orth ${ToutEst.orthogonalityError.toExponential(1)})`,
  );
  assert.ok(TinEst.orthogonalityError < 1e-9 && ToutEst.orthogonalityError < 1e-9);

  const tauA = toF32(randomMatrix(doutA, dinA, 37));
  const tauB = transportTaskVector(tauA, doutA, dinA, TinEst.T, ToutEst.T);
  assert.ok(tauB instanceof Float64Array);
  assert.equal(tauB.length, doutB * dinB);

  const normA = frobeniusNorm(tauA);
  const normB = frobeniusNorm(tauB);
  const relNormErr = Math.abs(normB - normA) / normA;
  console.log(`(d) norm preservation: ||tauA||F = ${normA.toFixed(6)}, ||tauB||F = ${normB.toFixed(6)}, rel err = ${relNormErr.toExponential(2)}`);
  assert.ok(relNormErr < 1e-9, `relative norm error ${relNormErr}`);

  // Functional identity: H_in_B @ tauB^T  ~=  (H_in_A @ tauA^T) @ Tout_true.
  const lhs = matMul(HinB, tokens, dinB, transpose(tauB, doutB, dinB), doutB);
  const deltaOutA = matMul(HinA, tokens, dinA, transpose(tauA, doutA, dinA), doutA);
  const rhs = matMul(deltaOutA, tokens, doutA, ToutTrue, doutB);
  const relErr = frobeniusDiff(lhs, rhs) / frobeniusNorm(rhs);
  console.log(`(d) functional relative error ||H_B tauB^T - (H_A tauA^T) Tout_true|| / ||rhs|| = ${relErr.toFixed(4)}`);
  assert.ok(relErr < 0.35, `functional relative error ${relErr}`);
});

test('(d) transportTaskVector: square case pins orientation (transposed composition fails functionally)', () => {
  // With square orthogonal maps the paper-literal letters (Tout @ tauA @ Tin^T)
  // are shape-valid under THIS module's T convention — and functionally wrong.
  // The correct composition here is Tout^T @ tauA @ Tin (module header derivation).
  const tokens = 128;
  const d = 8;
  const HinA = randomMatrix(tokens, d, 41);
  const TinTrue = semiOrthogonal(d, d, 42);
  const HinB = matMul(HinA, tokens, d, TinTrue, d);
  const WA = randomMatrix(d, d, 43);
  const HoutA = matMul(HinA, tokens, d, transpose(WA, d, d), d);
  const ToutTrue = semiOrthogonal(d, d, 44);
  const HoutB = matMul(HoutA, tokens, d, ToutTrue, d);

  const TinEst = rectangularProcrustes(toF32(HinA), toF32(HinB), tokens, d, d).T;
  const ToutEst = rectangularProcrustes(toF32(HoutA), toF32(HoutB), tokens, d, d).T;
  const tauA = toF32(randomMatrix(d, d, 45));
  const tauAF64 = Float64Array.from(tauA);

  const tauBCorrect = transportTaskVector(tauA, d, d, TinEst, ToutEst);
  // Transposed-letters candidate: Tout @ tauA @ Tin^T (shape-valid only because square).
  const tauBWrong = matMul(matMul(ToutEst, d, d, tauAF64, d), d, d, transpose(TinEst, d, d), d);

  const deltaOutA = matMul(HinA, tokens, d, transpose(tauA, d, d), d);
  const rhs = matMul(deltaOutA, tokens, d, ToutTrue, d);
  const relCorrect = frobeniusDiff(matMul(HinB, tokens, d, transpose(tauBCorrect, d, d), d), rhs) / frobeniusNorm(rhs);
  const relWrong = frobeniusDiff(matMul(HinB, tokens, d, transpose(tauBWrong, d, d), d), rhs) / frobeniusNorm(rhs);
  console.log(`(d) square orientation check: correct rel err = ${relCorrect.toExponential(2)}, transposed-letters rel err = ${relWrong.toFixed(4)}`);
  assert.ok(relCorrect < 0.05, `correct composition rel err ${relCorrect}`);
  assert.ok(relWrong > 0.2, `transposed composition should fail, got ${relWrong}`);
  assert.ok(relWrong > 10 * relCorrect, 'orientation gap should be decisive');
});

test('(d) transportTaskVector: shrinking case does not increase the norm', () => {
  const dinA = 18;
  const dinB = 12;
  const doutA = 15;
  const doutB = 10;
  const Tin = semiOrthogonal(dinA, dinB, 51); // [18 x 12] column-orthonormal
  const Tout = semiOrthogonal(doutA, doutB, 52); // [15 x 10] column-orthonormal
  const tauA = toF32(randomMatrix(doutA, dinA, 53));
  const tauB = transportTaskVector(tauA, doutA, dinA, Tin, Tout);
  const normA = frobeniusNorm(tauA);
  const normB = frobeniusNorm(tauB);
  console.log(`(d) shrinking norm ratio = ${(normB / normA).toFixed(4)} (must be <= 1)`);
  assert.ok(normB <= normA * (1 + 1e-12), `shrinking norm grew: ${normB} > ${normA}`);
});

test('(e) ACTMat: covariance of known deltas matches hand-computed outer-product mean', () => {
  const deltas = [
    new Float32Array([1, 0, 2, 0]),
    new Float32Array([0, 1, 0, 3]),
    new Float32Array([1, 1, 1, 1]),
  ];
  const C = estimateCovarianceFromDeltas(deltas, 4);
  // (d1 d1^T + d2 d2^T + d3 d3^T) / 3, computed by hand.
  const expected = new Float64Array([
    2 / 3, 1 / 3, 1, 1 / 3,
    1 / 3, 2 / 3, 1 / 3, 4 / 3,
    1, 1 / 3, 5 / 3, 1 / 3,
    1 / 3, 4 / 3, 1 / 3, 10 / 3,
  ]);
  const err = frobeniusDiff(C, expected);
  console.log(`(e) ACTMat covariance Frobenius err vs hand-computed = ${err.toExponential(2)}`);
  assert.ok(err < 1e-12, `covariance err ${err}`);
});

test('(e) ACTMat: covarianceSqrt squares back to C (full-rank and rank-deficient)', () => {
  const deltas = [
    new Float32Array([1, 0, 2, 0]),
    new Float32Array([0, 1, 0, 3]),
    new Float32Array([1, 1, 1, 1]),
  ];
  const C = estimateCovarianceFromDeltas(deltas, 4);
  const S = covarianceSqrt(C, 4);
  const symErr = frobeniusDiff(S, transpose(S, 4, 4));
  const sqErr = frobeniusDiff(matMul(S, 4, 4, S, 4), C);
  console.log(`(e) sqrt symmetry err = ${symErr.toExponential(2)}, ||S^2 - C||F = ${sqErr.toExponential(2)}`);
  assert.ok(symErr < 1e-12, `sqrt symmetry err ${symErr}`);
  assert.ok(sqErr < 1e-9, `sqrt squared err ${sqErr}`);

  // Rank-deficient: two deltas spanning a 2-D subspace of R^3.
  const C2 = estimateCovarianceFromDeltas([new Float32Array([2, 0, 1]), new Float32Array([0, 3, 1])], 3);
  const S2 = covarianceSqrt(C2, 3);
  const sqErr2 = frobeniusDiff(matMul(S2, 3, 3, S2, 3), C2);
  console.log(`(e) rank-deficient ||S^2 - C||F = ${sqErr2.toExponential(2)}`);
  assert.ok(sqErr2 < 1e-9, `rank-deficient sqrt squared err ${sqErr2}`);

  assert.throws(() => estimateCovarianceFromDeltas([], 4), RangeError);
});
