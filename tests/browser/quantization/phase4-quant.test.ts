import test from 'node:test';
import assert from 'node:assert/strict';
import {
  adaroundBlock,
  decodeTensorBytesToFloat32,
  encodeFloat32ToTensorBytes,
  encodeFloat32ToTensorBytesWithCertificates,
  dequantizeBlock,
  e8m0Value,
  f32ToUe4m3,
  nearestE2M1Code,
  quantizeBlock,
  quantizeBlockWithCertificate,
  ue4m3Value,
} from '../../../src/core/formats/quantCodecs';
import { mulberry32 } from '../../../src/core/weightMath';

// Phase 4 Lane A (Appendix E WP 4.1 exhaustive ScaleSearch + WP 4.3
// AdaRound-lite; Appendix C items 7-9). Default paths must stay
// byte-identical to the legacy fast tier; exhaustive/AdaRound are opt-in.

// ---------- helpers (patterns from phase0-quant.test.ts) ----------

function normal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function gaussianBlock(rng: () => number, n: number): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = normal(rng);
  return out;
}

function heavyTailedBlock(rng: () => number, n: number): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const sign = rng() < 0.5 ? -1 : 1;
    out[i] = sign * Math.exp(normal(rng)) * 0.08;
  }
  return out;
}

function mse(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let sse = 0;
  for (let i = 0; i < a.length; i++) {
    const d = (a[i] ?? 0) - (b[i] ?? 0);
    sse += d * d;
  }
  return sse / a.length;
}

function decodeWith(values: Float32Array, dtype: string, exhaustive: boolean): Float32Array {
  const bytes = quantizeBlock(values, dtype, exhaustive ? { scaleSearch: 'exhaustive' } : undefined);
  return dequantizeBlock(bytes, dtype);
}

function weightedError(w: Float32Array, q: Float32Array, c: Float64Array): number {
  const n = w.length;
  let total = 0;
  for (let i = 0; i < n; i++) {
    let rowDot = 0;
    for (let j = 0; j < n; j++) rowDot += (c[i * n + j] ?? 0) * ((q[j] ?? 0) - (w[j] ?? 0));
    total += ((q[i] ?? 0) - (w[i] ?? 0)) * rowDot;
  }
  return total;
}

/** Spiked covariance C = 0.05*I + 3*v*v^T with unit-norm seeded v (drawn after w from the same rng). */
function spikedFixture(seed: number, n: number): { w: Float32Array; c: Float64Array } {
  const rng = mulberry32(seed);
  const w = gaussianBlock(rng, n);
  const v = gaussianBlock(rng, n);
  let norm = 0;
  for (const x of v) norm += x * x;
  norm = Math.sqrt(norm);
  const c = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      c[i * n + j] = 3 * ((v[i] ?? 0) / norm) * ((v[j] ?? 0) / norm) + (i === j ? 0.05 : 0);
    }
  }
  return { w, c };
}

// ---------- exported FP4 helpers (Lane B contract) ----------

test('exports: nearestE2M1Code / ue4m3Value / e8m0Value match the historical private bodies', () => {
  assert.equal(nearestE2M1Code(0, 1), 0);
  assert.equal(nearestE2M1Code(0.24, 1), 0, 'below 0.25 midpoint -> magnitude 0');
  assert.equal(nearestE2M1Code(0.26, 1), 1, 'above midpoint -> 0.5 level');
  assert.equal(nearestE2M1Code(-0.26, 1), 9, 'negative 0.5 level code');
  assert.equal(nearestE2M1Code(4.9, 1), 6);
  assert.equal(nearestE2M1Code(5.0, 1), 7, 'magnitude index 7 is the saturated extremal level');
  assert.equal(nearestE2M1Code(-3, 0), 8, 'non-positive scale -> magnitude 0, sign preserved');

  assert.equal(ue4m3Value(0), 0);
  assert.equal(ue4m3Value(1), Math.pow(2, -6) / 8);
  assert.equal(ue4m3Value(8), Math.pow(2, -6));
  assert.equal(ue4m3Value(126), 448, 'largest code f32ToUe4m3 can produce');
  for (let code = 1; code <= 127; code++) {
    assert.ok(ue4m3Value(code) >= ue4m3Value(code - 1), `UE4M3 values must be non-decreasing at code ${code}`);
  }

  assert.equal(e8m0Value(0), Math.pow(2, -127));
  assert.equal(e8m0Value(127), 1);
  assert.equal(e8m0Value(254), Math.pow(2, 127));
  assert.ok(Number.isNaN(e8m0Value(255)), 'byte 255 is the E8M0 NaN code');

  // Threshold code is a nearest-level code at its scale (brute-force check).
  const table = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6];
  const rng = mulberry32(0xc0ffee);
  for (const scale of [0.25, 1, 3.7]) {
    for (let k = 0; k < 200; k++) {
      const v = normal(rng) * scale * 2;
      const decoded = (table[nearestE2M1Code(v, scale)] ?? 0) * scale;
      let brute = Infinity;
      for (const level of table) brute = Math.min(brute, Math.abs(level * scale - v));
      assert.ok(
        Math.abs(decoded - v) <= brute + 1e-12,
        `nearestE2M1Code(${v}, ${scale}) decoded error must equal the brute-force minimum`,
      );
    }
  }
});

// ---------- (a) NVFP4 exhaustive <= fast, strictly less on some blocks ----------

test('(a) NVFP4 exhaustive MSE <= fast MSE per block, strictly less on some blocks (Gaussian + heavy-tailed)', () => {
  const sets: Array<{ label: string; blocks: Float32Array[] }> = [];
  {
    const rng = mulberry32(0xa11ce001);
    const blocks: Float32Array[] = [];
    for (let b = 0; b < 200; b++) blocks.push(gaussianBlock(rng, 64));
    sets.push({ label: 'gaussian', blocks });
  }
  {
    const rng = mulberry32(0xa11ce002);
    const blocks: Float32Array[] = [];
    for (let b = 0; b < 200; b++) blocks.push(heavyTailedBlock(rng, 64));
    sets.push({ label: 'heavy-tailed', blocks });
  }
  for (const { label, blocks } of sets) {
    let fastTotal = 0;
    let exhTotal = 0;
    let strictBlocks = 0;
    for (const v of blocks) {
      const fastMse = mse(v, decodeWith(v, 'NVFP4', false));
      const exhMse = mse(v, decodeWith(v, 'NVFP4', true));
      assert.ok(
        exhMse <= fastMse + 1e-12,
        `NVFP4 ${label}: exhaustive MSE ${exhMse} must be <= fast MSE ${fastMse} per block`,
      );
      fastTotal += fastMse;
      exhTotal += exhMse;
      if (exhMse < fastMse - 1e-15) strictBlocks++;
    }
    const improvementPct = (100 * (fastTotal - exhTotal)) / fastTotal;
    console.log(
      `NVFP4 exhaustive ${label}: blocks=${blocks.length} fastMSE=${(fastTotal / blocks.length).toExponential(6)} ` +
        `exhMSE=${(exhTotal / blocks.length).toExponential(6)} improvement=${improvementPct.toFixed(2)}% strictBlocks=${strictBlocks}`,
    );
    assert.ok(exhTotal < fastTotal, `NVFP4 ${label}: aggregate exhaustive MSE must be strictly less than fast`);
    assert.ok(strictBlocks > 0, `NVFP4 ${label}: at least one block must strictly improve under exhaustive`);
  }
});

// ---------- (b) MXFP4 exhaustive <= fast ----------

test('(b) MXFP4 exhaustive MSE <= fast MSE per block (Gaussian + heavy-tailed)', () => {
  const sets: Array<{ label: string; blocks: Float32Array[] }> = [];
  {
    const rng = mulberry32(0xa11ce003);
    const blocks: Float32Array[] = [];
    for (let b = 0; b < 200; b++) blocks.push(gaussianBlock(rng, 32));
    sets.push({ label: 'gaussian', blocks });
  }
  {
    const rng = mulberry32(0xa11ce004);
    const blocks: Float32Array[] = [];
    for (let b = 0; b < 200; b++) blocks.push(heavyTailedBlock(rng, 32));
    sets.push({ label: 'heavy-tailed', blocks });
  }
  for (const { label, blocks } of sets) {
    let fastTotal = 0;
    let exhTotal = 0;
    let strictBlocks = 0;
    for (const v of blocks) {
      const fastMse = mse(v, decodeWith(v, 'MXFP4', false));
      const exhMse = mse(v, decodeWith(v, 'MXFP4', true));
      assert.ok(
        exhMse <= fastMse + 1e-12,
        `MXFP4 ${label}: exhaustive MSE ${exhMse} must be <= fast MSE ${fastMse} per block`,
      );
      fastTotal += fastMse;
      exhTotal += exhMse;
      if (exhMse < fastMse - 1e-15) strictBlocks++;
    }
    // Measured on these seeds: aggregate improvement is 0.00% (no strict
    // block) — E8M0 scales are powers of two, so the fast base±1 set already
    // contains the exhaustive argmin on random blocks. Only <= is asserted.
    console.log(
      `MXFP4 exhaustive ${label}: blocks=${blocks.length} fastMSE=${(fastTotal / blocks.length).toExponential(6)} ` +
        `exhMSE=${(exhTotal / blocks.length).toExponential(6)} strictBlocks=${strictBlocks}`,
    );
    assert.ok(exhTotal <= fastTotal + 1e-12, `MXFP4 ${label}: aggregate exhaustive MSE must be <= fast`);
  }
});

// ---------- byte parity of the default/fast path + exhaustive zero block ----------

test('(a) byte parity: default and explicit fast are identical to legacy quantizeBlock', () => {
  const rng = mulberry32(0xa11ce010);
  const samples: Array<{ dtype: string; values: Float32Array }> = [];
  for (const dtype of ['NVFP4', 'MXFP4']) {
    const n = dtype === 'NVFP4' ? 64 : 32;
    for (let b = 0; b < 10; b++) samples.push({ dtype, values: gaussianBlock(rng, n) });
    for (let b = 0; b < 10; b++) samples.push({ dtype, values: heavyTailedBlock(rng, n) });
    samples.push({ dtype, values: new Float32Array(n) }); // zero block
    const outlier = new Float32Array(n).fill(0.6);
    outlier[0] = 6.0;
    samples.push({ dtype, values: outlier });
  }
  for (const { dtype, values } of samples) {
    const legacy = quantizeBlock(values, dtype);
    assert.deepEqual(
      quantizeBlock(values, dtype, { scaleSearch: 'fast' }),
      legacy,
      `${dtype}: explicit fast must be byte-identical to legacy`,
    );
    assert.deepEqual(
      quantizeBlockWithCertificate(values, dtype).bytes,
      legacy,
      `${dtype}: default certificate bytes must be byte-identical to legacy`,
    );
    assert.deepEqual(
      quantizeBlockWithCertificate(values, dtype).certificate.searchTier,
      undefined,
      `${dtype}: default (fast) certificate must not carry searchTier`,
    );
  }

  // Tensor-level parity (default) and tier forwarding (exhaustive).
  const tensor = gaussianBlock(mulberry32(0xa11ce011), 128);
  assert.deepEqual(
    encodeFloat32ToTensorBytesWithCertificates(tensor, 'NVFP4').bytes,
    encodeFloat32ToTensorBytes(tensor, 'NVFP4'),
    'default tensor-with-certificates bytes must equal the legacy encoder',
  );
  assert.deepEqual(
    encodeFloat32ToTensorBytesWithCertificates(tensor, 'NVFP4', { scaleSearch: 'exhaustive' }).bytes,
    encodeFloat32ToTensorBytes(tensor, 'NVFP4', { scaleSearch: 'exhaustive' }),
    'exhaustive tensor bytes must follow the requested tier consistently',
  );

  // Exhaustive zero blocks keep scale code 0 and decode to zeros.
  const nvZero = quantizeBlock(new Float32Array(64), 'NVFP4', { scaleSearch: 'exhaustive' });
  for (let sb = 0; sb < 4; sb++) assert.equal(nvZero[sb], 0, `NVFP4 exhaustive zero scale byte ${sb} must be 0`);
  assert.ok(dequantizeBlock(nvZero, 'NVFP4').every((v) => v === 0), 'NVFP4 exhaustive zero block must decode to zeros');
  const mxZero = quantizeBlock(new Float32Array(32), 'MXFP4', { scaleSearch: 'exhaustive' });
  assert.equal(mxZero[0], 0, 'MXFP4 exhaustive zero scale byte must be 0');
  assert.ok(dequantizeBlock(mxZero, 'MXFP4').every((v) => v === 0), 'MXFP4 exhaustive zero block must decode to zeros');
});

test('exhaustive certificates describe the exhaustive bytes (scaleEnergy 0 by construction)', () => {
  const rng = mulberry32(0xa11ce012);
  for (const dtype of ['NVFP4', 'MXFP4']) {
    const n = dtype === 'NVFP4' ? 64 : 32;
    for (let b = 0; b < 10; b++) {
      const v = b % 2 === 0 ? gaussianBlock(rng, n) : heavyTailedBlock(rng, n);
      const { bytes, certificate } = quantizeBlockWithCertificate(v, dtype, { scaleSearch: 'exhaustive' });
      assert.deepEqual(
        bytes,
        quantizeBlock(v, dtype, { scaleSearch: 'exhaustive' }),
        `${dtype}: certificate-path bytes must equal direct exhaustive bytes`,
      );
      assert.equal(certificate.searchTier, 'exhaustive', `${dtype}: exhaustive certificate must carry searchTier`);
      assert.equal(certificate.scaleCode, bytes[0], `${dtype}: certificate scaleCode must match the written byte`);
      assert.equal(certificate.scaleEnergy, 0, `${dtype}: exhaustive scaleEnergy must be 0 by construction`);
      const decoded = dequantizeBlock(bytes, dtype);
      assert.ok(
        Math.abs(certificate.mse - mse(v, decoded)) <= 1e-12,
        `${dtype}: certificate mse must describe the exhaustive bytes`,
      );
    }
  }
});

// ---------- (c) AdaRound identity covariance: white-noise no-op guard ----------

test('(c) adaround identity covariance -> flips 0 and weighted error == SSE (NVFP4 + MXFP4)', () => {
  for (const dtype of ['NVFP4', 'MXFP4']) {
    const n = dtype === 'NVFP4' ? 64 : 32;
    const w = gaussianBlock(mulberry32(0xada00001), n);
    const identity = new Float64Array(n * n);
    for (let i = 0; i < n; i++) identity[i * n + i] = 1;
    const res = adaroundBlock(w, dtype, identity);
    const q0 = decodeWith(w, dtype, false);
    let sse = 0;
    for (let i = 0; i < n; i++) {
      const d = (q0[i] ?? 0) - (w[i] ?? 0);
      sse += d * d;
    }
    assert.equal(res.flips, 0, `${dtype}: identity covariance must apply zero flips (RTN is SSE-optimal per element)`);
    assert.ok(
      Math.abs(res.weightedErrorBefore - sse) <= 1e-9 * Math.max(1, sse),
      `${dtype}: weightedErrorBefore must equal SSE under identity covariance`,
    );
    assert.equal(res.weightedErrorAfter, res.weightedErrorBefore, `${dtype}: after must equal before with zero flips`);
    assert.deepEqual(res.quantized, q0, `${dtype}: identity-covariance result must be the RTN quantization`);
  }
});

// ---------- (d) AdaRound spiked covariance: strict weighted improvement ----------

test('(d) adaround spiked covariance -> strict weighted improvement, valid E2M1*scale levels', () => {
  const sortedLevels = [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6];

  // NVFP4: five measured seeds, all strictly improving with flips > 0.
  for (const seed of [0xada00002, 0xada00003, 0xada00004, 0xada00005, 0xada00006]) {
    const { w, c } = spikedFixture(seed, 64);
    const res = adaroundBlock(w, 'NVFP4', c);
    const improvementPct = (100 * (res.weightedErrorBefore - res.weightedErrorAfter)) / res.weightedErrorBefore;
    console.log(
      `NVFP4 adaround spiked seed=0x${seed.toString(16)}: flips=${res.flips} ` +
        `before=${res.weightedErrorBefore.toExponential(6)} after=${res.weightedErrorAfter.toExponential(6)} improvement=${improvementPct.toFixed(2)}%`,
    );
    assert.ok(res.weightedErrorAfter < res.weightedErrorBefore, `seed ${seed}: weighted error must strictly decrease`);
    assert.ok(res.flips > 0, `seed ${seed}: spiked covariance must produce at least one flip`);
    assert.ok(
      Math.abs(weightedError(w, res.quantized, c) - res.weightedErrorAfter) <= 1e-9 * Math.max(1, res.weightedErrorAfter),
      `seed ${seed}: reported weightedErrorAfter must match a direct recomputation`,
    );
    // Every flipped value stays on the fixed-scale E2M1 ladder.
    const baseBytes = quantizeBlock(w, 'NVFP4');
    for (let i = 0; i < 64; i++) {
      const scale = ue4m3Value(baseBytes[Math.floor(i / 16)] ?? 0);
      if (!(scale > 0)) {
        assert.equal(res.quantized[i], 0, `seed ${seed}: zero-scale element ${i} must stay 0`);
        continue;
      }
      const ratio = (res.quantized[i] ?? 0) / scale;
      let bestErr = Infinity;
      for (const level of sortedLevels) bestErr = Math.min(bestErr, Math.abs(level - ratio));
      assert.ok(bestErr < 1e-6, `seed ${seed}: quantized[${i}]/scale ${ratio} must be an E2M1 level`);
    }
    // Re-encoding the flipped values reproduces them on these fixtures.
    const roundTrip = decodeTensorBytesToFloat32(encodeFloat32ToTensorBytes(res.quantized, 'NVFP4'), 'NVFP4', 64);
    let maxDiff = 0;
    for (let i = 0; i < 64; i++) maxDiff = Math.max(maxDiff, Math.abs((roundTrip[i] ?? 0) - (res.quantized[i] ?? 0)));
    assert.ok(maxDiff <= 1e-6, `seed ${seed}: encode(decode) of flipped values must reproduce them (maxDiff ${maxDiff})`);
  }

  // MXFP4: same construction at n=32.
  {
    const { w, c } = spikedFixture(0xada00007, 32);
    const res = adaroundBlock(w, 'MXFP4', c);
    const improvementPct = (100 * (res.weightedErrorBefore - res.weightedErrorAfter)) / res.weightedErrorBefore;
    console.log(
      `MXFP4 adaround spiked: flips=${res.flips} before=${res.weightedErrorBefore.toExponential(6)} ` +
        `after=${res.weightedErrorAfter.toExponential(6)} improvement=${improvementPct.toFixed(2)}%`,
    );
    assert.ok(res.weightedErrorAfter < res.weightedErrorBefore, 'MXFP4: weighted error must strictly decrease');
    assert.ok(res.flips > 0, 'MXFP4: spiked covariance must produce at least one flip');
    assert.equal(res.scaleCode, quantizeBlock(w, 'MXFP4')[0], 'MXFP4: scaleCode must be the fixed fast scale byte');
    const roundTrip = decodeTensorBytesToFloat32(encodeFloat32ToTensorBytes(res.quantized, 'MXFP4'), 'MXFP4', 32);
    let maxDiff = 0;
    for (let i = 0; i < 32; i++) maxDiff = Math.max(maxDiff, Math.abs((roundTrip[i] ?? 0) - (res.quantized[i] ?? 0)));
    assert.ok(maxDiff <= 1e-6, `MXFP4: encode(decode) of flipped values must reproduce them (maxDiff ${maxDiff})`);
  }

  // Determinism: identical inputs give identical outputs.
  {
    const { w, c } = spikedFixture(0xada00003, 64);
    const a = adaroundBlock(w, 'NVFP4', c);
    const b = adaroundBlock(w, 'NVFP4', c);
    assert.deepEqual(a.quantized, b.quantized, 'adaroundBlock must be deterministic');
    assert.equal(a.flips, b.flips);
    assert.equal(a.weightedErrorAfter, b.weightedErrorAfter);
  }
});

// ---------- (e) AdaRound bounds, honesty, and validation ----------

test('(e) adaround maxPasses honored, finite under a wrong covariance, and validates inputs', () => {
  const { w, c: c1 } = spikedFixture(0xada00003, 64);
  const { c: c2 } = spikedFixture(0xada0000b, 64);

  // One pass flips each element at most once: flips <= n.
  const onePass = adaroundBlock(w, 'NVFP4', c1, { maxPasses: 1 });
  assert.ok(onePass.flips <= 64, `maxPasses=1 must bound flips to at most n (got ${onePass.flips})`);
  assert.ok(Number.isFinite(onePass.weightedErrorBefore), 'weightedErrorBefore must be finite');
  assert.ok(Number.isFinite(onePass.weightedErrorAfter), 'weightedErrorAfter must be finite');
  assert.ok(
    onePass.weightedErrorAfter <= onePass.weightedErrorBefore,
    'error under the supplied covariance must never increase',
  );

  // Zero passes is a pure no-op.
  const zeroPass = adaroundBlock(w, 'NVFP4', c1, { maxPasses: 0 });
  assert.equal(zeroPass.flips, 0, 'maxPasses=0 must apply no flips');
  assert.equal(zeroPass.weightedErrorAfter, zeroPass.weightedErrorBefore, 'maxPasses=0: after must equal before');

  // Wrong-covariance honesty (Appendix C item 8): flipping under C1 while
  // evaluating under a different C2 may worsen the true weighted error.
  // Only finiteness/boundedness are asserted — no improvement claim is made
  // under a covariance the flips were not optimized for.
  const wrongCov = adaroundBlock(w, 'NVFP4', c2);
  const evaluatedUnderC2 = weightedError(w, wrongCov.quantized, c2);
  const rtnUnderC2 = weightedError(w, decodeWith(w, 'NVFP4', false), c2);
  assert.ok(Number.isFinite(evaluatedUnderC2), 'wrong-covariance evaluation must be finite');
  assert.ok(Number.isFinite(rtnUnderC2), 'RTN evaluation under C2 must be finite');
  assert.ok(wrongCov.flips <= 4 * 64, 'default maxPasses=4 must bound flips to at most 4n');

  // Validation: FP4-only scope, canonical block length, covariance shape/finiteness.
  assert.throws(() => adaroundBlock(w, 'Q8_0', c1), RangeError, 'non-FP4 dtype must throw RangeError');
  assert.throws(
    () => adaroundBlock(new Float32Array(32), 'NVFP4', new Float64Array(32 * 32)),
    RangeError,
    'non-canonical NVFP4 block length must throw RangeError',
  );
  assert.throws(
    () => adaroundBlock(w, 'NVFP4', new Float64Array(10)),
    RangeError,
    'wrong covariance length must throw RangeError',
  );
  const badCov = new Float64Array(c1);
  badCov[5] = Number.NaN;
  assert.throws(() => adaroundBlock(w, 'NVFP4', badCov), RangeError, 'non-finite covariance must throw RangeError');
});

// ---------- (f) LUT binary search f32ToUe4m3 & single-pass FP4 parity ----------

test('(f) f32ToUe4m3 binary search matches exhaustive 0..126 scan on all midpoints and boundaries', () => {
  const linearReference = (val: number): number => {
    const abs = Math.max(0, Math.min(448, Math.abs(val)));
    let best = 0;
    let bestErr = Infinity;
    for (let i = 0; i < 127; i++) {
      const err = Math.abs(ue4m3Value(i) - abs);
      if (err < bestErr) {
        bestErr = err;
        best = i;
      }
    }
    return best;
  };

  // All 127 exact UE4M3 values and all 126 midpoints (+ below/above nudges)
  for (let i = 0; i < 127; i++) {
    const v = ue4m3Value(i);
    assert.equal(f32ToUe4m3(v), linearReference(v), `exact UE4M3 value at code ${i}`);
    assert.equal(f32ToUe4m3(-v), linearReference(-v), `negated exact UE4M3 value at code ${i}`);
    if (i < 126) {
      const next = ue4m3Value(i + 1);
      const mid = (v + next) / 2;
      // Exact midpoint must tie-break to the lower code `i`
      assert.equal(f32ToUe4m3(mid), i, `midpoint between ${i} and ${i + 1} must tie-break to lower code`);
      assert.equal(f32ToUe4m3(mid), linearReference(mid), `midpoint parity at ${i}`);
      const eps = Math.max(1e-12, (next - v) * 1e-6);
      assert.equal(f32ToUe4m3(mid - eps), linearReference(mid - eps), `below midpoint at ${i}`);
      assert.equal(f32ToUe4m3(mid + eps), linearReference(mid + eps), `above midpoint at ${i}`);
    }
  }

  // Boundary and special float inputs
  for (const edge of [0, -0, 1e-12, -1e-12, 447.999, 448, 448.001, 1e9, -1e9, Infinity, -Infinity, Number.NaN]) {
    assert.equal(f32ToUe4m3(edge), linearReference(edge), `boundary value ${edge}`);
  }
});

test('(g) encodeFloat32ToTensorBytes and encodeFloat32ToTensorBytesWithCertificates match byte-for-byte on NVFP4 and MXFP4 (fast & exhaustive)', () => {
  const rng = mulberry32(0x51a1e001);
  // Mix of full blocks, all-zero block, heavy-tailed block, and partial final block (205 elems)
  const sample = new Float32Array(205);
  const g = gaussianBlock(rng, 64);
  const h = heavyTailedBlock(rng, 64);
  const tail = gaussianBlock(rng, 13);
  sample.set(g, 0);
  // 64..127 left as all zeros
  sample.set(h, 128);
  sample.set(tail, 192);

  for (const dtype of ['NVFP4', 'MXFP4'] as const) {
    const blockElems = dtype === 'NVFP4' ? 64 : 32;
    const bytesPerBlock = dtype === 'NVFP4' ? 36 : 17;
    for (const scaleSearch of ['fast', 'exhaustive'] as const) {
      const opts = scaleSearch === 'exhaustive' ? { scaleSearch } : undefined;
      const plainBytes = encodeFloat32ToTensorBytes(sample, dtype, opts);
      const withCerts = encodeFloat32ToTensorBytesWithCertificates(sample, dtype, opts);

      assert.deepEqual(
        withCerts.bytes,
        plainBytes,
        `${dtype} (${scaleSearch}): tensor bytes with certificates must be byte-identical to plain encode`,
      );

      const nBlocks = Math.ceil(sample.length / blockElems);
      assert.equal(withCerts.certificates.length, nBlocks);

      for (let b = 0; b < nBlocks; b++) {
        const chunk = new Float32Array(blockElems);
        const start = b * blockElems;
        const len = Math.min(blockElems, sample.length - start);
        for (let i = 0; i < len; i++) chunk[i] = sample[start + i];

        const singleBlock = quantizeBlockWithCertificate(chunk, dtype, opts);
        const sliceBytes = withCerts.bytes.subarray(b * bytesPerBlock, (b + 1) * bytesPerBlock);
        assert.deepEqual(sliceBytes, singleBlock.bytes, `${dtype} (${scaleSearch}) block ${b}: slice bytes mismatch`);

        const cert = withCerts.certificates[b];
        assert.equal(cert.blockIndex, b);
        assert.equal(cert.blockElements, blockElems);
        assert.equal(cert.scaleCode, singleBlock.certificate.scaleCode);
        assert.equal(cert.scaleValue, singleBlock.certificate.scaleValue);
        assert.equal(cert.mse, singleBlock.certificate.mse);
        assert.equal(cert.maxAbsError, singleBlock.certificate.maxAbsError);
        assert.equal(cert.clipCount, singleBlock.certificate.clipCount);
        assert.equal(cert.roundEnergy, singleBlock.certificate.roundEnergy);
        assert.equal(cert.clipEnergy, singleBlock.certificate.clipEnergy);
        assert.equal(cert.scaleEnergy, singleBlock.certificate.scaleEnergy);
        assert.equal(cert.searchTier, singleBlock.certificate.searchTier);
      }
    }
  }
});
