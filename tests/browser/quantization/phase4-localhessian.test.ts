import test from 'node:test';
import assert from 'node:assert/strict';
import { dequantizeBlock, quantizeBlock, quantizeBlockWithCertificate } from '../../../src/core/formats/quantCodecs';
import {
  LOCAL_HESSIAN_EVIDENCE_ORIGIN,
  localHessianFromByot,
  quantizeNvfp4BlockLocalHessian,
  quantizeNvfp4TensorLocalHessian,
} from '../../../src/engines/quantization/localHessianQuant';
import type { ByotTelemetry } from '../../../src/engines/experts/byotTelemetry';
import { mulberry32 } from '../../../src/core/weightMath';

// ---------- helpers (mirrors of the quantCodecs formulas, for brute force) ----------

function normal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function gaussian(rng: () => number, n: number, scale = 1): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = normal(rng) * scale;
  return out;
}

function ue4m3Decode(code: number): number {
  const e = (code >> 3) & 15;
  const m = code & 7;
  return e === 0 ? (m / 8) * Math.pow(2, -6) : (1 + m / 8) * Math.pow(2, e - 7);
}

const E2M1_MAG = [0, 0.5, 1, 1.5, 2, 3, 4, 6];

function nearestE2M1Code(v: number, scale: number): number {
  const a = scale > 0 ? Math.abs(v) / scale : 0;
  const magIdx = a < 0.25 ? 0 : a < 0.75 ? 1 : a < 1.25 ? 2 : a < 1.75 ? 3 : a < 2.5 ? 4 : a < 3.5 ? 5 : a < 5.0 ? 6 : 7;
  return (v < 0 ? 8 : 0) + magIdx;
}

function decodeMicro(v: ArrayLike<number>, scale: number): Float64Array {
  const out = new Float64Array(16);
  for (let i = 0; i < 16; i++) {
    const code = nearestE2M1Code(v[i], scale);
    const mag = E2M1_MAG[code & 7] * scale;
    out[i] = (code & 8) !== 0 ? -mag : mag;
  }
  return out;
}

function identityHessians(count: number, scale = 1): Float64Array[] {
  const out: Float64Array[] = [];
  for (let b = 0; b < count; b++) {
    const h = new Float64Array(256);
    for (let i = 0; i < 16; i++) h[i * 16 + i] = scale;
    out.push(h);
  }
  return out;
}

/** H = 0.05·I + 3·v·v^T with a seeded unit v (the task's spiked fixture). */
function spikedHessian(seed: number): Float64Array {
  const rng = mulberry32(seed);
  const v = new Float64Array(16);
  let norm2 = 0;
  for (let i = 0; i < 16; i++) {
    v[i] = normal(rng);
    norm2 += v[i] * v[i];
  }
  const inv = 1 / Math.sqrt(norm2);
  const h = new Float64Array(256);
  for (let r = 0; r < 16; r++) {
    for (let c = 0; c < 16; c++) {
      h[r * 16 + c] = 3 * (v[r] * inv) * (v[c] * inv) + (r === c ? 0.05 : 0);
    }
  }
  return h;
}

function weightedError64(values: Float32Array, decoded: ArrayLike<number>, hessians: Float64Array[]): number {
  let total = 0;
  for (let sb = 0; sb < 4; sb++) {
    const h = hessians[sb];
    const d = new Float64Array(16);
    for (let i = 0; i < 16; i++) d[i] = decoded[sb * 16 + i] - values[sb * 16 + i];
    for (let r = 0; r < 16; r++) {
      let hd = 0;
      for (let c = 0; c < 16; c++) hd += h[r * 16 + c] * d[c];
      total += d[r] * hd;
    }
  }
  return total;
}

function sse64(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

/** Best plain-MSE (exhaustive codes 1..127) decoded block, brute-forced in-test. */
function plainExhaustiveDecoded(values64: Float32Array): Float64Array {
  const out = new Float64Array(64);
  for (let sb = 0; sb < 4; sb++) {
    const micro = values64.subarray(sb * 16, sb * 16 + 16);
    let bestSse = Infinity;
    let bestDec: Float64Array | null = null;
    for (let code = 1; code <= 127; code++) {
      const dec = decodeMicro(micro, ue4m3Decode(code));
      let sse = 0;
      for (let i = 0; i < 16; i++) sse += (dec[i] - micro[i]) ** 2;
      if (sse < bestSse) {
        bestSse = sse;
        bestDec = dec;
      }
    }
    out.set(bestDec as Float64Array, sb * 16);
  }
  return out;
}

function relClose(a: number, b: number, tol = 1e-9): boolean {
  return Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b));
}

// ---------- (a) identity Hessian degenerates to plain MSE search ----------

test('(a) identity Hessians: LH-fast bytes == quantizeBlock; LH-exhaustive weighted == plain SSE and MSE <= fast certificate', (t) => {
  assert.equal(LOCAL_HESSIAN_EVIDENCE_ORIGIN, 'calibration-required');
  for (const seed of [11, 22, 33]) {
    const rng = mulberry32(seed);
    const values = gaussian(rng, 64, 0.8);

    // Fast tier, H=I: must reproduce quantizeBlock byte-for-byte.
    const fast = quantizeNvfp4BlockLocalHessian(values, identityHessians(4));
    assert.deepEqual(fast.bytes, quantizeBlock(values, 'NVFP4'), `seed ${seed}: LH-fast(I) bytes differ from quantizeBlock`);
    for (const b of fast.blocks) assert.ok(relClose(b.weightedError, b.plainSse, 1e-12), `seed ${seed} micro ${b.microBlockIndex}: weighted ${b.weightedError} != plain ${b.plainSse}`);

    // Exhaustive tier, H=I: objective is exactly SSE, so weighted == plain,
    // and its MSE cannot exceed the fast certificate's MSE (superset search),
    // while the plain-exhaustive brute force in-test agrees on MSE.
    const exh = quantizeNvfp4BlockLocalHessian(values, identityHessians(4), { exhaustive: true });
    // Lane A exhaustive tier (landed): same 1..127 candidate set on nonzero
    // micro-blocks, so with H=I the bytes must match Lane A directly.
    assert.deepEqual(
      exh.bytes,
      quantizeBlock(values, 'NVFP4', { scaleSearch: 'exhaustive' }),
      `seed ${seed}: LH-exhaustive(I) bytes differ from Lane A exhaustive quantizeBlock`,
    );
    const cert = quantizeBlockWithCertificate(values, 'NVFP4');
    assert.deepEqual(cert.bytes, quantizeBlock(values, 'NVFP4'));
    const decoded = dequantizeBlock(exh.bytes, 'NVFP4');
    const lhMse = sse64(values, decoded) / 64;
    const bruteMse = sse64(values, plainExhaustiveDecoded(values)) / 64;
    for (const b of exh.blocks) {
      assert.ok(relClose(b.weightedError, b.plainSse, 1e-12), `seed ${seed} micro ${b.microBlockIndex}: exhaustive weighted ${b.weightedError} != plain ${b.plainSse}`);
    }
    assert.ok(lhMse <= cert.certificate.mse + 1e-12, `seed ${seed}: LH-exhaustive MSE ${lhMse} > fast MSE ${cert.certificate.mse}`);
    assert.ok(relClose(lhMse, bruteMse, 1e-9), `seed ${seed}: LH-exhaustive MSE ${lhMse} != brute-force exhaustive MSE ${bruteMse}`);
    t.diagnostic(`seed ${seed}: LH-exhaustive MSE=${lhMse.toExponential(4)} fast MSE=${cert.certificate.mse.toExponential(4)} fast-bytes-identical=true`);
  }
});

// ---------- (b) spiked Hessian: LH beats plain MSE under the weighted metric ----------

test('(b) spiked Hessian H=0.05I+3vv^T: LH weighted error <= plain MSE-search weighted error (strict on seeded cases)', (t) => {
  let strictVsFast = 0;
  let strictVsExhaustive = 0;
  const cases = 20;
  for (let k = 0; k < cases; k++) {
    const seed = 100 + k;
    const values = gaussian(mulberry32(seed), 64, 0.8);
    const h = spikedHessian(1000 + seed);
    const hessians = [h, h, h, h];

    const lh = quantizeNvfp4BlockLocalHessian(values, hessians, { exhaustive: true });
    const lhDecoded = dequantizeBlock(lh.bytes, 'NVFP4');
    const lhWeighted = lh.blocks.reduce((s, b) => s + b.weightedError, 0);
    const lhWeightedFromDecoded = weightedError64(values, lhDecoded, hessians);
    assert.ok(relClose(lhWeighted, lhWeightedFromDecoded, 1e-9), `seed ${seed}: reported weighted ${lhWeighted} != decoded weighted ${lhWeightedFromDecoded}`);

    const plainFastWeighted = weightedError64(values, dequantizeBlock(quantizeBlock(values, 'NVFP4'), 'NVFP4'), hessians);
    const plainExhWeighted = weightedError64(values, plainExhaustiveDecoded(values), hessians);

    assert.ok(lhWeighted <= plainFastWeighted + 1e-9 * Math.max(1, plainFastWeighted), `seed ${seed}: LH ${lhWeighted} > plain-fast weighted ${plainFastWeighted}`);
    assert.ok(lhWeighted <= plainExhWeighted + 1e-9 * Math.max(1, plainExhWeighted), `seed ${seed}: LH ${lhWeighted} > plain-exhaustive weighted ${plainExhWeighted}`);
    if (lhWeighted < plainFastWeighted - 1e-12) strictVsFast++;
    if (lhWeighted < plainExhWeighted - 1e-12) strictVsExhaustive++;
    if (k === 0) {
      t.diagnostic(
        `seed ${seed}: LH weighted=${lhWeighted.toExponential(4)} plain-fast=${plainFastWeighted.toExponential(4)} plain-exhaustive=${plainExhWeighted.toExponential(4)} ` +
        `gain-vs-exhaustive=${(((plainExhWeighted - lhWeighted) / plainExhWeighted) * 100).toFixed(2)}%`,
      );
    }
  }
  t.diagnostic(`strict improvements: vs plain-fast ${strictVsFast}/${cases}, vs plain-exhaustive ${strictVsExhaustive}/${cases}`);
  assert.ok(strictVsFast >= 1, 'expected at least one seeded strict weighted improvement over plain fast MSE search');
});

test('(b2) diagonal weighted Hessian: exhaustive LH matches in-test brute-force argmin per micro-block', () => {
  const rng = mulberry32(777);
  const values = gaussian(rng, 64, 1.1);
  const w: number[] = [];
  for (let i = 0; i < 16; i++) w.push(0.1 + rng() * 4);
  const h = new Float64Array(256);
  for (let i = 0; i < 16; i++) h[i * 16 + i] = w[i];
  const lh = quantizeNvfp4BlockLocalHessian(values, [h, h, h, h], { exhaustive: true });
  for (let sb = 0; sb < 4; sb++) {
    const micro = values.subarray(sb * 16, sb * 16 + 16);
    let bruteBest = Infinity;
    for (let code = 1; code <= 127; code++) {
      const dec = decodeMicro(micro, ue4m3Decode(code));
      let we = 0;
      for (let i = 0; i < 16; i++) we += w[i] * (dec[i] - micro[i]) ** 2;
      if (we < bruteBest) bruteBest = we;
    }
    assert.ok(relClose(lh.blocks[sb].weightedError, bruteBest, 1e-9), `micro ${sb}: LH ${lh.blocks[sb].weightedError} != brute ${bruteBest}`);
  }
});

// ---------- (c) decode round-trip ----------

test('(c) round-trip: dequantizeBlock(bytes, NVFP4) finite, 64 elems; tensor path concatenates blocks', () => {
  const values = gaussian(mulberry32(4242), 128, 0.5);
  const hessians = identityHessians(8).map((hh, i) => {
    if (i % 2 === 0) return hh;
    const sp = spikedHessian(50 + i);
    return sp;
  });
  const one = quantizeNvfp4BlockLocalHessian(values.subarray(0, 64), hessians.slice(0, 4));
  assert.equal(one.bytes.length, 36);
  const dec64 = dequantizeBlock(one.bytes, 'NVFP4');
  assert.equal(dec64.length, 64);
  for (const v of dec64) assert.ok(Number.isFinite(v));

  const tensor = quantizeNvfp4TensorLocalHessian(values, hessians);
  assert.equal(tensor.bytes.length, 72);
  assert.equal(tensor.blocks.length, 8);
  assert.deepEqual(tensor.blocks.map((b) => b.microBlockIndex), [0, 1, 2, 3, 4, 5, 6, 7]);
  // Tensor path must agree with the single-block path on the first block.
  assert.deepEqual(tensor.bytes.subarray(0, 36), one.bytes);
  const dec128 = dequantizeBlock(tensor.bytes.subarray(0, 36), 'NVFP4');
  assert.equal(dec128.length, 64);
  for (const v of dec128) assert.ok(Number.isFinite(v));
});

// ---------- (d) validation ----------

test('(d) validation: wrong counts/lengths, non-finite, non-positive diagonal throw; asymmetric Hessian is symmetrized', () => {
  const values = gaussian(mulberry32(5), 64, 1);
  const ident = identityHessians(4);

  assert.throws(() => quantizeNvfp4BlockLocalHessian(values, ident.slice(0, 3)), RangeError);
  assert.throws(() => quantizeNvfp4BlockLocalHessian(values, [...ident, identityHessians(1)[0]]), RangeError);
  assert.throws(() => quantizeNvfp4BlockLocalHessian(values.subarray(0, 63) as Float32Array, ident), RangeError);

  const short = identityHessians(4);
  short[1] = new Float64Array(255);
  assert.throws(() => quantizeNvfp4BlockLocalHessian(values, short), /expected a 256-entry/);

  const nonFiniteH = identityHessians(4);
  nonFiniteH[2] = Float64Array.from(nonFiniteH[2]);
  nonFiniteH[2][17] = NaN;
  assert.throws(() => quantizeNvfp4BlockLocalHessian(values, nonFiniteH), /not finite/);

  const badValues = Float32Array.from(values);
  badValues[3] = Infinity;
  assert.throws(() => quantizeNvfp4BlockLocalHessian(badValues, ident), /not finite/);

  const zeroDiag = identityHessians(4);
  zeroDiag[0] = Float64Array.from(zeroDiag[0]);
  zeroDiag[0][0] = 0;
  assert.throws(() => quantizeNvfp4BlockLocalHessian(values, zeroDiag), /diagonal\[0\].*> 0/);

  const negDiag = identityHessians(4);
  negDiag[3] = Float64Array.from(negDiag[3]);
  negDiag[3][5 * 16 + 5] = -2;
  assert.throws(() => quantizeNvfp4BlockLocalHessian(values, negDiag), /diagonal\[5\].*> 0/);

  // Tensor: insufficient Hessians and non-multiple-of-64 lengths throw.
  const values128 = gaussian(mulberry32(6), 128, 1);
  assert.throws(() => quantizeNvfp4TensorLocalHessian(values128, identityHessians(7)), /at least 8/);
  assert.throws(() => quantizeNvfp4TensorLocalHessian(values128.subarray(0, 65) as Float32Array, identityHessians(8)), /positive multiple of 64/);
  assert.throws(() => quantizeNvfp4TensorLocalHessian(new Float32Array(0), []), RangeError);

  // Asymmetric input: symmetrized copy (H+H^T)/2 is scored, no throw, and
  // the reported weighted error matches H_sym applied to the decoded Δ.
  const asym = Float64Array.from(identityHessians(1)[0]);
  asym[0 * 16 + 1] = 0.6; // H[1,0] stays 0 -> H_sym[0,1] = 0.3
  const res = quantizeNvfp4BlockLocalHessian(values, [asym, ident[1], ident[2], ident[3]]);
  const hSym = Float64Array.from(asym);
  hSym[0 * 16 + 1] = 0.3;
  hSym[1 * 16 + 0] = 0.3;
  const decoded = dequantizeBlock(res.bytes, 'NVFP4');
  const expect0 = weightedError64(values, decoded, [hSym, ident[1], ident[2], ident[3]]);
  assert.ok(relClose(res.blocks.reduce((s, b) => s + b.weightedError, 0), expect0, 1e-9), 'asymmetric Hessian must be scored via its symmetrization');

  // fromByot: bad blockSize / missing tensor / missing entry -> null (no throw).
  const badSize: ByotTelemetry = {
    version: 1,
    kind: 'weightlab-byot',
    localHessianBlocks: { tensorName: 'blk.0', blockSize: 32, blocks: [] },
  };
  assert.equal(localHessianFromByot(badSize, 'blk.0'), null);
  const goodShape: ByotTelemetry = {
    version: 1,
    kind: 'weightlab-byot',
    localHessianBlocks: { tensorName: 'blk.0', blockSize: 16, blocks: [Array.from(identityHessians(1)[0])] },
  };
  assert.equal(localHessianFromByot(goodShape, 'other.tensor'), null);
  assert.equal(localHessianFromByot({ version: 1, kind: 'weightlab-byot' }, 'blk.0'), null);
});

// ---------- (e) BYOT adapter end-to-end ----------

test('(e) BYOT adapter: localHessianFromByot adapts blocks and feeds tensor quantization end-to-end', () => {
  const h1 = spikedHessian(9001);
  const h2 = spikedHessian(9002);
  const telemetry: ByotTelemetry = {
    version: 1,
    kind: 'weightlab-byot',
    source: 'phase4-localhessian-test',
    localHessianBlocks: {
      tensorName: 'blk.0.weight',
      blockSize: 16,
      blocks: [h1, h2, identityHessians(1)[0], h1].map((h) => Array.from(h)),
    },
  };

  const adapted = localHessianFromByot(telemetry, 'blk.0.weight');
  assert.ok(adapted !== null);
  assert.equal(adapted.length, 4);
  for (const a of adapted!) assert.ok(a instanceof Float64Array && a.length === 256);
  assert.deepEqual(Array.from(adapted![0]), Array.from(h1));

  // End-to-end: 128 values (2 blocks) using the 4 adapted Grams twice.
  const values = gaussian(mulberry32(31337), 128, 0.7);
  const eight = [...adapted!, ...adapted!];
  const res = quantizeNvfp4TensorLocalHessian(values, eight, { exhaustive: true });
  assert.equal(res.bytes.length, 72);
  assert.equal(res.blocks.length, 8);
  assert.equal(res.blocks[0].microBlockIndex, 0);
  assert.equal(res.blocks[7].microBlockIndex, 7);
  const firstBlock = quantizeNvfp4BlockLocalHessian(values.subarray(0, 64), adapted!, { exhaustive: true });
  assert.deepEqual(res.bytes.subarray(0, 36), firstBlock.bytes);
  const dec = dequantizeBlock(res.bytes.subarray(0, 36), 'NVFP4');
  assert.equal(dec.length, 64);
  for (const v of dec) assert.ok(Number.isFinite(v));

  // Corrupt BYOT block (matching tensor/size, wrong length) fails closed.
  const corrupt: ByotTelemetry = {
    version: 1,
    kind: 'weightlab-byot',
    localHessianBlocks: { tensorName: 'blk.0.weight', blockSize: 16, blocks: [Array.from({ length: 10 }, () => 1)] },
  };
  assert.throws(() => localHessianFromByot(corrupt, 'blk.0.weight'), /expected 256 entries/);
});
