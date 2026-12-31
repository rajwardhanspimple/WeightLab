import test from 'node:test';
import assert from 'node:assert/strict';
import { quantizeBlock, dequantizeBlock } from '../../../src/core/formats/quantCodecs';
import { applyBulkOp, mulberry32 } from '../../../src/core/weightMath';

// ---------- helpers ----------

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
    const d = a[i] - b[i];
    sse += d * d;
  }
  return sse / a.length;
}

const E2M1_LEVELS = [0, 0.5, 1, 1.5, 2, 3, 4, 6];

function ue4m3Decode(code: number): number {
  const e = (code >> 3) & 15;
  const m = code & 7;
  return e === 0 ? (m / 8) * Math.pow(2, -6) : (1 + m / 8) * Math.pow(2, e - 7);
}

function nearestUe4m3Code(val: number): number {
  let best = 0;
  let bestErr = Infinity;
  for (let c = 0; c <= 127; c++) {
    const err = Math.abs(ue4m3Decode(c) - Math.abs(val));
    if (err < bestErr) {
      bestErr = err;
      best = c;
    }
  }
  return best;
}

function nearestE2M1Decoded(v: number, scale: number): number {
  if (!(scale > 0)) return 0;
  const a = Math.abs(v) / scale;
  let bestLevel = 0;
  let bestErr = Infinity;
  for (const level of E2M1_LEVELS) {
    const err = Math.abs(level - a);
    if (err < bestErr) {
      bestErr = err;
      bestLevel = level;
    }
  }
  return (v < 0 ? -bestLevel : bestLevel) * scale;
}

// Independent amax/6 baseline for NVFP4: per 16-value sub-block, scale is the
// nearest UE4M3 code to amax/6, values rounded to nearest E2M1 level.
function baselineNVFP4(values: Float32Array): Float32Array {
  const out = new Float32Array(64);
  for (let sb = 0; sb < 4; sb++) {
    let amax = 0;
    for (let i = 0; i < 16; i++) amax = Math.max(amax, Math.abs(values[sb * 16 + i]));
    const scale = ue4m3Decode(nearestUe4m3Code(amax / 6));
    for (let i = 0; i < 16; i++) {
      out[sb * 16 + i] = nearestE2M1Decoded(values[sb * 16 + i], scale);
    }
  }
  return out;
}

// Independent amax/6 baseline for MXFP4: E8M0 scale byte ceil(log2(amax/6))+127.
function baselineMXFP4(values: Float32Array): Float32Array {
  const out = new Float32Array(32);
  let amax = 0;
  for (let i = 0; i < 32; i++) amax = Math.max(amax, Math.abs(values[i]));
  let byte = amax === 0 ? 0 : Math.ceil(Math.log2(amax / 6)) + 127;
  byte = Math.max(0, Math.min(254, byte));
  const scale = Math.pow(2, byte - 127);
  for (let i = 0; i < 32; i++) out[i] = nearestE2M1Decoded(values[i], scale);
  return out;
}

function compareSets(
  label: string,
  dtype: string,
  blocks: Float32Array[],
  baseline: (v: Float32Array) => Float32Array,
): { newMse: number; baseMse: number; improvementPct: number } {
  let newSse = 0;
  let baseSse = 0;
  let total = 0;
  let violations = 0;
  let worstExcess = -Infinity;
  let worstBlock = -1;

  for (let b = 0; b < blocks.length; b++) {
    const orig = blocks[b];
    const decoded = dequantizeBlock(quantizeBlock(orig, dtype), dtype);
    const base = baseline(orig);
    const blockNew = mse(orig, decoded);
    const blockBase = mse(orig, base);
    newSse += blockNew * orig.length;
    baseSse += blockBase * orig.length;
    total += orig.length;
    const excess = blockNew - blockBase;
    if (excess > worstExcess) {
      worstExcess = excess;
      worstBlock = b;
    }
    if (blockNew > blockBase + 1e-12) violations++;
  }

  const newMse = newSse / total;
  const baseMse = baseSse / total;
  const improvementPct = baseMse > 0 ? (100 * (baseMse - newMse)) / baseMse : 0;
  console.log(
    `${label} ${dtype}: blocks=${blocks.length} newMSE=${newMse.toExponential(6)} ` +
      `baselineMSE=${baseMse.toExponential(6)} improvement=${improvementPct.toFixed(2)}% ` +
      `perBlockViolations=${violations} worstExcess=${worstExcess.toExponential(3)} (block ${worstBlock})`,
  );

  assert.ok(
    newMse <= baseMse + 1e-12,
    `${label} ${dtype}: aggregate new MSE ${newMse} > baseline ${baseMse}`,
  );
  assert.equal(
    violations,
    0,
    `${label} ${dtype}: ${violations}/${blocks.length} blocks worse than amax/6 baseline ` +
      `(worst excess ${worstExcess} at block ${worstBlock}); scale search includes the baseline candidate so no block may regress`,
  );
  return { newMse, baseMse, improvementPct };
}

// ---------- 1. NVFP4 scale search vs amax/6 baseline ----------

test('NVFP4 MSE scale search is never worse than amax/6 baseline (Gaussian + heavy-tailed)', () => {
  const rngG = mulberry32(0x1a2b3c4d);
  const gaussian: Float32Array[] = [];
  for (let b = 0; b < 200; b++) gaussian.push(gaussianBlock(rngG, 64));

  const rngH = mulberry32(0x5e6f7788);
  const heavy: Float32Array[] = [];
  for (let b = 0; b < 200; b++) heavy.push(heavyTailedBlock(rngH, 64));

  compareSets('NVFP4 gaussian', 'NVFP4', gaussian, baselineNVFP4);
  const heavyResult = compareSets('NVFP4 heavy-tailed', 'NVFP4', heavy, baselineNVFP4);
  assert.ok(
    heavyResult.newMse < heavyResult.baseMse,
    `NVFP4 heavy-tailed: new MSE ${heavyResult.newMse} must be strictly less than baseline ${heavyResult.baseMse}`,
  );
});

// ---------- 2. MXFP4 scale search vs amax/6 baseline ----------

test('MXFP4 MSE scale search is never worse than amax/6 baseline (Gaussian + heavy-tailed)', () => {
  const rngG = mulberry32(0x2b3c4d5e);
  const gaussian: Float32Array[] = [];
  for (let b = 0; b < 200; b++) gaussian.push(gaussianBlock(rngG, 32));

  const rngH = mulberry32(0x6f778899);
  const heavy: Float32Array[] = [];
  for (let b = 0; b < 200; b++) heavy.push(heavyTailedBlock(rngH, 32));

  compareSets('MXFP4 gaussian', 'MXFP4', gaussian, baselineMXFP4);
  const heavyResult = compareSets('MXFP4 heavy-tailed', 'MXFP4', heavy, baselineMXFP4);
  assert.ok(
    heavyResult.newMse < heavyResult.baseMse,
    `MXFP4 heavy-tailed: new MSE ${heavyResult.newMse} must be strictly less than baseline ${heavyResult.baseMse}`,
  );
});

// ---------- 3. Zero block ----------

test('zero block quantizes to zero scale byte and dequantizes to all zeros', () => {
  const nvBytes = quantizeBlock(new Float32Array(64), 'NVFP4');
  assert.equal(nvBytes.byteLength, 36);
  for (let sb = 0; sb < 4; sb++) {
    assert.equal(nvBytes[sb], 0, `NVFP4 zero-block scale byte ${sb} must be 0, got ${nvBytes[sb]}`);
  }
  const nvDec = dequantizeBlock(nvBytes, 'NVFP4');
  assert.equal(nvDec.length, 64);
  for (let i = 0; i < 64; i++) assert.equal(nvDec[i], 0, `NVFP4 zero-block decoded[${i}] must be 0`);

  const mxBytes = quantizeBlock(new Float32Array(32), 'MXFP4');
  assert.equal(mxBytes.byteLength, 17);
  assert.equal(mxBytes[0], 0, `MXFP4 zero-block scale byte must be 0, got ${mxBytes[0]}`);
  const mxDec = dequantizeBlock(mxBytes, 'MXFP4');
  assert.equal(mxDec.length, 32);
  for (let i = 0; i < 32; i++) assert.equal(mxDec[i], 0, `MXFP4 zero-block decoded[${i}] must be 0`);
});

// ---------- 4. Single outlier block ----------

test('single-outlier block keeps the outlier (not clipped to ~0) with finite MSE', () => {
  const nv = new Float32Array(64).fill(0.6);
  nv[0] = 6.0;
  const nvDec = dequantizeBlock(quantizeBlock(nv, 'NVFP4'), 'NVFP4');
  assert.ok(Number.isFinite(mse(nv, nvDec)), 'NVFP4 outlier-block MSE must be finite');
  assert.ok(
    Math.abs(nvDec[0]) >= 3.0,
    `NVFP4 decoded outlier ${nvDec[0]} must have abs >= 3.0 (was clipped?)`,
  );
  assert.ok(nvDec.every((v) => Number.isFinite(v)), 'NVFP4 outlier decoded values must all be finite');

  const mx = new Float32Array(32).fill(0.6);
  mx[0] = 6.0;
  const mxDec = dequantizeBlock(quantizeBlock(mx, 'MXFP4'), 'MXFP4');
  assert.ok(Number.isFinite(mse(mx, mxDec)), 'MXFP4 outlier-block MSE must be finite');
  assert.ok(
    Math.abs(mxDec[0]) >= 3.0,
    `MXFP4 decoded outlier ${mxDec[0]} must have abs >= 3.0 (was clipped?)`,
  );
  assert.ok(mxDec.every((v) => Number.isFinite(v)), 'MXFP4 outlier decoded values must all be finite');
});

// ---------- 5. prune_percent exactness ----------

test('applyBulkOp prune_percent prunes exactly 25% (smallest magnitudes, tie-safe)', () => {
  // [4,16] matrix, all originally nonzero. Half the entries (every even index)
  // tie at the smallest magnitude 0.125 (Float32-exact), so a magnitude-threshold
  // implementation would prune all 32 of them (50%); exact-percent must prune exactly 16.
  const values = new Float32Array(64);
  for (let i = 0; i < 64; i++) {
    const mag = i % 2 === 0 ? 0.125 : 0.5 + ((i >> 1) % 8) * 0.25;
    values[i] = (i % 2 === 0 ? (i % 4 === 0 ? 1 : -1) : i % 3 === 0 ? -1 : 1) * mag;
  }
  const original = new Float32Array(values);

  const res = applyBulkOp(
    values,
    [4, 16],
    { rowStart: 0, rowEnd: 3, colStart: 0, colEnd: 15, outerIndex: 0 },
    { kind: 'prune_percent', percent: 25 },
  );

  assert.deepEqual(values, original, 'applyBulkOp must not mutate its input');

  let zeroedAmongNonzero = 0;
  let zeroedAmongTiedSmallest = 0;
  let tiedSmallestCount = 0;
  let maxPrunedMag = -Infinity;
  let minSurvivorMag = Infinity;
  for (let i = 0; i < 64; i++) {
    assert.ok(Number.isFinite(res.nextValues[i]), `next[${i}] must be finite`);
    if (Math.abs(original[i]) === 0.125) tiedSmallestCount++;
    if (original[i] !== 0 && res.nextValues[i] === 0) {
      zeroedAmongNonzero++;
      maxPrunedMag = Math.max(maxPrunedMag, Math.abs(original[i]));
      if (Math.abs(original[i]) === 0.125) zeroedAmongTiedSmallest++;
    } else {
      assert.equal(res.nextValues[i], original[i], `survivor at ${i} must be unchanged`);
      if (original[i] !== 0) minSurvivorMag = Math.min(minSurvivorMag, Math.abs(original[i]));
    }
    if (Math.abs(original[i]) > 0.125) {
      assert.notEqual(res.nextValues[i], 0, `entry ${i} with magnitude ${Math.abs(original[i])} > 0.125 must survive`);
    }
  }

  assert.equal(tiedSmallestCount, 32, 'test construction: 32 entries tie at magnitude 0.125');
  assert.equal(
    zeroedAmongNonzero,
    16,
    `prune_percent 25 must zero exactly 25% of 64 originally-nonzero entries (16), got ${zeroedAmongNonzero}`,
  );
  assert.equal(
    zeroedAmongTiedSmallest,
    16,
    `exactly 16 of the 32 tied smallest-magnitude entries must be pruned, got ${zeroedAmongTiedSmallest}`,
  );
  assert.equal(res.affectedCount, 16, `affectedCount must be 16, got ${res.affectedCount}`);
  assert.ok(
    maxPrunedMag <= minSurvivorMag,
    `pruned magnitudes must be the smallest: max pruned ${maxPrunedMag} > min survivor ${minSurvivorMag}`,
  );
});

// ---------- 6. Round-trip length sanity ----------

test('quantize/dequantize round-trip byte and element lengths (NVFP4 36/64, MXFP4 17/32)', () => {
  const rng = mulberry32(0x00abcdef);
  for (let b = 0; b < 8; b++) {
    const v64 = gaussianBlock(rng, 64);
    const nvBytes = quantizeBlock(v64, 'NVFP4');
    assert.equal(nvBytes.byteLength, 36, `NVFP4 block ${b} byteLength must be 36`);
    const nvDec = dequantizeBlock(nvBytes, 'NVFP4');
    assert.equal(nvDec.length, 64, `NVFP4 block ${b} decoded length must be 64`);
    assert.ok(nvDec.every((v) => Number.isFinite(v)), `NVFP4 block ${b} decoded must be finite`);

    const v32 = gaussianBlock(rng, 32);
    const mxBytes = quantizeBlock(v32, 'MXFP4');
    assert.equal(mxBytes.byteLength, 17, `MXFP4 block ${b} byteLength must be 17`);
    const mxDec = dequantizeBlock(mxBytes, 'MXFP4');
    assert.equal(mxDec.length, 32, `MXFP4 block ${b} decoded length must be 32`);
    assert.ok(mxDec.every((v) => Number.isFinite(v)), `MXFP4 block ${b} decoded must be finite`);
  }
});
