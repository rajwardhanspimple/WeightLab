import assert from 'node:assert/strict';
import test from 'node:test';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  adaptOrSpliceExpertBytes,
  extractMoEArchitecture,
  transformExpertBinarySlice,
  transplantCrossArchExpert,
  type MoEExpertBinarySlice,
} from '../../../src/engines/moe/moeEngine';
import { decodeTensorBytesToFloat32, encodeFloat32ToTensorBytes } from '../../../src/core/formats/quantCodecs';
import { mulberry32 } from '../../../src/core/weightMath';

// Phase 4 Lane D integration plumbing: the `scaleSearch` tier threaded from
// moeEngine's edit path into Lane A's quantCodecs options
// (`{ scaleSearch?: 'fast' | 'exhaustive' }`, type `Fp4ScaleSearchOptions`).
// Landed Lane A signatures used here: transform goes through
// `encodeFloat32ToTensorBytesWithCertificates(values, dtype, options)`, while
// adapt/transplant keep their legacy `encodeFloat32ToTensorBytes(values,
// dtype, options)` calls (Lane A threaded the same options through both).
// Default/`fast` must be byte-identical to pre-Phase-4 behavior everywhere;
// `exhaustive` must never be worse (MSE) than `fast` on the same edit.

function normal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** Seeded heavy-tailed floats, block-aligned for NVFP4 (64/block). */
function makeValues(n: number, seed: number): Float32Array {
  const rng = mulberry32(seed >>> 0);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = normal(rng) * 0.2;
    if (i % 23 === 0) v *= 6;
    if (i % 41 === 0) v *= -3.5;
    out[i] = v;
  }
  return out;
}

function mseVs(a: Float32Array, b: Float32Array): number {
  assert.equal(a.length, b.length);
  let sse = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sse += d * d;
  }
  return a.length > 0 ? sse / a.length : 0;
}

/** Mirror transformExpertBinarySlice's float32 store semantics for `* factor`. */
function scaledCopyOf(decoded: Float32Array, factor: number): Float32Array {
  const out = new Float32Array(decoded.length);
  for (let i = 0; i < decoded.length; i++) out[i] = decoded[i] * factor;
  return out;
}

function assertBytesEqual(actual: Uint8Array, expected: Uint8Array, msg: string): void {
  assert.equal(actual.byteLength, expected.byteLength, `${msg}: byteLength`);
  for (let i = 0; i < expected.byteLength; i++) {
    assert.equal(actual[i], expected[i], `${msg}: byte ${i}`);
  }
}

function parseCertMse(summary: string): number {
  const m = /cert MSE ([0-9.eE+-]+)/.exec(summary);
  assert.ok(m, `expected a cert MSE in summary: ${summary}`);
  return Number.parseFloat(m[1]);
}

function assertAllFinite(values: Float32Array, msg: string): void {
  for (let i = 0; i < values.length; i++) {
    assert.ok(Number.isFinite(values[i]), `${msg}: non-finite at ${i}`);
  }
}

const SHAPE = [32, 64] as const; // 2048 elems = 32 NVFP4 blocks
const SCALE_FACTOR = 1.7;

function makeNvfp4Raw(): { rawBytes: Uint8Array; sliceShape: number[] } {
  const n = SHAPE[0] * SHAPE[1];
  const rawBytes = encodeFloat32ToTensorBytes(makeValues(n, 0x4d4f45), 'NVFP4');
  return { rawBytes, sliceShape: [...SHAPE] };
}

test('phase4-integration (a): transform scale exhaustive MSE <= fast MSE on NVFP4, summary tags exhaustive', () => {
  const { rawBytes, sliceShape } = makeNvfp4Raw();
  const beforeFloats = decodeTensorBytesToFloat32(rawBytes, 'NVFP4', sliceShape[0] * sliceShape[1]);
  const target = scaledCopyOf(beforeFloats, SCALE_FACTOR);

  const fast = transformExpertBinarySlice(rawBytes, 'NVFP4', sliceShape, { kind: 'scale', factor: SCALE_FACTOR }, { scaleSearch: 'fast' });
  const exhaustive = transformExpertBinarySlice(rawBytes, 'NVFP4', sliceShape, { kind: 'scale', factor: SCALE_FACTOR }, { scaleSearch: 'exhaustive' });

  assert.equal(fast.nextBytes.byteLength, rawBytes.byteLength);
  assert.equal(exhaustive.nextBytes.byteLength, rawBytes.byteLength);
  assert.equal(fast.hasNonFinite, false);
  assert.equal(exhaustive.hasNonFinite, false);

  const fastMse = mseVs(decodeTensorBytesToFloat32(fast.nextBytes, 'NVFP4', target.length), target);
  const exhaustiveMse = mseVs(decodeTensorBytesToFloat32(exhaustive.nextBytes, 'NVFP4', target.length), target);
  assert.ok(
    exhaustiveMse <= fastMse + 1e-12 * (1 + fastMse),
    `exhaustive MSE ${exhaustiveMse} should be <= fast MSE ${fastMse}`,
  );

  // The cert line in the summary describes the bytes actually written.
  const fastCert = parseCertMse(fast.summary);
  const exhaustiveCert = parseCertMse(exhaustive.summary);
  assert.ok(
    exhaustiveCert <= fastCert + 1e-15 * (1 + fastCert),
    `summary cert MSE exhaustive ${exhaustiveCert} should be <= fast ${fastCert} ("${exhaustive.summary}" vs "${fast.summary}")`,
  );
  assert.ok(exhaustive.summary.includes('(exhaustive)'), `exhaustive summary should tag tier: ${exhaustive.summary}`);
  assert.ok(!fast.summary.includes('(exhaustive)'), `fast summary should not tag exhaustive: ${fast.summary}`);

  // Forwarding guard: a scale edit of decoded (lattice) values often has the
  // same fast/exhaustive winner, so also edit off-lattice with seeded noise
  // (same seed => identical edited floats) and require the exhaustive tier to
  // actually reach the encoder — bytes must differ somewhere and its cert
  // MSE must not be worse.
  const noiseOp = { kind: 'gaussian_noise', sigma: 0.15, seed: 42 } as const;
  const noiseFast = transformExpertBinarySlice(rawBytes, 'NVFP4', sliceShape, noiseOp, { scaleSearch: 'fast' });
  const noiseExhaustive = transformExpertBinarySlice(rawBytes, 'NVFP4', sliceShape, noiseOp, { scaleSearch: 'exhaustive' });
  let differingBytes = 0;
  for (let i = 0; i < noiseFast.nextBytes.length; i++) {
    if (noiseFast.nextBytes[i] !== noiseExhaustive.nextBytes[i]) differingBytes++;
  }
  assert.ok(differingBytes > 0, 'exhaustive tier must reach the encoder (noise edit bytes should differ from fast)');
  assert.ok(
    parseCertMse(noiseExhaustive.summary) <= parseCertMse(noiseFast.summary) + 1e-15,
    `noise cert MSE exhaustive "${noiseExhaustive.summary}" should be <= fast "${noiseFast.summary}"`,
  );
});

test('phase4-integration (b): transform default (no options) is byte-identical to legacy encode of scaled floats', () => {
  const { rawBytes, sliceShape } = makeNvfp4Raw();
  const beforeFloats = decodeTensorBytesToFloat32(rawBytes, 'NVFP4', sliceShape[0] * sliceShape[1]);
  const target = scaledCopyOf(beforeFloats, SCALE_FACTOR);

  const byDefault = transformExpertBinarySlice(rawBytes, 'NVFP4', sliceShape, { kind: 'scale', factor: SCALE_FACTOR });
  const explicitFast = transformExpertBinarySlice(rawBytes, 'NVFP4', sliceShape, { kind: 'scale', factor: SCALE_FACTOR }, { scaleSearch: 'fast' });
  const legacyDirect = encodeFloat32ToTensorBytes(target, 'NVFP4');

  assertBytesEqual(byDefault.nextBytes, legacyDirect, 'default transform vs direct legacy encode');
  assertBytesEqual(byDefault.nextBytes, explicitFast.nextBytes, 'default transform vs explicit fast');
  assert.equal(byDefault.summary, explicitFast.summary);
  assert.ok(!byDefault.summary.includes('(exhaustive)'), `default summary must not tag exhaustive: ${byDefault.summary}`);
});

test('phase4-integration (c): adaptOrSplice exhaustive on mismatched dtype/shape -> finite bytes, exact length, fast parity', () => {
  const srcValues = makeValues(8 * 16, 0xada97);
  const srcSlice: MoEExpertBinarySlice = {
    projection: 'gate',
    sourceTensorName: 'phase4_test_gate',
    dtype: 'NVFP4',
    shape: [8, 16],
    rawBytes: encodeFloat32ToTensorBytes(srcValues, 'NVFP4'),
    sha256: '0'.repeat(64),
  };
  // MXFP4 target [6,10] = 60 elems -> ceil(60/32)=2 blocks * 17B = 34B.
  const targetShape = [6, 10];
  const expectedLen = 34;

  const exhaustive = adaptOrSpliceExpertBytes(srcSlice, 'MXFP4', targetShape, undefined, 1.0, { scaleSearch: 'exhaustive' });
  const byDefault = adaptOrSpliceExpertBytes(srcSlice, 'MXFP4', targetShape, undefined, 1.0);
  const explicitFast = adaptOrSpliceExpertBytes(srcSlice, 'MXFP4', targetShape, undefined, 1.0, { scaleSearch: 'fast' });

  assert.equal(exhaustive.mode, 'adapted_requant');
  assert.equal(exhaustive.nextBytes.byteLength, expectedLen);
  const decoded = decodeTensorBytesToFloat32(exhaustive.nextBytes, 'MXFP4', 60);
  assert.equal(decoded.length, 60);
  assertAllFinite(decoded, 'adapt exhaustive MXFP4 decode');

  assertBytesEqual(byDefault.nextBytes, explicitFast.nextBytes, 'adapt default vs explicit fast');

  // Fast/default bytes must equal a direct legacy encode of the crop/zero-pad
  // output (pins default-tier parity on the re-encode path).
  const srcFloats = decodeTensorBytesToFloat32(srcSlice.rawBytes, 'NVFP4', 8 * 16);
  const expectedOut = new Float32Array(60);
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 10; c++) {
      expectedOut[r * 10 + c] = srcFloats[r * 16 + c];
    }
  }
  assertBytesEqual(byDefault.nextBytes, encodeFloat32ToTensorBytes(expectedOut, 'MXFP4'), 'adapt fast vs legacy encode of crop/pad output');
});

test('phase4-integration (d): transplant inkling->qwen with scaleSearch exhaustive completes, exact lengths, finite decode', async () => {
  const inkling = await loadDemoModel('inkling_26b_nvfp4');
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const qwenArch = extractMoEArchitecture(qwen)!;

  const res = await transplantCrossArchExpert({
    donorModel: inkling,
    donorLayerIndex: 2,
    donorSlotIndex: 5,
    targetLayer: qwenArch.layers[0],
    targetExpertIndex: 12,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.7,
    scaleSearch: 'exhaustive',
  });

  assert.ok(res.nextProjectionBytes.gate && res.nextProjectionBytes.up && res.nextProjectionBytes.down);
  assert.equal(res.nextProjectionBytes.gate.byteLength, 1_032_192);
  assert.equal(res.nextProjectionBytes.up.byteLength, 1_032_192);
  assert.equal(res.nextProjectionBytes.down.byteLength, 1_032_192);
  assert.equal(res.totalBytes, 1_032_192 * 3);
  assert.ok(res.affectedCount > 0);
  assert.ok(res.combinedSha256.length === 64);

  // Subsample finite checks per projection, mirroring moeEngine.test.ts.
  for (const proj of ['gate', 'up', 'down'] as const) {
    const decoded = decodeTensorBytesToFloat32(res.nextProjectionBytes[proj]!.subarray(0, 4096), 'NVFP4', 2048);
    assertAllFinite(decoded, `transplant exhaustive ${proj} subsample`);
  }

  // Default transplant (no tier) on the same inputs yields same byte lengths.
  const byDefault = await transplantCrossArchExpert({
    donorModel: inkling,
    donorLayerIndex: 2,
    donorSlotIndex: 5,
    targetLayer: qwenArch.layers[0],
    targetExpertIndex: 12,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.7,
  });
  assert.equal(byDefault.nextProjectionBytes.gate!.byteLength, 1_032_192);
  assert.equal(byDefault.nextProjectionBytes.up!.byteLength, 1_032_192);
  assert.equal(byDefault.nextProjectionBytes.down!.byteLength, 1_032_192);
  assert.equal(byDefault.totalBytes, 1_032_192 * 3);
});
