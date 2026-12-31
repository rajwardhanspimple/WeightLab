import test from 'node:test';
import assert from 'node:assert/strict';
import {
  quantizeBlock,
  dequantizeBlock,
  quantizeBlockWithCertificate,
  encodeFloat32ToTensorBytes,
  encodeFloat32ToTensorBytesWithCertificates,
  decodeTensorBytesToFloat32,
  f16ToF32,
  type BlockQuantCertificate,
  type Fp4ScaleSearchOptions,
} from '../../../src/core/formats/quantCodecs';
import { transformExpertBinarySlice, adaptOrSpliceExpertBytes } from '../../../src/engines/moe/moeEngine';
import { mulberry32 } from '../../../src/core/weightMath';

// ---------- helpers ----------

function normal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function gaussianBlock(rng: () => number, n: number, scale = 1): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = normal(rng) * scale;
  return out;
}

function sseBetween(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let sse = 0;
  for (let i = 0; i < a.length; i++) {
    const d = (a[i] ?? 0) - (b[i] ?? 0);
    sse += d * d;
  }
  return sse;
}

function assertRelClose(actual: number, expected: number, relTol: number, msg: string): void {
  const tol = relTol * Math.max(1, Math.abs(expected));
  assert.ok(Math.abs(actual - expected) <= tol, `${msg}: actual=${actual} expected=${expected} tol=${tol}`);
}

function assertDecomposition(cert: BlockQuantCertificate, context: string): void {
  const totalSse = cert.mse * cert.blockElements;
  const sum = cert.roundEnergy + cert.clipEnergy + cert.scaleEnergy;
  assertRelClose(sum, totalSse, 1e-6, `${context}: round+clip+scale != SSE`);
  assert.ok(cert.roundEnergy >= 0, `${context}: roundEnergy ${cert.roundEnergy} < 0`);
  assert.ok(cert.clipEnergy >= 0, `${context}: clipEnergy ${cert.clipEnergy} < 0`);
  assert.ok(cert.scaleEnergy >= 0, `${context}: scaleEnergy ${cert.scaleEnergy} < 0`);
  assert.ok(
    cert.clipEnergy <= totalSse + 1e-9 * Math.max(1, totalSse),
    `${context}: clipEnergy ${cert.clipEnergy} > total SSE ${totalSse}`,
  );
}

const BLOCKS: Array<{ dtype: string; elements: number }> = [
  { dtype: 'NVFP4', elements: 64 },
  { dtype: 'MXFP4', elements: 32 },
  { dtype: 'Q4_K', elements: 256 },
  { dtype: 'Q8_0', elements: 32 },
];

// Independent amax/6 baselines (same constructions as phase0-quant.test.ts).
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

// ---------- (a) byte parity: quantizeBlockWithCertificate vs quantizeBlock ----------

test('(a) quantizeBlockWithCertificate bytes are byte-identical to quantizeBlock (NVFP4/MXFP4/Q4_K/Q8_0)', () => {
  for (const { dtype, elements } of BLOCKS) {
    const rng = mulberry32(0xc0ffee + elements * 131 + dtype.length);
    for (let b = 0; b < 25; b++) {
      const values = gaussianBlock(rng, elements, b % 3 === 0 ? 0.01 : b % 3 === 1 ? 1 : 7);
      const { bytes, certificate } = quantizeBlockWithCertificate(values, dtype);
      assert.deepEqual(bytes, quantizeBlock(values, dtype), `${dtype} block ${b}: certificate bytes differ from legacy`);
      assert.equal(certificate.dtype, dtype);
      assert.equal(certificate.blockIndex, 0);
      assert.equal(certificate.blockElements, elements);
    }
  }
});

test('(a) encodeFloat32ToTensorBytesWithCertificates bytes are byte-identical to legacy encoder, incl. partial final block', () => {
  const cases: Array<{ dtype: string; elements: number; length: number }> = [
    { dtype: 'NVFP4', elements: 64, length: 64 * 3 + 13 },
    { dtype: 'MXFP4', elements: 32, length: 32 * 2 + 7 },
    { dtype: 'Q4_K', elements: 256, length: 256 + 100 },
    { dtype: 'Q8_0', elements: 32, length: 32 * 4 + 5 },
    { dtype: 'NVFP4', elements: 64, length: 64 },
    { dtype: 'MXFP4', elements: 32, length: 1 },
  ];
  for (const { dtype, elements, length } of cases) {
    const rng = mulberry32(0xbeef00 + length);
    const values = gaussianBlock(rng, length);
    const { bytes, certificates } = encodeFloat32ToTensorBytesWithCertificates(values, dtype);
    assert.deepEqual(
      bytes,
      encodeFloat32ToTensorBytes(values, dtype),
      `${dtype} len=${length}: encoded bytes differ from legacy`,
    );
    const nBlocks = Math.ceil(length / elements);
    assert.equal(certificates.length, nBlocks, `${dtype} len=${length}: certificate count`);
    certificates.forEach((cert, b) => {
      assert.equal(cert.blockIndex, b);
      assert.equal(cert.blockElements, elements);
      assert.equal(cert.dtype, dtype);
    });

    // Final (possibly partial) block certificate must describe the zero-padded chunk.
    const padded = new Float32Array(elements);
    padded.set(values.subarray((nBlocks - 1) * elements));
    const bytesPerBlock = bytes.length / nBlocks;
    const decodedLast = dequantizeBlock(bytes.subarray((nBlocks - 1) * bytesPerBlock), dtype);
    const expectedMse = sseBetween(padded, decodedLast) / elements;
    assertRelClose(
      certificates[nBlocks - 1].mse,
      expectedMse,
      1e-9,
      `${dtype} len=${length}: final-block certificate mse vs padded-chunk round-trip`,
    );
  }
});

test('(a) scalar dtypes: legacy bytes with no certificates', () => {
  for (const dtype of ['F32', 'F16', 'BF16', 'F8_E4M3', 'I8']) {
    const values = new Float32Array([0.5, -1.25, 3, 0]);
    const { bytes, certificates } = encodeFloat32ToTensorBytesWithCertificates(values, dtype);
    assert.deepEqual(bytes, encodeFloat32ToTensorBytes(values, dtype), `${dtype}: scalar bytes differ`);
    assert.equal(certificates.length, 0, `${dtype}: scalar dtype must yield certificates=[]`);
  }
});

// ---------- (b) cert mse == independent round-trip MSE ----------

test('(b) certificate mse/maxAbsError match independently computed round-trip error', () => {
  for (const { dtype, elements } of BLOCKS) {
    const rng = mulberry32(0xabcdef + elements);
    for (let b = 0; b < 20; b++) {
      const values = gaussianBlock(rng, elements, b % 2 === 0 ? 1 : 0.05);
      const { bytes, certificate } = quantizeBlockWithCertificate(values, dtype);
      const deq = dequantizeBlock(bytes, dtype);
      assert.equal(deq.length, elements);
      const sse = sseBetween(values, deq);
      assertRelClose(certificate.mse, sse / elements, 1e-9, `${dtype} block ${b}: cert mse`);
      let maxAbs = 0;
      for (let i = 0; i < elements; i++) maxAbs = Math.max(maxAbs, Math.abs(values[i] - deq[i]));
      assertRelClose(certificate.maxAbsError, maxAbs, 1e-9, `${dtype} block ${b}: cert maxAbsError`);
    }
  }
});

// ---------- (c) error decomposition ----------

test('(c) roundEnergy + clipEnergy + scaleEnergy == total SSE (1e-6 rel)', () => {
  for (const { dtype, elements } of BLOCKS) {
    const rng = mulberry32(0x1234 + elements * 7);
    for (let b = 0; b < 25; b++) {
      const values = gaussianBlock(rng, elements, b % 3 === 0 ? 0.02 : b % 3 === 1 ? 1 : 5);
      if (b === 4) values[0] = values[0] * 30; // injected outlier
      const { certificate } = quantizeBlockWithCertificate(values, dtype);
      assertDecomposition(certificate, `${dtype} block ${b}`);
    }
    // Zero block decomposition must be exactly zero everywhere.
    assertDecomposition(quantizeBlockWithCertificate(new Float32Array(elements), dtype).certificate, `${dtype} zero block`);
  }
});

// ---------- (d) outlier clipping ----------

test('(d) outlier blocks saturated at the extremal FP4 level report clipCount >= 1 and clipEnergy > 0', () => {
  // NVFP4 first micro-block: fifteen 0.1s plus a 0.45 outlier. The MSE search
  // settles on scale 0.0703125 (6*s = 0.421875 < 0.45), so the outlier is
  // saturated at the +6 E2M1 level.
  const nv = new Float32Array(64).fill(0.1);
  nv[0] = 0.45;
  const nvResult = quantizeBlockWithCertificate(nv, 'NVFP4');
  const nvCert = nvResult.certificate;
  assert.ok(nvCert.clipCount >= 1, `NVFP4 outlier clipCount=${nvCert.clipCount} must be >= 1`);
  assert.ok(nvCert.clipEnergy > 0, `NVFP4 outlier clipEnergy=${nvCert.clipEnergy} must be > 0`);
  assert.equal(nvCert.scaleCode, nvResult.bytes[0]);
  assertRelClose(nvCert.scaleValue, ue4m3Decode(nvResult.bytes[0]), 1e-12, 'NVFP4 cert scaleValue vs first scale byte');
  const nvDec = dequantizeBlock(nvResult.bytes, 'NVFP4');
  assertRelClose(Math.abs(nvDec[0]), 6 * nvCert.scaleValue, 1e-6, 'NVFP4 outlier must decode at the extremal 6*s level');
  assert.ok(nv[0] > Math.abs(nvDec[0]), 'NVFP4 outlier original must exceed the decoded extremal value');

  // MXFP4: thirty-one 0.1s plus a 0.4 outlier; search picks E8M0 scale
  // 0.0625 (6*s = 0.375 < 0.4), saturating the outlier at +6.
  const mx = new Float32Array(32).fill(0.1);
  mx[0] = 0.4;
  const mxResult = quantizeBlockWithCertificate(mx, 'MXFP4');
  const mxCert = mxResult.certificate;
  assert.ok(mxCert.clipCount >= 1, `MXFP4 outlier clipCount=${mxCert.clipCount} must be >= 1`);
  assert.ok(mxCert.clipEnergy > 0, `MXFP4 outlier clipEnergy=${mxCert.clipEnergy} must be > 0`);
  assert.equal(mxCert.scaleCode, mxResult.bytes[0]);
  assertRelClose(mxCert.scaleValue, Math.pow(2, mxResult.bytes[0] - 127), 1e-12, 'MXFP4 cert scaleValue vs E8M0 byte');
  const mxDec = dequantizeBlock(mxResult.bytes, 'MXFP4');
  assertRelClose(Math.abs(mxDec[0]), 6 * mxCert.scaleValue, 1e-6, 'MXFP4 outlier must decode at the extremal 6*s level');
  assertDecomposition(nvCert, 'NVFP4 outlier cert');
  assertDecomposition(mxCert, 'MXFP4 outlier cert');
});

// ---------- (e) FP4 cert mse <= amax/6 baseline mse ----------

test('(e) FP4 certificate mse is never worse than the independent amax/6 baseline', () => {
  const rngNv = mulberry32(0x5e6f7788);
  for (let b = 0; b < 60; b++) {
    const values = gaussianBlock(rngNv, 64, b % 2 === 0 ? 1 : 0.1);
    if (b % 5 === 0) values[1] = values[1] * 12; // heavy-tail kick
    const { certificate } = quantizeBlockWithCertificate(values, 'NVFP4');
    const baselineMse = sseBetween(values, baselineNVFP4(values)) / 64;
    assert.ok(
      certificate.mse <= baselineMse + 1e-12 * Math.max(1, baselineMse),
      `NVFP4 block ${b}: cert mse ${certificate.mse} > amax/6 baseline ${baselineMse}`,
    );
  }
  const rngMx = mulberry32(0x6f778899);
  for (let b = 0; b < 60; b++) {
    const values = gaussianBlock(rngMx, 32, b % 2 === 0 ? 1 : 0.1);
    if (b % 5 === 0) values[1] = values[1] * 12;
    const { certificate } = quantizeBlockWithCertificate(values, 'MXFP4');
    const baselineMse = sseBetween(values, baselineMXFP4(values)) / 32;
    assert.ok(
      certificate.mse <= baselineMse + 1e-12 * Math.max(1, baselineMse),
      `MXFP4 block ${b}: cert mse ${certificate.mse} > amax/6 baseline ${baselineMse}`,
    );
  }
});

// ---------- (f) zero block ----------

test('(f) zero blocks produce mse == 0 certificates', () => {
  for (const { dtype, elements } of BLOCKS) {
    const { bytes, certificate } = quantizeBlockWithCertificate(new Float32Array(elements), dtype);
    assert.deepEqual(bytes, quantizeBlock(new Float32Array(elements), dtype), `${dtype} zero bytes`);
    assert.equal(certificate.mse, 0, `${dtype} zero mse`);
    assert.equal(certificate.maxAbsError, 0, `${dtype} zero maxAbsError`);
    assert.equal(certificate.clipCount, 0, `${dtype} zero clipCount`);
    assert.equal(certificate.roundEnergy, 0, `${dtype} zero roundEnergy`);
    assert.equal(certificate.clipEnergy, 0, `${dtype} zero clipEnergy`);
    assert.equal(certificate.scaleEnergy, 0, `${dtype} zero scaleEnergy`);
    assert.equal(certificate.blockElements, elements);
  }
});

// ---------- scale fields ----------

test('scale fields: FP4 scaleCode/scaleValue decode from the encoded bytes; Q8_0 scaleValue is the block d', () => {
  const rng = mulberry32(0x5ca1e);
  const mxValues = gaussianBlock(rng, 32);
  const mx = quantizeBlockWithCertificate(mxValues, 'MXFP4');
  assert.equal(mx.certificate.scaleCode, mx.bytes[0]);
  assertRelClose(mx.certificate.scaleValue, Math.pow(2, mx.bytes[0] - 127), 1e-12, 'MXFP4 scaleValue');

  const nvValues = gaussianBlock(rng, 64);
  const nv = quantizeBlockWithCertificate(nvValues, 'NVFP4');
  assert.equal(nv.certificate.scaleCode, nv.bytes[0]);
  assertRelClose(nv.certificate.scaleValue, ue4m3Decode(nv.bytes[0]), 1e-12, 'NVFP4 scaleValue (first micro-block)');

  const q8Values = gaussianBlock(rng, 32);
  const q8 = quantizeBlockWithCertificate(q8Values, 'Q8_0');
  const dv = new DataView(q8.bytes.buffer, q8.bytes.byteOffset, q8.bytes.byteLength);
  assert.equal(q8.certificate.scaleValue, f16ToF32(dv.getUint16(0, true)), 'Q8_0 scaleValue must be the f16 block d');
  assert.equal(q8.certificate.scaleCode, undefined, 'Q8_0 must not report an FP4 scaleCode');
  assert.equal(q8.certificate.scaleEnergy, 0, 'non-FP4 scaleEnergy must be 0');
});

// ---------- single-pass includeDecoded parity ----------

test('single-pass includeDecoded: exact byte, certificate, and decoded float parity across full, partial, empty, and exhaustive blocks', () => {
  const cases: Array<{ dtype: string; length: number; options?: Fp4ScaleSearchOptions }> = [
    { dtype: 'NVFP4', length: 0 },
    { dtype: 'NVFP4', length: 64 },
    { dtype: 'NVFP4', length: 64 * 3 + 13 },
    { dtype: 'NVFP4', length: 64 * 2 + 5, options: { scaleSearch: 'exhaustive' } },
    { dtype: 'MXFP4', length: 0 },
    { dtype: 'MXFP4', length: 32 },
    { dtype: 'MXFP4', length: 32 * 4 + 7 },
    { dtype: 'MXFP4', length: 32 * 2 + 1, options: { scaleSearch: 'exhaustive' } },
    { dtype: 'Q4_K', length: 256 },
    { dtype: 'Q4_K', length: 256 + 100 },
    { dtype: 'Q8_0', length: 32 * 3 + 5 },
    { dtype: 'Q4_0', length: 32 * 2 + 11 },
  ];

  for (const { dtype, length, options } of cases) {
    const rng = mulberry32(0x771122 + length * 17 + dtype.length);
    const values = gaussianBlock(rng, length, 1.5);
    if (length > 0) values[0] = values[0] * 25; // outlier to exercise clipping path

    const rawBytes = encodeFloat32ToTensorBytes(values, dtype, options);
    const withoutDecoded = encodeFloat32ToTensorBytesWithCertificates(values, dtype, options);
    const withDecoded = encodeFloat32ToTensorBytesWithCertificates(values, dtype, {
      ...options,
      includeDecoded: true,
    });

    assert.equal(withoutDecoded.decoded, undefined, `${dtype} len=${length}: omitted includeDecoded must not attach decoded`);
    assert.deepEqual(withoutDecoded.bytes, rawBytes, `${dtype} len=${length}: cert bytes must match raw bytes`);
    assert.deepEqual(withDecoded.bytes, rawBytes, `${dtype} len=${length}: includeDecoded bytes must match raw bytes`);
    assert.deepEqual(
      withDecoded.certificates,
      withoutDecoded.certificates,
      `${dtype} len=${length}: certificates must be identical regardless of includeDecoded`,
    );

    assert.ok(withDecoded.decoded instanceof Float32Array, `${dtype} len=${length}: decoded must be a Float32Array`);
    assert.equal(withDecoded.decoded.length, length, `${dtype} len=${length}: decoded length must equal values.length`);

    const referenceDecoded = decodeTensorBytesToFloat32(withDecoded.bytes, dtype, length);
    assert.equal(referenceDecoded.length, length);
    for (let i = 0; i < length; i++) {
      assert.ok(
        Object.is(withDecoded.decoded[i], referenceDecoded[i]),
        `${dtype} len=${length} idx=${i}: decoded=${withDecoded.decoded[i]} != reference=${referenceDecoded[i]}`,
      );
    }
  }
});

test('single-pass includeDecoded: scalar dtypes omit decoded and preserve legacy bytes', () => {
  for (const dtype of ['F32', 'F16', 'BF16', 'F8_E4M3', 'I8']) {
    const values = new Float32Array([0.5, -1.25, 3, 0]);
    const res = encodeFloat32ToTensorBytesWithCertificates(values, dtype, { includeDecoded: true });
    assert.deepEqual(res.bytes, encodeFloat32ToTensorBytes(values, dtype), `${dtype}: scalar bytes differ`);
    assert.equal(res.certificates.length, 0, `${dtype}: scalar certificates must be empty`);
    assert.equal(res.decoded, undefined, `${dtype}: scalar dtype must omit decoded`);
  }
});

test('MoE transformExpertBinarySlice and adaptOrSpliceExpertBytes preserve exact decoded float and certificate parity', () => {
  for (const dtype of ['NVFP4', 'MXFP4', 'F16']) {
    const shape = [3, 45]; // 135 elements — exercises partial final block for NVFP4 (64) and MXFP4 (32)
    const elemCount = shape[0] * shape[1];
    const rng = mulberry32(0x998877 + dtype.length);
    const initFloats = gaussianBlock(rng, elemCount, 0.8);
    const initBytes = encodeFloat32ToTensorBytes(initFloats, dtype);

    const transformed = transformExpertBinarySlice(initBytes, dtype, shape, { kind: 'scale', factor: 1.25 });
    const expectedFloats = decodeTensorBytesToFloat32(transformed.nextBytes, dtype, elemCount);
    assert.equal(transformed.nextFloats.length, elemCount, `${dtype}: transform nextFloats length`);
    for (let i = 0; i < elemCount; i++) {
      assert.ok(
        Object.is(transformed.nextFloats[i], expectedFloats[i]),
        `${dtype} transform idx=${i}: nextFloats=${transformed.nextFloats[i]} != decoded=${expectedFloats[i]}`,
      );
    }
    if (dtype === 'F16') {
      assert.equal(transformed.certificates, undefined);
    } else {
      assert.ok(transformed.certificates && transformed.certificates.length > 0);
      assert.ok(transformed.certificateSummary);
    }

    const spliced = adaptOrSpliceExpertBytes(
      {
        projection: 'down',
        sourceTensorName: 'test.expert',
        dtype,
        shape,
        rawBytes: transformed.nextBytes,
        sha256: '0'.repeat(64),
      },
      dtype,
      shape,
      initBytes,
      0.5,
    );
    assert.equal(spliced.mode, 'blended');
    assert.ok(spliced.affectedCount > 0, `${dtype}: blended splice must report affectedCount > 0`);
    if (dtype !== 'F16') {
      assert.ok(spliced.certificates && spliced.certificates.length > 0);
      assert.ok(spliced.certificateSummary);
    }
  }
});
