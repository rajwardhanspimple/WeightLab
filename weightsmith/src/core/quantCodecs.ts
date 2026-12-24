import {
  BlockField,
  BlockInspectionResult,
  GGMLType,
  getGGMLTypeSpec,
  getMatrixDims,
  IEEE754BitBreakdown,
} from './types';

// Reusable scratch buffers for IEEE-754 conversions
const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);

const _f64Buf = new ArrayBuffer(8);
const _f64View = new Float64Array(_f64Buf);
const _u32View64 = new Uint32Array(_f64Buf);

// E2M1 FP4 lookup table (MXFP4 / NVFP4 nibbles)
const E2M1_TABLE = [
  0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

export function f16ToF32(h: number): number {
  const s = (h >>> 15) & 0x1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) {
    if (m === 0) return s ? -0 : 0;
    return (s ? -1 : 1) * Math.pow(2, -14) * (m / 1024);
  }
  if (e === 31) {
    if (m === 0) return s ? -Infinity : Infinity;
    return NaN;
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + m / 1024);
}

export function f32ToF16(val: number): number {
  if (Number.isNaN(val)) return 0x7e00;
  _f32View[0] = val;
  const bits = _u32View[0];
  const sign = (bits >>> 16) & 0x8000;
  let exp = ((bits >>> 23) & 0xff) - 127 + 15;
  let mant = bits & 0x7fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    return sign | ((mant + 0x1000) >>> 13);
  }
  if (exp >= 31) {
    if (exp === 128 + 15 && mant !== 0) return sign | 0x7e00;
    return sign | 0x7c00;
  }
  const rounded = (mant + 0x1000) >>> 13;
  if (rounded === 0x400) {
    exp += 1;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10);
  }
  return sign | (exp << 10) | rounded;
}

export function bf16ToF32(b: number): number {
  _u32View[0] = (b & 0xffff) << 16;
  return _f32View[0];
}

export function f32ToBf16(val: number): number {
  if (Number.isNaN(val)) return 0x7fc0;
  _f32View[0] = val;
  const bits = _u32View[0];
  // Round-to-nearest-even
  const lsb = (bits >>> 16) & 1;
  const roundingBias = 0x7fff + lsb;
  return ((bits + roundingBias) >>> 16) & 0xffff;
}

export function f8E4M3ToF32(byte: number): number {
  const s = (byte >>> 7) & 1;
  const e = (byte >>> 3) & 0xf;
  const m = byte & 0x7;
  if (e === 15 && m === 7) return NaN;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -6) * (m / 8);
  }
  return (s ? -1 : 1) * Math.pow(2, e - 7) * (1 + m / 8);
}

export function f32ToF8E4M3(val: number): number {
  if (Number.isNaN(val)) return 0x7f;
  const sign = val < 0 || Object.is(val, -0) ? 0x80 : 0;
  const abs = Math.min(Math.abs(val), 448);
  if (abs === 0) return sign;
  let best = 0;
  let bestErr = Infinity;
  for (let i = 0; i < 127; i++) {
    const candidate = f8E4M3ToF32(i);
    const err = Math.abs(candidate - abs);
    if (err < bestErr) {
      bestErr = err;
      best = i;
    }
  }
  return sign | best;
}

export function f8E5M2ToF32(byte: number): number {
  const s = (byte >>> 7) & 1;
  const e = (byte >>> 2) & 0x1f;
  const m = byte & 0x3;
  if (e === 31) return m === 0 ? (s ? -Infinity : Infinity) : NaN;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (m / 4);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + m / 4);
}

function ue4m3ToF32(byte: number): number {
  const e = (byte >>> 3) & 0xf;
  const m = byte & 0x7;
  if (e === 0) return Math.pow(2, -6) * (m / 8);
  return Math.pow(2, e - 7) * (1 + m / 8);
}

// Precomputed 256-entry UE4M3 micro-scale LUT for zero-allocation NVFP4 decoding
const UE4M3_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  UE4M3_LUT[i] = ue4m3ToF32(i);
}

function f32ToUe4m3(val: number): number {
  const abs = Math.max(0, Math.min(448, Math.abs(val)));
  let best = 0;
  let bestErr = Infinity;
  for (let i = 0; i < 127; i++) {
    const err = Math.abs(ue4m3ToF32(i) - abs);
    if (err < bestErr) {
      bestErr = err;
      best = i;
    }
  }
  return best;
}

function e8m0ToF32(byte: number): number {
  if (byte === 255) return NaN;
  return Math.pow(2, byte - 127);
}

function f32ToE8m0(val: number): number {
  const abs = Math.abs(val);
  if (abs === 0) return 0;
  const exp = Math.ceil(Math.log2(abs)) + 127;
  return Math.max(0, Math.min(254, exp));
}

export function bytesToHex(bytes: Uint8Array, sep = ' '): string {
  const out: string[] = [];
  for (let i = 0; i < bytes.length; i++) {
    out.push(bytes[i].toString(16).padStart(2, '0').toUpperCase());
  }
  return out.join(sep);
}

export function decodeIEEE754Bits(rawBytes: Uint8Array, dtype: string): IEEE754BitBreakdown {
  const upper = dtype.toUpperCase();
  const bits: number[] = [];
  if (upper === 'F32') {
    const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, 4);
    const u = dv.getUint32(0, true);
    for (let i = 31; i >= 0; i--) bits.push((u >>> i) & 1);
    const val = dv.getFloat32(0, true);
    const expAll1 = bits.slice(1, 9).every((b) => b === 1);
    const expAll0 = bits.slice(1, 9).every((b) => b === 0);
    const mantNon0 = bits.slice(9).some((b) => b === 1);
    return {
      dtype: 'F32',
      totalBits: 32,
      signBits: bits.slice(0, 1),
      exponentBits: bits.slice(1, 9),
      mantissaBits: bits.slice(9, 32),
      rawHex: bytesToHex(rawBytes.subarray(0, 4)),
      decodedValue: val,
      isNaN: expAll1 && mantNon0,
      isInf: expAll1 && !mantNon0,
      isSubnormal: expAll0 && mantNon0,
      rawBytes: new Uint8Array(rawBytes.subarray(0, 4)),
    };
  }
  if (upper === 'F16') {
    const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, 2);
    const u = dv.getUint16(0, true);
    for (let i = 15; i >= 0; i--) bits.push((u >>> i) & 1);
    const val = f16ToF32(u);
    const expAll1 = bits.slice(1, 6).every((b) => b === 1);
    const expAll0 = bits.slice(1, 6).every((b) => b === 0);
    const mantNon0 = bits.slice(6).some((b) => b === 1);
    return {
      dtype: 'F16',
      totalBits: 16,
      signBits: bits.slice(0, 1),
      exponentBits: bits.slice(1, 6),
      mantissaBits: bits.slice(6, 16),
      rawHex: bytesToHex(rawBytes.subarray(0, 2)),
      decodedValue: val,
      isNaN: expAll1 && mantNon0,
      isInf: expAll1 && !mantNon0,
      isSubnormal: expAll0 && mantNon0,
      rawBytes: new Uint8Array(rawBytes.subarray(0, 2)),
    };
  }
  if (upper === 'BF16') {
    const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, 2);
    const u = dv.getUint16(0, true);
    for (let i = 15; i >= 0; i--) bits.push((u >>> i) & 1);
    const val = bf16ToF32(u);
    const expAll1 = bits.slice(1, 9).every((b) => b === 1);
    const expAll0 = bits.slice(1, 9).every((b) => b === 0);
    const mantNon0 = bits.slice(9).some((b) => b === 1);
    return {
      dtype: 'BF16',
      totalBits: 16,
      signBits: bits.slice(0, 1),
      exponentBits: bits.slice(1, 9),
      mantissaBits: bits.slice(9, 16),
      rawHex: bytesToHex(rawBytes.subarray(0, 2)),
      decodedValue: val,
      isNaN: expAll1 && mantNon0,
      isInf: expAll1 && !mantNon0,
      isSubnormal: expAll0 && mantNon0,
      rawBytes: new Uint8Array(rawBytes.subarray(0, 2)),
    };
  }
  if (upper === 'F8_E4M3') {
    const u = rawBytes[0] ?? 0;
    for (let i = 7; i >= 0; i--) bits.push((u >>> i) & 1);
    const val = f8E4M3ToF32(u);
    return {
      dtype: 'F8_E4M3',
      totalBits: 8,
      signBits: bits.slice(0, 1),
      exponentBits: bits.slice(1, 5),
      mantissaBits: bits.slice(5, 8),
      rawHex: bytesToHex(rawBytes.subarray(0, 1)),
      decodedValue: val,
      isNaN: Number.isNaN(val),
      isInf: false,
      isSubnormal: bits.slice(1, 5).every((b) => b === 0) && bits.slice(5, 8).some((b) => b === 1),
      rawBytes: new Uint8Array(rawBytes.subarray(0, 1)),
    };
  }
  // F64 fallback
  const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, Math.min(8, rawBytes.byteLength));
  const lo = dv.byteLength >= 4 ? dv.getUint32(0, true) : 0;
  const hi = dv.byteLength >= 8 ? dv.getUint32(4, true) : 0;
  for (let i = 31; i >= 0; i--) bits.push((hi >>> i) & 1);
  for (let i = 31; i >= 0; i--) bits.push((lo >>> i) & 1);
  _u32View64[0] = lo;
  _u32View64[1] = hi;
  const val = _f64View[0];
  return {
    dtype: 'F64',
    totalBits: 64,
    signBits: bits.slice(0, 1),
    exponentBits: bits.slice(1, 12),
    mantissaBits: bits.slice(12, 64),
    rawHex: bytesToHex(rawBytes.subarray(0, 8)),
    decodedValue: val,
    isNaN: Number.isNaN(val),
    isInf: !Number.isFinite(val) && !Number.isNaN(val),
    isSubnormal: false,
    rawBytes: new Uint8Array(rawBytes.subarray(0, 8)),
  };
}

/**
 * Toggle a bit by MSB-first index (0 = sign bit, totalBits - 1 = LSB).
 */
export function toggleIEEE754Bit(rawBytes: Uint8Array, dtype: string, msbBitIndex: number): IEEE754BitBreakdown {
  const upper = dtype.toUpperCase();
  const next = new Uint8Array(rawBytes);
  const totalBits = upper === 'F64' ? 64 : upper === 'F32' ? 32 : upper === 'F8_E4M3' ? 8 : 16;
  const lsbIndex = totalBits - 1 - msbBitIndex;
  const byteIndex = Math.floor(lsbIndex / 8); // Little-endian byte index
  const bitInByte = lsbIndex % 8;
  if (byteIndex >= 0 && byteIndex < next.length) {
    next[byteIndex] ^= 1 << bitInByte;
  }
  return decodeIEEE754Bits(next, upper);
}

export function encodeScalarFloatBytes(value: number, dtype: string): Uint8Array {
  const upper = dtype.toUpperCase();
  if (upper === 'F32') {
    const out = new Uint8Array(4);
    new DataView(out.buffer).setFloat32(0, value, true);
    return out;
  }
  if (upper === 'F16') {
    const out = new Uint8Array(2);
    new DataView(out.buffer).setUint16(0, f32ToF16(value), true);
    return out;
  }
  if (upper === 'BF16') {
    const out = new Uint8Array(2);
    new DataView(out.buffer).setUint16(0, f32ToBf16(value), true);
    return out;
  }
  if (upper === 'F8_E4M3') {
    return new Uint8Array([f32ToF8E4M3(value)]);
  }
  if (upper === 'F64') {
    const out = new Uint8Array(8);
    new DataView(out.buffer).setFloat64(0, value, true);
    return out;
  }
  if (upper === 'I8') {
    const out = new Uint8Array(1);
    new DataView(out.buffer).setInt8(0, Math.max(-128, Math.min(127, Math.round(value))));
    return out;
  }
  if (upper === 'U8' || upper === 'BOOL') {
    return new Uint8Array([Math.max(0, Math.min(255, Math.round(value)))]);
  }
  if (upper === 'I16') {
    const out = new Uint8Array(2);
    new DataView(out.buffer).setInt16(0, Math.max(-32768, Math.min(32767, Math.round(value))), true);
    return out;
  }
  if (upper === 'I32') {
    const out = new Uint8Array(4);
    new DataView(out.buffer).setInt32(0, Math.round(value), true);
    return out;
  }
  const out = new Uint8Array(4);
  new DataView(out.buffer).setFloat32(0, value, true);
  return out;
}

/**
 * Exact Q4_K / Q5_K 6-bit scale + min unpacking matching ggml's get_scale_min_k4.
 */
export function getScaleMinK4(j: number, scales: Uint8Array): { sc: number; m: number } {
  if (j < 4) {
    return {
      sc: scales[j] & 63,
      m: scales[j + 4] & 63,
    };
  }
  return {
    sc: (scales[j + 4] & 0x0f) | ((scales[j - 4] >>> 6) << 4),
    m: (scales[j + 4] >>> 4) | ((scales[j] >>> 6) << 4),
  };
}

export function setScaleMinK4(j: number, sc: number, m: number, scales: Uint8Array): void {
  const scClamped = Math.max(0, Math.min(63, Math.round(sc)));
  const mClamped = Math.max(0, Math.min(63, Math.round(m)));
  if (j < 4) {
    scales[j] = (scales[j] & 0xc0) | scClamped;
    scales[j + 4] = (scales[j + 4] & 0xc0) | mClamped;
  } else {
    scales[j + 4] = (scClamped & 0x0f) | ((mClamped & 0x0f) << 4);
    scales[j - 4] = (scales[j - 4] & 0x3f) | ((scClamped >>> 4) << 6);
    scales[j] = (scales[j] & 0x3f) | ((mClamped >>> 4) << 6);
  }
}

export function dequantizeBlock(block: Uint8Array, dtype: string): Float32Array {
  const upper = dtype.toUpperCase();
  const dv = new DataView(block.buffer, block.byteOffset, block.byteLength);

  if (upper === 'Q8_0') {
    const out = new Float32Array(32);
    const d = f16ToF32(dv.getUint16(0, true));
    for (let i = 0; i < 32; i++) {
      out[i] = dv.getInt8(2 + i) * d;
    }
    return out;
  }

  if (upper === 'Q4_0') {
    const out = new Float32Array(32);
    const d = f16ToF32(dv.getUint16(0, true));
    for (let i = 0; i < 16; i++) {
      const b = block[2 + i];
      const q0 = (b & 0x0f) - 8;
      const q1 = ((b >>> 4) & 0x0f) - 8;
      out[i] = q0 * d;
      out[i + 16] = q1 * d;
    }
    return out;
  }

  if (upper === 'Q4_1') {
    const out = new Float32Array(32);
    const d = f16ToF32(dv.getUint16(0, true));
    const m = f16ToF32(dv.getUint16(2, true));
    for (let i = 0; i < 16; i++) {
      const b = block[4 + i];
      out[i] = (b & 0x0f) * d + m;
      out[i + 16] = ((b >>> 4) & 0x0f) * d + m;
    }
    return out;
  }

  if (upper === 'Q5_0') {
    const out = new Float32Array(32);
    const d = f16ToF32(dv.getUint16(0, true));
    const qh = dv.getUint32(2, true);
    for (let i = 0; i < 16; i++) {
      const b = block[6 + i];
      const h0 = ((qh >>> i) & 1) << 4;
      const h1 = ((qh >>> (i + 16)) & 1) << 4;
      out[i] = (((b & 0x0f) | h0) - 16) * d;
      out[i + 16] = ((((b >>> 4) & 0x0f) | h1) - 16) * d;
    }
    return out;
  }

  if (upper === 'Q5_1') {
    const out = new Float32Array(32);
    const d = f16ToF32(dv.getUint16(0, true));
    const m = f16ToF32(dv.getUint16(2, true));
    const qh = dv.getUint32(4, true);
    for (let i = 0; i < 16; i++) {
      const b = block[8 + i];
      const h0 = ((qh >>> i) & 1) << 4;
      const h1 = ((qh >>> (i + 16)) & 1) << 4;
      out[i] = ((b & 0x0f) | h0) * d + m;
      out[i + 16] = (((b >>> 4) & 0x0f) | h1) * d + m;
    }
    return out;
  }

  if (upper === 'Q4_K') {
    const out = new Float32Array(256);
    const d = f16ToF32(dv.getUint16(0, true));
    const dmin = f16ToF32(dv.getUint16(2, true));
    const scales = block.subarray(4, 16);
    const qs = block.subarray(16, 144);
    let outIdx = 0;
    let is = 0;
    for (let j = 0; j < 256; j += 64) {
      const s0 = getScaleMinK4(is, scales);
      const d1 = d * s0.sc;
      const m1 = dmin * s0.m;
      const s1 = getScaleMinK4(is + 1, scales);
      const d2 = d * s1.sc;
      const m2 = dmin * s1.m;
      const qOffset = (j / 64) * 32;
      for (let l = 0; l < 32; l++) {
        out[outIdx++] = d1 * (qs[qOffset + l] & 0x0f) - m1;
      }
      for (let l = 0; l < 32; l++) {
        out[outIdx++] = d2 * ((qs[qOffset + l] >>> 4) & 0x0f) - m2;
      }
      is += 2;
    }
    return out;
  }

  if (upper === 'Q5_K') {
    const out = new Float32Array(256);
    const d = f16ToF32(dv.getUint16(0, true));
    const dmin = f16ToF32(dv.getUint16(2, true));
    const scales = block.subarray(4, 16);
    const qh = block.subarray(16, 48);
    const qs = block.subarray(48, 176);
    let outIdx = 0;
    let is = 0;
    let u1 = 1;
    let u2 = 2;
    for (let j = 0; j < 256; j += 64) {
      const s0 = getScaleMinK4(is, scales);
      const d1 = d * s0.sc;
      const m1 = dmin * s0.m;
      const s1 = getScaleMinK4(is + 1, scales);
      const d2 = d * s1.sc;
      const m2 = dmin * s1.m;
      const qOffset = (j / 64) * 32;
      for (let l = 0; l < 32; l++) {
        const hi = qh[l] & u1 ? 16 : 0;
        out[outIdx++] = d1 * ((qs[qOffset + l] & 0x0f) + hi) - m1;
      }
      for (let l = 0; l < 32; l++) {
        const hi = qh[l] & u2 ? 16 : 0;
        out[outIdx++] = d2 * (((qs[qOffset + l] >>> 4) & 0x0f) + hi) - m2;
      }
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
    return out;
  }

  if (upper === 'Q6_K') {
    // 16 sub-blocks x 16 weights: ql[128]@0, qh[64]@128, i8 scales[16]@192, f16 d@208
    const out = new Float32Array(256);
    const ql = block.subarray(0, 128);
    const qh = block.subarray(128, 192);
    const d = f16ToF32(dv.getUint16(208, true));
    let qlOff = 0;
    let qhOff = 0;
    let scOff = 192;
    for (let n = 0; n < 256; n += 128) {
      for (let l = 0; l < 32; l++) {
        const is = Math.floor(l / 16);
        const q1 = ((ql[qlOff + l] & 0x0f) | (((qh[qhOff + l] >>> 0) & 3) << 4)) - 32;
        const q2 = ((ql[qlOff + l + 32] & 0x0f) | (((qh[qhOff + l] >>> 2) & 3) << 4)) - 32;
        const q3 = (((ql[qlOff + l] >>> 4) & 0x0f) | (((qh[qhOff + l] >>> 4) & 3) << 4)) - 32;
        const q4 = (((ql[qlOff + l + 32] >>> 4) & 0x0f) | (((qh[qhOff + l] >>> 6) & 3) << 4)) - 32;
        out[n + l + 0] = d * dv.getInt8(scOff + is + 0) * q1;
        out[n + l + 32] = d * dv.getInt8(scOff + is + 2) * q2;
        out[n + l + 64] = d * dv.getInt8(scOff + is + 4) * q3;
        out[n + l + 96] = d * dv.getInt8(scOff + is + 6) * q4;
      }
      qlOff += 64;
      qhOff += 32;
      scOff += 8;
    }
    return out;
  }

  if (upper === 'Q3_K') {
    // 256 elems, 110 bytes: hmask[32]@0, qs[64]@32, scales[12]@96, f16 d@108
    const out = new Float32Array(256);
    const hmask = block.subarray(0, 32);
    const qs = block.subarray(32, 96);
    const dAll = f16ToF32(dv.getUint16(108, true));

    const aux0 = dv.getUint32(96, true);
    const aux1 = dv.getUint32(100, true);
    const aux2 = dv.getUint32(104, true);
    const kmask1 = 0x03030303;
    const kmask2 = 0x0f0f0f0f;
    const utmp = new Uint32Array(4);
    utmp[0] = (aux0 & kmask2) | (((aux2 >>> 0) & kmask1) << 4);
    utmp[1] = (aux1 & kmask2) | (((aux2 >>> 2) & kmask1) << 4);
    utmp[2] = ((aux0 >>> 4) & kmask2) | (((aux2 >>> 4) & kmask1) << 4);
    utmp[3] = ((aux1 >>> 4) & kmask2) | (((aux2 >>> 6) & kmask1) << 4);
    const scalesBytes = new Uint8Array(utmp.buffer);

    let y = 0;
    let is = 0;
    let m = 1;
    for (let n = 0; n < 256; n += 128) {
      let shift = 0;
      const qBase = n === 0 ? 0 : 32;
      for (let j = 0; j < 4; j++) {
        let dl = dAll * (scalesBytes[is++] - 32);
        for (let l = 0; l < 16; l++) {
          const q = ((qs[qBase + l] >>> shift) & 3) - (hmask[l] & m ? 0 : 4);
          out[y++] = dl * q;
        }
        dl = dAll * (scalesBytes[is++] - 32);
        for (let l = 0; l < 16; l++) {
          const q = ((qs[qBase + 16 + l] >>> shift) & 3) - (hmask[16 + l] & m ? 0 : 4);
          out[y++] = dl * q;
        }
        shift += 2;
        m <<= 1;
      }
    }
    return out;
  }

  if (upper === 'Q2_K') {
    const out = new Float32Array(256);
    const scales = block.subarray(0, 16);
    const qs = block.subarray(16, 80);
    const d = f16ToF32(dv.getUint16(80, true));
    const dmin = f16ToF32(dv.getUint16(82, true));
    let outIdx = 0;
    let is = 0;
    for (let n = 0; n < 256; n += 128) {
      let shift = 0;
      const qBase = (n / 128) * 32;
      for (let j = 0; j < 4; j++) {
        let sc = scales[is++];
        let dl = d * (sc & 0x0f);
        let ml = dmin * (sc >>> 4);
        for (let l = 0; l < 16; l++) {
          out[outIdx++] = dl * ((qs[qBase + l] >>> shift) & 3) - ml;
        }
        sc = scales[is++];
        dl = d * (sc & 0x0f);
        ml = dmin * (sc >>> 4);
        for (let l = 0; l < 16; l++) {
          out[outIdx++] = dl * ((qs[qBase + 16 + l] >>> shift) & 3) - ml;
        }
        shift += 2;
      }
    }
    return out;
  }

  if (upper === 'MXFP4') {
    const out = new Float32Array(32);
    const scale = e8m0ToF32(block[0]);
    for (let i = 0; i < 16; i++) {
      const b = block[1 + i];
      out[i] = E2M1_TABLE[b & 0x0f] * scale;
      out[i + 16] = E2M1_TABLE[(b >>> 4) & 0x0f] * scale;
    }
    return out;
  }

  if (upper === 'NVFP4') {
    // 64 elems, 36 bytes: u8 d[4]@0 (4 x UE4M3 scales, 1 per 16 elems), u8 qs[32]@4
    const out = new Float32Array(64);
    for (let sb = 0; sb < 4; sb++) {
      const scale = ue4m3ToF32(block[sb]);
      for (let i = 0; i < 8; i++) {
        const b = block[4 + sb * 8 + i];
        out[sb * 16 + i] = E2M1_TABLE[b & 0x0f] * scale;
        out[sb * 16 + i + 8] = E2M1_TABLE[(b >>> 4) & 0x0f] * scale;
      }
    }
    return out;
  }

  return new Float32Array(0);
}

export function quantizeBlock(values: Float32Array, dtype: string): Uint8Array {
  const upper = dtype.toUpperCase();

  if (upper === 'Q8_0') {
    const out = new Uint8Array(34);
    const dv = new DataView(out.buffer);
    let amax = 0;
    for (let i = 0; i < 32; i++) amax = Math.max(amax, Math.abs(values[i] ?? 0));
    const d = amax / 127;
    const id = d !== 0 ? 1 / d : 0;
    dv.setUint16(0, f32ToF16(d), true);
    for (let i = 0; i < 32; i++) {
      const q = Math.max(-127, Math.min(127, Math.round((values[i] ?? 0) * id)));
      dv.setInt8(2 + i, q);
    }
    return out;
  }

  if (upper === 'Q4_0') {
    // Exact GGML Q4_0 signed-max scale: d = max_signed / -8
    const out = new Uint8Array(18);
    const dv = new DataView(out.buffer);
    let amax = 0;
    let maxSigned = 0;
    for (let i = 0; i < 32; i++) {
      const v = values[i] ?? 0;
      if (Math.abs(v) > amax) {
        amax = Math.abs(v);
        maxSigned = v;
      }
    }
    const d = maxSigned / -8;
    const id = d !== 0 ? 1 / d : 0;
    dv.setUint16(0, f32ToF16(d), true);
    for (let i = 0; i < 16; i++) {
      const x0 = (values[i] ?? 0) * id;
      const x1 = (values[i + 16] ?? 0) * id;
      const xi0 = Math.min(15, Math.max(0, Math.trunc(x0 + 8.5)));
      const xi1 = Math.min(15, Math.max(0, Math.trunc(x1 + 8.5)));
      out[2 + i] = (xi0 & 0x0f) | ((xi1 & 0x0f) << 4);
    }
    return out;
  }

  if (upper === 'Q4_1') {
    const out = new Uint8Array(20);
    const dv = new DataView(out.buffer);
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < 32; i++) {
      const v = values[i] ?? 0;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const d = (max - min) / 15;
    const id = d !== 0 ? 1 / d : 0;
    dv.setUint16(0, f32ToF16(d), true);
    dv.setUint16(2, f32ToF16(min), true);
    for (let i = 0; i < 16; i++) {
      const q0 = Math.min(15, Math.max(0, Math.round(((values[i] ?? 0) - min) * id)));
      const q1 = Math.min(15, Math.max(0, Math.round(((values[i + 16] ?? 0) - min) * id)));
      out[4 + i] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
    }
    return out;
  }

  if (upper === 'Q5_0') {
    const out = new Uint8Array(22);
    const dv = new DataView(out.buffer);
    let amax = 0;
    let maxSigned = 0;
    for (let i = 0; i < 32; i++) {
      const v = values[i] ?? 0;
      if (Math.abs(v) > amax) {
        amax = Math.abs(v);
        maxSigned = v;
      }
    }
    const d = maxSigned / -16;
    const id = d !== 0 ? 1 / d : 0;
    dv.setUint16(0, f32ToF16(d), true);
    let qh = 0;
    for (let i = 0; i < 16; i++) {
      const xi0 = Math.min(31, Math.max(0, Math.round((values[i] ?? 0) * id + 16)));
      const xi1 = Math.min(31, Math.max(0, Math.round((values[i + 16] ?? 0) * id + 16)));
      out[6 + i] = (xi0 & 0x0f) | ((xi1 & 0x0f) << 4);
      if (xi0 & 0x10) qh |= 1 << i;
      if (xi1 & 0x10) qh |= 1 << (i + 16);
    }
    dv.setUint32(2, qh >>> 0, true);
    return out;
  }

  if (upper === 'Q4_K') {
    // 256 elems, 144 bytes: f16 d@0, f16 dmin@2, u8 scales[12]@4, u8 qs[128]@16
    const out = new Uint8Array(144);
    const dv = new DataView(out.buffer);
    const subScales = new Float32Array(8);
    const subMins = new Float32Array(8);
    let maxScale = 0;
    let maxMin = 0;

    for (let sb = 0; sb < 8; sb++) {
      let minV = 0;
      let maxV = 0;
      for (let i = 0; i < 32; i++) {
        const v = values[sb * 32 + i] ?? 0;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      const sc = (maxV - minV) / 15;
      const mn = -minV;
      subScales[sb] = sc;
      subMins[sb] = mn;
      if (sc > maxScale) maxScale = sc;
      if (mn > maxMin) maxMin = mn;
    }

    const d = maxScale / 63;
    const dmin = maxMin / 63;
    dv.setUint16(0, f32ToF16(d), true);
    dv.setUint16(2, f32ToF16(dmin), true);

    const scales = out.subarray(4, 16);
    const qs = out.subarray(16, 144);
    const realD = f16ToF32(dv.getUint16(0, true));
    const realDmin = f16ToF32(dv.getUint16(2, true));

    const qScales = new Uint8Array(8);
    const qMins = new Uint8Array(8);
    for (let sb = 0; sb < 8; sb++) {
      qScales[sb] = realD > 0 ? Math.min(63, Math.max(0, Math.round(subScales[sb] / realD))) : 0;
      qMins[sb] = realDmin > 0 ? Math.min(63, Math.max(0, Math.round(subMins[sb] / realDmin))) : 0;
      setScaleMinK4(sb, qScales[sb], qMins[sb], scales);
    }

    for (let group = 0; group < 4; group++) {
      const sb0 = group * 2;
      const sb1 = sb0 + 1;
      const d1 = realD * qScales[sb0];
      const m1 = realDmin * qMins[sb0];
      const d2 = realD * qScales[sb1];
      const m2 = realDmin * qMins[sb1];
      for (let l = 0; l < 32; l++) {
        const v0 = values[group * 64 + l] ?? 0;
        const v1 = values[group * 64 + 32 + l] ?? 0;
        const q0 = d1 > 0 ? Math.min(15, Math.max(0, Math.round((v0 + m1) / d1))) : 0;
        const q1 = d2 > 0 ? Math.min(15, Math.max(0, Math.round((v1 + m2) / d2))) : 0;
        qs[group * 32 + l] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
      }
    }
    return out;
  }

  if (upper === 'Q6_K') {
    const out = new Uint8Array(210);
    const dv = new DataView(out.buffer);
    const ql = out.subarray(0, 128);
    const qh = out.subarray(128, 192);
    const subMax = new Float32Array(16);
    let maxSub = 0;
    for (let sb = 0; sb < 16; sb++) {
      let m = 0;
      for (let i = 0; i < 16; i++) m = Math.max(m, Math.abs(values[sb * 16 + i] ?? 0));
      subMax[sb] = m;
      if (m > maxSub) maxSub = m;
    }
    const d = maxSub / (31 * 127);
    dv.setUint16(208, f32ToF16(d), true);
    const realD = f16ToF32(dv.getUint16(208, true));
    const qvals = new Uint8Array(256);
    for (let sb = 0; sb < 16; sb++) {
      const sc = realD > 0 ? Math.max(1, Math.min(127, Math.round(subMax[sb] / (31 * realD)))) : 1;
      dv.setInt8(192 + sb, sc);
      const eff = realD * sc;
      for (let i = 0; i < 16; i++) {
        const q = eff > 0 ? Math.max(-32, Math.min(31, Math.round((values[sb * 16 + i] ?? 0) / eff))) : 0;
        qvals[sb * 16 + i] = q + 32;
      }
    }
    let qlOff = 0;
    let qhOff = 0;
    for (let n = 0; n < 256; n += 128) {
      for (let l = 0; l < 32; l++) {
        const q1 = qvals[n + l + 0];
        const q2 = qvals[n + l + 32];
        const q3 = qvals[n + l + 64];
        const q4 = qvals[n + l + 96];
        ql[qlOff + l] = (q1 & 0x0f) | ((q3 & 0x0f) << 4);
        ql[qlOff + l + 32] = (q2 & 0x0f) | ((q4 & 0x0f) << 4);
        qh[qhOff + l] =
          (((q1 >>> 4) & 3) << 0) |
          (((q2 >>> 4) & 3) << 2) |
          (((q3 >>> 4) & 3) << 4) |
          (((q4 >>> 4) & 3) << 6);
      }
      qlOff += 64;
      qhOff += 32;
    }
    return out;
  }

  if (upper === 'MXFP4') {
    const out = new Uint8Array(17);
    let amax = 0;
    for (let i = 0; i < 32; i++) amax = Math.max(amax, Math.abs(values[i] ?? 0));
    const e = f32ToE8m0(amax / 6);
    out[0] = e;
    const scale = e8m0ToF32(e) || 1;
    const findNearest = (v: number) => {
      let best = 0;
      let err = Infinity;
      for (let k = 0; k < 16; k++) {
        const d = Math.abs(E2M1_TABLE[k] * scale - v);
        if (d < err) {
          err = d;
          best = k;
        }
      }
      return best;
    };
    for (let i = 0; i < 16; i++) {
      out[1 + i] = findNearest(values[i] ?? 0) | (findNearest(values[i + 16] ?? 0) << 4);
    }
    return out;
  }

  if (upper === 'NVFP4') {
    const out = new Uint8Array(36);
    for (let sb = 0; sb < 4; sb++) {
      let amax = 0;
      for (let i = 0; i < 16; i++) amax = Math.max(amax, Math.abs(values[sb * 16 + i] ?? 0));
      const dByte = f32ToUe4m3(amax / 6);
      out[sb] = dByte;
      const scale = ue4m3ToF32(dByte) || 1;
      const findNearest = (v: number) => {
        let best = 0;
        let err = Infinity;
        for (let k = 0; k < 16; k++) {
          const d = Math.abs(E2M1_TABLE[k] * scale - v);
          if (d < err) {
            err = d;
            best = k;
          }
        }
        return best;
      };
      for (let i = 0; i < 8; i++) {
        out[4 + sb * 8 + i] =
          findNearest(values[sb * 16 + i] ?? 0) | (findNearest(values[sb * 16 + i + 8] ?? 0) << 4);
      }
    }
    return out;
  }

  if (upper === 'Q3_K') {
    // 256 elems -> 110 bytes: hmask[32]@0, qs[64]@32, scales[12]@96, f16 d@108
    const out = new Uint8Array(110);
    const dv = new DataView(out.buffer);
    const subScales = new Float32Array(16);
    let maxSubScale = 0;
    for (let sb = 0; sb < 16; sb++) {
      let amax = 0;
      for (let i = 0; i < 16; i++) amax = Math.max(amax, Math.abs(values[sb * 16 + i] ?? 0));
      const s = amax / 4;
      subScales[sb] = s;
      if (s > maxSubScale) maxSubScale = s;
    }
    const d = maxSubScale / 31;
    dv.setUint16(108, f32ToF16(d), true);
    const dQuant = f16ToF32(dv.getUint16(108, true));

    const scBytes = new Uint8Array(16);
    for (let sb = 0; sb < 16; sb++) {
      const qsc = dQuant > 1e-12 ? Math.max(-32, Math.min(31, Math.round(subScales[sb] / dQuant))) : 0;
      scBytes[sb] = (qsc + 32) & 0x3f;
    }

    // Pack 16 x 6-bit scales into 12 bytes matching dequantize_row_q3_K
    const scU32 = new Uint32Array(scBytes.buffer);
    const aux0 = (scU32[0] & 0x0f0f0f0f) | ((scU32[2] & 0x0f0f0f0f) << 4);
    const aux1 = (scU32[1] & 0x0f0f0f0f) | ((scU32[3] & 0x0f0f0f0f) << 4);
    const aux2 =
      (((scU32[0] >>> 4) & 0x03030303) << 0) |
      (((scU32[1] >>> 4) & 0x03030303) << 2) |
      (((scU32[2] >>> 4) & 0x03030303) << 4) |
      (((scU32[3] >>> 4) & 0x03030303) << 6);
    dv.setUint32(96, aux0 >>> 0, true);
    dv.setUint32(100, aux1 >>> 0, true);
    dv.setUint32(104, aux2 >>> 0, true);

    const hmask = out.subarray(0, 32);
    const qs = out.subarray(32, 96);
    let y = 0;
    let is = 0;
    let m = 1;
    for (let n = 0; n < 256; n += 128) {
      let shift = 0;
      const qBase = n === 0 ? 0 : 32;
      for (let j = 0; j < 4; j++) {
        let dl = dQuant * (scBytes[is++] - 32);
        let idl = Math.abs(dl) > 1e-12 ? 1 / dl : 0;
        for (let l = 0; l < 16; l++) {
          const q = Math.max(-4, Math.min(3, Math.round((values[y++] ?? 0) * idl)));
          const uq = q + 4; // 0..7
          qs[qBase + l] |= (uq & 3) << shift;
          if (uq & 4) hmask[l] |= m;
        }
        dl = dQuant * (scBytes[is++] - 32);
        idl = Math.abs(dl) > 1e-12 ? 1 / dl : 0;
        for (let l = 0; l < 16; l++) {
          const q = Math.max(-4, Math.min(3, Math.round((values[y++] ?? 0) * idl)));
          const uq = q + 4;
          qs[qBase + 16 + l] |= (uq & 3) << shift;
          if (uq & 4) hmask[16 + l] |= m;
        }
        shift += 2;
        m <<= 1;
      }
    }
    return out;
  }

  return new Uint8Array(0);
}

export const MAX_SAFE_DECODED_FLOATS = 4_194_304; // 4M floats = 16 MB max decode buffer for giant multi-GB tensors

export function decodeTensorBytesToFloat32(
  rawBytes: Uint8Array,
  dtype: string,
  elementCount: number,
  maxElements = MAX_SAFE_DECODED_FLOATS,
): Float32Array {
  const upper = dtype.toUpperCase();
  const safeCount = Math.max(0, Math.min(elementCount, maxElements));
  const out = new Float32Array(safeCount);
  if (rawBytes.byteLength === 0 || safeCount === 0) return out;
  const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);

  if (upper === 'F32') {
    const n = Math.min(safeCount, Math.floor(rawBytes.byteLength / 4));
    for (let i = 0; i < n; i++) out[i] = dv.getFloat32(i * 4, true);
    return out;
  }
  if (upper === 'F16') {
    const n = Math.min(safeCount, Math.floor(rawBytes.byteLength / 2));
    for (let i = 0; i < n; i++) out[i] = f16ToF32(dv.getUint16(i * 2, true));
    return out;
  }
  if (upper === 'BF16') {
    const n = Math.min(safeCount, Math.floor(rawBytes.byteLength / 2));
    for (let i = 0; i < n; i++) out[i] = bf16ToF32(dv.getUint16(i * 2, true));
    return out;
  }
  if (upper === 'F64') {
    const n = Math.min(safeCount, Math.floor(rawBytes.byteLength / 8));
    for (let i = 0; i < n; i++) out[i] = dv.getFloat64(i * 8, true);
    return out;
  }
  if (upper === 'F8_E4M3') {
    const n = Math.min(safeCount, rawBytes.byteLength);
    for (let i = 0; i < n; i++) out[i] = f8E4M3ToF32(rawBytes[i]);
    return out;
  }
  if (upper === 'F8_E5M2') {
    const n = Math.min(safeCount, rawBytes.byteLength);
    for (let i = 0; i < n; i++) out[i] = f8E5M2ToF32(rawBytes[i]);
    return out;
  }
  if (upper === 'I8') {
    const n = Math.min(safeCount, rawBytes.byteLength);
    for (let i = 0; i < n; i++) out[i] = dv.getInt8(i);
    return out;
  }
  if (upper === 'U8' || upper === 'BOOL') {
    const n = Math.min(safeCount, rawBytes.byteLength);
    for (let i = 0; i < n; i++) out[i] = rawBytes[i];
    return out;
  }
  if (upper === 'I16') {
    const n = Math.min(safeCount, Math.floor(rawBytes.byteLength / 2));
    for (let i = 0; i < n; i++) out[i] = dv.getInt16(i * 2, true);
    return out;
  }
  if (upper === 'U16') {
    const n = Math.min(safeCount, Math.floor(rawBytes.byteLength / 2));
    for (let i = 0; i < n; i++) out[i] = dv.getUint16(i * 2, true);
    return out;
  }
  if (upper === 'I32') {
    const n = Math.min(safeCount, Math.floor(rawBytes.byteLength / 4));
    for (let i = 0; i < n; i++) out[i] = dv.getInt32(i * 4, true);
    return out;
  }
  if (upper === 'U32') {
    const n = Math.min(safeCount, Math.floor(rawBytes.byteLength / 4));
    for (let i = 0; i < n; i++) out[i] = dv.getUint32(i * 4, true);
    return out;
  }
  if (upper === 'I64') {
    const n = Math.min(safeCount, Math.floor(rawBytes.byteLength / 8));
    for (let i = 0; i < n; i++) out[i] = Number(dv.getBigInt64(i * 8, true));
    return out;
  }
  if (upper === 'U64') {
    const n = Math.min(safeCount, Math.floor(rawBytes.byteLength / 8));
    for (let i = 0; i < n; i++) out[i] = Number(dv.getBigUint64(i * 8, true));
    return out;
  }

  // Zero-allocation fast paths for Q4_K and Q6_K (dominant dtypes in Inkling-2-Mini & modern GGUF LLMs)
  if (upper === 'Q4_K') {
    const nBlocks = Math.min(Math.ceil(safeCount / 256), Math.floor(rawBytes.byteLength / 144));
    for (let b = 0; b < nBlocks; b++) {
      const base = b * 144;
      const d = f16ToF32(dv.getUint16(base, true));
      const dmin = f16ToF32(dv.getUint16(base + 2, true));
      const scBase = base + 4;
      const qsBase = base + 16;
      let outIdx = b * 256;
      const blockLimit = Math.min(safeCount, outIdx + 256);
      let is = 0;
      for (let j = 0; j < 4 && outIdx < blockLimit; j++) {
        let sc0: number;
        let m0: number;
        if (is < 4) {
          sc0 = rawBytes[scBase + is] & 63;
          m0 = rawBytes[scBase + is + 4] & 63;
        } else {
          sc0 = (rawBytes[scBase + is + 4] & 0x0f) | ((rawBytes[scBase + is - 4] >>> 6) << 4);
          m0 = (rawBytes[scBase + is + 4] >>> 4) | ((rawBytes[scBase + is] >>> 6) << 4);
        }
        const is1 = is + 1;
        let sc1: number;
        let m1: number;
        if (is1 < 4) {
          sc1 = rawBytes[scBase + is1] & 63;
          m1 = rawBytes[scBase + is1 + 4] & 63;
        } else {
          sc1 = (rawBytes[scBase + is1 + 4] & 0x0f) | ((rawBytes[scBase + is1 - 4] >>> 6) << 4);
          m1 = (rawBytes[scBase + is1 + 4] >>> 4) | ((rawBytes[scBase + is1] >>> 6) << 4);
        }
        const d1 = d * sc0;
        const dm1 = dmin * m0;
        const d2 = d * sc1;
        const dm2 = dmin * m1;
        const qOff = qsBase + j * 32;
        for (let l = 0; l < 32 && outIdx < blockLimit; l++) {
          out[outIdx++] = d1 * (rawBytes[qOff + l] & 0x0f) - dm1;
        }
        for (let l = 0; l < 32 && outIdx < blockLimit; l++) {
          out[outIdx++] = d2 * ((rawBytes[qOff + l] >>> 4) & 0x0f) - dm2;
        }
        is += 2;
      }
    }
    return out;
  }

  if (upper === 'Q6_K') {
    const nBlocks = Math.min(Math.ceil(safeCount / 256), Math.floor(rawBytes.byteLength / 210));
    for (let b = 0; b < nBlocks; b++) {
      const base = b * 210;
      const d = f16ToF32(dv.getUint16(base + 208, true));
      const outBase = b * 256;
      let qlOff = base;
      let qhOff = base + 128;
      let scOff = base + 192;
      for (let n = 0; n < 256; n += 128) {
        const halfBase = outBase + n;
        for (let l = 0; l < 32; l++) {
          const is = l >> 4;
          const ql0 = rawBytes[qlOff + l];
          const ql1 = rawBytes[qlOff + l + 32];
          const qhVal = rawBytes[qhOff + l];
          const q1 = ((ql0 & 0x0f) | ((qhVal & 3) << 4)) - 32;
          const q2 = ((ql1 & 0x0f) | (((qhVal >>> 2) & 3) << 4)) - 32;
          const q3 = (((ql0 >>> 4) & 0x0f) | (((qhVal >>> 4) & 3) << 4)) - 32;
          const q4 = (((ql1 >>> 4) & 0x0f) | (((qhVal >>> 6) & 3) << 4)) - 32;
          const s0 = rawBytes[scOff + is];
          const s2 = rawBytes[scOff + is + 2];
          const s4 = rawBytes[scOff + is + 4];
          const s6 = rawBytes[scOff + is + 6];
          const i0 = halfBase + l;
          if (i0 < safeCount) out[i0] = d * (s0 > 127 ? s0 - 256 : s0) * q1;
          const i1 = i0 + 32;
          if (i1 < safeCount) out[i1] = d * (s2 > 127 ? s2 - 256 : s2) * q2;
          const i2 = i0 + 64;
          if (i2 < safeCount) out[i2] = d * (s4 > 127 ? s4 - 256 : s4) * q3;
          const i3 = i0 + 96;
          if (i3 < safeCount) out[i3] = d * (s6 > 127 ? s6 - 256 : s6) * q4;
        }
        qlOff += 64;
        qhOff += 32;
        scOff += 8;
      }
    }
    return out;
  }

  if (upper === 'NVFP4') {
    // Zero-allocation fast path for NVFP4 (64 elems / 36 bytes: 4 x UE4M3 micro-scales + 32 bytes E2M1 nibbles)
    const nBlocks = Math.min(Math.ceil(safeCount / 64), Math.floor(rawBytes.byteLength / 36));
    for (let b = 0; b < nBlocks; b++) {
      const base = b * 36;
      const outBase = b * 64;
      for (let sb = 0; sb < 4; sb++) {
        const scale = UE4M3_LUT[rawBytes[base + sb]];
        const qBase = base + 4 + sb * 8;
        const sbOut = outBase + sb * 16;
        if (sbOut + 16 <= safeCount) {
          for (let i = 0; i < 8; i++) {
            const packed = rawBytes[qBase + i];
            out[sbOut + i] = E2M1_TABLE[packed & 0x0f] * scale;
            out[sbOut + i + 8] = E2M1_TABLE[(packed >>> 4) & 0x0f] * scale;
          }
        } else {
          for (let i = 0; i < 8; i++) {
            const packed = rawBytes[qBase + i];
            const idx0 = sbOut + i;
            if (idx0 < safeCount) out[idx0] = E2M1_TABLE[packed & 0x0f] * scale;
            const idx1 = idx0 + 8;
            if (idx1 < safeCount) out[idx1] = E2M1_TABLE[(packed >>> 4) & 0x0f] * scale;
          }
        }
      }
    }
    return out;
  }

  // Block-quantized GGML types (generic fallback)
  const spec = getSpecByName(upper).spec;
  if (spec && spec.blockElements > 1 && spec.bytesPerBlock > 0) {
    const nBlocks = Math.min(
      Math.ceil(safeCount / spec.blockElements),
      Math.floor(rawBytes.byteLength / spec.bytesPerBlock),
    );
    for (let b = 0; b < nBlocks; b++) {
      const slice = rawBytes.subarray(b * spec.bytesPerBlock, (b + 1) * spec.bytesPerBlock);
      const decoded = dequantizeBlock(slice, upper);
      const start = b * spec.blockElements;
      const copyLen = Math.min(decoded.length, safeCount - start);
      for (let i = 0; i < copyLen; i++) {
        out[start + i] = decoded[i];
      }
    }
  }
  return out;
}

function getSpecByName(name: string) {
  const upper = name.toUpperCase();
  const map: Record<string, { blockElements: number; bytesPerBlock: number }> = {
    Q4_0: { blockElements: 32, bytesPerBlock: 18 },
    Q4_1: { blockElements: 32, bytesPerBlock: 20 },
    Q5_0: { blockElements: 32, bytesPerBlock: 22 },
    Q5_1: { blockElements: 32, bytesPerBlock: 24 },
    Q8_0: { blockElements: 32, bytesPerBlock: 34 },
    Q2_K: { blockElements: 256, bytesPerBlock: 84 },
    Q3_K: { blockElements: 256, bytesPerBlock: 110 },
    Q4_K: { blockElements: 256, bytesPerBlock: 144 },
    Q5_K: { blockElements: 256, bytesPerBlock: 176 },
    Q6_K: { blockElements: 256, bytesPerBlock: 210 },
    MXFP4: { blockElements: 32, bytesPerBlock: 17 },
    NVFP4: { blockElements: 64, bytesPerBlock: 36 },
  };
  return map[upper] ? { spec: map[upper] } : {};
}

export function encodeFloat32ToTensorBytes(values: Float32Array, dtype: string): Uint8Array {
  const upper = dtype.toUpperCase();
  const n = values.length;

  if (upper === 'F32') {
    const out = new Uint8Array(n * 4);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) dv.setFloat32(i * 4, values[i], true);
    return out;
  }
  if (upper === 'F16') {
    const out = new Uint8Array(n * 2);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) dv.setUint16(i * 2, f32ToF16(values[i]), true);
    return out;
  }
  if (upper === 'BF16') {
    const out = new Uint8Array(n * 2);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) dv.setUint16(i * 2, f32ToBf16(values[i]), true);
    return out;
  }
  if (upper === 'F64') {
    const out = new Uint8Array(n * 8);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) dv.setFloat64(i * 8, values[i], true);
    return out;
  }
  if (upper === 'F8_E4M3') {
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = f32ToF8E4M3(values[i]);
    return out;
  }
  if (upper === 'I8') {
    const out = new Uint8Array(n);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) dv.setInt8(i, Math.max(-128, Math.min(127, Math.round(values[i]))));
    return out;
  }
  if (upper === 'U8' || upper === 'BOOL') {
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = Math.max(0, Math.min(255, Math.round(values[i])));
    return out;
  }
  if (upper === 'I16') {
    const out = new Uint8Array(n * 2);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) dv.setInt16(i * 2, Math.max(-32768, Math.min(32767, Math.round(values[i]))), true);
    return out;
  }
  if (upper === 'I32') {
    const out = new Uint8Array(n * 4);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) dv.setInt32(i * 4, Math.round(values[i]), true);
    return out;
  }
  if (upper === 'I64') {
    const out = new Uint8Array(n * 8);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) dv.setBigInt64(i * 8, BigInt(Math.round(values[i])), true);
    return out;
  }

  const info = getSpecByName(upper).spec;
  if (info) {
    const nBlocks = Math.ceil(n / info.blockElements);
    const out = new Uint8Array(nBlocks * info.bytesPerBlock);
    const chunk = new Float32Array(info.blockElements);
    for (let b = 0; b < nBlocks; b++) {
      chunk.fill(0);
      const start = b * info.blockElements;
      const len = Math.min(info.blockElements, n - start);
      for (let i = 0; i < len; i++) chunk[i] = values[start + i];
      const encoded = quantizeBlock(chunk, upper);
      out.set(encoded, b * info.bytesPerBlock);
    }
    return out;
  }

  // Fallback to F32
  const out = new Uint8Array(n * 4);
  const dv = new DataView(out.buffer);
  for (let i = 0; i < n; i++) dv.setFloat32(i * 4, values[i], true);
  return out;
}

export function getDtypeSpecForName(dtype: string) {
  const upper = dtype.toUpperCase();
  const byGGML = Object.values(GGMLType).filter((v) => typeof v === 'number') as number[];
  for (const id of byGGML) {
    const s = getGGMLTypeSpec(id);
    if (s.name === upper) return s;
  }
  return {
    id: -1,
    name: upper,
    blockElements: 1,
    bytesPerBlock: upper === 'F64' || upper === 'I64' || upper === 'U64' ? 8 : upper === 'F16' || upper === 'BF16' || upper === 'I16' || upper === 'U16' ? 2 : upper === 'I8' || upper === 'U8' || upper === 'BOOL' || upper === 'F8_E4M3' || upper === 'F8_E5M2' ? 1 : 4,
    bpw: 32,
    category: 'float' as const,
    supportsBitEdit: ['F32', 'F16', 'BF16', 'F64', 'F8_E4M3'].includes(upper),
    supportsBlockEdit: false,
    supportsRequantize: true,
  };
}

export function inspectTensorBlock(
  tensorName: string,
  rawBytes: Uint8Array,
  dtype: string,
  logicalShape: number[],
  row: number,
  col: number,
  outerIndex: number,
  tensorBaseOffset: number,
): BlockInspectionResult {
  const upper = dtype.toUpperCase();
  const { rows, cols } = getMatrixDims(logicalShape);
  const safeRow = Math.max(0, Math.min(rows - 1, row));
  const safeCol = Math.max(0, Math.min(cols - 1, col));
  const flatIndex = outerIndex * rows * cols + safeRow * cols + safeCol;

  const spec = getDtypeSpecForName(upper);
  const blockElements = Math.max(1, spec.blockElements);
  const blockByteLength = Math.max(1, spec.bytesPerBlock);
  const blockIndex = Math.floor(flatIndex / blockElements);
  const indexInBlock = flatIndex % blockElements;
  const blockStartByte = blockIndex * blockByteLength;
  const blockBytes = new Uint8Array(
    rawBytes.subarray(blockStartByte, Math.min(rawBytes.length, blockStartByte + blockByteLength)),
  );

  const blastRadiusCoords: [number, number][] = [];
  const blockFlatStart = blockIndex * blockElements;
  const matrixBase = outerIndex * rows * cols;
  for (let i = 0; i < blockElements; i++) {
    const fIdx = blockFlatStart + i - matrixBase;
    if (fIdx >= 0 && fIdx < rows * cols) {
      blastRadiusCoords.push([Math.floor(fIdx / cols), fIdx % cols]);
    }
  }

  let decodedValue = 0;
  const fields: BlockField[] = [];
  const dv = new DataView(blockBytes.buffer, blockBytes.byteOffset, blockBytes.byteLength);

  if (blockElements === 1) {
    decodedValue = decodeTensorBytesToFloat32(blockBytes, upper, 1)[0] ?? 0;
    fields.push({
      id: 'scalar',
      name: `${upper} Scalar`,
      kind: 'raw_byte',
      byteOffsetInBlock: 0,
      bitLength: blockByteLength * 8,
      rawHex: bytesToHex(blockBytes),
      decodedValue,
      editable: true,
      affectsSingleElement: true,
      elementIndexInBlock: 0,
    });
  } else {
    const blockDecoded = dequantizeBlock(blockBytes, upper);
    decodedValue = blockDecoded[indexInBlock] ?? 0;

    if (upper === 'Q8_0') {
      const d = f16ToF32(dv.getUint16(0, true));
      const q = dv.getInt8(2 + indexInBlock);
      fields.push(
        {
          id: 'd',
          name: 'd (FP16 Block Scale)',
          kind: 'scale',
          byteOffsetInBlock: 0,
          bitLength: 16,
          rawHex: bytesToHex(blockBytes.subarray(0, 2)),
          decodedValue: d,
          editable: true,
          affectsSingleElement: false,
        },
        {
          id: `qs_${indexInBlock}`,
          name: `qs[${indexInBlock}] (int8 quant)`,
          kind: 'quant_i8',
          byteOffsetInBlock: 2 + indexInBlock,
          bitLength: 8,
          rawHex: bytesToHex(blockBytes.subarray(2 + indexInBlock, 3 + indexInBlock)),
          decodedValue: q,
          editable: true,
          affectsSingleElement: true,
          elementIndexInBlock: indexInBlock,
        },
      );
    } else if (upper === 'Q4_0') {
      const d = f16ToF32(dv.getUint16(0, true));
      const isHigh = indexInBlock >= 16;
      const bytePos = 2 + (indexInBlock % 16);
      const b = blockBytes[bytePos];
      const nibble = isHigh ? (b >>> 4) & 0x0f : b & 0x0f;
      fields.push(
        {
          id: 'd',
          name: 'd (FP16 Block Scale)',
          kind: 'scale',
          byteOffsetInBlock: 0,
          bitLength: 16,
          rawHex: bytesToHex(blockBytes.subarray(0, 2)),
          decodedValue: d,
          editable: true,
          affectsSingleElement: false,
        },
        {
          id: `qs_${indexInBlock}`,
          name: `qs[${indexInBlock}] (${isHigh ? 'high' : 'low'} 4-bit nibble)`,
          kind: 'nibble',
          byteOffsetInBlock: bytePos,
          bitOffsetInByte: isHigh ? 4 : 0,
          bitLength: 4,
          rawHex: `0x${nibble.toString(16).toUpperCase()}`,
          decodedValue: nibble,
          editable: true,
          affectsSingleElement: true,
          elementIndexInBlock: indexInBlock,
        },
      );
    } else if (upper === 'Q4_1') {
      const d = f16ToF32(dv.getUint16(0, true));
      const m = f16ToF32(dv.getUint16(2, true));
      const isHigh = indexInBlock >= 16;
      const bytePos = 4 + (indexInBlock % 16);
      const b = blockBytes[bytePos];
      const nibble = isHigh ? (b >>> 4) & 0x0f : b & 0x0f;
      fields.push(
        { id: 'd', name: 'd (FP16 Scale)', kind: 'scale', byteOffsetInBlock: 0, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(0, 2)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: 'm', name: 'm (FP16 Min)', kind: 'min', byteOffsetInBlock: 2, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(2, 4)), decodedValue: m, editable: true, affectsSingleElement: false },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (4-bit nibble)`, kind: 'nibble', byteOffsetInBlock: bytePos, bitOffsetInByte: isHigh ? 4 : 0, bitLength: 4, rawHex: `0x${nibble.toString(16).toUpperCase()}`, decodedValue: nibble, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
      );
    } else if (upper === 'Q4_K') {
      const d = f16ToF32(dv.getUint16(0, true));
      const dmin = f16ToF32(dv.getUint16(2, true));
      const scales = blockBytes.subarray(4, 16);
      const subBlock = Math.floor(indexInBlock / 32);
      const { sc, m } = getScaleMinK4(subBlock, scales);
      const group = Math.floor(indexInBlock / 64);
      const inGroup = indexInBlock % 64;
      const isHigh = inGroup >= 32;
      const bytePos = 16 + group * 32 + (inGroup % 32);
      const nibble = isHigh ? (blockBytes[bytePos] >>> 4) & 0x0f : blockBytes[bytePos] & 0x0f;
      fields.push(
        { id: 'd', name: 'd (Super-Block Scale)', kind: 'scale', byteOffsetInBlock: 0, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(0, 2)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: 'dmin', name: 'dmin (Super-Block Min)', kind: 'min', byteOffsetInBlock: 2, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(2, 4)), decodedValue: dmin, editable: true, affectsSingleElement: false },
        { id: `sub_sc_${subBlock}`, name: `scales[${subBlock}] (6-bit sub-scale)`, kind: 'scales_packed', byteOffsetInBlock: 4 + (subBlock < 4 ? subBlock : subBlock + 4), bitLength: 6, rawHex: `0x${sc.toString(16).toUpperCase()}`, decodedValue: sc, editable: true, affectsSingleElement: false },
        { id: `sub_m_${subBlock}`, name: `mins[${subBlock}] (6-bit sub-min)`, kind: 'scales_packed', byteOffsetInBlock: 4 + (subBlock < 4 ? subBlock + 4 : subBlock), bitLength: 6, rawHex: `0x${m.toString(16).toUpperCase()}`, decodedValue: m, editable: true, affectsSingleElement: false },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (${isHigh ? 'high' : 'low'} nibble)`, kind: 'nibble', byteOffsetInBlock: bytePos, bitOffsetInByte: isHigh ? 4 : 0, bitLength: 4, rawHex: `0x${nibble.toString(16).toUpperCase()}`, decodedValue: nibble, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
      );
    } else if (upper === 'Q6_K') {
      const d = f16ToF32(dv.getUint16(208, true));
      const subBlock = Math.floor(indexInBlock / 16);
      const sc = dv.getInt8(192 + subBlock);
      fields.push(
        { id: 'd', name: 'd (FP16 Super-Scale @208)', kind: 'scale', byteOffsetInBlock: 208, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(208, 210)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: `sc_${subBlock}`, name: `scales[${subBlock}] (i8 sub-scale, 16×16)`, kind: 'scales_packed', byteOffsetInBlock: 192 + subBlock, bitLength: 8, rawHex: bytesToHex(blockBytes.subarray(192 + subBlock, 193 + subBlock)), decodedValue: sc, editable: true, affectsSingleElement: false },
      );
    } else if (upper === 'MXFP4') {
      const scale = e8m0ToF32(blockBytes[0]);
      const isHigh = indexInBlock >= 16;
      const bytePos = 1 + (indexInBlock % 16);
      const nibble = isHigh ? (blockBytes[bytePos] >>> 4) & 0x0f : blockBytes[bytePos] & 0x0f;
      fields.push(
        { id: 'e8m0', name: 'e (E8M0 Shared Exp)', kind: 'scale', byteOffsetInBlock: 0, bitLength: 8, rawHex: bytesToHex(blockBytes.subarray(0, 1)), decodedValue: scale, editable: true, affectsSingleElement: false },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (E2M1 nibble)`, kind: 'nibble', byteOffsetInBlock: bytePos, bitOffsetInByte: isHigh ? 4 : 0, bitLength: 4, rawHex: `0x${nibble.toString(16).toUpperCase()}`, decodedValue: nibble, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
      );
    } else if (upper === 'NVFP4') {
      const sb = Math.floor(indexInBlock / 16);
      const inSb = indexInBlock % 16;
      const scale = ue4m3ToF32(blockBytes[sb]);
      const isHigh = inSb >= 8;
      const bytePos = 4 + sb * 8 + (inSb % 8);
      const nibble = isHigh ? (blockBytes[bytePos] >>> 4) & 0x0f : blockBytes[bytePos] & 0x0f;
      fields.push(
        { id: `d_${sb}`, name: `d[${sb}] (UE4M3 Sub-Scale)`, kind: 'scale', byteOffsetInBlock: sb, bitLength: 8, rawHex: bytesToHex(blockBytes.subarray(sb, sb + 1)), decodedValue: scale, editable: true, affectsSingleElement: false },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (E2M1 nibble)`, kind: 'nibble', byteOffsetInBlock: bytePos, bitOffsetInByte: isHigh ? 4 : 0, bitLength: 4, rawHex: `0x${nibble.toString(16).toUpperCase()}`, decodedValue: nibble, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
      );
    }
  }

  return {
    tensorName,
    dtype: upper,
    row: safeRow,
    col: safeCol,
    flatIndex,
    physicalByteOffset: tensorBaseOffset + blockStartByte,
    blockIndex,
    indexInBlock,
    blockElements,
    blockByteLength,
    blockBytes,
    blockBytesHex: bytesToHex(blockBytes.subarray(0, Math.min(blockBytes.length, 40))),
    decodedValue,
    fields,
    blastRadiusCoords,
  };
}

/**
 * Patch a single quantized block field with exact zero-bleed nibble isolation
 * or full blast-radius calculation for shared scales/mins.
 */
export function patchQuantizedBlockField(
  inspection: BlockInspectionResult,
  fieldId: string,
  newValue: number,
): {
  newBlockBytes: Uint8Array;
  beforeValues: Float32Array;
  afterValues: Float32Array;
  affectedCount: number;
  maxAbsDelta: number;
  hasNonFinite: boolean;
} {
  const upper = inspection.dtype.toUpperCase();
  const beforeValues = dequantizeBlock(inspection.blockBytes, upper);
  const next = new Uint8Array(inspection.blockBytes);
  const dv = new DataView(next.buffer);
  const field = inspection.fields.find((f) => f.id === fieldId);

  if (field) {
    if (field.kind === 'nibble') {
      const clamped = Math.max(0, Math.min(15, Math.round(newValue)));
      const b = next[field.byteOffsetInBlock];
      if (field.bitOffsetInByte === 4) {
        next[field.byteOffsetInBlock] = (b & 0x0f) | (clamped << 4);
      } else {
        next[field.byteOffsetInBlock] = (b & 0xf0) | clamped;
      }
    } else if (field.kind === 'quant_i8') {
      dv.setInt8(field.byteOffsetInBlock, Math.max(-128, Math.min(127, Math.round(newValue))));
    } else if (field.kind === 'scale' || field.kind === 'min') {
      if (field.bitLength === 16) {
        dv.setUint16(field.byteOffsetInBlock, f32ToF16(newValue), true);
      } else if (upper === 'MXFP4') {
        next[field.byteOffsetInBlock] = f32ToE8m0(newValue);
      } else if (upper === 'NVFP4') {
        next[field.byteOffsetInBlock] = f32ToUe4m3(newValue);
      }
    } else if (field.kind === 'scales_packed') {
      if (upper === 'Q4_K') {
        const scales = next.subarray(4, 16);
        const match = field.id.match(/sub_(sc|m)_(\d+)/);
        if (match) {
          const sb = parseInt(match[2], 10);
          const cur = getScaleMinK4(sb, scales);
          if (match[1] === 'sc') setScaleMinK4(sb, newValue, cur.m, scales);
          else setScaleMinK4(sb, cur.sc, newValue, scales);
        }
      } else if (upper === 'Q6_K') {
        dv.setInt8(field.byteOffsetInBlock, Math.max(-128, Math.min(127, Math.round(newValue))));
      }
    }
  }

  const afterValues = dequantizeBlock(next, upper);
  let affectedCount = 0;
  let maxAbsDelta = 0;
  let hasNonFinite = false;
  for (let i = 0; i < afterValues.length; i++) {
    if (!Number.isFinite(afterValues[i])) hasNonFinite = true;
    const diff = Math.abs(afterValues[i] - beforeValues[i]);
    if (diff > 0 || (Number.isNaN(afterValues[i]) !== Number.isNaN(beforeValues[i]))) {
      affectedCount++;
      if (Number.isFinite(diff) && diff > maxAbsDelta) maxAbsDelta = diff;
    }
  }

  return {
    newBlockBytes: next,
    beforeValues,
    afterValues,
    affectedCount,
    maxAbsDelta,
    hasNonFinite,
  };
}
