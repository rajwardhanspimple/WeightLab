import {
  BlockField,
  BlockInspectionResult,
  BlockQuantCertificate,
  GGMLType,
  getGGMLTypeSpec,
  getMatrixDims,
  IEEE754BitBreakdown,
  QuantCertificateSummary,
  ScaleSearchTier,
} from '../types';

export type { BlockQuantCertificate, QuantCertificateSummary, ScaleSearchTier };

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
  const exp = ((bits >>> 23) & 0xff) - 127 + 15;
  const mant = bits & 0x7fffff;
  if (exp < -10) return sign;
  if (exp >= 31) return sign | 0x7c00;

  // Round once, keeping every discarded bit even for subnormals. Adding
  // half a unit minus one plus the retained low bit breaks ties to even.
  const shift = exp <= 0 ? 14 - exp : 13;
  const significand = exp <= 0 ? mant | 0x800000 : mant;
  const bias = (1 << (shift - 1)) - 1 + ((significand >>> shift) & 1);
  const rounded = (significand + bias) >>> shift;
  // Addition carries naturally into the next exponent, including infinity.
  return sign | ((Math.max(0, exp) << 10) + rounded);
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

// The positive finite codes are ordered. Binary search avoids a full
// decode sweep per scalar and makes the retained low bit explicit at ties.
function nearestFp8(abs: number, values: Float32Array): number {
  let lo = 0, hi = values.length - 1;
  if (abs >= values[hi]) return hi;
  while (hi - lo > 1) {
    const mid = (lo + hi) >>> 1;
    if (values[mid] <= abs) lo = mid;
    else hi = mid;
  }
  const left = abs - values[lo], right = values[hi] - abs;
  return left === right ? lo + (lo & 1) : left < right ? lo : hi;
}

const E4M3_FINITE = Float32Array.from({length:127}, (_,i) => f8E4M3ToF32(i));
const E5M2_FINITE = Float32Array.from({length:124}, (_,i) => f8E5M2ToF32(i));

export function f32ToF8E4M3(val: number): number {
  if (Number.isNaN(val)) return 0x7f;
  const sign = val < 0 || Object.is(val, -0) ? 0x80 : 0;
  return sign | nearestFp8(Math.abs(val), E4M3_FINITE);
}

export function f8E5M2ToF32(byte: number): number {
  const s = (byte >>> 7) & 1;
  const e = (byte >>> 2) & 0x1f;
  const m = byte & 0x3;
  if (e === 31) return m === 0 ? (s ? -Infinity : Infinity) : NaN;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (m / 4);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + m / 4);
}

export function f32ToF8E5M2(val: number): number {
  if (Number.isNaN(val)) return 0x7f;
  const sign = val < 0 || Object.is(val, -0) ? 0x80 : 0;
  if (!Number.isFinite(val)) return sign | 0x7c;
  return sign | nearestFp8(Math.abs(val), E5M2_FINITE);
}

// Precomputed 256-entry UE4M3 micro-scale LUT for zero-allocation NVFP4 encoding & decoding.
// Every UE4M3 value (4-bit exponent, 3-bit mantissa) is exact in IEEE-754 Float32 and Float64.
const UE4M3_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const e = (i >>> 3) & 0xf;
  const m = i & 0x7;
  UE4M3_LUT[i] = e === 0 ? Math.pow(2, -6) * (m / 8) : Math.pow(2, e - 7) * (1 + m / 8);
}

/**
 * Decoded UE4M3 micro-scale value for a scale code (Phase 4 Lane A export).
 * NVFP4 scale codes are 0..127 (`f32ToUe4m3` never produces 127); the formula
 * depends only on the masked 4-bit exponent / 3-bit mantissa (low 7 bits).
 */
export function ue4m3Value(code: number): number {
  return UE4M3_LUT[code & 0xff];
}

const ue4m3ToF32 = ue4m3Value;

/**
 * Nearest UE4M3 scale code in 0..126 for `|val|` clamped to [0, 448],
 * breaking ties in favor of the smaller code. Uses a 7-step binary search
 * over the strictly increasing `UE4M3_LUT[0..126]`.
 */
export function f32ToUe4m3(val: number): number {
  const abs = Math.abs(val);
  if (!(abs > 0)) return 0;
  if (abs >= 448) return 126;
  let lo = 0;
  let hi = 126;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (UE4M3_LUT[mid] <= abs) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return abs - UE4M3_LUT[lo] <= UE4M3_LUT[hi] - abs ? lo : hi;
}

// Precomputed 256-entry E8M0 scale LUT (byte 255 is the NaN code).
const E8M0_LUT = new Float64Array(256);
for (let i = 0; i < 255; i++) {
  E8M0_LUT[i] = Math.pow(2, i - 127);
}
E8M0_LUT[255] = NaN;

/**
 * Decoded E8M0 scale value for a scale byte (Phase 4 Lane A export).
 * Byte 255 is the NaN code and decodes to NaN; valid MXFP4 scale bytes are 0..254.
 */
export function e8m0Value(byte: number): number {
  if ((byte & 0xff) === byte) return E8M0_LUT[byte];
  return Math.pow(2, byte - 127);
}

const e8m0ToF32 = e8m0Value;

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
  if (upper === 'F8_E5M2') {
    return new Uint8Array([f32ToF8E5M2(value)]);
  }
  if (upper === 'F64') {
    const out = new Uint8Array(8);
    new DataView(out.buffer).setFloat64(0, value, true);
    return out;
  }
  const finiteInt = Number.isFinite(value) ? Math.round(value) : 0;
  if (upper === 'I8') {
    const out = new Uint8Array(1);
    new DataView(out.buffer).setInt8(0, Math.max(-128, Math.min(127, finiteInt)));
    return out;
  }
  if (upper === 'U8' || upper === 'BOOL') {
    return new Uint8Array([Math.max(0, Math.min(255, finiteInt))]);
  }
  if (upper === 'I16') {
    const out = new Uint8Array(2);
    new DataView(out.buffer).setInt16(0, Math.max(-32768, Math.min(32767, finiteInt)), true);
    return out;
  }
  if (upper === 'U16') {
    const out = new Uint8Array(2);
    new DataView(out.buffer).setUint16(0, Math.max(0, Math.min(65535, finiteInt)), true);
    return out;
  }
  if (upper === 'I32') {
    const out = new Uint8Array(4);
    new DataView(out.buffer).setInt32(0, Math.max(-2147483648, Math.min(2147483647, finiteInt)), true);
    return out;
  }
  if (upper === 'U32') {
    const out = new Uint8Array(4);
    new DataView(out.buffer).setUint32(0, Math.max(0, Math.min(4294967295, finiteInt)), true);
    return out;
  }
  if (upper === 'I64') {
    const out = new Uint8Array(8);
    const safe = Number.isFinite(value) ? BigInt(Math.trunc(Math.max(-9007199254740991, Math.min(9007199254740991, Math.round(value))))) : 0n;
    new DataView(out.buffer).setBigInt64(0, safe, true);
    return out;
  }
  if (upper === 'U64') {
    const out = new Uint8Array(8);
    const safe = Number.isFinite(value) ? BigInt(Math.trunc(Math.max(0, Math.min(9007199254740991, Math.round(value))))) : 0n;
    new DataView(out.buffer).setBigUint64(0, safe, true);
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
  return dequantizeBlockInternal(block, dtype.toUpperCase());
}

function dequantizeBlockInternal(block: Uint8Array, upper: string, reusableOut?: Float32Array): Float32Array {
  const dv = new DataView(block.buffer, block.byteOffset, block.byteLength);

  if (upper === 'Q8_0') {
    const out = reusableOut && reusableOut.length >= 32 ? reusableOut : new Float32Array(32);
    const d = f16ToF32(dv.getUint16(0, true));
    for (let i = 0; i < 32; i++) {
      out[i] = dv.getInt8(2 + i) * d;
    }
    return out;
  }

  if (upper === 'Q8_1') {
    // 32 elems, 36 bytes: f16 d@0, f16 s@2, i8 qs[32]@4
    const out = reusableOut && reusableOut.length >= 32 ? reusableOut : new Float32Array(32);
    const d = f16ToF32(dv.getUint16(0, true));
    for (let i = 0; i < 32; i++) {
      out[i] = dv.getInt8(4 + i) * d;
    }
    return out;
  }

  if (upper === 'Q8_K') {
    // 256 elems, 292 bytes: f32 d@0, i8 qs[256]@4, i16 bsums[16]@260
    const out = reusableOut && reusableOut.length >= 256 ? reusableOut : new Float32Array(256);
    const d = dv.getFloat32(0, true);
    for (let i = 0; i < 256; i++) {
      out[i] = dv.getInt8(4 + i) * d;
    }
    return out;
  }

  if (upper === 'Q4_0') {
    const out = reusableOut && reusableOut.length >= 32 ? reusableOut : new Float32Array(32);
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
    const out = reusableOut && reusableOut.length >= 32 ? reusableOut : new Float32Array(32);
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
    const out = reusableOut && reusableOut.length >= 32 ? reusableOut : new Float32Array(32);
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
    const out = reusableOut && reusableOut.length >= 32 ? reusableOut : new Float32Array(32);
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
    const out = reusableOut && reusableOut.length >= 256 ? reusableOut : new Float32Array(256);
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
    const out = reusableOut && reusableOut.length >= 256 ? reusableOut : new Float32Array(256);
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
    const out = reusableOut && reusableOut.length >= 256 ? reusableOut : new Float32Array(256);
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
    const out = reusableOut && reusableOut.length >= 256 ? reusableOut : new Float32Array(256);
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
    const out = reusableOut && reusableOut.length >= 256 ? reusableOut : new Float32Array(256);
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
    const out = reusableOut && reusableOut.length >= 32 ? reusableOut : new Float32Array(32);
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
    const out = reusableOut && reusableOut.length >= 64 ? reusableOut : new Float32Array(64);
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

/**
 * E2M1 code (0..15) nearest to `v` at `scale` (Phase 4 Lane A export; the
 * body is the historical private `fp4E2M1Code` verbatim). Thresholds are the
 * midpoints between adjacent E2M1 magnitudes (0, .5, 1, 1.5, 2, 3, 4, 6);
 * magnitude index 7 is the saturated extremal level (|decoded| = 6*scale).
 * A non-positive `scale` yields magnitude index 0 (sign bit preserved).
 */
export function nearestE2M1Code(v: number, scale: number): number {
  const a = scale > 0 ? Math.abs(v) / scale : 0;
  const magIdx = a < 0.25 ? 0 : a < 0.75 ? 1 : a < 1.25 ? 2 : a < 1.75 ? 3 : a < 2.5 ? 4 : a < 3.5 ? 5 : a < 5.0 ? 6 : 7;
  return (v < 0 ? 8 : 0) + magIdx;
}

const E2M1_MAG_F64 = new Float64Array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);

/**
 * Branchless, division-free E2M1 code (0..15) using precomputed `invScale = 1 / scale`
 * for `scale > 0`. Matches `nearestE2M1Code(v, scale)` including NaN handling.
 */
function e2m1CodeWithInvScale(v: number, invScale: number): number {
  const a = Math.abs(v) * invScale;
  const magIdx =
    +!(a < 0.25) +
    +!(a < 0.75) +
    +!(a < 1.25) +
    +!(a < 1.75) +
    +!(a < 2.5) +
    +!(a < 3.5) +
    +!(a < 5.0);
  return (v < 0 ? 8 : 0) + magIdx;
}

/**
 * SSE of encoding `count` values at `offset` with E2M1 codes at `scale`
 * (in double precision, before f32 storage of decoded values).
 * Precomputes `invScale = 1 / scale` once per candidate and uses branchless
 * E2M1 bin classification to avoid per-element divisions and branch mispredicts.
 */
function fp4BlockSse(vals: Float32Array, offset: number, count: number, scale: number): number {
  const limit = offset + count <= vals.length ? offset + count : vals.length;
  if (!(scale > 0)) {
    // Zero scale decodes every value to 0; its SSE is the signal energy (not
    // Infinity), so an all-zero/tiny block keeps scale code 0 instead of
    // spuriously preferring code 1 with an equal SSE of 0 on zero input.
    let sse = 0;
    for (let idx = offset; idx < limit; idx++) {
      const v = vals[idx];
      sse += v * v;
    }
    return sse;
  }
  const invScale = 1 / scale;
  let sse = 0;
  for (let idx = offset; idx < limit; idx++) {
    const av = Math.abs(vals[idx]);
    const a = av * invScale;
    const magIdx =
      +!(a < 0.25) +
      +!(a < 0.75) +
      +!(a < 1.25) +
      +!(a < 1.75) +
      +!(a < 2.5) +
      +!(a < 3.5) +
      +!(a < 5.0);
    const err = E2M1_MAG_F64[magIdx] * scale - av;
    sse += err * err;
  }
  return sse;
}

interface Fp4ScaleSearchResult {
  scaleCode: number;
  /** Decoded scale value (E8M0 byte for MXFP4, UE4M3 code for NVFP4). */
  scaleValue: number;
  /** Minimum SSE over the evaluated candidate set (the chosen scale's SSE). */
  bestSse: number;
}

/** FP4 scale-search tier: `fast` (default, historical candidates) or `exhaustive` (all codes). */
// ScaleSearchTier is defined in ./types and re-exported above.

/**
 * Opt-in scale-search options for the FP4 paths (`quantizeBlock`,
 * `quantizeBlockWithCertificate`, `encodeFloat32ToTensorBytes[WithCertificates]`).
 * Omitted/`'fast'` is byte-identical to the historical behavior for every
 * dtype; non-FP4 dtypes ignore the tier entirely.
 */
export interface Fp4ScaleSearchOptions {
  scaleSearch?: ScaleSearchTier;
}

/** Alias kept for call-site ergonomics; identical to `Fp4ScaleSearchOptions`. */
export type ScaleSearchOptions = Fp4ScaleSearchOptions;

// Reusable scratch buffers for zero-allocation FP4 scale search & short-block padding.
const NVFP4_CAND_SCRATCH = new Int32Array(10);
const FP4_PAD32_SCRATCH = new Float32Array(32);
const FP4_PAD64_SCRATCH = new Float32Array(64);
const MXFP4_RESULT_SCRATCH: Fp4ScaleSearchResult = { scaleCode: 0, scaleValue: 0, bestSse: 0 };
const NVFP4_RESULTS_SCRATCH: [
  Fp4ScaleSearchResult,
  Fp4ScaleSearchResult,
  Fp4ScaleSearchResult,
  Fp4ScaleSearchResult,
] = [
  { scaleCode: 0, scaleValue: 0, bestSse: 0 },
  { scaleCode: 0, scaleValue: 0, bestSse: 0 },
  { scaleCode: 0, scaleValue: 0, bestSse: 0 },
  { scaleCode: 0, scaleValue: 0, bestSse: 0 },
];

/**
 * Options for `encodeFloat32ToTensorBytesWithCertificates`.
 * Extends `Fp4ScaleSearchOptions` with an opt-in `includeDecoded` flag that
 * returns the exact `values.length` round-tripped floats for block dtypes
 * without a trailing `decodeTensorBytesToFloat32` pass.
 */
export interface EncodeWithCertificatesOptions extends Fp4ScaleSearchOptions {
  includeDecoded?: boolean;
}

/**
 * MSE-optimal MXFP4 scale search shared by quantizeBlock and the certificate
 * APIs: start from the amax/6 E8M0 code, then try +/-1 code. Candidate order
 * and the strict `<` improvement test are load-bearing for byte parity —
 * ties keep the earlier candidate.
 *
 * Exhaustive tier (`scaleSearch: 'exhaustive'`): every E8M0 byte 0..254 in
 * ascending order (255 candidates; byte 255 is the NaN code and is never
 * evaluated). Strict `<` therefore resolves ties to the smallest code.
 */
function searchMXFP4ScaleInto(
  values: Float32Array,
  offset: number,
  out: Fp4ScaleSearchResult,
  options?: Fp4ScaleSearchOptions,
): Fp4ScaleSearchResult {
  if (options?.scaleSearch === 'exhaustive') {
    let bestE = 0;
    let bestSse = fp4BlockSse(values, offset, 32, E8M0_LUT[0]);
    for (let candE = 1; candE <= 254; candE++) {
      const sse = fp4BlockSse(values, offset, 32, E8M0_LUT[candE]);
      if (sse < bestSse) {
        bestSse = sse;
        bestE = candE;
      }
    }
    out.scaleCode = bestE;
    out.scaleValue = E8M0_LUT[bestE];
    out.bestSse = bestSse;
    return out;
  }
  const limit = offset + 32 <= values.length ? offset + 32 : values.length;
  let amax = 0;
  for (let idx = offset; idx < limit; idx++) {
    const v = values[idx];
    const av = v < 0 ? -v : v;
    if (av > amax) amax = av;
  }
  const baseE = f32ToE8m0(amax / 6);
  let bestE = baseE;
  let bestSse = fp4BlockSse(values, offset, 32, E8M0_LUT[baseE]);
  const minusE = baseE - 1;
  if (minusE >= 0) {
    const sse = fp4BlockSse(values, offset, 32, E8M0_LUT[minusE]);
    if (sse < bestSse) {
      bestSse = sse;
      bestE = minusE;
    }
  }
  const plusE = baseE + 1;
  if (plusE <= 254) {
    const sse = fp4BlockSse(values, offset, 32, E8M0_LUT[plusE]);
    if (sse < bestSse) {
      bestSse = sse;
      bestE = plusE;
    }
  }
  out.scaleCode = bestE;
  out.scaleValue = E8M0_LUT[bestE];
  out.bestSse = bestSse;
  return out;
}

function searchMXFP4Scale(values: Float32Array, options?: Fp4ScaleSearchOptions): Fp4ScaleSearchResult {
  const res: Fp4ScaleSearchResult = { scaleCode: 0, scaleValue: 0, bestSse: 0 };
  return searchMXFP4ScaleInto(values, 0, res, options);
}

/**
 * MSE-optimal NVFP4 scale search for one 16-value micro-block, shared by
 * quantizeBlock and the certificate APIs. Candidates in order: the amax/6
 * UE4M3 code, the amax/4 "four-over-six" candidate (max -> 4 instead of 6),
 * then baseCode +/-1..+/-4. Duplicates/out-of-range codes are skipped (in
 * evaluation order); strict `<` keeps ties on the earlier candidate.
 *
 * Exhaustive tier (`scaleSearch: 'exhaustive'`): every UE4M3 code 0..127 in
 * ascending order (128 candidates), except code 0 is skipped when the
 * micro-block is nonzero (amax > 0) — a zero scale decodes everything to 0,
 * and for nonzero input only the smallest nonzero code is allowed to win
 * that degenerate tie. An all-zero micro-block evaluates code 0 first and,
 * with every candidate at SSE 0, keeps it (strict `<`). Ties resolve to the
 * smallest evaluated code.
 */
function searchNVFP4SubblockScaleInto(
  values: Float32Array,
  offset: number,
  out: Fp4ScaleSearchResult,
  options?: Fp4ScaleSearchOptions,
): Fp4ScaleSearchResult {
  const limit = offset + 16 <= values.length ? offset + 16 : values.length;
  let amax = 0;
  for (let idx = offset; idx < limit; idx++) {
    const v = values[idx];
    const av = v < 0 ? -v : v;
    if (av > amax) amax = av;
  }
  if (options?.scaleSearch === 'exhaustive') {
    const startCode = amax === 0 ? 0 : 1;
    let bestCode = startCode;
    let bestSse = fp4BlockSse(values, offset, 16, UE4M3_LUT[startCode]);
    for (let cand = startCode + 1; cand <= 127; cand++) {
      const sse = fp4BlockSse(values, offset, 16, UE4M3_LUT[cand]);
      if (sse < bestSse) {
        bestSse = sse;
        bestCode = cand;
      }
    }
    out.scaleCode = bestCode;
    out.scaleValue = UE4M3_LUT[bestCode];
    out.bestSse = bestSse;
    return out;
  }
  const baseCode = f32ToUe4m3(amax / 6);
  let bestCode = baseCode;
  let bestSse = fp4BlockSse(values, offset, 16, UE4M3_LUT[baseCode]);

  // Populate deduplicated candidate codes into reusable scratch buffer in exact
  // evaluation order: four-over-six (amax/4), then baseCode +/-1..+/-4.
  // Because baseCode +/-1..+/-4 are pairwise distinct and distinct from baseCode,
  // only fourOverSix can collide with baseCode or baseCode +/-1..+/-4.
  let candCount = 0;
  const fourOverSix = f32ToUe4m3(amax / 4);
  if (fourOverSix !== baseCode) {
    NVFP4_CAND_SCRATCH[candCount++] = fourOverSix;
  }
  for (let delta = 1; delta <= 4; delta++) {
    const lo = baseCode - delta;
    if (lo >= 0 && lo !== fourOverSix) {
      NVFP4_CAND_SCRATCH[candCount++] = lo;
    }
    const hi = baseCode + delta;
    if (hi <= 127 && hi !== fourOverSix) {
      NVFP4_CAND_SCRATCH[candCount++] = hi;
    }
  }
  for (let c = 0; c < candCount; c++) {
    const cand = NVFP4_CAND_SCRATCH[c];
    const sse = fp4BlockSse(values, offset, 16, UE4M3_LUT[cand]);
    if (sse < bestSse) {
      bestSse = sse;
      bestCode = cand;
    }
  }
  out.scaleCode = bestCode;
  out.scaleValue = UE4M3_LUT[bestCode];
  out.bestSse = bestSse;
  return out;
}

/**
 * Direct-write MXFP4 block quantizer: writes 17 bytes into `out` at `byteOffset`,
 * populates `chosenOut`, and optionally writes the 32 dequantized Float32 values
 * into `deqOut` (matching `dequantizeBlock`).
 */
function quantizeMXFP4BlockInto(
  values: Float32Array,
  valOffset: number,
  out: Uint8Array,
  byteOffset: number,
  chosenOut: Fp4ScaleSearchResult,
  options?: Fp4ScaleSearchOptions,
  deqOut?: Float32Array,
  deqOffset = 0,
): void {
  let src = values;
  let srcOff = valOffset;
  if (valOffset + 32 > values.length) {
    FP4_PAD32_SCRATCH.fill(0);
    const len = Math.max(0, values.length - valOffset);
    for (let i = 0; i < len; i++) FP4_PAD32_SCRATCH[i] = values[valOffset + i];
    src = FP4_PAD32_SCRATCH;
    srcOff = 0;
  }
  searchMXFP4ScaleInto(src, srcOff, chosenOut, options);
  out[byteOffset] = chosenOut.scaleCode;
  const invScale = 1 / (chosenOut.scaleValue || 1);
  if (deqOut) {
    const decScale = chosenOut.scaleValue;
    for (let i = 0; i < 16; i++) {
      const lo = e2m1CodeWithInvScale(src[srcOff + i], invScale);
      const hi = e2m1CodeWithInvScale(src[srcOff + i + 16], invScale);
      out[byteOffset + 1 + i] = lo | (hi << 4);
      deqOut[deqOffset + i] = E2M1_TABLE[lo] * decScale;
      deqOut[deqOffset + i + 16] = E2M1_TABLE[hi] * decScale;
    }
  } else {
    for (let i = 0; i < 16; i++) {
      const lo = e2m1CodeWithInvScale(src[srcOff + i], invScale);
      const hi = e2m1CodeWithInvScale(src[srcOff + i + 16], invScale);
      out[byteOffset + 1 + i] = lo | (hi << 4);
    }
  }
}

/**
 * Direct-write NVFP4 block quantizer: writes 36 bytes into `out` at `byteOffset`,
 * populates the 4 `chosenOut` sub-block results, and optionally writes the 64
 * dequantized Float32 values into `deqOut` (matching `dequantizeBlock`).
 */
function quantizeNVFP4BlockInto(
  values: Float32Array,
  valOffset: number,
  out: Uint8Array,
  byteOffset: number,
  chosenOut: readonly [
    Fp4ScaleSearchResult,
    Fp4ScaleSearchResult,
    Fp4ScaleSearchResult,
    Fp4ScaleSearchResult,
  ],
  options?: Fp4ScaleSearchOptions,
  deqOut?: Float32Array,
  deqOffset = 0,
): void {
  let src = values;
  let srcOff = valOffset;
  if (valOffset + 64 > values.length) {
    FP4_PAD64_SCRATCH.fill(0);
    const len = Math.max(0, values.length - valOffset);
    for (let i = 0; i < len; i++) FP4_PAD64_SCRATCH[i] = values[valOffset + i];
    src = FP4_PAD64_SCRATCH;
    srcOff = 0;
  }
  for (let sb = 0; sb < 4; sb++) {
    const sbOff = sb * 16;
    const chosen = searchNVFP4SubblockScaleInto(src, srcOff + sbOff, chosenOut[sb], options);
    out[byteOffset + sb] = chosen.scaleCode;
    const invScale = 1 / (chosen.scaleValue || 1);
    const qBase = byteOffset + 4 + sb * 8;
    const vBase = srcOff + sbOff;
    if (deqOut) {
      const decScale = chosen.scaleValue;
      for (let i = 0; i < 8; i++) {
        const lo = e2m1CodeWithInvScale(src[vBase + i], invScale);
        const hi = e2m1CodeWithInvScale(src[vBase + i + 8], invScale);
        out[qBase + i] = lo | (hi << 4);
        deqOut[deqOffset + sbOff + i] = E2M1_TABLE[lo] * decScale;
        deqOut[deqOffset + sbOff + i + 8] = E2M1_TABLE[hi] * decScale;
      }
    } else {
      for (let i = 0; i < 8; i++) {
        const lo = e2m1CodeWithInvScale(src[vBase + i], invScale);
        const hi = e2m1CodeWithInvScale(src[vBase + i + 8], invScale);
        out[qBase + i] = lo | (hi << 4);
      }
    }
  }
}

/**
 * Quantize one canonical block. The optional third parameter selects the
 * FP4 scale-search tier (`scaleSearch: 'exhaustive'` evaluates every scale
 * code instead of the fast candidate set); the default (omitted/`'fast'`)
 * is byte-identical to the historical behavior for every dtype, and
 * non-FP4 dtypes ignore the tier entirely.
 */
export function quantizeBlock(
  values: Float32Array,
  dtype: string,
  options?: Fp4ScaleSearchOptions,
): Uint8Array {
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

  if (upper === 'Q8_1') {
    const out = new Uint8Array(36);
    const dv = new DataView(out.buffer);
    let amax = 0;
    for (let i = 0; i < 32; i++) amax = Math.max(amax, Math.abs(values[i] ?? 0));
    const d = amax / 127;
    const id = d !== 0 ? 1 / d : 0;
    dv.setUint16(0, f32ToF16(d), true);
    const realD = f16ToF32(dv.getUint16(0, true));
    let sumQ = 0;
    for (let i = 0; i < 32; i++) {
      const q = Math.max(-127, Math.min(127, Math.round((values[i] ?? 0) * id)));
      dv.setInt8(4 + i, q);
      sumQ += q;
    }
    dv.setUint16(2, f32ToF16(sumQ * realD), true);
    return out;
  }

  if (upper === 'Q8_K') {
    const out = new Uint8Array(292);
    const dv = new DataView(out.buffer);
    let amax = 0;
    for (let i = 0; i < 256; i++) amax = Math.max(amax, Math.abs(values[i] ?? 0));
    const d = amax / 127;
    const id = d !== 0 ? 1 / d : 0;
    dv.setFloat32(0, d, true);
    for (let sb = 0; sb < 16; sb++) {
      let bsum = 0;
      for (let j = 0; j < 16; j++) {
        const idx = sb * 16 + j;
        const q = Math.max(-127, Math.min(127, Math.round((values[idx] ?? 0) * id)));
        dv.setInt8(4 + idx, q);
        bsum += q;
      }
      dv.setInt16(260 + sb * 2, Math.max(-32768, Math.min(32767, bsum)), true);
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

  if (upper === 'Q5_1') {
    // 32 elems, 24 bytes: f16 d@0, f16 m@2, u32 qh@4, u8 qs[16]@8
    const out = new Uint8Array(24);
    const dv = new DataView(out.buffer);
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < 32; i++) {
      const v = values[i] ?? 0;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const d = (max - min) / 31;
    dv.setUint16(0, f32ToF16(d), true);
    dv.setUint16(2, f32ToF16(min), true);
    const realD = f16ToF32(dv.getUint16(0, true));
    const realMin = f16ToF32(dv.getUint16(2, true));
    const id = realD !== 0 ? 1 / realD : 0;
    let qh = 0;
    for (let i = 0; i < 16; i++) {
      const q0 = Math.min(31, Math.max(0, Math.round(((values[i] ?? 0) - realMin) * id)));
      const q1 = Math.min(31, Math.max(0, Math.round(((values[i + 16] ?? 0) - realMin) * id)));
      out[8 + i] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
      if (q0 & 0x10) qh |= 1 << i;
      if (q1 & 0x10) qh |= 1 << (i + 16);
    }
    dv.setUint32(4, qh >>> 0, true);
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

  if (upper === 'Q5_K') {
    // 256 elems, 176 bytes: f16 d@0, f16 dmin@2, u8 scales[12]@4, u8 qh[32]@16, u8 qs[128]@48
    const out = new Uint8Array(176);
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
      const sc = (maxV - minV) / 31;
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
    const qh = out.subarray(16, 48);
    const qs = out.subarray(48, 176);
    const realD = f16ToF32(dv.getUint16(0, true));
    const realDmin = f16ToF32(dv.getUint16(2, true));

    const qScales = new Uint8Array(8);
    const qMins = new Uint8Array(8);
    for (let sb = 0; sb < 8; sb++) {
      qScales[sb] = realD > 0 ? Math.min(63, Math.max(0, Math.round(subScales[sb] / realD))) : 0;
      qMins[sb] = realDmin > 0 ? Math.min(63, Math.max(0, Math.round(subMins[sb] / realDmin))) : 0;
      setScaleMinK4(sb, qScales[sb], qMins[sb], scales);
    }

    let u1 = 1;
    let u2 = 2;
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
        const q0 = d1 > 0 ? Math.min(31, Math.max(0, Math.round((v0 + m1) / d1))) : 0;
        const q1 = d2 > 0 ? Math.min(31, Math.max(0, Math.round((v1 + m2) / d2))) : 0;
        qs[group * 32 + l] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
        if (q0 & 0x10) qh[l] |= u1;
        if (q1 & 0x10) qh[l] |= u2;
      }
      u1 <<= 2;
      u2 <<= 2;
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

  // MSE-optimal block-scale search (ScaleSearch, MLSys 2026; NVIDIA ModelOpt MSE sweep):
  // amax/6 rounded to nearest representable scale is NOT SSE-optimal — a neighbouring
  // scale (incl. the max->4 "four-over-six" candidate) often truncates the outlier and
  // fits the remaining values better. Search nearby scale codes, keep the SSE winner.
  // The search lives in searchMXFP4Scale/searchNVFP4SubblockScale above so the
  // certificate APIs reuse the exact same candidate sets and tie-breaking.
  if (upper === 'MXFP4') {
    const out = new Uint8Array(17);
    quantizeMXFP4BlockInto(values, 0, out, 0, MXFP4_RESULT_SCRATCH, options);
    return out;
  }

  if (upper === 'NVFP4') {
    const out = new Uint8Array(36);
    quantizeNVFP4BlockInto(values, 0, out, 0, NVFP4_RESULTS_SCRATCH, options);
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
      const s = amax / 3;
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

  if (upper === 'Q2_K') {
    // 256 elems, 84 bytes: u8 scales[16]@0, u8 qs[64]@16, f16 d@80, f16 dmin@82
    const out = new Uint8Array(84);
    const dv = new DataView(out.buffer);
    const subScales = new Float32Array(16);
    const subMins = new Float32Array(16);
    let maxScale = 0;
    let maxMin = 0;

    for (let sb = 0; sb < 16; sb++) {
      let minV = 0;
      let maxV = 0;
      for (let i = 0; i < 16; i++) {
        const v = values[sb * 16 + i] ?? 0;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      const sc = (maxV - minV) / 3;
      const mn = -minV;
      subScales[sb] = sc;
      subMins[sb] = mn;
      if (sc > maxScale) maxScale = sc;
      if (mn > maxMin) maxMin = mn;
    }

    const d = maxScale / 15;
    const dmin = maxMin / 15;
    dv.setUint16(80, f32ToF16(d), true);
    dv.setUint16(82, f32ToF16(dmin), true);
    const realD = f16ToF32(dv.getUint16(80, true));
    const realDmin = f16ToF32(dv.getUint16(82, true));

    const scales = out.subarray(0, 16);
    const qs = out.subarray(16, 80);
    const qScales = new Uint8Array(16);
    const qMins = new Uint8Array(16);
    for (let sb = 0; sb < 16; sb++) {
      qScales[sb] = realD > 0 ? Math.min(15, Math.max(0, Math.round(subScales[sb] / realD))) : 0;
      qMins[sb] = realDmin > 0 ? Math.min(15, Math.max(0, Math.round(subMins[sb] / realDmin))) : 0;
      scales[sb] = (qScales[sb] & 0x0f) | ((qMins[sb] & 0x0f) << 4);
    }

    let inIdx = 0;
    let is = 0;
    for (let n = 0; n < 256; n += 128) {
      let shift = 0;
      const qBase = (n / 128) * 32;
      for (let j = 0; j < 4; j++) {
        const dl0 = realD * qScales[is];
        const ml0 = realDmin * qMins[is];
        is++;
        for (let l = 0; l < 16; l++) {
          const v = values[inIdx++] ?? 0;
          const q = dl0 > 0 ? Math.min(3, Math.max(0, Math.round((v + ml0) / dl0))) : 0;
          qs[qBase + l] |= (q & 3) << shift;
        }
        const dl1 = realD * qScales[is];
        const ml1 = realDmin * qMins[is];
        is++;
        for (let l = 0; l < 16; l++) {
          const v = values[inIdx++] ?? 0;
          const q = dl1 > 0 ? Math.min(3, Math.max(0, Math.round((v + ml1) / dl1))) : 0;
          qs[qBase + 16 + l] |= (q & 3) << shift;
        }
        shift += 2;
      }
    }
    return out;
  }

  return new Uint8Array(0);
}

/** Sorted distinct E2M1 levels; AdaRound neighbors are adjacent entries here. */
const E2M1_SORTED_LEVELS = [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6];

/** Result of `adaroundBlock` (Phase 4 AdaRound-lite). */
export interface AdaRoundBlockResult {
  /** Dequantized values after greedy flips (Float32Array, canonical block length). */
  quantized: Float32Array;
  /** Number of applied flips (one element moved by one ladder level each). */
  flips: number;
  /** `(q0 - w)^T C (q0 - w)` for the initial fast-tier RTN quantization. */
  weightedErrorBefore: number;
  /** `(q - w)^T C (q - w)` after flips, recomputed directly at the end. */
  weightedErrorAfter: number;
  /** FP4 scale code of the (fixed) fast search: MXFP4 block byte, or NVFP4 first micro-block code. */
  scaleCode?: number;
}

function nearestSortedE2M1LevelIndex(ratio: number): number {
  let best = 7;
  let bestErr = Infinity;
  for (let i = 0; i < E2M1_SORTED_LEVELS.length; i++) {
    const err = Math.abs((E2M1_SORTED_LEVELS[i] ?? 0) - ratio);
    if (err < bestErr) {
      bestErr = err;
      best = i;
    }
  }
  return best;
}

function weightedQuadraticError(e: Float64Array, c: Float64Array, n: number): number {
  let total = 0;
  for (let i = 0; i < n; i++) {
    let rowDot = 0;
    const rowOff = i * n;
    for (let j = 0; j < n; j++) rowDot += (c[rowOff + j] ?? 0) * (e[j] ?? 0);
    total += (e[i] ?? 0) * rowDot;
  }
  return total;
}

/**
 * AdaRound-lite: greedy adjacent-level rounding refinement of ONE canonical
 * FP4 block under a caller-supplied covariance, with the fast-tier scales
 * held fixed (Phase 4; scoped to MXFP4/NVFP4 only).
 *
 * Semantics:
 * - Baseline `q0` is the ordinary fast-tier `quantizeBlock` round-trip, so
 *   the chosen scales (one shared E8M0 scale for MXFP4, one UE4M3 scale per
 *   16-value micro-block for NVFP4) are fixed for the whole refinement.
 * - `covariance` is the `n x n` Gram over this block's `n` input values
 *   (row-major). It is symmetrized internally, so the objective is
 *   `(q - w)^T C_sym (q - w)`. A zero scale (NVFP4 micro-block code 0) makes
 *   every ladder level decode to 0, so those elements can never flip.
 * - Neighbors are defined on the sorted level ladder
 *   `[-6,-4,-3,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,3,4,6]` (the E2M1 code table
 *   order is not monotonic): a flip moves one element to an adjacent ladder
 *   level, across zero included.
 * - Each pass scans elements in order and immediately applies an element's
 *   best neighbor when the exact objective change
 *   `2*delta*(C e)_i + delta^2*C_ii` is strictly negative beyond a
 *   `1e-12 * max(1, |current|)` tolerance (incremental `C e` is maintained).
 *   Passes repeat until a pass applies no flip or `maxPasses` (default 4)
 *   is exhausted. Under identity covariance the objective is plain SSE and
 *   per-element nearest rounding at fixed scale is already optimal, so
 *   `flips` is 0 (the white-noise guard; Appendix C item 8).
 * - Honesty: flips only ever decrease error under the *supplied* covariance.
 *   Evaluating the result under a different (e.g. true) covariance may be
 *   worse than RTN — that is expected with a wrong covariance and is not
 *   hidden here. If f64 noise ever made the directly recomputed final error
 *   exceed the initial error, the baseline quantization is returned instead
 *   (`flips: 0`).
 *
 * @throws RangeError for non-FP4 dtypes, non-canonical block lengths
 *   (NVFP4: 64, MXFP4: 32 values), a covariance whose length is not `n*n`,
 *   non-finite values/covariance, or an invalid `maxPasses`.
 */
export function adaroundBlock(
  values: Float32Array,
  dtype: string,
  covariance: Float64Array,
  options?: { maxPasses?: number },
): AdaRoundBlockResult {
  const upper = dtype.toUpperCase();
  if (upper !== 'NVFP4' && upper !== 'MXFP4') {
    throw new RangeError(`adaroundBlock supports FP4 dtypes only (NVFP4/MXFP4); got "${dtype}"`);
  }
  const n = values.length;
  const canonical = upper === 'NVFP4' ? 64 : 32;
  if (n !== canonical) {
    throw new RangeError(`adaroundBlock expects a single ${upper} block of ${canonical} values; got ${n}`);
  }
  if (!covariance || covariance.length !== n * n) {
    throw new RangeError(
      `adaroundBlock covariance must be ${n}x${n} (${n * n} entries) for a ${n}-value block; got ${covariance?.length}`,
    );
  }
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(values[i] ?? NaN)) {
      throw new RangeError(`adaroundBlock values[${i}] must be finite`);
    }
  }
  for (let i = 0; i < covariance.length; i++) {
    if (!Number.isFinite(covariance[i] ?? NaN)) {
      throw new RangeError(`adaroundBlock covariance[${i}] must be finite`);
    }
  }
  const maxPassesRaw = options?.maxPasses ?? 4;
  if (!Number.isFinite(maxPassesRaw) || maxPassesRaw < 0) {
    throw new RangeError(`adaroundBlock maxPasses must be a finite non-negative number; got ${maxPassesRaw}`);
  }
  const maxPasses = Math.floor(maxPassesRaw);

  // Symmetrized copy: the objective uses C_sym regardless of input symmetry.
  const c = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      c[i * n + j] = ((covariance[i * n + j] ?? 0) + (covariance[j * n + i] ?? 0)) / 2;
    }
  }

  // Baseline: fast-tier bytes (fixed scales), dequantized. Scales are read
  // back from the encoded bytes so they describe the values actually used.
  const baseBytes = quantizeBlock(values, upper);
  const quantized = dequantizeBlock(baseBytes, upper);
  const scales = new Float64Array(n);
  let scaleCode: number | undefined;
  if (upper === 'MXFP4') {
    scaleCode = baseBytes[0] ?? 0;
    scales.fill(e8m0Value(scaleCode));
  } else {
    scaleCode = baseBytes[0] ?? 0;
    for (let sb = 0; sb < 4; sb++) {
      scales.fill(ue4m3Value(baseBytes[sb] ?? 0), sb * 16, sb * 16 + 16);
    }
  }

  const levelIndex = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const s = scales[i] ?? 0;
    levelIndex[i] = s > 0 ? nearestSortedE2M1LevelIndex((quantized[i] ?? 0) / s) : 7;
  }

  const e = new Float64Array(n);
  for (let i = 0; i < n; i++) e[i] = (quantized[i] ?? 0) - (values[i] ?? 0);
  const weightedErrorBefore = weightedQuadraticError(e, c, n);

  // Ce = C e, maintained incrementally across flips (delta on element i adds
  // delta * column i of the symmetrized C).
  const ce = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    const rowOff = i * n;
    for (let j = 0; j < n; j++) s += (c[rowOff + j] ?? 0) * (e[j] ?? 0);
    ce[i] = s;
  }

  let flips = 0;
  let current = weightedErrorBefore;
  for (let pass = 0; pass < maxPasses; pass++) {
    let flippedThisPass = 0;
    for (let i = 0; i < n; i++) {
      const s = scales[i] ?? 0;
      if (!(s > 0)) continue;
      const li = levelIndex[i] ?? 7;
      let bestIdx = -1;
      let bestDelta = Infinity;
      let bestQ = 0;
      let bestDq = 0;
      for (const dir of [-1, 1]) {
        const ni = li + dir;
        if (ni < 0 || ni >= E2M1_SORTED_LEVELS.length) continue;
        const candQ = Math.fround((E2M1_SORTED_LEVELS[ni] ?? 0) * s);
        const dq = candQ - (quantized[i] ?? 0);
        if (dq === 0) continue;
        const deltaObj = 2 * dq * (ce[i] ?? 0) + dq * dq * (c[i * n + i] ?? 0);
        if (deltaObj < bestDelta) {
          bestDelta = deltaObj;
          bestIdx = ni;
          bestQ = candQ;
          bestDq = dq;
        }
      }
      const tol = 1e-12 * Math.max(1, Math.abs(current));
      if (bestIdx >= 0 && bestDelta < -tol) {
        quantized[i] = bestQ;
        levelIndex[i] = bestIdx;
        e[i] = (e[i] ?? 0) + bestDq;
        for (let j = 0; j < n; j++) ce[j] = (ce[j] ?? 0) + bestDq * (c[j * n + i] ?? 0);
        current += bestDelta;
        flips++;
        flippedThisPass++;
      }
    }
    if (flippedThisPass === 0) break;
  }

  const weightedErrorAfter = weightedQuadraticError(e, c, n);
  if (weightedErrorAfter > weightedErrorBefore) {
    // Safety revert: never return a result worse (under the supplied C) than
    // the baseline — only reachable through f64 summation noise.
    return {
      quantized: dequantizeBlock(baseBytes, upper),
      flips: 0,
      weightedErrorBefore,
      weightedErrorAfter: weightedErrorBefore,
      scaleCode,
    };
  }
  return { quantized, flips, weightedErrorBefore, weightedErrorAfter, scaleCode };
}

/**
 * Per-block quantization certificate with an SSE error decomposition.
 *
 * Definitions (all energies are SSE sums over the block; `mse = totalSSE / n`):
 * - `deq = dequantizeBlock(quantizeBlock(orig))`, `totalSSE = Σ(orig − deq)²`
 *   over `blockElements` elements. Missing elements (input shorter than the
 *   canonical block) are treated as 0, mirroring quantizeBlock's `?? 0` and
 *   encodeFloat32ToTensorBytes' zero-padding of a final partial block;
 *   elements beyond the canonical block size are ignored by quantizeBlock.
 * - `clipCount`/`clipEnergy`: elements saturated at an extremal representable
 *   level whose original value lies strictly beyond the decoded value.
 *   - FP4 (MXFP4/NVFP4), per scale group (MXFP4: the whole 32-element block;
 *     NVFP4: each 16-element micro-block with its own UE4M3 scale): clipped
 *     iff the group's decoded scale `s` is > 0, `|orig| > 6*s`, and
 *     `|deq| == 6*s` (the saturated E2M1 ±6 level). A zero decoded scale
 *     (NVFP4 scale code 0) never counts as clipping — its error is scale
 *     quantization to zero, accounted in `roundEnergy`.
 *   - Other block dtypes: clipped iff `deq` attains the maximum of its
 *     contiguous clip group and `orig > deq`, or attains the group minimum
 *     and `orig < deq`. Clip groups are the quantization sub-blocks:
 *     32 elements for Q4_K/Q5_K, 16 for Q6_K/Q3_K/Q2_K, otherwise the whole
 *     block. A group whose decoded values are all equal has no extremal
 *     side, so nothing in it counts as clipped.
 *   `clipEnergy = Σ(deq − orig)²` over clipped elements only.
 * - `scaleEnergy` (FP4 only): `max(0, totalSSE − SSE_bestCandidateScale)`,
 *   where `SSE_bestCandidateScale` is the minimum SSE over the scale-search
 *   candidate set (summed per scale group for NVFP4) from
 *   searchMXFP4Scale/searchNVFP4SubblockScale. Because the chosen scale is
 *   the argmin of that same search, this is normally exactly 0; it is
 *   non-zero only if the dequantized bytes score worse than the search's
 *   best candidate (e.g. scale-code-0 fallback paths); residues at
 *   floating-point noise level (<= 1e-12 relative) are snapped to 0.
 *   Non-FP4 dtypes: 0. Under the exhaustive tier the candidate set is every
 *   scale code, so the best candidate is the global argmin and `scaleEnergy`
 *   is 0 by construction (modulo the same noise snap); the certificate
 *   reruns the search with the same tier that produced the bytes, so
 *   `scaleCode`/`scaleValue` always describe the written bytes.
 * - `searchTier` (FP4 exhaustive only): `'exhaustive'` when the bytes were
 *   produced by the exhaustive scale search. Absent for the default fast
 *   tier (whose certificates are shape-identical to the pre-Phase-4 ones).
 * - `roundEnergy = max(0, totalSSE − clipEnergy − scaleEnergy)` — the
 *   residual nearest-level rounding error (plus any clamped negative
 *   residual in degenerate cases), so the three energies sum to totalSSE
 *   whenever the clamp does not engage.
 * - `scaleValue`: MXFP4 — decoded E8M0 scale of the chosen scale byte;
 *   NVFP4 — decoded UE4M3 scale of the *first* 16-element micro-block
 *   (the remaining micro-blocks have their own scales, used internally for
 *   clipping/`scaleEnergy`); other dtypes — the block's `d` field read
 *   directly from the encoded bytes where that layout is trivial
 *   (f16 `d` for Q8_0/Q8_1/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K, f32 `d` for
 *   Q8_K, f16 `d` at its dtype-specific offset for Q6_K/Q3_K/Q2_K), else 0.
 *   For K-multi-scale dtypes this `d` is the super-block scale, not a
 *   per-sub-block effective scale.
 * - `scaleCode`: FP4 only — MXFP4's E8M0 scale byte, or NVFP4's first
 *   micro-block UE4M3 scale code. Absent for other dtypes.
 * - `dtype` is the normalized (upper-case) dtype name.
 */
// BlockQuantCertificate is defined in ./types and re-exported above.

/**
 * Aggregate per-block quantization certificates into a structured journal summary.
 * Returns `undefined` when no certificates are present (e.g., scalar dtypes or byte patches).
 */
export function summarizeQuantCertificates(
  certificates?: readonly BlockQuantCertificate[],
  meta?: { searchTier?: ScaleSearchTier; objective?: string; adaroundFlips?: number },
): QuantCertificateSummary | undefined {
  if (!certificates || certificates.length === 0) return undefined;
  let sse = 0;
  let elems = 0;
  let maxAbsErr = 0;
  let clipCount = 0;
  let inferredTier: ScaleSearchTier | undefined;
  for (const c of certificates) {
    sse += c.mse * c.blockElements;
    elems += c.blockElements;
    if (Number.isFinite(c.maxAbsError) && c.maxAbsError > maxAbsErr) {
      maxAbsErr = c.maxAbsError;
    }
    clipCount += c.clipCount;
    if (c.searchTier === 'exhaustive') inferredTier = 'exhaustive';
  }
  const summary: QuantCertificateSummary = {
    blocks: certificates.length,
    mseAgg: elems > 0 ? sse / elems : 0,
    maxAbsErr,
    clipCount,
  };
  const tier = meta?.searchTier ?? inferredTier;
  if (tier) summary.searchTier = tier;
  if (meta?.objective) summary.objective = meta.objective;
  if (meta?.adaroundFlips !== undefined) summary.adaroundFlips = meta.adaroundFlips;
  return summary;
}

function certificateClipGroupSize(upper: string, blockElements: number): number {
  if (upper === 'Q4_K' || upper === 'Q5_K') return 32;
  if (upper === 'Q6_K' || upper === 'Q3_K' || upper === 'Q2_K') return 16;
  return Math.max(1, blockElements);
}

/** Block `d` field read straight from encoded bytes (see BlockQuantCertificate docs). */
function trivialBlockScaleValue(bytes: Uint8Array, upper: string): number {
  try {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    switch (upper) {
      case 'Q8_0':
      case 'Q8_1':
      case 'Q4_0':
      case 'Q4_1':
      case 'Q5_0':
      case 'Q5_1':
      case 'Q4_K':
      case 'Q5_K':
        return bytes.byteLength >= 2 ? f16ToF32(dv.getUint16(0, true)) : 0;
      case 'Q8_K':
        return bytes.byteLength >= 4 ? dv.getFloat32(0, true) : 0;
      case 'Q6_K':
        return bytes.byteLength >= 210 ? f16ToF32(dv.getUint16(208, true)) : 0;
      case 'Q3_K':
        return bytes.byteLength >= 110 ? f16ToF32(dv.getUint16(108, true)) : 0;
      case 'Q2_K':
        return bytes.byteLength >= 84 ? f16ToF32(dv.getUint16(80, true)) : 0;
      default:
        return 0;
    }
  } catch {
    return 0;
  }
}

function buildBlockCertificate(
  orig: Float32Array,
  upper: string,
  bytes: Uint8Array,
  deq: Float32Array,
  blockIndex: number,
  blockElements: number,
  options?: Fp4ScaleSearchOptions,
  origOffset = 0,
  fp4Chosen?: {
    mx?: Fp4ScaleSearchResult;
    nv?: readonly Fp4ScaleSearchResult[];
  },
  deqOffset = 0,
): BlockQuantCertificate {
  const n = blockElements;
  const origInBounds = origOffset + n <= orig.length;
  const deqInBounds = deqOffset + n <= deq.length;
  let totalSse = 0;
  let maxAbsError = 0;
  if (origInBounds && deqInBounds) {
    for (let i = 0; i < n; i++) {
      const err = orig[origOffset + i] - deq[deqOffset + i];
      totalSse += err * err;
      const a = err < 0 ? -err : err;
      if (a > maxAbsError) maxAbsError = a;
    }
  } else {
    for (let i = 0; i < n; i++) {
      const err = (orig[origOffset + i] ?? 0) - (deq[deqOffset + i] ?? 0);
      totalSse += err * err;
      const a = err < 0 ? -err : err;
      if (a > maxAbsError) maxAbsError = a;
    }
  }

  // FP4 scale-search info: reuse chosen results from the quantization pass when
  // supplied so scale search executes once per block instead of twice.
  let fp4ScaleCode: number | undefined;
  let fp4ScaleValue = 0;
  let bestCandidateSse: number | null = null;
  let mxScale: number | null = null;
  let nvChosen: readonly Fp4ScaleSearchResult[] | null = null;
  if (upper === 'MXFP4') {
    const chosen = fp4Chosen?.mx ?? searchMXFP4Scale(orig, options);
    fp4ScaleCode = chosen.scaleCode;
    fp4ScaleValue = chosen.scaleValue;
    mxScale = chosen.scaleValue;
    bestCandidateSse = chosen.bestSse;
  } else if (upper === 'NVFP4') {
    if (fp4Chosen?.nv) {
      nvChosen = fp4Chosen.nv;
    } else {
      for (let sb = 0; sb < 4; sb++) {
        searchNVFP4SubblockScaleInto(orig, origOffset + sb * 16, NVFP4_RESULTS_SCRATCH[sb], options);
      }
      nvChosen = NVFP4_RESULTS_SCRATCH;
    }
    fp4ScaleCode = nvChosen[0].scaleCode;
    fp4ScaleValue = nvChosen[0].scaleValue;
    bestCandidateSse =
      nvChosen[0].bestSse + nvChosen[1].bestSse + nvChosen[2].bestSse + nvChosen[3].bestSse;
  }

  let clipCount = 0;
  let clipEnergy = 0;
  if (mxScale !== null) {
    if (mxScale > 0) {
      const extremal = 6 * mxScale;
      const tol = extremal * 1e-6;
      for (let i = 0; i < n; i++) {
        const o = origInBounds ? orig[origOffset + i] : (orig[origOffset + i] ?? 0);
        const d = deqInBounds ? deq[deqOffset + i] : (deq[deqOffset + i] ?? 0);
        const ao = o < 0 ? -o : o;
        if (ao > extremal) {
          const ad = d < 0 ? -d : d;
          if (Math.abs(ad - extremal) <= tol) {
            clipCount++;
            const err = d - o;
            clipEnergy += err * err;
          }
        }
      }
    }
  } else if (nvChosen !== null) {
    for (let sb = 0; sb < 4; sb++) {
      const scale = nvChosen[sb].scaleValue;
      if (!(scale > 0)) continue;
      const extremal = 6 * scale;
      const tol = extremal * 1e-6;
      const gStart = sb * 16;
      const gEnd = gStart + 16 < n ? gStart + 16 : n;
      for (let i = gStart; i < gEnd; i++) {
        const o = origInBounds ? orig[origOffset + i] : (orig[origOffset + i] ?? 0);
        const d = deqInBounds ? deq[deqOffset + i] : (deq[deqOffset + i] ?? 0);
        const ao = o < 0 ? -o : o;
        if (ao > extremal) {
          const ad = d < 0 ? -d : d;
          if (Math.abs(ad - extremal) <= tol) {
            clipCount++;
            const err = d - o;
            clipEnergy += err * err;
          }
        }
      }
    }
  } else {
    const groupSize = certificateClipGroupSize(upper, n);
    for (let gStart = 0; gStart < n; gStart += groupSize) {
      const gEnd = Math.min(n, gStart + groupSize);
      let gMin = Infinity;
      let gMax = -Infinity;
      for (let i = gStart; i < gEnd; i++) {
        const d = deqInBounds ? deq[deqOffset + i] : (deq[deqOffset + i] ?? 0);
        if (d < gMin) gMin = d;
        if (d > gMax) gMax = d;
      }
      const degenerate = !(gMax > gMin);
      if (!degenerate) {
        for (let i = gStart; i < gEnd; i++) {
          const o = origInBounds ? orig[origOffset + i] : (orig[origOffset + i] ?? 0);
          const d = deqInBounds ? deq[deqOffset + i] : (deq[deqOffset + i] ?? 0);
          if ((d === gMax && o > d) || (d === gMin && o < d)) {
            clipCount++;
            const err = d - o;
            clipEnergy += err * err;
          }
        }
      }
    }
  }

  let scaleEnergy = bestCandidateSse !== null ? Math.max(0, totalSse - bestCandidateSse) : 0;
  // The chosen scale is the search argmin, so any positive residue here is
  // floating-point summation-order noise between the per-group search SSE
  // and the whole-block dequantized SSE; snap it to 0 (roundEnergy absorbs it).
  if (scaleEnergy <= 1e-12 * Math.max(1, totalSse)) scaleEnergy = 0;
  const roundEnergy = Math.max(0, totalSse - clipEnergy - scaleEnergy);

  const scaleValue = fp4ScaleCode !== undefined ? fp4ScaleValue : trivialBlockScaleValue(bytes, upper);
  const mse = n > 0 ? totalSse / n : 0;
  const isExhaustive = options?.scaleSearch === 'exhaustive';
  if (fp4ScaleCode !== undefined) {
    return isExhaustive
      ? {
          dtype: upper,
          blockIndex,
          blockElements: n,
          scaleValue,
          mse,
          maxAbsError,
          clipCount,
          roundEnergy,
          clipEnergy,
          scaleEnergy,
          scaleCode: fp4ScaleCode,
          searchTier: 'exhaustive',
        }
      : {
          dtype: upper,
          blockIndex,
          blockElements: n,
          scaleValue,
          mse,
          maxAbsError,
          clipCount,
          roundEnergy,
          clipEnergy,
          scaleEnergy,
          scaleCode: fp4ScaleCode,
        };
  }
  return isExhaustive
    ? {
        dtype: upper,
        blockIndex,
        blockElements: n,
        scaleValue,
        mse,
        maxAbsError,
        clipCount,
        roundEnergy,
        clipEnergy,
        scaleEnergy,
        searchTier: 'exhaustive',
      }
    : {
        dtype: upper,
        blockIndex,
        blockElements: n,
        scaleValue,
        mse,
        maxAbsError,
        clipCount,
        roundEnergy,
        clipEnergy,
        scaleEnergy,
      };
}

const FP4_DEQ32_SCRATCH = new Float32Array(32);
const FP4_DEQ64_SCRATCH = new Float32Array(64);

function quantizeBlockWithCertificateAt(
  values: Float32Array,
  dtype: string,
  blockIndex: number,
  blockElements?: number,
  options?: Fp4ScaleSearchOptions,
  deqOut?: Float32Array,
): { bytes: Uint8Array; certificate: BlockQuantCertificate } {
  const upper = dtype.toUpperCase();
  if (upper === 'MXFP4') {
    const bytes = new Uint8Array(17);
    const deq = deqOut && deqOut.length >= 32 ? deqOut : FP4_DEQ32_SCRATCH;
    quantizeMXFP4BlockInto(values, 0, bytes, 0, MXFP4_RESULT_SCRATCH, options, deq, 0);
    const n = blockElements ?? 32;
    return {
      bytes,
      certificate: buildBlockCertificate(
        values,
        upper,
        bytes,
        deq,
        blockIndex,
        n,
        options,
        0,
        { mx: MXFP4_RESULT_SCRATCH },
        0,
      ),
    };
  }
  if (upper === 'NVFP4') {
    const bytes = new Uint8Array(36);
    const deq = deqOut && deqOut.length >= 64 ? deqOut : FP4_DEQ64_SCRATCH;
    quantizeNVFP4BlockInto(values, 0, bytes, 0, NVFP4_RESULTS_SCRATCH, options, deq, 0);
    const n = blockElements ?? 64;
    return {
      bytes,
      certificate: buildBlockCertificate(
        values,
        upper,
        bytes,
        deq,
        blockIndex,
        n,
        options,
        0,
        { nv: NVFP4_RESULTS_SCRATCH },
        0,
      ),
    };
  }
  const bytes = quantizeBlock(values, dtype, options);
  const deq = bytes.byteLength > 0 ? dequantizeBlockInternal(bytes, upper, deqOut) : new Float32Array(0);
  const n = blockElements ?? (deq.length > 0 ? deq.length : values.length);
  return { bytes, certificate: buildBlockCertificate(values, upper, bytes, deq, blockIndex, n, options) };
}

/**
 * Quantize one block exactly as `quantizeBlock` with the same options
 * (byte-identical output — NVFP4/MXFP4 reuse the shared scale-search
 * helpers, other dtypes call quantizeBlock directly; the default fast tier
 * is byte-identical to the legacy path) and attach a
 * `BlockQuantCertificate` describing the round-trip error decomposition.
 * The same options are threaded into both the byte-producing search and the
 * certificate's search rerun, so the certificate always describes the bytes
 * actually written. See BlockQuantCertificate for the precise definitions.
 * `blockIndex` is 0; `blockElements` is the canonical decoded block size
 * (missing inputs are zero-padded, as in quantizeBlock).
 */
export function quantizeBlockWithCertificate(
  values: Float32Array,
  dtype: string,
  options?: Fp4ScaleSearchOptions,
): { bytes: Uint8Array; certificate: BlockQuantCertificate } {
  return quantizeBlockWithCertificateAt(values, dtype.toUpperCase(), 0, undefined, options);
}

export const MAX_SAFE_DECODED_FLOATS = 4_194_304; // Recommended explicit preview window for giant multi-GB tensors

export function decodeTensorBytesToFloat32(
  rawBytes: Uint8Array,
  dtype: string,
  elementCount: number,
  maxElements = elementCount,
): Float32Array {
  if (rawBytes.byteLength === 0 || elementCount <= 0 || maxElements <= 0) {
    return new Float32Array(0);
  }
  const upper = dtype.toUpperCase();
  const bytesSpec = getDtypeSpecForName(upper);
  const maxDecodableFromBytes =
    bytesSpec.bytesPerBlock > 0 && bytesSpec.blockElements > 0
      ? Math.floor(rawBytes.byteLength / bytesSpec.bytesPerBlock) * bytesSpec.blockElements
      : 0;
  const safeCount = Math.max(0, Math.min(elementCount, maxElements, maxDecodableFromBytes));
  if (safeCount === 0) return new Float32Array(0);
  const out = new Float32Array(safeCount);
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

/**
 * Encode a whole tensor. The optional third parameter forwards the FP4
 * scale-search tier to the block path (`scaleSearch: 'exhaustive'`); the
 * default is byte-identical to the legacy encoder. Scalar dtypes ignore it.
 */
export function encodeFloat32ToTensorBytes(
  values: Float32Array,
  dtype: string,
  options?: Fp4ScaleSearchOptions,
): Uint8Array {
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
  if (upper === 'F8_E5M2') {
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = f32ToF8E5M2(values[i]);
    return out;
  }
  if (upper === 'I8') {
    const out = new Uint8Array(n);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) {
      const v = Number.isFinite(values[i]) ? Math.round(values[i]) : 0;
      dv.setInt8(i, Math.max(-128, Math.min(127, v)));
    }
    return out;
  }
  if (upper === 'U8' || upper === 'BOOL') {
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const v = Number.isFinite(values[i]) ? Math.round(values[i]) : 0;
      out[i] = Math.max(0, Math.min(255, v));
    }
    return out;
  }
  if (upper === 'I16') {
    const out = new Uint8Array(n * 2);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) {
      const v = Number.isFinite(values[i]) ? Math.round(values[i]) : 0;
      dv.setInt16(i * 2, Math.max(-32768, Math.min(32767, v)), true);
    }
    return out;
  }
  if (upper === 'U16') {
    const out = new Uint8Array(n * 2);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) {
      const v = Number.isFinite(values[i]) ? Math.round(values[i]) : 0;
      dv.setUint16(i * 2, Math.max(0, Math.min(65535, v)), true);
    }
    return out;
  }
  if (upper === 'I32') {
    const out = new Uint8Array(n * 4);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) {
      const v = Number.isFinite(values[i]) ? Math.round(values[i]) : 0;
      dv.setInt32(i * 4, Math.max(-2147483648, Math.min(2147483647, v)), true);
    }
    return out;
  }
  if (upper === 'U32') {
    const out = new Uint8Array(n * 4);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) {
      const v = Number.isFinite(values[i]) ? Math.round(values[i]) : 0;
      dv.setUint32(i * 4, Math.max(0, Math.min(4294967295, v)), true);
    }
    return out;
  }
  if (upper === 'I64') {
    const out = new Uint8Array(n * 8);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) {
      const safe = Number.isFinite(values[i])
        ? BigInt(Math.trunc(Math.max(-9007199254740991, Math.min(9007199254740991, Math.round(values[i])))))
        : 0n;
      dv.setBigInt64(i * 8, safe, true);
    }
    return out;
  }
  if (upper === 'U64') {
    const out = new Uint8Array(n * 8);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < n; i++) {
      const safe = Number.isFinite(values[i])
        ? BigInt(Math.trunc(Math.max(0, Math.min(9007199254740991, Math.round(values[i])))))
        : 0n;
      dv.setBigUint64(i * 8, safe, true);
    }
    return out;
  }

  const info = getSpecByName(upper).spec;
  if (info) {
    const nBlocks = Math.ceil(n / info.blockElements);
    const out = new Uint8Array(nBlocks * info.bytesPerBlock);
    if (upper === 'NVFP4') {
      for (let b = 0; b < nBlocks; b++) {
        quantizeNVFP4BlockInto(values, b * 64, out, b * 36, NVFP4_RESULTS_SCRATCH, options);
      }
      return out;
    }
    if (upper === 'MXFP4') {
      for (let b = 0; b < nBlocks; b++) {
        quantizeMXFP4BlockInto(values, b * 32, out, b * 17, MXFP4_RESULT_SCRATCH, options);
      }
      return out;
    }
    const chunk = new Float32Array(info.blockElements);
    for (let b = 0; b < nBlocks; b++) {
      chunk.fill(0);
      const start = b * info.blockElements;
      const len = Math.min(info.blockElements, n - start);
      for (let i = 0; i < len; i++) chunk[i] = values[start + i];
      const encoded = quantizeBlock(chunk, upper, options);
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

/**
 * Tensor-level counterpart of `encodeFloat32ToTensorBytes` with per-block
 * certificates. Chunking and zero-padding of a final partial block are
 * identical to the legacy encoder (via getSpecByName), and the returned
 * bytes are byte-identical to `encodeFloat32ToTensorBytes` with the same
 * options (default fast tier = legacy bytes). The tier is threaded into
 * both the per-block encode and the certificate's chosen scales.
 *
 * Certificates are produced only for block dtypes the legacy encoder chunks
 * into blocks (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/MXFP4/NVFP4).
 * For scalar dtypes (F32/F16/BF16/F64/F8/I8/U8/I16/... — and any dtype the
 * legacy encoder falls back to F32 bytes for, including Q8_1/Q8_K), the
 * bytes come from the legacy encoder unchanged and `certificates` is [].
 * Each certificate's `blockElements` is the padded block size and its
 * `blockIndex` is the chunk index, so a final partial block's certificate
 * covers the zero-padded chunk exactly as encoded.
 */
export function encodeFloat32ToTensorBytesWithCertificates(
  values: Float32Array,
  dtype: string,
  options?: EncodeWithCertificatesOptions,
): { bytes: Uint8Array; certificates: BlockQuantCertificate[]; decoded?: Float32Array } {
  const upper = dtype.toUpperCase();
  const info = getSpecByName(upper).spec;
  if (!info) {
    return { bytes: encodeFloat32ToTensorBytes(values, dtype, options), certificates: [] };
  }
  const n = values.length;
  const nBlocks = Math.ceil(n / info.blockElements);
  const out = new Uint8Array(nBlocks * info.bytesPerBlock);
  const decoded = options?.includeDecoded ? new Float32Array(n) : undefined;
  if (upper === 'NVFP4') {
    const certificates = new Array<BlockQuantCertificate>(nBlocks);
    const deqScratch = new Float32Array(64);
    const chosenWrapper = { nv: NVFP4_RESULTS_SCRATCH };
    for (let b = 0; b < nBlocks; b++) {
      const start = b * 64;
      const len = Math.min(64, n - start);
      const directDecode = decoded !== undefined && len === 64;
      const targetDeq = directDecode ? decoded : deqScratch;
      const targetDeqOffset = directDecode ? start : 0;
      quantizeNVFP4BlockInto(
        values,
        start,
        out,
        b * 36,
        NVFP4_RESULTS_SCRATCH,
        options,
        targetDeq,
        targetDeqOffset,
      );
      certificates[b] = buildBlockCertificate(
        values,
        upper,
        out,
        targetDeq,
        b,
        64,
        options,
        start,
        chosenWrapper,
        targetDeqOffset,
      );
      if (decoded !== undefined && !directDecode) {
        for (let i = 0; i < len; i++) decoded[start + i] = deqScratch[i];
      }
    }
    return decoded !== undefined ? { bytes: out, certificates, decoded } : { bytes: out, certificates };
  }
  if (upper === 'MXFP4') {
    const certificates = new Array<BlockQuantCertificate>(nBlocks);
    const deqScratch = new Float32Array(32);
    const chosenWrapper = { mx: MXFP4_RESULT_SCRATCH };
    for (let b = 0; b < nBlocks; b++) {
      const start = b * 32;
      const len = Math.min(32, n - start);
      const directDecode = decoded !== undefined && len === 32;
      const targetDeq = directDecode ? decoded : deqScratch;
      const targetDeqOffset = directDecode ? start : 0;
      quantizeMXFP4BlockInto(
        values,
        start,
        out,
        b * 17,
        MXFP4_RESULT_SCRATCH,
        options,
        targetDeq,
        targetDeqOffset,
      );
      certificates[b] = buildBlockCertificate(
        values,
        upper,
        out,
        targetDeq,
        b,
        32,
        options,
        start,
        chosenWrapper,
        targetDeqOffset,
      );
      if (decoded !== undefined && !directDecode) {
        for (let i = 0; i < len; i++) decoded[start + i] = deqScratch[i];
      }
    }
    return decoded !== undefined ? { bytes: out, certificates, decoded } : { bytes: out, certificates };
  }
  const certificates = new Array<BlockQuantCertificate>(nBlocks);
  const chunk = new Float32Array(info.blockElements);
  const deqBuf = new Float32Array(info.blockElements);
  for (let b = 0; b < nBlocks; b++) {
    const start = b * info.blockElements;
    const len = Math.min(info.blockElements, n - start);
    if (len < info.blockElements) chunk.fill(0, len);
    for (let i = 0; i < len; i++) chunk[i] = values[start + i];
    const { bytes: encoded, certificate } = quantizeBlockWithCertificateAt(
      chunk,
      upper,
      b,
      info.blockElements,
      options,
      deqBuf,
    );
    out.set(encoded, b * info.bytesPerBlock);
    if (decoded !== undefined) {
      for (let i = 0; i < len; i++) decoded[start + i] = deqBuf[i];
    }
    certificates[b] = certificate;
  }
  return decoded !== undefined ? { bytes: out, certificates, decoded } : { bytes: out, certificates };
}

const dtypeSpecByNameCache = new Map<string, ReturnType<typeof getGGMLTypeSpec>>();

export function getDtypeSpecForName(dtype: string) {
  const upper = dtype.toUpperCase();
  const cached = dtypeSpecByNameCache.get(upper);
  if (cached) return cached;
  const byGGML = Object.values(GGMLType).filter((v) => typeof v === 'number') as number[];
  for (const id of byGGML) {
    const s = getGGMLTypeSpec(id);
    if (s.name === upper) {
      dtypeSpecByNameCache.set(upper, s);
      return s;
    }
  }
  const fallback = {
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
  dtypeSpecByNameCache.set(upper, fallback);
  return fallback;
}

/** Exact complete own stored block for a declared physical matrix coordinate; no clipping or nearest-byte fallback. */
export function isWideSourceScalar(dtype:string){return ["F64","I32","U32","I64","U64"].includes(dtype.toUpperCase());}
/** Exact selected supported wider scalar from complete own raw bytes, independent of Float32 preview. */
export function exactWideScalarLabel(dtype:string,bytes:Uint8Array):{label:string;finite:boolean;numeric:number}|null{
 const dt=dtype.toUpperCase(),need=dt==="I32"||dt==="U32"?4:8;if(!isWideSourceScalar(dt)||bytes.length<need)return null;const d=new DataView(bytes.buffer,bytes.byteOffset,need);
 if(dt==="I64"||dt==="U64"){const value=dt==="I64"?d.getBigInt64(0,true):d.getBigUint64(0,true);return {label:value.toString(),finite:true,numeric:Number(value)};}
 const n=dt==="F64"?d.getFloat64(0,true):dt==="I32"?d.getInt32(0,true):d.getUint32(0,true);
 return {label:Object.is(n,-0)?"-0":String(n),finite:Number.isFinite(n),numeric:n};
}
export function storedBlockAddress(logicalShape:number[],dtype:string,row:number,col:number,outerIndex:number,rawLength:number){
 const {rows,cols,outerDims}=getMatrixDims(logicalShape),outer=outerDims.reduce((a,b)=>a*b,1),spec=getDtypeSpecForName(dtype);
 if(![row,col,outerIndex,rawLength,rows,cols,outer].every(Number.isSafeInteger)||row<0||row>=rows||col<0||col>=cols||outerIndex<0||outerIndex>=outer||rawLength<0||spec.blockElements<=0||spec.bytesPerBlock<=0)return null;
 const flatIndex=(outerIndex*rows+row)*cols+col,blockIndex=Math.floor(flatIndex/spec.blockElements),blockStartByte=blockIndex*spec.bytesPerBlock,blockEndByte=blockStartByte+spec.bytesPerBlock;
 if(!Number.isSafeInteger(flatIndex)||!Number.isSafeInteger(blockEndByte)||blockEndByte>rawLength)return null;
 return {flatIndex,blockIndex,indexInBlock:flatIndex%spec.blockElements,blockStartByte,blockEndByte,blockElements:spec.blockElements,blockByteLength:spec.bytesPerBlock};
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
  const {rows,cols}=getMatrixDims(logicalShape),safeRow=row,safeCol=col;
  const address=storedBlockAddress(logicalShape,upper,row,col,outerIndex,rawBytes.length);
  if(!address)throw new RangeError("Selected coordinate has no complete own stored block");
  const {flatIndex,blockElements,blockByteLength,blockIndex,indexInBlock,blockStartByte,blockEndByte}=address;
  const blockBytes=new Uint8Array(rawBytes.subarray(blockStartByte,blockEndByte));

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
    } else if (upper === 'Q8_1') {
      const d = f16ToF32(dv.getUint16(0, true));
      const s = f16ToF32(dv.getUint16(2, true));
      const q = dv.getInt8(4 + indexInBlock);
      fields.push(
        { id: 'd', name: 'd (FP16 Block Scale)', kind: 'scale', byteOffsetInBlock: 0, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(0, 2)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: 's', name: 's (FP16 Weighted Sum)', kind: 'min', byteOffsetInBlock: 2, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(2, 4)), decodedValue: s, editable: true, affectsSingleElement: false },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (int8 quant)`, kind: 'quant_i8', byteOffsetInBlock: 4 + indexInBlock, bitLength: 8, rawHex: bytesToHex(blockBytes.subarray(4 + indexInBlock, 5 + indexInBlock)), decodedValue: q, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
      );
    } else if (upper === 'Q8_K') {
      const d = dv.getFloat32(0, true);
      const q = dv.getInt8(4 + indexInBlock);
      fields.push(
        { id: 'd', name: 'd (FP32 Super-Scale)', kind: 'scale', byteOffsetInBlock: 0, bitLength: 32, rawHex: bytesToHex(blockBytes.subarray(0, 4)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (int8 quant)`, kind: 'quant_i8', byteOffsetInBlock: 4 + indexInBlock, bitLength: 8, rawHex: bytesToHex(blockBytes.subarray(4 + indexInBlock, 5 + indexInBlock)), decodedValue: q, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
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
    } else if (upper === 'Q5_0') {
      const d = f16ToF32(dv.getUint16(0, true));
      const qh = dv.getUint32(2, true);
      const isHigh = indexInBlock >= 16;
      const bytePos = 6 + (indexInBlock % 16);
      const nibble = isHigh ? (blockBytes[bytePos] >>> 4) & 0x0f : blockBytes[bytePos] & 0x0f;
      const hiBit = (qh >>> indexInBlock) & 1;
      fields.push(
        { id: 'd', name: 'd (FP16 Scale)', kind: 'scale', byteOffsetInBlock: 0, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(0, 2)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: `qh_${indexInBlock}`, name: `qh[${indexInBlock}] (high 5th bit)`, kind: 'high_bits', byteOffsetInBlock: 2 + Math.floor(indexInBlock / 8), bitOffsetInByte: indexInBlock % 8, bitLength: 1, rawHex: `0x${hiBit}`, decodedValue: hiBit, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (low 4-bit nibble)`, kind: 'nibble', byteOffsetInBlock: bytePos, bitOffsetInByte: isHigh ? 4 : 0, bitLength: 4, rawHex: `0x${nibble.toString(16).toUpperCase()}`, decodedValue: nibble, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
      );
    } else if (upper === 'Q5_1') {
      const d = f16ToF32(dv.getUint16(0, true));
      const m = f16ToF32(dv.getUint16(2, true));
      const qh = dv.getUint32(4, true);
      const isHigh = indexInBlock >= 16;
      const bytePos = 8 + (indexInBlock % 16);
      const nibble = isHigh ? (blockBytes[bytePos] >>> 4) & 0x0f : blockBytes[bytePos] & 0x0f;
      const hiBit = (qh >>> indexInBlock) & 1;
      fields.push(
        { id: 'd', name: 'd (FP16 Scale)', kind: 'scale', byteOffsetInBlock: 0, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(0, 2)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: 'm', name: 'm (FP16 Min)', kind: 'min', byteOffsetInBlock: 2, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(2, 4)), decodedValue: m, editable: true, affectsSingleElement: false },
        { id: `qh_${indexInBlock}`, name: `qh[${indexInBlock}] (high 5th bit)`, kind: 'high_bits', byteOffsetInBlock: 4 + Math.floor(indexInBlock / 8), bitOffsetInByte: indexInBlock % 8, bitLength: 1, rawHex: `0x${hiBit}`, decodedValue: hiBit, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (low 4-bit nibble)`, kind: 'nibble', byteOffsetInBlock: bytePos, bitOffsetInByte: isHigh ? 4 : 0, bitLength: 4, rawHex: `0x${nibble.toString(16).toUpperCase()}`, decodedValue: nibble, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
      );
    } else if (upper === 'Q2_K') {
      // scales[16]@0, qs[64]@16, f16 d@80, f16 dmin@82
      const d = f16ToF32(dv.getUint16(80, true));
      const dmin = f16ToF32(dv.getUint16(82, true));
      const subBlock = Math.floor(indexInBlock / 16);
      const scByte = blockBytes[subBlock];
      const sc = scByte & 0x0f;
      const mn = (scByte >>> 4) & 0x0f;
      const half = Math.floor(indexInBlock / 128);
      const inHalf = indexInBlock % 128;
      const j = Math.floor(inHalf / 32);
      const in32 = inHalf % 32;
      const qBytePos = 16 + half * 32 + in32;
      const shift = j * 2;
      const q2 = (blockBytes[qBytePos] >>> shift) & 3;
      fields.push(
        { id: 'd', name: 'd (FP16 Super-Scale @80)', kind: 'scale', byteOffsetInBlock: 80, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(80, 82)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: 'dmin', name: 'dmin (FP16 Super-Min @82)', kind: 'min', byteOffsetInBlock: 82, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(82, 84)), decodedValue: dmin, editable: true, affectsSingleElement: false },
        { id: `sub_sc_${subBlock}`, name: `scales[${subBlock}].sc (4-bit sub-scale)`, kind: 'scales_packed', byteOffsetInBlock: subBlock, bitOffsetInByte: 0, bitLength: 4, rawHex: `0x${sc.toString(16).toUpperCase()}`, decodedValue: sc, editable: true, affectsSingleElement: false },
        { id: `sub_m_${subBlock}`, name: `scales[${subBlock}].m (4-bit sub-min)`, kind: 'scales_packed', byteOffsetInBlock: subBlock, bitOffsetInByte: 4, bitLength: 4, rawHex: `0x${mn.toString(16).toUpperCase()}`, decodedValue: mn, editable: true, affectsSingleElement: false },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (2-bit quant)`, kind: 'nibble', byteOffsetInBlock: qBytePos, bitOffsetInByte: shift, bitLength: 2, rawHex: `0x${q2}`, decodedValue: q2, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
      );
    } else if (upper === 'Q3_K') {
      // hmask[32]@0, qs[64]@32, scales[12]@96, f16 d@108
      const d = f16ToF32(dv.getUint16(108, true));
      const half = Math.floor(indexInBlock / 128);
      const inHalf = indexInBlock % 128;
      const j = Math.floor(inHalf / 32);
      const in32 = inHalf % 32;
      const qBytePos = 32 + half * 32 + in32;
      const shift = j * 2;
      const q2 = (blockBytes[qBytePos] >>> shift) & 3;
      const hmaskBit = half * 4 + j;
      const hmaskVal = (blockBytes[in32] >>> hmaskBit) & 1;
      fields.push(
        { id: 'd', name: 'd (FP16 Super-Scale @108)', kind: 'scale', byteOffsetInBlock: 108, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(108, 110)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: `qh_${indexInBlock}`, name: `hmask[${in32}].b${hmaskBit} (high 3rd bit)`, kind: 'high_bits', byteOffsetInBlock: in32, bitOffsetInByte: hmaskBit, bitLength: 1, rawHex: `0x${hmaskVal}`, decodedValue: hmaskVal, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (low 2-bit quant)`, kind: 'nibble', byteOffsetInBlock: qBytePos, bitOffsetInByte: shift, bitLength: 2, rawHex: `0x${q2}`, decodedValue: q2, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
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
    } else if (upper === 'Q5_K') {
      // f16 d@0, f16 dmin@2, scales[12]@4, qh[32]@16, qs[128]@48
      const d = f16ToF32(dv.getUint16(0, true));
      const dmin = f16ToF32(dv.getUint16(2, true));
      const scales = blockBytes.subarray(4, 16);
      const subBlock = Math.floor(indexInBlock / 32);
      const { sc, m } = getScaleMinK4(subBlock, scales);
      const group = Math.floor(indexInBlock / 64);
      const inGroup = indexInBlock % 64;
      const isHigh = inGroup >= 32;
      const l = inGroup % 32;
      const bytePos = 48 + group * 32 + l;
      const nibble = isHigh ? (blockBytes[bytePos] >>> 4) & 0x0f : blockBytes[bytePos] & 0x0f;
      const qhBit = group * 2 + (isHigh ? 1 : 0);
      const hiBit = (blockBytes[16 + l] >>> qhBit) & 1;
      fields.push(
        { id: 'd', name: 'd (Super-Block Scale)', kind: 'scale', byteOffsetInBlock: 0, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(0, 2)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: 'dmin', name: 'dmin (Super-Block Min)', kind: 'min', byteOffsetInBlock: 2, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(2, 4)), decodedValue: dmin, editable: true, affectsSingleElement: false },
        { id: `sub_sc_${subBlock}`, name: `scales[${subBlock}] (6-bit sub-scale)`, kind: 'scales_packed', byteOffsetInBlock: 4 + (subBlock < 4 ? subBlock : subBlock + 4), bitLength: 6, rawHex: `0x${sc.toString(16).toUpperCase()}`, decodedValue: sc, editable: true, affectsSingleElement: false },
        { id: `sub_m_${subBlock}`, name: `mins[${subBlock}] (6-bit sub-min)`, kind: 'scales_packed', byteOffsetInBlock: 4 + (subBlock < 4 ? subBlock + 4 : subBlock), bitLength: 6, rawHex: `0x${m.toString(16).toUpperCase()}`, decodedValue: m, editable: true, affectsSingleElement: false },
        { id: `qh_${indexInBlock}`, name: `qh[${l}].b${qhBit} (high 5th bit)`, kind: 'high_bits', byteOffsetInBlock: 16 + l, bitOffsetInByte: qhBit, bitLength: 1, rawHex: `0x${hiBit}`, decodedValue: hiBit, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
        { id: `qs_${indexInBlock}`, name: `qs[${indexInBlock}] (${isHigh ? 'high' : 'low'} nibble)`, kind: 'nibble', byteOffsetInBlock: bytePos, bitOffsetInByte: isHigh ? 4 : 0, bitLength: 4, rawHex: `0x${nibble.toString(16).toUpperCase()}`, decodedValue: nibble, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
      );
    } else if (upper === 'Q6_K') {
      const d = f16ToF32(dv.getUint16(208, true));
      const subBlock = Math.floor(indexInBlock / 16);
      const sc = dv.getInt8(192 + subBlock);
      const half = Math.floor(indexInBlock / 128);
      const inHalf = indexInBlock % 128;
      const quad = Math.floor(inHalf / 32); // 0..3
      const l = inHalf % 32;
      const qlBytePos = half * 64 + ((quad === 1 || quad === 3) ? 32 : 0) + l;
      const qlShift = quad >= 2 ? 4 : 0;
      const qlNibble = (blockBytes[qlBytePos] >>> qlShift) & 0x0f;
      const qhBytePos = 128 + half * 32 + l;
      const qhShift = quad * 2;
      const qh2 = (blockBytes[qhBytePos] >>> qhShift) & 0x03;
      fields.push(
        { id: 'd', name: 'd (FP16 Super-Scale @208)', kind: 'scale', byteOffsetInBlock: 208, bitLength: 16, rawHex: bytesToHex(blockBytes.subarray(208, 210)), decodedValue: d, editable: true, affectsSingleElement: false },
        { id: `sc_${subBlock}`, name: `scales[${subBlock}] (i8 sub-scale, 16×16)`, kind: 'scales_packed', byteOffsetInBlock: 192 + subBlock, bitLength: 8, rawHex: bytesToHex(blockBytes.subarray(192 + subBlock, 193 + subBlock)), decodedValue: sc, editable: true, affectsSingleElement: false },
        { id: `ql_${indexInBlock}`, name: `ql[${qlBytePos}] (low 4-bit nibble)`, kind: 'nibble', byteOffsetInBlock: qlBytePos, bitOffsetInByte: qlShift, bitLength: 4, rawHex: `0x${qlNibble.toString(16).toUpperCase()}`, decodedValue: qlNibble, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
        { id: `qh_${indexInBlock}`, name: `qh[${qhBytePos - 128}] (high 2-bit quant)`, kind: 'high_bits', byteOffsetInBlock: qhBytePos, bitOffsetInByte: qhShift, bitLength: 2, rawHex: `0x${qh2}`, decodedValue: qh2, editable: true, affectsSingleElement: true, elementIndexInBlock: indexInBlock },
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
    if (field.kind === 'nibble' || field.kind === 'high_bits') {
      const maxVal = (1 << field.bitLength) - 1;
      const clamped = Math.max(0, Math.min(maxVal, Math.round(newValue)));
      const shift = field.bitOffsetInByte ?? 0;
      const mask = maxVal << shift;
      const b = next[field.byteOffsetInBlock];
      next[field.byteOffsetInBlock] = (b & ~mask) | (clamped << shift);
    } else if (field.kind === 'quant_i8') {
      dv.setInt8(field.byteOffsetInBlock, Math.max(-128, Math.min(127, Math.round(newValue))));
      if (upper === 'Q8_1') {
        const realD = f16ToF32(dv.getUint16(0, true));
        let sumQ = 0;
        for (let i = 0; i < 32; i++) sumQ += dv.getInt8(4 + i);
        dv.setUint16(2, f32ToF16(sumQ * realD), true);
      } else if (upper === 'Q8_K') {
        const idx = field.byteOffsetInBlock - 4;
        const sb = Math.floor(idx / 16);
        let bsum = 0;
        for (let j = 0; j < 16; j++) bsum += dv.getInt8(4 + sb * 16 + j);
        dv.setInt16(260 + sb * 2, Math.max(-32768, Math.min(32767, bsum)), true);
      }
    } else if (field.kind === 'scale' || field.kind === 'min') {
      if (field.bitLength === 32) {
        dv.setFloat32(field.byteOffsetInBlock, newValue, true);
      } else if (field.bitLength === 16) {
        dv.setUint16(field.byteOffsetInBlock, f32ToF16(newValue), true);
      } else if (upper === 'MXFP4') {
        next[field.byteOffsetInBlock] = f32ToE8m0(newValue);
      } else if (upper === 'NVFP4') {
        next[field.byteOffsetInBlock] = f32ToUe4m3(newValue);
      }
    } else if (field.kind === 'scales_packed') {
      if (upper === 'Q4_K' || upper === 'Q5_K') {
        const scales = next.subarray(4, 16);
        const match = field.id.match(/sub_(sc|m)_(\d+)/);
        if (match) {
          const sb = parseInt(match[2], 10);
          const cur = getScaleMinK4(sb, scales);
          if (match[1] === 'sc') setScaleMinK4(sb, newValue, cur.m, scales);
          else setScaleMinK4(sb, cur.sc, newValue, scales);
        }
      } else if (upper === 'Q2_K') {
        const shift = field.bitOffsetInByte ?? 0;
        const clamped = Math.max(0, Math.min(15, Math.round(newValue)));
        const b = next[field.byteOffsetInBlock];
        next[field.byteOffsetInBlock] = (b & ~(0x0f << shift)) | (clamped << shift);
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

/**
 * Patches a single element inside a quantized block while keeping the original
 * quant codes and scales for all untouched cells whenever newValue fits within
 * the existing sub-block/block scale range (preventing neighbor drift when editing
 * or lowering the peak cell of a block).
 */
export function patchQuantBlockSingleCellFloat(
  origBlockBytes: Uint8Array,
  blockFloatsAfter: Float32Array,
  dtype: string,
  indexInBlock: number,
): Uint8Array {
  const upper = dtype.toUpperCase();
  const spec = getDtypeSpecForName(upper);
  if (
    origBlockBytes.byteLength < spec.bytesPerBlock ||
    indexInBlock < 0 ||
    indexInBlock >= spec.blockElements
  ) {
    return quantizeBlock(blockFloatsAfter, upper);
  }
  const newValue = blockFloatsAfter[indexInBlock] ?? 0;
  if (!Number.isFinite(newValue)) {
    return quantizeBlock(blockFloatsAfter, upper);
  }

  if (upper === 'Q3_K') {
    const next = new Uint8Array(origBlockBytes.subarray(0, 110));
    const dv = new DataView(next.buffer, next.byteOffset, next.byteLength);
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
    const scBytes = new Uint8Array(utmp.buffer);

    const subBlock = Math.floor(indexInBlock / 16);
    const dl = dAll * (scBytes[subBlock] - 32);
    if (Math.abs(dl) > 1e-12) {
      const ratio = newValue / dl;
      if (ratio >= -4.5 && ratio <= 3.5) {
        const q = Math.max(-4, Math.min(3, Math.round(ratio)));
        const uq = q + 4;
        const half = Math.floor(indexInBlock / 128);
        const inHalf = indexInBlock % 128;
        const j = Math.floor(inHalf / 32);
        const in32 = inHalf % 32;
        const qBytePos = 32 + half * 32 + in32;
        const shift = j * 2;
        const hmaskBit = half * 4 + j;
        next[qBytePos] = (next[qBytePos] & ~(3 << shift)) | ((uq & 3) << shift);
        if (uq & 4) next[in32] |= 1 << hmaskBit;
        else next[in32] &= ~(1 << hmaskBit);
        return next;
      }
    }
  }

  return quantizeBlock(blockFloatsAfter, upper);
}

