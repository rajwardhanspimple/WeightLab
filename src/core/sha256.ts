import type { ByteSliceSource } from './types';

// Pure TypeScript FIPS 180-4 streaming SHA-256 (works in browsers & Node without WebCrypto size limits)
const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export class Sha256 {
  private h0 = 0x6a09e667;
  private h1 = 0xbb67ae85;
  private h2 = 0x3c6ef372;
  private h3 = 0xa54ff53a;
  private h4 = 0x510e527f;
  private h5 = 0x9b05688c;
  private h6 = 0x1f83d9ab;
  private h7 = 0x5be0cd19;

  private readonly block = new Uint8Array(64);
  private readonly w = new Uint32Array(64);
  private blockLen = 0;
  private totalBytesLo = 0;
  private totalBytesHi = 0;
  private finished = false;
  private cachedDigest: Uint8Array | null = null;

  update(data: Uint8Array): this {
    if (this.finished) {
      throw new Error('Sha256 instance already finalized');
    }
    const len = data.byteLength;
    if (len === 0) return this;

    // Track 64-bit total byte length
    const prevLo = this.totalBytesLo;
    this.totalBytesLo = (this.totalBytesLo + len) >>> 0;
    if (this.totalBytesLo < prevLo) {
      this.totalBytesHi = (this.totalBytesHi + 1) >>> 0;
    }
    const hiInc = Math.floor(len / 0x100000000);
    if (hiInc > 0) {
      this.totalBytesHi = (this.totalBytesHi + hiInc) >>> 0;
    }

    let offset = 0;
    if (this.blockLen > 0) {
      const need = 64 - this.blockLen;
      const take = Math.min(need, len);
      this.block.set(data.subarray(0, take), this.blockLen);
      this.blockLen += take;
      offset += take;
      if (this.blockLen === 64) {
        this.compress(this.block, 0);
        this.blockLen = 0;
      }
    }

    while (offset + 64 <= len) {
      this.compress(data, offset);
      offset += 64;
    }

    if (offset < len) {
      this.block.set(data.subarray(offset), 0);
      this.blockLen = len - offset;
    }

    return this;
  }

  private compress(buf: Uint8Array, off: number): void {
    const w = this.w;
    for (let i = 0; i < 16; i++) {
      const j = off + i * 4;
      w[i] = ((buf[j] << 24) | (buf[j + 1] << 16) | (buf[j + 2] << 8) | buf[j + 3]) >>> 0;
    }
    for (let i = 16; i < 64; i++) {
      const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
      const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = this.h0;
    let b = this.h1;
    let c = this.h2;
    let d = this.h3;
    let e = this.h4;
    let f = this.h5;
    let g = this.h6;
    let h = this.h7;

    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    this.h0 = (this.h0 + a) >>> 0;
    this.h1 = (this.h1 + b) >>> 0;
    this.h2 = (this.h2 + c) >>> 0;
    this.h3 = (this.h3 + d) >>> 0;
    this.h4 = (this.h4 + e) >>> 0;
    this.h5 = (this.h5 + f) >>> 0;
    this.h6 = (this.h6 + g) >>> 0;
    this.h7 = (this.h7 + h) >>> 0;
  }

  digest(): Uint8Array {
    if (this.cachedDigest) return this.cachedDigest.slice();
    this.finished = true;

    const totalBitsHi = ((this.totalBytesHi << 3) | (this.totalBytesLo >>> 29)) >>> 0;
    const totalBitsLo = (this.totalBytesLo << 3) >>> 0;

    this.block[this.blockLen++] = 0x80;
    if (this.blockLen > 56) {
      this.block.fill(0, this.blockLen, 64);
      this.compress(this.block, 0);
      this.blockLen = 0;
    }
    this.block.fill(0, this.blockLen, 56);
    const dv = new DataView(this.block.buffer);
    dv.setUint32(56, totalBitsHi, false);
    dv.setUint32(60, totalBitsLo, false);
    this.compress(this.block, 0);

    const out = new Uint8Array(32);
    const outDv = new DataView(out.buffer);
    outDv.setUint32(0, this.h0, false);
    outDv.setUint32(4, this.h1, false);
    outDv.setUint32(8, this.h2, false);
    outDv.setUint32(12, this.h3, false);
    outDv.setUint32(16, this.h4, false);
    outDv.setUint32(20, this.h5, false);
    outDv.setUint32(24, this.h6, false);
    outDv.setUint32(28, this.h7, false);
    this.cachedDigest = out;
    return out.slice();
  }

  toHex(): string {
    const bytes = this.digest();
    let hex = '';
    for (let i = 0; i < bytes.length; i++) {
      hex += bytes[i].toString(16).padStart(2, '0');
    }
    return hex;
  }
}

export function sha256BytesHex(data: Uint8Array): string {
  return new Sha256().update(data).toHex();
}

export async function sha256BytesHexAsync(data: Uint8Array): Promise<string> {
  const subtle = typeof globalThis !== 'undefined' ? globalThis.crypto?.subtle : undefined;
  if (subtle && typeof subtle.digest === 'function') {
    try {
      const view =
        data.buffer instanceof ArrayBuffer
          ? (data as Uint8Array<ArrayBuffer>)
          : new Uint8Array(data);
      const digestBuf = await subtle.digest('SHA-256', view);
      const bytes = new Uint8Array(digestBuf);
      let hex = '';
      for (let i = 0; i < bytes.length; i++) {
        hex += bytes[i].toString(16).padStart(2, '0');
      }
      return hex;
    } catch {
      // Fall back to pure-JS Sha256 when WebCrypto is unavailable or restricted
    }
  }
  return sha256BytesHex(data);
}

export async function sha256ByteSourceRange(
  source: ByteSliceSource,
  start = 0,
  end = source.size,
  chunkBytes = 1024 * 1024,
  signal?: AbortSignal,
): Promise<string> {
  const checkAborted = () => {
    if (!signal?.aborted) return;
    const reason = signal.reason;
    if (reason instanceof DOMException && reason.name === 'AbortError') throw reason;
    throw new DOMException(
      typeof reason === 'string' && reason.length > 0 ? reason : 'Operation aborted',
      'AbortError',
    );
  };
  checkAborted();
  const s = Math.max(0, Math.min(source.size, start));
  const e = Math.max(s, Math.min(source.size, end));
  const step = Math.max(4096, chunkBytes);
  const hasher = new Sha256();
  for (let pos = s; pos < e; pos += step) {
    checkAborted();
    const chunkEnd = Math.min(e, pos + step);
    const slice = await source.readSlice(pos, chunkEnd);
    checkAborted();
    hasher.update(slice);
  }
  return hasher.toHex();
}
