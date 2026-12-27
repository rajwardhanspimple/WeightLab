import {test} from 'node:test';
import assert from 'node:assert/strict';
import {
  binaryRows, canFlipByte, pageStart, PREVIEW_BYTES, previewBitFlip, stackStart,
} from './binaryStack';
import {describeTensorByte} from './tensorEditor3DLayout';
import type {TensorRecord} from './types';

function makeTensor(name: string, dtype: string, elementCount: number, byteLength: number): TensorRecord {
  return {
    name,
    dtype,
    ggmlTypeId: 0,
    logicalShape: [1, elementCount],
    physicalShape: [1, elementCount],
    elementCount,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength,
    layerIndex: 0,
    role: 'weight',
    group: 'block',
    isRawOnly: false,
  };
}

test('stack shows physical bits MSB first, preferring edited bytes to previews', () => {
  const preview = Uint8Array.of(1, 128);
  assert.equal(binaryRows(new Uint8Array(), preview).join(' '), '00000001 10000000');
  assert.deepEqual(binaryRows(Uint8Array.of(255), preview), ['11111111']);
  assert.deepEqual(binaryRows(new Uint8Array()), []);
  assert.equal(binaryRows(new Uint8Array(5000)).join(' ').split(' ').length, PREVIEW_BYTES);
});

test('edge planes and sparse last byte pages remain reachable', () => {
  assert.equal(stackStart(0, 1), 0);
  assert.equal(stackStart(5, 12), 3);
  assert.equal(stackStart(11, 12), 7);
  assert.equal(pageStart(-1, 17), 0);
  assert.equal(pageStart(15, 17), 8);
  assert.equal(pageStart(99, 17), 16);
  assert.equal(pageStart(0, 0), 0);
});

test('only a fully loaded, unlocked physical block can be changed', () => {
  assert.equal(canFlipByte(3, 7, 4, false), true);
  for (const index of [-1, 0.5, 4, 6, 7, NaN]) {
    assert.equal(canFlipByte(index, 7, 4, false), false);
  }
  assert.equal(canFlipByte(0, 4, 4, true), false);
  assert.equal(canFlipByte(0, 4, 0, false), false);
});

test('F32 bit flip preview computes before/after floats and detects projected NaN/Infinity without mutating raw bytes', () => {
  const tensor = makeTensor('blk.0.attn_norm.weight', 'F32', 2, 8);
  const raw = new Uint8Array(8);
  const dv = new DataView(raw.buffer);
  // Element 0: 0x7F000001 -> exp = 0xFE (1 bit away from all-1s), mantissa = 1 -> flipping byte 2 bit 7 gives 0x7F800001 (NaN)
  dv.setUint32(0, 0x7f000001, true);
  // Element 1: 0x7F000000 -> exp = 0xFE, mantissa = 0 -> flipping byte 6 bit 7 gives 0x7F800000 (+Infinity)
  dv.setUint32(4, 0x7f000000, true);
  const snapshot = new Uint8Array(raw);

  const nanPreview = previewBitFlip(tensor, 'F32', raw, 2, 7, true, 0, false);
  assert.equal(nanPreview.available, true);
  assert.equal(nanPreview.entries.length, 1);
  assert.equal(nanPreview.currentNonFinite, null);
  assert.equal(nanPreview.projectedNonFinite, 'NaN');
  assert.equal(nanPreview.entries[0].afterText, 'NaN');
  assert.deepEqual(raw, snapshot, 'preview must not mutate raw bytes');

  const infPreview = previewBitFlip(tensor, 'F32', raw, 6, 7, true, 1, false);
  assert.equal(infPreview.available, true);
  assert.equal(infPreview.currentNonFinite, null);
  assert.equal(infPreview.projectedNonFinite, 'Infinity');
  assert.equal(infPreview.entries[0].afterText, '+Infinity');

  // Once flipped to NaN, currentNonFinite is reported
  raw[2] ^= 1 << 7;
  const activeNan = previewBitFlip(tensor, 'F32', raw, 2, 7, true, 0, false);
  assert.equal(activeNan.currentNonFinite, 'NaN');
  assert.equal(activeNan.projectedNonFinite, null);
  assert.equal(activeNan.entries[0].beforeText, 'NaN');
});

test('NVFP4 Byte 16 decodes both E2M1 nibbles and updates el 28 when focusing bit 7', () => {
  const tensor = makeTensor('blk.0.attn_q.weight', 'NVFP4', 64, 36);
  const raw = new Uint8Array(36);
  // Sub-block 1 micro-scale d[1] = 0x38 (e=7, m=0 -> scale 1.0)
  raw[1] = 0x38;
  // Byte 16 is qs[12]: sb=1, inSb=4 -> el 20 (low nibble) / el 28 (high nibble)
  // low nibble = 0x2 (1.0), high nibble = 0x4 (2.0) => byte = 0x42
  raw[16] = 0x42;
  const snapshot = new Uint8Array(raw);

  const info = describeTensorByte(tensor, 'NVFP4', raw, undefined, new Float32Array(64), 16);
  assert.match(info.roleLabel, /E2M1 FP4 pair/);
  assert.equal(info.blastRadiusCount, 2);

  // Focusing bit 7 (sign bit of high nibble) changes el 28 from 2 -> -2 while el 20 stays 1
  const hiPreview = previewBitFlip(tensor, 'NVFP4', raw, 16, 7, true, info.elementIndex, info.isHeaderByte);
  assert.equal(hiPreview.available, true);
  assert.equal(hiPreview.entries.length, 2);
  assert.equal(hiPreview.entries[0].label, 'el 20');
  assert.equal(hiPreview.entries[0].beforeText, '1');
  assert.equal(hiPreview.entries[0].changed, false);
  assert.equal(hiPreview.entries[0].targeted, false);
  assert.equal(hiPreview.entries[1].label, 'el 28');
  assert.equal(hiPreview.entries[1].beforeText, '2');
  assert.equal(hiPreview.entries[1].afterText, '-2');
  assert.equal(hiPreview.entries[1].changed, true);
  assert.equal(hiPreview.entries[1].targeted, true);
  assert.deepEqual(raw, snapshot);

  // Focusing bit 3 (sign bit of low nibble) changes el 20 from 1 -> -1
  const loPreview = previewBitFlip(tensor, 'NVFP4', raw, 16, 3, true, info.elementIndex, info.isHeaderByte);
  assert.equal(loPreview.entries[0].targeted, true);
  assert.equal(loPreview.entries[0].beforeText, '1');
  assert.equal(loPreview.entries[0].afterText, '-1');
  assert.equal(loPreview.entries[1].targeted, false);
  assert.equal(loPreview.entries[1].changed, false);
});

test('MXFP4, Q4_0, and Q4_K packed pairs decode both nibbles and detect scale non-finite values', () => {
  // MXFP4: 17 bytes per 32 elements (byte 0 = E8M0 scale, bytes 1..16 = pairs)
  const mxfp4Tensor = makeTensor('mxfp4.w', 'MXFP4', 32, 17);
  const mxfp4 = new Uint8Array(17);
  mxfp4[0] = 127; // 2^0 = 1.0
  mxfp4[1] = 0x24; // lo=4 (2.0), hi=2 (1.0)
  const mxfp4Hi = previewBitFlip(mxfp4Tensor, 'MXFP4', mxfp4, 1, 7, true, 0, false);
  assert.equal(mxfp4Hi.entries.length, 2);
  assert.equal(mxfp4Hi.entries[0].label, 'el 0');
  assert.equal(mxfp4Hi.entries[0].beforeText, '2');
  assert.equal(mxfp4Hi.entries[1].label, 'el 16');
  assert.equal(mxfp4Hi.entries[1].beforeText, '1');
  assert.equal(mxfp4Hi.entries[1].afterText, '-1');

  // MXFP4 scale byte 0xFE (2^127 * 0.5 = 2^126, finite in F32) -> flipping bit 0 produces 0xFF (E8M0 NaN)
  mxfp4[0] = 0xfe;
  mxfp4[1] = 0x11;
  const mxfp4Scale = previewBitFlip(mxfp4Tensor, 'MXFP4', mxfp4, 0, 0, true, 0, true);
  assert.equal(mxfp4Scale.currentNonFinite, null);
  assert.equal(mxfp4Scale.projectedNonFinite, 'NaN');

  // Q4_0: 18 bytes per 32 elements (bytes 0..1 = FP16 d, bytes 2..17 = pairs)
  const q40Tensor = makeTensor('q4_0.w', 'Q4_0', 32, 18);
  const q40 = new Uint8Array(18);
  q40[0] = 0x00;
  q40[1] = 0x3c; // FP16 1.0
  q40[2] = 0x9a; // lo=10 -> (10-8)*1 = 2, hi=9 -> (9-8)*1 = 1
  const q40Hi = previewBitFlip(q40Tensor, 'Q4_0', q40, 2, 4, true, 0, false);
  assert.equal(q40Hi.entries.length, 2);
  assert.equal(q40Hi.entries[0].label, 'el 0');
  assert.equal(q40Hi.entries[0].beforeText, '2');
  assert.equal(q40Hi.entries[1].label, 'el 16');
  assert.equal(q40Hi.entries[1].beforeText, '1');
  assert.equal(q40Hi.entries[1].afterText, '0');

  // Q4_K: 144 bytes per 256 elements (qs starts at byte 16; pair el 0 and el 32)
  const q4kTensor = makeTensor('q4_k.w', 'Q4_K', 256, 144);
  const q4k = new Uint8Array(144);
  q4k[0] = 0x00;
  q4k[1] = 0x3c; // FP16 d = 1.0
  q4k[4] = 1; // sc0 = 1
  q4k[5] = 1; // sc1 = 1
  q4k[16] = 0x32; // lo=2, hi=3
  const q4kHi = previewBitFlip(q4kTensor, 'Q4_K', q4k, 16, 4, true, 0, false);
  assert.equal(q4kHi.entries.length, 2);
  assert.equal(q4kHi.entries[0].label, 'el 0');
  assert.equal(q4kHi.entries[0].beforeText, '2');
  assert.equal(q4kHi.entries[1].label, 'el 32');
  assert.equal(q4kHi.entries[1].beforeText, '3');
  assert.equal(q4kHi.entries[1].afterText, '2');
});

test('locked or incomplete bytes omit projected transitions safely', () => {
  const tensor = makeTensor('f32.w', 'F32', 2, 8);
  const raw = new Uint8Array(4);
  new DataView(raw.buffer).setFloat32(0, 1.5, true);

  const lockedPreview = previewBitFlip(tensor, 'F32', raw, 0, 0, false, 0, false);
  assert.equal(lockedPreview.available, true);
  assert.equal(lockedPreview.entries[0].beforeText, '1.5');
  assert.equal(lockedPreview.entries[0].afterText, null);
  assert.equal(lockedPreview.projectedNonFinite, null);

  const truncated = previewBitFlip(tensor, 'F32', raw.subarray(0, 2), 0, 0, true, 0, false);
  assert.equal(truncated.available, false);
  assert.equal(truncated.entries.length, 0);
});
