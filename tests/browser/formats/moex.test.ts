import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MOEX_ALIGNMENT,
  MOEX_EXPX_SCHEMA_PROFILE,
  MOEX_FILE_EXTENSION,
  MOEX_FLAG_ALIGNED_64B,
  MOEX_FLAG_BIT_EXACT_RAW,
  MOEX_FLAG_INCLUDES_ROUTER,
  MOEX_HEADER_BYTES,
  MOEX_MAGIC,
  alignUp64,
  checkMoexInjectionCompatibility,
  extractExpertsToMoex,
  moexArchiveToUnifiedModel,
  parseMoex,
  validateMoexManifestAgainstExpxSchema,
} from '../../../src/core/formats/moexCodec';
import { checkMoexStagingAllowed } from '../../../src/state/useWeightLabStore';
import {
  decodeTensorBytesToFloat32,
  dequantizeBlock,
  encodeFloat32ToTensorBytes,
  encodeScalarFloatBytes,
  f32ToF8E5M2,
  f8E5M2ToF32,
  quantizeBlock,
} from '../../../src/core/formats/quantCodecs';
import { applyBulkOp, computePairwiseDiff, sha256Bytes, sha256Hex } from '../../../src/core/weightMath';
import { buildGGUFHeaderBytes, parseGGUF } from '../../../src/core/formats/ggufCodec';
import { parseWmap } from '../../../src/core/formats/wmapCodec';
import { parseNpy, parseONNX, parseSafetensors, serializeSafetensors } from '../../../src/core/formats/formatsCodec';
import {
  MoEExpertStatus,
  buildCompositeSegmentsWithExpertPatches,
  captureFullLayerClipboard,
  extractMoEArchitecture,
  makeExpertIdKey,
  makeExpertSliceKey,
  readExpertProjectionBytes,
  transformExpertBinarySlice,
} from '../../../src/engines/moe/moeEngine';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { MetadataEntry } from '../../../src/core/types';

function makeDeterministicBytes(len: number, seed: number): Uint8Array {
  const out = new Uint8Array(len);
  let state = seed >>> 0;
  for (let i = 0; i < len; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    out[i] = (state >>> 24) & 0xff;
  }
  return out;
}

// ============================================================================
// 1. Canonical src/core/formats/moexCodec.ts — Lossless Serialization & SHA-256 Checksums
//    (Migrated from deleted duplicate src/core/moex.ts in Phase 5 WP 5.3;
//     manual MoexExpertTensorInput[] API replaced by UnifiedModel + overlay slices)
// ============================================================================

test('extractExpertsToMoex produces lossless 64B-aligned .moex with valid two-tier SHA-256 and schema compliance', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(model);
  assert.ok(moeArch && moeArch.layers.length > 0);
  const layer0 = moeArch.layers[0];
  assert.ok(layer0.gateTensor && layer0.upTensor && layer0.downTensor && layer0.routerTensor);

  // Inject deterministic overlay bytes on expert 0 gate projection (verifies non-64B-aligned NVFP4 slices + modified flag)
  const baseGate = await readExpertProjectionBytes(layer0, 'gate', 0);
  const baseUp = await readExpertProjectionBytes(layer0, 'up', 0);
  const baseDown = await readExpertProjectionBytes(layer0, 'down', 0);
  const baseRouter = await readExpertProjectionBytes(layer0, 'router', 0);
  assert.ok(baseGate && baseUp && baseDown && baseRouter);

  const customGate = makeDeterministicBytes(baseGate.rawBytes.byteLength, 101);
  const sliceOverlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(layer0.gateTensor.name, 0), customGate],
  ]);
  const modMap = new Map<string, MoEExpertStatus>([[makeExpertIdKey(layer0.layerIndex, 0), 'edited']]);

  const out = await extractExpertsToMoex({
    model,
    moeArch,
    expertSliceOverlays: sliceOverlays,
    modifiedExperts: modMap,
    options: {
      layerIndex: layer0.layerIndex,
      expertIndices: [0],
      includeRouterRow: true,
      includeSharedSidecar: false,
    },
  });

  // Strict .moex extension enforcement & non-empty binary payload
  assert.ok(out.fileName.endsWith(MOEX_FILE_EXTENSION));
  assert.ok(out.bytes.byteLength > MOEX_HEADER_BYTES);

  // Raw 64-byte binary header checks
  assert.ok(out.bytes.byteLength >= MOEX_HEADER_BYTES);
  for (let i = 0; i < 4; i++) assert.equal(out.bytes[i], MOEX_MAGIC[i]);
  assert.equal(out.bytes[4], 1); // versionMajor
  assert.equal(out.bytes[5], 0); // versionMinor
  const dv = new DataView(out.bytes.buffer, out.bytes.byteOffset, out.bytes.byteLength);
  const flags = dv.getUint32(8, true);
  const manifestLen = dv.getUint32(12, true);
  const payloadStartOffset = alignUp64(MOEX_HEADER_BYTES + manifestLen);
  const declaredPayloadLen = Number(dv.getBigUint64(16, true));
  const headerExpertCount = dv.getUint32(24, true);
  const headerTensorCount = dv.getUint32(28, true);
  const headerShaHex = Array.from(out.bytes.subarray(32, 64))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');

  assert.equal(Boolean(flags & MOEX_FLAG_BIT_EXACT_RAW), true);
  assert.equal(Boolean(flags & MOEX_FLAG_ALIGNED_64B), true);
  assert.equal(Boolean(flags & MOEX_FLAG_INCLUDES_ROUTER), true);
  assert.equal(headerExpertCount, 1);
  assert.equal(headerTensorCount, 4);
  assert.equal(headerShaHex, out.manifest.integrity.payloadSha256);
  assert.equal(payloadStartOffset % MOEX_ALIGNMENT, 0);
  assert.equal(declaredPayloadLen % MOEX_ALIGNMENT, 0);
  assert.equal(out.manifest.specVersion, '1.0');
  assert.equal(out.manifest.expxSchemaProfile, MOEX_EXPX_SCHEMA_PROFILE);

  // Deserialize + verify two-tier SHA-256 via parseMoex
  const archive = await parseMoex(out.bytes, out.fileName);
  assert.equal(archive.verification.valid, true);
  assert.equal(archive.verification.payloadSha256Match, true);
  assert.equal(archive.verification.bitExactVerified, true);
  assert.equal(archive.verification.alignmentValid, true);
  assert.equal(archive.verification.corruptedTensors.length, 0);
  assert.equal(archive.verification.checkedTensors, 4);

  // Bit-for-bit raw byte equality for every extracted tensor
  const exp = archive.manifest.experts[0];
  assert.ok(exp);
  assert.equal(exp.modifiedFromBase, true);
  assert.equal(exp.tensors.length, 4);
  for (const desc of exp.tensors) {
    assert.equal(desc.payloadOffset % MOEX_ALIGNMENT, 0);
  }
  const gateDesc = exp.tensors.find((t) => t.role === 'ffn_gate')!;
  const upDesc = exp.tensors.find((t) => t.role === 'ffn_up')!;
  const downDesc = exp.tensors.find((t) => t.role === 'ffn_down')!;
  const routerDesc = exp.tensors.find((t) => t.role === 'router_row')!;
  assert.deepEqual(archive.getTensorBytes(gateDesc), customGate);
  assert.deepEqual(archive.getTensorBytes(upDesc), baseUp.rawBytes);
  assert.deepEqual(archive.getTensorBytes(downDesc), baseDown.rawBytes);
  assert.deepEqual(archive.getTensorBytes(routerDesc), baseRouter.rawBytes);

  // EXPX -> MOEX JSON schema validation
  const schemaCheck = validateMoexManifestAgainstExpxSchema(out.manifest);
  assert.equal(schemaCheck.valid, true, schemaCheck.errors.join('; '));
});

test('parseMoex detects single-bit payload tampering, header SHA tamper, defensive copy, and rejects invalid inputs', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(model);
  assert.ok(moeArch && moeArch.layers.length > 0);
  const layer0 = moeArch.layers[0];
  assert.ok(layer0.gateTensor);

  const baseGate = await readExpertProjectionBytes(layer0, 'gate', 1);
  assert.ok(baseGate);
  const callerGateBuf = makeDeterministicBytes(baseGate.rawBytes.byteLength, 777);
  const expectedGateSha = await sha256Hex(callerGateBuf);

  const out = await extractExpertsToMoex({
    model,
    moeArch,
    expertSliceOverlays: new Map([[makeExpertSliceKey(layer0.gateTensor.name, 1), callerGateBuf]]),
    options: {
      layerIndex: layer0.layerIndex,
      expertIndices: [1],
      includeRouterRow: false,
      includeSharedSidecar: false,
    },
  });

  const dv = new DataView(out.bytes.buffer, out.bytes.byteOffset, out.bytes.byteLength);
  const payloadStartOffset = alignUp64(MOEX_HEADER_BYTES + dv.getUint32(12, true));

  // Flip 1 bit in payload -> both payload SHA-256 and per-tensor SHA-256 fail
  const tampered = new Uint8Array(out.bytes);
  tampered[payloadStartOffset + 17] ^= 0x01;
  const check = await parseMoex(tampered);
  assert.equal(check.verification.valid, false);
  assert.equal(check.verification.payloadSha256Match, false);
  assert.equal(check.verification.corruptedTensors.length, 1);

  // Flip 1 bit in header SHA-256 (bytes 32..63) -> header mismatch caught
  const headerTampered = new Uint8Array(out.bytes);
  headerTampered[32] ^= 0x80;
  const hdrCheck = await parseMoex(headerTampered);
  assert.equal(hdrCheck.verification.valid, false);
  assert.equal(hdrCheck.verification.payloadSha256Match, false);

  // Defensive copy: mutating caller overlay buffer after extract must not corrupt archive
  callerGateBuf[0] ^= 0xff;
  const untouched = await parseMoex(out.bytes);
  assert.equal(untouched.verification.valid, true);
  const gateEntry = untouched.manifest.experts[0].tensors.find((t) => t.role === 'ffn_gate')!;
  assert.equal(gateEntry.sha256, expectedGateSha);

  // Validation errors: empty expert list & invalid/truncated binary header
  await assert.rejects(() =>
    extractExpertsToMoex({
      model,
      moeArch,
      options: { layerIndex: 0, expertIndices: [], includeRouterRow: false, includeSharedSidecar: false },
    }),
  );
  await assert.rejects(() => parseMoex(new Uint8Array(16)));
  assert.equal(alignUp64(MOEX_HEADER_BYTES + 1), 128);
});

// ============================================================================
// 2. Regression Tests for Discovered & Fixed System Bugs
// ============================================================================

test('BUG-001: quantizeBlock round-trips Q5_1, Q5_K, and Q2_K without returning empty/zero buffers', () => {
  const f32 = new Float32Array(32);
  for (let i = 0; i < 32; i++) f32[i] = (i - 16) * 0.125;
  const q51 = quantizeBlock(f32, 'Q5_1');
  assert.equal(q51.byteLength, 24);
  const d51 = dequantizeBlock(q51, 'Q5_1');
  let maxErr51 = 0;
  for (let i = 0; i < 32; i++) maxErr51 = Math.max(maxErr51, Math.abs(d51[i] - f32[i]));
  assert.ok(maxErr51 < 0.25, `Q5_1 max err too large: ${maxErr51}`);

  const f256 = new Float32Array(256);
  for (let i = 0; i < 256; i++) f256[i] = Math.sin(i * 0.13) * 1.5;

  const q5k = quantizeBlock(f256, 'Q5_K');
  assert.equal(q5k.byteLength, 176);
  const d5k = dequantizeBlock(q5k, 'Q5_K');
  let maxErr5k = 0;
  for (let i = 0; i < 256; i++) maxErr5k = Math.max(maxErr5k, Math.abs(d5k[i] - f256[i]));
  assert.ok(maxErr5k < 0.2, `Q5_K max err too large: ${maxErr5k}`);

  const q2k = quantizeBlock(f256, 'Q2_K');
  assert.equal(q2k.byteLength, 84);
  const d2k = dequantizeBlock(q2k, 'Q2_K');
  let sumSq = 0;
  let sumErrSq = 0;
  for (let i = 0; i < 256; i++) {
    sumSq += f256[i] * f256[i];
    const e = d2k[i] - f256[i];
    sumErrSq += e * e;
  }
  const relRmse = Math.sqrt(sumErrSq / sumSq);
  assert.ok(relRmse < 0.45, `Q2_K relative RMSE too high: ${relRmse}`);
});

test('BUG-002: F8_E5M2, U16, U32, U64 and non-finite I64 encode cleanly without fallback or RangeError', () => {
  const e5m2Byte = f32ToF8E5M2(-3.5);
  assert.ok(Math.abs(f8E5M2ToF32(e5m2Byte) - -3.5) <= 0.5);
  assert.equal(Number.isNaN(f8E5M2ToF32(f32ToF8E5M2(NaN))), true);
  assert.equal(f8E5M2ToF32(f32ToF8E5M2(Infinity)), Infinity);

  const vals = new Float32Array([0, 1.5, -2.0, 100]);
  const f8Bytes = encodeFloat32ToTensorBytes(vals, 'F8_E5M2');
  assert.equal(f8Bytes.byteLength, 4);
  const f8Dec = decodeTensorBytesToFloat32(f8Bytes, 'F8_E5M2', 4);
  assert.equal(f8Dec[1], 1.5);
  assert.equal(f8Dec[2], -2.0);

  const u16Bytes = encodeFloat32ToTensorBytes(new Float32Array([0, 40000, 65535]), 'U16');
  assert.equal(u16Bytes.byteLength, 6);
  assert.deepEqual(Array.from(decodeTensorBytesToFloat32(u16Bytes, 'U16', 3)), [0, 40000, 65535]);

  const u32Bytes = encodeFloat32ToTensorBytes(new Float32Array([0, 1000000]), 'U32');
  assert.equal(u32Bytes.byteLength, 8);
  assert.deepEqual(Array.from(decodeTensorBytesToFloat32(u32Bytes, 'U32', 2)), [0, 1000000]);

  const i64WithNaN = encodeFloat32ToTensorBytes(new Float32Array([42, NaN, Infinity, -7]), 'I64');
  assert.equal(i64WithNaN.byteLength, 32);
  assert.deepEqual(Array.from(decodeTensorBytesToFloat32(i64WithNaN, 'I64', 4)), [42, 0, 0, -7]);

  const u64WithNaN = encodeFloat32ToTensorBytes(new Float32Array([12, NaN, -5]), 'U64');
  assert.equal(u64WithNaN.byteLength, 24);
  assert.deepEqual(Array.from(decodeTensorBytesToFloat32(u64WithNaN, 'U64', 3)), [12, 0, 0]);

  assert.equal(encodeScalarFloatBytes(50000, 'U16').byteLength, 2);
  assert.equal(encodeScalarFloatBytes(NaN, 'I64').byteLength, 8);
  assert.equal(encodeScalarFloatBytes(1.5, 'F8_E5M2').byteLength, 1);
});

test('BUG-007 & BUG-008: captureFullLayerClipboard preserves layerBinaryOverrides and buildCompositeSegmentsWithExpertPatches deduplicates offsets', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(model);
  assert.ok(arch);
  const layer0 = arch.layers[0];
  assert.ok(layer0.gateTensor);

  const customLayerBytes = new Uint8Array(layer0.gateTensor.byteLength).fill(0xab);
  const layerBinaryOverrides = new Map([
    [layer0.gateTensor.name, [{ kind: 'bytes' as const, bytes: customLayerBytes }]],
  ]);

  const clip = await captureFullLayerClipboard(arch, 0, undefined, layerBinaryOverrides);
  assert.ok(clip.layerSources?.gate?.compositeSegments);
  assert.equal(clip.layerSources.gate.compositeSegments[0].kind, 'bytes');
  if (clip.layerSources.gate.compositeSegments[0].kind === 'bytes') {
    assert.equal(clip.layerSources.gate.compositeSegments[0].bytes[0], 0xab);
  }

  // Deduplication check: ensure composite segment total length always matches tensor.byteLength
  const sliceLen = Math.floor(layer0.gateTensor.byteLength / layer0.expertCount);
  const overlays = new Map<string, Uint8Array>();
  overlays.set(makeExpertSliceKey(layer0.gateTensor.name, 0), new Uint8Array(sliceLen).fill(0x11));
  overlays.set(makeExpertSliceKey(layer0.gateTensor.name, 1), new Uint8Array(sliceLen).fill(0x22));
  const segs = buildCompositeSegmentsWithExpertPatches(layer0.gateTensor, overlays, layerBinaryOverrides);
  assert.ok(segs);
  const totalBytes = segs.reduce((acc, s) => acc + (s.kind === 'bytes' ? s.bytes.byteLength : s.length), 0);
  assert.equal(totalBytes, layer0.gateTensor.byteLength);
});

test('BUG-009, BUG-010, BUG-011: extractExpertsToMoex tracks canonical modifiedExperts keys and parseMoex rejects malformed headers', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(model);
  assert.ok(arch);

  const modMap = new Map<string, MoEExpertStatus>();
  modMap.set(makeExpertIdKey(0, 1), 'edited'); // Canonical "L0:E1"

  const extracted = await extractExpertsToMoex({
    model,
    moeArch: arch,
    options: {
      layerIndex: 0,
      expertIndices: [1],
      includeRouterRow: true,
    },
    modifiedExperts: modMap,
  });
  assert.equal(extracted.manifest.experts[0].modifiedFromBase, true);
  assert.equal(extracted.manifest.experts[0].statusNote, 'edited');

  // Corrupt header expertCount -> must flag bitExactVerified false
  const badCounts = new Uint8Array(extracted.bytes);
  new DataView(badCounts.buffer).setUint32(24, 99, true);
  const parsedBad = await parseMoex(badCounts, 'bad_counts.moex');
  assert.equal(parsedBad.verification.bitExactVerified, false);

  // Truncated manifestLen -> must throw cleanly
  const badManifestLen = new Uint8Array(extracted.bytes.slice(0, 80));
  new DataView(badManifestLen.buffer).setUint32(12, 999999, true);
  await assert.rejects(() => parseMoex(badManifestLen, 'truncated.moex'), /manifest byte length exceeds file size/i);
});

test('BUG-013: buildGGUFHeaderBytes preserves integer/float64 metadata types and refuses NaN-as-integer', () => {
  const meta: MetadataEntry[] = [
    { key: 'general.architecture', valueType: 'STRING', value: 'llama', isModified: false },
    { key: 'test.u8', valueType: 'UINT8', value: 7, isModified: false },
    { key: 'test.i16', valueType: 'INT16', value: -123, isModified: false },
    { key: 'test.u64', valueType: 'UINT64', value: 4200000000, isModified: false },
    { key: 'test.f64', valueType: 'FLOAT64', value: 3.1415926535, isModified: false },
  ];
  const invalidMeta: MetadataEntry[] = [...meta, {key:"test.nan_u64",valueType:"UINT64",value:NaN}];
  assert.throws(()=>buildGGUFHeaderBytes(invalidMeta,[],32), /requires an exact integer/);
  const raw = new Uint8Array(16);
  const { headerBytes } = buildGGUFHeaderBytes(
    meta,
    [{ name: 'w', dtype: 'F32', ggmlTypeId: 0, logicalShape: [4], byteLength: 16 }],
    32,
  );
  const full = new Uint8Array(headerBytes.byteLength + 16);
  full.set(headerBytes, 0);
  full.set(raw, headerBytes.byteLength);

  const parsed = parseGGUF(full, 'meta_types.gguf');
  const byKey = new Map(parsed.metadata.map((m) => [m.key, m]));
  assert.equal(byKey.get('test.u8')?.valueType, 'UINT8');
  assert.equal(byKey.get('test.u8')?.value, 7);
  assert.equal(byKey.get('test.i16')?.valueType, 'INT16');
  assert.equal(byKey.get('test.i16')?.value, -123);
  assert.equal(byKey.get('test.u64')?.valueType, 'UINT64');
  assert.equal(byKey.get('test.u64')?.value, 4200000000);
  assert.equal(byKey.get('test.f64')?.valueType, 'FLOAT64');
  assert.ok(Math.abs(Number(byKey.get('test.f64')?.value) - 3.1415926535) < 1e-9);
});

test('BUG-014 & BUG-015: prune_percent 0% prunes zero elements and computePairwiseDiff handles zero-vs-nonzero', () => {
  const vals = new Float32Array([0.5, -1.0, 2.0, -3.0]);
  const res = applyBulkOp(vals, [2, 2], { rowStart: 0, rowEnd: 1, colStart: 0, colEnd: 1, outerIndex: 0 }, { kind: 'prune_percent', percent: 0 });
  assert.equal(res.affectedCount, 0);
  assert.deepEqual(Array.from(res.nextValues), Array.from(vals));

  const rawF32 = encodeFloat32ToTensorBytes(vals, 'F32');
  const moeRes = transformExpertBinarySlice(rawF32, 'F32', [2, 2], { kind: 'prune_percent', percent: 0 });
  assert.equal(moeRes.affectedCount, 0);
  assert.deepEqual(Array.from(moeRes.nextFloats), Array.from(vals));

  const zeros = new Float32Array([0, 0, 0, 0]);
  const diffZeroVsNonZero = computePairwiseDiff(zeros, vals);
  assert.equal(diffZeroVsNonZero.cosineSimilarity, 0);
  const diffZeroVsZero = computePairwiseDiff(zeros, zeros);
  assert.equal(diffZeroVsZero.cosineSimilarity, 1);
});

test('BUG-016 & BUG-017: parseWmap, parseNpy v2, and parseONNX packed int64/unpacked double guards work cleanly', async () => {
  // NPY v2 truncated at 10 bytes must throw clean validation error (not RangeError)
  const badNpyV2 = new Uint8Array([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 2, 0, 10, 0]);
  assert.throws(() => parseNpy(badNpyV2, 'bad_v2.npy'), /truncated/i);

  // WMAP v1 with out-of-bounds tile_offset must reject with descriptive error
  const manifest = new TextEncoder().encode(
    JSON.stringify({
      source_name: 'bad.gguf',
      source_format: 'gguf',
      arch: 'llama',
      total_params: 16,
      layer_count: 1,
      recorded_at: new Date().toISOString(),
      includes_gradients: false,
      tensors: [
        {
          name: 't0',
          shape: [2, 2],
          dtype: 'F32',
          layer_idx: 0,
          role: 'unknown',
          stats: { min: 0, max: 0, mean: 0, std: 0, l2Norm: 0, zeroPct: 0, nanCount: 0, infCount: 0, count: 4 },
          tile_offset: 99999,
          tile_lod_dims: [2, 2],
          min_val: 0,
          max_val: 0,
        },
      ],
    }),
  );
  const rawPayload = new Uint8Array(16);
  const digest = await sha256Bytes(rawPayload);
  const wmapBuf = new Uint8Array(32 + manifest.byteLength + rawPayload.byteLength);
  const wdv = new DataView(wmapBuf.buffer);
  wmapBuf.set([0x57, 0x4d, 0x41, 0x50], 0);
  wdv.setUint16(4, 1, true);
  wdv.setUint16(6, 0, true);
  wdv.setUint32(8, 1, true);
  wdv.setUint32(12, manifest.byteLength, true);
  wdv.setBigUint64(16, BigInt(rawPayload.byteLength), true);
  wmapBuf.set(digest.subarray(0, 8), 24);
  wmapBuf.set(manifest, 32);
  wmapBuf.set(rawPayload, 32 + manifest.byteLength);
  await assert.rejects(() => parseWmap(wmapBuf, 'bad.wmap'), /out of payload bounds/i);

  // ONNX TensorProto with unpacked double_data (tag 10, wireType 1 -> 0x51)
  const doubleValBytes = new Uint8Array(8);
  new DataView(doubleValBytes.buffer).setFloat64(0, 2.5, true);
  const nameBytes = new TextEncoder().encode('dbl_tensor');
  // TensorProto: dims=1 (tag 1, wt 0: 0x08, 0x01), data_type=DOUBLE=11 (tag 2, wt 0: 0x10, 0x0b), name (tag 8, wt 2: 0x42, len, bytes), double_data (tag 10, wt 1: 0x51, 8 bytes)
  const tensorProto = new Uint8Array([
    0x08, 0x01,
    0x10, 0x0b,
    0x42, nameBytes.length, ...nameBytes,
    0x51, ...doubleValBytes,
  ]);
  // GraphProto: initializer (tag 5, wt 2: 0x2a, len, tensorProto)
  const graphProto = new Uint8Array([0x2a, tensorProto.length, ...tensorProto]);
  // ModelProto: graph (tag 7, wt 2: 0x3a, len, graphProto)
  const modelProto = new Uint8Array([0x3a, graphProto.length, ...graphProto]);
  const onnxModel = parseONNX(modelProto, 'double_test.onnx');
  assert.equal(onnxModel.tensors.length, 1);
  assert.equal(onnxModel.tensors[0].name, 'dbl_tensor');
  assert.equal(onnxModel.tensors[0].dtype, 'F64');
  assert.ok(onnxModel.tensors[0].rawBytes);
  const decoded = decodeTensorBytesToFloat32(onnxModel.tensors[0].rawBytes, 'F64', 1);
  assert.equal(decoded[0], 2.5);
});

// ============================================================================
// 3. Read-Only Native MOEX v2–v7 Reader Bridge
// ============================================================================

async function buildSyntheticNativeMoex(
  version: number,
  manifestObj: Record<string, unknown>,
  payloadChunks: Uint8Array[],
): Promise<Uint8Array> {
  const manifestBytes = new TextEncoder().encode(JSON.stringify(manifestObj));
  const manifestSha = await sha256Bytes(manifestBytes);
  const totalPayload = payloadChunks.reduce((acc, c) => acc + c.byteLength, 0);
  const out = new Uint8Array(64 + manifestBytes.byteLength + totalPayload);
  out.set(MOEX_MAGIC, 0);
  out[4] = version;
  out[5] = 0;
  out[6] = 0;
  out[7] = 0;
  new DataView(out.buffer).setUint32(8, manifestBytes.byteLength, true);
  out.set(manifestSha, 12);
  // bytes 44..63 remain zero reserved flags
  out.set(manifestBytes, 64);
  let cursor = 64 + manifestBytes.byteLength;
  for (const chunk of payloadChunks) {
    out.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  return out;
}

function buildSyntheticSmallMoESafetensors(): Uint8Array {
  const mkF32 = (count: number, seed: number) => {
    const buf = new Uint8Array(count * 4);
    const dv = new DataView(buf.buffer);
    for (let i = 0; i < count; i++) dv.setFloat32(i * 4, Math.sin((i + 1) * 0.29 + seed) * 0.5, true);
    return buf;
  };
  return serializeSafetensors([], [
    { name: 'model.layers.0.mlp.gate.weight', dtype: 'F32', logicalShape: [2, 6], rawBytes: mkF32(12, 1) },
    { name: 'model.layers.0.mlp.experts.0.gate_proj.weight', dtype: 'F32', logicalShape: [8, 6], rawBytes: mkF32(48, 2) },
    { name: 'model.layers.0.mlp.experts.0.up_proj.weight', dtype: 'F32', logicalShape: [8, 6], rawBytes: mkF32(48, 3) },
    { name: 'model.layers.0.mlp.experts.0.down_proj.weight', dtype: 'F32', logicalShape: [6, 8], rawBytes: mkF32(48, 4) },
    { name: 'model.layers.0.mlp.experts.1.gate_proj.weight', dtype: 'F32', logicalShape: [8, 6], rawBytes: mkF32(48, 5) },
    { name: 'model.layers.0.mlp.experts.1.up_proj.weight', dtype: 'F32', logicalShape: [8, 6], rawBytes: mkF32(48, 6) },
    { name: 'model.layers.0.mlp.experts.1.down_proj.weight', dtype: 'F32', logicalShape: [6, 8], rawBytes: mkF32(48, 7) },
  ]);
}

async function buildSyntheticNativeV2FromModel(model: ReturnType<typeof parseSafetensors>): Promise<Uint8Array> {
  const gate = model.tensors.find((t) => t.name === 'model.layers.0.mlp.experts.0.gate_proj.weight')!;
  const up = model.tensors.find((t) => t.name === 'model.layers.0.mlp.experts.0.up_proj.weight')!;
  const down = model.tensors.find((t) => t.name === 'model.layers.0.mlp.experts.0.down_proj.weight')!;
  const gateBytes = new Uint8Array(gate.rawBytes!);
  const upBytes = new Uint8Array(up.rawBytes!);
  const downBytes = new Uint8Array(down.rawBytes!);
  const [gateSha, upSha, downSha] = await Promise.all([
    sha256Hex(gateBytes),
    sha256Hex(upBytes),
    sha256Hex(downBytes),
  ]);
  return buildSyntheticNativeMoex(
    2,
    {
      schema: 'weightlab.moex/2',
      profile: 'swiglu-v1',
      source: { file: 'small.safetensors', layer: 0, slot: 0, precision: 'F32' },
      chunks: [
        { role: 'gate_proj.weight', dtype: 'F32', shape: gate.logicalShape, offset: 0, length: gateBytes.byteLength, sha256: gateSha },
        { role: 'up_proj.weight', dtype: 'F32', shape: up.logicalShape, offset: gateBytes.byteLength, length: upBytes.byteLength, sha256: upSha },
        { role: 'down_proj.weight', dtype: 'F32', shape: down.logicalShape, offset: gateBytes.byteLength + upBytes.byteLength, length: downBytes.byteLength, sha256: downSha },
      ],
    },
    [gateBytes, upBytes, downBytes],
  );
}

test('parseMoex reads and verifies native MOEX v2 archive as read-only', async () => {
  const targetModel = parseSafetensors(buildSyntheticSmallMoESafetensors(), 'small.safetensors');
  const raw = await buildSyntheticNativeV2FromModel(targetModel);
  const archive = await parseMoex(raw, 'small-e0.moex');

  assert.equal(archive.verification.valid, true);
  assert.equal(archive.verification.bitExactVerified, true);
  assert.equal(archive.verification.payloadSha256Match, true);
  assert.equal(archive.verification.corruptedTensors.length, 0);
  assert.equal(archive.verification.checkedTensors, 3);
  assert.ok(archive.nativeFormat);
  assert.equal(archive.nativeFormat.version, 2);
  assert.equal(archive.nativeFormat.schema, 'weightlab.moex/2');
  assert.equal(archive.nativeFormat.readOnly, true);
  assert.equal(archive.manifest.specVersion, '2.0');
  assert.equal(archive.manifest.experts.length, 1);
  assert.equal(archive.manifest.experts[0].tensors.length, 3);

  const unified = moexArchiveToUnifiedModel(archive);
  assert.equal(unified.isReadOnly, true);
  assert.equal(unified.tensors.length, 3);
  assert.ok(unified.metadata.some((m) => m.key === 'moex.native_schema' && m.value === 'weightlab.moex/2'));
  assert.ok(unified.metadata.some((m) => m.key === 'moex.read_only' && m.value === true));
});

test('parseMoex validates native MOEX v3, v4, v5, v6, and v7 archives and detects tampering', async () => {
  const payloadA = makeDeterministicBytes(32, 303);
  const payloadB = makeDeterministicBytes(16, 404);
  const shaA = await sha256Hex(payloadA);
  const shaB = await sha256Hex(payloadB);

  for (const version of [3, 4, 5, 6, 7] as const) {
    const manifest: Record<string, unknown> = {
      schema: `weightlab.moex/${version}`,
      profile:
        version === 7
          ? 'basis-aligned-swiglu/1'
          : version === 3
            ? 'translated-swiglu-v1'
            : `native-v${version}-profile`,
      canStage: false,
      source: {
        file: `fixture-v${version}.safetensors`,
        sha256: shaA,
        layer: 0,
        expert: 2,
      },
      chunks: [
        {
          role: 'gate',
          name: 'gate.weight',
          dtype: 'F32',
          shape: [2, 4],
          offset: 0,
          length: payloadA.byteLength,
          sha256: shaA,
        },
        {
          role: 'down',
          name: 'down.weight',
          dtype: 'F32',
          shape: [2, 2],
          offset: payloadA.byteLength,
          length: payloadB.byteLength,
          sha256: shaB,
        },
      ],
    };

    const raw = await buildSyntheticNativeMoex(version, manifest, [payloadA, payloadB]);
    const archive = await parseMoex(raw, `fixture-v${version}.moex`);
    assert.equal(archive.verification.valid, true, `v${version} should verify`);
    assert.equal(archive.verification.bitExactVerified, true);
    assert.equal(archive.verification.checkedTensors, 2);
    assert.equal(archive.nativeFormat?.version, version);
    assert.equal(archive.nativeFormat?.readOnly, true);
    assert.equal(archive.manifest.specVersion, `${version}.0`);
    if (version === 7) {
      assert.equal(archive.nativeFormat?.schema, 'weightlab.moex/7');
      assert.equal(archive.nativeFormat?.profile, 'basis-aligned-swiglu/1');
      assert.equal(archive.nativeFormat?.rawManifest?.canStage, false);
    }
    assert.deepEqual(archive.getTensorBytes(archive.manifest.experts[0].tensors[0]), payloadA);
    assert.deepEqual(archive.getTensorBytes(archive.manifest.experts[0].tensors[1]), payloadB);

    const unified = moexArchiveToUnifiedModel(archive);
    assert.equal(unified.isReadOnly, true, `v${version} UnifiedModel must be read-only`);

    // Tamper 1 bit in chunk payload -> verification.valid becomes false
    const chunkTampered = new Uint8Array(raw);
    chunkTampered[chunkTampered.byteLength - 1] ^= 0x01;
    const tamperedArchive = await parseMoex(chunkTampered, `tampered-v${version}.moex`);
    assert.equal(tamperedArchive.verification.valid, false);
    assert.equal(tamperedArchive.verification.corruptedTensors.length, 1);

    // Tamper 1 bit in manifest SHA-256 (bytes 12..43) -> verification fails closed
    const shaTampered = new Uint8Array(raw);
    shaTampered[12] ^= 0x80;
    const shaTamperedArchive = await parseMoex(shaTampered, `sha-tampered-v${version}.moex`);
    assert.equal(shaTamperedArchive.verification.valid, false);
    assert.equal(shaTamperedArchive.verification.payloadSha256Match, false);

    // Non-zero reserved flags (bytes 44..63) -> rejected
    const badFlags = new Uint8Array(raw);
    badFlags[44] = 1;
    await assert.rejects(() => parseMoex(badFlags), /header flags/i);
  }

  // Unsupported versions (0 and 8+) are rejected
  const badV0 = await buildSyntheticNativeMoex(0, { schema: 'weightlab.moex/0', chunks: [] }, []);
  await assert.rejects(() => parseMoex(badV0), /Unsupported \.moex specification version/i);
  const badV8 = await buildSyntheticNativeMoex(8, { schema: 'weightlab.moex/8', chunks: [] }, []);
  await assert.rejects(() => parseMoex(badV8), /Unsupported \.moex specification version/i);
});

test('read-only native MOEX v2, derived v3-v6, and v7 archives are blocked from writable browser staging even when shapes match', async () => {
  const targetModel = parseSafetensors(
    buildSyntheticSmallMoESafetensors(),
    'small.safetensors',
  );
  const targetMoE = extractMoEArchitecture(targetModel);
  assert.ok(targetMoE && targetMoE.layers.length > 0, 'small.safetensors must expose MoE architecture');

  // 1) Native MOEX v2 archive whose shapes/dtypes match small.safetensors bit-for-bit
  const v2Raw = await buildSyntheticNativeV2FromModel(targetModel);
  const v2Archive = await parseMoex(v2Raw, 'small-e0.moex');
  assert.equal(v2Archive.verification.bitExactVerified, true);
  assert.equal(v2Archive.nativeFormat?.readOnly, true);

  const v2Compat = checkMoexInjectionCompatibility(
    v2Archive,
    v2Archive.manifest.experts[0],
    targetMoE,
    0,
  );
  assert.equal(v2Compat.mode, 'read_only_native');
  assert.equal(v2Compat.bitExactPossible, false);
  assert.equal(v2Compat.preflight.verified, false);
  assert.match(v2Compat.reason, /read-only|cannot be staged/i);

  const v2StageGuard = checkMoexStagingAllowed(v2Archive, targetModel);
  assert.equal(v2StageGuard.allowed, false);
  if (!v2StageGuard.allowed) {
    assert.match(v2StageGuard.reason, /read-only|cannot be staged/i);
  }

  // 2) Synthetic derived v3-v6 and v7 (basis-aligned-swiglu/1, canStage: false) matching exact gate/up/down byte lengths
  const gateBytes = v2Archive.getTensorBytes(v2Archive.manifest.experts[0].tensors[0]);
  const upBytes = v2Archive.getTensorBytes(v2Archive.manifest.experts[0].tensors[1]);
  const downBytes = v2Archive.getTensorBytes(v2Archive.manifest.experts[0].tensors[2]);
  const gateSha = await sha256Hex(gateBytes);
  const upSha = await sha256Hex(upBytes);
  const downSha = await sha256Hex(downBytes);

  for (const version of [3, 4, 5, 6, 7] as const) {
    const manifest: Record<string, unknown> = {
      schema: `weightlab.moex/${version}`,
      profile: version === 7 ? 'basis-aligned-swiglu/1' : `derived-v${version}`,
      canStage: false,
      source: { file: 'small.safetensors', layer: 0, slot: 0, precision: 'F32' },
      chunks: [
        {
          role: 'gate_proj.weight',
          dtype: 'F32',
          shape: v2Archive.manifest.experts[0].tensors[0].logicalShape,
          offset: 0,
          length: gateBytes.byteLength,
          sha256: gateSha,
        },
        {
          role: 'up_proj.weight',
          dtype: 'F32',
          shape: v2Archive.manifest.experts[0].tensors[1].logicalShape,
          offset: gateBytes.byteLength,
          length: upBytes.byteLength,
          sha256: upSha,
        },
        {
          role: 'down_proj.weight',
          dtype: 'F32',
          shape: v2Archive.manifest.experts[0].tensors[2].logicalShape,
          offset: gateBytes.byteLength + upBytes.byteLength,
          length: downBytes.byteLength,
          sha256: downSha,
        },
      ],
    };
    const raw = await buildSyntheticNativeMoex(version, manifest, [gateBytes, upBytes, downBytes]);
    const archive = await parseMoex(raw, `matching-v${version}.moex`);
    assert.equal(archive.verification.valid, true, `matching v${version} should verify`);

    const compat = checkMoexInjectionCompatibility(archive, archive.manifest.experts[0], targetMoE, 0);
    assert.equal(compat.mode, 'read_only_native', `v${version} must be read_only_native for browser staging`);
    assert.equal(compat.bitExactPossible, false, `v${version} must never report bitExactPossible=true`);
    assert.equal(compat.preflight.verified, false);
    assert.match(compat.reason, /read-only|canStage=false|cannot be staged/i);

    const guard = checkMoexStagingAllowed(archive, targetModel);
    assert.equal(guard.allowed, false, `v${version} must be rejected by injectMoexExpertIntoActiveModel guard`);
  }

  // 3) Read-only target model blocks staging even for writable MOEX v1
  const v1 = await extractExpertsToMoex({
    model: targetModel,
    moeArch: targetMoE,
    options: { layerIndex: 0, expertIndices: [0], includeRouterRow: false },
  });
  const v1Archive = await parseMoex(v1.bytes, 'v1.moex');
  assert.equal(checkMoexStagingAllowed(v1Archive, targetModel).allowed, true);
  assert.equal(checkMoexStagingAllowed(v1Archive, { isReadOnly: true }).allowed, false);
});

// ============================================================================
// 4. Verified MOEX v1 Transfer Preflight & Read-Only Native MOEX v2-v6 Guard
// ============================================================================

test('checkMoexInjectionCompatibility allows verified MOEX v1 staging and blocks unverified v1 archives with exact missing evidence', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const qwenMoE = extractMoEArchitecture(qwen)!;
  assert.ok(qwenMoE && qwenMoE.layers.length > 0);

  // 1) Verified MOEX v1 archive (same checkpoint, router witness, layout fingerprints, topology) -> allowed
  const verifiedOut = await extractExpertsToMoex({
    model: qwen,
    moeArch: qwenMoE,
    options: { layerIndex: 0, expertIndices: [2], includeRouterRow: true },
  });
  const verifiedArchive = await parseMoex(verifiedOut.bytes, verifiedOut.fileName);
  const verifiedCompat = checkMoexInjectionCompatibility(
    verifiedArchive,
    verifiedArchive.manifest.experts[0],
    qwenMoE,
    0,
  );
  assert.equal(verifiedCompat.mode, 'lossless_direct_splice');
  assert.equal(verifiedCompat.bitExactPossible, true);
  assert.equal(verifiedCompat.preflight.verified, true);
  assert.equal(verifiedCompat.preflight.missingEvidence.length, 0);
  assert.equal(verifiedCompat.matchedTensorCount, 3);
  assert.ok(verifiedCompat.preflight.checks.every((c) => c.passed));

  // 2) Unverified MOEX v1: same-size foreign checkpoint fileName -> blocked with source_identity failure
  const foreignFileArchive = {
    ...verifiedArchive,
    manifest: {
      ...verifiedArchive.manifest,
      sourceModel: {
        ...verifiedArchive.manifest.sourceModel,
        fileName: 'other-checkpoint.safetensors',
      },
    },
  };
  const foreignCompat = checkMoexInjectionCompatibility(
    foreignFileArchive,
    foreignFileArchive.manifest.experts[0],
    qwenMoE,
    0,
  );
  assert.equal(foreignCompat.mode, 'layout_match_unverified');
  assert.equal(foreignCompat.bitExactPossible, false);
  assert.equal(foreignCompat.preflight.verified, false);
  assert.ok(
    foreignCompat.preflight.checks.some((c) => c.id === 'source_identity' && !c.passed),
    'source_identity check must fail on foreign checkpoint',
  );
  assert.match(foreignCompat.reason, /source identity/i);

  // 3) Unverified MOEX v1: extracted without router row witness -> blocked with router_policy_witness failure
  const noRouterOut = await extractExpertsToMoex({
    model: qwen,
    moeArch: qwenMoE,
    options: { layerIndex: 0, expertIndices: [2], includeRouterRow: false },
  });
  const noRouterArchive = await parseMoex(noRouterOut.bytes, noRouterOut.fileName);
  const noRouterCompat = checkMoexInjectionCompatibility(
    noRouterArchive,
    noRouterArchive.manifest.experts[0],
    qwenMoE,
    0,
  );
  assert.equal(noRouterCompat.mode, 'layout_match_unverified');
  assert.equal(noRouterCompat.bitExactPossible, false);
  assert.equal(noRouterCompat.preflight.verified, false);
  assert.ok(
    noRouterCompat.preflight.checks.some((c) => c.id === 'router_policy_witness' && !c.passed),
    'router_policy_witness check must fail when router row is omitted',
  );
  assert.match(noRouterCompat.reason, /router witness/i);

  // 4) Unverified MOEX v1: missing/tampered layout fingerprint -> blocked with tensor_axes_and_fingerprints failure
  const missingFpExpert = {
    ...verifiedArchive.manifest.experts[0],
    tensors: verifiedArchive.manifest.experts[0].tensors.map((t, idx) =>
      idx === 0 ? { ...t, fingerprint: undefined, layoutFingerprint: undefined } : t,
    ),
  };
  const missingFpArchive = {
    ...verifiedArchive,
    manifest: {
      ...verifiedArchive.manifest,
      experts: [missingFpExpert],
    },
  };
  const missingFpCompat = checkMoexInjectionCompatibility(
    missingFpArchive,
    missingFpExpert,
    qwenMoE,
    0,
  );
  assert.equal(missingFpCompat.mode, 'layout_match_unverified');
  assert.equal(missingFpCompat.bitExactPossible, false);
  assert.equal(missingFpCompat.preflight.verified, false);
  assert.ok(
    missingFpCompat.preflight.checks.some((c) => c.id === 'tensor_axes_and_fingerprints' && !c.passed),
  );

  // 5) Unverified MOEX v1: topology mismatch (topK differs) -> blocked with topology_witness failure
  const wrongTopologyArchive = {
    ...verifiedArchive,
    manifest: {
      ...verifiedArchive.manifest,
      familyConfig: {
        ...verifiedArchive.manifest.familyConfig,
        topK: qwenMoE.expertsUsed + 1,
      },
    },
  };
  const wrongTopologyCompat = checkMoexInjectionCompatibility(
    wrongTopologyArchive,
    wrongTopologyArchive.manifest.experts[0],
    qwenMoE,
    0,
  );
  assert.equal(wrongTopologyCompat.mode, 'layout_match_unverified');
  assert.equal(wrongTopologyCompat.bitExactPossible, false);
  assert.ok(
    wrongTopologyCompat.preflight.checks.some((c) => c.id === 'topology_witness' && !c.passed),
  );

  // 6) Missing target layer -> incompatible (no silent fallback to layer 0)
  const missingLayerCompat = checkMoexInjectionCompatibility(
    verifiedArchive,
    verifiedArchive.manifest.experts[0],
    qwenMoE,
    999,
  );
  assert.equal(missingLayerCompat.mode, 'incompatible');
  assert.equal(missingLayerCompat.bitExactPossible, false);
  assert.match(missingLayerCompat.reason, /not present/);

  // 7) Unlisted expert record & corrupt archive -> incompatible
  const unlistedExpert = { ...verifiedArchive.manifest.experts[0] };
  assert.equal(
    checkMoexInjectionCompatibility(verifiedArchive, unlistedExpert, qwenMoE, 0).mode,
    'incompatible',
  );
  const tampered = verifiedOut.bytes.slice();
  tampered[tampered.length - 1] ^= 0x01;
  const corruptArchive = await parseMoex(tampered, 'corrupt.moex');
  assert.equal(corruptArchive.verification.valid, false);
  const corruptCompat = checkMoexInjectionCompatibility(
    corruptArchive,
    corruptArchive.manifest.experts[0],
    qwenMoE,
    0,
  );
  assert.equal(corruptCompat.mode, 'incompatible');
  assert.equal(corruptCompat.bitExactPossible, false);
});

test('checkMoexInjectionCompatibility strictly rejects native MOEX v2-v6 archives as read-only', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const qwenMoE = extractMoEArchitecture(qwen)!;
  const v1Out = await extractExpertsToMoex({
    model: qwen,
    moeArch: qwenMoE,
    options: { layerIndex: 0, expertIndices: [0], includeRouterRow: true },
  });
  const baseArchive = await parseMoex(v1Out.bytes, v1Out.fileName);

  for (const version of [2, 3, 4, 5, 6] as const) {
    const nativeArchive = {
      ...baseArchive,
      manifest: {
        ...baseArchive.manifest,
        specVersion: `${version}.0` as const,
      },
      nativeFormat: {
        version,
        schema: `weightlab.moex/${version}`,
        profile: version === 2 ? 'swiglu-v1' : `native-v${version}`,
        manifestSha256: baseArchive.manifest.integrity.payloadSha256,
        readOnly: true as const,
      },
    };
    const compat = checkMoexInjectionCompatibility(
      nativeArchive,
      nativeArchive.manifest.experts[0],
      qwenMoE,
      0,
    );
    assert.equal(compat.mode, 'read_only_native', `MOEX v${version} must be read_only_native`);
    assert.equal(compat.bitExactPossible, false, `MOEX v${version} must never be stageable`);
    assert.equal(compat.preflight.verified, false);
    assert.match(compat.reason, new RegExp(`MOEX v${version}.*read-only`, 'i'));
  }
});
