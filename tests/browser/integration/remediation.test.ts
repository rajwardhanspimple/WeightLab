import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { buildBinary3DSceneData } from '../../../src/core/visualization/binary3DLayout';
import {
  buildPriorityTensorSegments,
  CompositeByteSliceSource,
  MemoryByteSliceSource,
  streamByteSource,
} from '../../../src/core/storage/byteSource';
import { formatNumber } from '../../../src/core/visualization/colormaps';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { evaluateLayerExpertsKL, generateSwapConfidenceReport } from '../../../src/engines/experts/expertEvaluator';
import { computeComparativeExpertProfile } from '../../../src/engines/experts/expertProfile';
import { evaluateAlignedLayerExperts } from '../../../src/engines/experts/expertStrategy';
import { parseNpy, parseONNX, parseSafetensors, serializeNpy, serializeSafetensors } from '../../../src/core/formats/formatsCodec';
import { buildGGUFHeaderBytes, parseGGUF } from '../../../src/core/formats/ggufCodec';
import { buildUnifiedModelFromHfManifest } from '../../../src/core/huggingface/hfLiveLoader';
import { computeRealRouterMetricsFromSlice } from '../../../src/core/huggingface/hfProxyCore';
import { exportGroupToPLY } from '../../../src/core/visualization/meshExport';
import {
  analyzeMoEExpertHealth,
  computeExpertBinaryDiff,
  extractMoEArchitecture,
  makeExpertIdKey,
  makeExpertSliceKey,
  MoEExpertBinaryDiff,
  MoEExpertStatus,
  readExpertProjectionBytes,
  transformExpertBinarySlice,
} from '../../../src/engines/moe/moeEngine';
import {
  buildModelHealthOverview,
  computeGiniCoefficient,
  computeLayerRouterHealth,
  inspectExpertDeepHealth,
  normalizeRouterDistribution,
} from '../../../src/engines/moe/moeHealthEngine';
import {
  dequantizeBlock,
  decodeTensorBytesToFloat32,
  inspectTensorBlock,
  patchQuantBlockSingleCellFloat,
  patchQuantizedBlockField,
  quantizeBlock,
} from '../../../src/core/formats/quantCodecs';
import { Sha256, sha256ByteSourceRange, sha256BytesHex } from '../../../src/core/sha256';
import { describeTensorByte } from '../../../src/core/visualization/tensorEditor3DLayout';
import {
  decodePackedFp4,
  decodeTensorRange,
  linkPackedFp4Record,
  TensorDataUnavailableError,
  TensorIO,
} from '../../../src/core/storage/tensorIO';
import { computeElementCount, TensorRecord, UnifiedModel } from '../../../src/core/types';
import { applyBulkOp, verifyExportIntegrity } from '../../../src/core/weightMath';
import { parseWmap, recordWmap } from '../../../src/core/formats/wmapCodec';

function makeMinimalModel(overrides: Partial<UnifiedModel> & { tensors: TensorRecord[] }): UnifiedModel {
  return {
    id: overrides.id ?? 'test-model',
    fileName: overrides.fileName ?? 'test.gguf',
    format: overrides.format ?? 'gguf',
    formatVersion: overrides.formatVersion ?? 'GGUF v3',
    byteSize: overrides.byteSize ?? 0,
    totalParams: overrides.totalParams ?? overrides.tensors.reduce((s, t) => s + t.elementCount, 0),
    arch: overrides.arch ?? 'llama',
    alignment: overrides.alignment ?? 32,
    endianness: overrides.endianness ?? 'le',
    isReadOnly: overrides.isReadOnly ?? false,
    warnings: overrides.warnings ?? [],
    layoutFlags: overrides.layoutFlags ?? [],
    metadata: overrides.metadata ?? [],
    tensors: overrides.tensors,
    byteMapSegments: overrides.byteMapSegments ?? [],
    graph: overrides.graph ?? { nodes: [], edges: [] },
    isDiskBacked: overrides.isDiskBacked ?? false,
  };
}

test('Sha256 matches FIPS 180-4 vectors and chunked streaming digest matches single-shot digest', async () => {
  assert.equal(
    sha256BytesHex(new Uint8Array(0)),
    'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
  );
  assert.equal(
    sha256BytesHex(new TextEncoder().encode('abc')),
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
  );

  const big = new Uint8Array(1000);
  for (let i = 0; i < big.length; i++) big[i] = (i * 37 + 13) & 0xff;
  const singleShot = sha256BytesHex(big);
  const h = new Sha256();
  h.update(big.subarray(0, 17));
  h.update(big.subarray(17, 64));
  h.update(big.subarray(64, 513));
  h.update(big.subarray(513));
  assert.equal(h.toHex(), singleShot);

  const src = new MemoryByteSliceSource(big, 'test.bin');
  const rangeHex = await sha256ByteSourceRange(src, 0, big.byteLength, 128);
  assert.equal(rangeHex, singleShot);
});

test('CompositeByteSliceSource & buildPriorityTensorSegments merge windowed head and expert overlays cleanly (UB-025)', async () => {
  const base = new Uint8Array(1024);
  for (let i = 0; i < base.length; i++) base[i] = i & 0xff;
  const baseSrc = new MemoryByteSliceSource(base, 'base.bin');

  const headPatch = new Uint8Array(128).fill(0xaa);
  const expertPatch = new Uint8Array(256).fill(0xbb);
  const segs = buildPriorityTensorSegments({
    totalLength: 1024,
    baseSegments: [{ kind: 'slice', source: baseSrc, start: 0, length: 1024 }],
    patches: [
      { offset: 0, bytes: headPatch, priority: 10 },
      { offset: 64, bytes: expertPatch, priority: 20 },
    ],
  });

  const composite = new CompositeByteSliceSource(segs, 'merged.bin');
  assert.equal(composite.size, 1024);
  const full = await composite.readSlice(0, 1024);
  assert.equal(full[0], 0xaa, '0..63 from priority-10 head patch');
  assert.equal(full[63], 0xaa);
  assert.equal(full[64], 0xbb, '64..319 overridden by higher-priority expert patch');
  assert.equal(full[319], 0xbb);
  assert.equal(full[320], 320 & 0xff, '320..1023 untouched base bytes');

  const streamed = new Uint8Array(1024);
  let off = 0;
  for await (const chunk of streamByteSource(composite, 111)) {
    streamed.set(chunk, off);
    off += chunk.byteLength;
  }
  assert.equal(off, 1024);
  assert.deepEqual(streamed, full);
});

test('TensorIO throws TensorDataUnavailableError on unhydrated tensors and decodeTensorRange decodes exact windows', async () => {
  const vals = new Float32Array(128);
  for (let i = 0; i < 128; i++) vals[i] = i * 0.25 - 10;
  const raw = new Uint8Array(vals.buffer.slice(0));

  const hydratedTensor: TensorRecord = {
    name: 'blk.0.attn_q.weight',
    logicalShape: [8, 16],
    physicalShape: [16, 8],
    elementCount: 128,
    dtype: 'F32',
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: raw.byteLength,
    rawBytes: raw,
    isRawOnly: false,
    layerIndex: 0,
    role: 'attn_q',
    group: 'blk.0',
  };
  const missingTensor: TensorRecord = {
    ...hydratedTensor,
    name: 'blk.1.attn_q.weight',
    rawBytes: undefined,
    source: undefined,
  };
  const model = makeMinimalModel({
    id: 'test-io',
    byteSize: raw.byteLength,
    tensors: [hydratedTensor, missingTensor],
  });

  const io = new TensorIO(model);
  const win = await decodeTensorRange(io, hydratedTensor, 32, 16);
  assert.equal(win.length, 16);
  assert.equal(win[0], 32 * 0.25 - 10);
  assert.equal(win[15], 47 * 0.25 - 10);

  await assert.rejects(
    () => io.readBytes(missingTensor.name, 0, 16),
    (err: unknown) => err instanceof TensorDataUnavailableError,
  );
});

test('BUG-022 & UB-026: Q5_0, Q5_1, Q2_K, Q3_K, Q5_K, Q8_1, Q8_K block inspection/patching and Q6_K interleaved 3D mapping work accurately', () => {
  const sample256 = new Float32Array(256);
  for (let i = 0; i < 256; i++) sample256[i] = Math.sin(i * 0.11) * 0.8 + Math.cos(i * 0.29) * 0.2;

  const formatsToVerify = ['Q5_0', 'Q5_1', 'Q2_K', 'Q3_K', 'Q5_K', 'Q6_K', 'Q8_1', 'Q8_K'] as const;
  for (const dt of formatsToVerify) {
    const isK = dt.endsWith('_K');
    const count = isK ? 256 : 32;
    const blockBytes = quantizeBlock(sample256.subarray(0, count), dt);
    const decoded = dequantizeBlock(blockBytes, dt);
    assert.equal(decoded.length, count, `${dt} dequantizeBlock length`);
    const inspected = inspectTensorBlock(`test.${dt}`, blockBytes, dt, [1, count], 0, 5, 0, 0);
    assert.equal(inspected.blockElements, count);
    assert.ok(inspected.fields.length >= 2, `${dt} must expose inspectable fields`);

    const patchTarget =
      inspected.fields.find((f) => f.kind === 'nibble' || f.kind === 'quant_i8' || f.kind === 'high_bits') ??
      inspected.fields[0];
    const nextVal =
      patchTarget.kind === 'scale' || patchTarget.kind === 'min'
        ? patchTarget.decodedValue + 0.1
        : patchTarget.decodedValue === 0
          ? 1
          : 0;
    const patched = patchQuantizedBlockField(inspected, patchTarget.id, nextVal);
    assert.equal(patched.newBlockBytes.byteLength, blockBytes.byteLength);
    assert.ok(patched.affectedCount >= 1, `${dt} patch must affect >= 1 weight`);
  }

  // UB-026: Q6_K 3D byte descriptor maps scales[192..207] & d[208..209] as header bytes and ql[0..127]/qh[128..191] accurately
  const q6Block = quantizeBlock(sample256, 'Q6_K');
  const q6Floats = decodeTensorBytesToFloat32(q6Block, 'Q6_K', 256);
  const q6Tensor: TensorRecord = {
    name: 'blk.0.ffn_down.weight',
    logicalShape: [1, 256],
    physicalShape: [256, 1],
    elementCount: 256,
    dtype: 'Q6_K',
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: q6Block.byteLength,
    rawBytes: q6Block,
    isRawOnly: false,
    layerIndex: 0,
    role: 'ffn_down',
    group: 'blk.0',
  };
  const qlDesc = describeTensorByte(q6Tensor, 'Q6_K', q6Block, undefined, q6Floats, 0);
  assert.equal(qlDesc.isHeaderByte, false);
  assert.equal(qlDesc.blastRadiusCount, 2, 'Q6_K ql[0] stores low 4 bits of two interleaved weights (0 and 64)');
  const qhDesc = describeTensorByte(q6Tensor, 'Q6_K', q6Block, undefined, q6Floats, 128);
  assert.equal(qhDesc.isHeaderByte, false);
  assert.equal(qhDesc.blastRadiusCount, 4, 'Q6_K qh[0] stores high 2 bits of 4 interleaved weights');
  const scaleDesc = describeTensorByte(q6Tensor, 'Q6_K', q6Block, undefined, q6Floats, 192);
  assert.equal(scaleDesc.isHeaderByte, true, 'Q6_K scales[192..207] must be flagged as header/scale byte');
  assert.equal(scaleDesc.blastRadiusCount, 16);
  const dDesc = describeTensorByte(q6Tensor, 'Q6_K', q6Block, undefined, q6Floats, 208);
  assert.equal(dDesc.isHeaderByte, true, 'Q6_K super-scale d[208..209] must be flagged as header byte');
  assert.equal(dDesc.blastRadiusCount, 256);

  const scene = buildBinary3DSceneData({
    model: makeMinimalModel({
      id: 'q6',
      fileName: 'q6.gguf',
      byteSize: q6Block.byteLength,
      tensors: [q6Tensor],
    }),
    selectedTensorName: q6Tensor.name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    colorMode: 'role',
    colormap: 'viridis',
    lodScope: 'exact-tensor',
    getResolvedRawBytes: () => q6Block,
    getResolvedFloats: () => q6Floats,
  });
  assert.equal(scene.isExact100Percent, true);
  assert.equal(scene.glyphCount, 256);
});

test('UB-006: Big-endian GGUF is cleanly flagged isReadOnly=true instead of silently decoding wrong-endian floats', () => {
  const header = new Uint8Array(24);
  header[0] = 0x47; // 'G'
  header[1] = 0x47; // 'G'
  header[2] = 0x55; // 'U'
  header[3] = 0x46; // 'F'
  const dv = new DataView(header.buffer);
  dv.setUint32(4, 3, false); // big-endian version 3
  dv.setBigUint64(8, 0n, false);
  dv.setBigUint64(16, 0n, false);
  const parsed = parseGGUF(header, 'bigendian.gguf');
  assert.equal(parsed.endianness, 'be');
  assert.equal(parsed.isReadOnly, true);
});

test('UB-007 & UB-022: NPY codec handles unsigned dtypes, big-endian floats, and Fortran transpose', () => {
  // 1) Unsigned uint16 little-endian
  const u16Bytes = new Uint8Array(new Uint16Array([0, 1000, 65535]).buffer);
  const npyU16 = serializeNpy({ name: 'u16', dtype: 'U16', logicalShape: [3], rawBytes: u16Bytes });
  const parsedU16 = parseNpy(npyU16, 'u16.npy');
  assert.equal(parsedU16.tensors[0].dtype, 'U16');
  const valsU16 = decodeTensorBytesToFloat32(parsedU16.tensors[0].rawBytes!, 'U16', 3);
  assert.deepEqual(Array.from(valsU16), [0, 1000, 65535]);

  // 2) Big-endian float32 ('>f4') parsed and byte-swapped into little-endian F32
  const beHeaderText = "{'descr': '>f4', 'fortran_order': False, 'shape': (2, 2), }";
  const padLen = (16 - ((10 + beHeaderText.length + 1) % 16)) % 16;
  const fullBeHeader = beHeaderText + ' '.repeat(padLen) + '\n';
  const beHdrBytes = new TextEncoder().encode(fullBeHeader);
  const beNpy = new Uint8Array(10 + beHdrBytes.length + 16);
  beNpy.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]);
  new DataView(beNpy.buffer).setUint16(8, beHdrBytes.length, true);
  beNpy.set(beHdrBytes, 10);
  const dvBe = new DataView(beNpy.buffer, 10 + beHdrBytes.length);
  [1.5, -2.25, 3.75, 4.0].forEach((v, i) => dvBe.setFloat32(i * 4, v, false));
  const parsedBe = parseNpy(beNpy, 'be.npy');
  const beFloats = decodeTensorBytesToFloat32(parsedBe.tensors[0].rawBytes!, 'F32', 4);
  assert.deepEqual(Array.from(beFloats), [1.5, -2.25, 3.75, 4.0]);

  // 3) Fortran-order 2x3 float32 matrix transposed into C-order row-major
  const fHeaderText = "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 3), }";
  const fPad = (16 - ((10 + fHeaderText.length + 1) % 16)) % 16;
  const fHdrBytes = new TextEncoder().encode(fHeaderText + ' '.repeat(fPad) + '\n');
  const fNpy = new Uint8Array(10 + fHdrBytes.length + 24);
  fNpy.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]);
  new DataView(fNpy.buffer).setUint16(8, fHdrBytes.length, true);
  fNpy.set(fHdrBytes, 10);
  fNpy.set(new Uint8Array(new Float32Array([1, 4, 2, 5, 3, 6]).buffer), 10 + fHdrBytes.length);
  const parsedF = parseNpy(fNpy, 'fortran.npy');
  const cFloats = decodeTensorBytesToFloat32(parsedF.tensors[0].rawBytes!, 'F32', 6);
  assert.deepEqual(Array.from(cFloats), [1, 2, 3, 4, 5, 6]);
});

test('UB-020: SafeTensors rejects corrupted byte lengths on load and refuses non-SafeTensors quantized dtypes on export', () => {
  const badHeader = JSON.stringify({
    w: { dtype: 'F32', shape: [4], data_offsets: [0, 8] },
  });
  const hdrBytes = new TextEncoder().encode(badHeader);
  const buf = new Uint8Array(8 + hdrBytes.length + 8);
  new DataView(buf.buffer).setBigUint64(0, BigInt(hdrBytes.length), true);
  buf.set(hdrBytes, 8);
  assert.throws(() => parseSafetensors(buf, 'bad.safetensors'), /byte length mismatch/i);

  assert.throws(
    () =>
      serializeSafetensors(
        [],
        [{ name: 'blk.0.weight', dtype: 'Q4_K', logicalShape: [256], rawBytes: new Uint8Array(144) }],
      ),
    /Cannot serialize quantized\/unsupported dtype "Q4_K"|Cannot export quantized dtype Q4_K/i,
  );
});

test('UB-018 & UB-019: ONNX preserves 64-bit F64 precision and records exact payloadAbsOffset', () => {
  function encodeVarint(v: number): number[] {
    const out: number[] = [];
    let x = v >>> 0;
    while (x >= 0x80) {
      out.push((x & 0x7f) | 0x80);
      x >>>= 7;
    }
    out.push(x);
    return out;
  }
  function fieldBytes(fieldNum: number, data: Uint8Array): Uint8Array {
    const tag = encodeVarint((fieldNum << 3) | 2);
    const len = encodeVarint(data.byteLength);
    const res = new Uint8Array(tag.length + len.length + data.byteLength);
    res.set(tag, 0);
    res.set(len, tag.length);
    res.set(data, tag.length + len.length);
    return res;
  }
  function fieldVarint(fieldNum: number, val: number): Uint8Array {
    return new Uint8Array([...encodeVarint((fieldNum << 3) | 0), ...encodeVarint(val)]);
  }
  function concat(...parts: Uint8Array[]): Uint8Array {
    const total = parts.reduce((s, p) => s + p.byteLength, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const p of parts) {
      out.set(p, off);
      off += p.byteLength;
    }
    return out;
  }

  const f64Vals = new Float64Array([1.23456789012345, -9.87654321098765]);
  const f64Raw = new Uint8Array(f64Vals.buffer);
  const tensorProto = concat(
    fieldVarint(1, 2),
    fieldVarint(2, 11),
    fieldBytes(8, new TextEncoder().encode('w64')),
    fieldBytes(9, f64Raw),
  );
  const graphProto = fieldBytes(5, tensorProto);
  const modelProto = concat(fieldVarint(1, 8), fieldBytes(7, graphProto));

  const parsed = parseONNX(modelProto, 'test64.onnx');
  assert.equal(parsed.tensors.length, 1);
  const t = parsed.tensors[0];
  assert.equal(t.dtype, 'F64');
  assert.equal(t.byteLength, 16);
  assert.deepEqual(modelProto.subarray(t.byteOffset, t.byteOffset + t.byteLength), f64Raw);
});

test('UB-004 & UB-005: verifyExportIntegrity validates cross-format exports strictly and rejects corrupted outputs', async () => {
  const vals = new Float32Array([1.0, -2.0, 3.0, -4.0]);
  const raw = new Uint8Array(vals.buffer.slice(0));
  const stBytes = serializeSafetensors(
    [],
    [{ name: 'w.weight', dtype: 'F32', logicalShape: [2, 2], rawBytes: raw }],
  );
  const sourceModel = parseSafetensors(stBytes, 'orig.safetensors');

  const { headerBytes, dataSectionOffset, tensorRelOffsets } = buildGGUFHeaderBytes(
    [],
    [{ name: 'w.weight', dtype: 'F32', logicalShape: [2, 2], byteLength: raw.byteLength }],
    32,
  );
  const ggufBytes = new Uint8Array(dataSectionOffset + tensorRelOffsets[0] + raw.byteLength);
  ggufBytes.set(headerBytes, 0);
  ggufBytes.set(raw, dataSectionOffset + tensorRelOffsets[0]);

  const goodReport = await verifyExportIntegrity(sourceModel, ggufBytes, 'gguf', new Set(), new Set(), false, false);
  assert.equal(goodReport.passed, true);

  const corruptedGguf = ggufBytes.slice();
  new DataView(corruptedGguf.buffer).setFloat32(dataSectionOffset + tensorRelOffsets[0], 999.0, true);
  const badReport = await verifyExportIntegrity(sourceModel, corruptedGguf, 'gguf', new Set(), new Set(), false, false);
  assert.equal(badReport.passed, false);
});

test('US-001/US-002/US-003: recordWmap throws on unhydrated tensors and marks runnable_weights=false on parsed WMAP', async () => {
  const missingTensor: TensorRecord = {
    name: 'blk.0.attn_q.weight',
    logicalShape: [4, 4],
    physicalShape: [4, 4],
    elementCount: 16,
    dtype: 'F32',
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: 64,
    isRawOnly: false,
    layerIndex: 0,
    role: 'attn_q',
    group: 'blk.0',
  };
  const unhydratedModel = makeMinimalModel({
    id: 'unhydrated',
    fileName: 'unhydrated.gguf',
    byteSize: 64,
    isDiskBacked: true,
    tensors: [missingTensor],
  });
  await assert.rejects(
    () => recordWmap(unhydratedModel, () => new Float32Array(0)),
    (err: unknown) => err instanceof TensorDataUnavailableError,
  );

  const hydratedFloats = new Float32Array(16).fill(0.5);
  const hydratedBytes = new Uint8Array(hydratedFloats.buffer.slice(0));
  const hydratedModel = makeMinimalModel({
    id: 'hydrated',
    fileName: 'hydrated.gguf',
    byteSize: 64,
    tensors: [{ ...missingTensor, rawBytes: hydratedBytes }],
  });
  const wmap = await recordWmap(hydratedModel, () => hydratedFloats, { resolution: 32 });
  const parsed = await parseWmap(wmap.bytes, 'hydrated.wmap');
  const runnableMeta = parsed.metadata.find((m) => m.key === 'wmap.runnable_weights');
  assert.equal(runnableMeta?.value, false);
});

test('UB-002: linkPackedFp4Record pairs ModelOpt U8 weight + F8_E4M3 scale + F32 scale_2 and decodes exact floats', () => {
  const weightRec: TensorRecord = {
    name: 'layers.0.mlp.gate_proj.weight',
    logicalShape: [1, 8],
    physicalShape: [8, 1],
    elementCount: 8,
    dtype: 'U8',
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: 8,
    rawBytes: new Uint8Array([0xf7, 0xa2, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    isRawOnly: false,
    layerIndex: 0,
    role: 'ffn_gate',
    group: 'layers.0',
  };
  const scaleRec: TensorRecord = {
    ...weightRec,
    name: 'layers.0.mlp.gate_proj.weight_scale',
    logicalShape: [1, 1],
    physicalShape: [1, 1],
    elementCount: 1,
    dtype: 'F8_E4M3',
    byteLength: 1,
    rawBytes: new Uint8Array([0x38]),
    role: 'quant_scale',
  };
  const scale2Rec: TensorRecord = {
    ...weightRec,
    name: 'layers.0.mlp.gate_proj.weight_scale_2',
    logicalShape: [1],
    physicalShape: [1],
    elementCount: 1,
    dtype: 'F32',
    byteLength: 4,
    rawBytes: new Uint8Array(new Float32Array([0.5]).buffer),
    role: 'quant_scale',
  };
  const map = new Map<string, TensorRecord>([
    [weightRec.name, weightRec],
    [scaleRec.name, scaleRec],
    [scale2Rec.name, scale2Rec],
  ]);
  const linked = linkPackedFp4Record(weightRec, map);
  assert.ok(linked && linked.scaleTensor === scaleRec && linked.scale2Tensor === scale2Rec);
  const decoded = decodePackedFp4(weightRec.rawBytes!, scaleRec.rawBytes!, 0.5, 16);
  assert.deepEqual(Array.from(decoded.subarray(0, 4)), [3.0, -3.0, 0.5, -0.5]);
});

test('BUG-014, UB-029 & UB-034: prune_percent 0% is a true no-op, formatNumber(0, d) respects digits, and exportGroupToPLY merges all meshes', () => {
  const base = new Float32Array([0.0, 0.25, -0.5, 1.0]);
  const res = applyBulkOp(
    base,
    [1, 4],
    { outerIndex: 0, rowStart: 0, rowEnd: 0, colStart: 0, colEnd: 3 },
    { kind: 'prune_percent', percent: 0 },
  );
  assert.deepEqual(Array.from(res.nextValues), Array.from(base));
  assert.equal(res.affectedCount, 0);

  assert.equal(formatNumber(0, 4), '0.0000');
  assert.equal(formatNumber(0, 2), '0.00');
  assert.equal(formatNumber(0, 0), '0');

  const grp = new THREE.Group();
  const m1 = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1));
  const m2 = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1));
  m2.position.set(5, 0, 0);
  grp.add(m1, m2);
  const ply = exportGroupToPLY(grp);
  const plyText = new TextDecoder().decode(ply);
  const vertMatch = /element vertex (\d+)/.exec(plyText);
  assert.ok(vertMatch, 'PLY must include vertex count header');
  assert.equal(Number(vertMatch[1]), 48);
});

test('Windowed giant tensor decode bounds Float32Array to actual decodable bytes without RangeError OOM', () => {
  // Simulate a 4 MB Q6_K window of a 671,088,640-element embedding tensor (would require 2.68 GB if unbounded)
  const q6BlockBytes = 210;
  const q6Blocks = 100;
  const windowQ6 = new Uint8Array(q6Blocks * q6BlockBytes);
  const decodedQ6 = decodeTensorBytesToFloat32(windowQ6, 'Q6_K', 671_088_640);
  assert.equal(decodedQ6.length, q6Blocks * 256);

  // Simulate an NVFP4 window of a 150,732,800-element FFN tensor
  const nvBlocks = 64;
  const windowNv = new Uint8Array(nvBlocks * 36);
  const decodedNv = decodeTensorBytesToFloat32(windowNv, 'NVFP4', 150_732_800);
  assert.equal(decodedNv.length, nvBlocks * 64);

  // Empty buffer returns length 0 immediately without allocating elementCount floats
  const decodedEmpty = decodeTensorBytesToFloat32(new Uint8Array(0), 'F32', 671_088_640);
  assert.equal(decodedEmpty.length, 0);
});

test('0-d scalar tensors (shape []) get elementCount 1 and load cleanly in SafeTensors (e.g. NVFP4 scale_2)', () => {
  assert.equal(computeElementCount([]), 1);

  const headerObj = {
    'model.layers.0.mlp.gate_proj.weight_scale_2': {
      dtype: 'F32',
      shape: [],
      data_offsets: [0, 4],
    },
    'model.layers.0.mlp.gate_proj.input_scale': {
      dtype: 'BF16',
      shape: [],
      data_offsets: [4, 6],
    },
  };
  const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  const totalBuf = new Uint8Array(8 + headerBytes.byteLength + 6);
  const dv = new DataView(totalBuf.buffer);
  dv.setBigUint64(0, BigInt(headerBytes.byteLength), true);
  totalBuf.set(headerBytes, 8);
  const dataOff = 8 + headerBytes.byteLength;
  dv.setFloat32(dataOff, 0.03125, true);
  dv.setUint16(dataOff + 4, 0x3f80, true); // BF16 1.0

  const parsed = parseSafetensors(totalBuf, 'nvfp4_scales.safetensors');
  assert.equal(parsed.tensors.length, 2);
  assert.equal(parsed.tensors[0].elementCount, 1);
  assert.deepEqual(parsed.tensors[0].logicalShape, []);
  const scale2Val = decodeTensorBytesToFloat32(parsed.tensors[0].rawBytes!, 'F32', 1)[0];
  assert.ok(Math.abs(scale2Val - 0.03125) < 1e-6);
});

test('Q3_K single-cell edits preserve all 255 untouched neighbors (zero neighbor corruption)', () => {
  const vec = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    vec[i] = Math.sin(i * 0.17) * 0.42 + Math.cos(i * 0.05) * 0.18;
  }
  const origBlock = quantizeBlock(vec, 'Q3_K');
  const origDecoded = dequantizeBlock(origBlock, 'Q3_K');

  // 1. Re-quantizing via quantizeBlock (using amax/3 sub-scale) after editing one cell
  const editedFloats = new Float32Array(origDecoded);
  editedFloats[10] = 0.15;
  const reQuantBlock = quantizeBlock(editedFloats, 'Q3_K');
  const reQuantDecoded = dequantizeBlock(reQuantBlock, 'Q3_K');
  for (let i = 0; i < 256; i++) {
    if (i === 10) continue;
    assert.equal(
      reQuantDecoded[i],
      origDecoded[i],
      `Q3_K quantizeBlock neighbor [${i}] changed from ${origDecoded[i]} to ${reQuantDecoded[i]}`,
    );
  }

  // 2. Patching single cell via patchQuantBlockSingleCellFloat even when lowering the peak element of sub-block 0
  let maxIdx0 = 0;
  for (let i = 1; i < 16; i++) {
    if (Math.abs(origDecoded[i]) > Math.abs(origDecoded[maxIdx0])) maxIdx0 = i;
  }
  const loweredPeakFloats = new Float32Array(origDecoded);
  loweredPeakFloats[maxIdx0] = 0.0;
  const patchedBlock = patchQuantBlockSingleCellFloat(origBlock, loweredPeakFloats, 'Q3_K', maxIdx0);
  const patchedDecoded = dequantizeBlock(patchedBlock, 'Q3_K');
  assert.equal(patchedDecoded[maxIdx0], 0.0);
  for (let i = 0; i < 256; i++) {
    if (i === maxIdx0) continue;
    assert.equal(
      patchedDecoded[i],
      origDecoded[i],
      `Q3_K patchQuantBlockSingleCellFloat neighbor [${i}] changed when lowering peak cell [${maxIdx0}]`,
    );
  }
});

test('Scientific integrity: local checkpoint without metrics, unstretched HF router priors, real post-edit RMS, KL/Swap disclosures, harmonic norm regimes, and 3D float decoding', async () => {
  // 1. Missing observations must never create rankings.
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const inkling = await loadDemoModel('inkling_26b_nvfp4');
  const baseArch = extractMoEArchitecture(qwen)!;
  assert.equal(baseArch.metricsSource, 'unavailable');
  for (const layer of baseArch.layers) {
    assert.equal(layer.isMeasured, false, `Demo fixture layer ${layer.layerIndex} must not claim isMeasured=true`);
    assert.equal(layer.isSyntheticDemo, false);
    assert.deepEqual(layer.topKIndices, []);
    assert.ok(layer.routerScores.every((score) => score === 0));
    assert.ok(layer.expertRms.every((rms) => rms === 0));
  }

  // 2. computeRealRouterMetricsFromSlice must NOT min-max stretch near-uniform router norms/biases to [0.04, 0.96]
  const nearUniformGate = new Float32Array([0.0500, 0.0500, 0.0501, 0.0501, 0.0502, 0.0502]);
  const gateMetrics = computeRealRouterMetricsFromSlice(
    new Uint8Array(nearUniformGate.buffer),
    'F32',
    [3, 2],
    3,
  );
  assert.ok(gateMetrics);
  // Minimum score should be ~0.996 (0.0500 / 0.0502), NOT 0.04!
  assert.ok(gateMetrics.routerScores[0] > 0.99, `Expected unstretched ratio > 0.99, got ${gateMetrics.routerScores[0]}`);
  const gateProbs = normalizeRouterDistribution(gateMetrics.routerScores);
  assert.ok(computeGiniCoefficient(gateProbs) < 0.01, 'Near-uniform gate norms must have near-zero Gini');

  const nearUniformBias = new Float32Array([1.000, 1.001, 1.002, 1.003]);
  const biasMetrics = computeRealRouterMetricsFromSlice(
    new Uint8Array(nearUniformBias.buffer),
    'F32',
    [4],
    4,
  );
  assert.ok(biasMetrics);
  for (const s of biasMetrics.routerScores) {
    assert.ok(s > 0.49 && s < 0.51, `Expected unstretched sigmoid prior near 0.50, got ${s}`);
  }

  // 3. Editing/pasting an expert measures real post-edit float RMS instead of applying fake 1.18 or 0.65+0.35 multipliers
  const layer0 = baseArch.layers[0];
  const origScore2 = layer0.routerScores[2];
  const gateSlice = (await readExpertProjectionBytes(layer0, 'gate', 2))!;
  const scaledHalf = transformExpertBinarySlice(gateSlice.rawBytes, gateSlice.tensor.dtype, gateSlice.sliceShape, {
    kind: 'scale',
    factor: 0.5,
  });
  const overlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(gateSlice.tensor.name, 2), scaledHalf.nextBytes],
  ]);
  const diff2 = await computeExpertBinaryDiff(layer0, 2, 'edited', overlays);
  assert.ok(diff2.measuredRms !== undefined && diff2.measuredRms > 0);
  const modMap = new Map<string, MoEExpertStatus>([[makeExpertIdKey(0, 2), 'edited'], [makeExpertIdKey(0, 3), 'pasted']]);
  const diffMap = new Map<string, MoEExpertBinaryDiff>([[makeExpertIdKey(0, 2), diff2]]);
  const updatedArch = extractMoEArchitecture(qwen, modMap, diffMap)!;
  assert.ok(Math.abs(updatedArch.layers[0].expertRms[2] - diff2.measuredRms!) < 1e-6, 'Must use actual measuredRms');
  // Pasting FFN weights without touching router must NOT alter routerScore via score*0.65+0.35
  assert.equal(updatedArch.layers[0].routerScores[3], baseArch.layers[0].routerScores[3]);
  assert.equal(updatedArch.layers[0].routerScores[2], origScore2);

  // 4 & 5. KL Evaluator & Swap Confidence expose submatrix probe coverage and unvalidated heuristic disclosures
  const klRep = await evaluateLayerExpertsKL({
    activeModel: qwen,
    moeArch: baseArch,
    layerIndex: 0,
    baselineModel: null,
    allowSyntheticFallback: true,
  });
  assert.equal(klRep.probeConfig.isSyntheticStimulus, true);
  assert.equal(klRep.probeConfig.weightsPerProjection, 512);
  assert.ok(klRep.probeConfig.coveragePct < 0.1);

  const swapRep = await generateSwapConfidenceReport({
    activeModel: qwen,
    compareModel: inkling,
    targetLayerIndex: 0,
    compareLayerIndex: 0,
  });
  assert.equal(swapRep.isHeuristicUnvalidated, true);
  assert.match(swapRep.methodologyDisclaimer, /Unvalidated heuristic composite/i);
  assert.doesNotMatch(swapRep.preflightDecision, /^GO — Safe for Direct Binary Swap/i);

  // 6. Expert profile regimes use mathematical harmonic norm band names, not fictional NLP regimes
  const prof = await computeComparativeExpertProfile({
    activeModel: qwen,
    moeArch: baseArch,
    activeLayerIndex: 0,
    activeExpertIndex: 0,
    donorModel: inkling,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
  });
  assert.ok(prof);
  for (const p of prof.probes) {
    assert.match(p.regime, /Harmonic Norm Band/i);
    assert.doesNotMatch(p.regime, /Reasoning Chains|Semantic Recall|Syntactic Routing|Code & Symbolic/i);
  }

  // 7. 3D weight volume decodes quantized bytes instead of drawing raw scale/header bytes as weights
  const zeroVec = new Float32Array(256).fill(0);
  const q4ZeroBlock = quantizeBlock(zeroVec, 'Q4_K');
  // Put a non-zero super-scale header byte into the block while keeping all nibbles at 0 (q=0, dmin=0 -> weight=0)
  q4ZeroBlock[0] = 0x3c; // F16 1.0 in d, dmin = 0, scales = 0, qs = 0 -> all dequantized weights are still 0.0!
  const q4Tensor: TensorRecord = {
    name: 'blk.0.ffn_gate.weight',
    logicalShape: [16, 16],
    physicalShape: [16, 16],
    elementCount: 256,
    dtype: 'Q4_K',
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: q4ZeroBlock.byteLength,
    rawBytes: q4ZeroBlock,
    isRawOnly: false,
    layerIndex: 0,
    role: 'ffn_gate',
    group: 'blk.0',
  };
  const scene = buildBinary3DSceneData({
    model: makeMinimalModel({ id: 'q4-zero', tensors: [q4Tensor], byteSize: q4ZeroBlock.byteLength }),
    selectedTensorName: q4Tensor.name,
    modifiedTensorNames: new Set(),
    glyphMode: 'float',
    layoutMode: 'tensor-cube',
    colorMode: 'magnitude',
    colormap: 'viridis',
    lodScope: 'exact-tensor',
    getResolvedRawBytes: () => q4ZeroBlock,
    getResolvedFloats: () => new Float32Array(0), // Force unhydrated store float cache path
  });
  // Since all 256 dequantized weights are 0.0, float mode must render glyph index 0 ('0') for every element
  for (let i = 0; i < scene.glyphCount; i++) {
    assert.equal(scene.scaleChar[i * 2 + 1], 0, `Element ${i} must decode to 0 float glyph, not raw byte value`);
  }
});

test('Experts punch list: no fake healthy placeholders (null / n-a), no Entropy/Gini/N_eff on static priors, and no bias-vs-router RMS unit mismatch', async () => {
  const [qwen, inkling] = await Promise.all([
    loadDemoModel('qwen4_35b_a3b_nvfp4'),
    loadDemoModel('inkling_26b_nvfp4'),
  ]);

  // Construct an HF-backed model where only layer 0 has a 1D router bias prior and layers 1..47 are unmeasured
  const E = 128;
  const biasScores = Array.from({ length: E }, (_, i) => Number((0.2 + (i / E) * 0.6).toFixed(5)));
  const partialHfQwen: UnifiedModel = {
    ...qwen,
    realMoEMetrics: {
      sourceLabel: 'Live HF Router Bias (1/48L)',
      layers: {
        0: {
          layerIndex: 0,
          metricKind: 'hf_router_bias',
          sourceTensor: 'model.layers.0.mlp.gate.e_score_correction_bias',
          routerScores: biasScores,
          expertRms: undefined,
          expertRmsKind: 'unavailable',
          minRaw: -2.5,
          maxRaw: 12.0, // 1D bias maxRaw (different units from 2D router weight L2 norm!)
        },
      },
    },
  };

  // 1. Unmeasured layers (1..47) must get qualityScore: null and grade: 'n-a', and be excluded from counts and averages
  const arch = extractMoEArchitecture(partialHfQwen)!;
  assert.equal(arch.layers[0].isMeasured, true);
  assert.equal(arch.layers[1].isMeasured, false);
  assert.equal(arch.layers[1].isSyntheticDemo, false);

  const health = analyzeMoEExpertHealth(arch);
  assert.equal(health.unmeasuredCount, 47 * E);
  assert.equal(
    health.bestCount + health.healthyCount + health.redundantCount + health.degradingCount,
    E,
    'Only the 128 measured experts in layer 0 may be counted in best/healthy/redundant/degrading',
  );
  const unmeasuredMetric = health.expertMap.get(makeExpertIdKey(1, 0))!;
  assert.equal(unmeasuredMetric.qualityScore, null);
  assert.equal(unmeasuredMetric.grade, 'n-a');
  assert.ok(health.topBestExperts.every((m) => m.layerIndex === 0 && m.qualityScore !== null));
  assert.ok(health.topWorstExperts.every((m) => m.layerIndex === 0 && m.qualityScore !== null));

  const layer1RouterHealth = computeLayerRouterHealth(arch.layers[1], health);
  assert.equal(layer1RouterHealth.meanQuality, null);
  assert.equal(layer1RouterHealth.minQuality, null);
  assert.equal(layer1RouterHealth.regime, 'n-a');

  // evaluateAlignedLayerExperts on unmeasured layer 1 must return null healthScore, 'n-a' healthGrade, and null routerScore (not 55 / 'healthy' / 0.25)
  const unmeasuredCandidates = await evaluateAlignedLayerExperts({
    moeArch: arch,
    donorModel: inkling,
    activeLayerIndex: 1,
    donorLayerIndex: 1,
    healthReport: health,
    allowSyntheticFallback: true,
  });
  assert.equal(unmeasuredCandidates.length, E);
  for (const c of unmeasuredCandidates) {
    assert.equal(c.healthScore, null);
    assert.equal(c.healthGrade, 'n-a');
    assert.equal(c.routerScore, null);
  }

  // 2. Layer 0 only has a static prior (hf_router_bias, hasMeasuredRoutingSidecar=false) -> Entropy/Gini/N_eff must be null
  const layer0RouterHealth = computeLayerRouterHealth(arch.layers[0], health);
  assert.ok(layer0RouterHealth.meanQuality !== null);
  assert.equal(layer0RouterHealth.normalizedEntropy, null);
  assert.equal(layer0RouterHealth.effectiveExperts, null);
  assert.equal(layer0RouterHealth.giniImbalance, null);
  assert.equal(layer0RouterHealth.topKMassShare, null);
  assert.equal(layer0RouterHealth.regime, 'n-a');

  const overview = buildModelHealthOverview(arch, health);
  assert.equal(overview.avgNormalizedEntropy, null);
  assert.equal(overview.avgGiniImbalance, null);
  assert.equal(overview.worstLayerIndex, 0);
  assert.equal(overview.bestLayerIndex, 0);

  // 3. Unit mismatch verification: for a 1D bias layer (hf_router_bias), post-edit measuredRouterRms (2D weight L2 norm)
  // must NOT be divided by maxRaw (1D bias max) to overwrite routerScores[e], and FFN measuredRms must NOT be mixed into unavailable/router_derived expertRms
  const origBiasPrior = arch.layers[0].routerScores[5];
  const fakeDiffMap = new Map<string, MoEExpertBinaryDiff>([
    [
      makeExpertIdKey(0, 5),
      {
        layerIndex: 0,
        expertIndex: 5,
        changedBytes: 64,
        totalBytes: 1024,
        byteDiffPct: 6.25,
        l2Delta: 0.05,
        baseSha256: 'a',
        currentSha256: 'b',
        origin: 'edited',
        touchedProjections: ['gate', 'router'],
        measuredRms: 0.19,
        measuredRouterRms: 0.06,
        updatedAt: Date.now(),
      },
    ],
  ]);
  const modMap = new Map<string, MoEExpertStatus>([[makeExpertIdKey(0, 5), 'edited']]);
  const postEditBiasArch = extractMoEArchitecture(partialHfQwen, modMap, fakeDiffMap)!;
  assert.equal(
    postEditBiasArch.layers[0].routerScores[5],
    origBiasPrior,
    '1D bias prior must not be overwritten by 2D measuredRouterRms / 1D bias maxRaw',
  );
  assert.equal(
    postEditBiasArch.layers[0].expertRms[5],
    0,
    'Unavailable expertRms on bias-only layer must not mix single-expert FFN RMS with 0s across siblings',
  );
});

test('Live HF MoE 3D health detection: unstretched bias & L2 priors classify best/redundant/degrading accurately and NVFP4 U8 deep scan applies F8_E4M3 weight_scale', async () => {
  const qwenBase = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const E = 128;

  // 1. Layer 0: Unstretched 1D hf_router_bias prior clustered tightly around 0.50 (like DeepSeek-V4.1 & GLM-5.3)
  const biasPriors: number[] = [];
  for (let e = 0; e < E; e++) {
    if (e === 11) {
      biasPriors.push(0.438); // severe negative tail anomaly (-3.1 sigma)
    } else if (e < 16) {
      biasPriors.push(0.472 + (e % 4) * 0.002); // low tail dormant candidates
    } else if (e >= E - 8) {
      biasPriors.push(0.514 + (e - (E - 8)) * 0.002); // Top-K specialists
    } else {
      biasPriors.push(0.494 + ((e * 7) % 13) * 0.0012); // normal bulk around 0.50
    }
  }

  // 2. Layer 1: Unstretched 2D hf_router_weight_l2 prior in [0.32, 1.00] (like Qwen4-35B-A3B & ERGO-NVFP4)
  const l2Scores: number[] = [];
  const l2Rms: number[] = [];
  for (let e = 0; e < E; e++) {
    const score =
      e === 7
        ? 0.24 // collapsed router row norm
        : e < 18
          ? 0.36 + (e % 5) * 0.02 // low-saliency tail
          : e >= E - 8
            ? 0.88 + (e - (E - 8)) * 0.017 // Top-K high-norm specialists up to 1.00
            : 0.58 + ((e * 11) % 17) * 0.012;
    l2Scores.push(Number(Math.min(1, score).toFixed(5)));
    l2Rms.push(Number((Math.min(1, score) * 0.085).toFixed(5)));
  }

  const liveModel: UnifiedModel = {
    ...qwenBase,
    realMoEMetrics: {
      sourceLabel: 'Live HF Router Metrics · 2/4L',
      layers: {
        0: {
          layerIndex: 0,
          metricKind: 'hf_router_bias',
          sourceTensor: 'layers.0.ffn.gate.bias',
          routerScores: biasPriors,
          expertRms: undefined,
          expertRmsKind: 'unavailable',
          minRaw: 9.58,
          maxRaw: 9.89,
        },
        1: {
          layerIndex: 1,
          metricKind: 'hf_router_weight_l2',
          sourceTensor: 'layers.1.mlp.gate.weight',
          routerScores: l2Scores,
          expertRms: l2Rms,
          expertRmsKind: 'router_derived',
          minRaw: 0.0204,
          maxRaw: 0.085,
        },
      },
    },
  };

  const arch = extractMoEArchitecture(liveModel)!;
  const health = analyzeMoEExpertHealth(arch);

  // Both measured layers must detect best Top-K specialists, redundant low-tail experts, and degrading anomalies
  assert.ok(health.bestCount >= 12, `Expected Top-K specialists to be graded best, got ${health.bestCount}`);
  assert.ok(health.redundantCount >= 16, `Expected low-tail non-Top-K experts to be graded redundant, got ${health.redundantCount}`);
  assert.ok(health.degradingCount >= 2, `Expected severe negative tail experts to be graded degrading, got ${health.degradingCount}`);
  assert.equal(health.topBestExperts[0]?.grade, 'best', 'Highest qualityScore expert must be a Top-K best specialist');

  // Verify signed z-score fix: dormant low-tail expert must NOT receive higher hopeUniqueness than a Top-K specialist
  const dormantBiasExp = health.expertMap.get(makeExpertIdKey(0, 12))!;
  const topBiasExp = health.expertMap.get(makeExpertIdKey(0, E - 1))!;
  assert.ok(topBiasExp.hopeUniqueness > dormantBiasExp.hopeUniqueness);
  assert.equal(topBiasExp.grade, 'best');
  assert.equal(dormantBiasExp.grade, 'redundant');

  // Verify router_derived Top-1 expert (L1:E127, routerScore=1.0) is graded 'best' and NOT penalized as a degrading norm spike
  const topL2Exp = health.expertMap.get(makeExpertIdKey(1, E - 1))!;
  assert.equal(topL2Exp.grade, 'best');
  assert.ok((topL2Exp.qualityScore ?? 0) >= 88);

  // 3. Verify NVFP4 U8 + F8_E4M3 weight_scale streaming & fused Gate+Up support in inspectExpertDeepHealth
  const manifest = {
    repo: 'mock/ERGO-Fused-NVFP4',
    modelType: 'ergo',
    architectures: ['ErgoForCausalLM'],
    numLayers: 1,
    hiddenSize: 64,
    numExperts: 4,
    numExpertsPerTok: 2,
    vocabSize: 32000,
    contextLength: 8192,
    totalSizeBytes: 4 * 8 * 32 + 4 * 16 * 16 + 4 * 8 * 4 + 4 * 16 * 2,
    shardCount: 1,
    totalRawTensorCount: 4,
    layoutKind: 'packed_3d' as const,
    config: { model_type: 'ergo', num_local_experts: 4, num_experts_per_tok: 2, quantization_config:{quant_method:'modelopt',quant_algo:'NVFP4'} },
    tensors: [
      {
        name: 'layers.0.feed_forward.up_proj.weight',
        dtype: 'U8',
        shape: [4, 8, 32],
        byteLength: 4 * 8 * 32,
        shard: 'model-00001-of-00001.safetensors',
      },
      {
        name: 'layers.0.feed_forward.down_proj.weight',
        dtype: 'U8',
        shape: [4, 16, 16],
        byteLength: 4 * 16 * 16,
        shard: 'model-00001-of-00001.safetensors',
      },
      {name:'layers.0.feed_forward.up_proj.weight_scale',dtype:'F8_E4M3',shape:[4,8,4],byteLength:4*8*4,shard:'model-00001-of-00001.safetensors'},
      {name:'layers.0.feed_forward.down_proj.weight_scale',dtype:'F8_E4M3',shape:[4,16,2],byteLength:4*16*2,shard:'model-00001-of-00001.safetensors'},
    ],
  };

  const scaleRequests: string[] = [];
  const streamedModel = buildUnifiedModelFromHfManifest(manifest, async (_repo, tensorName, start, end) => {
    const len = Math.max(0, end - start);
    const out = new Uint8Array(len);
    if (tensorName.endsWith('_scale')) {
      scaleRequests.push(tensorName);
      // Put a massive F8_E4M3 scale spike (0x76 = 224.0) on block 0 of down_proj_scale, normal 0x38 (1.0) elsewhere
      out.fill(0x38);
      if (tensorName.includes('down_proj') && start === 0 && len > 0) {
        out[0] = 0x76;
      }
      return out;
    }
    for (let i = 0; i < len; i++) {
      out[i] = ((i * 5 + 1) % 7) + 1 | ((((i * 3 + 2) % 7) + 1) << 4);
    }
    return out;
  });

  const ergoArch = extractMoEArchitecture(streamedModel)!;
  const deepScan = await inspectExpertDeepHealth({
    arch: ergoArch,
    layerIndex: 0,
    expertIndex: 0,
  });
  assert.ok(deepScan, 'Expected deep spectral scan on streamed fused Gate+Up NVFP4 model');
  assert.ok(
    scaleRequests.some((n) => n.endsWith('up_proj.weight_scale')) &&
      scaleRequests.some((n) => n.endsWith('down_proj.weight_scale')),
    'inspectExpertDeepHealth must stream companion F8_E4M3 *.weight_scale tensors for U8 NVFP4 projections',
  );
  assert.ok(deepScan.gateRms > 0 && deepScan.upRms > 0, 'Fused up_proj must populate both gateRms and upRms');
  assert.ok(
    deepScan.downProjCrestFactor > 5.0,
    `Expected F8_E4M3 scale spike to raise downProjCrestFactor > 5.0 (got ${deepScan.downProjCrestFactor})`,
  );
});




