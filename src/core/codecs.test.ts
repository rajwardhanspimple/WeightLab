import {getMatrixDims} from './types';
import test from 'node:test';
import assert from 'node:assert/strict';
import { buildBinary3DSceneData, GLYPH_ATLAS_COUNT, MAX_EXACT_3D_WEIGHTS } from './binary3DLayout';
import {
  buildMicroLlamaGGUFBytes,
  buildMicroLlamaGradientsSafetensorsBytes,
  buildNanoClassifierONNXBytes,
  buildStandaloneGradNpyBytes,
  buildVisionPatchSafetensorsBytes,
  loadDemoModel,
  loadDemoVariantB,
} from './demoModels';
import {
  describeStandaloneJsonError,
  detectModelFormat,
  formatUnsupportedModelError,
  parseNpy,
  parseONNX,
  parseSafetensors,
  parseShardedSafetensorsStreaming,
  serializeNpy,
  serializeONNX,
  serializeSafetensors,
  validateShardPaths,
} from './formatsCodec';
import { buildGGUFHeaderBytes, parseGGUF, parseGGUFStreaming, serializeGGUF } from './ggufCodec';
import {
  decodeIEEE754Bits,
  decodeTensorBytesToFloat32,
  dequantizeBlock,
  encodeFloat32ToTensorBytes,
  f16ToF32,
  f32ToF16,
  getDtypeSpecForName,
  inspectTensorBlock,
  patchQuantizedBlockField,
  quantizeBlock,
  toggleIEEE754Bit,
} from './quantCodecs';
import {
  CompositeByteSegment,
  createCompositeByteSource,
  createMemoryByteSource,
  GGMLType,
  ggufNeToLogicalShape,
  GGUFValueType,
  logicalShapeToGgufNe,
  UnifiedModel,
} from './types';
import {
  applyBulkOp,
  applyHeadAblation,
  applyOfflineGradientStep,
  computeModelDiffSummary,
  mergeTensorArrays,
  verifyExportIntegrity,
  verifyStreamingExportIntegrity,
} from './weightMath';
import { parseWmap, recordWmap, resolveBaseTensorFloats } from './wmapCodec';

/** Real virtual-fixture geometry is preserved, but glyph coverage is limited to each tensor's own hydrated prefix. */
function assertOwnOverview(scene:ReturnType<typeof buildBinary3DSceneData>,model:UnifiedModel,targetName:string,targetRaw:Uint8Array){
  assert.equal(scene.volumes.length,model.tensors.length);
  assert.equal(scene.totalRepresentedBytes,model.tensors.reduce((a,t)=>a+t.byteLength,0));
  let totalOwnBytes=0,completeOwn=0;
  for(const v of scene.volumes){const t=model.tensors.find(t=>t.name===v.tensor.name)!;const own=t.name===targetName?targetRaw:t.previewBytes??new Uint8Array(0);const actualBytes=Math.min(own.byteLength,t.byteLength);const spec=getDtypeSpecForName(t.dtype);const actualElements=Math.min(t.elementCount,Math.floor(actualBytes/spec.bytesPerBlock)*spec.blockElements);assert.equal(v.byteLength,actualBytes,t.name);assert.equal(v.observedElements,actualElements,t.name);assert.ok(v.glyphCount<=actualElements,t.name+' must not invent coordinates');totalOwnBytes+=actualBytes;completeOwn+=actualElements;}
  assert.equal(scene.observedSourceBytes,totalOwnBytes);assert.equal(scene.observedScalarPositions,completeOwn);assert.equal(scene.isExact100Percent,false);assert.equal(scene.conduitPoints.length,0);assert.ok(scene.glyphCount>0&&scene.glyphCount<=Math.min(MAX_EXACT_3D_WEIGHTS,completeOwn));
}

test('LogicalShape reverses GGUF ne[] consistently', () => {
  assert.deepEqual(ggufNeToLogicalShape([256, 64]), [64, 256]);
  assert.deepEqual(logicalShapeToGgufNe([64, 256]), [256, 64]);
});

test('F32 → F16 rounds both signs to even at every finite midpoint', () => {
  // Every midpoint is exact in F32. Probe its two immediate F32 neighbours
  // too, including the subnormal/normal boundary and carries into an exponent.
  const probe = new Float32Array(1);
  const bits = new Uint32Array(probe.buffer);
  for (let lo = 0; lo < 0x7bff; lo++) {
    probe[0] = (f16ToF32(lo) + f16ToF32(lo + 1)) / 2;
    const middle = bits[0];
    for (let step = -1; step <= 1; step++) {
      bits[0] = middle + step;
      const expected = step === 0 ? lo + (lo & 1) : step < 0 ? lo : lo + 1;
      assert.equal(f32ToF16(probe[0]), expected);
      assert.equal(f32ToF16(-probe[0]), expected | 0x8000);
    }
  }
});

test('F16 tensor bytes preserve signed zero, ties, overflow and special values', () => {
  const values = new Float32Array([
    2 ** -25, -(2 ** -25), 1 + 2 ** -11, 1 + 3 * 2 ** -11,
    65519, 65520, -65520, Infinity, -Infinity, NaN,
  ]);
  assert.deepEqual(encodeFloat32ToTensorBytes(values, 'F16'), Uint8Array.of(
    0, 0, 0, 0x80, 0, 0x3c, 2, 0x3c,
    0xff, 0x7b, 0, 0x7c, 0, 0xfc, 0, 0x7c, 0, 0xfc, 0, 0x7e,
  ));
});

test('IEEE-754 bit toggling detects NaN/Inf on F16 exponent saturation', () => {
  const raw = encodeFloat32ToTensorBytes(new Float32Array([1.5]), 'F16');
  const decoded = decodeIEEE754Bits(raw, 'F16');
  assert.equal(decoded.totalBits, 16);
  assert.equal(decoded.isNaN, false);
  assert.equal(decoded.isInf, false);
  assert.ok(Math.abs(decoded.decodedValue - 1.5) < 1e-3);

  // Flip sign bit (MSB index 0) -> -1.5
  const neg = toggleIEEE754Bit(raw, 'F16', 0);
  assert.ok(Math.abs(neg.decodedValue - -1.5) < 1e-3);

  // Set all 5 exponent bits to 1 (bits 1..5) -> NaN since mantissa of 1.5 is non-zero
  let cur: Uint8Array = new Uint8Array(raw);
  for (let b = 1; b <= 5; b++) {
    const info = decodeIEEE754Bits(cur, 'F16');
    if (info.exponentBits[b - 1] === 0) {
      cur = toggleIEEE754Bit(cur, 'F16', b).rawBytes;
    }
  }
  const saturated = decodeIEEE754Bits(cur, 'F16');
  assert.equal(saturated.isNaN, true);
});

test('Quantization round-trip fidelity across Q8_0, Q4_0, Q4_K, Q6_K, MXFP4, NVFP4', () => {
  const vec32 = new Float32Array(32);
  for (let i = 0; i < 32; i++) vec32[i] = Math.sin(i * 0.37) * 0.8;

  for (const dtype of ['Q8_0', 'Q4_0', 'Q4_1', 'Q5_0', 'MXFP4']) {
    const encoded = quantizeBlock(vec32, dtype);
    const decoded = dequantizeBlock(encoded, dtype);
    assert.equal(decoded.length, 32);
    let maxErr = 0;
    for (let i = 0; i < 32; i++) maxErr = Math.max(maxErr, Math.abs(decoded[i] - vec32[i]));
    assert.ok(maxErr < 0.25, `${dtype} maxErr too high: ${maxErr}`);
  }

  const vec64 = new Float32Array(64);
  for (let i = 0; i < 64; i++) vec64[i] = Math.cos(i * 0.21) * 0.9;
  const nv = dequantizeBlock(quantizeBlock(vec64, 'NVFP4'), 'NVFP4');
  assert.equal(nv.length, 64);

  const vec256 = new Float32Array(256);
  for (let i = 0; i < 256; i++) vec256[i] = Math.sin(i * 0.11) * 0.75;
  for (const dtype of ['Q4_K', 'Q6_K']) {
    const enc = quantizeBlock(vec256, dtype);
    const dec = dequantizeBlock(enc, dtype);
    assert.equal(dec.length, 256);
    let maxErr = 0;
    for (let i = 0; i < 256; i++) maxErr = Math.max(maxErr, Math.abs(dec[i] - vec256[i]));
    assert.ok(maxErr < 0.15, `${dtype} maxErr too high: ${maxErr}`);
  }
});

test('Q4_0 and Q4_K single-nibble edit has zero neighbor bleed; scale edit hits full block blast radius', () => {
  const model = parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  for (const dtype of ['Q8_0', 'Q4_0', 'Q4_K']) {
    const t = model.tensors.find((x) => x.dtype === dtype);
    assert.ok(t && t.rawBytes, `Expected ${dtype} tensor in MicroLlama-4L`);
    const decoded = decodeTensorBytesToFloat32(t.rawBytes, t.dtype, t.elementCount);
    let energy = 0;
    for (let i = 0; i < decoded.length; i++) energy += decoded[i] * decoded[i];
    assert.ok(energy > 0.01, `Decoded ${dtype} tensor must have non-zero L2 energy`);
  }
  const q4Tensor = model.tensors.find((t) => t.dtype === 'Q4_0')!;
  assert.ok(q4Tensor && q4Tensor.rawBytes);

  const insp = inspectTensorBlock(q4Tensor.name, q4Tensor.rawBytes, q4Tensor.dtype, q4Tensor.logicalShape, 0, 5, 0, q4Tensor.byteOffset);
  assert.equal(insp.blastRadiusCoords.length, 32);

  const nibbleField = insp.fields.find((f) => f.kind === 'nibble')!;
  const newNibble = (nibbleField.decodedValue + 3) % 16;
  const nibblePatch = patchQuantizedBlockField(insp, nibbleField.id, newNibble);
  assert.equal(nibblePatch.affectedCount, 1, 'Nibble edit must mutate ONLY 1 weight (zero neighbor bleed)');

  const scaleField = insp.fields.find((f) => f.kind === 'scale')!;
  const scalePatch = patchQuantizedBlockField(insp, scaleField.id, scaleField.decodedValue * 2.0 + 0.05);
  assert.ok(scalePatch.affectedCount > 1, 'Scale edit must affect block neighbors');
});

test('GGUF v3 enforces C-reader invariants (no nested arrays, power-of-two alignment, OOB rejection)', () => {
  assert.throws(
    () =>
      serializeGGUF(
        [{ key: 'bad.nested', valueType: 'ARRAY', ggufTypeId: GGUFValueType.ARRAY, arrayElemTypeId: GGUFValueType.ARRAY, value: [] }],
        [],
        32,
      ),
    /nested GGUF ARRAY/i,
  );

  assert.throws(
    () =>
      serializeGGUF(
        [{ key: 'general.alignment', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: 24 }],
        [],
        24,
      ),
    /power of two/i,
  );

  // Truncated buffer triggers strict OOB check
  const valid = buildMicroLlamaGGUFBytes('base');
  const truncated = valid.subarray(0, valid.byteLength - 64);
  assert.throws(() => parseGGUF(truncated, 'truncated.gguf'), /Out-of-bounds tensor/i);
});

test('GGUF round-trip export passes SHA-256 verification for 100% of untouched tensors', async () => {
  const model = parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  const target = model.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  const origFloats = resolveBaseTensorFloats(target);
  const res = applyBulkOp(
    origFloats,
    target.logicalShape,
    { rowStart: 0, rowEnd: 3, colStart: 0, colEnd: 3, outerIndex: 0 },
    { kind: 'scale', factor: 1.5 },
  );
  const patchedBytes = encodeFloat32ToTensorBytes(res.nextValues, target.dtype);

  const exported = serializeGGUF(
    model.metadata,
    model.tensors.map((t) => ({
      name: t.name,
      dtype: t.dtype,
      ggmlTypeId: t.ggmlTypeId,
      logicalShape: t.logicalShape,
      rawBytes: t.name === target.name ? patchedBytes : t.rawBytes!,
    })),
    model.alignment,
  );

  const report = await verifyExportIntegrity(
    model,
    exported,
    'gguf',
    new Set([target.name]),
    new Set(),
    false,
    false,
  );

  assert.equal(report.passed, true);
  assert.equal(report.modifiedTensorCount, 1);
  assert.equal(report.verifiedUntouchedCount, report.untouchedTensorCount);
  assert.ok(report.untouchedTensorCount >= 30);
});

test('SafeTensors, ONNX, and NumPy .npy round-trip codecs and shard path-traversal defense', () => {
  // Shard path-traversal defense
  assert.equal(validateShardPaths({ w: '../escape.safetensors' }).valid, false);
  assert.equal(validateShardPaths({ w: 'model-00001-of-00002.safetensors' }).valid, true);

  // SafeTensors round-trip
  const st = parseSafetensors(buildVisionPatchSafetensorsBytes(), 'VisionPatch-Tiny.safetensors');
  assert.ok(st.tensors.length > 10);
  const stOut = serializeSafetensors(
    st.metadata,
    st.tensors.map((t) => ({ name: t.name, dtype: t.dtype, logicalShape: t.logicalShape, rawBytes: t.rawBytes! })),
  );
  const stRe = parseSafetensors(stOut, 're.safetensors');
  assert.equal(stRe.tensors.length, st.tensors.length);

  // ONNX protobuf round-trip
  const onnx = parseONNX(buildNanoClassifierONNXBytes(), 'NanoClassifier-MLP.onnx');
  assert.equal(onnx.tensors.length, 5);
  assert.equal(onnx.graph.nodes.length, 8);
  const onnxOut = serializeONNX(
    onnx,
    onnx.metadata,
    onnx.tensors.map((t) => ({ name: t.name, dtype: t.dtype, logicalShape: t.logicalShape, rawBytes: t.rawBytes! })),
  );
  const onnxRe = parseONNX(onnxOut, 're.onnx');
  assert.equal(onnxRe.tensors.length, 5);
  assert.equal(onnxRe.graph.nodes.length, 8);

  // NumPy .npy round-trip
  const npy = parseNpy(buildStandaloneGradNpyBytes(), 'grad.npy');
  assert.deepEqual(npy.tensors[0].logicalShape, [64, 64]);
  const npyOut = serializeNpy({
    name: npy.tensors[0].name,
    dtype: npy.tensors[0].dtype,
    logicalShape: npy.tensors[0].logicalShape,
    rawBytes: npy.tensors[0].rawBytes!,
  });
  const npyRe = parseNpy(npyOut, 're.npy');
  assert.deepEqual(npyRe.tensors[0].logicalShape, [64, 64]);
});

test('.wmap v1 records zero-weight topography snapshot and reconstructs standalone with SHA-256 check', async () => {
  const model = parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  const { bytes } = await recordWmap(
    model,
    (name) => resolveBaseTensorFloats(model.tensors.find((t) => t.name === name)!),
    { resolution: 32 },
  );
  const standalone = await parseWmap(bytes, 'MicroLlama-4L.wmap');
  assert.equal(standalone.isReadOnly, true);
  assert.equal(standalone.tensors.length, model.tensors.length);
  assert.ok(standalone.tensors[0].wmapTile);
  assert.equal(standalone.tensors[0].rawBytes, undefined, '.wmap must NOT store runnable raw weights');

  // Corrupting payload must fail SHA-256 checksum
  const corrupted = new Uint8Array(bytes);
  corrupted[corrupted.length - 1] ^= 0xff;
  await assert.rejects(() => parseWmap(corrupted, 'corrupt.wmap'), /checksum mismatch/i);
});

test('Offline gradient step (W - eta*G), head ablation, and SLERP diff/merge math', () => {
  const base = parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  const variantB = loadDemoVariantB();
  const grads = parseSafetensors(buildMicroLlamaGradientsSafetensorsBytes(), 'grads.safetensors');

  // Offline gradient step
  const wRec = base.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  const gRec = grads.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  const w = resolveBaseTensorFloats(wRec);
  const g = resolveBaseTensorFloats(gRec);
  const step = applyOfflineGradientStep(w, g, 0.1);
  assert.ok(step.affectedCount > 0);
  assert.ok(Math.abs(step.nextWeights[0] - (w[0] - 0.1 * g[0])) < 1e-5);

  // Attention-head ablation
  const ablated = applyHeadAblation(w, wRec.logicalShape, 4, [0], 0);
  assert.ok(ablated.l2After < ablated.l2Before);
  assert.equal(ablated.nextValues[0], 0);

  // Diff & SLERP merge
  const diff = computeModelDiffSummary(
    base,
    variantB,
    (n) => resolveBaseTensorFloats(base.tensors.find((x) => x.name === n)!),
    (n) => resolveBaseTensorFloats(variantB.tensors.find((x) => x.name === n)!),
  );
  assert.ok(diff.length >= 20);
  const bRec = variantB.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  const wb = resolveBaseTensorFloats(bRec);
  const merged = mergeTensorArrays(w, wb, 'slerp', 0.5);
  assert.equal(merged.length, w.length);
  assert.ok(Number.isFinite(merged[0]));
});

test('Precision promotion changes tensor dtype to F16 cleanly on GGUF export', () => {
  const base = parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  const target = base.tensors.find((t) => t.dtype === 'Q4_0')!;
  const floats = decodeTensorBytesToFloat32(target.rawBytes!, target.dtype, target.elementCount);
  const promotedBytes = encodeFloat32ToTensorBytes(floats, 'F16');

  const out = serializeGGUF(
    base.metadata,
    base.tensors.map((t) =>
      t.name === target.name
        ? { name: t.name, dtype: 'F16', ggmlTypeId: GGMLType.F16, logicalShape: t.logicalShape, rawBytes: promotedBytes }
        : { name: t.name, dtype: t.dtype, ggmlTypeId: t.ggmlTypeId, logicalShape: t.logicalShape, rawBytes: t.rawBytes! },
    ),
    base.alignment,
  );
  const re = parseGGUF(out, 'promoted.gguf');
  assert.equal(re.tensors.find((t) => t.name === target.name)?.dtype, 'F16');
});

test('3D binary text layout places 100% of every weight faithfully in stack, bytestream, and tensor-cube modes', () => {
  const model = parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  const getRaw = (name: string) => model.tensors.find((t) => t.name === name)?.rawBytes ?? new Uint8Array(0);
  const getFloats = (name: string) => resolveBaseTensorFloats(model.tensors.find((t) => t.name === name)!);

  // 1. Architecture stack: EVERY SINGLE WEIGHT of all 39 tensors rendered as 0/1 text glyphs
  const arch = buildBinary3DSceneData({
    model,
    selectedTensorName: 'blk.0.attn_q.weight',
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: getRaw,
    getResolvedFloats: getFloats,
  });
  assert.equal(arch.volumes.length, model.tensors.length);
  assert.equal(arch.isExact100Percent, true);
  assert.equal(arch.glyphCount, model.totalParams, 'must render 100% of all 275,072 weights');
  assert.equal(arch.positions.length, arch.glyphCount * 3);
  assert.equal(arch.scaleChar.length, arch.glyphCount * 2);
  assert.equal(arch.colorsU8.length, arch.glyphCount * 3);
  assert.ok(arch.cornerTickPoints.length > 0);
  assert.equal(arch.conduitPoints.length,0,'stored descriptors do not establish execution edges');
  let zeros = 0;
  let ones = 0;
  for (let i = 0; i < arch.glyphCount; i++) {
    const ch = arch.scaleChar[i * 2 + 1];
    assert.ok(ch === 0 || ch === 1, 'bits mode must emit strictly 0/1 glyphs');
    if (ch === 0) zeros++;
    else ones++;
  }
  assert.ok(zeros > 50_000 && ones > 50_000, 'binary text sculpture must reflect real 0/1 entropy across all weights');

  // 2. File byte stream: volumes ordered strictly by ascending file byteOffset with 100% weight coverage
  const stream = buildBinary3DSceneData({
    model,
    selectedTensorName: 'blk.0.attn_q.weight',
    modifiedTensorNames: new Set(),
    glyphMode: 'hex',
    layoutMode: 'bytestream',
    colorMode: 'dtype',
    colormap: 'cyan_amber',
    getResolvedRawBytes: getRaw,
    getResolvedFloats: getFloats,
  });
  assert.equal(stream.volumes.length, model.tensors.length);
  assert.equal(stream.glyphCount, model.totalParams);
  for (let i = 1; i < stream.volumes.length; i++) {
    assert.ok(stream.volumes[i].tensor.byteOffset >= stream.volumes[i - 1].tensor.byteOffset);
  }
  for (let i = 0; i < stream.glyphCount; i++) {
    const ch = stream.scaleChar[i * 2 + 1];
    assert.ok(ch >= 0 && ch < 16, 'hex mode must emit 0..F');
  }

  // 3. Tensor bit-cube: first 8 glyphs match exact MSB-to-LSB bits of byte 0
  const cube = buildBinary3DSceneData({
    model,
    selectedTensorName: 'blk.0.attn_q.weight',
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'tensor-cube',
    colorMode: 'role',
    colormap: 'cyan_amber',
    selectedCell: { row: 0, col: 0 },
    getResolvedRawBytes: getRaw,
    getResolvedFloats: getFloats,
  });
  const byte0 = getRaw('blk.0.attn_q.weight')[0];
  assert.equal(cube.isExact100Percent, true);
  for (let bit = 0; bit < 8; bit++) {
    assert.equal(cube.scaleChar[bit * 2 + 1], (byte0 >> (7 - bit)) & 1);
  }

  // 4. Float mode emits valid magnitude digits 0..9 across all 275,072 weights
  const flt = buildBinary3DSceneData({
    model,
    selectedTensorName: 'blk.0.attn_q.weight',
    modifiedTensorNames: new Set(),
    glyphMode: 'float',
    layoutMode: 'architecture',
    colorMode: 'magnitude',
    colormap: 'cyan_amber',
    getResolvedRawBytes: getRaw,
    getResolvedFloats: getFloats,
  });
  assert.equal(flt.glyphCount, model.totalParams);
  for (let i = 0; i < flt.glyphCount; i++) {
    const ch = flt.scaleChar[i * 2 + 1];
    assert.ok(ch >= 0 && ch < GLYPH_ATLAS_COUNT);
  }

  // 5. Exploded Horizontal Layer Plates mode separates all 6 layers into distinct vertically stacked plates with 100% weight coverage
  const exploded = buildBinary3DSceneData({
    model,
    selectedTensorName: 'blk.0.attn_q.weight',
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'exploded',
    colorMode: 'role',
    colormap: 'cyan_amber',
    spread: 1.0,
    getResolvedRawBytes: getRaw,
    getResolvedFloats: getFloats,
  });
  assert.equal(exploded.isExact100Percent, true);
  assert.equal(exploded.glyphCount, model.totalParams, 'exploded mode must render 100% of weights across horizontal plates');
  assert.equal(exploded.plateFrames.length, 6, 'MicroLlama-4L must produce 6 distinct horizontal layer plates (EMBD, BLK.0..3, HEAD)');
  for (let i = 1; i < exploded.plateFrames.length; i++) {
    assert.ok(
      exploded.plateFrames[i].y - exploded.plateFrames[i - 1].y >= 4.0,
      'exploded plates must be distinctly separated vertically along Y',
    );
  }
});

test('3D Tensor Binary & Code Editor lays out 100% of raw bytes with exact bits, hex bytecode, and pick hitboxes', async () => {
  const { buildTensorEditor3DData, describeTensorByte } = await import('./tensorEditor3DLayout');
  const model = parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  const target = model.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  const raw = new Uint8Array(target.rawBytes!);
  const floats = resolveBaseTensorFloats(target);

  const editor = buildTensorEditor3DData({
    tensor: target,
    dtype: target.dtype,
    rawBytes: raw,
    baseRawBytes: target.rawBytes,
    floats,
    selectedByteIndex: 0,
    selectedBitIndex: 0,
    viewMode: 'all-binary-hex',
  });

  assert.equal(editor.totalBytes, raw.byteLength);
  assert.equal(editor.renderedBytes, raw.byteLength, 'all bytes of 4.3KB tensor must be rendered in 3D');
  assert.equal(editor.glyphCount, raw.byteLength * 10, '8 binary bits + 2 hex nibbles per byte');
  assert.ok(editor.pickHitboxes.length >= 128 * 9, 'active slice must expose direct 3D hitboxes for every bit and hex byte');

  // Verify first 8 glyphs match exact MSB..LSB bits of byte 0 and next 2 match hex nibbles of byte 0
  const b0 = raw[0];
  for (let bit = 0; bit < 8; bit++) {
    assert.equal(editor.scaleChar[bit * 2 + 1], (b0 >> (7 - bit)) & 1);
  }
  assert.equal(editor.scaleChar[8 * 2 + 1], (b0 >> 4) & 0xf);
  assert.equal(editor.scaleChar[9 * 2 + 1], b0 & 0xf);

  // Verify flipping MSB bit updates descriptor & hex deterministically
  const flipped = new Uint8Array(raw);
  flipped[0] = b0 ^ 0x80;
  const desc = describeTensorByte(target, target.dtype, flipped, raw, floats, 0);
  assert.equal(desc.isModified, true);
  assert.equal(desc.byteValue, b0 ^ 0x80);
  assert.equal(desc.isHeaderByte, true);
});

test('Q3_K quantize/dequantize block codec round-trips 256 weights in 110 bytes', () => {
  const vec256 = new Float32Array(256);
  for (let i = 0; i < 256; i++) vec256[i] = Math.sin(i * 0.13) * 0.65;
  const encoded = quantizeBlock(vec256, 'Q3_K');
  assert.equal(encoded.byteLength, 110);
  const decoded = dequantizeBlock(encoded, 'Q3_K');
  assert.equal(decoded.length, 256);
  let sumSqErr = 0;
  let sumSqSig = 0;
  for (let i = 0; i < 256; i++) {
    const e = decoded[i] - vec256[i];
    sumSqErr += e * e;
    sumSqSig += vec256[i] * vec256[i];
  }
  const relRmse = Math.sqrt(sumSqErr / Math.max(1e-9, sumSqSig));
  assert.ok(relRmse < 0.35, `Q3_K relative RMSE too high: ${relRmse}`);
});

test('Zero-RAM streaming GGUF parser reads only header and hydrates individual slices on demand', async () => {
  const fullBytes = buildMicroLlamaGGUFBytes('base');
  let maxEndRead = 0;
  const instrumentedSource = {
    name: 'MicroLlama-4L.gguf',
    size: fullBytes.byteLength,
    readSlice: async (start: number, end: number) => {
      if (end > maxEndRead) maxEndRead = end;
      return fullBytes.subarray(start, end);
    },
  };

  const streamed = await parseGGUFStreaming(instrumentedSource, 'MicroLlama-4L.gguf');
  assert.equal(streamed.isDiskBacked, true);
  assert.equal(streamed.tensors.length, 39);
  assert.equal(streamed.tensors[0].rawBytes, undefined, 'streaming parse must NOT preload tensor payloads into RAM');
  assert.ok(streamed.tensors[0].source, 'each tensor must retain its ByteSliceSource handle');

  // On-demand single-tensor hydration matches full in-memory parse bit-for-bit
  const inMem = parseGGUF(fullBytes, 'MicroLlama-4L.gguf');
  const targetStream = streamed.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  const targetMem = inMem.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  const hydrated = await targetStream.source!.readSlice(
    targetStream.byteOffset,
    targetStream.byteOffset + targetStream.byteLength,
  );
  assert.deepEqual(hydrated, targetMem.rawBytes);
});

test('Multi-shard SafeTensors streaming merges shards and blocks path traversal in .index.json', async () => {
  const s1Bytes = serializeSafetensors(
    [{ key: 'general.architecture', valueType: 'STRING', value: 'qwen2' }],
    [
      {
        name: 'model.layers.0.self_attn.q_proj.weight',
        dtype: 'F16',
        logicalShape: [32, 32],
        rawBytes: encodeFloat32ToTensorBytes(new Float32Array(1024).fill(0.25), 'F16'),
      },
    ],
  );
  const s2Bytes = serializeSafetensors(
    [],
    [
      {
        name: 'model.layers.1.mlp.down_proj.weight',
        dtype: 'F16',
        logicalShape: [32, 32],
        rawBytes: encodeFloat32ToTensorBytes(new Float32Array(1024).fill(-0.5), 'F16'),
      },
    ],
  );

  const indexJson = JSON.stringify({
    weight_map: {
      'model.layers.0.self_attn.q_proj.weight': 'model-00001-of-00002.safetensors',
      'model.layers.1.mlp.down_proj.weight': 'model-00002-of-00002.safetensors',
    },
  });

  const merged = await parseShardedSafetensorsStreaming(
    [
      createMemoryByteSource(s1Bytes, 'model-00001-of-00002.safetensors'),
      createMemoryByteSource(s2Bytes, 'model-00002-of-00002.safetensors'),
    ],
    indexJson,
  );

  assert.equal(merged.isDiskBacked, true);
  assert.equal(merged.tensors.length, 2);
  assert.equal(merged.sourceFiles?.length, 2);
  assert.equal(merged.tensors[0].sourceShardName, 'model-00001-of-00002.safetensors');
  assert.equal(merged.tensors[1].sourceShardName, 'model-00002-of-00002.safetensors');

  // Path traversal in index.json must throw
  const badIndex = JSON.stringify({
    weight_map: { 'model.layers.0.self_attn.q_proj.weight': '../secrets.safetensors' },
  });
  await assert.rejects(
    () =>
      parseShardedSafetensorsStreaming(
        [createMemoryByteSource(s1Bytes, 'model-00001-of-00002.safetensors')],
        badIndex,
      ),
    /unsafe shard path/i,
  );
});

test('1.22 GB 24-layer Inkling-2-Mini preset parses via zero-RAM streaming, scales 3D stack/exploded plates, and passes streaming SHA-256 export', async () => {
  const big = await loadDemoModel('bigllm_2b_stream');
  assert.equal(big.isDiskBacked, true);
  assert.equal(big.tensors.length, 219, '24 layers * 9 + embedding + output_norm + output = 219 tensors');
  assert.ok(big.totalParams > 1_500_000_000, `Expected >1.5B params, got ${big.totalParams}`);
  assert.ok(big.byteSize > 1_000_000_000, `Expected >1 GB byteSize, got ${big.byteSize}`);

  // Hydrate one Q4_K tensor slice on demand from the 1.22 GB virtual disk source
  const qProj = big.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  const qRaw = await qProj.source!.readSlice(qProj.byteOffset, qProj.byteOffset + qProj.byteLength);
  assert.equal(qRaw.byteLength, qProj.byteLength);
  const qFloats = decodeTensorBytesToFloat32(qRaw, qProj.dtype, qProj.elementCount);
  assert.equal(qFloats.length, qProj.elementCount);

  // Build 3D Stack & Exploded scenes cleanly within MAX_EXACT_3D_WEIGHTS budget
  const getRaw = (name: string) => (name === qProj.name ? qRaw : new Uint8Array(0));
  const getFloats = (name: string) => (name === qProj.name ? qFloats : new Float32Array(0));

  const stack = buildBinary3DSceneData({
    model: big,
    selectedTensorName: qProj.name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: getRaw,
    getResolvedFloats: getFloats,
  });
  assert.equal(stack.isExact100Percent, false);
  assertOwnOverview(stack,big,qProj.name,qRaw);
  assert.ok(stack.totalRepresentedBytes > 1_000_000_000);

  const exploded = buildBinary3DSceneData({
    model: big,
    selectedTensorName: qProj.name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'exploded',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: getRaw,
    getResolvedFloats: getFloats,
  });
  assert.equal(exploded.plateFrames.length, 26, 'EMBD + 24 transformer blocks + HEAD = 26 exploded plates');
  assertOwnOverview(exploded,big,qProj.name,qRaw);
  assert.ok(exploded.sceneBounds.maxY - exploded.sceneBounds.minY > 40);

  // Zero-RAM streaming export + SHA-256 spot-check verification with 1 patched byte in blk.0.attn_q.weight
  const patchedQ = new Uint8Array(qRaw);
  patchedQ[16] ^= 0x0f;
  const streamTensors = big.tensors.map((t) => ({
    name: t.name,
    dtype: t.dtype,
    ggmlTypeId: t.ggmlTypeId,
    logicalShape: t.logicalShape,
    byteLength: t.byteLength,
    rawBytes: t.name === qProj.name ? patchedQ : undefined,
    source: t.name === qProj.name ? undefined : t.source,
    sourceByteOffset: t.name === qProj.name ? undefined : t.byteOffset,
  }));
  const { headerBytes, dataSectionOffset, tensorRelOffsets } = buildGGUFHeaderBytes(
    big.metadata,
    streamTensors,
    big.alignment || 32,
  );
  const segs: CompositeByteSegment[] = [{ kind: 'bytes', bytes: headerBytes }];
  let cur = dataSectionOffset;
  for (let i = 0; i < streamTensors.length; i++) {
    const st = streamTensors[i];
    const targetPos = dataSectionOffset + tensorRelOffsets[i];
    if (targetPos > cur) {
      segs.push({ kind: 'zeros', length: targetPos - cur });
      cur = targetPos;
    }
    if (st.rawBytes) segs.push({ kind: 'bytes', bytes: st.rawBytes });
    else segs.push({ kind: 'slice', source: st.source!, start: st.sourceByteOffset!, length: st.byteLength });
    cur += st.byteLength;
  }
  const composite = createCompositeByteSource(segs, 'Inkling-2-Mini-2B-Q4_K_M.edited.gguf');
  const report = await verifyStreamingExportIntegrity(
    big,
    composite,
    'gguf',
    new Set([qProj.name]),
    new Set(),
    false,
    false,
  );
  assert.equal(report.passed, true, `Streaming verification failed: ${JSON.stringify(report.invariantChecks)}`);
  assert.equal(report.isStreamingExport, true);
  assert.equal(report.modifiedTensorCount, 1);
  assert.ok(report.verifiedUntouchedCount >= 10);
  assert.equal(report.verifiedUntouchedCount, report.sampledUntouchedCount);
  assert.equal((report.sampledUntouchedCount ?? 0) + (report.untouchedSkipped ?? 0), report.untouchedTensorCount);
});

test('Stored matrix coefficient engine verifies own exact scalar positions across MicroLlama, declared ONNX and bounded unhydrated Inkling', async () => {
  const {buildNeuron3DSceneData,computeConnectedPath,EDGE_KIND_RESIDUAL,getNeuronMeta,storedMatrixInventory}=await import('./neuron3DLayout');
  const llama=parseGGUF(buildMicroLlamaGGUFBytes('base'),'MicroLlama-4L.gguf');
  const q=llama.tensors.find(t=>t.name==='blk.0.attn_q.weight')!;
  const get=(name:string)=>{const t=llama.tensors.find(t=>t.name===name)!;return resolveBaseTensorFloats(t);};
  const params={model:llama,layoutMode:'stack' as const,synapseScope:'exact-matrix' as const,selectedTensorName:q.name,modifiedTensorNames:new Set<string>(),colormap:'cyan_amber' as const,getResolvedFloats:get};
  const stack=buildNeuron3DSceneData(params),dims=getMatrixDims(q.logicalShape),direct=get(q.name);
  assert.equal(stack.architectureKind,'stored-matrix');assert.equal(stack.totalScopeSynapses,dims.rows*dims.cols);assert.equal(stack.renderedNeuronCount,dims.rows+dims.cols);assert.equal(stack.edgeCount,dims.rows*dims.cols);
  for(let i=0;i<stack.edgeCount;i++){assert.equal(stack.edgeWeight[i],direct[i]);assert.equal(stack.edgeRow[i],Math.floor(i/dims.cols));assert.equal(stack.edgeCol[i],i%dims.cols);assert.equal(stack.edgeFlatIndex[i],i);assert.notEqual(stack.edgeKind[i],EDGE_KIND_RESIDUAL);assert.equal(stack.edgeTensorNames[stack.edgeTensorIdx[i]],q.name);}
  const row=stack.banks.find(x=>x.axis==='row')!,meta=getNeuronMeta(stack,row.startId)!;assert.equal(meta.axis,'row');assert.equal(meta.neuronIndex,0);assert.equal(meta.declaredIncidentCount,dims.cols);const trace=computeConnectedPath(stack,row.startId)!;assert.equal(trace.totalIncomingCount,dims.cols);assert.equal(trace.totalOutgoingCount,0);
  const incident=buildNeuron3DSceneData({...params,synapseScope:'exact-neuron',focusedAxis:{tensorName:q.name,outerIndex:0,axis:'column',index:5}});assert.equal(incident.edgeCount,dims.rows);assert.deepEqual([...incident.edgeCol],new Array(dims.rows).fill(5));assert.equal(incident.renderedNeuronCount,dims.rows+1);
  const exploded=buildNeuron3DSceneData({...params,layoutMode:'exploded'});assert.deepEqual([...exploded.edgeWeight],[...stack.edgeWeight]);
  const mlp=await loadDemoModel('nanoclassifier_onnx');const m=buildNeuron3DSceneData({model:mlp,layoutMode:'stack',selectedTensorName:mlp.tensors[0].name,modifiedTensorNames:new Set(),colormap:'cyan_amber',getResolvedFloats:n=>resolveBaseTensorFloats(mlp.tensors.find(t=>t.name===n)!)});
  assert.equal(m.architectureKind,'stored-matrix');assert.equal(m.totalModelSynapses,mlp.tensors.filter(t=>t.logicalShape.length>=2).reduce((s,t)=>s+t.elementCount,0));
  for(let i=0;i<m.edgeCount;i++){const f=getNeuronMeta(m,m.edgeFrom[i])!,t=getNeuronMeta(m,m.edgeTo[i])!;assert.equal(f.tensorName,t.tensorName);assert.equal(f.outerIndex,t.outerIndex);}
  const big=await loadDemoModel('bigllm_2b_stream'),q0=big.tensors.find(t=>t.name==='blk.0.attn_q.weight')!;
  const bigParams={model:big,layoutMode:'stack' as const,selectedTensorName:q0.name,modifiedTensorNames:new Set<string>(),colormap:'cyan_amber' as const,getResolvedFloats:()=>new Float32Array(0),getResolvedRawBytes:()=>new Uint8Array(0)};
  const missing=buildNeuron3DSceneData(bigParams);assert.equal(missing.totalModelSynapses,storedMatrixInventory(big).declaredCoordinates);assert.equal(missing.edgeCount,0);assert.equal(missing.pageMissingCoefficients,missing.pageDeclaredCoefficients);assert.equal(missing.hasExactWeightData,false);assert.ok(missing.renderedNeuronCount>0);assert.ok(missing.totalSynapsePages>1);
  const raw=await q0.source!.readSlice(q0.byteOffset,q0.byteOffset+q0.byteLength),hydrated=buildNeuron3DSceneData({...bigParams,getResolvedRawBytes:n=>n===q0.name?raw:new Uint8Array(0)});assert.equal(hydrated.edgeCount,hydrated.pageDeclaredCoefficients);assert.ok(hydrated.edgeCount>0);assert.deepEqual([...hydrated.edgeWeight.slice(0,16)],[...decodeTensorBytesToFloat32(raw,q0.dtype,q0.elementCount,16)]);
});

test('All 6 selectable 3D model shapes & exact zero-averaging LOD paging work across 3D Model and 3D Neurons', async () => {
  const { MODEL_3D_SHAPES, projectPointToShape } = await import('./shape3D');
  const { buildNeuron3DSceneData } = await import('./neuron3DLayout');

  assert.equal(MODEL_3D_SHAPES.length, 6);
  const bounds = { minX: -8, maxX: 8, minY: -10, maxY: 10, minZ: -4, maxZ: 4 };

  // Pure projection produces finite distinct coordinates for every shape
  for (const shape of MODEL_3D_SHAPES) {
    const pA = projectPointToShape(-4, -5, 2, bounds, shape.id, false);
    const pB = projectPointToShape(4, 5, -2, bounds, shape.id, false);
    assert.ok(pA.every((v) => Number.isFinite(v)), `${shape.id} must produce finite coords`);
    assert.ok(pB.every((v) => Number.isFinite(v)), `${shape.id} must produce finite coords`);
    assert.ok(Math.hypot(pA[0] - pB[0], pA[1] - pB[1], pA[2] - pB[2]) > 1.0, `${shape.id} must separate points in 3D space`);
  }

  const llama = parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  const getRaw = (name: string) => llama.tensors.find((t) => t.name === name)?.rawBytes ?? new Uint8Array(0);
  const getFloats = (name: string) => resolveBaseTensorFloats(llama.tensors.find((t) => t.name === name)!);

  // 3D Binary Model preserves 100% exact 275,072 weights across all 6 3D shapes
  for (const shape of MODEL_3D_SHAPES) {
    const m3d = buildBinary3DSceneData({
      model: llama,
      selectedTensorName: 'blk.0.attn_q.weight',
      modifiedTensorNames: new Set(),
      glyphMode: 'bits',
      layoutMode: 'architecture',
      modelShape: shape.id,
      lodScope: 'all',
      colorMode: 'role',
      colormap: 'cyan_amber',
      getResolvedRawBytes: getRaw,
      getResolvedFloats: getFloats,
    });
    assert.equal(m3d.modelShape, shape.id);
    assert.equal(m3d.isExact100Percent, true);
    assert.equal(m3d.glyphCount, llama.totalParams);
  }

  // Exact-layer & Exact-tensor zero-averaging LOD paging on Inkling-2-Mini 2B
  const big = await loadDemoModel('bigllm_2b_stream');
  const bigTensorExact = buildBinary3DSceneData({
    model: big,
    selectedTensorName: 'blk.0.attn_q.weight',
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    modelShape: 'sphere',
    lodScope: 'exact-tensor',
    exactPage: 1,
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: (n) => big.tensors.find((t) => t.name === n)?.previewBytes ?? new Uint8Array(0),
    getResolvedFloats: () => new Float32Array(0),
  });
  assert.equal(bigTensorExact.lodScope, 'exact-tensor');
  assert.equal(bigTensorExact.modelShape, 'sphere');
  assert.equal(bigTensorExact.exactPage, 1);
  assert.equal(bigTensorExact.exactWindowStart, 262_144);
  assert.equal(bigTensorExact.glyphCount,0,'later page is unavailable from own prefix, never modulo repeated');
  const q=big.tensors.find(t=>t.name==='blk.0.attn_q.weight')!;
  const ownFull=await q.source!.readSlice(q.byteOffset,q.byteOffset+q.byteLength);
  const hydratedPage=buildBinary3DSceneData({model:big,selectedTensorName:q.name,modifiedTensorNames:new Set(),glyphMode:'bits',layoutMode:'architecture',modelShape:'sphere',lodScope:'exact-tensor',exactPage:1,colorMode:'role',colormap:'cyan_amber',getResolvedRawBytes:n=>n===q.name?ownFull:new Uint8Array(),getResolvedFloats:()=>new Float32Array(0)});
  assert.equal(hydratedPage.glyphCount,262144,'same exact page with actual hydrated bytes still renders completely');
  assert.ok(bigTensorExact.totalExactPages > 1);
  assert.equal(bigTensorExact.isExact100Percent, false, 'Paged multi-page exact-tensor view must not claim 100% full-model exactness');

  // 3D Neurons preserves physical matrix rows/columns and stored coefficient edges across all 6 3D shapes
  for (const shape of MODEL_3D_SHAPES) {
    const n3d = buildNeuron3DSceneData({
      model: llama,
      layoutMode: 'stack',
      modelShape: shape.id,
      selectedTensorName: 'blk.0.attn_q.weight',
      modifiedTensorNames: new Set(),
      colormap: 'cyan_amber',
      getResolvedFloats: getFloats,
    });
    assert.equal(n3d.modelShape, shape.id);
    assert.equal(n3d.architectureKind,"stored-matrix");
    assert.ok(n3d.renderedNeuronCount>0);assert.equal(n3d.edgeCount,n3d.renderedSynapseCount);assert.equal(n3d.edgeKind.includes(2),false);
  }
});

test('Inkling-2-Mini 2B full parameters load fast with pre-populated previews, bit-exact Q4_K/Q6_K fast-path decode, and fast 3D layout + stats', async () => {
  const { DEFAULT_STARTUP_DEMO_ID, DEMO_FIXTURES } = await import('./demoModels');
  const { computeTensorStats } = await import('./weightMath');
  assert.equal(DEFAULT_STARTUP_DEMO_ID, 'visionpatch_safetensors', 'Default startup fixture should be compact VisionPatch-Tiny SafeTensors');
  assert.equal(DEMO_FIXTURES[0].id, 'visionpatch_safetensors', 'VisionPatch-Tiny should be first in DEMO_FIXTURES');
  assert.equal(DEMO_FIXTURES[0].group, 'compact', 'Compact offline fixtures should be ordered first');
  const firstLargeIdx = DEMO_FIXTURES.findIndex((f) => f.group === 'large');
  const firstLiveHfIdx = DEMO_FIXTURES.findIndex((f) => f.group === 'live_hf');
  assert.ok(firstLargeIdx > 0, 'Large virtual & MoE offline fixtures should follow compact fixtures');
  assert.ok(firstLiveHfIdx > firstLargeIdx, 'Live HF presets should be ordered last');
  for (const expectedId of ['inkling_26b_nvfp4', 'qwen4_35b_a3b_nvfp4', 'bigllm_26b_stream', 'bigllm_2b_stream'] as const) {
    assert.ok(
      DEMO_FIXTURES.some((f) => f.id === expectedId && f.group === 'large'),
      `Large offline fixture ${expectedId} should remain selectable`,
    );
  }
  const startupModel = await loadDemoModel(DEFAULT_STARTUP_DEMO_ID);
  assert.ok(startupModel.byteSize < 10 * 1024 * 1024, `Default startup fixture should be < 10 MB (got ${startupModel.byteSize})`);

  // Verify zero-alloc fast-path Q4_K & Q6_K match reference dequantizeBlock bit-for-bit
  const sample512 = new Float32Array(512);
  for (let i = 0; i < 512; i++) sample512[i] = Math.sin(i * 0.07) * 0.55 + Math.cos(i * 0.23) * 0.25;
  for (const dt of ['Q4_K', 'Q6_K'] as const) {
    const b0 = quantizeBlock(sample512.subarray(0, 256), dt);
    const b1 = quantizeBlock(sample512.subarray(256, 512), dt);
    const combined = new Uint8Array(b0.byteLength + b1.byteLength);
    combined.set(b0, 0);
    combined.set(b1, b0.byteLength);
    const fast = decodeTensorBytesToFloat32(combined, dt, 512);
    const ref0 = dequantizeBlock(b0, dt);
    const ref1 = dequantizeBlock(b1, dt);
    for (let i = 0; i < 256; i++) {
      assert.equal(fast[i], ref0[i], `${dt} fast-path mismatch at block 0 index ${i}`);
      assert.equal(fast[256 + i], ref1[i], `${dt} fast-path mismatch at block 1 index ${i}`);
    }
  }

  // Time full Inkling-2-Mini 2B streaming load + preferred tensor hydration + stats + 1M-glyph 3D layout
  const t0 = performance.now();
  const big = await loadDemoModel('bigllm_2b_stream');
  const tLoad = performance.now() - t0;

  assert.equal(big.tensors.length, 219);
  assert.equal(big.totalParams, 1_728_153_600);
  assert.ok(
    big.tensors.every((t) => Boolean(t.previewBytes && t.previewBytes.byteLength > 0 && (t.previewRms ?? 0) > 0)),
    'all 219 Inkling-2-Mini tensors must have pre-populated previewBytes & previewRms on frame 0',
  );

  const qProj = big.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  const qRaw = await qProj.source!.readSlice(qProj.byteOffset, qProj.byteOffset + qProj.byteLength);
  const qFloats = decodeTensorBytesToFloat32(qRaw, qProj.dtype, qProj.elementCount);
  const stats = computeTensorStats(qFloats, undefined, qProj.logicalShape);
  assert.equal(stats.count, 4_194_304);
  assert.ok(stats.rms > 0 && stats.topOutliers.length === 8);

  const scene3D = buildBinary3DSceneData({
    model: big,
    selectedTensorName: qProj.name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: (n) => (n === qProj.name ? qRaw : new Uint8Array(0)),
    getResolvedFloats: (n) => (n === qProj.name ? qFloats : new Float32Array(0)),
  });
  const tTotal = performance.now() - t0;

  assert.equal(scene3D.volumes.length, 219);
  assertOwnOverview(scene3D,big,qProj.name,qRaw);
  assert.ok(tLoad < 500, `Inkling-2-Mini streaming parse took too long: ${tLoad.toFixed(1)}ms`);
  assert.ok(tTotal < 2500, `Full Inkling-2-Mini boot + hydrate + stats + 1M-glyph 3D layout took too long: ${tTotal.toFixed(1)}ms`);
});

test('Inkling-2-Mini 26B full parameters (48L, 26.07B params, 435 tensors, 15.72 GB 64-bit offsets) stream fast with exact 3D Model & bounded stored matrix coordinate pages', async () => {
  const { buildNeuron3DSceneData } = await import('./neuron3DLayout');
  const { computeTensorStats } = await import('./weightMath');

  const t0 = performance.now();
  const model26b = await loadDemoModel('bigllm_26b_stream');
  const tLoad = performance.now() - t0;

  assert.equal(model26b.isDiskBacked, true);
  assert.equal(model26b.tensors.length, 435, '48 layers * 9 + embedding + output_norm + output = 435 tensors');
  assert.equal(model26b.totalParams, 26_068_096_000, 'Inkling-2-Mini 26B exact parameter count');
  assert.ok(model26b.byteSize > 16_000_000_000, `Expected >16 GB 64-bit byteSize, got ${model26b.byteSize}`);
  assert.ok(
    model26b.tensors.every((t) => Boolean(t.previewBytes && t.previewBytes.byteLength > 0 && (t.previewRms ?? 0) > 0)),
    'all 435 Inkling-2-Mini 26B tensors must have pre-populated previewBytes & previewRms on frame 0',
  );

  // Verify 64-bit offset read beyond 15 GB (last tensor output.weight) works identically
  const outHead = model26b.tensors.find((t) => t.name === 'output.weight')!;
  assert.ok(outHead.byteOffset > 15_000_000_000, 'output.weight must sit at a >15 GB 64-bit offset');
  const outSample = await outHead.source!.readSlice(outHead.byteOffset, outHead.byteOffset + 210 * 4);
  assert.equal(outSample.byteLength, 210 * 4);

  // Hydrate full 14.06 MB blk.0.attn_q.weight ([5120x5120] Q4_K)
  const qProj = model26b.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  assert.deepEqual(qProj.logicalShape, [5120, 5120]);
  const qRaw = await qProj.source!.readSlice(qProj.byteOffset, qProj.byteOffset + qProj.byteLength);
  assert.equal(qRaw.byteLength, 14_745_600);
  const qFloats = decodeTensorBytesToFloat32(qRaw, qProj.dtype, qProj.elementCount);
  // UB-001: >4,194,304-element tensor [5120, 5120] must decode ALL 26,214,400 elements without truncation
  assert.equal(qFloats.length, 26_214_400);
  const stats = computeTensorStats(qFloats, undefined, qProj.logicalShape);
  assert.equal(stats.count, 26_214_400);
  assert.ok(stats.rms > 0 && stats.topOutliers.length === 8);

  // Build 48-layer 3D Model
  const scene3D = buildBinary3DSceneData({
    model: model26b,
    selectedTensorName: qProj.name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: (n) => (n === qProj.name ? qRaw : new Uint8Array(0)),
    getResolvedFloats: (n) => (n === qProj.name ? qFloats : new Float32Array(0)),
  });
  assert.equal(scene3D.volumes.length, 435);
  assertOwnOverview(scene3D,model26b,qProj.name,qRaw);

  // Build Stored matrix scope: no hydrated coefficient edges
  const neurons3D = buildNeuron3DSceneData({
    model: model26b,
    layoutMode: 'stack',
    selectedTensorName: qProj.name,
    modifiedTensorNames: new Set(),
    colormap: 'cyan_amber',
    getResolvedFloats: () => new Float32Array(0),
  });
  assert.ok(neurons3D.renderedNeuronCount>0);assert.equal(neurons3D.edgeCount,0);assert.ok(neurons3D.totalModelNeurons>neurons3D.renderedNeuronCount);
  assert.equal(neurons3D.hasExactWeightData, false);
  assert.ok(neurons3D.unhydratedTensorCount > 0);
  assert.ok(tLoad < 600, `Inkling-2-Mini 26B streaming parse took too long: ${tLoad.toFixed(1)}ms`);
});

test('NVFP4 fast-path decode, block inspection, surgical nibble/scale patching, and 3D byte descriptor work accurately', async () => {
  const { describeTensorByte } = await import('./tensorEditor3DLayout');

  // Bit-exact fast-path vs reference dequantizeBlock across 4 NVFP4 blocks (256 weights)
  const sample256 = new Float32Array(256);
  for (let i = 0; i < 256; i++) sample256[i] = Math.sin(i * 0.13) * 0.72 + Math.cos(i * 0.31) * 0.28;
  const blocks: Uint8Array[] = [];
  for (let b = 0; b < 4; b++) {
    blocks.push(quantizeBlock(sample256.subarray(b * 64, (b + 1) * 64), 'NVFP4'));
  }
  const combined = new Uint8Array(4 * 36);
  blocks.forEach((blk, idx) => combined.set(blk, idx * 36));
  const fast = decodeTensorBytesToFloat32(combined, 'NVFP4', 256);
  for (let b = 0; b < 4; b++) {
    const ref = dequantizeBlock(blocks[b], 'NVFP4');
    for (let i = 0; i < 64; i++) {
      assert.equal(fast[b * 64 + i], ref[i], `NVFP4 fast-path mismatch at block ${b} index ${i}`);
    }
  }

  // Block inspector & surgical nibble edit (zero bleed) vs UE4M3 micro-scale edit (16-weight blast radius)
  const inspected = inspectTensorBlock('test.nvfp4', combined, 'NVFP4', [4, 64], 0, 3, 0, 0);
  assert.equal(inspected.blockByteLength, 36);
  assert.equal(inspected.blockElements, 64);
  assert.ok(inspected.fields.some((f) => f.id === 'd_0'), 'NVFP4 block must expose UE4M3 micro-scale d_0');
  assert.ok(inspected.fields.some((f) => f.id === 'qs_3'), 'NVFP4 block must expose E2M1 nibble field qs_3');

  const curNibble = inspected.fields.find((f) => f.id === 'qs_3')!.decodedValue;
  const nextNibble = curNibble === 15 ? 7 : 15;
  const patchedQ = patchQuantizedBlockField(inspected, 'qs_3', nextNibble);
  assert.equal(patchedQ.affectedCount, 1, `NVFP4 nibble patch must affect exactly 1 weight, changed ${patchedQ.affectedCount}`);

  const curScale = inspected.fields.find((f) => f.id === 'd_0')!.decodedValue;
  const patchedScale = patchQuantizedBlockField(inspected, 'd_0', curScale * 2.0 + 0.05);
  assert.ok(
    patchedScale.affectedCount > 1 && patchedScale.affectedCount <= 16,
    `NVFP4 d_0 scale patch should affect 2..16 weights, changed ${patchedScale.affectedCount}`,
  );

  // 3D Tensor Binary Editor byte descriptor for NVFP4 header vs payload
  const mockTensor = {
    name: 'blk.0.attn_q.weight',
    logicalShape: [4, 64],
    physicalShape: [64, 4],
    elementCount: 256,
    dtype: 'NVFP4',
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: combined.byteLength,
    isRawOnly: false,
    layerIndex: 0,
    role: 'attn_q',
    group: 'blk.0',
  };
  const scaleDesc = describeTensorByte(mockTensor, 'NVFP4', combined, undefined, fast, 0);
  assert.equal(scaleDesc.isHeaderByte, true);
  assert.equal(scaleDesc.blastRadiusCount, 16);
  assert.ok(scaleDesc.roleLabel.includes('UE4M3'));
  const nibbleDesc = describeTensorByte(mockTensor, 'NVFP4', combined, undefined, fast, 4);
  assert.equal(nibbleDesc.isHeaderByte, false);
  assert.equal(nibbleDesc.blastRadiusCount, 2);
  assert.ok(nibbleDesc.roleLabel.includes('E2M1'));
});

test('NVFP4 Inkling-2-Mini 26B streams fast with NVFP4 linear projections, >14 GB 64-bit offsets, 3D Model & bounded stored matrix coordinate pages', async () => {
  const { buildNeuron3DSceneData } = await import('./neuron3DLayout');
  const { computeTensorStats } = await import('./weightMath');

  const t0 = performance.now();
  const model = await loadDemoModel('inkling_26b_nvfp4');
  const tLoad = performance.now() - t0;

  assert.equal(model.isDiskBacked, true);
  assert.equal(model.tensors.length, 435);
  assert.equal(model.totalParams, 26_068_096_000);
  assert.ok(model.byteSize > 14_500_000_000, `Expected >14.5 GB 64-bit byteSize, got ${model.byteSize}`);
  assert.ok(
    model.tensors.every((t) => Boolean(t.previewBytes && t.previewBytes.byteLength > 0 && (t.previewRms ?? 0) > 0)),
    'all 435 NVFP4 Inkling-2-Mini 26B tensors must have pre-populated previews',
  );

  const qProj = model.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  assert.equal(qProj.dtype, 'NVFP4');
  assert.deepEqual(qProj.logicalShape, [5120, 5120]);
  assert.equal(qProj.byteLength, 14_745_600, '5120*5120 / 64 * 36 = 14,745,600 bytes');
  const qRaw = await qProj.source!.readSlice(qProj.byteOffset, qProj.byteOffset + qProj.byteLength);
  const qFloats = decodeTensorBytesToFloat32(qRaw, qProj.dtype, qProj.elementCount);
  const stats = computeTensorStats(qFloats, undefined, qProj.logicalShape);
  assert.ok(stats.rms > 0 && stats.topOutliers.length === 8);

  const outHead = model.tensors.find((t) => t.name === 'output.weight')!;
  assert.ok(outHead.byteOffset > 14_000_000_000, 'output.weight must sit at >14 GB 64-bit offset');
  const outSample = await outHead.source!.readSlice(outHead.byteOffset, outHead.byteOffset + 210 * 4);
  assert.equal(outSample.byteLength, 210 * 4);

  const scene3D = buildBinary3DSceneData({
    model,
    selectedTensorName: qProj.name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    colorMode: 'dtype',
    colormap: 'cyan_amber',
    getResolvedRawBytes: (n) => (n === qProj.name ? qRaw : new Uint8Array(0)),
    getResolvedFloats: (n) => (n === qProj.name ? qFloats : new Float32Array(0)),
  });
  assert.equal(scene3D.volumes.length, 435);
  assertOwnOverview(scene3D,model,qProj.name,qRaw);

  const neurons3D = buildNeuron3DSceneData({
    model,
    layoutMode: 'stack',
    selectedTensorName: qProj.name,
    modifiedTensorNames: new Set(),
    colormap: 'cyan_amber',
    getResolvedFloats: () => new Float32Array(0),
  });
  assert.ok(neurons3D.renderedNeuronCount>0);assert.equal(neurons3D.edgeCount,0);assert.ok(neurons3D.totalModelNeurons>neurons3D.renderedNeuronCount);
  assert.equal(neurons3D.hasExactWeightData, false);
  assert.ok(neurons3D.unhydratedTensorCount > 0);
  assert.ok(tLoad < 600, `NVFP4 Inkling-2-Mini 26B streaming parse took too long: ${tLoad.toFixed(1)}ms`);
});

test('NVFP4 Qwen4-35B-A3B MoE (48L, 128E Top-8, 35.36B params, 579 tensors, >19 GB 64-bit offsets) streams fast with 3D MoE experts & bounded stored matrix coordinate pages', async () => {
  const { buildNeuron3DSceneData } = await import('./neuron3DLayout');
  const { computeTensorStats } = await import('./weightMath');

  const t0 = performance.now();
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const tLoad = performance.now() - t0;

  assert.equal(qwen.isDiskBacked, true);
  assert.equal(qwen.arch, 'qwen4moe');
  assert.equal(qwen.tensors.length, 579, '48 layers * 12 + token_embd + output_norm + output = 579 tensors');
  assert.equal(qwen.totalParams, 35_363_960_832, 'Qwen4-35B-A3B exact total parameter count');
  assert.ok(qwen.byteSize > 19_500_000_000, `Expected >19.5 GB 64-bit byteSize, got ${qwen.byteSize}`);
  assert.ok(
    qwen.tensors.every((t) => Boolean(t.previewBytes && t.previewBytes.byteLength > 0 && (t.previewRms ?? 0) > 0)),
    'all 579 Qwen4-35B-A3B tensors must have pre-populated previews',
  );

  // Verify QK-Norm & MoE Router roles do not collide with attn_q / attn_k / ffn_gate
  const qNorm = qwen.tensors.find((t) => t.name === 'blk.0.attn_q_norm.weight')!;
  const kNorm = qwen.tensors.find((t) => t.name === 'blk.0.attn_k_norm.weight')!;
  const router = qwen.tensors.find((t) => t.name === 'blk.0.ffn_gate_inp.weight')!;
  const gateExps = qwen.tensors.find((t) => t.name === 'blk.0.ffn_gate_exps.weight')!;
  assert.equal(qNorm.role, 'attn_q_norm');
  assert.equal(kNorm.role, 'attn_k_norm');
  assert.equal(router.role, 'ffn_router');
  assert.equal(gateExps.role, 'ffn_gate');
  assert.equal(gateExps.dtype, 'NVFP4');
  assert.deepEqual(gateExps.logicalShape, [128, 896, 2048]);

  // Verify 64-bit offset read beyond 19 GB on output.weight
  const outHead = qwen.tensors.find((t) => t.name === 'output.weight')!;
  assert.ok(outHead.byteOffset > 19_000_000_000, 'Qwen4 output.weight must sit at >19 GB 64-bit offset');
  const outSample = await outHead.source!.readSlice(outHead.byteOffset, outHead.byteOffset + 210 * 4);
  assert.equal(outSample.byteLength, 210 * 4);

  // Hydrate full blk.0.attn_q.weight ([4096, 2048] NVFP4 = 4,718,592 bytes)
  const qProj = qwen.tensors.find((t) => t.name === 'blk.0.attn_q.weight')!;
  assert.equal(qProj.dtype, 'NVFP4');
  assert.deepEqual(qProj.logicalShape, [4096, 2048]);
  assert.equal(qProj.byteLength, 4_718_592);
  const qRaw = await qProj.source!.readSlice(qProj.byteOffset, qProj.byteOffset + qProj.byteLength);
  const qFloats = decodeTensorBytesToFloat32(qRaw, qProj.dtype, qProj.elementCount);
  const stats = computeTensorStats(qFloats, undefined, qProj.logicalShape);
  assert.ok(stats.rms > 0 && stats.topOutliers.length === 8);

  // Build 48-layer 579-tensor 3D Model
  const scene3D = buildBinary3DSceneData({
    model: qwen,
    selectedTensorName: qProj.name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: (n) => (n === qProj.name ? qRaw : new Uint8Array(0)),
    getResolvedFloats: (n) => (n === qProj.name ? qFloats : new Float32Array(0)),
  });
  assert.equal(scene3D.volumes.length, 579);
  assertOwnOverview(scene3D,qwen,qProj.name,qRaw);

  // Build Stored matrix scope: no hydrated coefficient edges
  const neurons3D = buildNeuron3DSceneData({
    model: qwen,
    layoutMode: 'stack',
    selectedTensorName: qProj.name,
    modifiedTensorNames: new Set(),
    colormap: 'cyan_amber',
    getResolvedFloats: () => new Float32Array(0),
  });
  assert.ok(neurons3D.renderedNeuronCount>0);assert.equal(neurons3D.edgeCount,0);assert.ok(neurons3D.totalModelNeurons>neurons3D.renderedNeuronCount);
  assert.equal(neurons3D.hasExactWeightData, false);
  assert.ok(neurons3D.unhydratedTensorCount > 0);
  assert.ok(tLoad < 700, `NVFP4 Qwen4-35B-A3B streaming parse took too long: ${tLoad.toFixed(1)}ms`);
});

test('detectModelFormat rejects unrecognized binaries and standalone JSON as unknown while keeping valid ONNX working', () => {
  const indexJson = new TextEncoder().encode(
    JSON.stringify({
      metadata: { total_size: 128 },
      weight_map: {
        'layer.0.weight': 'model-00001-of-00002.safetensors',
        'layer.1.weight': 'model-00002-of-00002.safetensors',
      },
    }),
  );
  assert.equal(detectModelFormat(indexJson, 'model.safetensors.index.json'), 'unknown');
  assert.equal(detectModelFormat(new TextEncoder().encode('{"hello": "world"}'), 'config.json'), 'unknown');

  // Corrupted/unsupported binary bytes (including wireType 6 = 0xde, zeros, random text)
  const corruptedBin = Uint8Array.of(0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06);
  assert.equal(detectModelFormat(corruptedBin, 'corrupted_checkpoint.bin'), 'unknown');
  assert.equal(detectModelFormat(new Uint8Array(16), 'zeroes.bin'), 'unknown');
  assert.equal(detectModelFormat(new Uint8Array(0), 'empty.bin'), 'unknown');
  assert.equal(detectModelFormat(Uint8Array.of(0x08, 0x08), 'tiny_two_bytes.bin'), 'unknown');

  // Valid ONNX with standard .onnx extension AND with an unusual filename (both full bytes and 64-byte sniff prefix)
  const validOnnx = buildNanoClassifierONNXBytes();
  assert.equal(detectModelFormat(validOnnx, 'classifier.onnx'), 'onnx');
  assert.equal(detectModelFormat(validOnnx, 'custom_model.bin'), 'onnx');
  assert.equal(
    detectModelFormat(validOnnx.subarray(0, Math.min(64, validOnnx.byteLength)), 'weights.dat', validOnnx.byteLength),
    'onnx',
  );
});

test('describeStandaloneJsonError and formatUnsupportedModelError produce actionable messages without protobuf errors', () => {
  const indexJsonText = JSON.stringify({
    weight_map: {
      'layer.0.weight': 'model-00001-of-00002.safetensors',
      'layer.1.weight': 'model-00002-of-00002.safetensors',
    },
  });
  const idxErr = describeStandaloneJsonError('model.safetensors.index.json', indexJsonText);
  assert.match(idxErr, /SafeTensors shard index/i);
  assert.match(idxErr, /model-00001-of-00002\.safetensors/);
  assert.match(idxErr, /model-00002-of-00002\.safetensors/);
  assert.doesNotMatch(idxErr, /protobuf|wireType/i);

  const genericJsonErr = describeStandaloneJsonError('config.json', '{"arch": "llama"}');
  assert.match(genericJsonErr, /not a supported model checkpoint/i);
  assert.match(genericJsonErr, /\.gguf/);

  const unsupportedErr = formatUnsupportedModelError('corrupted_checkpoint.bin');
  for (const ext of ['.gguf', '.safetensors', '.onnx', '.npy', '.wmap', '.moex']) {
    assert.ok(unsupportedErr.includes(ext), `Expected ${ext} in unsupported format error`);
  }
  assert.doesNotMatch(unsupportedErr, /protobuf|wireType/i);
});

test('parseShardedSafetensorsStreaming tracks missingShards and shardIndexJson, and clears warnings when missing shards are added', async () => {
  const f32Bytes = encodeFloat32ToTensorBytes(new Float32Array([1, 2, 3, 4]), 'F32');
  const shard1Bytes = serializeSafetensors([], [
    { name: 'layer.0.weight', dtype: 'F32', logicalShape: [2, 2], rawBytes: f32Bytes },
  ]);
  const shard2Bytes = serializeSafetensors([], [
    { name: 'layer.1.weight', dtype: 'F32', logicalShape: [2, 2], rawBytes: f32Bytes },
  ]);
  const indexText = JSON.stringify({
    metadata: { total_size: shard1Bytes.byteLength + shard2Bytes.byteLength },
    weight_map: {
      'layer.0.weight': 'model-00001-of-00002.safetensors',
      'layer.1.weight': 'model-00002-of-00002.safetensors',
    },
  });

  const src1 = createMemoryByteSource(shard1Bytes, 'model-00001-of-00002.safetensors');
  const partial = await parseShardedSafetensorsStreaming([src1], indexText);
  assert.equal(partial.tensors.length, 1);
  assert.equal(partial.warnings.length, 1);
  assert.match(partial.warnings[0], /model-00002-of-00002\.safetensors/);
  assert.deepEqual(partial.missingShards, ['model-00002-of-00002.safetensors']);
  assert.equal(partial.shardIndexJson, indexText);

  // Simulate "Add Missing Shards": combine existing sourceFiles + new shard2 + saved shardIndexJson
  const src2 = createMemoryByteSource(shard2Bytes, 'model-00002-of-00002.safetensors');
  const combinedSources = [...(partial.sourceFiles ?? []).map((sf) => sf.source), src2];
  const recovered = await parseShardedSafetensorsStreaming(combinedSources, partial.shardIndexJson);
  assert.equal(recovered.tensors.length, 2);
  assert.equal(recovered.warnings.length, 0);
  assert.equal(recovered.missingShards, undefined);
});
