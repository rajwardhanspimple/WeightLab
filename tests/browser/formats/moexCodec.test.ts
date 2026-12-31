import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  extractMoEArchitecture,
  inspectCrossArchDonorModel,
  makeExpertSliceKey,
  readExpertProjectionBytes,
} from '../../../src/engines/moe/moeEngine';
import { MAX_HF_SLICE_BYTES } from '../../../src/core/huggingface/hfProxyCore';
import { getDtypeSpecForName } from '../../../src/core/formats/quantCodecs';
import {
  MAX_COLUMN_SLAB_BYTES,
  readTensorColumnBands,
  TensorDataUnavailableError,
} from '../../../src/core/storage/tensorIO';
import type { ByteSliceSource, TensorRecord, UnifiedModel } from '../../../src/core/types';
import {
  CANONICAL_MOE_LAYOUT_STANDARDS,
  checkMoexInjectionCompatibility,
  detectModelMoEFamily,
  detectSourceTensorLayoutStandard,
  extractExpertsToMoex,
  MOE_FAMILY_TAXONOMY,
  MOEX_ALIGNMENT,
  MOEX_EXPX_JSON_SCHEMA,
  MOEX_EXPX_SCHEMA_PROFILE,
  MOEX_FILE_EXTENSION,
  MOEX_HEADER_BYTES,
  moexArchiveToUnifiedModel,
  MoEFamilyId,
  parseMoex,
  validateMoexManifestAgainstExpxSchema,
} from '../../../src/core/formats/moexCodec';
import { sha256Hex } from '../../../src/core/weightMath';

test('MOE_FAMILY_TAXONOMY covers all 8 MoE families with citations and round-trips every family config in .moex', async () => {
  assert.equal(MOE_FAMILY_TAXONOMY.length, 8);
  const expectedFamilies: MoEFamilyId[] = [
    'dense_classical',
    'topk_token_choice',
    'expert_choice',
    'soft_differentiable',
    'fine_grained_shared',
    'mixture_of_depths',
    'hierarchical_multilevel',
    'multimodal_structured',
  ];
  assert.deepEqual(
    MOE_FAMILY_TAXONOMY.map((f) => f.id),
    expectedFamilies,
  );
  for (const spec of MOE_FAMILY_TAXONOMY) {
    assert.ok(spec.citations.length >= 1, `${spec.id} must include research citations`);
    assert.ok(spec.extractedTensorRoles.length >= 3, `${spec.id} must define extracted tensor roles`);
  }

  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(qwen);
  assert.ok(moeArch, 'Qwen4-35B-A3B NVFP4 must expose MoE architecture');

  const detected = detectModelMoEFamily(qwen, moeArch);
  assert.equal(detected.family, 'topk_token_choice');
  assert.equal(detected.config.topK, 8);
  assert.equal(detected.config.totalExpertsPerLayer, 128);

  // Round-trip a representative extraction tagged with every single family
  for (const fam of expectedFamilies) {
    const res = await extractExpertsToMoex({
      model: qwen,
      moeArch,
      options: {
        layerIndex: 0,
        expertIndices: [0],
        moeFamily: fam,
        includeRouterRow: true,
      },
    });
    assert.ok(res.fileName.endsWith(MOEX_FILE_EXTENSION));
    const parsed = await parseMoex(res.bytes, res.fileName);
    assert.equal(parsed.manifest.moeFamily, fam);
    assert.equal(parsed.verification.bitExactVerified, true);
    assert.equal(parsed.verification.corruptedTensors.length, 0);
  }
});

test('extractExpertsToMoex preserves 100% bit-exact zero-loss raw NVFP4 expert bytes and F32 router row', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(qwen)!;
  const layer = moeArch.layers[2];
  const expertIndex = 7;

  // Read original raw untouched source bytes directly
  const [srcGate, srcUp, srcDown] = await Promise.all([
    readExpertProjectionBytes(layer, 'gate', expertIndex),
    readExpertProjectionBytes(layer, 'up', expertIndex),
    readExpertProjectionBytes(layer, 'down', expertIndex),
  ]);
  assert.ok(srcGate && srcUp && srcDown);

  const extracted = await extractExpertsToMoex({
    model: qwen,
    moeArch,
    options: {
      layerIndex: layer.layerIndex,
      expertIndices: [expertIndex],
      includeRouterRow: true,
    },
  });

  const parsed = await parseMoex(extracted.bytes, extracted.fileName);
  assert.equal(parsed.verification.valid, true);
  assert.equal(parsed.verification.bitExactVerified, true);
  assert.equal(parsed.verification.alignmentValid, true);
  assert.equal(parsed.payloadOffsetInFile % MOEX_ALIGNMENT, 0);
  assert.equal(parsed.manifest.experts.length, 1);

  const rec = parsed.manifest.experts[0];
  // Gate + Up + Down + F32 Router Row = 4 exact tensors
  assert.equal(rec.tensors.length, 4);

  const gateEntry = rec.tensors.find((t) => t.role === 'ffn_gate')!;
  const upEntry = rec.tensors.find((t) => t.role === 'ffn_up')!;
  const downEntry = rec.tensors.find((t) => t.role === 'ffn_down')!;
  const routerEntry = rec.tensors.find((t) => t.role === 'router_row')!;
  assert.ok(gateEntry && upEntry && downEntry && routerEntry);

  // Verify 0-bit-loss byte-for-byte identity & SHA-256 match
  assert.deepEqual(parsed.getTensorBytes(gateEntry), srcGate.rawBytes);
  assert.deepEqual(parsed.getTensorBytes(upEntry), srcUp.rawBytes);
  assert.deepEqual(parsed.getTensorBytes(downEntry), srcDown.rawBytes);
  assert.equal(gateEntry.sha256, await sha256Hex(srcGate.rawBytes));
  assert.equal(upEntry.sha256, await sha256Hex(srcUp.rawBytes));
  assert.equal(downEntry.sha256, await sha256Hex(srcDown.rawBytes));

  // Verify router row is exact F32 [1, 2048] -> 8192 bytes
  assert.equal(routerEntry.dtype, 'F32');
  assert.equal(routerEntry.byteLength, 2048 * 4);
});

test('extractExpertsToMoex handles multi-expert ranges with 64-byte aligned payloads and detects single-bit corruption', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(qwen)!;

  const extracted = await extractExpertsToMoex({
    model: qwen,
    moeArch,
    options: {
      layerIndex: 5,
      expertIndices: [0, 3, 12],
      includeRouterRow: true,
    },
  });

  const parsed = await parseMoex(extracted.bytes, extracted.fileName);
  assert.equal(parsed.manifest.experts.length, 3);
  assert.equal(parsed.verification.checkedTensors, 12);
  assert.equal(parsed.verification.bitExactVerified, true);

  for (const exp of parsed.manifest.experts) {
    for (const t of exp.tensors) {
      assert.equal(t.payloadOffset % MOEX_ALIGNMENT, 0, `${t.id} must be 64-byte aligned`);
    }
  }

  // Flip 1 single bit inside the raw payload and verify SHA-256 catches it immediately
  const tampered = extracted.bytes.slice();
  const flipPos = Math.min(tampered.byteLength - 1, parsed.payloadOffsetInFile + 17);
  tampered[flipPos] ^= 0x01;

  const tamperedParsed = await parseMoex(tampered, 'tampered.moex');
  assert.equal(tamperedParsed.verification.valid, false);
  assert.equal(tamperedParsed.verification.bitExactVerified, false);
  assert.equal(tamperedParsed.verification.payloadSha256Match, false);
  assert.ok(tamperedParsed.verification.corruptedTensors.length >= 1);
  assert.ok(tampered.byteLength > MOEX_HEADER_BYTES);
});

test('checkMoexInjectionCompatibility approves bit-exact splice for matching MoE and flags cross-arch dense Inkling .moex', async () => {
  const [qwen, inkling] = await Promise.all([
    loadDemoModel('qwen4_35b_a3b_nvfp4'),
    loadDemoModel('inkling_26b_nvfp4'),
  ]);
  const qwenMoE = extractMoEArchitecture(qwen)!;

  // 1) Matching Qwen expert -> lossless direct splice
  const qwenArchiveRes = await extractExpertsToMoex({
    model: qwen,
    moeArch: qwenMoE,
    options: { layerIndex: 0, expertIndices: [1], includeRouterRow: true },
  });
  const qwenArchive = await parseMoex(qwenArchiveRes.bytes, qwenArchiveRes.fileName);
  const matchCompat = checkMoexInjectionCompatibility(qwenArchive, qwenArchive.manifest.experts[0], qwenMoE, 0);
  assert.equal(matchCompat.mode, 'lossless_direct_splice');
  assert.equal(matchCompat.bitExactPossible, true);

  // Verify live Copy-on-Write slice injection matches extracted bytes bit-for-bit
  const targetLayer = qwenMoE.layers[0];
  const overlays = new Map<string, Uint8Array>();
  const gEntry = qwenArchive.manifest.experts[0].tensors.find((t) => t.role === 'ffn_gate')!;
  const gBytes = qwenArchive.getTensorBytes(gEntry);
  assert.ok(targetLayer.gateTensor);
  overlays.set(makeExpertSliceKey(targetLayer.gateTensor.name, 9), gBytes);
  const reread = await readExpertProjectionBytes(targetLayer, 'gate', 9, overlays);
  assert.ok(reread);
  assert.deepEqual(reread.rawBytes, gBytes);

  // 2) Dense Inkling 26B virtual SwiGLU cluster extracted as DOT-MoE (.moex) -> cross-arch subspace required
  const inklingArchiveRes = await extractExpertsToMoex({
    model: inkling,
    moeArch: null,
    options: {
      layerIndex: 0,
      expertIndices: [0],
      moeFamily: 'soft_differentiable',
      isDenseClusterFallback: true,
    },
  });
  const inklingArchive = await parseMoex(inklingArchiveRes.bytes, inklingArchiveRes.fileName);
  assert.equal(inklingArchive.verification.bitExactVerified, true);
  assert.equal(inklingArchive.manifest.experts[0].isDenseVirtualCluster, true);

  // UB-011: Dense virtual cluster ffn_down must column-slice the same SwiGLU hidden neurons [hiddenDim, clusterFfnDim]
  const denseGate = inklingArchive.manifest.experts[0].tensors.find((t) => t.role === 'ffn_gate')!;
  const denseDown = inklingArchive.manifest.experts[0].tensors.find((t) => t.role === 'ffn_down')!;
  assert.ok(denseGate && denseDown);
  assert.equal(denseDown.logicalShape[0], denseGate.logicalShape[1], 'ffn_down output dim must equal hiddenDim');
  assert.equal(denseDown.logicalShape[1], denseGate.logicalShape[0], 'ffn_down input dim must equal clusterFfnDim (column-sliced!)');

  const crossCompat = checkMoexInjectionCompatibility(
    inklingArchive,
    inklingArchive.manifest.experts[0],
    qwenMoE,
    0,
  );
  assert.equal(crossCompat.mode, 'cross_arch_subspace_required');
  assert.equal(crossCompat.bitExactPossible, false);

  // 3) Convert .moex archive into inspectable UnifiedModel for Studio
  const studioModel = moexArchiveToUnifiedModel(inklingArchive);
  assert.equal(studioModel.format, 'moex');
  assert.equal(studioModel.tensors.length, 3);
  assert.ok(studioModel.totalParams > 0);
});

test('EXPX-to-MOEX Draft 2020-12 JSON Schema & GGUF/SafeTensors layout standards enforce .moex-only lossless manifests', async () => {
  // 1) Verify standalone schema file on disk matches runtime schema metadata & locks .moex extension
  const schemaPath = path.resolve(process.cwd(), 'schemas/moex.schema.json');
  const diskSchema = JSON.parse(fs.readFileSync(schemaPath, 'utf-8')) as Record<string, any>;
  assert.equal(diskSchema.$schema, 'https://json-schema.org/draft/2020-12/schema');
  assert.equal(diskSchema.$id, MOEX_EXPX_JSON_SCHEMA.$id);
  assert.equal(diskSchema.properties.fileExtension.const, '.moex');
  assert.equal(diskSchema.properties.expxSchemaProfile.const, MOEX_EXPX_SCHEMA_PROFILE);
  assert.equal(diskSchema.properties.format.const, 'MOEX');

  // 2) Verify standardization report exists and documents GGUF/SafeTensors gate & expert indexing
  const reportText = fs.readFileSync(path.resolve(process.cwd(), 'docs/history/weightsmith-browser/MoE_Arch_Standardization.md'), 'utf-8');
  assert.ok(reportText.includes('ffn_gate_inp'));
  assert.ok(reportText.includes('ffn_gate_exps'));
  assert.ok(reportText.includes('e_score_correction_bias'));
  assert.ok(reportText.includes('block_sparse_moe.experts'));
  assert.ok(reportText.includes('.moex'));

  // 3) Verify canonical layout standards cover GGUF packed 3D, Mixtral, DeepSeekMoE, and Qwen MoE
  const ids = new Set(CANONICAL_MOE_LAYOUT_STANDARDS.map((s) => s.id));
  assert.ok(ids.has('gguf_packed_3d'));
  assert.ok(ids.has('gguf_fused_gate_up_3d'));
  assert.ok(ids.has('safetensors_unstacked_mixtral'));
  assert.ok(ids.has('safetensors_unstacked_deepseek'));
  assert.ok(ids.has('safetensors_unstacked_qwen'));

  // 4) Validate live extracted Qwen4-35B-A3B .moex manifest passes schema with 0 errors
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(qwen)!;
  const layout = detectSourceTensorLayoutStandard(qwen, moeArch);
  assert.equal(layout.standard, 'gguf_packed_3d');

  const extracted = await extractExpertsToMoex({
    model: qwen,
    moeArch,
    options: { layerIndex: 0, expertIndices: [0], includeRouterRow: true },
  });
  assert.ok(extracted.fileName.endsWith('.moex'));
  assert.equal(extracted.manifest.fileExtension, '.moex');
  assert.equal(extracted.manifest.expxSchemaProfile, MOEX_EXPX_SCHEMA_PROFILE);
  assert.equal(extracted.manifest.sourceModel.sourceLayoutStandard, 'gguf_packed_3d');

  const parsed = await parseMoex(extracted.bytes, extracted.fileName);
  assert.equal(parsed.verification.schemaValid, true);
  assert.equal(parsed.verification.schemaErrors.length, 0);

  // 5) Reject illegal standalone .expx file extension or unaligned offsets
  const badExtManifest = { ...extracted.manifest, fileExtension: '.expx' };
  const badExtResult = validateMoexManifestAgainstExpxSchema(badExtManifest);
  assert.equal(badExtResult.valid, false);
  assert.ok(badExtResult.errors.some((e) => e.includes('.moex')));

  const badAlignManifest = {
    ...extracted.manifest,
    experts: [
      {
        ...extracted.manifest.experts[0],
        tensors: [
          { ...extracted.manifest.experts[0].tensors[0], payloadOffset: 13 },
          ...extracted.manifest.experts[0].tensors.slice(1),
        ],
      },
    ],
  };
  const badAlignResult = validateMoexManifestAgainstExpxSchema(badAlignManifest);
  assert.equal(badAlignResult.valid, false);
  assert.ok(badAlignResult.errors.some((e) => e.includes('64-byte aligned') || e.includes('multiple of 64')));

  // UB-013: Full Draft 2020-12 negative schema checks (unknown role, additionalProperties, invalid encoding, bad scaleTensorId)
  const badRoleManifest = {
    ...extracted.manifest,
    experts: [
      {
        ...extracted.manifest.experts[0],
        tensors: [
          { ...extracted.manifest.experts[0].tensors[0], role: 'fabricated_unknown_role' },
          ...extracted.manifest.experts[0].tensors.slice(1),
        ],
      },
    ],
  };
  assert.equal(validateMoexManifestAgainstExpxSchema(badRoleManifest).valid, false);

  const extraPropManifest = {
    ...extracted.manifest,
    unexpectedTopLevelField: 'not-allowed-by-additionalProperties-false',
  };
  assert.equal(validateMoexManifestAgainstExpxSchema(extraPropManifest).valid, false);

  const badEncodingManifest = {
    ...extracted.manifest,
    experts: [
      {
        ...extracted.manifest.experts[0],
        tensors: [
          { ...extracted.manifest.experts[0].tensors[0], encoding: 'lossy_repacked' },
          ...extracted.manifest.experts[0].tensors.slice(1),
        ],
      },
    ],
  };
  assert.equal(validateMoexManifestAgainstExpxSchema(badEncodingManifest).valid, false);

  const badScaleRefManifest = {
    ...extracted.manifest,
    experts: [
      {
        ...extracted.manifest.experts[0],
        tensors: [
          { ...extracted.manifest.experts[0].tensors[0], scaleTensorId: '' },
          ...extracted.manifest.experts[0].tensors.slice(1),
        ],
      },
    ],
  };
  assert.equal(validateMoexManifestAgainstExpxSchema(badScaleRefManifest).valid, false);
});

test('readTensorColumnBands matches legacy per-row extraction bit-for-bit across NVFP4, Q4_K, BF16, and F16 for aligned and unaligned windows', async () => {
  const cases: Array<{
    dtype: string;
    rows: number;
    cols: number;
    windows: Array<{ colStart: number; colCount: number }>;
  }> = [
    {
      dtype: 'NVFP4',
      rows: 24,
      cols: 256,
      windows: [
        { colStart: 0, colCount: 64 }, // aligned
        { colStart: 128, colCount: 64 }, // aligned
        { colStart: 19, colCount: 73 }, // unaligned start + count
      ],
    },
    {
      dtype: 'Q4_K',
      rows: 16,
      cols: 512,
      windows: [
        { colStart: 0, colCount: 256 }, // aligned
        { colStart: 37, colCount: 270 }, // unaligned spanning 2 blocks
      ],
    },
    {
      dtype: 'BF16',
      rows: 20,
      cols: 96,
      windows: [
        { colStart: 0, colCount: 32 },
        { colStart: 17, colCount: 29 },
      ],
    },
    {
      dtype: 'F16',
      rows: 20,
      cols: 96,
      windows: [
        { colStart: 8, colCount: 24 },
        { colStart: 51, colCount: 31 },
      ],
    },
  ];

  for (const tc of cases) {
    const spec = getDtypeSpecForName(tc.dtype);
    const blockElems = Math.max(1, spec.blockElements);
    const blockBytes = Math.max(1, spec.bytesPerBlock);
    const fullRowBytes = Math.ceil(tc.cols / blockElems) * blockBytes;
    const totalBytes = tc.rows * fullRowBytes;
    const byteOffset = 128;
    const backing = new Uint8Array(byteOffset + totalBytes);
    for (let i = 0; i < backing.byteLength; i++) {
      backing[i] = (i * 131 + 17) & 0xff;
    }

    let sliceCalls = 0;
    let maxSliceBytes = 0;
    const source: ByteSliceSource = {
      name: `synthetic_${tc.dtype}`,
      size: backing.byteLength,
      async readSlice(start: number, end: number) {
        sliceCalls++;
        maxSliceBytes = Math.max(maxSliceBytes, Math.max(0, end - start));
        return backing.slice(start, end);
      },
    };

    const tensor: TensorRecord = {
      name: `blk.0.ffn_down.${tc.dtype}`,
      dtype: tc.dtype,
      logicalShape: [tc.rows, tc.cols],
      physicalShape: [tc.cols, tc.rows],
      elementCount: tc.rows * tc.cols,
      byteOffset,
      relativeOffset: byteOffset,
      byteLength: totalBytes,
      isRawOnly: false,
      layerIndex: 0,
      role: 'ffn_down',
      group: 'blk.0',
      source,
    };

    // Force multiple slabs with a small slab budget to test multi-slab assembly
    const slabBudgetBytes = Math.max(fullRowBytes * 3, 1);
    const bands = await readTensorColumnBands(tensor, tc.windows, { slabBudgetBytes });
    assert.equal(bands.length, tc.windows.length);
    assert.ok(sliceCalls <= Math.ceil(tc.rows / 3), `${tc.dtype}: expected bounded slab calls`);
    assert.ok(maxSliceBytes <= slabBudgetBytes, `${tc.dtype}: slab exceeded budget`);

    // Compare bit-for-bit against legacy per-row byte extraction
    for (let wIdx = 0; wIdx < tc.windows.length; wIdx++) {
      const w = tc.windows[wIdx];
      const colBlockStart = Math.floor(w.colStart / blockElems);
      const colBlockEnd = Math.ceil((w.colStart + w.colCount) / blockElems);
      const colByteOffset = colBlockStart * blockBytes;
      const colByteLen = (colBlockEnd - colBlockStart) * blockBytes;
      const expected = new Uint8Array(tc.rows * colByteLen);
      for (let r = 0; r < tc.rows; r++) {
        const absStart = byteOffset + r * fullRowBytes + colByteOffset;
        expected.set(backing.subarray(absStart, absStart + colByteLen), r * colByteLen);
      }
      assert.equal(bands[wIdx].colByteOffset, colByteOffset, `${tc.dtype} window ${wIdx} colByteOffset`);
      assert.equal(bands[wIdx].rowByteStride, colByteLen, `${tc.dtype} window ${wIdx} rowByteStride`);
      assert.deepEqual(bands[wIdx].rawBytes, expected, `${tc.dtype} window ${wIdx} must be bit-exact`);
    }

    // Fast path: rawOverlay avoids any readSlice calls
    const callsBeforeOverlay = sliceCalls;
    const overlayBands = await readTensorColumnBands(tensor, tc.windows, {
      rawOverlay: backing.subarray(byteOffset, byteOffset + totalBytes),
    });
    assert.equal(sliceCalls, callsBeforeOverlay, `${tc.dtype}: rawOverlay fast path must issue 0 readSlice calls`);
    for (let wIdx = 0; wIdx < tc.windows.length; wIdx++) {
      assert.deepEqual(overlayBands[wIdx].rawBytes, bands[wIdx].rawBytes);
    }
  }

  // Error handling: missing source throws TensorDataUnavailableError
  const noSourceTensor: TensorRecord = {
    name: 'blk.0.ffn_down.missing',
    dtype: 'BF16',
    logicalShape: [4, 16],
    physicalShape: [16, 4],
    elementCount: 64,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: 128,
    isRawOnly: false,
    layerIndex: 0,
    role: 'ffn_down',
    group: 'blk.0',
  };
  await assert.rejects(
    () => readTensorColumnBands(noSourceTensor, [{ colStart: 0, colCount: 8 }]),
    (err: unknown) => err instanceof TensorDataUnavailableError,
  );

  // Error handling: short read throws TensorDataUnavailableError
  const shortReadTensor: TensorRecord = {
    ...noSourceTensor,
    name: 'blk.0.ffn_down.short',
    source: {
      name: 'short_src',
      size: 128,
      async readSlice() {
        return new Uint8Array(4);
      },
    },
  };
  await assert.rejects(
    () => readTensorColumnBands(shortReadTensor, [{ colStart: 0, colCount: 8 }]),
    (err: unknown) => err instanceof TensorDataUnavailableError && /Short read/.test(err.message),
  );
});

test('extractExpertsToMoex dense down_proj uses bounded slab reads (<= 25 calls, <= MAX_HF_SLICE_BYTES) and stays bit-exact on inkling_26b_nvfp4', async () => {
  const inkling = await loadDemoModel('inkling_26b_nvfp4');
  const donor = inspectCrossArchDonorModel(inkling);
  assert.ok(donor && donor.layers.length > 0);
  const dLayer = donor.layers[0];
  const downTensor = dLayer.downTensor;
  assert.deepEqual(downTensor.logicalShape, [5120, 29440]);
  assert.equal(downTensor.dtype, 'NVFP4');
  assert.ok(downTensor.source);

  const origSource = downTensor.source;
  let readCalls = 0;
  let maxSliceLen = 0;
  downTensor.source = {
    name: origSource.name,
    size: origSource.size,
    async readSlice(start: number, end: number) {
      readCalls++;
      const len = Math.max(0, end - start);
      if (len > maxSliceLen) maxSliceLen = len;
      return origSource.readSlice(start, end);
    },
  };

  try {
    // 1-cluster dense extraction
    const singleRes = await extractExpertsToMoex({
      model: inkling,
      moeArch: null,
      options: {
        layerIndex: 0,
        expertIndices: [0],
        moeFamily: 'soft_differentiable',
        isDenseClusterFallback: true,
      },
    });
    assert.ok(readCalls <= 25, `1-cluster extraction issued ${readCalls} readSlice calls (limit 25)`);
    assert.ok(readCalls <= 21, `1-cluster extraction issued ${readCalls} readSlice calls (target <= 21)`);
    assert.ok(maxSliceLen <= MAX_COLUMN_SLAB_BYTES, `max readSlice ${maxSliceLen} exceeded 8 MiB slab cap`);
    assert.ok(maxSliceLen <= MAX_HF_SLICE_BYTES, `max readSlice ${maxSliceLen} exceeded MAX_HF_SLICE_BYTES`);

    const singleParsed = await parseMoex(singleRes.bytes, singleRes.fileName);
    assert.equal(singleParsed.verification.bitExactVerified, true);

    // 4-cluster dense extraction in ONE shared slab pass
    readCalls = 0;
    maxSliceLen = 0;
    const multiRes = await extractExpertsToMoex({
      model: inkling,
      moeArch: null,
      options: {
        layerIndex: 0,
        expertIndices: [0, 1, 2, 3],
        moeFamily: 'soft_differentiable',
        isDenseClusterFallback: true,
      },
    });
    assert.ok(readCalls <= 25, `4-cluster extraction issued ${readCalls} readSlice calls (limit 25)`);
    assert.ok(readCalls <= 21, `4-cluster extraction issued ${readCalls} readSlice calls (target <= 21)`);
    assert.ok(maxSliceLen <= MAX_COLUMN_SLAB_BYTES, `max readSlice ${maxSliceLen} exceeded 8 MiB slab cap`);
    assert.ok(maxSliceLen <= MAX_HF_SLICE_BYTES, `max readSlice ${maxSliceLen} exceeded MAX_HF_SLICE_BYTES`);

    const multiParsed = await parseMoex(multiRes.bytes, multiRes.fileName);
    assert.equal(multiParsed.verification.bitExactVerified, true);
    assert.equal(multiParsed.manifest.experts.length, 4);

    // Spot-check bit-exactness of extracted down_proj rows against direct legacy per-row reads
    const spec = getDtypeSpecForName(downTensor.dtype);
    const downCols = downTensor.logicalShape[1];
    const fullRowBytes = Math.ceil(downCols / spec.blockElements) * spec.bytesPerBlock;
    const sampleRows = [0, 1, 255, 1024, 2559, 5119];
    for (let slotIdx = 0; slotIdx < 4; slotIdx++) {
      const entry = multiParsed.manifest.experts[slotIdx].tensors.find((t) => t.role === 'ffn_down')!;
      const extractedBytes = multiParsed.getTensorBytes(entry);
      const clusterFfnRows = entry.logicalShape[1];
      const colStart = Math.min(Math.max(0, downCols - clusterFfnRows), slotIdx * clusterFfnRows);
      const colByteOffset = Math.floor(colStart / spec.blockElements) * spec.bytesPerBlock;
      const colByteLen = Math.ceil(clusterFfnRows / spec.blockElements) * spec.bytesPerBlock;

      for (const r of sampleRows) {
        const absStart = downTensor.byteOffset + r * fullRowBytes + colByteOffset;
        const legacyRow = await origSource.readSlice(absStart, absStart + colByteLen);
        assert.deepEqual(
          extractedBytes.subarray(r * colByteLen, (r + 1) * colByteLen),
          legacyRow.subarray(0, colByteLen),
          `Cluster C${slotIdx} row ${r} must be bit-exact against legacy per-row read`,
        );
      }
    }
  } finally {
    downTensor.source = origSource;
  }
});

function buildSyntheticDenseNvfp4Model(params: {
  id: string;
  hiddenDim: number;
  ffnDim: number;
  downSuppliedBytes?: number;
  downDeclaredByteLength?: number;
  useStreamingSource?: boolean;
}): { model: UnifiedModel; gateBytes: Uint8Array; upBytes: Uint8Array; downBytes: Uint8Array } {
  const { hiddenDim, ffnDim } = params;
  const spec = getDtypeSpecForName('NVFP4');
  const expectedGateBytes = Math.ceil((ffnDim * hiddenDim) / spec.blockElements) * spec.bytesPerBlock;
  const expectedUpBytes = expectedGateBytes;
  const expectedDownBytes = Math.ceil((hiddenDim * ffnDim) / spec.blockElements) * spec.bytesPerBlock;
  const actualDownBytes = params.downSuppliedBytes ?? expectedDownBytes;
  const declaredDownBytes = params.downDeclaredByteLength ?? actualDownBytes;

  const fillDeterministic = (len: number, seed: number) => {
    const buf = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
      buf[i] = ((i * 131 + seed * 37 + 19) & 0xff) || 1;
    }
    return buf;
  };

  const gateBytes = fillDeterministic(expectedGateBytes, 1);
  const upBytes = fillDeterministic(expectedUpBytes, 2);
  const downBytes = fillDeterministic(actualDownBytes, 3);

  const makeSource = (name: string, buf: Uint8Array): ByteSliceSource => ({
    name,
    size: buf.byteLength,
    async readSlice(start: number, end: number) {
      const s = Math.max(0, Math.min(buf.byteLength, start));
      const e = Math.max(s, Math.min(buf.byteLength, end));
      return buf.slice(s, e);
    },
  });

  const makeTensor = (
    name: string,
    role: TensorRecord['role'],
    logicalShape: [number, number],
    bytes: Uint8Array,
    declaredByteLength: number,
  ): TensorRecord => ({
    name,
    dtype: 'NVFP4',
    ggmlTypeId: 40,
    logicalShape,
    physicalShape: [logicalShape[1], logicalShape[0]],
    elementCount: logicalShape[0] * logicalShape[1],
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: declaredByteLength,
    isRawOnly: false,
    layerIndex: 0,
    role,
    group: 'blk.0',
    ...(params.useStreamingSource
      ? { source: makeSource(name, bytes) }
      : { rawBytes: bytes }),
  });

  const tensors: TensorRecord[] = [
    makeTensor('blk.0.ffn_gate.weight', 'ffn_gate', [ffnDim, hiddenDim], gateBytes, expectedGateBytes),
    makeTensor('blk.0.ffn_up.weight', 'ffn_up', [ffnDim, hiddenDim], upBytes, expectedUpBytes),
    makeTensor('blk.0.ffn_down.weight', 'ffn_down', [hiddenDim, ffnDim], downBytes, declaredDownBytes),
  ];

  const model: UnifiedModel = {
    id: params.id,
    fileName: `${params.id}.gguf`,
    format: 'gguf',
    formatVersion: '3',
    byteSize: expectedGateBytes + expectedUpBytes + actualDownBytes,
    arch: 'llama',
    alignment: 32,
    endianness: 'le',
    isReadOnly: false,
    warnings: [],
    layoutFlags: [],
    metadata: [],
    tensors,
    byteMapSegments: [],
    graph: { nodes: [], edges: [] },
    totalParams: 3 * hiddenDim * ffnDim,
  };

  return { model, gateBytes, upBytes, downBytes };
}

test('extractExpertsToMoex rejects truncated 64x128 dense NVFP4 down_proj (4,536 of 4,608 bytes) instead of zero-padding', async () => {
  // 64x128 NVFP4 requires 64 * (128/64) * 36 = 4,608 bytes; supply only 4,536 bytes (missing last 72B row).
  const cases = [
    { label: 'in-memory rawBytes (declared 4536, buffer 4536)', downSuppliedBytes: 4536, downDeclaredByteLength: 4536, useStreamingSource: false },
    { label: 'in-memory rawBytes (declared 4608, buffer 4536)', downSuppliedBytes: 4536, downDeclaredByteLength: 4608, useStreamingSource: false },
    { label: 'streaming source (declared 4536, source 4536)', downSuppliedBytes: 4536, downDeclaredByteLength: 4536, useStreamingSource: true },
    { label: 'streaming source (declared 4608, short-read source 4536)', downSuppliedBytes: 4536, downDeclaredByteLength: 4608, useStreamingSource: true },
  ];

  for (const tc of cases) {
    const { model } = buildSyntheticDenseNvfp4Model({
      id: 'synthetic_dense_nvfp4_64x128_truncated',
      hiddenDim: 64,
      ffnDim: 128,
      downSuppliedBytes: tc.downSuppliedBytes,
      downDeclaredByteLength: tc.downDeclaredByteLength,
      useStreamingSource: tc.useStreamingSource,
    });

    const downTensor = model.tensors.find((t) => t.role === 'ffn_down')!;
    await assert.rejects(
      () => readTensorColumnBands(downTensor, [{ colStart: 0, colCount: 128 }]),
      (err: unknown) => err instanceof TensorDataUnavailableError,
      `${tc.label}: readTensorColumnBands must reject truncated tensor`,
    );

    await assert.rejects(
      () =>
        extractExpertsToMoex({
          model,
          moeArch: null,
          options: {
            layerIndex: 0,
            expertIndices: [0],
            moeFamily: 'soft_differentiable',
            isDenseClusterFallback: true,
          },
        }),
      (err: unknown) => err instanceof TensorDataUnavailableError,
      `${tc.label}: extractExpertsToMoex must reject truncated tensor rather than zero-padding`,
    );
  }
});

test('extractExpertsToMoex exports valid 64x96 dense NVFP4 bit-exactly and refuses unrepresentable unaligned sub-slices', async () => {
  // 64x96 NVFP4: cols=96 is not divisible by blockElements=64, but full tensor has 64*96 = 6144 elems = 96 blocks = 3,456 bytes.
  for (const useStreamingSource of [false, true]) {
    const { model, gateBytes, upBytes, downBytes } = buildSyntheticDenseNvfp4Model({
      id: `synthetic_dense_nvfp4_64x96_${useStreamingSource ? 'stream' : 'mem'}`,
      hiddenDim: 64,
      ffnDim: 96,
      useStreamingSource,
    });

    const extracted = await extractExpertsToMoex({
      model,
      moeArch: null,
      options: {
        layerIndex: 0,
        expertIndices: [0],
        moeFamily: 'soft_differentiable',
        isDenseClusterFallback: true,
      },
    });

    const schemaCheck = validateMoexManifestAgainstExpxSchema(extracted.manifest);
    assert.equal(schemaCheck.valid, true, `64x96 manifest must pass schema validation: ${schemaCheck.errors.join('; ')}`);

    const parsed = await parseMoex(extracted.bytes, extracted.fileName);
    assert.equal(parsed.verification.valid, true);
    assert.equal(parsed.verification.bitExactVerified, true);
    assert.equal(parsed.verification.schemaValid, true);

    const exp = parsed.manifest.experts[0];
    const gateEntry = exp.tensors.find((t) => t.role === 'ffn_gate')!;
    const upEntry = exp.tensors.find((t) => t.role === 'ffn_up')!;
    const downEntry = exp.tensors.find((t) => t.role === 'ffn_down')!;

    assert.deepEqual(gateEntry.logicalShape, [96, 64]);
    assert.deepEqual(upEntry.logicalShape, [96, 64]);
    assert.deepEqual(downEntry.logicalShape, [64, 96]);
    assert.equal(downEntry.byteLength, 3456);

    assert.deepEqual(parsed.getTensorBytes(gateEntry), gateBytes);
    assert.deepEqual(parsed.getTensorBytes(upEntry), upBytes);
    assert.deepEqual(parsed.getTensorBytes(downEntry), downBytes);
  }

  // Unrepresentable strict sub-column slice: 64x1800 NVFP4 has slotCount=2 and 1800 % 64 !== 0,
  // so quantization blocks straddle row boundaries and a partial column band cannot be stored as raw_quantized_exact.
  const { model: unalignedMultiSlotModel } = buildSyntheticDenseNvfp4Model({
    id: 'synthetic_dense_nvfp4_64x1800_unaligned',
    hiddenDim: 64,
    ffnDim: 1800,
    useStreamingSource: false,
  });

  await assert.rejects(
    () =>
      extractExpertsToMoex({
        model: unalignedMultiSlotModel,
        moeArch: null,
        options: {
          layerIndex: 0,
          expertIndices: [0],
          moeFamily: 'soft_differentiable',
          isDenseClusterFallback: true,
        },
      }),
    /not block-aligned/i,
  );
});


