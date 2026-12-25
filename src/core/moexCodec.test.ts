import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { loadDemoModel } from './demoModels';
import {
  extractMoEArchitecture,
  makeExpertSliceKey,
  readExpertProjectionBytes,
} from './moeEngine';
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
} from './moexCodec';
import { sha256Hex } from './weightMath';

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

test('MOEX v1 never authorizes a splice: matching bytes and foreign widths stay read-only', async () => {
  const [qwen, inkling] = await Promise.all([
    loadDemoModel('qwen4_35b_a3b_nvfp4'),
    loadDemoModel('inkling_26b_nvfp4'),
  ]);
  const qwenMoE = extractMoEArchitecture(qwen)!;

  // 1) Matching synthetic model layouts are not a source/basis/target witness
  const qwenArchiveRes = await extractExpertsToMoex({
    model: qwen,
    moeArch: qwenMoE,
    options: { layerIndex: 0, expertIndices: [1], includeRouterRow: true },
  });
  const qwenArchive = await parseMoex(qwenArchiveRes.bytes, qwenArchiveRes.fileName);
  const matchCompat = checkMoexInjectionCompatibility(qwenArchive, qwenArchive.manifest.experts[0], qwenMoE, 0);
  assert.equal(matchCompat.mode, 'layout_match_unverified');
  assert.equal(matchCompat.bitExactPossible, false);
  assert.equal(matchCompat.matchedTensorCount, 3);
  assert.match(matchCompat.reason, /router policy are unverified/);

  // Byte equality in a synthetic isolated overlay is possible but not an authorization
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

  const missingLayer = checkMoexInjectionCompatibility(qwenArchive, qwenArchive.manifest.experts[0], qwenMoE, 999);
  assert.equal(missingLayer.mode, 'incompatible');
  assert.match(missingLayer.reason, /not present/);
  const foreignRecord = {...qwenArchive.manifest.experts[0]};
  assert.equal(checkMoexInjectionCompatibility(qwenArchive, foreignRecord, qwenMoE, 0).mode, 'incompatible');
  const tampered = qwenArchiveRes.bytes.slice();
  tampered[tampered.length - 1] ^= 1;
  const corruptArchive = await parseMoex(tampered, 'corrupt.moex');
  assert.equal(corruptArchive.verification.valid, false);
  assert.equal(checkMoexInjectionCompatibility(corruptArchive, corruptArchive.manifest.experts[0], qwenMoE, 0).mode, 'incompatible');
  const sameSizeForeign = {...qwenArchive, manifest: {...qwenArchive.manifest, sourceModel: {...qwenArchive.manifest.sourceModel, fileName: 'other-checkpoint.safetensors'}}};
  const foreignCompat = checkMoexInjectionCompatibility(sameSizeForeign, sameSizeForeign.manifest.experts[0], qwenMoE, 0);
  assert.equal(foreignCompat.mode, 'layout_match_unverified');
  assert.equal(foreignCompat.bitExactPossible, false);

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

