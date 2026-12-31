import assert from 'node:assert/strict';
import test from 'node:test';
import { DEMO_FIXTURES, DemoModelId } from '../../../src/data/demoModels';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { buildUnifiedModelFromHfManifest, HF_LIVE_PRESETS } from '../../../src/core/huggingface/hfLiveLoader';
import { MAX_HF_SLICE_BYTES, type HfModelManifestResponse } from '../../../src/core/huggingface/hfProxyCore';
import {
  adaptOrSpliceExpertBytes,
  analyzeMoEExpertHealth,
  buildCompositeSegmentsWithExpertPatches,
  buildMoE3DSceneData,
  captureFullLayerClipboard,
  captureSingleExpertClipboard,
  computeExpertBinaryDiff,
  evaluateClipboardCompatibility,
  extractMoEArchitecture,
  getExpertSliceByteRange,
  inspectCrossArchDonorModel,
  makeExpertIdKey,
  makeExpertSliceKey,
  MoEExpertBinaryDiff,
  MoEExpertStatus,
  MoETransferProvenance,
  readExpertProjectionBytes,
  readTensorColumnWindowFloats,
  transformExpertBinarySlice,
  transplantCrossArchExpert,
} from '../../../src/engines/moe/moeEngine';
import { decodeTensorBytesToFloat32, encodeFloat32ToTensorBytes, getDtypeSpecForName } from '../../../src/core/formats/quantCodecs';
import { MAX_COLUMN_SLAB_BYTES } from '../../../src/core/storage/tensorIO';
import type { ByteSliceSource, TensorRecord, UnifiedModel } from '../../../src/core/types';
import { parseWmap, recordMoEWmap, validateMoECrossModelPatches } from '../../../src/core/formats/wmapCodec';
import { sha256Hex } from '../../../src/core/weightMath';

test('extractMoEArchitecture detects all 48x128=6,144 experts in Qwen4-35B-A3B NVFP4 and returns null for dense Inkling-2-Mini 26B', async () => {
  const baseModel = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const coderModel = await loadDemoModel('qwen4_35b_a3b_coder_nvfp4');
  const denseModel = await loadDemoModel('inkling_26b_nvfp4');

  assert.equal(extractMoEArchitecture(denseModel), null);

  const baseArch = extractMoEArchitecture(baseModel);
  assert.ok(baseArch, 'Expected MoE architecture for Qwen4-35B-A3B NVFP4');
  assert.equal(baseArch.layerCount, 48);
  assert.equal(baseArch.expertsPerLayer, 128);
  assert.equal(baseArch.expertsUsed, 8);
  assert.equal(baseArch.totalExperts, 6144);
  assert.equal(baseArch.dtype, 'NVFP4');
  assert.equal(baseArch.layers[0].bytesPerExpertProjection.gate, 1_032_192);
  assert.equal(baseArch.layers[0].bytesPerExpertProjection.up, 1_032_192);
  assert.equal(baseArch.layers[0].bytesPerExpertProjection.down, 1_032_192);
  assert.deepEqual(baseArch.layers[0].topKIndices, []);
  assert.equal(baseArch.metricsSource, 'unavailable');
  assert.equal(analyzeMoEExpertHealth(baseArch).bestCount, 0);

  const coderArch = extractMoEArchitecture(coderModel);
  assert.ok(coderArch, 'Expected MoE architecture for Qwen4-35B-A3B-Coder NVFP4');
  assert.equal(coderArch.totalExperts, 6144);

  // Confirm Coder checkpoint has genuinely distinct binary weights from Base checkpoint
  const baseSlice = await readExpertProjectionBytes(baseArch.layers[0], 'gate', 5);
  const coderSlice = await readExpertProjectionBytes(coderArch.layers[0], 'gate', 5);
  assert.ok(baseSlice && coderSlice);
  assert.equal(baseSlice.rawBytes.byteLength, 1_032_192);
  assert.equal(coderSlice.rawBytes.byteLength, 1_032_192);
  assert.notEqual(await sha256Hex(baseSlice.rawBytes), await sha256Hex(coderSlice.rawBytes));
});

// Give the two ranking tests explicit router observations. Inspecting a shape
// alone should never produce any scores, routes or expert health grades.
function withRouterPriors(model: Awaited<ReturnType<typeof loadDemoModel>>) {
  const arch = extractMoEArchitecture(model)!;
  const layers = Object.fromEntries(arch.layers.map(({ layerIndex, expertCount }) => {
    const values = Array.from({ length: expertCount }, (_, i) => (i + 1) / expertCount);
    return [layerIndex, {
      layerIndex, metricKind: 'hf_router_weight_l2' as const,
      sourceTensor: `blk.${layerIndex}.ffn_gate_inp.weight`,
      routerScores: values, expertRms: values, minRaw: values[0], maxRaw: 1,
    }];
  }));
  return { ...model, realMoEMetrics: { sourceLabel: 'Test router observations', layers } };
}

test('buildMoE3DSceneData emits all 6,144 experts in stack & cylinder and 128 in layer-focus with finite coordinates', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(withRouterPriors(model))!;
  assert.equal(arch.layers[0].topKIndices.length, 8);
  const modified = new Map<string, MoEExpertStatus>([
    [makeExpertIdKey(0, 3), 'edited'],
    [makeExpertIdKey(1, 7), 'pasted'],
  ]);

  for (const layoutMode of ['stack', 'cylinder', 'layer-focus'] as const) {
    const scene = buildMoE3DSceneData(arch, {
      layoutMode,
      colorMode: 'router',
      selectedLayer: 1,
      selectedExpert: 7,
      showRoutingArcs: true,
      modifiedExperts: modified,
    });

    const expectedVisible = layoutMode === 'layer-focus' ? 128 : 6144;
    assert.equal(scene.visibleExperts, expectedVisible);
    assert.equal(scene.positions.length, expectedVisible * 3);
    assert.equal(scene.scales.length, expectedVisible * 3);
    assert.equal(scene.colors.length, expectedVisible * 3);
    assert.ok(scene.routeLinePositions.length > 0, `Expected routing arcs for ${layoutMode}`);

    for (let i = 0; i < scene.positions.length; i++) {
      assert.ok(Number.isFinite(scene.positions[i]), `Non-finite position at ${i}`);
      assert.ok(Number.isFinite(scene.scales[i]), `Non-finite scale at ${i}`);
      assert.ok(Number.isFinite(scene.colors[i]), `Non-finite color at ${i}`);
    }
  }
});

test('transformExpertBinarySlice edits NVFP4 expert weights and raw binary bytes cleanly without altering slice size', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(model)!;
  const slice = await readExpertProjectionBytes(arch.layers[0], 'gate', 2);
  assert.ok(slice);

  // Scale x1.5
  const scaled = transformExpertBinarySlice(slice.rawBytes, slice.tensor.dtype, slice.sliceShape, {
    kind: 'scale',
    factor: 1.5,
  });
  assert.equal(scaled.nextBytes.byteLength, slice.rawBytes.byteLength);
  assert.ok(scaled.affectedCount > 0);
  assert.equal(scaled.hasNonFinite, false);

  // Zero-ablate
  const ablated = transformExpertBinarySlice(slice.rawBytes, slice.tensor.dtype, slice.sliceShape, {
    kind: 'ablate',
  });
  assert.equal(ablated.nextBytes.byteLength, slice.rawBytes.byteLength);
  let maxAbs = 0;
  for (let i = 0; i < ablated.nextFloats.length; i++) {
    const a = Math.abs(ablated.nextFloats[i]);
    if (a > maxAbs) maxAbs = a;
  }
  assert.equal(maxAbs, 0);

  // Raw single-byte patch
  const origByte = slice.rawBytes[10];
  const patchedByte = (origByte ^ 0x55) & 0xff;
  const byteEdit = transformExpertBinarySlice(slice.rawBytes, slice.tensor.dtype, slice.sliceShape, {
    kind: 'patch_byte',
    byteIndex: 10,
    newByteValue: patchedByte,
  });
  assert.equal(byteEdit.nextBytes.byteLength, slice.rawBytes.byteLength);
  assert.equal(byteEdit.nextBytes[10], patchedByte);
  assert.equal(byteEdit.nextBytes[11], slice.rawBytes[11]);
});

test('cross-model single-expert & full-layer binary copy/paste achieves bit-exact SHA-256 splice and zero-RAM composite export', async () => {
  const baseModel = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const coderModel = await loadDemoModel('qwen4_35b_a3b_coder_nvfp4');
  const baseArch = extractMoEArchitecture(baseModel)!;
  const coderArch = extractMoEArchitecture(coderModel)!;

  // 1. Copy single expert L0.E5 from Base Qwen4-35B-A3B
  const clipboard = await captureSingleExpertClipboard(baseArch, 0, 5);
  assert.equal(clipboard.kind, 'single_expert');
  assert.ok(clipboard.slices?.gate && clipboard.slices?.up && clipboard.slices?.down && clipboard.slices?.router);
  assert.equal(clipboard.slices.gate.rawBytes.byteLength, 1_032_192);

  // 2. Evaluate compatibility against Coder model blk.2
  const compat = evaluateClipboardCompatibility(clipboard, coderArch, 2);
  assert.equal(compat.mode, 'exact_binary');
  assert.equal(compat.perProjection.gate, 'exact');

  // 3. Verbatim zero-loss binary splice into Coder L2.E11
  const targetExisting = await readExpertProjectionBytes(coderArch.layers[2], 'gate', 11);
  assert.ok(targetExisting);
  const spliced = adaptOrSpliceExpertBytes(
    clipboard.slices.gate,
    targetExisting.tensor.dtype,
    targetExisting.sliceShape,
    targetExisting.rawBytes,
    1.0,
  );
  assert.equal(spliced.mode, 'exact_binary');
  assert.equal(await sha256Hex(spliced.nextBytes), clipboard.slices.gate.sha256);

  // 4. Blended splice (alpha = 0.5)
  const blended = adaptOrSpliceExpertBytes(
    clipboard.slices.gate,
    targetExisting.tensor.dtype,
    targetExisting.sliceShape,
    targetExisting.rawBytes,
    0.5,
  );
  assert.equal(blended.mode, 'blended');
  assert.equal(blended.nextBytes.byteLength, targetExisting.rawBytes.byteLength);

  // 5. Cross-dtype/shape adaptation (NVFP4 [896, 2048] -> F16 [64, 64])
  const adapted = adaptOrSpliceExpertBytes(clipboard.slices.gate, 'F16', [64, 64], undefined, 1.0);
  assert.equal(adapted.mode, 'adapted_requant');
  assert.equal(adapted.nextBytes.byteLength, 64 * 64 * 2);
  const decodedAdapted = decodeTensorBytesToFloat32(adapted.nextBytes, 'F16', 64 * 64);
  assert.equal(decodedAdapted.length, 4096);

  // 6. Full-layer zero-RAM clipboard capture + composite streaming segment verification
  const fullLayerClip = await captureFullLayerClipboard(baseArch, 1);
  assert.equal(fullLayerClip.kind, 'full_layer');
  assert.equal(fullLayerClip.expertCount, 128);
  assert.ok(fullLayerClip.totalBytes > 300_000_000);
  const layerCompat = evaluateClipboardCompatibility(fullLayerClip, coderArch, 4);
  assert.equal(layerCompat.mode, 'exact_binary');

  // 7. Verify buildCompositeSegmentsWithExpertPatches preserves exact 126 MB tensor byte length
  const gateTensor = coderArch.layers[2].gateTensor!;
  const overlayMap = new Map<string, Uint8Array>([
    [makeExpertSliceKey(gateTensor.name, 11), spliced.nextBytes],
  ]);
  const segments = buildCompositeSegmentsWithExpertPatches(gateTensor, overlayMap);
  assert.ok(segments && segments.length >= 3);
  const totalSegLen = segments.reduce((acc, s) => acc + (s.kind === 'bytes' ? s.bytes.byteLength : s.length), 0);
  assert.equal(totalSegLen, gateTensor.byteLength);

  // Verify the patched segment starts at expert #11's exact byte offset
  const range11 = getExpertSliceByteRange(gateTensor, 11, 128);
  assert.equal(segments[0].kind, 'slice');
  if (segments[0].kind === 'slice') {
    assert.equal(segments[0].length, range11.relativeByteOffset);
  }
  assert.equal(segments[1].kind, 'bytes');
  if (segments[1].kind === 'bytes') {
    assert.equal(await sha256Hex(segments[1].bytes), clipboard.slices.gate.sha256);
  }
});

test('analyzeMoEExpertHealth ranks best core specialists vs degrading experts and emits 3D health colors + binary-change beacons', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(withRouterPriors(model))!;
  assert.equal(arch.layers[0].topKIndices.length, 8);

  const modified = new Map<string, MoEExpertStatus>([
    [makeExpertIdKey(0, 4), 'ablated'],
    [makeExpertIdKey(0, 9), 'cross_arch_mixed'],
  ]);
  const report = analyzeMoEExpertHealth(arch, modified);

  assert.equal(report.totalExperts, 6144);
  assert.ok(report.bestCount > 0, 'Expected core specialist experts');
  assert.ok(report.degradingCount > 0, 'Expected degrading/bad experts');
  assert.ok(
    report.topBestExperts[0].qualityScore !== null &&
      report.topWorstExperts[0].qualityScore !== null &&
      report.topBestExperts[0].qualityScore > report.topWorstExperts[0].qualityScore,
  );

  const ablatedMetric = report.expertMap.get(makeExpertIdKey(0, 4));
  assert.ok(ablatedMetric);
  assert.equal(ablatedMetric.grade, 'degrading');
  assert.ok(ablatedMetric.qualityScore !== null && ablatedMetric.qualityScore < 20);

  const scene = buildMoE3DSceneData(arch, {
    layoutMode: 'stack',
    colorMode: 'health',
    selectedLayer: 0,
    selectedExpert: 9,
    showRoutingArcs: true,
    modifiedExperts: modified,
    healthReport: report,
  });
  assert.equal(scene.changedExpertCount, 2);
  assert.equal(scene.changedBeaconPositions.length, 6);
  assert.equal(scene.changedBeaconColors.length, 6);
  for (let i = 0; i < scene.changedBeaconPositions.length; i++) {
    assert.ok(Number.isFinite(scene.changedBeaconPositions[i]));
  }
});

test('computeExpertBinaryDiff reports 0 changed bytes on base and exact byte diff + SHA-256 shift after edit', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(model)!;
  const layer0 = arch.layers[0];

  const baseDiff = await computeExpertBinaryDiff(layer0, 3, 'edited');
  assert.equal(baseDiff.changedBytes, 0);
  assert.equal(baseDiff.byteDiffPct, 0);
  assert.equal(baseDiff.baseSha256, baseDiff.currentSha256);

  const gateSlice = await readExpertProjectionBytes(layer0, 'gate', 3);
  assert.ok(gateSlice);
  const edited = transformExpertBinarySlice(gateSlice.rawBytes, gateSlice.tensor.dtype, gateSlice.sliceShape, {
    kind: 'scale',
    factor: 1.4,
  });
  const overlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(gateSlice.tensor.name, 3), edited.nextBytes],
  ]);

  const afterDiff = await computeExpertBinaryDiff(layer0, 3, 'edited', overlays);
  assert.ok(afterDiff.changedBytes > 0);
  assert.ok(afterDiff.byteDiffPct > 0);
  assert.ok(afterDiff.l2Delta > 0);
  assert.notEqual(afterDiff.baseSha256, afterDiff.currentSha256);
  assert.deepEqual(afterDiff.touchedProjections, ['gate']);
});

test('cross-architecture specific-expert mixing transplants dense Inkling-2-Mini 26B SwiGLU cluster into Qwen4-35B-A3B without MergeKit', async () => {
  const inkling = await loadDemoModel('inkling_26b_nvfp4');
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const donorSummary = inspectCrossArchDonorModel(inkling);
  const qwenArch = extractMoEArchitecture(qwen)!;

  assert.ok(donorSummary);
  assert.equal(donorSummary.isDenseFFN, true);
  assert.equal(donorSummary.hiddenDim, 5120);
  assert.equal(donorSummary.ffnDim, 29440);
  assert.equal(donorSummary.slotsPerLayer, 32);

  for (const alignmentMethod of [
    'coupled_svd_procrustes',
    'ties_sign_consensus',
    'salience_subspace_fold',
  ] as const) {
    const res = await transplantCrossArchExpert({
      donorModel: inkling,
      donorLayerIndex: 2,
      donorSlotIndex: 5,
      targetLayer: qwenArch.layers[0],
      targetExpertIndex: 12,
      alignmentMethod,
      blendAlpha: 0.7,
    });

    assert.ok(res.nextProjectionBytes.gate && res.nextProjectionBytes.up && res.nextProjectionBytes.down);
    assert.equal(res.nextProjectionBytes.gate.byteLength, 1_032_192);
    assert.equal(res.nextProjectionBytes.up.byteLength, 1_032_192);
    assert.equal(res.nextProjectionBytes.down.byteLength, 1_032_192);
    assert.ok(res.affectedCount > 0);
    assert.ok(res.combinedSha256.length === 64);

    // Confirm all re-encoded NVFP4 weights decode cleanly with 0 NaN/Inf
    const decoded = decodeTensorBytesToFloat32(res.nextProjectionBytes.gate.subarray(0, 4096), 'NVFP4', 2048);
    for (let i = 0; i < decoded.length; i++) {
      assert.ok(Number.isFinite(decoded[i]), `Non-finite weight under ${alignmentMethod} at ${i}`);
    }
  }
});

test('validateMoECrossModelPatches and recordMoEWmap v2 validate cross-arch patches, reject corrupt lengths, and round-trip via parseWmap', async () => {
  const inkling = await loadDemoModel('inkling_26b_nvfp4');
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const qwenArch = extractMoEArchitecture(qwen)!;
  const layer0 = qwenArch.layers[0];

  const mixed = await transplantCrossArchExpert({
    donorModel: inkling,
    donorLayerIndex: 0,
    donorSlotIndex: 1,
    targetLayer: layer0,
    targetExpertIndex: 7,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.65,
  });

  const sliceOverlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(layer0.gateTensor!.name, 7), mixed.nextProjectionBytes.gate!],
    [makeExpertSliceKey(layer0.upTensor!.name, 7), mixed.nextProjectionBytes.up!],
    [makeExpertSliceKey(layer0.downTensor!.name, 7), mixed.nextProjectionBytes.down!],
  ]);
  const modExperts = new Map<string, MoEExpertStatus>([[makeExpertIdKey(0, 7), 'cross_arch_mixed']]);
  const diff = await computeExpertBinaryDiff(layer0, 7, 'cross_arch_mixed', sliceOverlays);
  const diffMap = new Map<string, MoEExpertBinaryDiff>([[makeExpertIdKey(0, 7), diff]]);
  const transfers: MoETransferProvenance[] = [
    {
      id: 'tr_test_1',
      kind: 'cross_arch_mix',
      sourceModelFileName: inkling.fileName,
      sourceArch: inkling.arch,
      sourceLayerIndex: 0,
      sourceSlotIndex: 1,
      targetLayerIndex: 0,
      targetExpertIndex: 7,
      alignmentMethod: 'coupled_svd_procrustes',
      blendAlpha: 0.65,
      projections: ['gate', 'up', 'down'],
      byteLength: mixed.totalBytes,
      sha256: mixed.combinedSha256,
      validated: true,
      recordedAt: Date.now(),
    },
  ];
  const health = analyzeMoEExpertHealth(qwenArch, modExperts, diffMap);

  // 1. Valid patches pass validation & export cleanly to WMAP v2
  const bundle = await recordMoEWmap({
    model: qwen,
    moeArchitecture: qwenArch,
    modifiedExperts: modExperts,
    expertBinaryDiffs: diffMap,
    expertSliceOverlays: sliceOverlays,
    layerBinaryOverrides: new Map(),
    transfers,
    healthReport: health,
  });
  assert.equal(bundle.validation.passed, true);
  assert.equal(bundle.validation.checkedPatches, 3);
  assert.equal(bundle.validation.checkedCrossArchMixes, 1);
  assert.equal(bundle.patchCount, 3);
  assert.ok(bundle.fileName.endsWith('.moe-patches.wmap'));

  // 2. Round-trip parse via parseWmap
  const reloaded = await parseWmap(bundle.bytes, bundle.fileName);
  assert.equal(reloaded.format, 'wmap');
  assert.equal(reloaded.formatVersion, 'WMAP v2 · MoE Patches');
  const validatedMeta = reloaded.metadata.find((m) => m.key === 'wmap.moe_validated');
  assert.equal(validatedMeta?.value, true);
  const patchCountMeta = reloaded.metadata.find((m) => m.key === 'wmap.moe_patch_count');
  assert.equal(patchCountMeta?.value, 3);

  // 3. Corrupt byte length must fail validation cleanly
  const corruptOverlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(layer0.gateTensor!.name, 7), new Uint8Array(128)],
  ]);
  const badReport = await validateMoECrossModelPatches(qwen, qwenArch, corruptOverlays, new Map(), transfers);
  assert.equal(badReport.passed, false);
  assert.ok(badReport.errors.length > 0);
});

test('all 5 Live HF NVFP4 MoE presets are registered, transposed [H,E] router column slicing works, and packed U8 FP4 refuses float-domain corruption', async () => {
  const expectedRepos: { id: DemoModelId; repoId: string; experts: number }[] = [
    { id: 'deepseek_v4_1_flash_nvfp4', repoId: 'nvidia/DeepSeek-V4.1-Flash-NVFP4', experts: 384 },
    { id: 'kimi_k3_1_pro_nvfp4', repoId: 'nvidia/Kimi-K3.1-Pro-NVFP4', experts: 896 },
    { id: 'glm_5_3_nvfp4', repoId: 'nvidia/GLM-5.3-NVFP4', experts: 256 },
    { id: 'qwen4_nvfp4', repoId: 'RadixArk/Qwen4-35B-A3B-NVFP4', experts: 256 },
    { id: 'ergo_1_nvfp4', repoId: 'Tesseract3D/ERGO-NVFP4', experts: 256 },
  ];

  assert.equal(HF_LIVE_PRESETS.length, 5);
  for (const spec of expectedRepos) {
    const fixture = DEMO_FIXTURES.find((f) => f.id === spec.id);
    assert.ok(fixture, `Expected ${spec.id} in DEMO_FIXTURES`);
    assert.equal(fixture.isMoE, true, `Expected ${spec.id} to be flagged isMoE`);
    assert.equal(fixture.isLiveHf, true, `Expected ${spec.id} to be flagged isLiveHf`);
    assert.equal(fixture.hfRepoId, spec.repoId);
    assert.equal(fixture.moeExpertCount, spec.experts);
  }

  // Offline ERGO-style packed_3d manifest with transposed F32 [H=8, E=16] gate_kernel
  const H = 8;
  const E = 16;
  const routerMatrix = new Float32Array(H * E);
  for (let h = 0; h < H; h++) {
    for (let e = 0; e < E; e++) {
      routerMatrix[h * E + e] = h * 100 + e;
    }
  }
  const routerBytes = new Uint8Array(routerMatrix.buffer);
  const downBytes = new Uint8Array(E * 4 * 16);
  for (let i = 0; i < downBytes.length; i++) downBytes[i] = ((i * 5 + 1) & 0x77) | 0x11;

  const scores = Array.from({ length: E }, (_, e) => (e + 1) / E);
  const manifest: HfModelManifestResponse = {
    repo: 'Tesseract3D/ERGO-NVFP4',
    modelType: 'ergo',
    architectures: ['ErgoForCausalLM'],
    numLayers: 2,
    hiddenSize: H,
    numExperts: E,
    numExpertsPerTok: 4,
    shardCount: 1,
    totalRawTensorCount: 2,
    totalSizeBytes: routerBytes.byteLength + downBytes.byteLength,
    vocabSize: 32000,
    contextLength: 4096,
    config: { model_type: 'ergo', hidden_size: H, num_local_experts: E },
    layoutKind: 'packed_3d',
    tensors: [
      {
        name: 'layers.1.feed_forward.gate_kernel',
        dtype: 'F32',
        shape: [H, E],
        byteLength: routerBytes.byteLength,
        shard: 'model-00001-of-00001.safetensors',
      },
      {
        name: 'layers.1.feed_forward.down_proj.weight',
        dtype: 'U8',
        shape: [E, 4, 16],
        byteLength: downBytes.byteLength,
        shard: 'model-00001-of-00001.safetensors',
      },
    ],
    moeMetrics: {
      sourceLabel: 'Offline ERGO Fixture · 1/1L',
      layers: {
        1: {
          layerIndex: 1,
          metricKind: 'hf_router_weight_l2',
          sourceTensor: 'layers.1.feed_forward.gate_kernel',
          routerScores: scores,
          expertRms: scores.map((s) => s * 0.2),
          expertRmsKind: 'router_derived',
          minRaw: 0.05,
          maxRaw: 1.0,
        },
      },
    },
  };

  const blobByTensor: Record<string, Uint8Array> = {
    'layers.1.feed_forward.gate_kernel': routerBytes,
    'layers.1.feed_forward.down_proj.weight': downBytes,
  };
  const liveModel = buildUnifiedModelFromHfManifest(manifest, async (_repo, tensor, start, end) => {
    const buf = blobByTensor[tensor];
    assert.ok(buf, `Unexpected tensor slice request: ${tensor}`);
    return buf.slice(start, end);
  });

  assert.equal(liveModel.format, 'safetensors');
  assert.equal(liveModel.formatVersion, 'SafeTensors · Live HF');

  const arch = extractMoEArchitecture(liveModel);
  assert.ok(arch, 'Expected MoE architecture extracted from ERGO fixture');
  assert.equal(arch.metricsSource, 'hf_real');
  assert.equal(arch.layerCount, 1);
  assert.equal(arch.expertsPerLayer, E);
  assert.equal(arch.expertsUsed, 4);

  // UB-012: transposed [H=8, E=16] router slice must gather column `e` across all H rows, NOT contiguous bytes!
  const targetExpert = 7;
  const routerSlice = await readExpertProjectionBytes(arch.layers[0], 'router', targetExpert);
  assert.ok(routerSlice);
  assert.equal(routerSlice.rawBytes.byteLength, H * 4);
  const gathered = new Float32Array(
    routerSlice.rawBytes.buffer,
    routerSlice.rawBytes.byteOffset,
    H,
  );
  for (let h = 0; h < H; h++) {
    assert.equal(gathered[h], h * 100 + targetExpert, `Row ${h} must read column ${targetExpert}`);
  }

  // UB-002: packed U8 FP4 refuses float-domain scale cleanly while allowing ablate & patch_byte
  const downSlice = await readExpertProjectionBytes(arch.layers[0], 'down', 0);
  assert.ok(downSlice);
  assert.throws(
    () => transformExpertBinarySlice(downSlice.rawBytes, 'U8', downSlice.sliceShape, { kind: 'scale', factor: 1.2 }),
    /packed FP4\/U8/i,
  );
  const ablatedDown = transformExpertBinarySlice(downSlice.rawBytes, 'U8', downSlice.sliceShape, { kind: 'ablate' });
  assert.ok(ablatedDown.nextBytes.every((b) => b === 0));

  // 3D scene generation with finite coordinates
  const scene = buildMoE3DSceneData(arch, {
    layoutMode: 'stack',
    colorMode: 'router',
    selectedLayer: arch.layers[0].layerIndex,
    selectedExpert: 0,
    showRoutingArcs: true,
    modifiedExperts: new Map(),
  });
  assert.equal(scene.visibleExperts, E);
  assert.ok(Number.isFinite(scene.bounds.radius) && scene.bounds.radius > 0);
});

test('extractMoEArchitecture passes through realMoEMetrics without PRNG fallback and NEVER rotates/copies layer 0 to unmeasured layers', async () => {
  const baseModel = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const customScores = new Array(128).fill(0.1);
  const customRms = new Array(128).fill(0.05);
  customScores[42] = 0.99;
  customScores[7] = 0.95;
  customRms[42] = 0.31;

  const modelWithReal = {
    ...baseModel,
    realMoEMetrics: {
      sourceLabel: 'Unit Test HF Router Bias · 1/48L',
      layers: {
        0: {
          layerIndex: 0,
          metricKind: 'hf_router_bias' as const,
          sourceTensor: 'blk.0.ffn_gate_inp.bias',
          routerScores: customScores,
          expertRms: customRms,
          minRaw: -1,
          maxRaw: 1,
        },
      },
    },
  };

  const arch = extractMoEArchitecture(modelWithReal)!;
  assert.equal(arch.metricsSource, 'hf_real');
  assert.equal(arch.layers[0].isMeasured, true);
  assert.equal(arch.layers[0].topKIndices[0], 42);
  assert.equal(arch.layers[0].topKIndices[1], 7);
  assert.ok(Math.abs(arch.layers[0].routerScores[42] - 0.99) < 1e-4);
  assert.ok(Math.abs(arch.layers[0].expertRms[42] - 0.31) < 1e-4);

  // US-004: Unmeasured layers (1..47) must be explicitly flagged isMeasured=false and NOT copy/rotate layer 0 scores!
  assert.equal(arch.layers[1].isMeasured, false);
  assert.equal(arch.layers[1].topKIndices.length, 0);
  assert.ok(arch.layers[1].routerScores.every((s) => s === 0));
});

test('readTensorColumnWindowFloats matches legacy per-row decoding bit-for-bit across NVFP4, Q4_K, BF16, and F16 for aligned and unaligned windows', async () => {
  async function legacyReadColumnWindowFloats(
    tensor: TensorRecord,
    colStart: number,
    colCount: number,
  ): Promise<Float32Array> {
    const rows = tensor.logicalShape[0];
    const cols = tensor.logicalShape[1];
    const safeColStart = Math.max(0, Math.min(cols - 1, colStart));
    const safeColCount = Math.max(0, Math.min(colCount, cols - safeColStart));
    const out = new Float32Array(rows * safeColCount);
    const spec = getDtypeSpecForName(tensor.dtype);
    const blockElems = Math.max(1, spec.blockElements);
    const blockBytes = Math.max(1, spec.bytesPerBlock);

    for (let r = 0; r < rows; r++) {
      const elemStart = r * cols + safeColStart;
      const firstBlock = Math.floor(elemStart / blockElems);
      const lastBlock = Math.ceil((elemStart + safeColCount) / blockElems);
      const byteStart = firstBlock * blockBytes;
      const byteEnd = Math.min(tensor.byteLength, lastBlock * blockBytes);
      if (byteEnd <= byteStart) continue;
      const rawSlice = await tensor.source!.readSlice(tensor.byteOffset + byteStart, tensor.byteOffset + byteEnd);
      const decoded = decodeTensorBytesToFloat32(rawSlice, tensor.dtype, (lastBlock - firstBlock) * blockElems);
      const localOffset = elemStart - firstBlock * blockElems;
      out.set(decoded.subarray(localOffset, localOffset + safeColCount), r * safeColCount);
    }
    return out;
  }

  const cases: Array<{
    dtype: string;
    rows: number;
    cols: number;
    colStart: number;
    colCount: number;
  }> = [
    { dtype: 'NVFP4', rows: 16, cols: 256, colStart: 64, colCount: 64 }, // aligned
    { dtype: 'NVFP4', rows: 16, cols: 256, colStart: 23, colCount: 81 }, // unaligned
    { dtype: 'NVFP4', rows: 10, cols: 100, colStart: 13, colCount: 55 }, // unaligned row stride (100 % 64 !== 0)
    { dtype: 'Q4_K', rows: 12, cols: 512, colStart: 0, colCount: 256 }, // aligned
    { dtype: 'Q4_K', rows: 12, cols: 512, colStart: 45, colCount: 280 }, // unaligned
    { dtype: 'BF16', rows: 16, cols: 96, colStart: 19, colCount: 37 },
    { dtype: 'F16', rows: 16, cols: 96, colStart: 11, colCount: 41 },
  ];

  for (const tc of cases) {
    const spec = getDtypeSpecForName(tc.dtype);
    const blockElems = Math.max(1, spec.blockElements);
    const blockBytes = Math.max(1, spec.bytesPerBlock);
    const totalBlocks = Math.ceil((tc.rows * tc.cols) / blockElems);
    const totalBytes = totalBlocks * blockBytes;
    const byteOffset = 64;
    const backing = new Uint8Array(byteOffset + totalBytes);
    for (let i = 0; i < backing.byteLength; i++) {
      backing[i] = (i * 73 + 29) & 0xff;
    }

    let calls = 0;
    const source: ByteSliceSource = {
      name: `colwin_${tc.dtype}`,
      size: backing.byteLength,
      async readSlice(start: number, end: number) {
        calls++;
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

    const slabFloats = await readTensorColumnWindowFloats(tensor, tc.colStart, tc.colCount);
    assert.equal(calls, 1, `${tc.dtype}: small tensor should read in 1 slab call, got ${calls}`);

    const legacyFloats = await legacyReadColumnWindowFloats(tensor, tc.colStart, tc.colCount);
    assert.equal(slabFloats.length, legacyFloats.length);
    for (let i = 0; i < slabFloats.length; i++) {
      assert.ok(
        Object.is(slabFloats[i], legacyFloats[i]) ||
          (Number.isNaN(slabFloats[i]) && Number.isNaN(legacyFloats[i])),
        `${tc.dtype} [${tc.colStart}..+${tc.colCount}] mismatch at index ${i}: got ${slabFloats[i]}, expected ${legacyFloats[i]}`,
      );
    }
  }
});

test('transplantCrossArchExpert dense down_proj caps readSlice calls at <= 25 (<= 21) and <= MAX_HF_SLICE_BYTES on inkling_26b_nvfp4', async () => {
  const [inkling, qwen] = await Promise.all([
    loadDemoModel('inkling_26b_nvfp4'),
    loadDemoModel('qwen4_35b_a3b_nvfp4'),
  ]);
  const qwenArch = extractMoEArchitecture(qwen)!;
  const donor = inspectCrossArchDonorModel(inkling)!;
  const downTensor = donor.layers[0].downTensor;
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
    const res = await transplantCrossArchExpert({
      donorModel: inkling,
      donorLayerIndex: 0,
      donorSlotIndex: 0,
      targetLayer: qwenArch.layers[0],
      targetExpertIndex: 0,
      alignmentMethod: 'salience_subspace_fold',
      blendAlpha: 0.5,
    });
    assert.ok(res.totalBytes > 0);
    assert.ok(readCalls <= 25, `1-cluster transplant issued ${readCalls} readSlice calls (limit 25)`);
    assert.ok(readCalls <= 21, `1-cluster transplant issued ${readCalls} readSlice calls (target <= 21)`);
    assert.ok(maxSliceLen <= MAX_COLUMN_SLAB_BYTES, `max readSlice ${maxSliceLen} exceeded 8 MiB slab cap`);
    assert.ok(maxSliceLen <= MAX_HF_SLICE_BYTES, `max readSlice ${maxSliceLen} exceeded MAX_HF_SLICE_BYTES`);
  } finally {
    downTensor.source = origSource;
  }
});

function makeSyntheticF32Tensor(
  name: string,
  logicalShape: number[],
  role: string,
  values: Float32Array,
): TensorRecord {
  const rawBytes = encodeFloat32ToTensorBytes(values, 'F32');
  return {
    name,
    dtype: 'F32',
    physicalShape: [...logicalShape].reverse(),
    logicalShape,
    elementCount: values.length,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: rawBytes.byteLength,
    rawBytes,
    layerIndex: 0,
    role,
    group: 'blk.0',
    isRawOnly: false,
    source: undefined,
  };
}

function makeSyntheticModel(id: string, tensors: TensorRecord[]): UnifiedModel {
  return {
    id,
    fileName: `${id}.safetensors`,
    format: 'safetensors',
    formatVersion: 'SafeTensors (synthetic test)',
    byteSize: tensors.reduce((acc, t) => acc + t.byteLength, 0),
    totalParams: tensors.reduce((acc, t) => acc + t.elementCount, 0),
    arch: id,
    alignment: 32,
    endianness: 'le',
    isReadOnly: true,
    warnings: [],
    layoutFlags: [],
    metadata: [],
    tensors,
    byteMapSegments: [],
    graph: { nodes: [], edges: [] },
  };
}

function evalSwiGLU(
  gate: Float32Array,
  up: Float32Array,
  down: Float32Array,
  ffnDim: number,
  hiddenDim: number,
  x: Float32Array,
): Float64Array {
  const out = new Float64Array(hiddenDim);
  for (let k = 0; k < ffnDim; k++) {
    let gDot = 0;
    let uDot = 0;
    const off = k * hiddenDim;
    for (let h = 0; h < hiddenDim; h++) {
      gDot += gate[off + h] * x[h];
      uDot += up[off + h] * x[h];
    }
    const silu = gDot / (1 + Math.exp(-gDot));
    const act = silu * uDot;
    for (let h = 0; h < hiddenDim; h++) {
      out[h] += act * down[h * ffnDim + k];
    }
  }
  return out;
}

test('transplantCrossArchExpert preserves exact SwiGLU functional identity under coupled_svd_procrustes sign flips', async () => {
  const H = 8;
  const F = 4;
  const E = 2;
  const targetExpertIndex = 1;

  const donorGate = new Float32Array(F * H);
  const donorUp = new Float32Array(F * H);
  const donorDown = new Float32Array(H * F);
  for (let k = 0; k < F; k++) {
    for (let h = 0; h < H; h++) {
      donorGate[k * H + h] = Math.sin((k + 1) * 1.3 + h * 0.7) * 0.8 + 0.25;
      donorUp[k * H + h] = Math.cos((k + 1) * 0.9 - h * 0.5) * 0.7 - 0.15;
      donorDown[h * F + k] = Math.sin((h + 1) * 0.6 + k * 1.1) * 0.6;
    }
  }

  // Test all 4 (tgtGate, tgtUp) sign combinations relative to donor:
  // k=0: (-gate, -up) -> up dot < 0 -> flip (up, down), keep gate
  // k=1: (-gate, +up) -> up dot > 0 -> no flip (even if gate dot < 0)
  // k=2: (+gate, -up) -> up dot < 0 -> flip (up, down), keep gate
  // k=3: (+gate, +up) -> up dot > 0 -> no flip
  const gateSigns = [-1, -1, 1, 1];
  const upSigns = [-1, 1, -1, 1];

  const packedGate = new Float32Array(E * F * H).fill(0.1);
  const packedUp = new Float32Array(E * F * H).fill(0.1);
  const packedDown = new Float32Array(E * H * F).fill(0.1);
  const expertOff = targetExpertIndex * F * H;
  for (let k = 0; k < F; k++) {
    for (let h = 0; h < H; h++) {
      const idx = k * H + h;
      packedGate[expertOff + idx] = gateSigns[k] * donorGate[idx];
      packedUp[expertOff + idx] = upSigns[k] * donorUp[idx];
    }
  }

  const donorModel = makeSyntheticModel('swiglu-sign-donor', [
    makeSyntheticF32Tensor('blk.0.ffn_gate.weight', [F, H], 'ffn_gate', donorGate),
    makeSyntheticF32Tensor('blk.0.ffn_up.weight', [F, H], 'ffn_up', donorUp),
    makeSyntheticF32Tensor('blk.0.ffn_down.weight', [H, F], 'ffn_down', donorDown),
  ]);
  const targetModel = makeSyntheticModel('swiglu-sign-target', [
    makeSyntheticF32Tensor('blk.0.ffn_gate_exps.weight', [E, F, H], 'ffn_gate', packedGate),
    makeSyntheticF32Tensor('blk.0.ffn_up_exps.weight', [E, F, H], 'ffn_up', packedUp),
    makeSyntheticF32Tensor('blk.0.ffn_down_exps.weight', [E, H, F], 'ffn_down', packedDown),
  ]);
  const targetArch = extractMoEArchitecture(targetModel)!;

  const res = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer: targetArch.layers[0],
    targetExpertIndex,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 1,
    rmsEnergyMatch: false,
  });

  const outGate = decodeTensorBytesToFloat32(res.nextProjectionBytes.gate!, 'F32', F * H);
  const outUp = decodeTensorBytesToFloat32(res.nextProjectionBytes.up!, 'F32', F * H);
  const outDown = decodeTensorBytesToFloat32(res.nextProjectionBytes.down!, 'F32', H * F);

  for (let k = 0; k < F; k++) {
    const expectedUpSign = upSigns[k];
    for (let h = 0; h < H; h++) {
      assert.equal(outGate[k * H + h], donorGate[k * H + h], `gate row ${k} col ${h} must remain unnegated`);
      assert.equal(outUp[k * H + h], expectedUpSign * donorUp[k * H + h], `up row ${k} col ${h} sign mismatch`);
      assert.equal(outDown[h * F + k], expectedUpSign * donorDown[h * F + k], `down row ${h} col ${k} sign mismatch`);
    }
  }

  // Verify exact SwiGLU functional equivalence on multiple input vectors
  for (let trial = 0; trial < 4; trial++) {
    const x = new Float32Array(H);
    for (let h = 0; h < H; h++) x[h] = Math.sin((trial + 1) * 1.7 + h * 0.9) * 1.5;
    const expectedY = evalSwiGLU(donorGate, donorUp, donorDown, F, H, x);
    const actualY = evalSwiGLU(outGate, outUp, outDown, F, H, x);
    let maxAbsDiff = 0;
    for (let h = 0; h < H; h++) {
      maxAbsDiff = Math.max(maxAbsDiff, Math.abs(actualY[h] - expectedY[h]));
    }
    assert.ok(maxAbsDiff < 1e-5, `trial ${trial}: SwiGLU output diverged (maxAbsDiff=${maxAbsDiff})`);
  }
});

test('transplantCrossArchExpert zero-pads extra FFN rows when srcFfnRows < targetFfnDim without modulo wrapping', async () => {
  const H = 8;
  const srcF = 4;
  const tgtF = 10;
  const E = 2;
  const targetExpertIndex = 0;

  const donorGate = new Float32Array(srcF * H);
  const donorUp = new Float32Array(srcF * H);
  const donorDown = new Float32Array(H * srcF);
  for (let k = 0; k < srcF; k++) {
    for (let h = 0; h < H; h++) {
      donorGate[k * H + h] = (k + 1) * 0.5 + h * 0.05;
      donorUp[k * H + h] = (k + 1) * 0.3 - h * 0.04;
      donorDown[h * srcF + k] = (h + 1) * 0.2 + k * 0.1;
    }
  }

  const packedGate = new Float32Array(E * tgtF * H).fill(2.0);
  const packedUp = new Float32Array(E * tgtF * H).fill(2.0);
  const packedDown = new Float32Array(E * H * tgtF).fill(3.0);

  const donorModel = makeSyntheticModel('widen-donor', [
    makeSyntheticF32Tensor('blk.0.ffn_gate.weight', [srcF, H], 'ffn_gate', donorGate),
    makeSyntheticF32Tensor('blk.0.ffn_up.weight', [srcF, H], 'ffn_up', donorUp),
    makeSyntheticF32Tensor('blk.0.ffn_down.weight', [H, srcF], 'ffn_down', donorDown),
  ]);
  const targetModel = makeSyntheticModel('widen-target', [
    makeSyntheticF32Tensor('blk.0.ffn_gate_exps.weight', [E, tgtF, H], 'ffn_gate', packedGate),
    makeSyntheticF32Tensor('blk.0.ffn_up_exps.weight', [E, tgtF, H], 'ffn_up', packedUp),
    makeSyntheticF32Tensor('blk.0.ffn_down_exps.weight', [E, H, tgtF], 'ffn_down', packedDown),
  ]);
  const targetArch = extractMoEArchitecture(targetModel)!;

  // Full transplant (alpha = 1): rows k >= srcF must be exact 0 (not duplicated donor rows)
  const fullRes = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer: targetArch.layers[0],
    targetExpertIndex,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 1,
    rmsEnergyMatch: false,
  });

  const outGate = decodeTensorBytesToFloat32(fullRes.nextProjectionBytes.gate!, 'F32', tgtF * H);
  const outUp = decodeTensorBytesToFloat32(fullRes.nextProjectionBytes.up!, 'F32', tgtF * H);
  const outDown = decodeTensorBytesToFloat32(fullRes.nextProjectionBytes.down!, 'F32', H * tgtF);

  for (let k = srcF; k < tgtF; k++) {
    for (let h = 0; h < H; h++) {
      assert.equal(outGate[k * H + h], 0, `widened gate row ${k} col ${h} must be zero-padded`);
      assert.equal(outUp[k * H + h], 0, `widened up row ${k} col ${h} must be zero-padded`);
      assert.equal(outDown[h * tgtF + k], 0, `widened down row ${h} col ${k} must be zero-padded`);
    }
  }

  // Zero-padded widening preserves exact SwiGLU output of the donor
  const x = new Float32Array([0.5, -0.3, 0.8, -0.2, 0.4, 0.1, -0.7, 0.6]);
  const donorY = evalSwiGLU(donorGate, donorUp, donorDown, srcF, H, x);
  const widenedY = evalSwiGLU(outGate, outUp, outDown, tgtF, H, x);
  for (let h = 0; h < H; h++) {
    assert.ok(Math.abs(widenedY[h] - donorY[h]) < 1e-5, `widened SwiGLU mismatch at dim ${h}`);
  }

  // Partial blend (alpha = 0.5): zero-padded rows blend cleanly with target weights (no NaN/Inf)
  const blendedRes = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer: targetArch.layers[0],
    targetExpertIndex,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.5,
    rmsEnergyMatch: false,
  });
  const blendGate = decodeTensorBytesToFloat32(blendedRes.nextProjectionBytes.gate!, 'F32', tgtF * H);
  const blendUp = decodeTensorBytesToFloat32(blendedRes.nextProjectionBytes.up!, 'F32', tgtF * H);
  const blendDown = decodeTensorBytesToFloat32(blendedRes.nextProjectionBytes.down!, 'F32', H * tgtF);
  for (let k = srcF; k < tgtF; k++) {
    for (let h = 0; h < H; h++) {
      assert.equal(blendGate[k * H + h], 1.0, `blended zero-padded gate row ${k} col ${h}`);
      assert.equal(blendUp[k * H + h], 1.0, `blended zero-padded up row ${k} col ${h}`);
      assert.equal(blendDown[h * tgtF + k], 1.5, `blended zero-padded down row ${h} col ${k}`);
    }
  }
});



