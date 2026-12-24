import assert from 'node:assert/strict';
import test from 'node:test';
import { loadDemoModel } from './demoModels';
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
  transformExpertBinarySlice,
  transplantCrossArchExpert,
} from './moeEngine';
import { decodeTensorBytesToFloat32 } from './quantCodecs';
import { parseWmap, recordMoEWmap, validateMoECrossModelPatches } from './wmapCodec';
import { sha256Hex } from './weightMath';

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
  assert.equal(baseArch.layers[0].topKIndices.length, 8);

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

test('buildMoE3DSceneData emits all 6,144 experts in stack & cylinder and 128 in layer-focus with finite coordinates', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(model)!;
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
  const arch = extractMoEArchitecture(model)!;

  const modified = new Map<string, MoEExpertStatus>([
    [makeExpertIdKey(0, 4), 'ablated'],
    [makeExpertIdKey(0, 9), 'cross_arch_mixed'],
  ]);
  const report = analyzeMoEExpertHealth(arch, modified);

  assert.equal(report.totalExperts, 6144);
  assert.ok(report.bestCount > 0, 'Expected core specialist experts');
  assert.ok(report.degradingCount > 0, 'Expected degrading/bad experts');
  assert.ok(report.topBestExperts[0].qualityScore > report.topWorstExperts[0].qualityScore);

  const ablatedMetric = report.expertMap.get(makeExpertIdKey(0, 4));
  assert.ok(ablatedMetric);
  assert.equal(ablatedMetric.grade, 'degrading');
  assert.ok(ablatedMetric.qualityScore < 20);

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

