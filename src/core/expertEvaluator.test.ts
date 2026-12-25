import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDemoModel } from './demoModels';
import {
  computeKLAndJSDivergence,
  evaluateCrossLayerKLTrend,
  evaluateLayerExpertsKL,
  evaluateLayerPairCompatibility,
  evaluateModelStructuralCompatibility,
  extractModelStructuralSummary,
  generateSwapConfidenceReport,
} from './expertEvaluator';
import {
  extractMoEArchitecture,
  makeExpertIdKey,
  makeExpertSliceKey,
  MoEExpertStatus,
  readExpertProjectionBytes,
  resolveMoEProjectionTensor,
  transformExpertBinarySlice,
} from './moeEngine';

test('computeKLAndJSDivergence satisfies non-negativity, identity, and monotonicity', () => {
  const p = new Float32Array([0.5, 0.25, 0.15, 0.1]);
  const qSame = new Float32Array([0.5, 0.25, 0.15, 0.1]);
  const qNear = new Float32Array([0.45, 0.28, 0.17, 0.1]);
  const qFar = new Float32Array([0.05, 0.1, 0.25, 0.6]);

  const id = computeKLAndJSDivergence(p, qSame);
  assert.ok(id.klForward < 1e-6, `Expected KL(P||P)=0, got ${id.klForward}`);
  assert.ok(id.klReverse < 1e-6, `Expected KL(Q||P)=0, got ${id.klReverse}`);
  assert.ok(id.jsDivergence < 1e-6, `Expected JS(P,P)=0, got ${id.jsDivergence}`);

  const near = computeKLAndJSDivergence(p, qNear);
  const far = computeKLAndJSDivergence(p, qFar);
  assert.ok(near.klForward > 0 && near.jsDivergence > 0);
  assert.ok(
    far.klForward > near.klForward * 5,
    `Expected far KL (${far.klForward}) >> near KL (${near.klForward})`,
  );
  assert.ok(far.jsDivergence > near.jsDivergence);
  assert.ok(far.jsDivergence <= Math.LN2 + 1e-5);
});

test('evaluateLayerExpertsKL detects zero drift on untouched self-base and flags ablated/scaled degrading experts', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(model);
  assert.ok(moeArch, 'Qwen4-35B-A3B should parse as MoE');

  // 1) Untouched vs self_base: every expert must have KL ~ 0 and 0 degrading
  const cleanReport = await evaluateLayerExpertsKL({
    activeModel: model,
    moeArch,
    layerIndex: 0,
    baselineModel: null,
    allowSyntheticFallback: true,
  });

  assert.equal(cleanReport.expertCount, 128);
  assert.equal(cleanReport.baselineMode, 'self_base');
  assert.equal(cleanReport.degradingCount, 0);
  assert.ok(cleanReport.maxKL < 1e-5, `Untouched maxKL should be ~0, got ${cleanReport.maxKL}`);
  assert.equal(cleanReport.experts[0].rank, 1);
  assert.equal(cleanReport.experts[127].rank, 128);

  // 2) Ablate expert E5 (zero out) and aggressively scale expert E9 (3.2x)
  const layer0 = moeArch.layers[0];
  const expertSliceOverlays = new Map<string, Uint8Array>();
  const modifiedExperts = new Map<string, MoEExpertStatus>();

  for (const proj of ['gate', 'up', 'down'] as const) {
    const ablateSlice = await readExpertProjectionBytes(layer0, proj, 5);
    assert.ok(ablateSlice);
    const ablated = transformExpertBinarySlice(
      ablateSlice.rawBytes,
      ablateSlice.tensor.dtype,
      ablateSlice.sliceShape,
      { kind: 'ablate' },
    );
    const res5 = resolveMoEProjectionTensor(layer0, proj, 5);
    assert.ok(res5);
    expertSliceOverlays.set(makeExpertSliceKey(res5.tensor.name, 5), ablated.nextBytes);

    const scaleSlice = await readExpertProjectionBytes(layer0, proj, 9);
    assert.ok(scaleSlice);
    const scaled = transformExpertBinarySlice(
      scaleSlice.rawBytes,
      scaleSlice.tensor.dtype,
      scaleSlice.sliceShape,
      { kind: 'scale', factor: 3.2 },
    );
    const res9 = resolveMoEProjectionTensor(layer0, proj, 9);
    assert.ok(res9);
    expertSliceOverlays.set(makeExpertSliceKey(res9.tensor.name, 9), scaled.nextBytes);
  }
  modifiedExperts.set(makeExpertIdKey(0, 5), 'ablated');
  modifiedExperts.set(makeExpertIdKey(0, 9), 'edited');

  const patchedReport = await evaluateLayerExpertsKL({
    activeModel: model,
    moeArch,
    layerIndex: 0,
    baselineModel: null,
    modifiedExperts,
    expertSliceOverlays,
    allowSyntheticFallback: true,
  });

  const m5 = patchedReport.expertByIndex.get(5);
  const m9 = patchedReport.expertByIndex.get(9);
  const m0 = patchedReport.expertByIndex.get(0);
  assert.ok(m5 && m9 && m0);

  assert.equal(m5.isDegrading, true, 'Ablated expert E5 must be flagged degrading');
  assert.equal(m5.grade, 'degrading');
  assert.ok(m5.rmsRatio < 0.05, `Expected E5 rmsRatio ~ 0, got ${m5.rmsRatio}`);
  assert.ok(m5.klDivergence > 0.05, `Expected E5 klDivergence > 0.05, got ${m5.klDivergence}`);

  assert.equal(m9.isDegrading, true, '3.2x scaled expert E9 must be flagged degrading due to energy spike / KL drift');
  assert.ok(m9.rmsRatio > 2.35, `Expected E9 rmsRatio > 2.35, got ${m9.rmsRatio}`);

  assert.equal(m0.isDegrading, false);
  assert.ok(m0.klDivergence < 1e-5);
  assert.ok(m5.rank > m0.rank, 'Degrading expert E5 must rank worse than untouched expert E0');
  assert.ok(patchedReport.degradingCount >= 2);
});

test('evaluateLayerExpertsKL ranks experts against cross-model Coder MoE and Dense Inkling 26B baselines', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const coder = await loadDemoModel('qwen4_35b_a3b_coder_nvfp4');
  const inkling = await loadDemoModel('inkling_26b_nvfp4');
  const moeArch = extractMoEArchitecture(qwen);
  assert.ok(moeArch);

  const coderEval = await evaluateLayerExpertsKL({
    activeModel: qwen,
    moeArch,
    layerIndex: 2,
    baselineModel: coder,
    baselineLabel: 'Qwen4-35B-A3B-Coder · NVFP4',
    allowSyntheticFallback: true,
  });
  assert.equal(coderEval.baselineMode, 'same_arch_moe');
  assert.equal(coderEval.expertCount, 128);
  assert.ok(coderEval.meanKL > 0, 'Different checkpoint baseline should yield positive mean KL');
  assert.ok(
    coderEval.maxKL > coderEval.minKL * 1.5,
    `Expected realistic KL spread across experts (min=${coderEval.minKL}, max=${coderEval.maxKL})`,
  );
  assert.ok(coderEval.degradingCount > 0, 'Expected degrading experts to be flagged against diverged Coder baseline');
  assert.ok(
    coderEval.experts[127].klDivergence > coderEval.experts[0].klDivergence,
    'Experts should be ranked monotonically from lowest KL to highest KL',
  );

  const inklingEval = await evaluateLayerExpertsKL({
    activeModel: qwen,
    moeArch,
    layerIndex: 2,
    baselineModel: inkling,
    baselineLabel: 'Inkling-2-Mini 26B · NVFP4',
    allowSyntheticFallback: true,
  });
  assert.equal(inklingEval.baselineMode, 'cross_arch_dense');
  assert.equal(inklingEval.expertCount, 128);
  assert.ok(Number.isFinite(inklingEval.meanKL) && inklingEval.meanKL > 0);
  assert.equal(inklingEval.experts[0].baseHist.length, 10);
});

test('evaluateModelStructuralCompatibility calculates accurate Architecture Score for same-arch, Inkling cross-arch, and shallow models', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const coder = await loadDemoModel('qwen4_35b_a3b_coder_nvfp4');
  const inklingNvfp4 = await loadDemoModel('inkling_26b_nvfp4');
  const micro = await loadDemoModel('microllama_gguf');

  // 1) Twin MoE checkpoints: Qwen4-35B-A3B vs Qwen4-35B-A3B-Coder -> Direct Swap (~100)
  const twinReport = evaluateModelStructuralCompatibility(qwen, coder);
  assert.ok(
    twinReport.overallScore >= 92,
    `Expected twin MoE architecture score >= 92, got ${twinReport.overallScore}`,
  );
  assert.equal(twinReport.verdict, 'direct_swap');
  assert.equal(twinReport.directSwapLayers, 48);
  assert.equal(twinReport.incompatibleLayers, 0);

  // 2) Cross-Architecture: Qwen4-35B-A3B (MoE 128E h=2048) vs Inkling-2-Mini 26B (Dense h=5120) -> Subspace Bridge (45..70)
  const crossReport = evaluateModelStructuralCompatibility(qwen, inklingNvfp4);
  assert.ok(
    crossReport.overallScore >= 45 && crossReport.overallScore <= 72,
    `Expected Qwen vs Inkling score in [45, 72], got ${crossReport.overallScore}`,
  );
  assert.equal(crossReport.verdict, 'subspace_bridge');
  assert.equal(crossReport.activeModel.hiddenDim, 2048);
  assert.equal(crossReport.compareModel.hiddenDim, 5120);
  assert.equal(crossReport.subspaceBridgeLayers, 48);
  const ffnComp = crossReport.layers[0].components.find((c) => c.component === 'FFN / Experts');
  const attnComp = crossReport.layers[0].components.find((c) => c.component === 'Attention QKV');
  assert.equal(ffnComp?.verdict, 'subspace_bridge');
  assert.equal(attnComp?.verdict, 'incompatible');

  // 3) Depth-alignment check: pairing blk.0 with blk.47 must score strictly lower than blk.0 with blk.0
  const qwenSummary = extractModelStructuralSummary(qwen);
  const coderSummary = extractModelStructuralSummary(coder);
  const alignedPair = evaluateLayerPairCompatibility(
    qwenSummary.layers[0],
    coderSummary.layers[0],
    qwenSummary.layerCount,
    coderSummary.layerCount,
  );
  const misalignedPair = evaluateLayerPairCompatibility(
    qwenSummary.layers[0],
    coderSummary.layers[47],
    qwenSummary.layerCount,
    coderSummary.layerCount,
  );
  assert.ok(
    alignedPair.architectureScore > misalignedPair.architectureScore,
    `Aligned (${alignedPair.architectureScore}) must exceed misaligned (${misalignedPair.architectureScore})`,
  );
  assert.equal(misalignedPair.breakdown.depthAlignScore, 0);
  assert.equal(misalignedPair.verdict, 'incompatible');

  // 4) Drastically smaller 4L model: MicroLlama-4L vs Qwen4-35B-A3B -> incompatible
  const microReport = evaluateModelStructuralCompatibility(qwen, micro);
  assert.ok(
    microReport.overallScore < 45,
    `Expected Qwen 48L vs MicroLlama 4L score < 45, got ${microReport.overallScore}`,
  );
  assert.equal(microReport.verdict, 'incompatible');
});

test('evaluateCrossLayerKLTrend graphs all 48 layers and pinpoints swapped/ablated degradation block', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const coder = await loadDemoModel('qwen4_35b_a3b_coder_nvfp4');
  const moeArch = extractMoEArchitecture(qwen);
  assert.ok(moeArch);

  // 1) Cross-model trend against Coder across all 48 layers
  const coderTrend = await evaluateCrossLayerKLTrend({
    activeModel: qwen,
    moeArch,
    baselineModel: coder,
    baselineLabel: 'Qwen4-35B-A3B-Coder · NVFP4',
    samplePerLayer: 6,
    allowSyntheticFallback: true,
  });
  assert.equal(coderTrend.layerCount, 48);
  assert.equal(coderTrend.points.length, 48);
  assert.equal(coderTrend.depthZones.length, 3);
  assert.ok(coderTrend.overallMeanKL > 0);
  assert.ok(coderTrend.hotspotLayers.length >= 1, 'Expected at least one hotspot block across 48L');

  // 2) Self-base trend after ablating an expert specifically in blk.14 -> blk.14 must spike as peak hotspot!
  const layer14 = moeArch.layers[14];
  const expertSliceOverlays = new Map<string, Uint8Array>();
  const modifiedExperts = new Map<string, MoEExpertStatus>();
  for (const proj of ['gate', 'up', 'down'] as const) {
    const sl = await readExpertProjectionBytes(layer14, proj, 3);
    assert.ok(sl);
    const ablated = transformExpertBinarySlice(
      sl.rawBytes,
      sl.tensor.dtype,
      sl.sliceShape,
      { kind: 'ablate' },
    );
    const res = resolveMoEProjectionTensor(layer14, proj, 3);
    assert.ok(res);
    expertSliceOverlays.set(makeExpertSliceKey(res.tensor.name, 3), ablated.nextBytes);
  }
  modifiedExperts.set(makeExpertIdKey(14, 3), 'cross_arch_mixed');

  const selfTrend = await evaluateCrossLayerKLTrend({
    activeModel: qwen,
    moeArch,
    baselineModel: null,
    samplePerLayer: 6,
    modifiedExperts,
    expertSliceOverlays,
    allowSyntheticFallback: true,
  });
  assert.equal(selfTrend.peakDegradationLayer, 14, 'Patched blk.14 must be pinpointed as peak degradation layer');
  assert.equal(selfTrend.points[14].swappedCount, 1);
  assert.equal(selfTrend.points[14].isHotspot, true);
  assert.ok(selfTrend.points[14].meanKL > selfTrend.points[0].meanKL);
  assert.deepEqual(selfTrend.swappedLayerIndices, [14]);
});

test('generateSwapConfidenceReport flags latent space mismatches between Qwen and Inkling before swapping', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const coder = await loadDemoModel('qwen4_35b_a3b_coder_nvfp4');
  const inkling = await loadDemoModel('inkling_26b_nvfp4');
  const micro = await loadDemoModel('microllama_gguf');

  // 1) Twin MoE: Qwen4-35B-A3B vs Qwen4-35B-A3B-Coder -> High confidence, 0 critical flags
  const twinConf = await generateSwapConfidenceReport({
    activeModel: qwen,
    compareModel: coder,
    targetLayerIndex: 4,
    compareLayerIndex: 4,
  });
  assert.ok(
    twinConf.swapConfidenceScore >= 70,
    `Expected twin MoE Swap Confidence >= 70, got ${twinConf.swapConfidenceScore}`,
  );
  assert.equal(twinConf.criticalFlagCount, 0);
  assert.equal(twinConf.latentMetrics.residualSubspaceRetentionPct, 100);
  assert.ok(twinConf.anchorLayers.length >= 4);

  // 2) Cross-Architecture: Qwen4-35B-A3B vs Inkling-2-Mini 26B -> flags latent space mismatches cleanly
  const crossConf = await generateSwapConfidenceReport({
    activeModel: qwen,
    compareModel: inkling,
    targetLayerIndex: 4,
    compareLayerIndex: 4,
  });
  assert.ok(
    crossConf.swapConfidenceScore < twinConf.swapConfidenceScore,
    `Cross-arch confidence (${crossConf.swapConfidenceScore}) must be strictly below twin (${twinConf.swapConfidenceScore})`,
  );
  assert.ok(crossConf.criticalFlagCount >= 1, 'Expected critical latent mismatch flag for Qwen vs Inkling');
  assert.equal(crossConf.latentMetrics.residualSubspaceRetentionPct, 40);
  const flagIds = new Set(crossConf.mismatchFlags.map((f) => f.id));
  assert.ok(flagIds.has('residual_basis_mismatch'), 'Must flag residual width 5120d -> 2048d mismatch');
  assert.ok(flagIds.has('dense_moe_manifold_shift'), 'Must flag Dense vs Sparse MoE routing manifold shift');
  assert.ok(flagIds.has('qknorm_manifold_asymmetry'), 'Must flag QK-Norm & attention manifold asymmetry');

  // 3) Severe mismatch: Qwen 48L vs MicroLlama 4L -> Low confidence HOLD
  const microConf = await generateSwapConfidenceReport({
    activeModel: qwen,
    compareModel: micro,
    targetLayerIndex: 0,
    compareLayerIndex: 0,
  });
  assert.ok(
    microConf.swapConfidenceScore <= 35,
    `Expected Qwen vs MicroLlama confidence <= 35, got ${microConf.swapConfidenceScore}`,
  );
  assert.equal(microConf.confidenceLevel, 'low');
});

