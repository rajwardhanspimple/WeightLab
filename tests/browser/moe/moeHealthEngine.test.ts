import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  analyzeMoEExpertHealth,
  extractMoEArchitecture,
  makeExpertSliceKey,
  readExpertProjectionBytes,
  transformExpertBinarySlice,
} from '../../../src/engines/moe/moeEngine';
import {
  analyzeSuperWeightAndQuantRisk,
  buildHealthAuditJsonReport,
  buildModelHealthOverview,
  computeGiniCoefficient,
  computeLayerRouterHealth,
  computeSpectralMetricsFromMatrix,
  decodePackedFp4E2M1Bytes,
  filterHealthMetrics,
  inspectExpertDeepHealth,
  MOE_HEALTH_RESEARCH_PAPERS,
  normalizeRouterDistribution,
  scanLayerExpertsDeepHealth,
} from '../../../src/engines/moe/moeHealthEngine';

test('normalizeRouterDistribution & computeGiniCoefficient distinguish uniform over-dispersed vs collapsed routing', () => {
  const uniform = new Float32Array(32).fill(0.5);
  const pUniform = normalizeRouterDistribution(uniform);
  assert.ok(Math.abs(pUniform.reduce((a, b) => a + b, 0) - 1) < 1e-6);
  const giniUniform = computeGiniCoefficient(pUniform);
  assert.ok(giniUniform < 1e-6, `Uniform distribution Gini should be 0, got ${giniUniform}`);

  const collapsed = new Float32Array(32).fill(0.001);
  collapsed[0] = 0.9;
  collapsed[1] = 0.8;
  const pCollapsed = normalizeRouterDistribution(collapsed);
  const giniCollapsed = computeGiniCoefficient(pCollapsed);
  assert.ok(giniCollapsed > 0.8, `Collapsed routing Gini should be > 0.8, got ${giniCollapsed}`);
});

test('computeSpectralMetricsFromMatrix detects healthy full-rank vs rank-1 collapsed vs zero matrices and spike ratios', () => {
  // 1) Full-rank structured matrix
  const rows = 16;
  const cols = 64;
  const full = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      // Orthogonal-like multi-frequency basis with realistic singular decay
      const decay = 1 / Math.pow(r + 1, 0.45);
      full[r * cols + c] = decay * Math.cos(((r + 1) * (c + 0.5) * Math.PI) / cols);
    }
  }
  const fullRes = computeSpectralMetricsFromMatrix(full, rows, cols);
  assert.ok(fullRes.effectiveRankRatio > 0.55, `Expected high effective rank, got ${fullRes.effectiveRankRatio}`);
  assert.ok(Number.isFinite(fullRes.alpha) && fullRes.alpha >= 1 && fullRes.alpha <= 10);
  assert.ok(Number.isFinite(fullRes.spectralSpikeRatio) && fullRes.spectralSpikeRatio < 3.0);
  assert.ok(Number.isFinite(fullRes.conditionNumberProxy) && fullRes.conditionNumberProxy >= 1);
  assert.equal(fullRes.singularValuesNorm.length, 12);
  assert.ok(Math.abs(fullRes.singularValuesNorm[0] - 1) < 1e-6);

  // 2) Rank-1 collapsed matrix: every row is a scalar multiple of row 0
  const rank1 = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      rank1[r * cols + c] = (r + 1) * Math.sin(c * 0.25 + 0.1);
    }
  }
  const rank1Res = computeSpectralMetricsFromMatrix(rank1, rows, cols);
  assert.equal(rank1Res.spectralZone, 'rank_collapsed');
  assert.ok(rank1Res.effectiveRankRatio < 0.2, `Rank-1 matrix effective rank must be < 0.2, got ${rank1Res.effectiveRankRatio}`);
  assert.ok(rank1Res.spectralSpikeRatio > 10, `Rank-1 spike ratio must be > 10, got ${rank1Res.spectralSpikeRatio}`);

  // 3) Zero matrix -> dead_zero
  const zeros = new Float32Array(rows * cols);
  const zeroRes = computeSpectralMetricsFromMatrix(zeros, rows, cols);
  assert.equal(zeroRes.spectralZone, 'dead_zero');
  assert.equal(zeroRes.effectiveRankRatio, 0);
  assert.equal(zeroRes.spectralSpikeRatio, 0);
});

test('analyzeSuperWeightAndQuantRisk flags down_proj Super-Expert outliers vs nominal NVFP4-safe experts', () => {
  const nominalProj = {
    rms: 0.04,
    std: 0.04,
    maxAbs: 0.12,
    medianAbs: 0.028,
    crestFactor: 3.0,
    excessKurtosis: 0.2,
    outlier4SigmaPct: 0.05,
    outlier6SigmaPct: 0,
    nonFiniteCount: 0,
  };
  const safeRes = analyzeSuperWeightAndQuantRisk({
    gateStats: nominalProj,
    upStats: nominalProj,
    downStats: nominalProj,
    excessKurtosis: 0.2,
    outlier4SigmaPct: 0.05,
  });
  assert.equal(safeRes.isSuperExpertCandidate, false);
  assert.equal(safeRes.quantRiskTier, 'low');
  assert.ok(safeRes.quantRiskScore < 38);

  const superDownProj = {
    rms: 0.06,
    std: 0.06,
    maxAbs: 0.44,
    medianAbs: 0.025,
    crestFactor: 7.33,
    excessKurtosis: 14.5,
    outlier4SigmaPct: 1.9,
    outlier6SigmaPct: 0.35,
    nonFiniteCount: 0,
  };
  const superRes = analyzeSuperWeightAndQuantRisk({
    gateStats: nominalProj,
    upStats: nominalProj,
    downStats: superDownProj,
    excessKurtosis: 8.4,
    outlier4SigmaPct: 1.4,
  });
  assert.equal(superRes.isSuperExpertCandidate, true);
  assert.equal(superRes.quantRiskTier, 'high');
  assert.ok(superRes.downProjDominanceRatio > 2.0);
  assert.ok(superRes.quantPrecisionAdvice.includes('down_proj'));
});

test('decodePackedFp4E2M1Bytes unpacks unscaled E2M1 nibbles by default and applies real ModelOpt F8_E4M3 sidecar scales when present', () => {
  // Without sidecar scales: raw E2M1 nibbles (no fabricated 0.05 magic constant!)
  // Byte 0xF7: lo nibble = 0x7 (+6.0), hi nibble = 0xF (-6.0)
  // Byte 0xA2: lo nibble = 0x2 (+1.0), hi nibble = 0xA (-1.0)
  const unscaled = decodePackedFp4E2M1Bytes(new Uint8Array([0xf7, 0xa2]), 8);
  assert.equal(unscaled.length, 4);
  assert.ok(Math.abs(unscaled[0] - 6.0) < 1e-6);
  assert.ok(Math.abs(unscaled[1] - -6.0) < 1e-6);
  assert.ok(Math.abs(unscaled[2] - 1.0) < 1e-6);
  assert.ok(Math.abs(unscaled[3] - -1.0) < 1e-6);

  // With real ModelOpt sidecar scale F8_E4M3 0x30 (= 0.5) and scale2 = 0.25 -> effective scale 0.125
  const scaled = decodePackedFp4E2M1Bytes(new Uint8Array([0xf7, 0xa2]), 8, new Uint8Array([0x30]), 0.25);
  assert.equal(scaled.length, 4);
  assert.ok(Math.abs(scaled[0] - 0.75) < 1e-6);
  assert.ok(Math.abs(scaled[1] - -0.75) < 1e-6);
  assert.ok(Math.abs(scaled[2] - 0.125) < 1e-6);
  assert.ok(Math.abs(scaled[3] - -0.125) < 1e-6);
});

test('buildModelHealthOverview returns null Entropy/Gini/N_eff on static priors and detects over-dispersed vs collapsed regimes when hasMeasuredRoutingSidecar is true', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(qwen)!;
  const report = analyzeMoEExpertHealth(arch);

  // Static priors only (no measured routing sidecar) -> Entropy H, Gini, N_eff, and regime must be null / 'n-a'
  const overview = buildModelHealthOverview(arch, report);
  assert.equal(overview.layerSummaries.length, 48);
  assert.equal(overview.avgNormalizedEntropy, null);
  assert.equal(overview.avgGiniImbalance, null);
  assert.ok(overview.layerSummaries.every((s) => s.regime === 'n-a' && s.normalizedEntropy === null));

  // With measured routing sidecar enabled -> Entropy/Gini/N_eff and regime classification work as expected
  const sidecarArch = {
    ...arch,
    layers: arch.layers.map((l) => ({
      ...l, hasMeasuredRoutingSidecar: true, isMeasured: true,
      routerScores: Float32Array.from({ length: l.expertCount }, (_, i) => i + 1),
    })),
  };
  const sidecarOverview = buildModelHealthOverview(sidecarArch, report);
  assert.ok(
    sidecarOverview.avgNormalizedEntropy !== null &&
      sidecarOverview.avgNormalizedEntropy > 0 &&
      sidecarOverview.avgNormalizedEntropy <= 1,
  );
  assert.ok(
    sidecarOverview.avgGiniImbalance !== null &&
      sidecarOverview.avgGiniImbalance >= 0 &&
      sidecarOverview.avgGiniImbalance <= 1,
  );
  assert.equal(
    sidecarOverview.collapsedLayerCount +
      sidecarOverview.overDispersedLayerCount +
      sidecarOverview.healthyLayerCount,
    48,
  );

  // Measured over-dispersed layer check -> MESA warning must fire
  const flatLayer = {
    ...arch.layers[0],
    hasMeasuredRoutingSidecar: true,
    routerScores: new Float32Array(arch.layers[0].expertCount).fill(0.5),
  };
  const flatHealth = computeLayerRouterHealth(flatLayer, report);
  assert.equal(flatHealth.regime, 'over_dispersed');
  assert.equal(flatHealth.mesaPruningWarning, true);

  // Measured collapsed layer check -> collapsed regime must fire
  const collapsedScores = new Float32Array(arch.layers[0].expertCount).fill(0.001);
  collapsedScores[0] = 0.99;
  collapsedScores[1] = 0.92;
  const collapsedLayer = {
    ...arch.layers[0],
    hasMeasuredRoutingSidecar: true,
    routerScores: collapsedScores,
  };
  const collapsedHealth = computeLayerRouterHealth(collapsedLayer, report);
  assert.equal(collapsedHealth.regime, 'collapsed');

  // Filter helpers
  const layer0Degrading = filterHealthMetrics(report, {
    scope: 'layer',
    layerIndex: 0,
    category: 'degrading',
  });
  assert.ok(layer0Degrading.every((m) => m.layerIndex === 0 && m.grade === 'degrading'));
  assert.equal(MOE_HEALTH_RESEARCH_PAPERS.length, 7);
});

test('inspectExpertDeepHealth and scanLayerExpertsDeepHealth decode real NVFP4 weights, flag ablated dead subspaces, and export v2 audit JSON', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(qwen)!;
  const report = analyzeMoEExpertHealth(arch);
  const overview = buildModelHealthOverview(arch, report);

  // 1) Healthy untouched expert deep spectral scan
  const scan = await inspectExpertDeepHealth({
    arch,
    layerIndex: 2,
    expertIndex: 0,
  });
  assert.ok(scan);
  assert.equal(scan.layerIndex, 2);
  assert.equal(scan.expertIndex, 0);
  assert.ok(scan.gateRms > 0 && scan.upRms > 0 && scan.downRms > 0);
  assert.ok(scan.effectiveRankRatio > 0.3);
  assert.ok(scan.weightWatcherAlpha >= 1 && scan.weightWatcherAlpha <= 10);
  assert.ok(Number.isFinite(scan.downProjCrestFactor) && scan.downProjCrestFactor > 0);
  assert.ok(Number.isFinite(scan.quantRiskScore) && scan.quantRiskScore >= 0 && scan.quantRiskScore <= 100);
  assert.equal(scan.nonFiniteCount, 0);
  assert.ok(scan.findings.length >= 2);

  // 2) Zero-ablated expert -> must immediately report dead_zero & revert_ablated
  const layer2 = arch.layers[2];
  const ablatedExpertIdx = layer2.topKIndices[0] ?? 0;
  const overlays = new Map<string, Uint8Array>();
  for (const proj of ['gate', 'up', 'down'] as const) {
    const sl = (await readExpertProjectionBytes(layer2, proj, ablatedExpertIdx))!;
    const ablated = transformExpertBinarySlice(sl.rawBytes, sl.tensor.dtype, sl.sliceShape, { kind: 'ablate' });
    overlays.set(makeExpertSliceKey(sl.tensor.name, ablatedExpertIdx), ablated.nextBytes);
  }
  const deadScan = await inspectExpertDeepHealth({
    arch,
    layerIndex: 2,
    expertIndex: ablatedExpertIdx,
    status: 'ablated',
    expertSliceOverlays: overlays,
  });
  assert.ok(deadScan);
  assert.equal(deadScan.spectralZone, 'dead_zero');
  assert.equal(deadScan.effectiveRankRatio, 0);
  assert.equal(deadScan.swigluDeadNeuronPct, 100);
  assert.equal(deadScan.recommendation, 'revert_ablated');

  // 3) Multi-expert Layer Weight Sweep detects the ablated Top-K expert and reports progress
  const progressEvents: [number, number][] = [];
  const layerSweep = await scanLayerExpertsDeepHealth({
    arch,
    healthReport: report,
    layerIndex: 2,
    maxExperts: 8,
    expertSliceOverlays: overlays,
    onProgress: (done, total) => progressEvents.push([done, total]),
  });
  assert.ok(layerSweep);
  assert.equal(layerSweep.layerIndex, 2);
  assert.equal(layerSweep.rows.length, 8);
  assert.ok(progressEvents.length >= 2);
  assert.deepEqual(progressEvents[progressEvents.length - 1], [8, 8]);
  assert.ok(
    layerSweep.rankCollapsedIndices.includes(ablatedExpertIdx),
    `Expected ablated expert E${ablatedExpertIdx} in rankCollapsedIndices`,
  );
  assert.ok(layerSweep.meanAlpha > 0 && layerSweep.meanEffectiveRankRatio > 0);

  // 4) Structured v2 JSON audit export parses cleanly & includes layerDeepBatchScan
  const jsonText = buildHealthAuditJsonReport({
    arch,
    healthReport: report,
    overview,
    activeScan: scan,
    layerDeepScan: layerSweep,
  });
  const parsed = JSON.parse(jsonText);
  assert.equal(parsed.schema, 'weightlab.moe-health-audit.v2');
  assert.equal(parsed.layerRouterDiagnostics.length, 48);
  assert.equal(parsed.activeExpertSpectralScan.layerIndex, 2);
  assert.equal(parsed.layerDeepBatchScan.scannedCount, 8);
});
