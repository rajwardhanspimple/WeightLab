import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  computeComparativeExpertProfile,
  findBestMatchingDonorSlot,
} from '../../../src/engines/experts/expertProfile';
import {
  extractMoEArchitecture,
  makeExpertSliceKey,
  readExpertProjectionBytes,
  transformExpertBinarySlice,
} from '../../../src/engines/moe/moeEngine';

test('computeComparativeExpertProfile overlays Qwen4-35B-A3B vs Inkling-2-Mini 26B and detects latent gaps & threshold drift', async () => {
  const [qwen, inkling] = await Promise.all([
    loadDemoModel('qwen4_35b_a3b_nvfp4'),
    loadDemoModel('inkling_26b_nvfp4'),
  ]);
  const moeArch = extractMoEArchitecture(qwen);
  assert.ok(moeArch, 'Qwen4-35B-A3B must extract MoE architecture');

  const report = await computeComparativeExpertProfile({
    activeModel: qwen,
    moeArch,
    activeLayerIndex: 16,
    activeExpertIndex: 3,
    donorModel: inkling,
    donorLayerIndex: 16,
    donorSlotIndex: 0,
  });

  assert.ok(report, 'Comparative profile report must be produced');
  assert.equal(report.activeLayerIndex, 16);
  assert.equal(report.activeExpertIndex, 3);
  assert.equal(report.donorLayerIndex, 16);
  assert.equal(report.donorIsDenseCluster, true);
  assert.equal(report.donorSlotCount, 32);
  assert.equal(report.probes.length, 48);
  assert.equal(report.thresholdCurve.length, 24);
  assert.equal(report.channels.length, 64);

  // Every probe value must be finite and non-negative
  for (const p of report.probes) {
    assert.ok(Number.isFinite(p.activeSwiGLU) && p.activeSwiGLU >= 0);
    assert.ok(Number.isFinite(p.donorSwiGLU) && p.donorSwiGLU >= 0);
    assert.ok(Number.isFinite(p.activeGate) && p.activeGate >= 0);
    assert.ok(Number.isFinite(p.donorGate) && p.donorGate >= 0);
  }

  // Real decoded SwiGLU threshold & RMS ratio diagnostics (no synthetic archGain multiplier)
  assert.ok(report.thresholdDiagnostic.activeThresholdTau > 0);
  assert.ok(report.thresholdDiagnostic.donorThresholdTau > 0);
  assert.ok(Number.isFinite(report.thresholdDiagnostic.thresholdRatio) && report.thresholdDiagnostic.thresholdRatio > 0);
  assert.ok(report.recommendedRatios.rmsEnergyMatch === true);
  assert.ok(Number.isFinite(report.recommendedRatios.down) && report.recommendedRatios.down > 0);
});

test('computeComparativeExpertProfile reports exact alignment on identical self-expert comparison', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(qwen)!;

  const selfReport = await computeComparativeExpertProfile({
    activeModel: qwen,
    moeArch,
    activeLayerIndex: 10,
    activeExpertIndex: 5,
    donorModel: qwen,
    donorLayerIndex: 10,
    donorSlotIndex: 5,
  });

  assert.ok(selfReport);
  assert.ok(selfReport.profileCosine >= 0.9999, `Expected self cosine ~1, got ${selfReport.profileCosine}`);
  assert.equal(selfReport.latentGapCount, 0);
  assert.equal(selfReport.latentGapPercent, 0);
  assert.equal(selfReport.gapRegions.length, 0);
  assert.equal(selfReport.thresholdDiagnostic.status, 'aligned');
  assert.ok(selfReport.thresholdDiagnostic.thresholdDelta < 1e-6);
  assert.equal(selfReport.overallVerdict, 'aligned');
});

test('computeComparativeExpertProfile reflects live edited expert overlays and flags threshold/energy divergence', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(qwen)!;
  const layer = moeArch.layers[12];
  const expertIdx = 4;

  // Scale active expert gate & up by 0.25x (severe attenuation) and compare against untouched self
  const gateSlice = (await readExpertProjectionBytes(layer, 'gate', expertIdx))!;
  const upSlice = (await readExpertProjectionBytes(layer, 'up', expertIdx))!;
  const scaledGate = transformExpertBinarySlice(gateSlice.rawBytes, gateSlice.tensor.dtype, gateSlice.sliceShape, {
    kind: 'scale',
    factor: 0.25,
  });
  const scaledUp = transformExpertBinarySlice(upSlice.rawBytes, upSlice.tensor.dtype, upSlice.sliceShape, {
    kind: 'scale',
    factor: 0.25,
  });

  const overlays = new Map<string, Uint8Array>();
  overlays.set(makeExpertSliceKey(gateSlice.tensor.name, expertIdx), scaledGate.nextBytes);
  overlays.set(makeExpertSliceKey(upSlice.tensor.name, expertIdx), scaledUp.nextBytes);

  const report = await computeComparativeExpertProfile({
    activeModel: qwen,
    moeArch,
    activeLayerIndex: layer.layerIndex,
    activeExpertIndex: expertIdx,
    donorModel: qwen,
    donorLayerIndex: layer.layerIndex,
    donorSlotIndex: expertIdx,
    expertSliceOverlays: overlays,
  });

  assert.ok(report);
  assert.ok(report.latentGapPercent >= 25, `Expected high latent gap %, got ${report.latentGapPercent}`);
  assert.ok(report.gapRegions.length > 0, 'Must produce at least one contiguous latent gap region');
  assert.equal(report.thresholdDiagnostic.status, 'severe_mismatch');
  assert.ok(report.thresholdDiagnostic.peakEnergyRatio > 3.0);
  assert.equal(report.overallVerdict, 'critical_divergence');
});

test('findBestMatchingDonorSlot locates valid Inkling cluster deterministically', async () => {
  const [qwen, inkling] = await Promise.all([
    loadDemoModel('qwen4_35b_a3b_nvfp4'),
    loadDemoModel('inkling_26b_nvfp4'),
  ]);
  const moeArch = extractMoEArchitecture(qwen)!;

  const match = await findBestMatchingDonorSlot({
    activeModel: qwen,
    moeArch,
    activeLayerIndex: 20,
    activeExpertIndex: 7,
    donorModel: inkling,
    donorLayerIndex: 20,
  });

  assert.ok(match);
  assert.ok(match.bestSlotIndex >= 0 && match.bestSlotIndex < 32);
  assert.ok(Number.isFinite(match.profileCosine));
  assert.ok(match.latentGapPercent >= 0 && match.latentGapPercent <= 100);
});
