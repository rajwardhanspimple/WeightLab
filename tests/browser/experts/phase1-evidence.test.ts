import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { evaluateLayerExpertsKL } from '../../../src/engines/experts/expertEvaluator';
import {
  analyzeMoEExpertHealth,
  extractMoEArchitecture,
  makeExpertSliceKey,
  readExpertProjectionBytes,
  transformExpertBinarySlice,
} from '../../../src/engines/moe/moeEngine';
import { computeLayerRouterHealth, inspectExpertDeepHealth } from '../../../src/engines/moe/moeHealthEngine';
import { EvidenceLabel, evidenceLabelDescription } from '../../../src/core/types';

const EVIDENCE_LABELS: EvidenceLabel[] = ['exact', 'approximate', 'synthetic', 'calibration-required'];
const EVIDENCE_SET = new Set<string>(EVIDENCE_LABELS);

// Shared demo fixture (mirrors moeHealthEngine.test.ts / expertEvaluator.test.ts qwen fixtures).
let fixturePromise: ReturnType<typeof loadFixture> | undefined;
function loadFixture() {
  return (async () => {
    const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
    const arch = extractMoEArchitecture(model)!;
    const report = analyzeMoEExpertHealth(arch);
    return { model, arch, report };
  })();
}
function getFixture() {
  fixturePromise ??= loadFixture();
  return fixturePromise;
}

test('phase1 (a): evidenceLabelDescription gives distinct non-empty glosses for all four labels', () => {
  const descriptions = EVIDENCE_LABELS.map((label) => evidenceLabelDescription(label));
  for (const [i, description] of descriptions.entries()) {
    assert.ok(description.trim().length > 0, `description for ${EVIDENCE_LABELS[i]} must be non-empty`);
  }
  assert.equal(new Set(descriptions).size, 4, `descriptions must be distinct, got ${JSON.stringify(descriptions)}`);
});

test('phase1 (b): inspectExpertDeepHealth tags scan and every finding; dead-neuron probe finding is synthetic', async () => {
  const { arch } = await getFixture();

  const scan = await inspectExpertDeepHealth({ arch, layerIndex: 2, expertIndex: 0 });
  assert.ok(scan, 'healthy expert scan must succeed');
  assert.ok(scan.evidence, 'scan.evidence must be set');
  assert.ok(EVIDENCE_SET.has(scan.evidence), `scan.evidence must be in the 4-set, got ${scan.evidence}`);
  assert.equal(scan.evidence, 'exact', 'dist stats/spectral are computed from decoded checkpoint bytes');
  assert.ok(scan.evidenceNote && scan.evidenceNote.trim().length > 0, 'scan.evidenceNote must be set');
  assert.ok(scan.findings.length >= 2);
  for (const finding of scan.findings) {
    assert.ok(
      EVIDENCE_SET.has(finding.evidence),
      `finding "${finding.label}" evidence must be in the 4-set, got ${finding.evidence}`,
    );
  }
  for (const finding of scan.findings.filter((f) => f.label.includes('Dead Channels'))) {
    assert.equal(finding.evidence, 'synthetic', `dead-neuron finding "${finding.label}" must be synthetic`);
  }

  // Ablated expert (mirrors moeHealthEngine.test.ts fixture 2) deterministically triggers the
  // SwiGLU dead-neuron probe finding (swigluDeadNeuronPct=100), so the synthetic check is exercised.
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
  assert.ok(deadScan, 'ablated expert scan must succeed');
  assert.ok(EVIDENCE_SET.has(deadScan.evidence), `deadScan.evidence must be in the 4-set, got ${deadScan.evidence}`);
  for (const finding of deadScan.findings) {
    assert.ok(
      EVIDENCE_SET.has(finding.evidence),
      `finding "${finding.label}" evidence must be in the 4-set, got ${finding.evidence}`,
    );
  }
  const deadNeuronFindings = deadScan.findings.filter((f) => f.label.includes('Dead Channels'));
  assert.ok(deadNeuronFindings.length >= 1, 'ablated scan must produce a SwiGLU Dead Channels finding');
  for (const finding of deadNeuronFindings) {
    assert.equal(finding.evidence, 'synthetic', 'dead-neuron (sine probe) finding must be synthetic');
  }
  const zeroFinding = deadScan.findings.find((f) => f.label === 'Zero / Dead Expert Subspace');
  assert.ok(zeroFinding, 'ablated scan must produce the Zero / Dead Expert Subspace finding');
  assert.equal(zeroFinding.evidence, 'exact', 'dead_zero spectral finding is computed from decoded bytes');
});

test('phase1 (c): computeLayerRouterHealth without a sidecar is not exact; with a sidecar it is exact', async () => {
  const { arch, report } = await getFixture();

  const noSidecar = computeLayerRouterHealth(arch.layers[0], report);
  assert.ok(EVIDENCE_SET.has(noSidecar.evidence), `evidence must be in the 4-set, got ${noSidecar.evidence}`);
  assert.notEqual(noSidecar.evidence, 'exact', 'demo arch without a measured routing sidecar must not claim exact routing');
  assert.ok(
    noSidecar.evidenceNote && noSidecar.evidenceNote.trim().length > 0,
    'no-sidecar router health must carry an evidenceNote',
  );

  const sidecarLayer = { ...arch.layers[0], isMeasured: true, hasMeasuredRoutingSidecar: true, routerScores: new Float32Array(arch.expertsPerLayer).fill(1) };
  const measured = computeLayerRouterHealth(sidecarLayer, report);
  assert.equal(measured.evidence, 'exact', 'measured routing sidecar counts are exact');
  assert.ok(measured.evidenceNote && measured.evidenceNote.trim().length > 0);
});

test('phase1 (d): evaluateLayerExpertsKL methodologyNote declares synthetic evidence class', async () => {
  const { model, arch } = await getFixture();

  const report = await evaluateLayerExpertsKL({
    activeModel: model,
    moeArch: arch,
    layerIndex: 0,
    baselineModel: null,
    allowSyntheticFallback: true,
  });

  assert.ok(
    report.probeConfig.methodologyNote.includes('Evidence class: synthetic'),
    `methodologyNote must contain 'Evidence class: synthetic', got: ${report.probeConfig.methodologyNote}`,
  );
});
