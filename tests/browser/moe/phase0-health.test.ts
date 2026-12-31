import assert from 'node:assert/strict';
import test from 'node:test';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { computeRealRouterMetricsFromSlice } from '../../../src/core/huggingface/hfProxyCore';
import {
  extractMoEArchitecture,
  makeExpertSliceKey,
  readExpertProjectionBytes,
} from '../../../src/engines/moe/moeEngine';
import { inspectExpertDeepHealth } from '../../../src/engines/moe/moeHealthEngine';

function f32Bytes(values: number[]): Uint8Array {
  return new Uint8Array(new Float32Array(values).buffer);
}

test('computeRealRouterMetricsFromSlice returns null for degenerate equal-RMS 2D routers ([E,H] and [H,E])', () => {
  // [E=4, H=8]: every row is [1,0,0,0,0,0,0,0] -> identical RMS sqrt(1/8) for all experts.
  const degenerateEH: number[] = [];
  for (let e = 0; e < 4; e++) degenerateEH.push(1, 0, 0, 0, 0, 0, 0, 0);
  assert.equal(
    computeRealRouterMetricsFromSlice(f32Bytes(degenerateEH), 'F32', [4, 8], 4),
    null,
    'All-equal row RMS (span <= 1e-12) must return null, not all-1.0 scores',
  );

  // Transposed [H=8, E=4]: alternating 1/0 rows give every expert column the
  // same count of 1s (4 of 8) -> identical column RMS sqrt(0.5) for all experts,
  // even though the matrix itself is not constant.
  const degenerateHE: number[] = [];
  for (let h = 0; h < 8; h++) {
    degenerateHE.push(...(h % 2 === 0 ? [1, 0, 1, 0] : [0, 1, 0, 1]));
  }
  assert.equal(
    computeRealRouterMetricsFromSlice(f32Bytes(degenerateHE), 'F32', [8, 4], 4),
    null,
    'All-equal column RMS (span <= 1e-12) must return null, not all-1.0 scores',
  );
});

test('computeRealRouterMetricsFromSlice non-degenerate 2D routers score in [0,1] with max ratio exactly 1.0', () => {
  // [E=4, H=8] rows with RMS 0.1, sqrt(1/8)~0.354, 0.2, sqrt(4/8)~0.707 (max = E3).
  const eh = f32Bytes([
    0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
    1, 0, 0, 0, 0, 0, 0, 0,
    0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2,
    2, 0, 0, 0, 0, 0, 0, 0,
  ]);
  const ehMetrics = computeRealRouterMetricsFromSlice(eh, 'F32', [4, 8], 4);
  assert.ok(ehMetrics, 'Non-degenerate [E,H] router must be non-null');
  assert.equal(ehMetrics.metricKind, 'hf_router_weight_l2');
  assert.equal(ehMetrics.routerScores.length, 4);
  for (const score of ehMetrics.routerScores) {
    assert.ok(score >= 0 && score <= 1, `router score ${score} must be in [0,1]`);
  }
  assert.equal(ehMetrics.routerScores[3], 1.0, 'Max-RMS row score must be exactly max/maxRaw = 1.0');
  assert.ok(Math.abs(ehMetrics.routerScores[0] - 0.1 * Math.SQRT2) < 1e-4);
  assert.ok(Math.abs(ehMetrics.routerScores[1] - 0.5) < 1e-4);
  assert.ok(Math.abs(ehMetrics.routerScores[2] - 0.2 * Math.SQRT2) < 1e-4);
  assert.ok(ehMetrics.routerScores[3] > ehMetrics.routerScores[1]);
  assert.ok(ehMetrics.routerScores[1] > ehMetrics.routerScores[2]);
  assert.ok(ehMetrics.routerScores[2] > ehMetrics.routerScores[0]);

  // Transposed [H=8, E=4]: constant-per-column values 0.1, 0.5, 0.3, 1.0
  // -> column RMS proportional to those values (max = E3).
  const he: number[] = [];
  for (let h = 0; h < 8; h++) he.push(0.1, 0.5, 0.3, 1.0);
  const heMetrics = computeRealRouterMetricsFromSlice(f32Bytes(he), 'F32', [8, 4], 4);
  assert.ok(heMetrics, 'Non-degenerate [H,E] router must be non-null');
  assert.equal(heMetrics.metricKind, 'hf_router_weight_l2');
  assert.equal(heMetrics.routerScores.length, 4);
  for (const score of heMetrics.routerScores) {
    assert.ok(score >= 0 && score <= 1, `router score ${score} must be in [0,1]`);
  }
  assert.equal(heMetrics.routerScores[3], 1.0, 'Max-RMS column score must be exactly max/maxRaw = 1.0');
  assert.ok(Math.abs(heMetrics.routerScores[0] - 0.1) < 1e-4);
  assert.ok(Math.abs(heMetrics.routerScores[1] - 0.5) < 1e-4);
  assert.ok(Math.abs(heMetrics.routerScores[2] - 0.3) < 1e-4);
});

test('inspectExpertDeepHealth HOPE: expert overlaid with exact sibling gate copy twins with that sibling (cos > 0.99)', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'Expected MoE architecture for Qwen4 demo model');
  const layer0 = arch.layers.find((l) => l.layerIndex === 0);
  assert.ok(layer0, 'Expected layer 0 in demo architecture');
  assert.ok(layer0.expertCount > 1, 'Layer 0 must have sibling experts to compare against');

  // Baseline: unmodified E1 must NOT already be a near-identical twin of E0.
  const baseline = await inspectExpertDeepHealth({
    arch,
    layerIndex: 0,
    expertIndex: 1,
    skipSiblingReads: false,
  });
  assert.ok(baseline, 'Baseline deep-health scan of E1 must be non-null');
  assert.ok(
    Math.abs(baseline.nearestTwinCosine) <= 0.99,
    `Distinct experts must not start as twins, got cos=${baseline.nearestTwinCosine}`,
  );

  // Twin: overlay E1's gate slice with an exact copy of E0's gate bytes.
  const sourceSlice = await readExpertProjectionBytes(layer0, 'gate', 0);
  const targetSlice = await readExpertProjectionBytes(layer0, 'gate', 1);
  assert.ok(sourceSlice && targetSlice, 'Expected gate slices for experts 0 and 1');
  assert.equal(targetSlice.tensor.name, sourceSlice.tensor.name, 'E0/E1 gate must share the packed tensor');
  assert.equal(targetSlice.rawBytes.byteLength, sourceSlice.rawBytes.byteLength);

  const overlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(targetSlice.tensor.name, 1), new Uint8Array(sourceSlice.rawBytes)],
  ]);

  const scan = await inspectExpertDeepHealth({
    arch,
    layerIndex: 0,
    expertIndex: 1,
    expertSliceOverlays: overlays,
    skipSiblingReads: false,
  });
  assert.ok(scan, 'Twin deep-health scan of overlaid E1 must be non-null');
  assert.equal(scan.nearestTwinExpert, 0, 'Exact gate copy of E0 must twin with E0');
  assert.ok(
    scan.nearestTwinCosine > 0.99,
    `Identical gate weights must cos ~1 when sampled at aligned coordinates, got ${scan.nearestTwinCosine}`,
  );
});

test('inspectExpertDeepHealth on unmodified expert returns non-null scan with positive sample count', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'Expected MoE architecture for Qwen4 demo model');

  const scan = await inspectExpertDeepHealth({
    arch,
    layerIndex: 0,
    expertIndex: 0,
  });
  assert.ok(scan, 'Deep-health scan of unmodified E0 must be non-null');
  assert.equal(scan.layerIndex, 0);
  assert.equal(scan.expertIndex, 0);
  assert.ok(
    scan.sampleElementsPerProj > 0,
    `Sampler must produce a positive per-projection sample, got ${scan.sampleElementsPerProj}`,
  );
  assert.ok(scan.gateRms > 0, 'Unmodified expert gate RMS must be positive');
});
