import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  buildLayerAlignmentMap,
  compileExpertStrategyPlan,
  createPresetStrategyRules,
  evaluateAlignedLayerExperts,
  formatExpertIndexList,
  parseExpertIndexList,
} from '../../../src/engines/experts/expertStrategy';
import {
  analyzeMoEExpertHealth,
  extractMoEArchitecture,
  readExpertProjectionBytes,
  transplantCrossArchExpert,
} from '../../../src/engines/moe/moeEngine';

test('parseExpertIndexList & formatExpertIndexList handle singles, ranges, and deduplication', () => {
  const parsed = parseExpertIndexList('E0, 4, 12-15, 4, 999', 127);
  assert.deepEqual(parsed, [0, 4, 12, 13, 14, 15, 127]);
  assert.equal(formatExpertIndexList(parsed), 'E0, E4, E12–E15, E127');
  assert.equal(formatExpertIndexList([]), 'None');
});

test('compileExpertStrategyPlan expands multi-layer custom weighting rules and resolves conflicts', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(qwen)!;

  const plan = compileExpertStrategyPlan({
    strategyName: 'Custom Qwen-Inkling Mix',
    moeArch,
    rules: [
      {
        id: 'r1',
        label: 'Mid Blocks Inkling Gate Graft',
        enabled: true,
        donorDemoId: 'custom_donor',
        targetLayerStart: 16,
        targetLayerEnd: 17,
        targetExperts: [2, 5],
        donorLayerMapping: 'depth_proportional',
        fixedDonorLayer: 16,
        donorSlotMapping: 'matched_stride',
        donorSlotStart: 0,
        alignmentMethod: 'coupled_svd_procrustes',
        gateRatio: 0.7,
        upRatio: 0.55,
        downRatio: 0.3,
        rmsEnergyMatch: true,
        tiesTrimPercent: 25,
      },
      {
        id: 'r2',
        label: 'Override L16 E2 High Down',
        enabled: true,
        donorDemoId: 'custom_donor',
        targetLayerStart: 16,
        targetLayerEnd: 16,
        targetExperts: [2],
        donorLayerMapping: 'fixed_layer',
        fixedDonorLayer: 20,
        donorSlotMapping: 'fixed_cluster',
        donorSlotStart: 7,
        alignmentMethod: 'ties_sign_consensus',
        gateRatio: 0.85,
        upRatio: 0.8,
        downRatio: 0.85,
        rmsEnergyMatch: true,
        tiesTrimPercent: 35,
      },
    ],
  });

  // 2 layers * 2 experts = 4 ops, with 1 conflict resolved (L16·E2 overwritten by r2)
  assert.equal(plan.operations.length, 4);
  assert.equal(plan.overwrittenConflicts, 1);
  assert.deepEqual(plan.uniqueLayersTouched, [16, 17]);
  assert.ok(plan.estimatedPatchedBytes > 0);
  // Should flag aggressive Down ratio (>75%) warning plus overlap warning
  assert.ok(plan.warnings.some((w) => w.includes('Down projection ratio')));
  assert.ok(plan.warnings.some((w) => w.includes('overlapping expert target')));

  const overridden = plan.operations.find((o) => o.targetLayerIndex === 16 && o.targetExpertIndex === 2);
  assert.ok(overridden);
  assert.equal(overridden.ruleId, 'r2');
  assert.equal(overridden.donorLayerIndex, 20);
  assert.equal(overridden.donorSlotIndex, 7);
  assert.equal(overridden.gateRatio, 0.85);
});

test('buildLayerAlignmentMap accurately maps Qwen4-35B-A3B vs Inkling-2-Mini 26B and Qwen4-Coder', async () => {
  const [qwen, inkling, qwenCoder] = await Promise.all([
    loadDemoModel('qwen4_35b_a3b_nvfp4'),
    loadDemoModel('inkling_26b_nvfp4'),
    loadDemoModel('qwen4_35b_a3b_coder_nvfp4'),
  ]);

  const mapInk = buildLayerAlignmentMap(qwen, inkling);
  assert.equal(mapInk.activeAttention.qHeads, 32);
  assert.equal(mapInk.activeAttention.kvHeads, 4);
  assert.equal(mapInk.activeAttention.headDim, 128);
  assert.equal(mapInk.activeAttention.hasQKNorm, true);

  assert.equal(mapInk.donorAttention.qHeads, 40);
  assert.equal(mapInk.donorAttention.kvHeads, 8);
  assert.equal(mapInk.donorAttention.headDim, 128);
  assert.equal(mapInk.donorAttention.hasQKNorm, false);

  assert.equal(mapInk.attentionHeadDimMatch, true);
  assert.equal(mapInk.attentionLocked, true);
  assert.equal(mapInk.attentionGroups.length, 4);
  assert.equal(mapInk.activeFfn.slotCount, 128);
  assert.equal(mapInk.donorFfn.slotCount, 32);
  assert.equal(mapInk.ffnVerdict, 'subspace_bridge');
  assert.equal(mapInk.layers.length, 48);

  const mapCoder = buildLayerAlignmentMap(qwen, qwenCoder);
  assert.equal(mapCoder.attentionLocked, false);
  assert.equal(mapCoder.ffnVerdict, 'direct_swap');
  assert.equal(mapCoder.attentionGroups[0].status, 'exact_aligned');
});

test('evaluateAlignedLayerExperts scores all 128 Qwen experts against Inkling clusters', async () => {
  const [qwen, inkling] = await Promise.all([
    loadDemoModel('qwen4_35b_a3b_nvfp4'),
    loadDemoModel('inkling_26b_nvfp4'),
  ]);
  const moeArch = extractMoEArchitecture(qwen)!;
  const health = analyzeMoEExpertHealth(moeArch);

  const candidates = await evaluateAlignedLayerExperts({
    moeArch,
    donorModel: inkling,
    activeLayerIndex: 16,
    donorLayerIndex: 16,
    healthReport: health,
    allowSyntheticFallback: true,
  });

  assert.equal(candidates.length, 128);
  for (const c of candidates) {
    assert.ok(c.compatScore >= 0 && c.compatScore <= 100);
    assert.ok(c.recommendedDonorSlot >= 0 && c.recommendedDonorSlot < 32);
    assert.ok(c.suggestedRatios.gate > 0 && c.suggestedRatios.down > 0);
  }
  const preset = createPresetStrategyRules('degrading_rescue', moeArch, health);
  assert.ok(preset.rules.length > 0);
});

test('transplantCrossArchExpert honors custom asymmetric Gate/Up/Down weighting ratios', async () => {
  const [qwen, inkling] = await Promise.all([
    loadDemoModel('qwen4_35b_a3b_nvfp4'),
    loadDemoModel('inkling_26b_nvfp4'),
  ]);
  const moeArch = extractMoEArchitecture(qwen)!;
  const targetLayer = moeArch.layers[16];

  const origGate = await readExpertProjectionBytes(targetLayer, 'gate', 3);
  const origDown = await readExpertProjectionBytes(targetLayer, 'down', 3);
  assert.ok(origGate && origDown);

  const res = await transplantCrossArchExpert({
    donorModel: inkling,
    donorLayerIndex: 16,
    donorSlotIndex: 5,
    targetLayer,
    targetExpertIndex: 3,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.5,
    projectionAlphas: {
      gate: 0.85,
      up: 0.45,
      down: 0.0,
    },
    rmsEnergyMatch: true,
  });

  assert.ok(res.nextProjectionBytes.gate);
  assert.ok(res.nextProjectionBytes.down);

  let gateDiffBytes = 0;
  for (let i = 0; i < origGate.rawBytes.byteLength; i++) {
    if (origGate.rawBytes[i] !== res.nextProjectionBytes.gate[i]) gateDiffBytes++;
  }
  let downDiffBytes = 0;
  for (let i = 0; i < origDown.rawBytes.byteLength; i++) {
    if (origDown.rawBytes[i] !== res.nextProjectionBytes.down[i]) downDiffBytes++;
  }

  // Gate at 85% must change substantially; Down at 0% must stay near-identical (at most tiny re-quant rounding)
  assert.ok(gateDiffBytes > origGate.rawBytes.byteLength * 0.25, `expected strong gate diff, got ${gateDiffBytes}`);
  assert.ok(
    downDiffBytes < gateDiffBytes * 0.2,
    `expected down (0%) diff (${downDiffBytes}) to be far smaller than gate (85%) diff (${gateDiffBytes})`,
  );
});
