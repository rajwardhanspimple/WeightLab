import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  extractMoEArchitecture,
  type MoEArchitectureInfo,
  type MoELayerRecord,
} from '../../../src/engines/moe/moeEngine';
import { encodeFloat32ToTensorBytes } from '../../../src/core/formats/quantCodecs';
import type { TensorRecord } from '../../../src/core/types';
import {
  aimerScoreFromStats,
  computeExpertAimerScores,
  rankExpertsByAimer,
  type ExpertAimerScore,
} from '../../../src/engines/experts/aimerScorer';

// Direction pin (verified 2026-12-09): llm-compressor AIMER docs state
// "the experts with the highest scores in each layer are pruned" (docs.vllm.ai/
// projects/llm-compressor/en/latest/examples/aimer_expert_pruning), matching
// arXiv:2603.18492 Eq. 4 ("we prune experts with larger AIMER scores").
// rankedPruneOrder must therefore be DESCENDING AIMER. Do not flip.

function close(actual: number | null, expected: number, eps = 1e-9): void {
  assert.ok(actual !== null, `expected non-null, got null (wanted ${expected})`);
  assert.ok(Math.abs((actual as number) - expected) <= eps, `expected ${expected}, got ${actual}`);
}

// ---------- (a) pure helper ----------

test('aimerScoreFromStats: uniform magnitude -> 1.0; one-hot spike -> 1/sqrt(N); zero/empty -> null', () => {
  // All |w| = 1 over N=100: sumAbs=100, sumSq=100 -> 100/sqrt(100*100) = 1
  close(aimerScoreFromStats(100, 100, 100), 1.0, 1e-12);
  // All |w| = 0.5 over N=64: sumAbs=32, sumSq=16 -> 32/sqrt(64*16) = 1
  close(aimerScoreFromStats(32, 16, 64), 1.0, 1e-12);
  // Single spike of 10 among 100 (rest 0): sumAbs=10, sumSq=100 -> 10/sqrt(100*100)=0.1 = 1/sqrt(100)
  close(aimerScoreFromStats(10, 100, 100), 0.1, 1e-12);
  // Single spike of 2 among 4: 2/sqrt(4*4) = 0.5 = 1/sqrt(4)
  close(aimerScoreFromStats(2, 4, 4), 0.5, 1e-12);
  // Zero weights -> null (never a fabricated 0)
  assert.equal(aimerScoreFromStats(0, 0, 100), null);
  // No elements -> null
  assert.equal(aimerScoreFromStats(10, 100, 0), null);
  // Scale invariance: weights x1000 -> sumAbs x1000, sumSq x1e6, same score
  const base = aimerScoreFromStats(18, 15, 24);
  const scaled = aimerScoreFromStats(18_000, 15_000_000, 24);
  assert.ok(base !== null && scaled !== null && Math.abs(base - scaled) <= 1e-12);
});

test('rankExpertsByAimer: descending, ties by lower index, nulls excluded', () => {
  const mk = (expertIndex: number, aimer: number | null): ExpertAimerScore => ({
    layerIndex: 0,
    expertIndex,
    aimer,
    sumAbs: 0,
    sumSq: 0,
    elementsScanned: 0,
    elementsTotal: 0,
    coveragePct: 0,
    evidence: 'exact',
  });
  const scores = [mk(2, 0.5), mk(0, 1.0), mk(3, null), mk(1, 0.5), mk(4, 0.9)];
  assert.deepEqual(rankExpertsByAimer(scores), [0, 4, 1, 2]);
});

// ---------- fabricated-arch helpers ----------

function makeF32Tensor(
  name: string,
  logicalShape: number[],
  values: Float32Array,
  opts?: { withBytes?: boolean },
): TensorRecord {
  const rawBytes = encodeFloat32ToTensorBytes(values, 'F32');
  const elementCount = values.length;
  return {
    name,
    dtype: 'F32',
    physicalShape: [...logicalShape],
    logicalShape: [...logicalShape],
    elementCount,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: elementCount * 4,
    layerIndex: 0,
    role: 'ffn_gate',
    group: '',
    isRawOnly: false,
    ...(opts?.withBytes === false ? {} : { rawBytes }),
  };
}

function baseLayer(overrides: Partial<MoELayerRecord>): MoELayerRecord {
  return {
    layerIndex: 0,
    expertCount: 4,
    expertsUsed: 2,
    expertGateShape: [2, 4],
    expertUpShape: [2, 4],
    expertDownShape: [4, 2],
    dtype: 'F32',
    bytesPerExpertProjection: { gate: 32, up: 32, down: 32, router: 0 },
    totalBytesPerExpert: 96,
    routerScores: new Float32Array(4),
    topKIndices: [],
    expertRms: new Float32Array(4),
    isMeasured: true,
    ...overrides,
  };
}

function makeArch(layer: MoELayerRecord): MoEArchitectureInfo {
  return {
    modelId: 'fabricated',
    modelFileName: 'fabricated.gguf',
    arch: 'fabricated',
    layerCount: 1,
    expertsPerLayer: layer.expertCount,
    expertsUsed: layer.expertsUsed,
    totalExperts: layer.expertCount,
    totalMoEBytes: 0,
    dtype: 'F32',
    metricsSource: 'hf_real',
    metricsLabel: 'fabricated test fixture',
    layers: [layer],
  };
}

function pooledStats(values: number[]): { sumAbs: number; sumSq: number; aimer: number } {
  let sumAbs = 0;
  let sumSq = 0;
  for (const v of values) {
    sumAbs += Math.abs(v);
    sumSq += v * v;
  }
  return { sumAbs, sumSq, aimer: sumAbs / Math.sqrt(values.length * sumSq) };
}

// ---------- (b) exact full-scan ordering on fabricated stacked arch ----------

test('computeExpertAimerScores: fabricated 5-expert stacked F32 arch matches hand-computed AIMER exactly', async () => {
  // Per expert: gate [2,4]=8, up [2,4]=8, down [4,2]=8 -> N=24 pooled.
  // All values dyadic rationals, so F32 encode/decode is exact.
  const profiles: number[][] = [
    Array.from({ length: 24 }, (_, i) => (i % 2 === 0 ? 1 : -1)), // uniform |w| -> 1.0
    [...Array(12).fill(1), ...Array(12).fill(0.5)], //                 -> 18/sqrt(24*15)
    [8, ...Array(23).fill(0.25)], //                                    spiky
    [5, ...Array(23).fill(0)], //                                       one-hot
    Array(24).fill(0), //                                               dead (zero) expert
  ];
  const expectStats = profiles.map((p) => (p.every((v) => v === 0) ? null : pooledStats(p)));

  const chunk = (e: number, projIdx: number) => profiles[e].slice(projIdx * 8, projIdx * 8 + 8);
  const stacked = (projIdx: number) =>
    new Float32Array(profiles.flatMap((_, e) => chunk(e, projIdx)));

  const layer = baseLayer({
    expertCount: 5,
    routerScores: new Float32Array(5),
    expertRms: new Float32Array(5),
    gateTensor: makeF32Tensor('blk.0.ffn_gate_exps', [5, 2, 4], stacked(0)),
    upTensor: makeF32Tensor('blk.0.ffn_up_exps', [5, 2, 4], stacked(1)),
    downTensor: makeF32Tensor('blk.0.ffn_down_exps', [5, 4, 2], stacked(2)),
  });

  const reports = await computeExpertAimerScores(makeArch(layer));
  assert.equal(reports.length, 1);
  const report = reports[0];
  assert.equal(report.layerIndex, 0);
  assert.equal(report.scores.length, 5);
  assert.equal(report.evidence, 'exact');

  for (let e = 0; e < 5; e++) {
    const s = report.scores[e];
    assert.equal(s.expertIndex, e);
    assert.equal(s.elementsTotal, 24, `expert ${e} elementsTotal`);
    assert.equal(s.elementsScanned, 24, `expert ${e} elementsScanned`);
    assert.equal(s.coveragePct, 100, `expert ${e} coveragePct`);
    assert.equal(s.evidence, 'exact', `expert ${e} evidence`);
    const exp = expectStats[e];
    if (exp === null) {
      assert.equal(s.aimer, null, 'dead expert must be null, not 0');
      assert.equal(s.sumAbs, 0);
      assert.equal(s.sumSq, 0);
    } else {
      close(s.aimer, exp.aimer, 1e-12);
      close(s.sumAbs, exp.sumAbs, 1e-12);
      close(s.sumSq, exp.sumSq, 1e-12);
    }
  }

  // (d) rankedPruneOrder: descending AIMER; dead (null) expert excluded.
  assert.deepEqual(report.rankedPruneOrder, [0, 1, 2, 3]);
  const byIndex = new Map(report.scores.map((s) => [s.expertIndex, s.aimer]));
  for (let i = 0; i + 1 < report.rankedPruneOrder.length; i++) {
    const a = byIndex.get(report.rankedPruneOrder[i]) as number;
    const b = byIndex.get(report.rankedPruneOrder[i + 1]) as number;
    assert.ok(a >= b, `ranked order not descending at ${i}: ${a} < ${b}`);
  }
  // Highest first == uniform expert (prune first per llm-compressor/paper).
  assert.equal(report.rankedPruneOrder[0], 0);
});

test('computeExpertAimerScores: capped scan (maxElementsPerExpert) is approximate with coverage < 100%', async () => {
  const profiles: number[][] = [
    Array(24).fill(1),
    [8, ...Array(23).fill(0.25)],
  ];
  const stacked = (projIdx: number) =>
    new Float32Array(profiles.flatMap((_, e) => profiles[e].slice(projIdx * 8, projIdx * 8 + 8)));
  const layer = baseLayer({
    expertCount: 2,
    routerScores: new Float32Array(2),
    expertRms: new Float32Array(2),
    gateTensor: makeF32Tensor('blk.0.ffn_gate_exps', [2, 2, 4], stacked(0)),
    upTensor: makeF32Tensor('blk.0.ffn_up_exps', [2, 2, 4], stacked(1)),
    downTensor: makeF32Tensor('blk.0.ffn_down_exps', [2, 4, 2], stacked(2)),
  });

  const [report] = await computeExpertAimerScores(makeArch(layer), { maxElementsPerExpert: 12 });
  assert.equal(report.evidence, 'approximate');
  for (const s of report.scores) {
    assert.equal(s.elementsTotal, 24);
    assert.ok(s.elementsScanned <= 12, `scanned ${s.elementsScanned} exceeds cap 12`);
    assert.ok(s.coveragePct < 100 && s.coveragePct > 0, `coverage ${s.coveragePct}`);
    assert.equal(s.evidence, 'approximate');
    assert.match(s.note ?? '', /capped/);
  }
});

// ---------- (c) unavailable expert ----------

test('computeExpertAimerScores: unavailable slice -> aimer null, note unavailable, excluded from ranking', async () => {
  // Split per-expert layout: expert 1's gate tensor has no rawBytes and no source.
  const perExpert = (e: number, proj: string, withBytes: boolean) => {
    const shape = proj === 'down' ? [2, 2] : [2, 2];
    void e;
    return makeF32Tensor(`blk.0.ffn_${proj}.${e}`, shape, new Float32Array([1, -1, 1, -1]), {
      withBytes,
    });
  };
  const gateMap = new Map<number, TensorRecord>();
  const upMap = new Map<number, TensorRecord>();
  const downMap = new Map<number, TensorRecord>();
  for (let e = 0; e < 3; e++) {
    gateMap.set(e, perExpert(e, 'gate', e !== 1));
    upMap.set(e, perExpert(e, 'up', true));
    downMap.set(e, perExpert(e, 'down', true));
  }
  const layer = baseLayer({
    expertCount: 3,
    expertGateShape: [2, 2],
    expertUpShape: [2, 2],
    expertDownShape: [2, 2],
    bytesPerExpertProjection: { gate: 16, up: 16, down: 16, router: 0 },
    totalBytesPerExpert: 48,
    routerScores: new Float32Array(3),
    expertRms: new Float32Array(3),
    perExpertGateTensors: gateMap,
    perExpertUpTensors: upMap,
    perExpertDownTensors: downMap,
  });

  const [report] = await computeExpertAimerScores(makeArch(layer));
  const bad = report.scores[1];
  assert.equal(bad.aimer, null);
  assert.match(bad.note ?? '', /unavailable/);
  assert.equal(bad.coveragePct, 0);
  // Available experts are uniform |1| -> AIMER 1.
  close(report.scores[0].aimer, 1.0, 1e-12);
  close(report.scores[2].aimer, 1.0, 1e-12);
  // Excluded from ranking; tie between 0 and 2 resolved by lower index first.
  assert.deepEqual(report.rankedPruneOrder, [0, 2]);
  assert.equal(report.evidence, 'approximate');
});

// ---------- demo integration (capped for speed) ----------

test('computeExpertAimerScores: demo qwen layer 0 with cap is approximate and ranked descending', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'demo qwen should extract MoE architecture');
  const layer0 = arch.layers[0];
  assert.ok(layer0.expertCount > 0);
  const layer0Arch: MoEArchitectureInfo = { ...arch, layers: [layer0] };

  const reports = await computeExpertAimerScores(layer0Arch, { maxElementsPerExpert: 65_536 });
  assert.equal(reports.length, 1);
  const report = reports[0];
  assert.equal(report.layerIndex, layer0.layerIndex);
  assert.equal(report.scores.length, layer0.expertCount);
  assert.equal(report.evidence, 'approximate');

  let scored = 0;
  for (const s of report.scores) {
    assert.ok(s.elementsTotal > 65_536, `expert ${s.expertIndex} total ${s.elementsTotal} should exceed cap`);
    assert.ok(s.elementsScanned > 0 && s.elementsScanned <= 65_536, `expert ${s.expertIndex} scanned ${s.elementsScanned}`);
    assert.ok(s.coveragePct > 0 && s.coveragePct < 100);
    if (s.aimer !== null) {
      scored++;
      assert.ok(s.aimer > 0 && s.aimer <= 1, `aimer ${s.aimer} out of (0,1]`);
      assert.equal(s.evidence, 'approximate');
      assert.match(s.note ?? '', /capped/);
    }
  }
  assert.ok(scored > 0, 'expected at least one scored demo expert');

  // Ranked order contains exactly the non-null experts, descending.
  const byIndex = new Map(report.scores.map((s) => [s.expertIndex, s.aimer]));
  assert.equal(
    report.rankedPruneOrder.length,
    report.scores.filter((s) => s.aimer !== null).length,
  );
  for (let i = 0; i + 1 < report.rankedPruneOrder.length; i++) {
    const a = byIndex.get(report.rankedPruneOrder[i]) as number;
    const b = byIndex.get(report.rankedPruneOrder[i + 1]) as number;
    assert.ok(a !== null && b !== null && a >= b, `not descending at rank ${i}: ${a} < ${b}`);
  }
});
