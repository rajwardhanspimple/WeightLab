import assert from 'node:assert/strict';
import test from 'node:test';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { extractMoEArchitecture, type MoELayerRecord } from '../../../src/engines/moe/moeEngine';
import { encodeFloat32ToTensorBytes } from '../../../src/core/formats/quantCodecs';
import { analyzeRouterGeometry } from '../../../src/engines/moe/routerGeometry';
import type { TensorRecord } from '../../../src/core/types';

/**
 * Phase 2 WP 2.3 router-geometry tests:
 *  (a) demo Qwen layer 0 -> row-expert, 128 positive norms, pairs sorted, evidence set
 *  (b) fabricated duplicated router row -> pair (0,1) cosine ~1 flagged first
 *  (c) fabricated transposed [H,E] router -> transposed-expert, column norms match
 *  (d) bias-only fabricated -> bias-only report
 *  (e) zLossProxy finite >= 0 on demo, null on bias-only
 *  plus: unavailable (no router tensor), dead (all-zero) expert handling, probe determinism.
 * Fabrication mirrors phase0-moeEngine.test.ts (F32 TensorRecord + MoELayerRecord shell).
 */

function makeF32Tensor(name: string, logicalShape: number[], role: string, values: Float32Array): TensorRecord {
  const elementCount = logicalShape.reduce((acc, dim) => acc * dim, 1);
  assert.equal(values.length, elementCount, `${name}: fixture value count must match shape`);
  const rawBytes = encodeFloat32ToTensorBytes(values, 'F32');
  return {
    name,
    dtype: 'F32',
    physicalShape: [...logicalShape].reverse(),
    logicalShape,
    elementCount,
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

function makeLayer(routerTensor: TensorRecord | undefined, expertCount: number, layerIndex = 0): MoELayerRecord {
  return {
    layerIndex,
    expertCount,
    expertsUsed: Math.min(2, expertCount),
    routerTensor,
    expertGateShape: [0, 0],
    expertUpShape: [0, 0],
    expertDownShape: [0, 0],
    dtype: routerTensor?.dtype ?? 'F32',
    bytesPerExpertProjection: { gate: 0, up: 0, down: 0, router: routerTensor?.byteLength ?? 0 },
    totalBytesPerExpert: 0,
    routerScores: new Float32Array(expertCount),
    topKIndices: [],
    expertRms: new Float32Array(expertCount),
    isMeasured: true,
  };
}

function assertNoNaN(values: (number | null)[], label: string): void {
  for (const v of values) {
    if (v !== null) assert.ok(Number.isFinite(v), `${label}: expected finite value, got ${v}`);
  }
}

test('router geometry (a)+(e): demo Qwen layer 0 is row-expert with 128 positive norms and finite z-loss', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'demo Qwen model must extract MoE architecture');
  const layer = arch.layers.find((l) => l.layerIndex === 0) ?? arch.layers[0];
  assert.ok(layer.routerTensor, 'demo Qwen layer 0 must carry a router tensor');

  const report = await analyzeRouterGeometry(layer);

  assert.equal(report.layerIndex, layer.layerIndex);
  assert.equal(report.expertCount, 128);
  assert.equal(report.orientation, 'row-expert', `demo router shape [${layer.routerTensor.logicalShape}] must be [E,H]`);
  assert.ok(report.rowNorms, 'row-expert report must carry per-expert norms');
  assert.equal(report.rowNorms.length, 128);
  for (const n of report.rowNorms) assert.ok(Number.isFinite(n) && n > 0, `norm must be > 0, got ${n}`);

  // Pairs sorted descending by |cos|, every flagged pair above the 0.9 threshold.
  for (let i = 1; i < report.redundantPairs.length; i++) {
    const prev = Math.abs(report.redundantPairs[i - 1].cosine);
    const curr = Math.abs(report.redundantPairs[i].cosine);
    assert.ok(prev >= curr, `redundantPairs must be sorted desc by |cos| (${prev} >= ${curr})`);
  }
  for (const p of report.redundantPairs) {
    assert.ok(Math.abs(p.cosine) > 0.9, `flagged pair |cos| must exceed 0.9, got ${p.cosine}`);
    assert.ok(p.a < p.b && p.b < 128);
  }
  assertNoNaN([...report.rowNorms, report.orphanCosineMax], 'demo norms/orphan');

  // (e) z-loss on a real 2D router: finite, >= 0, synthetic-probe -> overall approximate.
  assert.ok(report.zLossProxy !== null && Number.isFinite(report.zLossProxy) && report.zLossProxy >= 0);
  assert.equal(report.evidence, 'approximate');
  assert.match(report.evidenceNote, /synthetic-probe/);
  assert.match(report.evidenceNote, /not token activations/);
});

test('router geometry (b): duplicated row expert 0 == expert 1 is flagged first with cos ~ 1', async () => {
  const E = 4;
  const H = 8;
  const row0 = [1, 2, 3, 4, 5, 6, 7, 8];
  const values = new Float32Array([
    ...row0,
    ...row0, // expert 1 duplicates expert 0 exactly
    8, 7, 6, 5, 4, 3, 2, 1, // reversed: cos with row0 ~ 0.59, below threshold
    1, -1, 1, -1, 1, -1, 1, -1, // alternating: near-orthogonal
  ]);
  const tensor = makeF32Tensor('blk.0.ffn_gate_inp.weight', [E, H], 'ffn_router', values);
  const layer = makeLayer(tensor, E);

  const report = await analyzeRouterGeometry(layer);

  assert.equal(report.orientation, 'row-expert');
  assert.deepEqual(report.deadExperts, []);
  assert.ok(report.rowNorms);
  assert.equal(report.rowNorms.length, E);
  // Row 0 and row 1 norms identical (sqrt(204)).
  assert.ok(Math.abs(report.rowNorms[0] - Math.sqrt(204)) < 1e-5, `norm0 ${report.rowNorms[0]}`);
  assert.equal(report.rowNorms[1], report.rowNorms[0]);

  assert.ok(report.redundantPairs.length >= 1, 'duplicate pair must be flagged');
  const first = report.redundantPairs[0];
  assert.equal(first.a, 0);
  assert.equal(first.b, 1);
  assert.ok(Math.abs(Math.abs(first.cosine) - 1) < 1e-6, `duplicate cos ~ 1, got ${first.cosine}`);
  assert.ok(report.orphanCosineMax !== null && report.orphanCosineMax <= 0.9);

  // Determinism: seeded probes must reproduce the identical zLossProxy on a repeat call.
  const again = await analyzeRouterGeometry(layer);
  assert.equal(again.zLossProxy, report.zLossProxy);
  assert.ok(report.zLossProxy !== null && Number.isFinite(report.zLossProxy) && report.zLossProxy >= 0);
  assert.equal(report.evidence, 'approximate');
});

test('router geometry (c): transposed [H,E] router reports transposed-expert with column norms', async () => {
  const H = 6;
  const E = 4;
  // matrix[h * E + e] = h * 10 + e (small integers, exact in F32).
  const matrix = new Float32Array(H * E);
  for (let h = 0; h < H; h++) for (let e = 0; e < E; e++) matrix[h * E + e] = h * 10 + e;
  const tensor = makeF32Tensor('blk.0.ffn_gate_kernel.weight', [H, E], 'ffn_router', matrix);
  const layer = makeLayer(tensor, E, 3);

  const report = await analyzeRouterGeometry(layer);

  assert.equal(report.orientation, 'transposed-expert');
  assert.equal(report.layerIndex, 3);
  assert.ok(report.rowNorms, 'transposed report must carry per-expert (column) norms');
  assert.equal(report.rowNorms.length, E);
  for (let e = 0; e < E; e++) {
    let sumSq = 0;
    for (let h = 0; h < H; h++) {
      const v = matrix[h * E + e];
      sumSq += v * v;
    }
    const expected = Math.sqrt(sumSq);
    assert.ok(
      Math.abs(report.rowNorms[e] - expected) < 1e-6,
      `column ${e} norm: got ${report.rowNorms[e]}, expected ${expected}`,
    );
  }
  assert.ok(report.zLossProxy !== null && Number.isFinite(report.zLossProxy));
  assert.equal(report.evidence, 'approximate');
});

test('router geometry (d)+(e): 1D bias-only router yields bias-only report with null geometry/z-loss', async () => {
  const E = 4;
  const tensor = makeF32Tensor('blk.0.ffn_gate_inp.bias', [E], 'ffn_router', new Float32Array([0.1, -0.2, 0.3, 0]));
  const layer = makeLayer(tensor, E);

  const report = await analyzeRouterGeometry(layer);

  assert.equal(report.orientation, 'bias-only');
  assert.equal(report.rowNorms, null);
  assert.deepEqual(report.redundantPairs, []);
  assert.deepEqual(report.deadExperts, [], 'bias-only: deadExperts stays empty (norm-based only)');
  assert.equal(report.orphanCosineMax, null);
  assert.equal(report.zLossProxy, null);
  assert.equal(report.evidence, 'exact');
  assert.match(report.evidenceNote, /bias/);
});

test('router geometry: missing router tensor yields unavailable report', async () => {
  const layer = makeLayer(undefined, 4, 7);
  const report = await analyzeRouterGeometry(layer);
  assert.equal(report.orientation, 'unavailable');
  assert.equal(report.layerIndex, 7);
  assert.equal(report.expertCount, 4);
  assert.equal(report.rowNorms, null);
  assert.deepEqual(report.redundantPairs, []);
  assert.deepEqual(report.deadExperts, []);
  assert.equal(report.orphanCosineMax, null);
  assert.equal(report.zLossProxy, null);
  assert.equal(report.evidence, 'exact');
});

test('router geometry: all-zero expert is dead, excluded from pairs, and never yields NaN', async () => {
  const E = 3;
  const H = 4;
  const values = new Float32Array([
    1, 0, 0, 0,
    0, 0, 0, 0, // expert 1: dead
    0, 1, 1, 0,
  ]);
  const tensor = makeF32Tensor('blk.0.ffn_gate_inp.weight', [E, H], 'ffn_router', values);
  const layer = makeLayer(tensor, E);

  const report = await analyzeRouterGeometry(layer);

  assert.equal(report.orientation, 'row-expert');
  assert.ok(report.rowNorms);
  assert.equal(report.rowNorms[1], 0);
  assert.deepEqual(report.deadExperts, [1]);
  for (const p of report.redundantPairs) {
    assert.ok(p.a !== 1 && p.b !== 1, 'dead expert must appear in no pair');
    assert.ok(Number.isFinite(p.cosine), 'pair cosine must be finite (no fabricated cos=1 artifacts)');
  }
  assertNoNaN([...report.rowNorms, ...report.redundantPairs.map((p) => p.cosine), report.orphanCosineMax], 'dead-expert report');
  // Only alive pair is (0,2): orthogonal -> orphan max is exactly 0.
  assert.equal(report.orphanCosineMax, 0);
});
