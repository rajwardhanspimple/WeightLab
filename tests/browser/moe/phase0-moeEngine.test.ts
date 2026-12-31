import assert from 'node:assert/strict';
import test from 'node:test';
import { CompositeByteSliceSource } from '../../../src/core/storage/byteSource';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  adaptOrSpliceExpertBytes,
  buildCompositeSegmentsWithExpertPatches,
  extractMoEArchitecture,
  makeExpertSliceKey,
  transformExpertBinarySlice,
  transplantCrossArchExpert,
} from '../../../src/engines/moe/moeEngine';
import { decodeTensorBytesToFloat32, encodeFloat32ToTensorBytes } from '../../../src/core/formats/quantCodecs';
import type { TensorRecord, UnifiedModel } from '../../../src/core/types';
import { sha256Hex } from '../../../src/core/weightMath';

/**
 * Phase 0 regression tests for moeEngine fixes:
 *  1. prune_percent exact-rank pruning
 *  2. adaptOrSpliceExpertBytes crop/zero-pad (no toroidal tiling)
 *  3. transposed [H,E] router overlay scatter to strided column offsets
 *  4. dense-donor down extraction reads true columns for ALL hidden rows
 *  5. SwiGLU-preserving sign alignment (up-only dot decision applied to up+down, gate unnegated)
 *  6. transplant combinedSha256 hashes FULL projection bytes
 *  7. honest comments (code fix in moeEngine.ts; no source-grep test by design)
 */

function f32Bytes(values: Float32Array): Uint8Array {
  return encodeFloat32ToTensorBytes(values, 'F32');
}

function makeF32Tensor(
  name: string,
  logicalShape: number[],
  role: string,
  values: Float32Array,
  layerIndex = 0,
): TensorRecord {
  const elementCount = logicalShape.reduce((acc, dim) => acc * dim, 1);
  assert.equal(values.length, elementCount, `${name}: fixture value count must match shape`);
  const rawBytes = f32Bytes(values);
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
    layerIndex,
    role,
    group: `blk.${layerIndex}`,
    isRawOnly: false,
    source: undefined,
  };
}

function makeModel(id: string, fileName: string, tensors: TensorRecord[]): UnifiedModel {
  return {
    id,
    fileName,
    format: 'safetensors',
    formatVersion: 'SafeTensors (fabricated Phase 0 fixture)',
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

function assertFloat32Exact(actual: Float32Array, expected: Float32Array, label: string): void {
  assert.equal(actual.length, expected.length, `${label}: length mismatch`);
  let mismatches = 0;
  let first = -1;
  for (let i = 0; i < actual.length; i++) {
    if (actual[i] !== expected[i]) {
      mismatches++;
      if (first < 0) first = i;
    }
  }
  assert.equal(
    mismatches,
    0,
    `${label}: ${mismatches} mismatches (first at index ${first}: actual=${first >= 0 ? actual[first] : 'n/a'}, expected=${first >= 0 ? expected[first] : 'n/a'})`,
  );
}

function assertAllFinite(values: Float32Array, label: string): void {
  let nonFinite = 0;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) nonFinite++;
  }
  assert.equal(nonFinite, 0, `${label}: ${nonFinite} non-finite values`);
}

// ---------------------------------------------------------------------------
// Fix 1: prune_percent is exact-rank (floor(pct * n)), tie-safe
// ---------------------------------------------------------------------------

test('Phase 0 fix 1: prune_percent prunes exactly floor(30% * n) smallest magnitudes despite ties', () => {
  const n = 100;
  const values = new Float32Array(n);
  // 60 tied smallest magnitudes (0.5) followed by 40 larger magnitudes (2):
  // a sampled-threshold implementation prunes all 60 ties (or none), not 30.
  for (let i = 0; i < 60; i++) values[i] = i % 2 === 0 ? 0.5 : -0.5;
  for (let i = 60; i < n; i++) values[i] = i % 2 === 0 ? 2 : -2;

  const result = transformExpertBinarySlice(f32Bytes(values), 'F32', [n], {
    kind: 'prune_percent',
    percent: 30,
  });

  assert.equal(result.nextBytes.byteLength, n * 4);
  assert.equal(result.nextFloats.length, n);

  const prunedIndices: number[] = [];
  let maxPrunedMag = -Infinity;
  let minRetainedMag = Infinity;
  for (let i = 0; i < n; i++) {
    assert.notEqual(values[i], 0, 'fixture must start fully nonzero');
    if (result.nextFloats[i] === 0) {
      prunedIndices.push(i);
      maxPrunedMag = Math.max(maxPrunedMag, Math.abs(values[i]));
    } else {
      assert.equal(result.nextFloats[i], values[i], `retained[${i}] must be unchanged`);
      minRetainedMag = Math.min(minRetainedMag, Math.abs(values[i]));
    }
  }

  assert.equal(prunedIndices.length, Math.floor(0.3 * n), 'exactly floor(0.3*n) entries pruned');
  assert.equal(result.affectedCount, Math.floor(0.3 * n));
  // Index tie-break within the tied 0.5 group: the first 30 tied entries go.
  assert.deepEqual(prunedIndices, Array.from({ length: 30 }, (_, i) => i));
  // Pruned set = smallest magnitudes: no pruned magnitude exceeds any retained one.
  assert.ok(maxPrunedMag <= minRetainedMag, `max pruned ${maxPrunedMag} <= min retained ${minRetainedMag}`);

  // All-tied slice: 30% of 20 must prune exactly 6, never all 20.
  const allTied = new Float32Array(20).fill(0.5);
  const tiedResult = transformExpertBinarySlice(f32Bytes(allTied), 'F32', [20], {
    kind: 'prune_percent',
    percent: 30,
  });
  let tiedZeros = 0;
  for (const v of tiedResult.nextFloats) if (v === 0) tiedZeros++;
  assert.equal(tiedZeros, Math.floor(0.3 * 20));
});

// ---------------------------------------------------------------------------
// Fix 2: adaptOrSpliceExpertBytes crop/zero-pad, no toroidal tiling
// ---------------------------------------------------------------------------

test('Phase 0 fix 2: adaptOrSpliceExpertBytes 2x2 -> 4x4 zero-pads instead of tiling the source', () => {
  const srcValues = new Float32Array([1, -2, 3.5, 4.25]);
  const adapted = adaptOrSpliceExpertBytes(
    {
      projection: 'gate',
      sourceTensorName: 'fabricated.src_gate',
      dtype: 'F32',
      shape: [2, 2],
      rawBytes: f32Bytes(srcValues),
      sha256: '',
    },
    'F32',
    [4, 4],
    undefined,
    1,
  );

  assert.equal(adapted.mode, 'adapted_requant');
  assert.equal(adapted.nextBytes.byteLength, 4 * 4 * 4);

  const out = decodeTensorBytesToFloat32(adapted.nextBytes, 'F32', 16);
  // Top-left 2x2 equals the source verbatim.
  assert.equal(out[0 * 4 + 0], 1);
  assert.equal(out[0 * 4 + 1], -2);
  assert.equal(out[1 * 4 + 0], 3.5);
  assert.equal(out[1 * 4 + 1], 4.25);
  // Every cell outside the top-left 2x2 is ZERO. Toroidal tiling would repeat
  // [1,-2,3.5,4.25] into the right/bottom bands and the bottom-right quadrant.
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      if (r < 2 && c < 2) continue;
      assert.equal(out[r * 4 + c], 0, `cell [${r},${c}] must be zero-padded, not tiled`);
    }
  }
});

// ---------------------------------------------------------------------------
// Fix 3: transposed [H,E] router overlay scatters to strided column offsets
// ---------------------------------------------------------------------------

test('Phase 0 fix 3: transposed [8,16] F32 router overlay scatters gathered column 3 to strided offsets', async () => {
  const H = 8;
  const E = 16;
  const name = 'blk.0.ffn_gate_inp.weight';
  const matrix = new Float32Array(H * E);
  for (let h = 0; h < H; h++) {
    for (let e = 0; e < E; e++) matrix[h * E + e] = h * 100 + e;
  }

  const tensor: TensorRecord = {
    name,
    dtype: 'F32',
    physicalShape: [E, H],
    logicalShape: [H, E],
    elementCount: H * E,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: H * E * 4,
    rawBytes: f32Bytes(matrix),
    layerIndex: 0,
    role: 'ffn_router',
    group: 'blk.0',
    isRawOnly: false,
    source: undefined,
  };
  assert.equal(tensor.byteLength, 512);

  // Gathered expert-3 column (H values), as readExpertProjectionBytes returns it.
  const patchColumn = new Float32Array(H);
  for (let h = 0; h < H; h++) patchColumn[h] = 100 + h;
  const overlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(name, 3), f32Bytes(patchColumn)],
  ]);

  const segments = buildCompositeSegmentsWithExpertPatches(tensor, overlays);
  assert.ok(segments, 'expected composite segments for router overlay');

  const composite = new CompositeByteSliceSource(segments, 'phase0-router.bin');
  assert.equal(composite.size, 512);
  const materialized = await composite.readSlice(0, 512);
  assert.equal(materialized.byteLength, 512);

  const out = decodeTensorBytesToFloat32(materialized, 'F32', H * E);
  for (let h = 0; h < H; h++) {
    for (let e = 0; e < E; e++) {
      const expected = e === 3 ? 100 + h : h * 100 + e;
      assert.equal(out[h * E + e], expected, `row ${h} col ${e}: column 3 patched, others unchanged`);
    }
  }
});

// ---------------------------------------------------------------------------
// Fixes 4+5: fabricated dense donor -> fabricated packed MoE target.
//
// HIDDEN (4096) deliberately exceeds 2048 so a wrapped-rows-modulo-2048 down
// extraction provably repeats rows and fails the exact-value assertions.
// Donor/target hidden dims are EQUAL and ffn dims are EQUAL, so the hidden
// projection is the identity map and every expected value is exact.
// ---------------------------------------------------------------------------

const FAB_HIDDEN = 4096;
const FAB_FFN = 16;
const FAB_EXPERTS = 4;
const FAB_TARGET_EXPERT = 1;

interface FabricatedFixture {
  donorModel: UnifiedModel;
  donorGate: Float32Array; // [FFN, HIDDEN]
  donorUp: Float32Array; // [FFN, HIDDEN]
  donorDown: Float32Array; // [HIDDEN, FFN]
  targetLayerIndex: number;
  targetExpertIndex: number;
  targetArch: ReturnType<typeof extractMoEArchitecture>;
  targetExpertDownBase: Float32Array; // [HIDDEN, FFN] pre-transplant target down slice
  expectedSigns: number[]; // per-neuron coupled sign (+1 / -1)
}

function buildFabricatedFixture(mode: 'aligned' | 'coupled'): FabricatedFixture {
  const donorGate = new Float32Array(FAB_FFN * FAB_HIDDEN);
  const donorUp = new Float32Array(FAB_FFN * FAB_HIDDEN);
  const donorDown = new Float32Array(FAB_HIDDEN * FAB_FFN);
  for (let k = 0; k < FAB_FFN; k++) {
    for (let h = 0; h < FAB_HIDDEN; h++) {
      donorGate[k * FAB_HIDDEN + h] = ((h + k * 131) % 89) - 44;
      donorUp[k * FAB_HIDDEN + h] = ((h * 3 + k * 17) % 83) - 41;
    }
  }
  for (let h = 0; h < FAB_HIDDEN; h++) {
    for (let k = 0; k < FAB_FFN; k++) {
      // Uniquely encodes (row, col): any row wrap or column mix-up is detectable.
      donorDown[h * FAB_FFN + k] = h * 100 + k;
    }
  }

  // Per-neuron expected up/down sign alignment.
  // 'aligned': target gate/up == donor gate/up for every neuron -> up dot > 0 -> no flip.
  // 'coupled': k<6 target = -donor (up dot < 0 -> flip up & down, keep gate unnegated);
  //   k>=6 target gate = -donor gate and target up = +100x donor up (up dot > 0 -> no flip).
  //   Gate is never negated because SiLU(-z) !== -SiLU(z).
  const expectedSigns: number[] = [];
  for (let k = 0; k < FAB_FFN; k++) {
    expectedSigns.push(mode === 'aligned' ? 1 : k < 6 ? -1 : 1);
  }

  const packedGate = new Float32Array(FAB_EXPERTS * FAB_FFN * FAB_HIDDEN).fill(1);
  const packedUp = new Float32Array(FAB_EXPERTS * FAB_FFN * FAB_HIDDEN).fill(1);
  const packedDown = new Float32Array(FAB_EXPERTS * FAB_HIDDEN * FAB_FFN).fill(777);
  const expertOffset = FAB_TARGET_EXPERT * FAB_FFN * FAB_HIDDEN;
  for (let k = 0; k < FAB_FFN; k++) {
    for (let h = 0; h < FAB_HIDDEN; h++) {
      const idx = k * FAB_HIDDEN + h;
      const dg = donorGate[idx];
      const du = donorUp[idx];
      let tg: number;
      let tu: number;
      if (mode === 'aligned') {
        tg = dg;
        tu = du;
      } else if (k < 6) {
        tg = -dg;
        tu = -du;
      } else {
        tg = -dg;
        tu = 100 * du;
      }
      packedGate[expertOffset + idx] = tg;
      packedUp[expertOffset + idx] = tu;
    }
  }

  const donorModel = makeModel('phase0-dense-donor', 'dense-donor.safetensors', [
    makeF32Tensor('blk.0.ffn_gate.weight', [FAB_FFN, FAB_HIDDEN], 'ffn_gate', donorGate),
    makeF32Tensor('blk.0.ffn_up.weight', [FAB_FFN, FAB_HIDDEN], 'ffn_up', donorUp),
    makeF32Tensor('blk.0.ffn_down.weight', [FAB_HIDDEN, FAB_FFN], 'ffn_down', donorDown),
  ]);
  const targetModel = makeModel('phase0-packed-target', 'packed-target.safetensors', [
    makeF32Tensor('blk.0.ffn_gate_exps.weight', [FAB_EXPERTS, FAB_FFN, FAB_HIDDEN], 'ffn_gate', packedGate),
    makeF32Tensor('blk.0.ffn_up_exps.weight', [FAB_EXPERTS, FAB_FFN, FAB_HIDDEN], 'ffn_up', packedUp),
    makeF32Tensor('blk.0.ffn_down_exps.weight', [FAB_EXPERTS, FAB_HIDDEN, FAB_FFN], 'ffn_down', packedDown),
  ]);

  const targetArch = extractMoEArchitecture(targetModel);
  assert.ok(targetArch, 'fabricated packed model must extract as MoE');
  assert.equal(targetArch.expertsPerLayer, FAB_EXPERTS);
  assert.deepEqual(targetArch.layers[0].expertGateShape, [FAB_FFN, FAB_HIDDEN]);

  const downExpertOffset = FAB_TARGET_EXPERT * FAB_HIDDEN * FAB_FFN;
  return {
    donorModel,
    donorGate,
    donorUp,
    donorDown,
    targetLayerIndex: 0,
    targetExpertIndex: FAB_TARGET_EXPERT,
    targetArch,
    targetExpertDownBase: packedDown.slice(downExpertOffset, downExpertOffset + FAB_HIDDEN * FAB_FFN),
    expectedSigns,
  };
}

test('Phase 0 fix 4: dense donor down extraction reads true columns for every hidden row (incl. rows >= 2048)', async () => {
  const fx = buildFabricatedFixture('aligned');
  const result = await transplantCrossArchExpert({
    donorModel: fx.donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer: fx.targetArch!.layers[0],
    targetExpertIndex: fx.targetExpertIndex,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 1,
    rmsEnergyMatch: false,
  });

  const expectedBytes = FAB_FFN * FAB_HIDDEN * 4;
  assert.equal(result.nextProjectionBytes.gate?.byteLength, expectedBytes);
  assert.equal(result.nextProjectionBytes.up?.byteLength, expectedBytes);
  assert.equal(result.nextProjectionBytes.down?.byteLength, expectedBytes);

  // Identity projection + positive combined dot + alpha=1 => down is exactly the
  // donor down matrix [HIDDEN, FFN], column k taken from donor column k of EVERY
  // hidden row. Wrapped-row extraction would repeat rows h-2048 for h >= 2048
  // (values h*100+k are unique per row, so this fails loudly).
  const down = decodeTensorBytesToFloat32(result.nextProjectionBytes.down!, 'F32', FAB_HIDDEN * FAB_FFN);
  assertAllFinite(down, 'fabricated transplant down');
  assertFloat32Exact(down, fx.donorDown, 'dense donor down columns (all hidden rows)');

  const gate = decodeTensorBytesToFloat32(result.nextProjectionBytes.gate!, 'F32', FAB_FFN * FAB_HIDDEN);
  const up = decodeTensorBytesToFloat32(result.nextProjectionBytes.up!, 'F32', FAB_FFN * FAB_HIDDEN);
  assertFloat32Exact(gate, fx.donorGate, 'fabricated transplant gate');
  assertFloat32Exact(up, fx.donorUp, 'fabricated transplant up');

  // Result must differ from the pre-transplant target down slice (constant 777).
  assert.notEqual(
    await sha256Hex(result.nextProjectionBytes.down!),
    await sha256Hex(f32Bytes(fx.targetExpertDownBase)),
  );
});

test('Phase 0 fix 5: SwiGLU sign alignment uses up-only dot to flip (up, down) while keeping gate unnegated', async () => {
  const fx = buildFabricatedFixture('coupled');
  const result = await transplantCrossArchExpert({
    donorModel: fx.donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer: fx.targetArch!.layers[0],
    targetExpertIndex: fx.targetExpertIndex,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 1,
    rmsEnergyMatch: false,
  });

  const expectedGate = new Float32Array(FAB_FFN * FAB_HIDDEN);
  const expectedUp = new Float32Array(FAB_FFN * FAB_HIDDEN);
  const expectedDown = new Float32Array(FAB_HIDDEN * FAB_FFN);
  for (let k = 0; k < FAB_FFN; k++) {
    const sign = fx.expectedSigns[k];
    for (let h = 0; h < FAB_HIDDEN; h++) {
      expectedGate[k * FAB_HIDDEN + h] = fx.donorGate[k * FAB_HIDDEN + h];
      expectedUp[k * FAB_HIDDEN + h] = sign * fx.donorUp[k * FAB_HIDDEN + h];
      expectedDown[h * FAB_FFN + k] = sign * fx.donorDown[h * FAB_FFN + k];
    }
  }

  const gate = decodeTensorBytesToFloat32(
    result.nextProjectionBytes.gate!,
    'F32',
    FAB_FFN * FAB_HIDDEN,
  );
  const up = decodeTensorBytesToFloat32(result.nextProjectionBytes.up!, 'F32', FAB_FFN * FAB_HIDDEN);
  const down = decodeTensorBytesToFloat32(result.nextProjectionBytes.down!, 'F32', FAB_HIDDEN * FAB_FFN);
  assertAllFinite(gate, 'coupled-sign gate');
  assertAllFinite(up, 'coupled-sign up');
  assertAllFinite(down, 'coupled-sign down');

  // k<6: up dot < 0 -> up AND down flipped together, gate stays unnegated to preserve SiLU(g·x).
  // k>=6: up dot > 0 -> neither up nor down flipped, gate stays unnegated.
  assertFloat32Exact(gate, expectedGate, 'coupled-sign gate');
  assertFloat32Exact(up, expectedUp, 'coupled-sign up');
  assertFloat32Exact(down, expectedDown, 'coupled-sign down');

  // Fix 6 on this path too: each projection exceeds 64 KiB, so a truncated
  // first-64-KiB digest could not match the full-byte recomputation.
  assert.ok(result.nextProjectionBytes.gate!.byteLength > 64 * 1024);
  const gHash = await sha256Hex(result.nextProjectionBytes.gate!);
  const uHash = await sha256Hex(result.nextProjectionBytes.up!);
  const dHash = await sha256Hex(result.nextProjectionBytes.down!);
  const expectedCombined = await sha256Hex(new TextEncoder().encode(`${gHash}:${uHash}:${dHash}`));
  assert.equal(result.combinedSha256, expectedCombined);
});

// ---------------------------------------------------------------------------
// Fixes 5+6 on the real demo path: inkling (dense) -> qwen (MoE), alpha=1
// ---------------------------------------------------------------------------

test('Phase 0 fixes 5+6 (demo path): inkling->qwen transplant is finite, exact-length, and combinedSha256 hashes FULL bytes', async () => {
  const inkling = await loadDemoModel('inkling_26b_nvfp4');
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const qwenArch = extractMoEArchitecture(qwen)!;

  const result = await transplantCrossArchExpert({
    donorModel: inkling,
    donorLayerIndex: 0,
    donorSlotIndex: 1,
    targetLayer: qwenArch.layers[0],
    targetExpertIndex: 3,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 1,
    rmsEnergyMatch: false,
  });

  const gateBytes = result.nextProjectionBytes.gate!;
  const upBytes = result.nextProjectionBytes.up!;
  const downBytes = result.nextProjectionBytes.down!;
  assert.ok(gateBytes && upBytes && downBytes);
  assert.equal(gateBytes.byteLength, 1_032_192);
  assert.equal(upBytes.byteLength, 1_032_192);
  assert.equal(downBytes.byteLength, 1_032_192);

  const elementCount = qwenArch.layers[0].expertGateShape[0] * qwenArch.layers[0].expertGateShape[1];
  for (const [label, bytes] of [
    ['gate', gateBytes],
    ['up', upBytes],
    ['down', downBytes],
  ] as const) {
    const decoded = decodeTensorBytesToFloat32(bytes, 'NVFP4', elementCount);
    assert.equal(decoded.length, elementCount, `${label}: decoded length`);
    assertAllFinite(decoded, `demo transplant ${label}`);
  }

  // Fix 6: recomputed combined hash uses the FULL projection bytes (>64 KiB each).
  assert.ok(gateBytes.byteLength > 64 * 1024, 'gate bytes must exceed the old 64 KiB hash window');
  const gHash = await sha256Hex(gateBytes);
  const uHash = await sha256Hex(upBytes);
  const dHash = await sha256Hex(downBytes);
  const expectedCombined = await sha256Hex(new TextEncoder().encode(`${gHash}:${uHash}:${dHash}`));
  assert.equal(result.combinedSha256, expectedCombined);

  // And it must NOT equal the old truncated-window digest.
  const gTrunc = await sha256Hex(gateBytes.subarray(0, 65536));
  const uTrunc = await sha256Hex(upBytes.subarray(0, 65536));
  const dTrunc = await sha256Hex(downBytes.subarray(0, 65536));
  const truncatedCombined = await sha256Hex(new TextEncoder().encode(`${gTrunc}:${uTrunc}:${dTrunc}`));
  assert.notEqual(result.combinedSha256, truncatedCombined);
});
