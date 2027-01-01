import test from 'node:test';
import assert from 'node:assert/strict';
import {
  byotPairedActivationsForTensor,
  ByotTelemetryError,
  parseByotTelemetry,
  serializeByotTelemetry,
  type ByotTelemetry,
} from '../../../src/engines/experts/byotTelemetry';
import {
  CrossCovarianceAccumulator,
  randomizedSvd,
  rectangularProcrustes,
  scalableThinSvd,
  svdViaGram,
  symmetricEigh,
  transportTaskVector,
} from '../../../src/engines/translation/procrustesTransport';
import {
  extractMoEArchitecture,
  makeExpertSliceKey,
  resolveValidatedPairedActivations,
  transplantCrossArchExpert,
} from '../../../src/engines/moe/moeEngine';
import {
  commitCrossArchTransplantResult,
  executeBatchCrossArchTransplant,
  runAsyncCrossArchMix,
  type CrossArchLiveOverlaySnapshot,
} from '../../../src/state/useWeightLabStore';
import { createTensorRevisionTracker } from '../../../src/core/editing/patchEditGuard';
import type { CompiledExpertStrategyPlan } from '../../../src/engines/experts/expertStrategy';
import { decodeTensorBytesToFloat32, encodeFloat32ToTensorBytes } from '../../../src/core/formats/quantCodecs';
import type { TensorRecord, UnifiedModel } from '../../../src/core/types';
import { mulberry32 } from '../../../src/core/weightMath';

function gaussianStream(seed: number): () => number {
  const rng = mulberry32(seed);
  return () => {
    const u1 = Math.max(rng(), 1e-12);
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
}

function randomF64(rows: number, cols: number, seed: number): Float64Array {
  const g = gaussianStream(seed);
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < out.length; i++) out[i] = g();
  return out;
}

function matMulF64(A: ArrayLike<number>, rA: number, cA: number, B: ArrayLike<number>, cB: number): Float64Array {
  const out = new Float64Array(rA * cB);
  for (let i = 0; i < rA; i++) {
    const aOff = i * cA;
    const oOff = i * cB;
    for (let k = 0; k < cA; k++) {
      const a = A[aOff + k]!;
      if (a === 0) continue;
      const bOff = k * cB;
      for (let j = 0; j < cB; j++) out[oOff + j]! += a * B[bOff + j]!;
    }
  }
  return out;
}

function swigluForward(
  gate: Float32Array,
  up: Float32Array,
  down: Float32Array,
  x: Float32Array,
  ffnDim: number,
  hiddenDim: number,
): Float64Array {
  const z = new Float64Array(ffnDim);
  for (let i = 0; i < ffnDim; i++) {
    let g = 0;
    let u = 0;
    const off = i * hiddenDim;
    for (let j = 0; j < hiddenDim; j++) {
      g += gate[off + j]! * x[j]!;
      u += up[off + j]! * x[j]!;
    }
    const sig = 1 / (1 + Math.exp(-g));
    z[i] = g * sig * u;
  }
  const y = new Float64Array(hiddenDim);
  for (let h = 0; h < hiddenDim; h++) {
    let acc = 0;
    const off = h * ffnDim;
    for (let i = 0; i < ffnDim; i++) acc += down[off + i]! * z[i]!;
    y[h] = acc;
  }
  return y;
}

function makeInMemoryMoeModel(
  fileName: string,
  arch: string,
  hiddenDim: number,
  ffnDim: number,
  gate: Float32Array,
  up: Float32Array,
  down: Float32Array,
  dtype: 'BF16' | 'F32' = 'F32',
): UnifiedModel {
  const gBytes = encodeFloat32ToTensorBytes(gate, dtype);
  const uBytes = encodeFloat32ToTensorBytes(up, dtype);
  const dBytes = encodeFloat32ToTensorBytes(down, dtype);
  const routerBytes = encodeFloat32ToTensorBytes(new Float32Array(2 * hiddenDim).fill(0.1), 'F32');
  const g2 = new Uint8Array(gBytes.byteLength * 2);
  g2.set(gBytes, 0);
  g2.set(gBytes, gBytes.byteLength);
  const u2 = new Uint8Array(uBytes.byteLength * 2);
  u2.set(uBytes, 0);
  u2.set(uBytes, uBytes.byteLength);
  const d2 = new Uint8Array(dBytes.byteLength * 2);
  d2.set(dBytes, 0);
  d2.set(dBytes, dBytes.byteLength);

  const mkTensor = (
    name: string,
    logicalShape: number[],
    tDtype: string,
    rawBytes: Uint8Array,
    role: string,
  ): TensorRecord => ({
    name,
    dtype: tDtype,
    physicalShape: [...logicalShape].reverse(),
    logicalShape,
    elementCount: logicalShape.reduce((a, b) => a * b, 1),
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: rawBytes.byteLength,
    rawBytes,
    layerIndex: 0,
    role,
    group: 'blk.0',
    isRawOnly: false,
    source: undefined,
  });

  const tensors: TensorRecord[] = [
    mkTensor('blk.0.ffn_gate_inp.weight', [2, hiddenDim], 'F32', routerBytes, 'router'),
    mkTensor('blk.0.ffn_gate_exps.weight', [2, ffnDim, hiddenDim], dtype, g2, 'ffn_gate'),
    mkTensor('blk.0.ffn_up_exps.weight', [2, ffnDim, hiddenDim], dtype, u2, 'ffn_up'),
    mkTensor('blk.0.ffn_down_exps.weight', [2, hiddenDim, ffnDim], dtype, d2, 'ffn_down'),
  ];

  return {
    id: arch,
    fileName,
    format: 'safetensors',
    formatVersion: 'SafeTensors (calibrated alignment test fixture)',
    byteSize: tensors.reduce((s, t) => s + t.byteLength, 0),
    totalParams: tensors.reduce((s, t) => s + t.elementCount, 0),
    arch,
    alignment: 32,
    endianness: 'le',
    isReadOnly: false,
    warnings: [],
    layoutFlags: [],
    metadata: [],
    tensors,
    byteMapSegments: [],
    graph: { nodes: [], edges: [] },
  };
}

test('scalable SVD & symmetricEigh exceed 256 cap (320x300 exact + 7168x2048 & 3584x2048 Procrustes)', () => {
  // 1. Exact symmetricEigh and svdViaGram above JACOBI_EIGH_MAX_DIM (256).
  const C300 = randomF64(320, 300, 101);
  const svd300 = svdViaGram(C300, 320, 300);
  assert.equal(svd300.k, 300);
  let reconErrSq = 0;
  let normSq = 0;
  for (let i = 0; i < 320; i++) {
    for (let j = 0; j < 300; j++) {
      let acc = 0;
      for (let l = 0; l < 300; l++) acc += svd300.U[i * 300 + l]! * svd300.S[l]! * svd300.Vt[l * 300 + j]!;
      const diff = acc - C300[i * 300 + j]!;
      reconErrSq += diff * diff;
      normSq += C300[i * 300 + j]! * C300[i * 300 + j]!;
    }
  }
  assert.ok(Math.sqrt(reconErrSq / normSq) < 1e-8, '320x300 exact svdViaGram reconstruction failed');

  // 2. Randomized SVD on 3584x2048 low-rank matrix without RangeError.
  const u3584 = randomF64(3584, 16, 201);
  const v2048 = randomF64(16, 2048, 202);
  const C3584 = matMulF64(u3584, 3584, 16, v2048, 2048);
  const rSvd = randomizedSvd(C3584, 3584, 2048, { targetRank: 16, oversampling: 8, powerIterations: 1 });
  assert.equal(rSvd.k, 16);
  assert.ok(rSvd.S[0]! > 0);

  // 3. rectangularProcrustes on 7168x2048 (Kimi H=7168 -> Qwen3.6 H=2048) and 3584x2048 (Kimi L=3584 -> Qwen3.6 H=2048).
  for (const [dSrc, dTgt, seed] of [
    [7168, 2048, 301],
    [3584, 2048, 401],
  ] as const) {
    const tokens = 24;
    const srcAct = Float32Array.from(randomF64(tokens, dSrc, seed));
    const tgtAct = Float32Array.from(randomF64(tokens, dTgt, seed + 1));
    const res = rectangularProcrustes(srcAct, tgtAct, tokens, dSrc, dTgt);
    assert.equal(res.T.length, dSrc * dTgt);
    assert.ok(Number.isFinite(res.residual));
    assert.ok(
      res.orthogonalityError < 1e-6,
      `${dSrc}x${dTgt} orthogonalityError=${res.orthogonalityError} exceeded 1e-6`,
    );
  }

  // 4. scalableThinSvd alias also handles >256 without throwing.
  const sym = new Float64Array(260 * 260);
  for (let i = 0; i < 260; i++) sym[i * 260 + i] = 260 - i;
  const eigh260 = symmetricEigh(sym, 260);
  assert.ok(Math.abs(eigh260.values[0]! - 260) < 1e-9);
  assert.ok(Math.abs(eigh260.values[259]! - 1) < 1e-9);
  const svdRand = scalableThinSvd(C3584, 3584, 2048, { svdMode: 'randomized', targetRank: 16, oversampling: 8, powerIterations: 1 });
  assert.equal(svdRand.k, 16);
});

test('whitened Procrustes works on anisotropic shrinking data, streaming accumulator matches dense, and cca / negative ridge are rejected', () => {
  const tokens = 96;
  const dSrc = 48;
  const dTgt = 24;
  // Build strongly anisotropic source activations (heavy channel scaling).
  const rawSrc = randomF64(tokens, dSrc, 501);
  const srcAct = new Float32Array(tokens * dSrc);
  for (let tok = 0; tok < tokens; tok++) {
    for (let j = 0; j < dSrc; j++) {
      const scale = j < 8 ? 8.0 : j < 24 ? 1.0 : 0.15;
      srcAct[tok * dSrc + j] = rawSrc[tok * dSrc + j]! * scale;
    }
  }
  const trueMap = randomF64(dSrc, dTgt, 502);
  const tgtAct = new Float32Array(tokens * dTgt);
  for (let tok = 0; tok < tokens; tok++) {
    for (let j = 0; j < dTgt; j++) {
      let acc = 0;
      for (let i = 0; i < dSrc; i++) acc += srcAct[tok * dSrc + i]! * trueMap[i * dTgt + j]!;
      tgtAct[tok * dTgt + j] = acc;
    }
  }

  const orthRes = rectangularProcrustes(srcAct, tgtAct, tokens, dSrc, dTgt, { mode: 'orthogonal' });
  const whitenedRes = rectangularProcrustes(srcAct, tgtAct, tokens, dSrc, dTgt, { mode: 'whitened' });

  assert.ok(orthRes.orthogonalityError < 1e-6);
  assert.ok(whitenedRes.orthogonalityError < 1e-6);
  assert.ok(Number.isFinite(whitenedRes.residual));

  // C++/TS parity: 'cca' must be explicitly rejected rather than falling back to 'orthogonal'.
  assert.throws(
    () => rectangularProcrustes(srcAct, tgtAct, tokens, dSrc, dTgt, { mode: 'cca' as never }),
    /cca.*not supported/i,
  );
  // C++/TS parity: negative ridge (< 0) and non-finite ridge must be rejected.
  assert.throws(
    () => rectangularProcrustes(srcAct, tgtAct, tokens, dSrc, dTgt, { mode: 'whitened', ridge: -1e-4 }),
    /ridge must be/i,
  );
  assert.throws(
    () => rectangularProcrustes(srcAct, tgtAct, tokens, dSrc, dTgt, { mode: 'whitened', ridge: Number.NaN }),
    /ridge must be/i,
  );

  // Streaming CrossCovarianceAccumulator matches single-shot cross-covariance.
  const singleShotAcc = new CrossCovarianceAccumulator(dSrc, dTgt);
  singleShotAcc.addBatch(srcAct, tgtAct, tokens);
  const singleShot = singleShotAcc.solveProcrustes();

  const acc = new CrossCovarianceAccumulator(dSrc, dTgt);
  acc.addBatch(srcAct.subarray(0, 32 * dSrc), tgtAct.subarray(0, 32 * dTgt), 32);
  acc.addBatch(srcAct.subarray(32 * dSrc), tgtAct.subarray(32 * dTgt), 64);
  assert.equal(acc.tokenCount, 96);
  const streamed = acc.solveProcrustes();
  assert.ok(streamed.orthogonalityError < 1e-6);
  let maxDiff = 0;
  for (let i = 0; i < streamed.T.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(streamed.T[i]! - singleShot.T[i]!));
  }
  assert.ok(maxDiff < 1e-9, `Streamed Procrustes differed from single-shot accumulator by ${maxDiff}`);
});

test('ByotPairedActivations validates authentic paired source/target matrices and fails closed on invalid inputs', () => {
  const valid: ByotTelemetry = {
    version: 1,
    kind: 'weightlab-byot',
    source: 'real-checkpoint-probe',
    pairedActivations: {
      tensorName: 'model.layers.0.mlp',
      sourceSamples: [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
      ],
      targetSamples: [
        [0.5, 1.5],
        [2.5, 3.5],
      ],
      sourceCheckpoint: 'moonshotai/Kimi-K3.1-Pro',
      targetCheckpoint: 'Qwen/Qwen3.6-35B-A3B',
      calibrationDataset: 'wikitext-2-raw-v1',
      layerIndex: 0,
      tokenCount: 2,
    },
  };

  const serialized = serializeByotTelemetry(valid);
  const parsed = parseByotTelemetry(serialized);
  assert.deepEqual(parsed, valid);

  const decoded = byotPairedActivationsForTensor(parsed, 'model.layers.0.mlp');
  assert.ok(decoded !== null);
  assert.equal(decoded.tokens, 2);
  assert.equal(decoded.dSrc, 4);
  assert.equal(decoded.dTgt, 2);
  assert.equal(decoded.calibrationDataset, 'wikitext-2-raw-v1');

  // Missing targetSamples -> fail closed.
  assert.throws(
    () =>
      parseByotTelemetry({
        version: 1,
        kind: 'weightlab-byot',
        pairedActivations: {
          tensorName: 'model.layers.0.mlp',
          sourceSamples: [[1, 2]],
        },
      }),
    ByotTelemetryError,
  );

  // Mismatched token counts -> fail closed.
  assert.throws(
    () =>
      parseByotTelemetry({
        version: 1,
        kind: 'weightlab-byot',
        pairedActivations: {
          tensorName: 'model.layers.0.mlp',
          sourceSamples: [[1, 2], [3, 4]],
          targetSamples: [[1]],
        },
      }),
    ByotTelemetryError,
  );

  // Non-finite value -> fail closed.
  assert.throws(
    () =>
      parseByotTelemetry({
        version: 1,
        kind: 'weightlab-byot',
        pairedActivations: {
          tensorName: 'model.layers.0.mlp',
          sourceSamples: [[1, Number.NaN]],
          targetSamples: [[1]],
        },
      }),
    ByotTelemetryError,
  );
});

test('transplantCrossArchExpert executes calibrated_procrustes_hungarian with coupled SwiGLU permutation and fails closed without paired BYOT', async () => {
  const srcH = 32;
  const tgtH = 16;
  const ffn = 12;
  const tokens = 64;

  // Build an exact semi-orthogonal map T_true [32 x 16] with T_true^T T_true = I_16.
  const raw = randomF64(srcH, tgtH, 701);
  // Orthonormalize columns of raw via Gram-Schmidt.
  const Ttrue = new Float64Array(srcH * tgtH);
  const cols: Float64Array[] = [];
  for (let j = 0; j < tgtH; j++) {
    const v = new Float64Array(srcH);
    for (let i = 0; i < srcH; i++) v[i] = raw[i * tgtH + j]!;
    for (let pass = 0; pass < 2; pass++) {
      for (const b of cols) {
        let dot = 0;
        for (let i = 0; i < srcH; i++) dot += v[i]! * b[i]!;
        for (let i = 0; i < srcH; i++) v[i]! -= dot * b[i]!;
      }
    }
    let n2 = 0;
    for (let i = 0; i < srcH; i++) n2 += v[i]! * v[i]!;
    const n = Math.sqrt(n2);
    for (let i = 0; i < srcH; i++) {
      v[i]! /= n;
      Ttrue[i * tgtH + j] = v[i]!;
    }
    cols.push(v);
  }

  // Target weights [ffn x tgtH] and [tgtH x ffn], embedded into source coordinates
  // with a non-trivial neuron permutation so Hungarian must recover the permutation.
  const tgtGate = Float32Array.from(randomF64(ffn, tgtH, 702), (x) => x * 0.25);
  const tgtUp = Float32Array.from(randomF64(ffn, tgtH, 703), (x) => x * 0.25);
  const tgtDown = Float32Array.from(randomF64(tgtH, ffn, 704), (x) => x * 0.25);

  const perm = [5, 11, 2, 8, 0, 9, 4, 1, 10, 3, 7, 6];
  // Donor weights live in source coords: W_src_gate[s] = W_tgt_gate[perm[s]] @ Ttrue^T
  const srcGate = new Float32Array(ffn * srcH);
  const srcUp = new Float32Array(ffn * srcH);
  const srcDown = new Float32Array(srcH * ffn);
  for (let s = 0; s < ffn; s++) {
    const t = perm[s]!;
    for (let i = 0; i < srcH; i++) {
      let g = 0;
      let u = 0;
      let d = 0;
      for (let j = 0; j < tgtH; j++) {
        g += tgtGate[t * tgtH + j]! * Ttrue[i * tgtH + j]!;
        u += tgtUp[t * tgtH + j]! * Ttrue[i * tgtH + j]!;
        d += Ttrue[i * tgtH + j]! * tgtDown[j * ffn + t]!;
      }
      srcGate[s * srcH + i] = g;
      srcUp[s * srcH + i] = u;
      srcDown[i * ffn + s] = d;
    }
  }

  // Paired activations living on the shared subspace: h_src = h_tgt @ Ttrue^T -> h_tgt = h_src @ Ttrue.
  const tgtAct = Float32Array.from(randomF64(tokens, tgtH, 705));
  const srcAct = new Float32Array(tokens * srcH);
  for (let tok = 0; tok < tokens; tok++) {
    for (let i = 0; i < srcH; i++) {
      let acc = 0;
      for (let j = 0; j < tgtH; j++) acc += tgtAct[tok * tgtH + j]! * Ttrue[i * tgtH + j]!;
      srcAct[tok * srcH + i] = acc;
    }
  }

  const donorModel = makeInMemoryMoeModel('donor.safetensors', 'donor-moe', srcH, ffn, srcGate, srcUp, srcDown, 'BF16');
  const targetModel = makeInMemoryMoeModel('target.safetensors', 'qwen36-moe', tgtH, ffn, tgtGate, tgtUp, tgtDown, 'BF16');
  const targetArch = extractMoEArchitecture(targetModel)!;
  const targetLayer = targetArch.layers[0]!;

  // 1. Fail closed when BYOT paired activations are missing.
  await assert.rejects(
    () =>
      transplantCrossArchExpert({
        donorModel,
        donorLayerIndex: 0,
        donorSlotIndex: 0,
        targetLayer,
        targetExpertIndex: 0,
        alignmentMethod: 'calibrated_procrustes_hungarian',
        blendAlpha: 1.0,
      }),
    /paired source and target BYOT activations/i,
  );

  // 2. Fail closed when widths are mismatched.
  await assert.rejects(
    () =>
      transplantCrossArchExpert({
        donorModel,
        donorLayerIndex: 0,
        donorSlotIndex: 0,
        targetLayer,
        targetExpertIndex: 0,
        alignmentMethod: 'calibrated_procrustes_hungarian',
        blendAlpha: 1.0,
        pairedActivations: {
          srcAct: new Float32Array(tokens * (srcH - 2)),
          tgtAct,
          tokens,
          dSrc: srcH - 2,
          dTgt: tgtH,
        },
      }),
    /does not match donor hidden width/i,
  );

  // 3. Fail closed on non-finite activation values.
  const badSrc = new Float32Array(srcAct);
  badSrc[3] = Number.POSITIVE_INFINITY;
  await assert.rejects(
    () =>
      transplantCrossArchExpert({
        donorModel,
        donorLayerIndex: 0,
        donorSlotIndex: 0,
        targetLayer,
        targetExpertIndex: 0,
        alignmentMethod: 'calibrated_procrustes_hungarian',
        blendAlpha: 1.0,
        pairedActivations: { srcAct: badSrc, tgtAct, tokens, dSrc: srcH, dTgt: tgtH },
      }),
    /non-finite/i,
  );

  // 4. Execute calibrated_procrustes_hungarian with valid BYOT telemetry envelope.
  const sourceSamples: number[][] = [];
  const targetSamples: number[][] = [];
  for (let tok = 0; tok < tokens; tok++) {
    sourceSamples.push(Array.from(srcAct.subarray(tok * srcH, (tok + 1) * srcH)));
    targetSamples.push(Array.from(tgtAct.subarray(tok * tgtH, (tok + 1) * tgtH)));
  }
  const byot = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    source: 'unit-test-authentic-pair',
    pairedActivations: {
      tensorName: 'model.layers.0.mlp',
      sourceSamples,
      targetSamples,
      sourceCheckpoint: 'donor-moe',
      targetCheckpoint: 'qwen36-moe',
      calibrationDataset: 'wikitext-2-raw-v1',
      layerIndex: 0,
      tokenCount: tokens,
    },
  });

  const calRes = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    alignmentMethod: 'calibrated_procrustes_hungarian',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    byotTelemetry: byot,
    transportMode: 'orthogonal',
  });

  const legacyRes = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
  });

  // Verify receipt metadata and exact native target shape/dtype.
  assert.equal(calRes.alignmentReceipt.basisCorrespondence, 'verified_calibrated_procrustes_hungarian');
  assert.equal(calRes.alignmentReceipt.calibrationDataset, 'wikitext-2-raw-v1');
  assert.equal(calRes.alignmentReceipt.targetDtype, 'BF16');
  assert.deepEqual(calRes.alignmentReceipt.targetShapes.gate, [ffn, tgtH]);
  assert.deepEqual(calRes.alignmentReceipt.targetShapes.up, [ffn, tgtH]);
  assert.deepEqual(calRes.alignmentReceipt.targetShapes.down, [tgtH, ffn]);
  assert.ok((calRes.alignmentReceipt.orthogonalityError ?? 1) < 1e-6);
  assert.ok((calRes.alignmentReceipt.alignmentResidual ?? 1) < 1e-5);
  assert.match(calRes.alignmentReceipt.tensorSha256.gate, /^[0-9a-f]{64}$/);
  assert.match(calRes.alignmentReceipt.tensorSha256.up, /^[0-9a-f]{64}$/);
  assert.match(calRes.alignmentReceipt.tensorSha256.down, /^[0-9a-f]{64}$/);
  assert.equal(calRes.alignmentReceipt.tensorSha256.combined, calRes.combinedSha256);

  // Verify functional SwiGLU accuracy on probe input: calibrated must vastly beat legacy 4-tap stride fold.
  const calGate = decodeTensorBytesToFloat32(calRes.nextProjectionBytes.gate!, 'BF16', ffn * tgtH);
  const calUp = decodeTensorBytesToFloat32(calRes.nextProjectionBytes.up!, 'BF16', ffn * tgtH);
  const calDown = decodeTensorBytesToFloat32(calRes.nextProjectionBytes.down!, 'BF16', tgtH * ffn);

  const legGate = decodeTensorBytesToFloat32(legacyRes.nextProjectionBytes.gate!, 'BF16', ffn * tgtH);
  const legUp = decodeTensorBytesToFloat32(legacyRes.nextProjectionBytes.up!, 'BF16', ffn * tgtH);
  const legDown = decodeTensorBytesToFloat32(legacyRes.nextProjectionBytes.down!, 'BF16', tgtH * ffn);

  const probeX = Float32Array.from(randomF64(1, tgtH, 709));
  const yRef = swigluForward(tgtGate, tgtUp, tgtDown, probeX, ffn, tgtH);
  const yCal = swigluForward(calGate, calUp, calDown, probeX, ffn, tgtH);
  const yLeg = swigluForward(legGate, legUp, legDown, probeX, ffn, tgtH);

  const relL2 = (a: Float64Array, b: Float64Array) => {
    let num = 0;
    let den = 0;
    for (let i = 0; i < a.length; i++) {
      const d = a[i]! - b[i]!;
      num += d * d;
      den += b[i]! * b[i]!;
    }
    return Math.sqrt(num / den);
  };

  const calErr = relL2(yCal, yRef);
  const legErr = relL2(yLeg, yRef);
  assert.ok(calErr < 0.05, `Calibrated SwiGLU relative L2 error too high: ${calErr}`);
  assert.ok(calErr < legErr * 0.1, `Calibrated (${calErr}) should vastly outperform legacy stride fold (${legErr})`);
});

test('refuses verified_calibrated_procrustes_hungarian for all-zero and zero-rank paired samples in whitened mode', async () => {
  const srcH = 32;
  const tgtH = 16;
  const ffn = 8;

  const srcGate = Float32Array.from(randomF64(ffn, srcH, 801), (x) => x * 0.25);
  const srcUp = Float32Array.from(randomF64(ffn, srcH, 802), (x) => x * 0.25);
  const srcDown = Float32Array.from(randomF64(srcH, ffn, 803), (x) => x * 0.25);
  const tgtGate = Float32Array.from(randomF64(ffn, tgtH, 804), (x) => x * 0.25);
  const tgtUp = Float32Array.from(randomF64(ffn, tgtH, 805), (x) => x * 0.25);
  const tgtDown = Float32Array.from(randomF64(tgtH, ffn, 806), (x) => x * 0.25);

  const donorModel = makeInMemoryMoeModel('zero-donor.safetensors', 'donor-moe', srcH, ffn, srcGate, srcUp, srcDown, 'F32');
  const targetModel = makeInMemoryMoeModel('zero-target.safetensors', 'qwen36-moe', tgtH, ffn, tgtGate, tgtUp, tgtDown, 'F32');
  const targetArch = extractMoEArchitecture(targetModel)!;
  const targetLayer = targetArch.layers[0]!;

  // 1. Single all-zero paired sample in whitened mode (low-rank QR path: tokens=1 < min(32, 16)).
  const zeroSrc1 = new Float32Array(srcH);
  const zeroTgt1 = new Float32Array(tgtH);
  const zeroFit1 = rectangularProcrustes(zeroSrc1, zeroTgt1, 1, srcH, tgtH, { mode: 'whitened' });
  assert.equal(zeroFit1.rankUsed, 0);

  const zeroByot = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    source: 'degenerate-zero-probe',
    pairedActivations: {
      tensorName: 'model.layers.0.mlp',
      sourceSamples: [Array(srcH).fill(0)],
      targetSamples: [Array(tgtH).fill(0)],
      sourceCheckpoint: 'donor-moe',
      targetCheckpoint: 'qwen36-moe',
      calibrationDataset: 'empty-zero-sample',
      layerIndex: 0,
      tokenCount: 1,
    },
  });

  const zeroRes = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    alignmentMethod: 'calibrated_procrustes_hungarian',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    byotTelemetry: zeroByot,
    transportMode: 'whitened',
  });

  assert.equal(zeroRes.alignmentReceipt.rankUsed, 0);
  assert.equal(zeroRes.alignmentReceipt.basisCorrespondence, 'unverified_degenerate_calibration');
  assert.ok(
    !zeroRes.alignmentReceipt.basisCorrespondence.startsWith('verified_'),
    `Zero-rank calibration must never receive verified_* status, got ${zeroRes.alignmentReceipt.basisCorrespondence}`,
  );
  assert.ok(
    typeof zeroRes.alignmentReceipt.verificationRefusalReason === 'string' &&
      zeroRes.alignmentReceipt.verificationRefusalReason.length > 0,
    'Receipt must include verificationRefusalReason for degenerate calibration',
  );

  // 2. Dense-path all-zero paired samples (tokens >= min(srcH, tgtH)) in whitened & orthogonal modes.
  const denseTokens = 20;
  const zeroSrcDense = new Float32Array(denseTokens * srcH);
  const zeroTgtDense = new Float32Array(denseTokens * tgtH);
  assert.equal(rectangularProcrustes(zeroSrcDense, zeroTgtDense, denseTokens, srcH, tgtH, { mode: 'whitened' }).rankUsed, 0);
  assert.equal(rectangularProcrustes(zeroSrcDense, zeroTgtDense, denseTokens, srcH, tgtH, { mode: 'orthogonal' }).rankUsed, 0);

  const denseZeroRes = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    alignmentMethod: 'calibrated_procrustes_hungarian',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    pairedActivations: {
      srcAct: zeroSrcDense,
      tgtAct: zeroTgtDense,
      tokens: denseTokens,
      dSrc: srcH,
      dTgt: tgtH,
      calibrationDataset: 'dense-all-zero',
    },
    transportMode: 'whitened',
  });
  assert.equal(denseZeroRes.alignmentReceipt.rankUsed, 0);
  assert.equal(denseZeroRes.alignmentReceipt.basisCorrespondence, 'unverified_degenerate_calibration');

  // 3. Non-zero but orthogonal/uncorrelated paired activations whose cross-covariance is identically zero (rank 0).
  const orthSrc = new Float32Array(2 * srcH);
  const orthTgt = new Float32Array(2 * tgtH);
  orthSrc[0] = 1.0; // token 0 active in source only
  orthTgt[tgtH] = 1.0; // token 1 active in target only -> H_src^T H_tgt = 0
  const zeroCrossRes = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    alignmentMethod: 'calibrated_procrustes_hungarian',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    pairedActivations: {
      srcAct: orthSrc,
      tgtAct: orthTgt,
      tokens: 2,
      dSrc: srcH,
      dTgt: tgtH,
      calibrationDataset: 'zero-cross-covariance',
    },
    transportMode: 'whitened',
  });
  assert.equal(zeroCrossRes.alignmentReceipt.rankUsed, 0);
  assert.equal(zeroCrossRes.alignmentReceipt.basisCorrespondence, 'unverified_degenerate_calibration');

  // 4. Valid input activations paired with all-zero output activations must also refuse verification.
  const validSrc = Float32Array.from(randomF64(4, srcH, 811));
  const validTgt = Float32Array.from(randomF64(4, tgtH, 812));
  const zeroOutRes = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    alignmentMethod: 'calibrated_procrustes_hungarian',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    pairedActivations: {
      srcAct: validSrc,
      tgtAct: validTgt,
      srcOutAct: new Float32Array(4 * srcH),
      tgtOutAct: new Float32Array(4 * tgtH),
      tokens: 4,
      dSrc: srcH,
      dTgt: tgtH,
      calibrationDataset: 'zero-output-activations',
    },
    transportMode: 'whitened',
  });
  assert.equal(zeroOutRes.alignmentReceipt.outputRankUsed, 0);
  assert.equal(zeroOutRes.alignmentReceipt.basisCorrespondence, 'unverified_degenerate_calibration');
});

test('commitCrossArchTransplantResult blocks unverified degenerate calibration from mutating editable overlays', async () => {
  const srcH = 12;
  const tgtH = 8;
  const ffnDim = 4;

  const donorGate = Float32Array.from(randomF64(ffnDim, srcH, 901), (x) => x * 0.25);
  const donorUp = Float32Array.from(randomF64(ffnDim, srcH, 902), (x) => x * 0.25);
  const donorDown = Float32Array.from(randomF64(srcH, ffnDim, 903), (x) => x * 0.25);
  const donorModel = makeInMemoryMoeModel('store-gate-donor.safetensors', 'donor-moe', srcH, ffnDim, donorGate, donorUp, donorDown, 'F32');

  const tgtGate = Float32Array.from(randomF64(ffnDim, tgtH, 904), (x) => x * 0.25);
  const tgtUp = Float32Array.from(randomF64(ffnDim, tgtH, 905), (x) => x * 0.25);
  const tgtDown = Float32Array.from(randomF64(tgtH, ffnDim, 906), (x) => x * 0.25);
  const targetModel = makeInMemoryMoeModel('store-gate-target.safetensors', 'qwen36-moe', tgtH, ffnDim, tgtGate, tgtUp, tgtDown, 'F32');
  const arch = extractMoEArchitecture(targetModel);
  assert.ok(arch && arch.layers.length === 1);
  const targetLayer = arch.layers[0]!;

  // Run transplantCrossArchExpert with degenerate all-zero paired activations.
  const degenerateResult = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    alignmentMethod: 'calibrated_procrustes_hungarian',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    pairedActivations: {
      srcAct: new Float32Array(2 * srcH),
      tgtAct: new Float32Array(2 * tgtH),
      tokens: 2,
      dSrc: srcH,
      dTgt: tgtH,
      calibrationDataset: 'degenerate-store-gate-test',
    },
    transportMode: 'whitened',
  });
  assert.equal(degenerateResult.alignmentReceipt.basisCorrespondence, 'unverified_degenerate_calibration');

  const sentinelOverlay = new Uint8Array([1, 2, 3, 4]);
  let overlays = new Map<string, Uint8Array>([['sentinel::0', sentinelOverlay]]);
  let modified = new Map();
  let diffs = new Map();
  let transfers: Parameters<typeof commitCrossArchTransplantResult>[0]['moeTransfers'] = [];
  let hydrationRev = 0;
  let wmapValidationClears = 0;
  let journalCalls = 0;
  const toasts: Array<{ kind: 'info' | 'success' | 'warn' | 'error'; text: string }> = [];

  const blocked = await commitCrossArchTransplantResult({
    donorModel,
    targetLayer,
    options: {
      donorLayerIndex: 0,
      donorSlotIndex: 0,
      targetLayerIndex: 0,
      targetExpertIndex: 0,
      alignmentMethod: 'calibrated_procrustes_hungarian',
      blendAlpha: 1.0,
    },
    result: degenerateResult,
    expertSliceOverlays: overlays,
    layerBinaryOverrides: new Map(),
    rawOverlays: new Map(),
    modifiedExperts: modified,
    expertBinaryDiffs: diffs,
    moeTransfers: transfers,
    seq: 1,
    setExpertSliceOverlays: (next) => {
      overlays = next;
    },
    setModifiedExperts: (updater) => {
      modified = updater(modified);
    },
    setExpertBinaryDiffs: (updater) => {
      diffs = updater(diffs);
    },
    setMoeTransfers: (next) => {
      transfers = next;
    },
    setLastMoeWmapValidation: () => {
      wmapValidationClears++;
    },
    setHydrationRevision: (updater) => {
      hydrationRev = updater(hydrationRev);
    },
    pushJournal: () => {
      journalCalls++;
    },
    showToast: (kind, text) => {
      toasts.push({ kind, text });
    },
  });

  // Must refuse and leave every mutable store state untouched.
  assert.equal(blocked, null);
  assert.equal(overlays.size, 1);
  assert.deepEqual(overlays.get('sentinel::0'), sentinelOverlay);
  assert.equal(modified.size, 0);
  assert.equal(diffs.size, 0);
  assert.equal(transfers.length, 0);
  assert.equal(hydrationRev, 0);
  assert.equal(wmapValidationClears, 0);
  assert.equal(journalCalls, 0);
  assert.equal(toasts.length, 1);
  assert.equal(toasts[0]!.kind, 'error');
  assert.ok(!toasts.some((t) => t.kind === 'success'));
  assert.match(toasts[0]!.text, /Refused unverified cross-arch mix/i);
  assert.match(toasts[0]!.text, /Editable overlays were not modified/i);

  // Control: verified calibrated output MUST still apply cleanly and emit a success toast.
  const validResult = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    alignmentMethod: 'calibrated_procrustes_hungarian',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    pairedActivations: {
      srcAct: Float32Array.from(randomF64(6, srcH, 911)),
      tgtAct: Float32Array.from(randomF64(6, tgtH, 912)),
      tokens: 6,
      dSrc: srcH,
      dTgt: tgtH,
      calibrationDataset: 'verified-store-gate-control',
    },
    transportMode: 'whitened',
  });
  assert.equal(validResult.alignmentReceipt.basisCorrespondence, 'verified_calibrated_procrustes_hungarian');

  const applied = await commitCrossArchTransplantResult({
    donorModel,
    targetLayer,
    options: {
      donorLayerIndex: 0,
      donorSlotIndex: 0,
      targetLayerIndex: 0,
      targetExpertIndex: 0,
      alignmentMethod: 'calibrated_procrustes_hungarian',
      blendAlpha: 1.0,
    },
    result: validResult,
    expertSliceOverlays: overlays,
    layerBinaryOverrides: new Map(),
    rawOverlays: new Map(),
    modifiedExperts: modified,
    expertBinaryDiffs: diffs,
    moeTransfers: transfers,
    seq: 2,
    setExpertSliceOverlays: (next) => {
      overlays = next;
    },
    setModifiedExperts: (updater) => {
      modified = updater(modified);
    },
    setExpertBinaryDiffs: (updater) => {
      diffs = updater(diffs);
    },
    setMoeTransfers: (next) => {
      transfers = next;
    },
    setLastMoeWmapValidation: () => {
      wmapValidationClears++;
    },
    setHydrationRevision: (updater) => {
      hydrationRev = updater(hydrationRev);
    },
    pushJournal: () => {
      journalCalls++;
    },
    showToast: (kind, text) => {
      toasts.push({ kind, text });
    },
  });

  assert.ok(applied !== null && !applied.aborted);
  assert.equal(applied.transfer.validated, true);
  assert.equal(overlays.size, 4); // sentinel + gate/up/down expert slices
  assert.equal(modified.size, 1);
  assert.equal(transfers.length, 1);
  assert.equal(hydrationRev, 1);
  assert.equal(journalCalls, 1);
  assert.equal(toasts[toasts.length - 1]!.kind, 'success');
});

test('srcFfnRows = 16384 with identity permutation completes cleanly without allocating an N x N matrix', async () => {
  const srcFfnRows = 16384;
  const srcH = 4;
  const tgtH = 4;

  // 1. Direct transportTaskVector check with 'identity' and Int32Array sparse permutation.
  const tauA = new Float32Array(srcFfnRows * srcH);
  for (let i = 0; i < tauA.length; i++) tauA[i] = ((i % 29) - 14) * 0.05;
  const Tin = new Float64Array([
    0, 1, 0, 0,
    1, 0, 0, 0,
    0, 0, 0, 1,
    0, 0, 1, 0,
  ]);
  const idPerm = new Int32Array(srcFfnRows);
  for (let i = 0; i < srcFfnRows; i++) idPerm[i] = i;

  const outDirect = transportTaskVector(tauA, srcFfnRows, srcH, Tin, 'identity');
  const outSparse = transportTaskVector(tauA, srcFfnRows, srcH, Tin, idPerm);
  assert.equal(outDirect.length, srcFfnRows * tgtH);
  assert.equal(outSparse.length, srcFfnRows * tgtH);
  for (let i = 0; i < 64; i++) {
    assert.equal(outDirect[i], outSparse[i]);
  }
  // Verify swap permutation applied by Tin on row 0: [tauA[1], tauA[0], tauA[3], tauA[2]].
  assert.ok(Math.abs(outDirect[0]! - tauA[1]!) < 1e-6);
  assert.ok(Math.abs(outDirect[1]! - tauA[0]!) < 1e-6);

  // 2. End-to-end transplantCrossArchExpert with srcFfnRows = 16384 (2.15 GB if dense N x N were allocated!).
  const gate = new Float32Array(srcFfnRows * srcH);
  const up = new Float32Array(srcFfnRows * srcH);
  const down = new Float32Array(srcH * srcFfnRows);
  for (let i = 0; i < gate.length; i++) {
    gate[i] = ((i % 19) - 9) * 0.02;
    up[i] = ((i % 23) - 11) * 0.02;
    down[i] = ((i % 17) - 8) * 0.02;
  }
  const donorModel = makeInMemoryMoeModel('donor-16k.safetensors', 'donor-16k', srcH, srcFfnRows, gate, up, down, 'F32');
  const targetModel = makeInMemoryMoeModel('target-16k.safetensors', 'target-16k', tgtH, srcFfnRows, gate, up, down, 'F32');
  const targetLayer = extractMoEArchitecture(targetModel)!.layers[0]!;

  const srcAct = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
  const tgtAct = new Float32Array([
    0, 1, 0, 0,
    1, 0, 0, 0,
    0, 0, 0, 1,
    0, 0, 1, 0,
  ]);

  const res = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    targetModel,
    alignmentMethod: 'calibrated_procrustes_hungarian',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    neuronMatching: 'identity',
    pairedActivations: {
      srcAct,
      tgtAct,
      tokens: 4,
      dSrc: srcH,
      dTgt: tgtH,
      layerIndex: 0,
      sourceCheckpoint: 'donor-16k',
      targetCheckpoint: 'target-16k',
      calibrationDataset: '16k-identity-oom-regression',
    },
  });
  assert.equal(res.alignmentReceipt.basisCorrespondence, 'verified_calibrated_procrustes_hungarian');
  assert.equal(res.alignmentReceipt.matchedNeurons, srcFfnRows);
  assert.deepEqual(res.alignmentReceipt.targetShapes.gate, [srcFfnRows, tgtH]);
});

test('resolveValidatedPairedActivations rejects mismatched layerIndex and source/target checkpoint IDs', async () => {
  const srcH = 4;
  const tgtH = 4;
  const srcAct = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0]);
  const tgtAct = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0]);
  const basePair = {
    srcAct,
    tgtAct,
    tokens: 2,
    dSrc: srcH,
    dTgt: tgtH,
    layerIndex: 3,
    sourceCheckpoint: 'moonshotai/Kimi-K3.1-Pro',
    targetCheckpoint: 'Qwen/Qwen3.6-35B-A3B',
  };

  // Exact match succeeds.
  const ok = resolveValidatedPairedActivations(srcH, tgtH, null, basePair, {
    expectedLayerIndex: 3,
    expectedSourceCheckpointIds: ['moonshotai/Kimi-K3.1-Pro'],
    expectedTargetCheckpointIds: ['Qwen/Qwen3.6-35B-A3B'],
  });
  assert.equal(ok.layerIndex, 3);

  // Mismatched layerIndex rejects.
  assert.throws(
    () =>
      resolveValidatedPairedActivations(srcH, tgtH, null, basePair, {
        expectedLayerIndex: 7,
        expectedSourceCheckpointIds: ['moonshotai/Kimi-K3.1-Pro'],
        expectedTargetCheckpointIds: ['Qwen/Qwen3.6-35B-A3B'],
      }),
    /layerIndex.*does not match/i,
  );

  // Mismatched sourceCheckpoint rejects.
  assert.throws(
    () =>
      resolveValidatedPairedActivations(srcH, tgtH, null, basePair, {
        expectedLayerIndex: 3,
        expectedSourceCheckpointIds: ['allenai/OLMoE-1B-7B'],
        expectedTargetCheckpointIds: ['Qwen/Qwen3.6-35B-A3B'],
      }),
    /sourceCheckpoint.*does not match/i,
  );

  // Mismatched targetCheckpoint rejects.
  assert.throws(
    () =>
      resolveValidatedPairedActivations(srcH, tgtH, null, basePair, {
        expectedLayerIndex: 3,
        expectedSourceCheckpointIds: ['moonshotai/Kimi-K3.1-Pro'],
        expectedTargetCheckpointIds: ['ibm-granite/granite-4.0'],
      }),
    /targetCheckpoint.*does not match/i,
  );

  // Also enforced through transplantCrossArchExpert when BYOT envelope carries mismatched metadata.
  const ffn = 4;
  const w = new Float32Array(ffn * srcH).fill(0.1);
  const donorModel = makeInMemoryMoeModel('donor.safetensors', 'donor-ckpt', srcH, ffn, w, w, w, 'F32');
  const targetModel = makeInMemoryMoeModel('target.safetensors', 'target-ckpt', tgtH, ffn, w, w, w, 'F32');
  const targetLayer = extractMoEArchitecture(targetModel)!.layers[0]!;

  const badLayerByot = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    pairedActivations: {
      tensorName: 'layers.5.mlp',
      sourceSamples: [[1, 0, 0, 0], [0, 1, 0, 0]],
      targetSamples: [[1, 0, 0, 0], [0, 1, 0, 0]],
      sourceCheckpoint: 'donor-ckpt',
      targetCheckpoint: 'target-ckpt',
      layerIndex: 5,
    },
  });
  await assert.rejects(
    () =>
      transplantCrossArchExpert({
        donorModel,
        donorLayerIndex: 0,
        donorSlotIndex: 0,
        targetLayer,
        targetExpertIndex: 0,
        targetModel,
        alignmentMethod: 'calibrated_procrustes_hungarian',
        blendAlpha: 1.0,
        byotTelemetry: badLayerByot,
      }),
    /layerIndex.*does not match/i,
  );

  const badTargetByot = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    pairedActivations: {
      tensorName: 'layers.0.mlp',
      sourceSamples: [[1, 0, 0, 0], [0, 1, 0, 0]],
      targetSamples: [[1, 0, 0, 0], [0, 1, 0, 0]],
      sourceCheckpoint: 'donor-ckpt',
      targetCheckpoint: 'wrong-target-ckpt',
      layerIndex: 0,
    },
  });
  await assert.rejects(
    () =>
      transplantCrossArchExpert({
        donorModel,
        donorLayerIndex: 0,
        donorSlotIndex: 0,
        targetLayer,
        targetExpertIndex: 0,
        targetModel,
        alignmentMethod: 'calibrated_procrustes_hungarian',
        blendAlpha: 1.0,
        byotTelemetry: badTargetByot,
      }),
    /targetCheckpoint.*does not match/i,
  );
});

test('async mixCrossArchExpert (runAsyncCrossArchMix) never overwrites a newer concurrent edit on the target tensor', async () => {
  const h = 4;
  const ffn = 4;
  const donorW = new Float32Array(ffn * h).fill(0.5);
  const tgtW = new Float32Array(ffn * h).fill(0.1);
  const donorModel = makeInMemoryMoeModel('donor.safetensors', 'donor-async', h, ffn, donorW, donorW, donorW, 'F32');
  const targetModel = makeInMemoryMoeModel('target.safetensors', 'target-async', h, ffn, tgtW, tgtW, tgtW, 'F32');
  const targetLayer = extractMoEArchitecture(targetModel)!.layers[0]!;

  const tracker = createTensorRevisionTracker();
  const targetGateTensorName = targetLayer.gateTensor!.name;
  const targetGateSliceKey = makeExpertSliceKey(targetGateTensorName, 0);
  const newerEditBytes = new Uint8Array([0xde, 0xad, 0xbe, 0xef]);

  const byot = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    pairedActivations: {
      tensorName: 'blk.0.mlp',
      sourceSamples: [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ],
      targetSamples: [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ],
      sourceCheckpoint: 'donor-async',
      targetCheckpoint: 'target-async',
      layerIndex: 0,
    },
  });

  // Case 1: Concurrent edit lands on the target tensor while commitCrossArchTransplantResult awaits computeExpertBinaryDiff.
  let overlays = new Map<string, Uint8Array>();
  let modified = new Map<string, 'edited' | 'pasted' | 'ablated' | 'cross_arch_mixed'>();
  let diffs = new Map<string, unknown>();
  let transfers: unknown[] = [];
  let journalCalls = 0;
  const toasts: { kind: string; text: string }[] = [];

  const getLatestState = (): CrossArchLiveOverlaySnapshot => ({
    expertSliceOverlays: overlays,
    layerBinaryOverrides: new Map(),
    rawOverlays: new Map(),
    modifiedExperts: modified,
    expertBinaryDiffs: diffs as never,
    moeTransfers: transfers as never,
    byotTelemetry: byot,
    activationSeq: 1,
  });

  const validResult = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    targetModel,
    alignmentMethod: 'calibrated_procrustes_hungarian',
    blendAlpha: 1.0,
    byotTelemetry: byot,
  });

  const expectedRev = new Map<string, string>([[targetGateTensorName, tracker.get(targetGateTensorName)]]);
  const expectedSlices = new Map<string, Uint8Array | undefined>([[targetGateSliceKey, overlays.get(targetGateSliceKey)]]);

  // Simulate a newer user edit landing on the target tensor while the async mix was awaiting!
  overlays = new Map(overlays).set(targetGateSliceKey, newerEditBytes);
  tracker.bump(targetGateTensorName);

  const aborted = await commitCrossArchTransplantResult({
    donorModel,
    targetLayer,
    options: {
      donorLayerIndex: 0,
      donorSlotIndex: 0,
      targetLayerIndex: 0,
      targetExpertIndex: 0,
      alignmentMethod: 'calibrated_procrustes_hungarian',
      blendAlpha: 1.0,
    },
    result: validResult,
    expertSliceOverlays: new Map(), // stale pre-await closure
    layerBinaryOverrides: new Map(),
    rawOverlays: new Map(),
    modifiedExperts: new Map(),
    expertBinaryDiffs: new Map(),
    moeTransfers: [],
    seq: 1,
    getLatestState,
    expectedActivationSeq: 1,
    expectedTargetSlices: expectedSlices,
    expectedTensorRevisions: expectedRev,
    getTensorRevision: (t) => tracker.get(t),
    bumpTensorRevision: (t) => tracker.bump(t),
    setExpertSliceOverlays: (next) => {
      overlays = next;
    },
    setModifiedExperts: (updater) => {
      modified = updater(modified);
    },
    setExpertBinaryDiffs: (updater) => {
      diffs = updater(diffs as never);
    },
    setMoeTransfers: (next) => {
      transfers = next;
    },
    setLastMoeWmapValidation: () => {},
    setHydrationRevision: () => {},
    pushJournal: () => {
      journalCalls++;
    },
    showToast: (kind, text) => {
      toasts.push({ kind, text });
    },
  });

  assert.equal(aborted, null);
  assert.deepEqual(overlays.get(targetGateSliceKey), newerEditBytes, 'Newer concurrent edit must never be overwritten');
  assert.equal(journalCalls, 0);
  assert.equal(toasts[toasts.length - 1]!.kind, 'warn');

  // Case 2: Concurrent edit lands on an UNRELATED expert while runAsyncCrossArchMix awaits donor load -> rebased cleanly!
  const unrelatedSliceKey = makeExpertSliceKey(targetGateTensorName, 1);
  const unrelatedBytes = new Uint8Array([0xca, 0xfe, 0xba, 0xbe]);
  overlays = new Map<string, Uint8Array>();
  modified = new Map();
  diffs = new Map();
  transfers = [];
  journalCalls = 0;

  let resolveDonor!: (m: UnifiedModel) => void;
  const donorPromise = new Promise<UnifiedModel>((resolve) => {
    resolveDonor = resolve;
  });

  const mixPromise = runAsyncCrossArchMix({
    targetModel,
    targetLayer,
    options: {
      donorDemoId: 'custom_donor',
      donorLayerIndex: 0,
      donorSlotIndex: 0,
      targetLayerIndex: 0,
      targetExpertIndex: 0,
      alignmentMethod: 'calibrated_procrustes_hungarian',
      blendAlpha: 1.0,
    },
    loadDonorModel: () => donorPromise,
    getLatestState,
    getTensorRevision: (t) => tracker.get(t),
    bumpTensorRevision: (t) => tracker.bump(t),
    getSeq: () => 2,
    setExpertSliceOverlays: (next) => {
      overlays = next;
    },
    setModifiedExperts: (updater) => {
      modified = updater(modified);
    },
    setExpertBinaryDiffs: (updater) => {
      diffs = updater(diffs as never);
    },
    setMoeTransfers: (next) => {
      transfers = next;
    },
    setLastMoeWmapValidation: () => {},
    setHydrationRevision: () => {},
    pushJournal: () => {
      journalCalls++;
    },
    showToast: (kind, text) => {
      toasts.push({ kind, text });
    },
  });

  // Unrelated expert 1 edit arrives while donor is loading.
  overlays = new Map(overlays).set(unrelatedSliceKey, unrelatedBytes);
  resolveDonor(donorModel);

  const rebased = await mixPromise;
  assert.ok(rebased !== null);
  assert.deepEqual(
    overlays.get(unrelatedSliceKey),
    unrelatedBytes,
    'Concurrent edit on unrelated expert must be preserved after rebase',
  );
  assert.ok(overlays.has(targetGateSliceKey));
  assert.equal(journalCalls, 1);
});

test('C++/TS parity: srcFfn < tgtFfn preserves unmatched target weights and batch cross-arch path enforces calibration gate', async () => {
  const h = 4;
  const srcFfn = 2;
  const tgtFfn = 4;

  const srcGate = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
  ]);
  const srcUp = new Float32Array([
    0.5, 0, 0, 0,
    0, 0.5, 0, 0,
  ]);
  const srcDown = new Float32Array(h * srcFfn);
  srcDown[0 * srcFfn + 0] = 0.25;
  srcDown[1 * srcFfn + 1] = 0.25;

  const tgtGate = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 3.5, 0,
    0, 0, 0, -2.5,
  ]);
  const tgtUp = new Float32Array([
    0.5, 0, 0, 0,
    0, 0.5, 0, 0,
    0, 0, 1.25, 0,
    0, 0, 0, -1.75,
  ]);
  const tgtDown = new Float32Array(h * tgtFfn);
  tgtDown[0 * tgtFfn + 0] = 0.25;
  tgtDown[1 * tgtFfn + 1] = 0.25;
  tgtDown[2 * tgtFfn + 2] = 4.25;
  tgtDown[3 * tgtFfn + 3] = -3.75;

  const donorModel = makeInMemoryMoeModel('narrow-donor.safetensors', 'narrow-donor', h, srcFfn, srcGate, srcUp, srcDown, 'F32');
  const targetModel = makeInMemoryMoeModel('wide-target.safetensors', 'wide-target', h, tgtFfn, tgtGate, tgtUp, tgtDown, 'F32');
  const targetArch = extractMoEArchitecture(targetModel)!;
  const targetLayer = targetArch.layers[0]!;

  const validByot = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    pairedActivations: {
      tensorName: 'blk.0.mlp',
      sourceSamples: [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ],
      targetSamples: [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ],
      sourceCheckpoint: 'narrow-donor',
      targetCheckpoint: 'wide-target',
      layerIndex: 0,
    },
  });

  // 1. Verify srcFfn < tgtFfn preserves existing target weights on unmatched slots (matching C++ alignCoupledSwiGLUNeurons).
  const narrowRes = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 0,
    targetModel,
    alignmentMethod: 'calibrated_procrustes_hungarian',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    byotTelemetry: validByot,
  });
  const outGate = decodeTensorBytesToFloat32(narrowRes.nextProjectionBytes.gate!, 'F32', tgtFfn * h);
  const outUp = decodeTensorBytesToFloat32(narrowRes.nextProjectionBytes.up!, 'F32', tgtFfn * h);
  const outDown = decodeTensorBytesToFloat32(narrowRes.nextProjectionBytes.down!, 'F32', h * tgtFfn);
  assert.ok(Math.abs(outGate[2 * h + 2]! - 3.5) < 1e-5, 'Unmatched target gate slot 2 must be preserved');
  assert.ok(Math.abs(outGate[3 * h + 3]! - -2.5) < 1e-5, 'Unmatched target gate slot 3 must be preserved');
  assert.ok(Math.abs(outUp[2 * h + 2]! - 1.25) < 1e-5, 'Unmatched target up slot 2 must be preserved');
  assert.ok(Math.abs(outUp[3 * h + 3]! - -1.75) < 1e-5, 'Unmatched target up slot 3 must be preserved');
  assert.ok(Math.abs(outDown[2 * tgtFfn + 2]! - 4.25) < 1e-5, 'Unmatched target down slot 2 must be preserved');
  assert.ok(Math.abs(outDown[3 * tgtFfn + 3]! - -3.75) < 1e-5, 'Unmatched target down slot 3 must be preserved');

  // 2. Batch cross-architecture transplant path: blocks unverified_degenerate_calibration atomically.
  const degenerateByot = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    pairedActivations: {
      tensorName: 'blk.0.mlp',
      sourceSamples: [[0, 0, 0, 0]],
      targetSamples: [[0, 0, 0, 0]],
      sourceCheckpoint: 'narrow-donor',
      targetCheckpoint: 'wide-target',
      layerIndex: 0,
    },
  });

  const plan: CompiledExpertStrategyPlan = {
    strategyName: 'Calibrated Batch Test',
    activeModelFileName: targetModel.fileName,
    activeArch: 'qwen35',
    totalRules: 1,
    enabledRules: 1,
    operations: [
      {
        ruleId: 'r1',
        ruleLabel: 'Batch Calibrated E0',
        targetLayerIndex: 0,
        targetExpertIndex: 0,
        donorDemoId: 'custom_donor',
        donorLayerIndex: 0,
        donorSlotIndex: 0,
        alignmentMethod: 'calibrated_procrustes_hungarian',
        gateRatio: 1.0,
        upRatio: 1.0,
        downRatio: 1.0,
        effectiveAlpha: 1.0,
        rmsEnergyMatch: false,
        tiesTrimPercent: 30,
        estimatedBytes: 192,
      },
      {
        ruleId: 'r1',
        ruleLabel: 'Batch Calibrated E1',
        targetLayerIndex: 0,
        targetExpertIndex: 1,
        donorDemoId: 'custom_donor',
        donorLayerIndex: 0,
        donorSlotIndex: 1,
        alignmentMethod: 'calibrated_procrustes_hungarian',
        gateRatio: 1.0,
        upRatio: 1.0,
        downRatio: 1.0,
        effectiveAlpha: 1.0,
        rmsEnergyMatch: false,
        tiesTrimPercent: 30,
        estimatedBytes: 192,
      },
    ],
    uniqueLayersTouched: [0],
    uniqueExpertsCount: 2,
    overwrittenConflicts: 0,
    estimatedPatchedBytes: 384,
    warnings: [],
    avgGateRatio: 1.0,
    avgUpRatio: 1.0,
    avgDownRatio: 1.0,
  };

  const tracker = createTensorRevisionTracker();
  let overlays = new Map<string, Uint8Array>();
  let modified = new Map<string, 'edited' | 'pasted' | 'ablated' | 'cross_arch_mixed'>();
  let diffs = new Map<string, unknown>();
  let transfers: { validated?: boolean; alignmentReceipt?: { basisCorrespondence?: string } }[] = [];
  let journalCalls = 0;
  const toasts: { kind: string; text: string }[] = [];

  const blockedBatch = await executeBatchCrossArchTransplant({
    targetModel,
    moeArchitecture: targetArch,
    plan,
    loadDonorModel: async () => donorModel,
    getLatestState: () => ({
      expertSliceOverlays: overlays,
      layerBinaryOverrides: new Map(),
      rawOverlays: new Map(),
      modifiedExperts: modified,
      expertBinaryDiffs: diffs as never,
      moeTransfers: transfers as never,
      byotTelemetry: degenerateByot,
      activationSeq: 1,
    }),
    getTensorRevision: (t) => tracker.get(t),
    bumpTensorRevision: (t) => tracker.bump(t),
    getSeq: () => 1,
    setExpertSliceOverlays: (next) => {
      overlays = next;
    },
    setModifiedExperts: (next) => {
      modified = next;
    },
    setExpertBinaryDiffs: (next) => {
      diffs = next as never;
    },
    setMoeTransfers: (next) => {
      transfers = next as never;
    },
    setLastMoeWmapValidation: () => {},
    setHydrationRevision: () => {},
    pushJournal: () => {
      journalCalls++;
    },
    showToast: (kind, text) => {
      toasts.push({ kind, text });
    },
  });

  assert.equal(blockedBatch, null, 'Batch cross-arch transplant must block unverified_degenerate_calibration');
  assert.equal(overlays.size, 0, 'Blocked batch must not mutate editable overlays');
  assert.equal(journalCalls, 0);
  assert.equal(toasts[toasts.length - 1]!.kind, 'error');

  // 3. Batch cross-architecture transplant succeeds with valid paired BYOT and records verified receipts.
  const okBatch = await executeBatchCrossArchTransplant({
    targetModel,
    moeArchitecture: targetArch,
    plan,
    loadDonorModel: async () => donorModel,
    getLatestState: () => ({
      expertSliceOverlays: overlays,
      layerBinaryOverrides: new Map(),
      rawOverlays: new Map(),
      modifiedExperts: modified,
      expertBinaryDiffs: diffs as never,
      moeTransfers: transfers as never,
      byotTelemetry: validByot,
      activationSeq: 1,
    }),
    getTensorRevision: (t) => tracker.get(t),
    bumpTensorRevision: (t) => tracker.bump(t),
    getSeq: () => 2,
    setExpertSliceOverlays: (next) => {
      overlays = next;
    },
    setModifiedExperts: (next) => {
      modified = next;
    },
    setExpertBinaryDiffs: (next) => {
      diffs = next as never;
    },
    setMoeTransfers: (next) => {
      transfers = next as never;
    },
    setLastMoeWmapValidation: () => {},
    setHydrationRevision: () => {},
    pushJournal: () => {
      journalCalls++;
    },
    showToast: (kind, text) => {
      toasts.push({ kind, text });
    },
  });

  assert.ok(okBatch !== null);
  assert.equal(okBatch.executedCount, 2);
  assert.equal(overlays.size, 6); // 2 experts * 3 projections
  assert.equal(transfers.length, 2);
  assert.equal(transfers[0]!.validated, true);
  assert.equal(transfers[0]!.alignmentReceipt?.basisCorrespondence, 'verified_calibrated_procrustes_hungarian');
  assert.equal(journalCalls, 1);
  assert.equal(toasts[toasts.length - 1]!.kind, 'success');
});
