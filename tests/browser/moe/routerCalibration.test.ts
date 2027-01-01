import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  buildPriorityTensorSegments,
  CompositeByteSliceSource,
  type PriorityBytePatch,
} from '../../../src/core/storage/byteSource';
import { parseByotTelemetry } from '../../../src/engines/experts/byotTelemetry';
import {
  buildCompositeSegmentsWithExpertPatches,
  buildExpertOverlayBytePatches,
  extractMoEArchitecture,
  makeExpertSliceKey,
  readExpertProjectionBytes,
  resolveMoEProjectionTensor,
  stageCrossArchTransplantOverlays,
  transplantCrossArchExpert,
} from '../../../src/engines/moe/moeEngine';
import { rectangularProcrustes } from '../../../src/engines/translation/procrustesTransport';
import { decodeTensorBytesToFloat32, encodeFloat32ToTensorBytes } from '../../../src/core/formats/quantCodecs';
import { calibrateTransplantedRouterRow, solveAnchoredRidge } from '../../../src/engines/moe/routerCalibration';
import type { TensorRecord, UnifiedModel } from '../../../src/core/types';
import { sha256Hex } from '../../../src/core/weightMath';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');

function makeTensor(opts: {
  name: string;
  role: TensorRecord['role'];
  shape: number[];
  dtype: string;
  values: Float32Array;
}): TensorRecord {
  const rawBytes = encodeFloat32ToTensorBytes(opts.values, opts.dtype);
  return {
    name: opts.name,
    dtype: opts.dtype,
    logicalShape: opts.shape,
    physicalShape: opts.shape,
    elementCount: opts.values.length,
    relativeOffset: 0,
    byteOffset: 0,
    byteLength: rawBytes.byteLength,
    role: opts.role,
    group: 'blk.0',
    isRawOnly: false,
    layerIndex: 0,
    rawBytes,
  };
}

function deterministicValues(count: number, seedOffset: number, scale = 0.25): Float32Array {
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = Math.sin((i + 1) * 0.37 + seedOffset) * scale;
  }
  return out;
}

function buildTinyMoEModel(opts: {
  fileName: string;
  arch: string;
  expertCount: number;
  expertsUsed: number;
  hiddenDim: number;
  ffnDim: number;
  dtype: string;
  routerDtype?: string;
  routerLayout?: 'row-expert' | 'transposed-expert';
  seedOffset?: number;
}): UnifiedModel {
  const {
    fileName,
    arch,
    expertCount,
    expertsUsed,
    hiddenDim,
    ffnDim,
    dtype,
    routerDtype = 'F32',
    routerLayout = 'row-expert',
    seedOffset = 1,
  } = opts;

  const gateVals = deterministicValues(expertCount * ffnDim * hiddenDim, seedOffset * 11, 0.2);
  const upVals = deterministicValues(expertCount * ffnDim * hiddenDim, seedOffset * 17, 0.2);
  const downVals = deterministicValues(expertCount * hiddenDim * ffnDim, seedOffset * 23, 0.2);

  // Build router matrix in logical [E, H], then optionally transpose to [H, E]
  const routerRows = deterministicValues(expertCount * hiddenDim, seedOffset * 31, 0.3);
  let routerValues = routerRows;
  let routerShape = [expertCount, hiddenDim];
  if (routerLayout === 'transposed-expert') {
    routerShape = [hiddenDim, expertCount];
    routerValues = new Float32Array(hiddenDim * expertCount);
    for (let e = 0; e < expertCount; e++) {
      for (let h = 0; h < hiddenDim; h++) {
        routerValues[h * expertCount + e] = routerRows[e * hiddenDim + h]!;
      }
    }
  }

  const tensors: TensorRecord[] = [
    makeTensor({
      name: 'blk.0.ffn_gate_inp.weight',
      role: 'ffn_router',
      shape: routerShape,
      dtype: routerDtype,
      values: routerValues,
    }),
    makeTensor({
      name: 'blk.0.ffn_gate_exps.weight',
      role: 'ffn_gate',
      shape: [expertCount, ffnDim, hiddenDim],
      dtype,
      values: gateVals,
    }),
    makeTensor({
      name: 'blk.0.ffn_up_exps.weight',
      role: 'ffn_up',
      shape: [expertCount, ffnDim, hiddenDim],
      dtype,
      values: upVals,
    }),
    makeTensor({
      name: 'blk.0.ffn_down_exps.weight',
      role: 'ffn_down',
      shape: [expertCount, hiddenDim, ffnDim],
      dtype,
      values: downVals,
    }),
  ];

  return {
    id: fileName,
    fileName,
    format: 'safetensors',
    formatVersion: '1',
    byteSize: tensors.reduce((a, t) => a + t.byteLength, 0),
    arch,
    alignment: 1,
    endianness: 'le',
    isReadOnly: false,
    warnings: [],
    layoutFlags: [],
    metadata: [
      { key: `${arch}.expert_count`, value: String(expertCount), valueType: 'UINT32' },
      { key: `${arch}.expert_used_count`, value: String(expertsUsed), valueType: 'UINT32' },
    ],
    tensors,
    byteMapSegments: [],
    graph: { nodes: [], edges: [] },
    totalParams: tensors.reduce((a, t) => a + t.elementCount, 0),
  };
}

function buildTinyDenseModel(opts: {
  fileName: string;
  arch: string;
  hiddenDim: number;
  ffnDim: number;
  dtype: string;
}): UnifiedModel {
  const { fileName, arch, hiddenDim, ffnDim, dtype } = opts;
  const tensors: TensorRecord[] = [
    makeTensor({
      name: 'blk.0.ffn_gate.weight',
      role: 'ffn_gate',
      shape: [ffnDim, hiddenDim],
      dtype,
      values: deterministicValues(ffnDim * hiddenDim, 41, 0.2),
    }),
    makeTensor({
      name: 'blk.0.ffn_up.weight',
      role: 'ffn_up',
      shape: [ffnDim, hiddenDim],
      dtype,
      values: deterministicValues(ffnDim * hiddenDim, 47, 0.2),
    }),
    makeTensor({
      name: 'blk.0.ffn_down.weight',
      role: 'ffn_down',
      shape: [hiddenDim, ffnDim],
      dtype,
      values: deterministicValues(hiddenDim * ffnDim, 53, 0.2),
    }),
  ];

  return {
    id: fileName,
    fileName,
    format: 'safetensors',
    formatVersion: '1',
    byteSize: tensors.reduce((a, t) => a + t.byteLength, 0),
    arch,
    alignment: 1,
    endianness: 'le',
    isReadOnly: false,
    warnings: [],
    layoutFlags: [],
    metadata: [],
    tensors,
    byteMapSegments: [],
    graph: { nodes: [], edges: [] },
    totalParams: tensors.reduce((a, t) => a + t.elementCount, 0),
  };
}

function buildAuthenticSamples(tokens: number, dim: number, phase = 0): number[][] {
  const rows: number[][] = [];
  for (let t = 0; t < tokens; t++) {
    const row: number[] = [];
    for (let j = 0; j < dim; j++) {
      row.push(Math.cos((t + 1) * 0.43 + (j + 1) * 0.29 + phase) * 0.8 + Math.sin((t * 3 + j) * 0.17) * 0.3);
    }
    rows.push(row);
  }
  return rows;
}

test('solveAnchoredRidge primal (H <= N) and dual Woodbury (N < H) match to float64 precision', () => {
  // Case 1: H <= N (primal)
  const N1 = 24;
  const H1 = 8;
  const X1 = new Float64Array(N1 * H1);
  const y1 = new Float64Array(N1);
  const wInit1 = new Float64Array(H1);
  for (let i = 0; i < X1.length; i++) X1[i] = Math.sin((i + 1) * 0.31);
  for (let n = 0; n < N1; n++) y1[n] = Math.cos((n + 1) * 0.57);
  for (let j = 0; j < H1; j++) wInit1[j] = (j - 3.5) * 0.1;

  const wPrimal = solveAnchoredRidge(X1, N1, H1, y1, wInit1, 1e-2);
  assert.ok(wPrimal);
  // Check normal equations: (X^T X + lambda I)(w - wInit) == X^T (y - X wInit)
  const r1 = new Float64Array(N1);
  for (let n = 0; n < N1; n++) {
    let pred = 0;
    for (let j = 0; j < H1; j++) pred += X1[n * H1 + j]! * wPrimal[j]!;
    r1[n] = pred - y1[n]!;
  }
  for (let j = 0; j < H1; j++) {
    let grad = 1e-2 * (wPrimal[j]! - wInit1[j]!);
    for (let n = 0; n < N1; n++) grad += X1[n * H1 + j]! * r1[n]!;
    assert.ok(Math.abs(grad) < 1e-10, `Primal stationarity violated at j=${j}: ${grad}`);
  }

  // Case 2: N < H (dual Woodbury)
  const N2 = 10;
  const H2 = 24;
  const X2 = new Float64Array(N2 * H2);
  const y2 = new Float64Array(N2);
  const wInit2 = new Float64Array(H2);
  for (let i = 0; i < X2.length; i++) X2[i] = Math.sin((i + 1) * 0.23);
  for (let n = 0; n < N2; n++) y2[n] = Math.cos((n + 1) * 0.41);
  for (let j = 0; j < H2; j++) wInit2[j] = (j - 12) * 0.05;

  const wDual = solveAnchoredRidge(X2, N2, H2, y2, wInit2, 1e-2);
  assert.ok(wDual);
  const r2 = new Float64Array(N2);
  for (let n = 0; n < N2; n++) {
    let pred = 0;
    for (let j = 0; j < H2; j++) pred += X2[n * H2 + j]! * wDual[j]!;
    r2[n] = pred - y2[n]!;
  }
  for (let j = 0; j < H2; j++) {
    let grad = 1e-2 * (wDual[j]! - wInit2[j]!);
    for (let n = 0; n < N2; n++) grad += X2[n * H2 + j]! * r2[n]!;
    assert.ok(Math.abs(grad) < 1e-10, `Dual stationarity violated at j=${j}: ${grad}`);
  }
});

test('transplantCrossArchExpert without authentic activations skips router mutation with explicit provenance', async () => {
  const donor = buildTinyMoEModel({
    fileName: 'donor.safetensors',
    arch: 'donor_moe',
    expertCount: 6,
    expertsUsed: 2,
    hiddenDim: 12,
    ffnDim: 16,
    dtype: 'F32',
    seedOffset: 3,
  });
  const target = buildTinyMoEModel({
    fileName: 'target.safetensors',
    arch: 'target_moe',
    expertCount: 8,
    expertsUsed: 2,
    hiddenDim: 16,
    ffnDim: 20,
    dtype: 'F32',
    seedOffset: 7,
  });
  const targetArch = extractMoEArchitecture(target)!;
  const targetLayer = targetArch.layers[0]!;

  const res = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 1,
    targetLayer,
    targetExpertIndex: 2,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.75,
  });

  assert.equal(res.nextProjectionBytes.router, undefined);
  assert.equal(res.routerCalibration.status, 'skipped');
  assert.equal(res.routerCalibration.routerUpdated, false);
  assert.equal(res.routerCalibration.activationProvenance, 'none');
  assert.equal(res.routerCalibration.beforeRowSha256, res.routerCalibration.afterRowSha256);
  assert.match(res.routerCalibration.reason, /unchanged/i);
});

test('transplantCrossArchExpert with authentic BYOT activations calibrates MoE->MoE router via Procrustes + ridge and stages overlay', async () => {
  const donor = buildTinyMoEModel({
    fileName: 'donor-moe.safetensors',
    arch: 'donor_moe',
    expertCount: 6,
    expertsUsed: 2,
    hiddenDim: 12,
    ffnDim: 16,
    dtype: 'F32',
    routerDtype: 'F16',
    seedOffset: 2,
  });
  const target = buildTinyMoEModel({
    fileName: 'target-moe.safetensors',
    arch: 'target_moe',
    expertCount: 8,
    expertsUsed: 2,
    hiddenDim: 16,
    ffnDim: 20,
    dtype: 'F32',
    routerDtype: 'BF16',
    seedOffset: 5,
  });
  const targetArch = extractMoEArchitecture(target)!;
  const targetLayer = targetArch.layers[0]!;

  const byotTarget = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    source: 'wikitext-real-activations/layer0',
    pairedActivations: {
      tensorName: 'blk.0.ffn_gate_inp.weight',
      samples: buildAuthenticSamples(32, 16, 0.2),
    },
  });
  const byotDonor = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    source: 'wikitext-real-activations/donor-layer0',
    pairedActivations: {
      tensorName: 'blk.0.ffn_gate_inp.weight',
      samples: buildAuthenticSamples(32, 12, 0.5),
    },
  });

  assert.equal(byotTarget.version, 1);
  assert.equal(byotDonor.version, 1);

  const beforeRouterSlice = await readExpertProjectionBytes(targetLayer, 'router', 3);
  assert.ok(beforeRouterSlice);
  const beforeSha = await sha256Hex(beforeRouterSlice.rawBytes);

  const res = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 1,
    targetLayer,
    targetExpertIndex: 3,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.8,
    routerCalibration: {
      targetActivations: byotTarget.pairedActivations!,
      donorActivations: byotDonor.pairedActivations!,
      activationProvenance: byotTarget.source,
      ridgeLambda: 1e-2,
    },
  });

  assert.ok(res.nextProjectionBytes.router, 'Expected calibrated router byte slice');
  assert.equal(res.nextProjectionBytes.router.byteLength, 16 * 2, 'BF16 row of hiddenDim=16 must be 32 bytes');
  assert.equal(res.routerCalibration.status, 'calibrated');
  assert.equal(res.routerCalibration.routerUpdated, true);
  assert.equal(res.routerCalibration.initSource, 'procrustes_donor_row');
  assert.equal(res.routerCalibration.routerOrientation, 'row-expert');
  assert.equal(res.routerCalibration.activationProvenance, 'wikitext-real-activations/layer0');
  assert.equal(res.routerCalibration.sampleCount, 32);
  assert.equal(res.routerCalibration.ridgeLambda, 1e-2);
  assert.equal(res.routerCalibration.beforeRowSha256, beforeSha);
  assert.equal(res.routerCalibration.afterRowSha256, await sha256Hex(res.nextProjectionBytes.router));
  assert.notEqual(res.routerCalibration.beforeRowSha256, res.routerCalibration.afterRowSha256);
  assert.ok(
    res.routerCalibration.procrustesOrthogonalityError !== null &&
      res.routerCalibration.procrustesOrthogonalityError < 1e-10,
  );
  assert.ok(
    res.routerCalibration.postTopKOccupancy !== null &&
      res.routerCalibration.postTopKOccupancy <= Math.max(res.routerCalibration.preTopKOccupancy!, 2 / 8) + 0.15,
  );

  // Stage into expertSliceOverlays via resolveMoEProjectionTensor('router') and verify readback
  const resolved = resolveMoEProjectionTensor(targetLayer, 'router', 3);
  assert.ok(resolved);
  const overlays = new Map<string, Uint8Array>();
  overlays.set(makeExpertSliceKey(resolved.tensor.name, 3), res.nextProjectionBytes.router);
  const readBack = await readExpertProjectionBytes(targetLayer, 'router', 3, overlays);
  assert.ok(readBack);
  assert.deepEqual(readBack.rawBytes, res.nextProjectionBytes.router);

  // Verify unselected router rows remain byte-identical
  const siblingBefore = await readExpertProjectionBytes(targetLayer, 'router', 4);
  const siblingAfter = await readExpertProjectionBytes(targetLayer, 'router', 4, overlays);
  assert.ok(siblingBefore && siblingAfter);
  assert.deepEqual(siblingAfter.rawBytes, siblingBefore.rawBytes);
});

test('transplantCrossArchExpert supports dense FFN donor (initializes from target slot row) and transposed [H, E] router layout bit-accurately', async () => {
  const denseDonor = buildTinyDenseModel({
    fileName: 'dense-donor.safetensors',
    arch: 'llama_dense',
    hiddenDim: 20,
    ffnDim: 32,
    dtype: 'F32',
  });
  const targetTransposed = buildTinyMoEModel({
    fileName: 'target-transposed.safetensors',
    arch: 'ergo_moe',
    expertCount: 6,
    expertsUsed: 2,
    hiddenDim: 16,
    ffnDim: 20,
    dtype: 'F32',
    routerDtype: 'F32',
    routerLayout: 'transposed-expert',
    seedOffset: 9,
  });

  const targetArch = extractMoEArchitecture(targetTransposed)!;
  const targetLayer = targetArch.layers[0]!;
  assert.deepEqual(targetLayer.routerTensor?.logicalShape, [16, 6]);

  const samples = buildAuthenticSamples(24, 16, 1.1);
  const res = await transplantCrossArchExpert({
    donorModel: denseDonor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 2,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.6,
    routerCalibration: {
      targetActivations: {
        tensorName: 'blk.0.ffn_gate_inp.weight',
        samples,
      },
      activationProvenance: 'dense-donor-authentic-text/v1',
      ridgeLambda: 0.05,
      targetTopKOccupancy: 0.25,
      maxTopKOccupancy: 0.35,
    },
  });

  assert.equal(res.routerCalibration.status, 'calibrated');
  assert.equal(res.routerCalibration.initSource, 'target_slot_row');
  assert.equal(res.routerCalibration.routerOrientation, 'transposed-expert');
  assert.ok(res.nextProjectionBytes.router);
  assert.equal(res.nextProjectionBytes.router.byteLength, 16 * 4);

  // Stage into expertSliceOverlays and verify composite segment scatter + readback
  const routerTensor = targetLayer.routerTensor!;
  const overlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(routerTensor.name, 2), res.nextProjectionBytes.router],
  ]);

  const directRead = await readExpertProjectionBytes(targetLayer, 'router', 2, overlays);
  assert.ok(directRead);
  assert.deepEqual(directRead.rawBytes, res.nextProjectionBytes.router);

  // Reconstruct full [H, E] matrix via buildCompositeSegmentsWithExpertPatches and verify column 2 matches bit-for-bit
  const segments = buildCompositeSegmentsWithExpertPatches(routerTensor, overlays);
  assert.ok(segments);
  const stitched = new Uint8Array(routerTensor.byteLength);
  let cursor = 0;
  for (const seg of segments) {
    assert.equal(seg.kind, 'bytes');
    stitched.set(seg.bytes, cursor);
    cursor += seg.bytes.byteLength;
  }
  assert.equal(cursor, routerTensor.byteLength);

  // Read column 2 back from stitched full matrix via rawOverlays (without sparse overlay)
  const rawOverlays = new Map<string, Uint8Array>([[routerTensor.name, stitched]]);
  const scatteredRead = await readExpertProjectionBytes(targetLayer, 'router', 2, undefined, undefined, rawOverlays);
  assert.ok(scatteredRead);
  assert.deepEqual(scatteredRead.rawBytes, res.nextProjectionBytes.router);

  // Confirm all other columns in [H, E] are bit-identical to original
  for (let e = 0; e < 6; e++) {
    if (e === 2) continue;
    const orig = await readExpertProjectionBytes(targetLayer, 'router', e);
    const after = await readExpertProjectionBytes(targetLayer, 'router', e, undefined, undefined, rawOverlays);
    assert.ok(orig && after);
    assert.deepEqual(after.rawBytes, orig.rawBytes, `Untouched transposed column ${e} changed`);
  }
});

test('transplantCrossArchExpert fails closed and leaves router untouched on non-finite, empty, or dim-mismatched activations', async () => {
  const donor = buildTinyMoEModel({
    fileName: 'donor.safetensors',
    arch: 'donor_moe',
    expertCount: 4,
    expertsUsed: 2,
    hiddenDim: 8,
    ffnDim: 12,
    dtype: 'F32',
    seedOffset: 4,
  });
  const target = buildTinyMoEModel({
    fileName: 'target.safetensors',
    arch: 'target_moe',
    expertCount: 4,
    expertsUsed: 2,
    hiddenDim: 10,
    ffnDim: 12,
    dtype: 'F32',
    seedOffset: 6,
  });
  const targetLayer = extractMoEArchitecture(target)!.layers[0]!;

  // 1. Dimension mismatch
  const badDim = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 1,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.5,
    routerCalibration: {
      targetActivations: {
        tensorName: 'blk.0.ffn_gate_inp.weight',
        samples: buildAuthenticSamples(8, 9), // expected 10
      },
    },
  });
  assert.equal(badDim.nextProjectionBytes.router, undefined);
  assert.equal(badDim.routerCalibration.status, 'failed_closed');
  assert.equal(badDim.routerCalibration.routerUpdated, false);
  assert.match(badDim.routerCalibration.reason, /dimension mismatch/i);

  // 2. Non-finite sample
  const nonFiniteSamples = buildAuthenticSamples(8, 10);
  nonFiniteSamples[3]![4] = Number.NaN;
  const badNan = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 1,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.5,
    routerCalibration: {
      targetActivations: {
        tensorName: 'blk.0.ffn_gate_inp.weight',
        samples: nonFiniteSamples,
      },
    },
  });
  assert.equal(badNan.nextProjectionBytes.router, undefined);
  assert.equal(badNan.routerCalibration.status, 'failed_closed');
  assert.match(badNan.routerCalibration.reason, /non-finite/i);

  // 3. Empty samples
  const emptyAct = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 1,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.5,
    routerCalibration: {
      targetActivations: {
        tensorName: 'blk.0.ffn_gate_inp.weight',
        samples: [],
      },
    },
  });
  assert.equal(emptyAct.nextProjectionBytes.router, undefined);
  assert.equal(emptyAct.routerCalibration.status, 'failed_closed');

  // 4. Precomputed Procrustes alignmentMap works when donorActivations is omitted
  const srcRows = buildAuthenticSamples(16, 8, 0.3);
  const tgtRows = buildAuthenticSamples(16, 10, 0.7);
  const proc = rectangularProcrustes(
    Float32Array.from(srcRows.flat()),
    Float32Array.from(tgtRows.flat()),
    16,
    8,
    10,
  );
  const withMap = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 1,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.5,
    routerCalibration: {
      targetActivations: {
        tensorName: 'blk.0.ffn_gate_inp.weight',
        samples: tgtRows,
      },
      alignmentMap: proc.T,
      activationProvenance: 'precomputed-procrustes-map/v1',
    },
  });
  assert.equal(withMap.routerCalibration.status, 'calibrated');
  assert.equal(withMap.routerCalibration.initSource, 'procrustes_donor_row');
  assert.ok(withMap.nextProjectionBytes.router);
  const decoded = decodeTensorBytesToFloat32(withMap.nextProjectionBytes.router, 'F32', 10);
  assert.ok(decoded.every((v) => Number.isFinite(v)));
});

test('transplantCrossArchExpert binds normalized sourceSHA256 in receipt and fails closed on invalid or conflicting sourceSHA256', async () => {
  const donor = buildTinyDenseModel({
    fileName: 'donor-dense-sha.safetensors',
    arch: 'dense_donor',
    hiddenDim: 8,
    ffnDim: 12,
    dtype: 'F32',
  });
  const target = buildTinyMoEModel({
    fileName: 'target-moe-sha.safetensors',
    arch: 'target_moe',
    expertCount: 6,
    expertsUsed: 2,
    hiddenDim: 8,
    ffnDim: 12,
    dtype: 'F32',
    routerDtype: 'F32',
    seedOffset: 13,
  });
  const targetLayer = extractMoEArchitecture(target)!.layers[0]!;
  const samples = buildAuthenticSamples(16, 8, 0.25);
  const upperSha = 'A1B2C3D4E5F60718293A4B5C6D7E8F90A1B2C3D4E5F60718293A4B5C6D7E8F90';
  const expectedLowerSha = upperSha.toLowerCase();

  // 1. Uppercase hex input is normalized to lowercase 64-hex in emitted receipt
  const bound = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 1,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.6,
    routerCalibration: {
      targetActivations: { tensorName: 'blk.0.ffn_gate_inp.weight', samples },
      activationProvenance: 'real-text-layer0/v1',
      sourceSHA256: `  ${upperSha}  `,
    },
  });
  assert.equal(bound.routerCalibration.status, 'calibrated');
  assert.equal(bound.routerCalibration.routerUpdated, true);
  assert.equal(bound.routerCalibration.sourceSHA256, expectedLowerSha);
  assert.ok(bound.nextProjectionBytes.router);

  // 2. targetSourceSHA256 fallback binds when routerCalibration.sourceSHA256 is omitted
  const boundFromTarget = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 1,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.6,
    targetSourceSHA256: expectedLowerSha,
    routerCalibration: {
      targetActivations: { tensorName: 'blk.0.ffn_gate_inp.weight', samples },
      activationProvenance: 'real-text-layer0/v1',
    },
  });
  assert.equal(boundFromTarget.routerCalibration.status, 'calibrated');
  assert.equal(boundFromTarget.routerCalibration.sourceSHA256, expectedLowerSha);

  // 3. Conflicting routerCalibration.sourceSHA256 vs targetSourceSHA256 fails closed
  const conflicting = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 1,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.6,
    targetSourceSHA256: expectedLowerSha,
    routerCalibration: {
      targetActivations: { tensorName: 'blk.0.ffn_gate_inp.weight', samples },
      activationProvenance: 'real-text-layer0/v1',
      sourceSHA256: '0'.repeat(64),
    },
  });
  assert.equal(conflicting.routerCalibration.status, 'failed_closed');
  assert.equal(conflicting.routerCalibration.routerUpdated, false);
  assert.equal(conflicting.nextProjectionBytes.router, undefined);
  assert.match(conflicting.routerCalibration.reason, /sourceSHA256 mismatch/i);

  // 4. Malformed sourceSHA256 fails closed
  const malformed = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 1,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.6,
    routerCalibration: {
      targetActivations: { tensorName: 'blk.0.ffn_gate_inp.weight', samples },
      activationProvenance: 'real-text-layer0/v1',
      sourceSHA256: 'not-a-valid-sha256',
    },
  });
  assert.equal(malformed.routerCalibration.status, 'failed_closed');
  assert.equal(malformed.nextProjectionBytes.router, undefined);
  assert.match(malformed.routerCalibration.reason, /sourceSHA256/i);

  // 5. Unauthentic activationProvenance ('none' or 'unrecorded') fails closed
  const unauthentic = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 1,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.6,
    routerCalibration: {
      targetActivations: { tensorName: 'blk.0.ffn_gate_inp.weight', samples },
      activationProvenance: 'none',
      sourceSHA256: expectedLowerSha,
    },
  });
  assert.equal(unauthentic.routerCalibration.status, 'failed_closed');
  assert.equal(unauthentic.nextProjectionBytes.router, undefined);
  assert.match(unauthentic.routerCalibration.reason, /activationProvenance/i);
});

test('regression (a): streaming export of 2D [E, H] router edit to slot k > 0 leaves slot 0 byte-identical and updates slot k', async () => {
  const E = 8;
  const H = 16;
  const slot = 3;
  const model = buildTinyMoEModel({
    fileName: 'stream-2d-router.safetensors',
    arch: 'qwen_moe',
    expertCount: E,
    expertsUsed: 2,
    hiddenDim: H,
    ffnDim: 20,
    dtype: 'F32',
    routerDtype: 'BF16',
    routerLayout: 'row-expert',
    seedOffset: 19,
  });
  const arch = extractMoEArchitecture(model)!;
  const layer = arch.layers[0]!;
  const routerTensor = layer.routerTensor!;
  assert.deepEqual(routerTensor.logicalShape, [E, H]);

  const origSlot0 = (await readExpertProjectionBytes(layer, 'router', 0))!.rawBytes;
  const origSlotK = (await readExpertProjectionBytes(layer, 'router', slot))!.rawBytes;
  const editedSlotK = encodeFloat32ToTensorBytes(
    Float32Array.from({ length: H }, (_, j) => (j + 1) * 0.125),
    'BF16',
  );
  assert.notDeepEqual(editedSlotK, origSlotK);

  const overlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(routerTensor.name, slot), editedSlotK],
  ]);

  // Exercise exact browser streaming export path: buildExpertOverlayBytePatches -> buildPriorityTensorSegments -> CompositeByteSliceSource
  const rawPatches = buildExpertOverlayBytePatches(routerTensor, overlays, E);
  assert.equal(rawPatches.length, 1);
  assert.equal(rawPatches[0]!.offset, slot * H * 2, 'BF16 2D [E, H] slot offset must be slot * H * bytesPerElem');

  const priorityPatches: PriorityBytePatch[] = rawPatches.map((p) => ({
    offset: p.offset,
    bytes: p.bytes,
    priority: 20,
  }));
  const segments = buildPriorityTensorSegments({
    totalLength: routerTensor.byteLength,
    baseSegments: [{ kind: 'bytes', bytes: routerTensor.rawBytes! }],
    patches: priorityPatches,
  });
  const stream = new CompositeByteSliceSource(segments, 'router-export.bin');
  const exportedBytes = await stream.readSlice(0, routerTensor.byteLength);
  assert.equal(exportedBytes.byteLength, routerTensor.byteLength);

  const rawOverlays = new Map<string, Uint8Array>([[routerTensor.name, exportedBytes]]);
  const exportedSlot0 = (await readExpertProjectionBytes(layer, 'router', 0, undefined, undefined, rawOverlays))!.rawBytes;
  const exportedSlotK = (await readExpertProjectionBytes(layer, 'router', slot, undefined, undefined, rawOverlays))!.rawBytes;

  assert.deepEqual(exportedSlot0, origSlot0, 'Slot 0 must remain byte-identical when exporting edit to slot k > 0');
  assert.deepEqual(exportedSlotK, editedSlotK, 'Slot k must contain the exact patched router bytes');

  // Verify all other slots remain byte-identical
  for (let e = 0; e < E; e++) {
    if (e === slot) continue;
    const before = (await readExpertProjectionBytes(layer, 'router', e))!.rawBytes;
    const after = (await readExpertProjectionBytes(layer, 'router', e, undefined, undefined, rawOverlays))!.rawBytes;
    assert.deepEqual(after, before, `Untouched 2D router slot ${e} changed`);
  }

  // Also verify buildExpertOverlayBytePatches without expertCountOverride does not clamp to 0
  const inferredPatches = buildExpertOverlayBytePatches(routerTensor, overlays);
  assert.equal(inferredPatches.length, 1);
  assert.equal(inferredPatches[0]!.offset, slot * H * 2);
});

test('regression (b): streaming export of transposed [H, E] router edit updates only column k', async () => {
  const E = 6;
  const H = 16;
  const slot = 4;
  const model = buildTinyMoEModel({
    fileName: 'stream-transposed-router.safetensors',
    arch: 'ergo_moe',
    expertCount: E,
    expertsUsed: 2,
    hiddenDim: H,
    ffnDim: 20,
    dtype: 'F32',
    routerDtype: 'F32',
    routerLayout: 'transposed-expert',
    seedOffset: 29,
  });
  const arch = extractMoEArchitecture(model)!;
  const layer = arch.layers[0]!;
  const routerTensor = layer.routerTensor!;
  assert.deepEqual(routerTensor.logicalShape, [H, E]);

  const editedColK = encodeFloat32ToTensorBytes(
    Float32Array.from({ length: H }, (_, h) => -0.5 + h * 0.1),
    'F32',
  );
  const overlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(routerTensor.name, slot), editedColK],
  ]);

  const rawPatches = buildExpertOverlayBytePatches(routerTensor, overlays, E);
  assert.equal(rawPatches.length, H, 'Transposed [H, E] router must emit one strided patch per hidden row');
  for (let h = 0; h < H; h++) {
    assert.equal(rawPatches[h]!.offset, (h * E + slot) * 4);
    assert.equal(rawPatches[h]!.bytes.byteLength, 4);
  }

  const segments = buildPriorityTensorSegments({
    totalLength: routerTensor.byteLength,
    baseSegments: [{ kind: 'bytes', bytes: routerTensor.rawBytes! }],
    patches: rawPatches.map((p) => ({ offset: p.offset, bytes: p.bytes, priority: 20 })),
  });
  const stream = new CompositeByteSliceSource(segments, 'transposed-router-export.bin');
  const exportedBytes = await stream.readSlice(0, routerTensor.byteLength);
  assert.equal(exportedBytes.byteLength, routerTensor.byteLength);
  const rawOverlays = new Map<string, Uint8Array>([[routerTensor.name, exportedBytes]]);

  const exportedColK = (await readExpertProjectionBytes(layer, 'router', slot, undefined, undefined, rawOverlays))!.rawBytes;
  assert.deepEqual(exportedColK, editedColK, 'Target column k must match patched bytes bit-for-bit');

  for (let e = 0; e < E; e++) {
    if (e === slot) continue;
    const before = (await readExpertProjectionBytes(layer, 'router', e))!.rawBytes;
    const after = (await readExpertProjectionBytes(layer, 'router', e, undefined, undefined, rawOverlays))!.rawBytes;
    assert.deepEqual(after, before, `Untouched transposed router column ${e} changed`);
  }
});

test('regression (c): X = 0 zero-energy activations fail closed with status rejected and routerUpdated false', async () => {
  // Direct solver guard: X = 0 and near-zero energy <= 1e-24 return null
  const zeros = new Float64Array(8 * 4);
  const y = new Float64Array(8).fill(1);
  const wInit = new Float64Array(4).fill(0.2);
  assert.equal(solveAnchoredRidge(zeros, 8, 4, y, wInit, 1e-2), null);

  const nearZero = new Float64Array(8 * 4).fill(1e-14); // sum(x^2) = 32 * 1e-28 <= 1e-24
  assert.equal(solveAnchoredRidge(nearZero, 8, 4, y, wInit, 1e-2), null);

  // Full transplantCrossArchExpert with X = 0
  const donor = buildTinyDenseModel({
    fileName: 'donor-zero.safetensors',
    arch: 'dense_donor',
    hiddenDim: 8,
    ffnDim: 12,
    dtype: 'F32',
  });
  const target = buildTinyMoEModel({
    fileName: 'target-zero.safetensors',
    arch: 'target_moe',
    expertCount: 6,
    expertsUsed: 2,
    hiddenDim: 8,
    ffnDim: 12,
    dtype: 'F32',
    routerDtype: 'F32',
    seedOffset: 37,
  });
  const targetLayer = extractMoEArchitecture(target)!.layers[0]!;

  const zeroSamples = Array.from({ length: 16 }, () => Array.from({ length: 8 }, () => 0));
  const resZero = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 2,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.6,
    routerCalibration: {
      targetActivations: {
        tensorName: 'blk.0.ffn_gate_inp.weight',
        samples: zeroSamples,
      },
      activationProvenance: 'zero-energy-probe/v1',
    },
  });

  assert.equal(resZero.routerCalibration.status, 'rejected');
  assert.equal(resZero.routerCalibration.routerUpdated, false);
  assert.equal(resZero.nextProjectionBytes.router, undefined);
  assert.equal(resZero.routerCalibration.beforeRowSha256, resZero.routerCalibration.afterRowSha256);
  assert.match(resZero.routerCalibration.reason, /zero.*energy/i);

  // Preserve strict failure on Infinity as well as NaN
  const infSamples = buildAuthenticSamples(8, 8);
  infSamples[2]![1] = Number.POSITIVE_INFINITY;
  const resInf = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 2,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.6,
    routerCalibration: {
      targetActivations: {
        tensorName: 'blk.0.ffn_gate_inp.weight',
        samples: infSamples,
      },
      activationProvenance: 'inf-probe/v1',
    },
  });
  assert.equal(resInf.routerCalibration.status, 'failed_closed');
  assert.equal(resInf.routerCalibration.routerUpdated, false);
  assert.equal(resInf.nextProjectionBytes.router, undefined);
});

test('regression (d): post-quantization maxTopKOccupancy or maxSoftmaxMass breach fails closed', async () => {
  // Construct a scenario where post-quantization dequantized router row breaches maxTopKOccupancy
  // (e.g., strong ridge anchor + tight occupancy cap = 0.0, or coarse BF16/FP4 quantization).
  const H = 16;
  const E = 4;
  const K = 2;
  const samples = buildAuthenticSamples(24, H, 0.4);
  const rows: Float32Array[] = [
    new Float32Array(H).fill(0.01),
    new Float32Array(H).fill(-0.01),
    new Float32Array(H).fill(0.02),
    // Target slot 3 starts with very high logits so ridge anchor keeps it selected on many tokens
    Float32Array.from({ length: H }, (_, j) => Math.cos((j + 1) * 0.29 + 0.4) * 2.0),
  ];
  const slot3RawBF16 = encodeFloat32ToTensorBytes(rows[3]!, 'BF16');

  // Case 1: maxTopKOccupancy breach after BF16 quantization
  const occBreach = await calibrateTransplantedRouterRow({
    layerIndex: 0,
    targetExpertIndex: 3,
    expertCount: E,
    targetTopK: K,
    targetHiddenDim: H,
    srcHiddenDim: H,
    donorIsDenseFFN: true,
    routerTensorName: 'blk.0.ffn_gate_inp.weight',
    routerDtype: 'BF16',
    routerOrientation: 'row-expert',
    targetRouterRows: rows,
    targetSlotRawBytes: slot3RawBF16,
    donorRouterRow: null,
    calibration: {
      targetActivations: { tensorName: 'blk.0.ffn_gate_inp.weight', samples },
      activationProvenance: 'real-activations/occ-cap-test',
      ridgeLambda: 1e4, // strong anchor keeps quantized row close to high-occupancy wInit
      maxTopKOccupancy: 0.05,
    },
  });
  assert.equal(occBreach.receipt.status, 'rejected');
  assert.equal(occBreach.receipt.routerUpdated, false);
  assert.equal(occBreach.nextRouterBytes, undefined);
  assert.equal(occBreach.receipt.afterRowSha256, occBreach.receipt.beforeRowSha256);
  assert.ok(occBreach.receipt.postTopKOccupancy !== null && occBreach.receipt.postTopKOccupancy > 0.05);
  assert.match(occBreach.receipt.reason, /maxTopKOccupancy/i);

  // Case 2: maxSoftmaxMass breach after MXFP4 quantization
  const slot3RawFp4 = encodeFloat32ToTensorBytes(rows[3]!, 'MXFP4');
  const massBreach = await calibrateTransplantedRouterRow({
    layerIndex: 0,
    targetExpertIndex: 3,
    expertCount: E,
    targetTopK: K,
    targetHiddenDim: H,
    srcHiddenDim: H,
    donorIsDenseFFN: true,
    routerTensorName: 'blk.0.ffn_gate_inp.weight',
    routerDtype: 'MXFP4',
    routerOrientation: 'row-expert',
    targetRouterRows: rows,
    targetSlotRawBytes: slot3RawFp4,
    donorRouterRow: null,
    calibration: {
      targetActivations: { tensorName: 'blk.0.ffn_gate_inp.weight', samples },
      activationProvenance: 'real-activations/mass-cap-test',
      ridgeLambda: 1e4,
      maxTopKOccupancy: 1.0,
      maxSoftmaxMass: 0.01,
    },
  });
  assert.equal(massBreach.receipt.status, 'rejected');
  assert.equal(massBreach.receipt.routerUpdated, false);
  assert.equal(massBreach.nextRouterBytes, undefined);
  assert.equal(massBreach.receipt.afterRowSha256, massBreach.receipt.beforeRowSha256);
  assert.ok(massBreach.receipt.postMeanSoftmaxMass !== null && massBreach.receipt.postMeanSoftmaxMass > 0.01);
  assert.match(massBreach.receipt.reason, /maxSoftmaxMass/i);
});

test('regression (e): failed calibration leaves gate/up/down overlays untouched and emits error instead of success', async () => {
  const donor = buildTinyDenseModel({
    fileName: 'donor-atomic.safetensors',
    arch: 'dense_donor',
    hiddenDim: 8,
    ffnDim: 12,
    dtype: 'F32',
  });
  const target = buildTinyMoEModel({
    fileName: 'target-atomic.safetensors',
    arch: 'target_moe',
    expertCount: 6,
    expertsUsed: 2,
    hiddenDim: 8,
    ffnDim: 12,
    dtype: 'F32',
    routerDtype: 'F32',
    seedOffset: 43,
  });
  const targetLayer = extractMoEArchitecture(target)!.layers[0]!;

  // Run transplant with zero-energy activations so router calibration rejects
  const failedRes = await transplantCrossArchExpert({
    donorModel: donor,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer,
    targetExpertIndex: 2,
    alignmentMethod: 'coupled_svd_procrustes',
    blendAlpha: 0.7,
    routerCalibration: {
      targetActivations: {
        tensorName: 'blk.0.ffn_gate_inp.weight',
        samples: Array.from({ length: 8 }, () => Array.from({ length: 8 }, () => 0)),
      },
      activationProvenance: 'zero-energy-atomic-test',
    },
  });
  assert.equal(failedRes.routerCalibration.status, 'rejected');
  assert.equal(failedRes.routerCalibration.routerUpdated, false);

  const existingSentinel = new Uint8Array([1, 2, 3, 4]);
  const initialOverlays = new Map<string, Uint8Array>([['unrelated.tensor::expert::0', existingSentinel]]);

  const staged = stageCrossArchTransplantOverlays({
    targetLayer,
    targetExpertIndex: 2,
    calibrationRequested: true,
    result: failedRes,
    expertSliceOverlays: initialOverlays,
  });

  assert.equal(staged.committed, false, 'Failed calibration must abort atomically');
  assert.equal(staged.toastType, 'error', 'Failed calibration must emit error toast, never success');
  assert.equal(staged.nextSlices, initialOverlays, 'Overlays map must remain completely untouched');
  assert.equal(staged.nextSlices.size, 1);
  for (const proj of ['gate', 'up', 'down', 'router'] as const) {
    const resolved = resolveMoEProjectionTensor(targetLayer, proj, 2);
    assert.ok(resolved);
    assert.equal(
      staged.nextSlices.has(makeExpertSliceKey(resolved.tensor.name, 2)),
      false,
      `${proj} overlay must NOT be committed when router calibration fails`,
    );
  }

  // Verify store & UI wiring in source files
  const storeSource = fs.readFileSync(path.join(ROOT_DIR, 'src/state/useWeightLabStore.ts'), 'utf8');
  assert.match(storeSource, /stageCrossArchTransplantOverlays\(/);
  assert.match(storeSource, /if \(!staged\.committed\)/);
  assert.match(storeSource, /buildExpertOverlayBytePatches\(/);

  const uiSource = fs.readFileSync(path.join(ROOT_DIR, 'src/components/moe/MoEWorkspace.tsx'), 'utf8');
  assert.match(uiSource, /data-testid="router-calibration-controls"/);
  assert.match(uiSource, /data-testid="router-cal-toggle"/);
  assert.match(uiSource, /data-testid="router-cal-target-byot-input"/);
  assert.match(uiSource, /routerCalibration,/);
});

