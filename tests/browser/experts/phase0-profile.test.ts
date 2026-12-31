import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { computeComparativeExpertProfile } from '../../../src/engines/experts/expertProfile';
import { extractMoEArchitecture, makeExpertSliceKey, readExpertProjectionBytes } from '../../../src/engines/moe/moeEngine';
import { decodeTensorBytesToFloat32, encodeFloat32ToTensorBytes } from '../../../src/core/formats/quantCodecs';

test('phase0: self-vs-self profile remains exactly aligned under linspace sampling', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(qwen)!;

  const report = await computeComparativeExpertProfile({
    activeModel: qwen,
    moeArch,
    activeLayerIndex: 10,
    activeExpertIndex: 5,
    donorModel: qwen,
    donorLayerIndex: 10,
    donorSlotIndex: 5,
  });

  assert.ok(report, 'Comparative profile report must be produced');
  assert.ok(report.profileCosine >= 0.9999, `Expected self profile cosine ~1, got ${report.profileCosine}`);
  assert.ok(report.channelCosine >= 0.9999, `Expected self channel cosine ~1, got ${report.channelCosine}`);
  assert.equal(report.latentGapCount, 0);
  assert.equal(report.latentGapPercent, 0);
  assert.equal(report.thresholdDiagnostic.status, 'aligned');
  assert.equal(report.overallVerdict, 'aligned');
  // Probe band labels report stimulus RMS (not the vector L2 norm ∥x∥).
  assert.match(report.probes[0].regime, /RMS/);
  assert.match(report.probes[47].regime, /RMS/);
});

test('phase0: profile detects a gate edit confined to tail rows (outside the old top-left corner)', async () => {
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(qwen)!;
  const layer = moeArch.layers.find((l) => l.layerIndex === 12) ?? moeArch.layers[0];
  const expertIdx = 4;

  const gateSlice = await readExpertProjectionBytes(layer, 'gate', expertIdx);
  assert.ok(gateSlice, 'Gate projection slice must be readable');
  const rows = gateSlice.sliceShape[0];
  const cols = gateSlice.sliceShape[1];
  assert.ok(rows > 64 && cols > 48, `Fixture matrix must exceed the old 64x48 corner, got ${rows}x${cols}`);

  // Modify ONLY the tail half of the gate rows (rows >= rows/2, far beyond the
  // old sampler's rows 0..63): scale them by 0.25, then re-encode.
  const elementCount = rows * cols;
  const floats = decodeTensorBytesToFloat32(gateSlice.rawBytes, gateSlice.tensor.dtype, elementCount, elementCount);
  assert.equal(floats.length, elementCount);
  const tailStartRow = Math.floor(rows * 0.5);
  for (let r = tailStartRow; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      floats[r * cols + c] *= 0.25;
    }
  }
  const editedBytes = encodeFloat32ToTensorBytes(floats, gateSlice.tensor.dtype);
  assert.equal(editedBytes.byteLength, gateSlice.rawBytes.byteLength);

  const overlays = new Map<string, Uint8Array>();
  overlays.set(makeExpertSliceKey(gateSlice.tensor.name, expertIdx), editedBytes);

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

  assert.ok(report, 'Comparative profile report must be produced for the edited expert');
  const thresholdDeviation = Math.abs(report.thresholdDiagnostic.thresholdRatio - 1);
  const reportedIdentical =
    report.profileCosine >= 0.999 &&
    report.channelCosine >= 0.999 &&
    report.latentGapPercent === 0 &&
    thresholdDeviation < 0.02;
  assert.ok(
    !reportedIdentical,
    `Tail-row gate edit must NOT be reported as identical (profileCosine=${report.profileCosine}, ` +
      `channelCosine=${report.channelCosine}, latentGapPercent=${report.latentGapPercent}, ` +
      `thresholdRatio=${report.thresholdDiagnostic.thresholdRatio})`,
  );
  // The sampled tail channels (second half of the 64 channel slots) must move.
  assert.ok(
    report.channelCosine < 0.999,
    `Expected channel cosine to drop under a tail-row edit, got ${report.channelCosine}`,
  );
});
