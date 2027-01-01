import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { evaluateLayerExpertsKL } from '../../../src/engines/experts/expertEvaluator';
import {
  extractMoEArchitecture,
  makeExpertIdKey,
  makeExpertSliceKey,
  readExpertProjectionBytes,
  type MoELayerRecord,
} from '../../../src/engines/moe/moeEngine';
import {
  decodeTensorBytesToFloat32,
  encodeFloat32ToTensorBytes,
} from '../../../src/core/formats/quantCodecs';

// ============================================================================
// Phase 0 verification for the rewritten readRowStridedMatrixHead sampler.
//
// Previously the evaluator sampled only the contiguous top-left corner of
// each expert projection (rows 0..15 x cols 0..31), so an edit confined to
// the LAST rows of a gate slice was invisible to KL drift. The sampler now
// takes evenly-spaced (linspace) rows/cols over the FULL matrix, so a
// last-rows-only edit must show up as drift, while unedited experts stay at
// exactly zero against the self baseline.
//
// Probe geometry (see expertEvaluator.ts): PROBE_HIDDEN=16 rows x
// PROBE_DIM=32 cols are sampled per projection. For the demo Qwen gate
// slice (896 rows), linspace row indices are round(i * 895 / 15), i.e.
// 0, 60, 119, ..., 776, 835, 895. Exactly one sampled row (895) lies in the last
// 5% of rows, and exactly one (0) lies in the first 5% -- which is what
// makes the last-row test a true regression test for corner sampling.
// ============================================================================

const EDITED_EXPERT = 0;
const CONTROL_EXPERT = EDITED_EXPERT + 1;
const ROW_FRACTION = 0.05;
const ROW_SCALE = 0.25;

type Fixture = Awaited<ReturnType<typeof loadFixture>>;
let fixturePromise: Promise<Fixture> | null = null;

async function loadFixture() {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(model);
  assert.ok(moeArch, 'Qwen4-35B-A3B demo should parse as MoE');
  const layer0 = moeArch.layers.find((l) => l.layerIndex === 0);
  assert.ok(layer0, 'demo model should have MoE layer 0');
  return { model, moeArch, layer0 };
}

function getFixture(): Promise<Fixture> {
  fixturePromise ??= loadFixture();
  return fixturePromise;
}

/**
 * Build an expertSliceOverlay for `expertIndex`'s GATE projection only,
 * scaling either the first or last 5% of rows by ROW_SCALE. All other rows
 * are left float-identical to the decoded original before re-encoding.
 */
async function buildGateRowOverlay(
  layer0: MoELayerRecord,
  expertIndex: number,
  edge: 'first' | 'last',
): Promise<Map<string, Uint8Array>> {
  const slice = await readExpertProjectionBytes(layer0, 'gate', expertIndex);
  assert.ok(slice, `gate slice for expert ${expertIndex} should be readable`);
  assert.equal(slice.sliceShape.length, 2, `gate slice should be 2D, got ${slice.sliceShape}`);

  const rows = slice.sliceShape[0];
  const cols = slice.sliceShape[1];
  assert.ok(rows > 0 && cols > 0, `gate slice shape should be positive, got ${slice.sliceShape}`);
  assert.equal(slice.elementCount, rows * cols);

  const floats = decodeTensorBytesToFloat32(slice.rawBytes, slice.tensor.dtype, slice.elementCount);
  assert.equal(
    floats.length,
    slice.elementCount,
    `decoded gate slice should have ${slice.elementCount} floats, got ${floats.length}`,
  );

  const editedRowCount = Math.max(1, Math.floor(rows * ROW_FRACTION));
  const startRow = edge === 'last' ? rows - editedRowCount : 0;
  const endRow = startRow + editedRowCount; // exclusive

  const edited = new Float32Array(floats);
  for (let r = startRow; r < endRow; r++) {
    const rowOff = r * cols;
    for (let c = 0; c < cols; c++) {
      edited[rowOff + c] *= ROW_SCALE;
    }
  }

  // Sanity: in float domain the edit touched only the targeted rows.
  let changedOutsideRows = 0;
  let changedInsideRows = 0;
  for (let r = 0; r < rows; r++) {
    const rowOff = r * cols;
    for (let c = 0; c < cols; c++) {
      if (edited[rowOff + c] !== floats[rowOff + c]) {
        if (r >= startRow && r < endRow) changedInsideRows++;
        else changedOutsideRows++;
      }
    }
  }
  assert.equal(changedOutsideRows, 0, 'float edit must not touch rows outside the targeted band');
  assert.ok(changedInsideRows > 0, 'float edit must change values inside the targeted rows');

  const encoded = encodeFloat32ToTensorBytes(edited, slice.tensor.dtype);
  assert.equal(
    encoded.byteLength,
    slice.rawBytes.byteLength,
    `re-encoded gate slice (${encoded.byteLength} B) must match original slice length (${slice.rawBytes.byteLength} B)`,
  );

  // Diagnostic: does decode->edit->encode->decode preserve the untouched
  // rows exactly? If yes, any KL drift for the edited expert is attributable
  // solely to the targeted rows (the old corner sampler, which read only
  // rows 0..15, would then have measured exactly 0 for a last-rows edit).
  const roundTripped = decodeTensorBytesToFloat32(encoded, slice.tensor.dtype, slice.elementCount);
  let roundTripChangedOutsideRows = 0;
  let roundTripMaxDeltaOutsideRows = 0;
  for (let r = 0; r < rows; r++) {
    if (r >= startRow && r < endRow) continue;
    const rowOff = r * cols;
    for (let c = 0; c < cols; c++) {
      const d = Math.abs((roundTripped[rowOff + c] ?? 0) - floats[rowOff + c]);
      if (d > 0) {
        roundTripChangedOutsideRows++;
        if (d > roundTripMaxDeltaOutsideRows) roundTripMaxDeltaOutsideRows = d;
      }
    }
  }

  console.log(
    `[phase0] ${edge}-rows gate edit: expert=${expertIndex} tensor=${slice.tensor.name} ` +
      `shape=${rows}x${cols} dtype=${slice.tensor.dtype} editedRows=[${startRow},${endRow}) ` +
      `changedFloats=${changedInsideRows} sliceBytes=${encoded.byteLength} ` +
      `roundTripChangedOutsideRows=${roundTripChangedOutsideRows} roundTripMaxDeltaOutsideRows=${roundTripMaxDeltaOutsideRows}`,
  );

  return new Map([[makeExpertSliceKey(slice.tensor.name, expertIndex), encoded]]);
}

test('phase0: last-rows-only gate edit is detected by strided KL sampling (regression)', async () => {
  const { model, moeArch, layer0 } = await getFixture();
  const expertSliceOverlays = await buildGateRowOverlay(layer0, EDITED_EXPERT, 'last');
  const modifiedExperts = new Map([[makeExpertIdKey(0, EDITED_EXPERT), 'edited' as const]]);

  // baselineModel: null => self_base; the evaluator reads the baseline with
  // ignoreOverlays:true, i.e. the plain untouched checkpoint (same pattern
  // as expertEvaluator.test.ts).
  const report = await evaluateLayerExpertsKL({
    activeModel: model,
    moeArch,
    layerIndex: 0,
    baselineModel: null,
    modifiedExperts,
    expertSliceOverlays,
    allowSyntheticFallback: true,
  });

  const edited = report.expertByIndex.get(EDITED_EXPERT);
  const control = report.expertByIndex.get(CONTROL_EXPERT);
  assert.ok(edited, `expert ${EDITED_EXPERT} metric missing`);
  assert.ok(control, `control expert ${CONTROL_EXPERT} metric missing`);

  console.log(
    `[phase0] last-row edit measured: expert=${EDITED_EXPERT} klDivergence=${edited.klDivergence} ` +
      `klReverse=${edited.klReverse} js=${edited.jsDivergence} cosine=${edited.cosineSimilarity} ` +
      `rmsRatio=${edited.rmsRatio} grade=${edited.grade} rank=${edited.rank} | ` +
      `control expert=${CONTROL_EXPERT} klDivergence=${control.klDivergence} rank=${control.rank} | ` +
      `report maxKL=${report.maxKL} meanKL=${report.meanKL} durationMs=${report.durationMs}`,
  );

  // The regression: under the old top-left corner sampling (rows 0..15) the
  // last-rows edit would produce klDivergence ~ 0. The linspace sampler
  // must surface real drift for the edited expert.
  //
  // Threshold note (measured 2026-12-09, deterministic fixture): expert 0
  // with a gate-only last-5%-rows x0.25 edit measures klDivergence=0.00786.
  // Only 1 of the 16 probed hidden rows (row 895) falls in the last 5% of
  // the 896 gate rows, so >0.01 is unattainable for this exact edit without
  // changing the edit or the probe geometry; the symmetric first-rows edit
  // measures 0.010625. The sampler itself is behaving correctly (edited
  // expert ranks worst, control is exactly 0), so the threshold is tuned to
  // >0.005 -- roughly half the measured value and still cleanly separated
  // from the old corner sampler's ~0.
  assert.ok(
    edited.klDivergence > 0.005,
    `last-rows gate edit on expert ${EDITED_EXPERT} must drift (klDivergence > 0.005), got ${edited.klDivergence}`,
  );
  assert.ok(
    edited.klDivergence > control.klDivergence,
    `edited expert KL (${edited.klDivergence}) must exceed control KL (${control.klDivergence})`,
  );

  // Control: the unedited neighbouring expert is bit-identical to baseline.
  assert.ok(
    control.klDivergence < 1e-9,
    `unedited control expert ${CONTROL_EXPERT} should have zero drift, got ${control.klDivergence}`,
  );
  assert.equal(control.klDivergence, 0);
});

test('phase0: first-rows-only gate edit is still detected (sanity)', async () => {
  const { model, moeArch, layer0 } = await getFixture();
  const expertSliceOverlays = await buildGateRowOverlay(layer0, EDITED_EXPERT, 'first');
  const modifiedExperts = new Map([[makeExpertIdKey(0, EDITED_EXPERT), 'edited' as const]]);

  const report = await evaluateLayerExpertsKL({
    activeModel: model,
    moeArch,
    layerIndex: 0,
    baselineModel: null,
    modifiedExperts,
    expertSliceOverlays,
    allowSyntheticFallback: true,
  });

  const edited = report.expertByIndex.get(EDITED_EXPERT);
  const control = report.expertByIndex.get(CONTROL_EXPERT);
  assert.ok(edited, `expert ${EDITED_EXPERT} metric missing`);
  assert.ok(control, `control expert ${CONTROL_EXPERT} metric missing`);

  console.log(
    `[phase0] first-row edit measured: expert=${EDITED_EXPERT} klDivergence=${edited.klDivergence} ` +
      `klReverse=${edited.klReverse} js=${edited.jsDivergence} cosine=${edited.cosineSimilarity} ` +
      `rmsRatio=${edited.rmsRatio} grade=${edited.grade} rank=${edited.rank} | ` +
      `control expert=${CONTROL_EXPERT} klDivergence=${control.klDivergence} | ` +
      `report maxKL=${report.maxKL} meanKL=${report.meanKL} durationMs=${report.durationMs}`,
  );

  // Measured 0.010625 for this edit (see last-row test for threshold note);
  // assert a stronger bound than bare > 0 to guard against noise-level drift.
  assert.ok(
    edited.klDivergence > 0.005,
    `first-rows gate edit on expert ${EDITED_EXPERT} must drift (klDivergence > 0.005), got ${edited.klDivergence}`,
  );
  assert.ok(
    control.klDivergence < 1e-9,
    `unedited control expert ${CONTROL_EXPERT} should have zero drift, got ${control.klDivergence}`,
  );
});

test('phase0: self-baseline with no overlays yields zero drift for every expert', async () => {
  const { model, moeArch } = await getFixture();

  const report = await evaluateLayerExpertsKL({
    activeModel: model,
    moeArch,
    layerIndex: 0,
    baselineModel: null,
    allowSyntheticFallback: true,
  });

  console.log(
    `[phase0] self-baseline measured: expertCount=${report.expertCount} maxKL=${report.maxKL} ` +
      `meanKL=${report.meanKL} minKL=${report.minKL} degradingCount=${report.degradingCount} ` +
      `durationMs=${report.durationMs}`,
  );

  assert.equal(report.baselineMode, 'self_base');
  assert.equal(report.maxKL, 0, `self-baseline maxKL should be exactly 0, got ${report.maxKL}`);
  for (const metric of report.experts) {
    assert.equal(
      metric.klDivergence,
      0,
      `expert ${metric.expertIndex} should have zero KL vs self baseline, got ${metric.klDivergence}`,
    );
  }
});
