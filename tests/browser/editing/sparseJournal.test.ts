import assert from 'node:assert/strict';
import test from 'node:test';
import {
  decodeTensorBytesToFloat32,
  dequantizeBlock,
  encodeFloat32ToTensorBytes,
  encodeScalarFloatBytes,
  getDtypeSpecForName,
  inspectTensorBlock,
  patchQuantBlockSingleCellFloat,
  patchQuantizedBlockField,
  toggleIEEE754Bit,
} from '../../../src/core/formats/quantCodecs';
import {
  applyFloatDelta,
  applyRawDelta,
  countF64RangeNonFinite,
  countFloatSliceNonFinite,
  countTensorNonFinite,
  DEFAULT_MAX_JOURNAL_BYTES,
  enforceJournalByteBudget,
  estimateJournalEntryBytes,
} from '../../../src/core/editing/sparseJournal';
import type { JournalEntry, SparseByteDelta, SparseFloatDelta, TensorStats } from '../../../src/core/types';
import {
  applyBulkOp,
  computeTensorStats,
  createIncrementalTensorStats,
  DEFAULT_STATS_RESYNC_INTERVAL,
  updateTensorStatsIncremental,
} from '../../../src/core/weightMath';

function assertClose(actual: number, expected: number, relTol = 1e-4, absTol = 1e-5, label = '') {
  const diff = Math.abs(actual - expected);
  const limit = Math.max(absTol, relTol * Math.abs(expected));
  assert.ok(diff <= limit, `${label}: expected ${expected}, got ${actual} (diff ${diff} > ${limit})`);
}

function assertStatsMatch(inc: TensorStats, full: TensorStats, label: string) {
  assert.equal(inc.count, full.count, `${label} count`);
  assert.equal(inc.min, full.min, `${label} min`);
  assert.equal(inc.max, full.max, `${label} max`);
  assert.equal(inc.zeroCount, full.zeroCount, `${label} zeroCount`);
  assert.equal(inc.sparsity, full.sparsity, `${label} sparsity`);
  assert.equal(inc.nanCount, full.nanCount, `${label} nanCount`);
  assert.equal(inc.infCount, full.infCount, `${label} infCount`);
  assert.equal(inc.histMin, full.histMin, `${label} histMin`);
  assert.equal(inc.histMax, full.histMax, `${label} histMax`);
  assert.deepEqual(inc.histBins, full.histBins, `${label} histBins`);
  assert.deepEqual(inc.baselineBins, full.baselineBins, `${label} baselineBins`);
  assert.deepEqual(inc.topOutliers, full.topOutliers, `${label} topOutliers`);
  assertClose(inc.mean, full.mean, 1e-4, 1e-5, `${label} mean`);
  assertClose(inc.std, full.std, 1e-4, 1e-5, `${label} std`);
  assertClose(inc.rms, full.rms, 1e-4, 1e-5, `${label} rms`);
  assertClose(inc.l1Norm, full.l1Norm, 1e-4, 1e-5, `${label} l1Norm`);
  assertClose(inc.l2Norm, full.l2Norm, 1e-4, 1e-5, `${label} l2Norm`);
  assertClose(inc.dynamicRangeDb ?? 0, full.dynamicRangeDb ?? 0, 1e-4, 1e-4, `${label} dynamicRangeDb`);
}

test('incremental TensorStats matches computeTensorStats across finite, zero, NaN, Infinity, boundary, outlier, and resync transitions', () => {
  const shape = [16, 16];
  const n = 256;
  const base = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    base[i] = Math.sin(i * 0.37) * 2.0;
  }
  // Place 8 clear top outliers at indices 0..7 and known min/max
  for (let i = 0; i < 8; i++) {
    base[i] = (i % 2 === 0 ? 1 : -1) * (10 + i);
  }
  base[8] = -20; // unique min
  base[9] = 20;  // unique max
  base[10] = 0;  // zero

  const working = new Float32Array(base);
  let state = createIncrementalTensorStats(working, undefined, shape);
  assertStatsMatch(state.stats, computeTensorStats(working, undefined, shape), 'initial');

  const applyEdit = (idx: number, nextVal: number, label: string, expectFastPath?: boolean) => {
    const prevVal = working[idx];
    working[idx] = nextVal;
    const prevEdits = state.incrementalEdits;
    state = updateTensorStatsIncremental(
      state,
      working,
      idx,
      new Float32Array([prevVal]),
      new Float32Array([nextVal]),
      base,
      shape,
    );
    if (expectFastPath === true) {
      assert.equal(state.incrementalEdits, prevEdits + 1, `${label}: expected fast incremental path`);
    } else if (expectFastPath === false) {
      assert.equal(state.incrementalEdits, 0, `${label}: expected full fallback`);
    }
    assertStatsMatch(state.stats, computeTensorStats(working, base, shape), label);
  };

  // 1. First edit: finite -> finite interior value (fast path + baselineBins promotion)
  applyEdit(50, 0.25, 'finite->finite (first edit baseline promotion)', true);
  // 2. Finite -> zero
  applyEdit(51, 0, 'finite->zero', true);
  // 3. Zero -> finite
  applyEdit(10, 0.75, 'zero->finite', true);
  // 4. Finite -> NaN
  applyEdit(52, Number.NaN, 'finite->NaN', true);
  // 5. NaN -> +Infinity
  applyEdit(52, Number.POSITIVE_INFINITY, 'NaN->+Inf', true);
  // 6. +Infinity -> -Infinity
  applyEdit(52, Number.NEGATIVE_INFINITY, '+Inf->-Inf', true);
  // 7. -Infinity -> zero
  applyEdit(52, 0, '-Inf->zero', true);
  // 8. Finite -> +Infinity
  applyEdit(53, Number.POSITIVE_INFINITY, 'finite->+Inf', true);
  // 9. +Infinity -> finite
  applyEdit(53, -0.5, '+Inf->finite', true);
  // 10. New max triggers fallback
  applyEdit(60, 50, 'new max fallback', false);
  // 11. Editing an existing topOutlier (index 7 = -17) triggers fallback
  applyEdit(7, 0.1, 'edit topOutlier fallback', false);
  // 12. Editing unique min triggers fallback
  applyEdit(8, 0.2, 'edit unique min fallback', false);

  // 13. Periodic resync after DEFAULT_STATS_RESYNC_INTERVAL edits
  for (let step = 0; step < DEFAULT_STATS_RESYNC_INTERVAL; step++) {
    const idx = 100 + (step % 50);
    const prevVal = working[idx];
    const nextVal = ((step % 11) - 5) * 0.1;
    working[idx] = nextVal;
    state = updateTensorStatsIncremental(
      state,
      working,
      idx,
      new Float32Array([prevVal]),
      new Float32Array([nextVal]),
      base,
      shape,
    );
  }
  assert.equal(state.incrementalEdits, 0, 'resync interval must reset incrementalEdits to 0');
  assertStatsMatch(state.stats, computeTensorStats(working, base, shape), 'post-resync');
});

test('non-finite counters match full scan across F32, BF16, F64 (large finite vs NaN/Inf), and I64', () => {
  // F32 transitions
  const f32 = new Float32Array([1, 0, -2, Number.NaN, Number.POSITIVE_INFINITY]);
  assert.equal(countTensorNonFinite('F32', f32), 2);
  let nf = 2;
  const before = new Float32Array([Number.NaN]);
  const after = new Float32Array([0.5]);
  nf += countFloatSliceNonFinite(after) - countFloatSliceNonFinite(before);
  assert.equal(nf, 1);

  // F64: 1e100 is finite in F64 even though Float32 preview overflows to Infinity
  const f64Raw = new Uint8Array(24);
  const dv = new DataView(f64Raw.buffer);
  dv.setFloat64(0, 1e100, true);
  dv.setFloat64(8, -2.5, true);
  dv.setFloat64(16, Number.NaN, true);
  const f64Preview = decodeTensorBytesToFloat32(f64Raw, 'F64', 3);
  assert.equal(Number.isFinite(f64Preview[0]), false, 'F32 preview overflows 1e100');
  assert.equal(countTensorNonFinite('F64', f64Preview, f64Raw), 1, 'F64 counter inspects exact 64-bit raw bytes');
  assert.equal(countF64RangeNonFinite(f64Raw, 16, 8), 1);
  dv.setFloat64(16, 42.0, true);
  assert.equal(countF64RangeNonFinite(f64Raw, 16, 8), 0);
  assert.equal(countTensorNonFinite('F64', f64Preview, f64Raw), 0);

  // Wide integer dtypes are always finite
  assert.equal(countTensorNonFinite('I64', new Float32Array([Number.NaN]), new Uint8Array(8)), 0);
  assert.equal(countTensorNonFinite('U32', new Float32Array([Number.POSITIVE_INFINITY]), new Uint8Array(4)), 0);
});

test('journal byte budget bounds retained memory for 100 sparse edits on 32 MB tensor and repeated bulk transforms', () => {
  // 100 consecutive single-bit sparse delta entries on a 32 MB tensor
  const sparseEntries: JournalEntry[] = [];
  for (let i = 0; i < 100; i++) {
    sparseEntries.unshift({
      id: `sp_${i}`,
      seq: i + 1,
      timestamp: i,
      tensorName: 'big.weight',
      editMode: 'binary_bit',
      summary: `bit ${i}`,
      affectedCount: 1,
      maxAbsDelta: 0.01,
      hasNonFinite: false,
      rawDelta: { byteOffset: i * 2, before: new Uint8Array(2), after: new Uint8Array(2) },
      floatDelta: { elementOffset: i, before: new Float32Array(1), after: new Float32Array(1) },
    });
  }
  const sparseBudget = enforceJournalByteBudget(sparseEntries, DEFAULT_MAX_JOURNAL_BYTES);
  assert.equal(sparseBudget.entries.length, 100, 'all 100 sparse entries fit comfortably');
  assert.ok(sparseBudget.totalBytes < 5 * 1024 * 1024, `expected < 5 MB, got ${sparseBudget.totalBytes} bytes`);

  // Repeated bulk transforms with 2 MB cap -> evicts oldest entries cleanly
  const capBytes = 2 * 1024 * 1024;
  let journal: JournalEntry[] = [];
  for (let i = 0; i < 10; i++) {
    const bulkEntry: JournalEntry = {
      id: `bulk_${i}`,
      seq: i + 1,
      timestamp: i,
      tensorName: 'w',
      editMode: 'float_op',
      summary: `bulk ${i}`,
      affectedCount: 65536,
      maxAbsDelta: 1,
      hasNonFinite: false,
      beforeRaw: new Uint8Array(131072),
      afterRaw: new Uint8Array(131072),
      beforeFloat: new Float32Array(65536),
      afterFloat: new Float32Array(65536),
    };
    const res = enforceJournalByteBudget([bulkEntry, ...journal], capBytes);
    journal = res.entries;
    assert.ok(res.totalBytes <= capBytes, `totalBytes ${res.totalBytes} exceeded cap ${capBytes}`);
  }
  assert.ok(journal.length > 0 && journal.length < 10, 'oldest bulk snapshots should be evicted');
  assert.equal(journal[0].id, 'bulk_9', 'newest bulk entry is retained');
  assert.ok(estimateJournalEntryBytes(journal[0]) > 700_000);
});

test('bit-exact undo/redo round-trip across flipScalarBit, patchRawTensorByte, editSingleCellFloat, editBlockField, and runBulkTransform with zero full-tensor copies on point edits', () => {
  // Part A: BF16 tensor — flipScalarBit, patchRawTensorByte, editSingleCellFloat, and bulk transform
  const shape = [8, 8];
  const initFloats = new Float32Array(64);
  for (let i = 0; i < 64; i++) initFloats[i] = (i - 32) * 0.125;
  const baseRaw = encodeFloat32ToTensorBytes(initFloats, 'BF16');
  const baseFloats = decodeTensorBytesToFloat32(baseRaw, 'BF16', 64);

  // Allocate working overlay ONCE
  let workingRaw: Uint8Array = new Uint8Array(baseRaw);
  let workingFloat: Float32Array = new Float32Array(baseFloats);
  const initialRawBuf = workingRaw.buffer;
  const initialFloatBuf = workingFloat.buffer;

  const history: { entry: JournalEntry; rawSnap: Uint8Array; floatSnap: Float32Array }[] = [];
  const snapshots: { raw: Uint8Array; floats: Float32Array }[] = [
    { raw: new Uint8Array(workingRaw), floats: new Float32Array(workingFloat) },
  ];

  // 1. flipScalarBit on element 5, bit 0 (sign bit)
  {
    const off = 5 * 2;
    const rawBefore = workingRaw.slice(off, off + 2);
    const nextBits = toggleIEEE754Bit(rawBefore, 'BF16', 0);
    const floatBefore = new Float32Array([workingFloat[5]]);
    workingRaw.set(nextBits.rawBytes, off);
    workingFloat[5] = nextBits.decodedValue;
    const rawDelta: SparseByteDelta = { byteOffset: off, before: rawBefore, after: new Uint8Array(nextBits.rawBytes) };
    const floatDelta: SparseFloatDelta = { elementOffset: 5, before: floatBefore, after: new Float32Array([nextBits.decodedValue]) };
    history.push({
      entry: { id: 'e1', seq: 1, timestamp: 1, tensorName: 't', editMode: 'binary_bit', summary: 'flip', affectedCount: 1, maxAbsDelta: 1, hasNonFinite: false, rawDelta, floatDelta },
      rawSnap: new Uint8Array(workingRaw),
      floatSnap: new Float32Array(workingFloat),
    });
    snapshots.push({ raw: new Uint8Array(workingRaw), floats: new Float32Array(workingFloat) });
  }

  // 2. patchRawTensorByte on byte 21
  {
    const byteIdx = 21;
    const oldByte = workingRaw[byteIdx];
    const newByte = oldByte ^ 0x04;
    const elemIdx = Math.floor(byteIdx / 2);
    const floatBefore = new Float32Array([workingFloat[elemIdx]]);
    workingRaw[byteIdx] = newByte;
    const decoded = decodeTensorBytesToFloat32(workingRaw.subarray(elemIdx * 2, elemIdx * 2 + 2), 'BF16', 1)[0];
    workingFloat[elemIdx] = decoded;
    history.push({
      entry: {
        id: 'e2', seq: 2, timestamp: 2, tensorName: 't', editMode: 'binary_bytes', summary: 'patchByte', affectedCount: 1, maxAbsDelta: 1, hasNonFinite: false,
        rawDelta: { byteOffset: byteIdx, before: new Uint8Array([oldByte]), after: new Uint8Array([newByte]) },
        floatDelta: { elementOffset: elemIdx, before: floatBefore, after: new Float32Array([decoded]) },
      },
      rawSnap: new Uint8Array(workingRaw),
      floatSnap: new Float32Array(workingFloat),
    });
    snapshots.push({ raw: new Uint8Array(workingRaw), floats: new Float32Array(workingFloat) });
  }

  // 3. editSingleCellFloat on element 12 -> 3.5
  {
    const idx = 12;
    const off = idx * 2;
    const rawBefore = workingRaw.slice(off, off + 2);
    const floatBefore = new Float32Array([workingFloat[idx]]);
    const encoded = encodeScalarFloatBytes(3.5, 'BF16');
    const decoded = decodeTensorBytesToFloat32(encoded, 'BF16', 1)[0];
    workingRaw.set(encoded, off);
    workingFloat[idx] = decoded;
    history.push({
      entry: {
        id: 'e3', seq: 3, timestamp: 3, tensorName: 't', editMode: 'float_op', summary: 'cellFloat', affectedCount: 1, maxAbsDelta: 1, hasNonFinite: false,
        rawDelta: { byteOffset: off, before: rawBefore, after: new Uint8Array(encoded) },
        floatDelta: { elementOffset: idx, before: floatBefore, after: new Float32Array([decoded]) },
      },
      rawSnap: new Uint8Array(workingRaw),
      floatSnap: new Float32Array(workingFloat),
    });
    snapshots.push({ raw: new Uint8Array(workingRaw), floats: new Float32Array(workingFloat) });
  }

  // Verify ZERO full-tensor copies occurred during all 3 point edits
  assert.equal(workingRaw.buffer, initialRawBuf, 'raw working buffer reused in place');
  assert.equal(workingFloat.buffer, initialFloatBuf, 'float working buffer reused in place');

  // 4. runBulkTransform (snapshot entry)
  {
    const beforeRaw = new Uint8Array(workingRaw);
    const beforeFloat = new Float32Array(workingFloat);
    const bulk = applyBulkOp(workingFloat, shape, { rowStart: 0, rowEnd: 7, colStart: 0, colEnd: 7, outerIndex: 0 }, { kind: 'scale', factor: 0.5 });
    const afterRaw = encodeFloat32ToTensorBytes(bulk.nextValues, 'BF16');
    const afterFloat = decodeTensorBytesToFloat32(afterRaw, 'BF16', 64);
    workingRaw = afterRaw;
    workingFloat = afterFloat;
    history.push({
      entry: {
        id: 'e4', seq: 4, timestamp: 4, tensorName: 't', editMode: 'float_op', summary: 'bulkScale', affectedCount: bulk.affectedCount, maxAbsDelta: bulk.maxAbsDelta, hasNonFinite: false,
        beforeRaw, afterRaw, beforeFloat, afterFloat,
      },
      rawSnap: new Uint8Array(workingRaw),
      floatSnap: new Float32Array(workingFloat),
    });
    snapshots.push({ raw: new Uint8Array(workingRaw), floats: new Float32Array(workingFloat) });
  }

  // Undo all 4 steps and verify bit-exact equality at every step
  for (let i = history.length - 1; i >= 0; i--) {
    const e = history[i].entry;
    if (e.rawDelta || e.floatDelta) {
      if (e.rawDelta) applyRawDelta(workingRaw, e.rawDelta, 'undo');
      if (e.floatDelta) applyFloatDelta(workingFloat, e.floatDelta, 'undo');
    } else {
      workingRaw = new Uint8Array(e.beforeRaw!);
      workingFloat = new Float32Array(e.beforeFloat!);
    }
    assert.deepEqual(workingRaw, snapshots[i].raw, `undo step ${i} raw bytes`);
    assert.deepEqual(workingFloat, snapshots[i].floats, `undo step ${i} floats`);
  }

  // Redo all 4 steps and verify bit-exact equality at every step
  for (let i = 0; i < history.length; i++) {
    const e = history[i].entry;
    if (e.rawDelta || e.floatDelta) {
      if (e.rawDelta) applyRawDelta(workingRaw, e.rawDelta, 'redo');
      if (e.floatDelta) applyFloatDelta(workingFloat, e.floatDelta, 'redo');
    } else {
      workingRaw = new Uint8Array(e.afterRaw!);
      workingFloat = new Float32Array(e.afterFloat!);
    }
    assert.deepEqual(workingRaw, snapshots[i + 1].raw, `redo step ${i + 1} raw bytes`);
    assert.deepEqual(workingFloat, snapshots[i + 1].floats, `redo step ${i + 1} floats`);
  }

  // Part B: Q4_0 quantized block — editBlockField & editSingleCellFloat round-trip
  const qShape = [2, 32];
  const qInit = new Float32Array(64);
  for (let i = 0; i < 64; i++) qInit[i] = Math.sin(i * 0.2) * 0.5;
  const qRaw = encodeFloat32ToTensorBytes(qInit, 'Q4_0');
  const qFloats = decodeTensorBytesToFloat32(qRaw, 'Q4_0', 64);
  const qBeforeRawSnap = new Uint8Array(qRaw);
  const qBeforeFloatSnap = new Float32Array(qFloats);

  const inspection = inspectTensorBlock('q', qRaw, 'Q4_0', qShape, 0, 3, 0, 0);
  const scaleField = inspection.fields.find((f) => f.kind === 'scale')!;
  const patched = patchQuantizedBlockField(inspection, scaleField.id, scaleField.decodedValue * 1.5);
  const qRawDelta: SparseByteDelta = {
    byteOffset: 0,
    before: qRaw.slice(0, patched.newBlockBytes.byteLength),
    after: new Uint8Array(patched.newBlockBytes),
  };
  const qFloatDelta: SparseFloatDelta = {
    elementOffset: 0,
    before: qFloats.slice(0, patched.afterValues.length),
    after: new Float32Array(patched.afterValues),
  };
  applyRawDelta(qRaw, qRawDelta, 'redo');
  applyFloatDelta(qFloats, qFloatDelta, 'redo');
  const qAfterFieldRaw = new Uint8Array(qRaw);
  const qAfterFieldFloat = new Float32Array(qFloats);

  // Single-cell quantized float edit in block 1
  const spec = getDtypeSpecForName('Q4_0');
  const block1StartByte = spec.bytesPerBlock;
  const block1StartElem = spec.blockElements;
  const b1Floats = qFloats.slice(block1StartElem, block1StartElem + spec.blockElements);
  const b1Target = new Float32Array(b1Floats);
  b1Target[4] = 0.42;
  const b1NewBytes = patchQuantBlockSingleCellFloat(
    qRaw.subarray(block1StartByte, block1StartByte + spec.bytesPerBlock),
    b1Target,
    'Q4_0',
    4,
  );
  const b1ReDecoded = dequantizeBlock(b1NewBytes, 'Q4_0');
  const q2RawDelta: SparseByteDelta = {
    byteOffset: block1StartByte,
    before: qRaw.slice(block1StartByte, block1StartByte + b1NewBytes.byteLength),
    after: new Uint8Array(b1NewBytes),
  };
  const q2FloatDelta: SparseFloatDelta = {
    elementOffset: block1StartElem,
    before: b1Floats,
    after: new Float32Array(b1ReDecoded),
  };
  applyRawDelta(qRaw, q2RawDelta, 'redo');
  applyFloatDelta(qFloats, q2FloatDelta, 'redo');
  const qAfterCellRaw = new Uint8Array(qRaw);
  const qAfterCellFloat = new Float32Array(qFloats);

  // Undo both Q4_0 sparse edits
  applyRawDelta(qRaw, q2RawDelta, 'undo');
  applyFloatDelta(qFloats, q2FloatDelta, 'undo');
  assert.deepEqual(qRaw, qAfterFieldRaw);
  assert.deepEqual(qFloats, qAfterFieldFloat);

  applyRawDelta(qRaw, qRawDelta, 'undo');
  applyFloatDelta(qFloats, qFloatDelta, 'undo');
  assert.deepEqual(qRaw, qBeforeRawSnap);
  assert.deepEqual(qFloats, qBeforeFloatSnap);

  // Redo both Q4_0 sparse edits
  applyRawDelta(qRaw, qRawDelta, 'redo');
  applyFloatDelta(qFloats, qFloatDelta, 'redo');
  applyRawDelta(qRaw, q2RawDelta, 'redo');
  applyFloatDelta(qFloats, q2FloatDelta, 'redo');
  assert.deepEqual(qRaw, qAfterCellRaw);
  assert.deepEqual(qFloats, qAfterCellFloat);
});

test('benchmark single_bit_edit_4m_bf16_clone_decode_stats completes in <16ms median and <25ms p95', () => {
  const n = 4 * 1024 * 1024; // 4M elements (8 MB BF16 raw, 16 MB Float32Array)
  const shape = [2048, 2048];
  const baseRaw = new Uint8Array(n * 2);
  // Populate valid BF16 values (~0.5 = 0x3F00) with a few outliers at indices 0..7
  for (let i = 0; i < n; i++) {
    const word = i < 8 ? 0x4200 : 0x3f00 + (i & 0x3f);
    baseRaw[i * 2] = word & 0xff;
    baseRaw[i * 2 + 1] = (word >> 8) & 0xff;
  }
  const baseFloats = decodeTensorBytesToFloat32(baseRaw, 'BF16', n);

  // Initial working overlay + stats state (created once when tensor is selected / first edited)
  const workingRaw = new Uint8Array(baseRaw);
  const workingFloat = new Float32Array(baseFloats);
  let statsState = createIncrementalTensorStats(workingFloat, undefined, shape);
  let nfCount = statsState.nanCount + statsState.infCount;
  let journal: JournalEntry[] = [];

  const timings: number[] = [];
  const iterations = 40;
  for (let iter = 0; iter < iterations; iter++) {
    const elemIdx = 1000 + iter * 100;
    const byteOff = elemIdx * 2;
    const t0 = performance.now();

    const rawBefore = workingRaw.slice(byteOff, byteOff + 2);
    const nextBits = toggleIEEE754Bit(rawBefore, 'BF16', 15); // toggle LSB mantissa bit
    const prevVal = workingFloat[elemIdx];
    const nextVal = nextBits.decodedValue;

    workingRaw.set(nextBits.rawBytes, byteOff);
    workingFloat[elemIdx] = nextVal;

    const rawDelta: SparseByteDelta = { byteOffset: byteOff, before: rawBefore, after: new Uint8Array(nextBits.rawBytes) };
    const floatDelta: SparseFloatDelta = {
      elementOffset: elemIdx,
      before: new Float32Array([prevVal]),
      after: new Float32Array([nextVal]),
    };

    nfCount += (Number.isFinite(nextVal) ? 0 : 1) - (Number.isFinite(prevVal) ? 0 : 1);
    statsState = updateTensorStatsIncremental(
      statsState,
      workingFloat,
      elemIdx,
      floatDelta.before,
      floatDelta.after,
      baseFloats,
      shape,
    );

    const entry: JournalEntry = {
      id: `b_${iter}`,
      seq: iter + 1,
      timestamp: iter,
      tensorName: 'bench.bf16',
      editMode: 'binary_bit',
      summary: 'bench flip',
      affectedCount: 1,
      maxAbsDelta: Math.abs(nextVal - prevVal),
      hasNonFinite: nextBits.isNaN || nextBits.isInf,
      rawDelta,
      floatDelta,
    };
    journal = enforceJournalByteBudget([entry, ...journal], DEFAULT_MAX_JOURNAL_BYTES).entries;

    timings.push(performance.now() - t0);
  }

  timings.sort((a, b) => a - b);
  const median = timings[Math.floor(timings.length * 0.5)];
  const p95 = timings[Math.floor(timings.length * 0.95)];

  assert.equal(nfCount, 0);
  assert.equal(journal.length, iterations);
  assert.ok(median < 16, `single_bit_edit_4m_bf16 median ${median.toFixed(3)} ms exceeded 16 ms`);
  assert.ok(p95 < 25, `single_bit_edit_4m_bf16 p95 ${p95.toFixed(3)} ms exceeded 25 ms`);
});
