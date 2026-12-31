import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { buildMicroLlamaGGUFBytes } from '../fixtures/testModelFixtures';
import { ByteBudgetedFloatLru } from '../../../src/core/floatLruCache';
import { parseGGUF, parseGGUFStreaming } from '../../../src/core/formats/formatsCodec';
import {
  computeModelDiffSummaryAsync,
  computeTensorDiffStreaming,
  DEFAULT_DIFF_CHUNK_ELEMENTS,
  getMatchedDiffTensors,
  isAbortError,
  runAsyncModelMerge,
  samplePairwiseDiffHeatmap,
} from '../../../src/core/streamingDiff';
import { resolveBaseTensorFloats } from '../../../src/core/storage/tensorValues';
import { createTensorIO } from '../../../src/core/storage/tensorIO';
import { createMemoryByteSource, TensorRecord, UnifiedModel } from '../../../src/core/types';
import { computeVirtualRowWindow } from '../../../src/core/virtualTable';
import {
  computeModelDiffSummary,
  computePairwiseDiff,
  computePairwiseDiffStats,
  MergeMethod,
  mergeTensorArrays,
} from '../../../src/core/weightMath';

function makeSyntheticF32Model(
  fileName: string,
  tensors: Array<{ name: string; shape: number[]; values: Float32Array; diskBacked?: boolean }>,
): UnifiedModel {
  const chunks: Uint8Array[] = [];
  let offset = 0;
  for (const t of tensors) {
    const raw = new Uint8Array(t.values.buffer, t.values.byteOffset, t.values.byteLength);
    chunks.push(new Uint8Array(raw));
    offset += raw.byteLength;
  }
  const combined = new Uint8Array(offset);
  let cursor = 0;
  for (const c of chunks) {
    combined.set(c, cursor);
    cursor += c.byteLength;
  }
  const source = createMemoryByteSource(combined, fileName);

  const records: TensorRecord[] = [];
  cursor = 0;
  let totalParams = 0;
  for (let i = 0; i < tensors.length; i++) {
    const t = tensors[i];
    const byteLength = t.values.byteLength;
    const rawCopy = combined.slice(cursor, cursor + byteLength);
    totalParams += t.values.length;
    records.push({
      name: t.name,
      dtype: 'F32',
      ggmlTypeId: 0,
      logicalShape: t.shape,
      physicalShape: [...t.shape].reverse(),
      elementCount: t.values.length,
      byteOffset: cursor,
      relativeOffset: cursor,
      byteLength,
      layerIndex: 0,
      role: 'attn_q',
      group: 'blk.0',
      isRawOnly: false,
      rawBytes: t.diskBacked ? undefined : rawCopy,
      source: t.diskBacked ? source : undefined,
      isDiskBacked: t.diskBacked,
    });
    cursor += byteLength;
  }

  return {
    id: fileName,
    fileName,
    format: 'gguf',
    formatVersion: 'GGUF v3',
    byteSize: combined.byteLength,
    arch: 'llama',
    alignment: 32,
    endianness: 'le',
    isReadOnly: false,
    warnings: [],
    layoutFlags: [],
    metadata: [],
    tensors: records,
    byteMapSegments: [],
    graph: { nodes: [], edges: [] },
    totalParams,
    isDiskBacked: tensors.some((t) => t.diskBacked),
  };
}

test('computePairwiseDiffStats matches computePairwiseDiff exactly without allocating diffArray', () => {
  const a = new Float32Array([0.1, -0.5, 1.25, 0, NaN, Infinity, -3.5, 2.0]);
  const b = new Float32Array([0.2, -0.3, 1.0, 0, 0.5, -Infinity, -3.0, 2.5]);

  const full = computePairwiseDiff(a, b);
  const stats = computePairwiseDiffStats(a, b);

  assert.equal('diffArray' in stats, false);
  assert.equal(stats.cosineSimilarity, full.cosineSimilarity);
  assert.equal(stats.l2Delta, full.l2Delta);
  assert.equal(stats.meanAbsDiff, full.meanAbsDiff);
  assert.equal(stats.maxAbsDiff, full.maxAbsDiff);
  assert.equal(stats.rmsA, full.rmsA);
  assert.equal(stats.rmsB, full.rmsB);
});

test('streaming disk-backed GGUF checkpoints produce exact non-empty diff metrics matching in-memory ground truth', async () => {
  const bytesA = buildMicroLlamaGGUFBytes('base');
  const bytesB = buildMicroLlamaGGUFBytes('instruct');

  const memA = parseGGUF(bytesA, 'MicroLlama-Base.gguf');
  const memB = parseGGUF(bytesB, 'MicroLlama-Instruct.gguf');

  const streamA = await parseGGUFStreaming(createMemoryByteSource(bytesA, 'MicroLlama-Base.gguf'), 'MicroLlama-Base.gguf');
  const streamB = await parseGGUFStreaming(
    createMemoryByteSource(bytesB, 'MicroLlama-Instruct.gguf'),
    'MicroLlama-Instruct.gguf',
  );

  // Confirm streaming tensors have no hydrated rawBytes
  assert.equal(streamA.isDiskBacked, true);
  assert.equal(streamB.isDiskBacked, true);
  assert.ok(streamA.tensors.every((t) => t.rawBytes === undefined));
  assert.ok(streamB.tensors.every((t) => t.rawBytes === undefined));

  const mapA = new Map(memA.tensors.map((t) => [t.name, t]));
  const mapB = new Map(memB.tensors.map((t) => [t.name, t]));
  const groundTruth = computeModelDiffSummary(
    memA,
    memB,
    (n) => resolveBaseTensorFloats(mapA.get(n)!),
    (n) => resolveBaseTensorFloats(mapB.get(n)!),
  );

  const progressUpdates: number[] = [];
  const ioA = createTensorIO(streamA);
  const ioB = createTensorIO(streamB);

  const streamed = await computeModelDiffSummaryAsync(ioA, ioB, {
    chunkElements: 512,
    emitIntervalMs: 0,
    onProgress: (p) => progressUpdates.push(p.completed),
  });

  assert.equal(streamed.length, groundTruth.length);
  assert.ok(streamed.length >= 20);
  assert.ok(progressUpdates.length >= 2, 'Should emit incremental progress updates');
  assert.equal(progressUpdates[0], 0);
  assert.equal(progressUpdates[progressUpdates.length - 1], streamed.length);

  for (let i = 0; i < groundTruth.length; i++) {
    const gt = groundTruth[i];
    const st = streamed[i];
    assert.equal(st.name, gt.name);
    assert.ok(Math.abs(st.cosineSimilarity - gt.cosineSimilarity) < 1e-6, `cosine mismatch on ${gt.name}`);
    assert.ok(Math.abs(st.l2Delta - gt.l2Delta) < 1e-5, `l2Delta mismatch on ${gt.name}`);
    assert.ok(Math.abs(st.meanAbsDiff - gt.meanAbsDiff) < 1e-6, `meanAbsDiff mismatch on ${gt.name}`);
    assert.ok(Math.abs(st.maxAbsDiff - gt.maxAbsDiff) < 1e-6, `maxAbsDiff mismatch on ${gt.name}`);
    assert.ok(Math.abs(st.rmsA - gt.rmsA) < 1e-6, `rmsA mismatch on ${gt.name}`);
    assert.ok(Math.abs(st.rmsB - gt.rmsB) < 1e-6, `rmsB mismatch on ${gt.name}`);
  }
});

test('computeTensorDiffStreaming bounds read chunk sizes and respects AbortSignal', async () => {
  const n = 4096;
  const valsA = new Float32Array(n);
  const valsB = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    valsA[i] = Math.sin(i * 0.01);
    valsB[i] = Math.sin(i * 0.01) + 0.05 * Math.cos(i * 0.02);
  }
  const modelA = makeSyntheticF32Model('a.gguf', [{ name: 'w', shape: [64, 64], values: valsA, diskBacked: true }]);
  const modelB = makeSyntheticF32Model('b.gguf', [{ name: 'w', shape: [64, 64], values: valsB, diskBacked: true }]);

  const ioA = createTensorIO(modelA);
  const ioB = createTensorIO(modelB);

  const requestedCounts: number[] = [];
  const origRead = ioA.readFloatsRange.bind(ioA);
  ioA.readFloatsRange = async (name, start, count) => {
    requestedCounts.push(count);
    return origRead(name, start, count);
  };

  let yields = 0;
  const stats = await computeTensorDiffStreaming(ioA, ioB, 'w', {
    chunkElements: 512,
    yieldToMain: async () => {
      yields++;
    },
  });

  assert.ok(requestedCounts.every((c) => c <= 512));
  assert.equal(requestedCounts.length, 8);
  assert.equal(yields, 7);

  const full = computePairwiseDiff(valsA, valsB);
  assert.ok(Math.abs(stats.cosineSimilarity - full.cosineSimilarity) < 1e-6);
  assert.ok(Math.abs(stats.l2Delta - full.l2Delta) < 1e-5);
  assert.ok(Math.abs(stats.maxAbsDiff - full.maxAbsDiff) < 1e-6);

  // AbortSignal cancellation
  const controller = new AbortController();
  let chunksBeforeAbort = 0;
  await assert.rejects(
    () =>
      computeTensorDiffStreaming(ioA, ioB, 'w', {
        chunkElements: 512,
        signal: controller.signal,
        yieldToMain: async () => {
          chunksBeforeAbort++;
          if (chunksBeforeAbort >= 2) controller.abort();
        },
      }),
    (err) => isAbortError(err),
  );
  assert.equal(chunksBeforeAbort, 2);
});

test('samplePairwiseDiffHeatmap samples 256x256 and ultra-wide 1D tensors without full-tensor diffArray', async () => {
  const rows = 512;
  const cols = 512;
  const a = new Float32Array(rows * cols);
  const b = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      a[idx] = (r - 256) * 0.001;
      b[idx] = (r - 256) * 0.001 + (c - 256) * 0.002;
    }
  }
  const modelA = makeSyntheticF32Model('a.gguf', [{ name: 'mat', shape: [rows, cols], values: a, diskBacked: true }]);
  const modelB = makeSyntheticF32Model('b.gguf', [{ name: 'mat', shape: [rows, cols], values: b, diskBacked: true }]);

  const sample = await samplePairwiseDiffHeatmap(createTensorIO(modelA), createTensorIO(modelB), 'mat', [rows, cols], {
    maxDim: 256,
  });

  assert.equal(sample.width, 256);
  assert.equal(sample.height, 256);
  assert.equal(sample.deltas.length, 256 * 256);

  // Verify sampled coordinates match exact B - A values
  for (const [y, x] of [
    [0, 0],
    [127, 64],
    [255, 255],
  ]) {
    const r = Math.min(rows - 1, Math.floor((y / 256) * rows));
    const c = Math.min(cols - 1, Math.floor((x / 256) * cols));
    const expected = b[r * cols + c] - a[r * cols + c];
    assert.ok(Math.abs(sample.deltas[y * 256 + x] - expected) < 1e-6);
  }

  // Ultra-wide 1D tensor (> DEFAULT_DIFF_CHUNK_ELEMENTS): must use bounded 1-element range reads
  const wideLen = DEFAULT_DIFF_CHUNK_ELEMENTS + 1024;
  const wideA = new Float32Array(wideLen);
  const wideB = new Float32Array(wideLen);
  wideB[0] = 1.5;
  wideB[wideLen - 1] = -2.25;
  const wideModelA = makeSyntheticF32Model('wa.gguf', [{ name: 'vec', shape: [wideLen], values: wideA, diskBacked: true }]);
  const wideModelB = makeSyntheticF32Model('wb.gguf', [{ name: 'vec', shape: [wideLen], values: wideB, diskBacked: true }]);

  const ioWideA = createTensorIO(wideModelA);
  const ioWideB = createTensorIO(wideModelB);
  let maxRangeCount = 0;
  const origWideRead = ioWideA.readFloatsRange.bind(ioWideA);
  ioWideA.readFloatsRange = async (name, start, count) => {
    if (count > maxRangeCount) maxRangeCount = count;
    return origWideRead(name, start, count);
  };

  const wideSample = await samplePairwiseDiffHeatmap(ioWideA, ioWideB, 'vec', [wideLen], { maxDim: 64 });
  assert.equal(wideSample.width, 64);
  assert.equal(wideSample.height, 1);
  assert.equal(maxRangeCount, 1, 'Ultra-wide 1D heatmap sampling must read 1 element per sampled pixel');
  assert.ok(Math.abs(wideSample.deltas[0] - 1.5) < 1e-6);
});

test('ByteBudgetedFloatLru strictly enforces byte budget, LRU order, protected keys, and oversized entry rejection', () => {
  const lru = new ByteBudgetedFloatLru(1024); // 1 KiB budget (256 floats)
  const a = new Float32Array(128); // 512 bytes
  const b = new Float32Array(128); // 512 bytes
  const c = new Float32Array(128); // 512 bytes
  const huge = new Float32Array(512); // 2048 bytes > maxBytes

  assert.equal(lru.set('a', a), true);
  assert.equal(lru.set('b', b), true);
  assert.equal(lru.totalBytes, 1024);
  assert.equal(lru.size, 2);

  // Touch 'a' so 'b' becomes LRU
  assert.equal(lru.get('a'), a);
  assert.equal(lru.set('c', c), true);
  assert.equal(lru.has('b'), false, 'b should be evicted as LRU');
  assert.equal(lru.has('a'), true);
  assert.equal(lru.has('c'), true);
  assert.ok(lru.totalBytes <= lru.maxBytes);

  // Protected key should not be evicted while another key can be evicted
  const d = new Float32Array(128);
  assert.equal(lru.set('d', d, 'a'), true);
  assert.equal(lru.has('a'), true, 'protected key a must remain cached');
  assert.equal(lru.has('c'), false, 'non-protected key c should be evicted instead');
  assert.ok(lru.totalBytes <= lru.maxBytes);

  // Oversized single entry must not breach maxBytes
  assert.equal(lru.set('huge', huge), false);
  assert.equal(lru.has('huge'), false);
  assert.ok(lru.totalBytes <= lru.maxBytes);
});

test('computeVirtualRowWindow mounts fewer than 50 rows for 10,000 matched tensors across scroll positions', () => {
  const totalRows = 10_000;
  const rowHeight = 33;
  const viewportHeight = 460;
  const overscan = 6;

  for (const scrollTop of [0, 12_345, 165_000, 329_540]) {
    const win = computeVirtualRowWindow({ totalRows, scrollTop, viewportHeight, rowHeight, overscan });
    const mountedCount = win.endIndex - win.startIndex;
    assert.ok(mountedCount > 0 && mountedCount < 50, `Expected < 50 mounted rows, got ${mountedCount}`);
    assert.equal(
      win.topSpacerHeight + mountedCount * rowHeight + win.bottomSpacerHeight,
      totalRows * rowHeight,
    );
  }
});

test('runAsyncModelMerge resolves streaming tensors, preserves exact merge math, yields, and supports cancellation', async () => {
  const methods: MergeMethod[] = ['slerp', 'lerp', 'task_arithmetic', 'ties'];
  const valsA1 = new Float32Array([0.5, -0.25, 1.0, 0.75, -1.5, 0.1, 0.2, -0.8]);
  const valsB1 = new Float32Array([0.2, 0.6, 0.8, -0.5, -1.0, 0.4, -0.1, -0.2]);
  const valsA2 = new Float32Array([1.0, 2.0, -1.0, -2.0]);
  const valsB2 = new Float32Array([1.5, 1.0, -0.5, -3.0]);

  const modelA = makeSyntheticF32Model('a.gguf', [
    { name: 't0', shape: [2, 4], values: valsA1, diskBacked: true },
    { name: 't1', shape: [2, 2], values: valsA2, diskBacked: true },
  ]);
  const modelB = makeSyntheticF32Model('b.gguf', [
    { name: 't0', shape: [2, 4], values: valsB1, diskBacked: true },
    { name: 't1', shape: [2, 2], values: valsB2, diskBacked: true },
  ]);

  const ioA = createTensorIO(modelA);
  const ioB = createTensorIO(modelB);

  for (const method of methods) {
    const committed = new Map<string, Float32Array>();
    let yields = 0;
    const res = await runAsyncModelMerge({
      tensorNames: ['t0', 't1'],
      modelATensorMap: ioA.getTensorMap(),
      modelBTensorMap: ioB.getTensorMap(),
      method,
      alpha: 0.35,
      resolveTensorA: async (rec) => ({
        floats: await ioA.readAllFloats(rec.name),
        rawBytes: await ioA.readAllBytes(rec.name),
      }),
      resolveTensorB: async (rec) => ioB.readAllFloats(rec.name),
      commitMerged: async (rec, merged) => {
        committed.set(rec.name, merged);
        return true;
      },
      yieldToMain: async () => {
        yields++;
      },
    });

    assert.equal(res.cancelled, false);
    assert.equal(res.mergedCount, 2);
    assert.equal(yields, 1);

    const expected0 = mergeTensorArrays(valsA1, valsB1, method, 0.35);
    const expected1 = mergeTensorArrays(valsA2, valsB2, method, 0.35);
    assert.deepEqual(Array.from(committed.get('t0')!), Array.from(expected0));
    assert.deepEqual(Array.from(committed.get('t1')!), Array.from(expected1));
  }

  // Test AbortSignal cancellation mid-merge
  const controller = new AbortController();
  const committedCancelled: string[] = [];
  const cancelRes = await runAsyncModelMerge({
    tensorNames: ['t0', 't1'],
    modelATensorMap: ioA.getTensorMap(),
    modelBTensorMap: ioB.getTensorMap(),
    method: 'lerp',
    alpha: 0.5,
    signal: controller.signal,
    resolveTensorA: async (rec) => ({ floats: await ioA.readAllFloats(rec.name) }),
    resolveTensorB: async (rec) => ioB.readAllFloats(rec.name),
    commitMerged: async (rec) => {
      committedCancelled.push(rec.name);
      controller.abort();
      return true;
    },
  });

  assert.equal(cancelRes.cancelled, true);
  assert.equal(cancelRes.mergedCount, 1);
  assert.deepEqual(committedCancelled, ['t0']);
});

test('DiffMergeWorkspace does not call computeModelDiffSummary or full-tensor computePairwiseDiff synchronously', () => {
  const workspacePath = path.resolve(import.meta.dirname, '..', '..', '..', 'src', 'components', 'editing', 'DiffMergeWorkspace.tsx');
  const src = fs.readFileSync(workspacePath, 'utf8');
  assert.equal(src.includes('computeModelDiffSummary('), false, 'Must not call synchronous computeModelDiffSummary');
  assert.equal(src.includes('computePairwiseDiff('), false, 'Must not call full-tensor computePairwiseDiff');
  assert.ok(src.includes('computeModelDiffSummaryAsync('), 'Must compute diffs asynchronously');
  assert.ok(src.includes('samplePairwiseDiffHeatmap('), 'Must sample heatmap directly');
  assert.ok(src.includes('computeVirtualRowWindow('), 'Must virtualize diff table rows');
});

test('before-and-after benchmark: O(1) indexed matching & zero-diffArray streaming outperform O(T^2) scan + full diffArray', () => {
  const tensorCount = 4000;
  const tensors: TensorRecord[] = Array.from({ length: tensorCount }, (_, i) => ({
    name: `blk.${Math.floor(i / 8)}.proj_${i % 8}.weight`,
    dtype: 'F32',
    ggmlTypeId: 0,
    logicalShape: [16, 16],
    physicalShape: [16, 16],
    elementCount: 256,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: 1024,
    layerIndex: Math.floor(i / 8),
    role: 'attn_q',
    group: `blk.${Math.floor(i / 8)}`,
    isRawOnly: false,
  }));
  const mockModel: UnifiedModel = {
    id: 'bench.gguf',
    fileName: 'bench.gguf',
    format: 'gguf',
    formatVersion: 'GGUF v3',
    byteSize: 0,
    arch: 'llama',
    alignment: 32,
    endianness: 'le',
    isReadOnly: false,
    warnings: [],
    layoutFlags: [],
    metadata: [],
    tensors,
    byteMapSegments: [],
    graph: { nodes: [], edges: [] },
    totalParams: tensorCount * 256,
  };

  // Before: O(T^2) linear .find() lookups
  const t0 = performance.now();
  let linearHits = 0;
  for (const t of tensors) {
    if (tensors.find((x) => x.name === t.name)) linearHits++;
  }
  const linearMs = performance.now() - t0;

  // After: O(T) Map-indexed lookups via getMatchedDiffTensors
  const t1 = performance.now();
  const pairs = getMatchedDiffTensors(mockModel, mockModel);
  const indexedMs = performance.now() - t1;

  assert.equal(linearHits, tensorCount);
  assert.equal(pairs.length, tensorCount);
  assert.ok(
    indexedMs < linearMs,
    `Expected indexed lookup (${indexedMs.toFixed(2)}ms) to be faster than linear scan (${linearMs.toFixed(2)}ms)`,
  );

  // Before vs After scalar diffing: full diffArray allocation vs zero-diffArray stats
  const a = new Float32Array(262_144);
  const b = new Float32Array(262_144);
  for (let i = 0; i < a.length; i++) {
    a[i] = (i % 97) * 0.01;
    b[i] = a[i] + 0.002;
  }
  const dFull = computePairwiseDiff(a, b);
  const dStats = computePairwiseDiffStats(a, b);
  assert.equal(dFull.diffArray.byteLength, 262_144 * 4);
  assert.equal('diffArray' in dStats, false);
  assert.equal(dStats.cosineSimilarity, dFull.cosineSimilarity);
  assert.equal(dStats.maxAbsDiff, dFull.maxAbsDiff);
});
