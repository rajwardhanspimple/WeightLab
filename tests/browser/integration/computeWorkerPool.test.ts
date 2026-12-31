import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ComputeWorkerPool,
  getDefaultWorkerPoolSize,
  type WorkerLike,
} from '../../../src/core/computeWorkerPool';
import { evaluateLayerExpertsKL } from '../../../src/engines/experts/expertEvaluator';
import { parseSafetensors, serializeSafetensors } from '../../../src/core/formats/formatsCodec';
import type { SerializableTensor } from '../../../src/core/formats/ggufCodec';
import { analyzeMoEExpertHealth, extractMoEArchitecture } from '../../../src/engines/moe/moeEngine';
import {
  estimateSpectralAlphaLarge,
  estimateSpectralAlphaLargeAsync,
  scanLayerExpertsDeepHealth,
} from '../../../src/engines/moe/moeHealthEngine';
import { Sha256, sha256ByteSourceRange } from '../../../src/core/sha256';
import { createMemoryByteSource, type ByteSliceSource, type UnifiedModel } from '../../../src/core/types';
import { sha256Bytes, verifyExportIntegrity } from '../../../src/core/weightMath';

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError';
}

function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function buildTinySafetensorsModel(tensorCount = 12): UnifiedModel {
  const serializable: SerializableTensor[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const vals = new Float32Array(64);
    for (let j = 0; j < vals.length; j++) vals[j] = ((i + 1) * (j + 1)) * 0.01;
    serializable.push({
      name: `layer.${i}.weight`,
      dtype: 'F32',
      logicalShape: [8, 8],
      rawBytes: new Uint8Array(vals.buffer.slice(0)),
    });
  }
  const bytes = serializeSafetensors([], serializable);
  return parseSafetensors(bytes, 'test.safetensors');
}

function buildTinyMoEModel(expertCount = 20): UnifiedModel {
  const rows = 16;
  const cols = 32;
  const makePacked3D = (name: string, seedOffset: number): SerializableTensor => {
    const count = expertCount * rows * cols;
    const vals = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      vals[i] = Math.sin((i + 1 + seedOffset) * 0.13) * 0.25;
    }
    return {
      name,
      dtype: 'F32',
      logicalShape: [expertCount, rows, cols],
      rawBytes: new Uint8Array(vals.buffer.slice(0)),
    };
  };

  const routerVals = new Float32Array(expertCount * cols);
  for (let i = 0; i < routerVals.length; i++) routerVals[i] = Math.cos((i + 1) * 0.09) * 0.15;
  const serializable: SerializableTensor[] = [
    {
      name: 'blk.0.ffn_gate_inp.weight',
      dtype: 'F32',
      logicalShape: [expertCount, cols],
      rawBytes: new Uint8Array(routerVals.buffer.slice(0)),
    },
    makePacked3D('blk.0.ffn_gate_exps.weight', 1),
    makePacked3D('blk.0.ffn_up_exps.weight', 100),
    makePacked3D('blk.0.ffn_down_exps.weight', 200),
  ];
  const bytes = serializeSafetensors([], serializable);
  return parseSafetensors(bytes, 'test-moe.safetensors');
}

test('sha256Bytes passes standard Uint8Array view directly to crypto.subtle.digest without full-buffer copy', async () => {
  const backing = new ArrayBuffer(4096);
  const full = new Uint8Array(backing);
  for (let i = 0; i < full.length; i++) full[i] = (i * 31 + 7) & 0xff;
  const view = full.subarray(257, 257 + 1024);

  const subtle = globalThis.crypto.subtle;
  const origDigest = subtle.digest.bind(subtle);
  let capturedInput: unknown = null;
  subtle.digest = (async (algorithm: AlgorithmIdentifier, data: BufferSource) => {
    capturedInput = data;
    return origDigest(algorithm, data);
  }) as typeof subtle.digest;

  try {
    const digest = await sha256Bytes(view);
    assert.ok(capturedInput instanceof Uint8Array, 'Expected Uint8Array view passed directly to subtle.digest');
    assert.strictEqual(capturedInput.buffer, backing, 'Expected zero-copy: same underlying ArrayBuffer');
    assert.strictEqual(capturedInput.byteOffset, 257);
    assert.strictEqual(capturedInput.byteLength, 1024);

    const expectedHex = new Sha256().update(view).toHex();
    assert.strictEqual(bytesToHex(digest), expectedHex);
  } finally {
    subtle.digest = origDigest;
  }
});

test('sha256Bytes copies only when backed by SharedArrayBuffer and produces identical digest', async () => {
  if (typeof SharedArrayBuffer === 'undefined') return;
  const sab = new SharedArrayBuffer(512);
  const view = new Uint8Array(sab, 64, 256);
  for (let i = 0; i < view.length; i++) view[i] = (i * 17 + 3) & 0xff;

  const digest = await sha256Bytes(view);
  const expectedHex = new Sha256().update(view).toHex();
  assert.strictEqual(bytesToHex(digest), expectedHex);
});

test('sha256ByteSourceRange stops promptly and rejects with AbortError on pre-aborted and mid-stream signals', async () => {
  const payload = new Uint8Array(32768);
  for (let i = 0; i < payload.length; i++) payload[i] = i & 0xff;
  const memSource = createMemoryByteSource(payload, 'mem.bin');

  // Pre-aborted
  const preController = new AbortController();
  preController.abort();
  await assert.rejects(
    () => sha256ByteSourceRange(memSource, 0, payload.byteLength, 4096, preController.signal),
    isAbortError,
  );

  // Mid-stream abort after chunk 1
  const midController = new AbortController();
  let reads = 0;
  const countingSource: ByteSliceSource = {
    size: payload.byteLength,
    name: 'counting.bin',
    async readSlice(start, end) {
      reads++;
      if (reads === 1) midController.abort();
      return memSource.readSlice(start, end);
    },
  };
  await assert.rejects(
    () => sha256ByteSourceRange(countingSource, 0, payload.byteLength, 4096, midController.signal),
    isAbortError,
  );
  assert.strictEqual(reads, 1, 'Expected sha256ByteSourceRange to stop immediately after aborted chunk');
});

test('verifyExportIntegrity supports AbortSignal and preserves caller ArrayBuffers', async () => {
  const model = buildTinySafetensorsModel(12);
  const exportedBytes = serializeSafetensors(
    model.metadata,
    model.tensors.map((t) => ({
      name: t.name,
      dtype: t.dtype,
      logicalShape: t.logicalShape,
      rawBytes: t.rawBytes!,
    })),
  );

  const preAbort = new AbortController();
  preAbort.abort();
  await assert.rejects(
    () =>
      verifyExportIntegrity(
        model,
        exportedBytes,
        'safetensors',
        new Set(),
        new Set(),
        false,
        false,
        model.metadata,
        undefined,
        preAbort.signal,
      ),
    isAbortError,
  );

  const report = await verifyExportIntegrity(
    model,
    exportedBytes,
    'safetensors',
    new Set(),
    new Set(),
    false,
    false,
    model.metadata,
  );
  assert.strictEqual(report.passed, true);
  assert.strictEqual(report.verifiedUntouchedCount, model.tensors.length);
  assert.ok(exportedBytes.buffer.byteLength > 0, 'Caller exportedBytes buffer must not be detached');
  for (const t of model.tensors) {
    assert.ok(t.rawBytes!.buffer.byteLength > 0, 'Caller tensor rawBytes buffer must not be detached');
  }
});

test('estimateSpectralAlphaLargeAsync matches sync output, supports AbortSignal, and never detaches buffer', async () => {
  const n = 64;
  const w = new Float32Array(n * n);
  for (let i = 0; i < w.length; i++) w[i] = Math.sin((i + 1) * 0.07) * 0.5;

  const syncEst = estimateSpectralAlphaLarge(w, n, n, { seed: 42 });
  const asyncEst = await estimateSpectralAlphaLargeAsync(w, n, n, { seed: 42 });
  assert.deepStrictEqual(asyncEst, syncEst);
  assert.strictEqual(w.buffer.byteLength, n * n * 4, 'Caller Float32Array buffer must remain attached');

  const controller = new AbortController();
  controller.abort();
  await assert.rejects(
    () => estimateSpectralAlphaLargeAsync(w, n, n, { seed: 42, signal: controller.signal }),
    isAbortError,
  );
});

test('scanLayerExpertsDeepHealth stops within one batch on AbortSignal and succeeds when not aborted', async () => {
  const model = buildTinyMoEModel(16);
  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'Expected MoE architecture');
  const healthReport = analyzeMoEExpertHealth(arch);

  const preAbort = new AbortController();
  preAbort.abort();
  await assert.rejects(
    () =>
      scanLayerExpertsDeepHealth({
        arch,
        healthReport,
        layerIndex: 0,
        maxExperts: 12,
        signal: preAbort.signal,
      }),
    isAbortError,
  );

  const midAbort = new AbortController();
  let progressCalls = 0;
  await assert.rejects(
    () =>
      scanLayerExpertsDeepHealth({
        arch,
        healthReport,
        layerIndex: 0,
        maxExperts: 12,
        signal: midAbort.signal,
        onProgress: (done) => {
          progressCalls++;
          if (done >= 4) midAbort.abort();
        },
      }),
    isAbortError,
  );
  assert.ok(progressCalls <= 2, `Expected abort after first batch (<=2 progress updates), got ${progressCalls}`);

  const completed = await scanLayerExpertsDeepHealth({
    arch,
    healthReport,
    layerIndex: 0,
    maxExperts: 8,
  });
  assert.ok(completed);
  assert.strictEqual(completed.layerIndex, 0);
  assert.strictEqual(completed.scannedCount, 8);
});

test('evaluateLayerExpertsKL supports AbortSignal and produces exact finite report when not aborted', async () => {
  const model = buildTinyMoEModel(20);
  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'Expected MoE architecture');

  const preAbort = new AbortController();
  preAbort.abort();
  await assert.rejects(
    () =>
      evaluateLayerExpertsKL({
        activeModel: model,
        moeArch: arch,
        layerIndex: 0,
        baselineModel: null,
        signal: preAbort.signal,
      }),
    isAbortError,
  );

  const report = await evaluateLayerExpertsKL({
    activeModel: model,
    moeArch: arch,
    layerIndex: 0,
    baselineModel: null,
  });
  assert.strictEqual(report.expertCount, 20);
  assert.strictEqual(report.experts.length, 20);
  assert.ok(Number.isFinite(report.meanKL));
});

test('ComputeWorkerPool enforces pool sizing, concurrency, queued abort, and active worker termination on abort', async () => {
  const defaultSize = getDefaultWorkerPoolSize();
  assert.ok(defaultSize >= 1 && defaultSize <= 4);

  let createdWorkers = 0;
  let terminatedWorkers = 0;
  const pendingMessages: { worker: WorkerLike; id: number; resolve: (val: unknown) => void }[] = [];

  const pool = new ComputeWorkerPool({
    maxWorkers: 2,
    workerFactory: () => {
      createdWorkers++;
      const w: WorkerLike = {
        onmessage: null,
        onerror: null,
        postMessage(msg: unknown) {
          const req = msg as { id: number };
          pendingMessages.push({
            worker: w,
            id: req.id,
            resolve: (val) => {
              w.onmessage?.({ data: { id: req.id, ok: true, result: val } });
            },
          });
        },
        terminate() {
          terminatedWorkers++;
        },
      };
      return w;
    },
  });

  const c1 = new AbortController();
  const c2 = new AbortController();
  const c3 = new AbortController();

  const p1 = pool.run<string>({ type: 'hashBytesHex', bytes: new Uint8Array([1]) }, () => 'fallback', { signal: c1.signal });
  const p2 = pool.run<string>({ type: 'hashBytesHex', bytes: new Uint8Array([2]) }, () => 'fallback', { signal: c2.signal });
  const p3 = pool.run<string>({ type: 'hashBytesHex', bytes: new Uint8Array([3]) }, () => 'fallback', { signal: c3.signal });

  assert.strictEqual(createdWorkers, 2, 'Pool should cap active workers at maxWorkers=2');
  assert.strictEqual(pool.queuedTaskCount, 1, 'Third task should be queued');

  // Abort queued task #3 before it starts
  c3.abort();
  await assert.rejects(() => p3, isAbortError);
  assert.strictEqual(pool.queuedTaskCount, 0);
  assert.strictEqual(terminatedWorkers, 0, 'Aborting queued task should not terminate busy workers');

  // Abort running task #1 -> terminates worker immediately
  c1.abort();
  await assert.rejects(() => p1, isAbortError);
  assert.strictEqual(terminatedWorkers, 1, 'Aborting running task must terminate its worker');

  // Resolve running task #2
  pendingMessages[1]!.resolve('ok-2');
  assert.strictEqual(await p2, 'ok-2');

  // Submit tasks #4 and #5 concurrently -> reuses surviving idle worker and spawns replacement worker #3
  const p4 = pool.run<string>({ type: 'hashBytesHex', bytes: new Uint8Array([4]) }, () => 'fallback');
  const p5 = pool.run<string>({ type: 'hashBytesHex', bytes: new Uint8Array([5]) }, () => 'fallback');
  assert.strictEqual(createdWorkers, 3, 'Pool should spawn replacement worker when capacity is needed');
  pendingMessages[2]!.resolve('ok-4');
  pendingMessages[3]!.resolve('ok-5');
  assert.strictEqual(await p4, 'ok-4');
  assert.strictEqual(await p5, 'ok-5');

  pool.dispose();
});
