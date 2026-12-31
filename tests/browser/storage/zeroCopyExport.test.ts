import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildBlobFromCompositeSegments,
  buildBlobPartsFromCompositeSegments,
  CompositeByteSliceSource,
  FileByteSliceSource,
  MemoryByteSliceSource,
  PriorityBytePatch,
  segmentsSupportBlobSlice,
  toBlobPart,
} from '../../../src/core/storage/byteSource';
import {
  parseSafetensors,
  parseSafetensorsStreaming,
  parseShardedSafetensorsStreaming,
  serializeSafetensors,
  serializeSafetensorsStreamingParts,
} from '../../../src/core/formats/formatsCodec';
import type { StreamingSerializableTensor } from '../../../src/core/formats/ggufCodec';
import { sha256BytesHex, sha256BytesHexAsync } from '../../../src/core/sha256';
import {
  buildDirtyShardSafetensorsExport,
  buildMergedStreamingTensorSegments,
  MAX_FALLBACK_BLOB_BYTES,
  streamArtifactToDisk,
} from '../../../src/core/streamingExport';
import {
  ByteSliceSource,
  CompositeByteSegment,
  TensorRecord,
} from '../../../src/core/types';
import { verifyExportIntegrity } from '../../../src/core/weightMath';

function makeFloat32Bytes(values: number[]): Uint8Array {
  const f32 = new Float32Array(values);
  return new Uint8Array(f32.buffer.slice(0));
}

function makeFakeFileSource(bytes: Uint8Array, name: string): FileByteSliceSource {
  // File is globally available in Node 20+ and browsers
  const file = new File([toBlobPart(bytes)], name, { type: 'application/octet-stream' });
  return new FileByteSliceSource(file, name);
}

function makeNonSliceableSource(bytes: Uint8Array, name: string): ByteSliceSource {
  return {
    name,
    size: bytes.byteLength,
    async readSlice(start: number, end: number): Promise<Uint8Array> {
      const s = Math.max(0, Math.min(bytes.byteLength, start));
      const e = Math.max(s, Math.min(bytes.byteLength, end));
      return bytes.slice(s, e);
    },
  };
}

// ============================================================================
// Acceptance Criterion 1:
// buildMergedStreamingTensorSegments returns supportsBlobSlice: true when
// layerOverride, expertPatches, or windowed rawOverlays are applied to a
// FileByteSliceSource tensor (and false for non-sliceable sources).
// ============================================================================
test('buildMergedStreamingTensorSegments computes supportsBlobSlice dynamically for FileByteSliceSource with layerOverride, expertPatches, and windowed rawOverlays', async () => {
  const diskData = new Uint8Array(2048);
  for (let i = 0; i < diskData.length; i++) diskData[i] = (i * 7 + 3) & 0xff;
  const fileSource = makeFakeFileSource(diskData, 'model.safetensors');
  const proceduralSource = makeNonSliceableSource(diskData, 'procedural.gguf');

  const baseTensor: TensorRecord = {
    name: 'blk.0.ffn_gate_exps.weight',
    dtype: 'F32',
    physicalShape: [2, 16, 16],
    logicalShape: [2, 16, 16],
    elementCount: 512,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: 2048,
    layerIndex: 0,
    role: 'ffn_gate',
    group: 'blk.0',
    isRawOnly: false,
    source: fileSource,
    isDiskBacked: true,
  };

  const st: StreamingSerializableTensor = {
    name: baseTensor.name,
    dtype: baseTensor.dtype,
    logicalShape: baseTensor.logicalShape,
    byteLength: baseTensor.byteLength,
    source: fileSource,
    sourceByteOffset: 0,
  };

  // 1a. Windowed rawOverlay on FileByteSliceSource
  const windowedOverlay = new Uint8Array(256).fill(0xaa);
  const windowedRes = buildMergedStreamingTensorSegments(baseTensor, st, {
    rawOverlay: windowedOverlay,
    isWindowed: true,
  });
  assert.equal(windowedRes.supportsBlobSlice, true);
  assert.ok(windowedRes.segments.length >= 2);

  // 1b. MoE expertPatches on FileByteSliceSource
  const expertPatches: PriorityBytePatch[] = [
    { offset: 512, bytes: new Uint8Array(128).fill(0xbb), priority: 20 },
  ];
  const expertRes = buildMergedStreamingTensorSegments(baseTensor, st, {
    expertPatches,
  });
  assert.equal(expertRes.supportsBlobSlice, true);

  // 1c. layerOverride + expertPatches + windowed rawOverlay all active simultaneously
  const layerOverride: CompositeByteSegment[] = [
    { kind: 'slice', source: fileSource, start: 0, length: 1024 },
    { kind: 'zeros', length: 256 },
    { kind: 'slice', source: fileSource, start: 1280, length: 768 },
  ];
  const combinedRes = buildMergedStreamingTensorSegments(baseTensor, st, {
    rawOverlay: windowedOverlay,
    isWindowed: true,
    layerOverride,
    expertPatches,
  });
  assert.equal(combinedRes.supportsBlobSlice, true);

  // Verify the resulting Blob matches CompositeByteSliceSource byte-for-byte
  const blob = buildBlobFromCompositeSegments(combinedRes.segments);
  const blobBytes = new Uint8Array(await blob.arrayBuffer());
  const compositeBytes = await new CompositeByteSliceSource(combinedRes.segments).readSlice(0, 2048);
  assert.deepEqual(blobBytes, compositeBytes);
  assert.equal(blobBytes[0], 0xaa);
  assert.equal(blobBytes[512], 0xbb);
  assert.equal(blobBytes[1024], 0x00);

  // 1d. Non-sliceable procedural ByteSliceSource must return supportsBlobSlice: false
  const proceduralTensor: TensorRecord = { ...baseTensor, source: proceduralSource };
  const proceduralSt: StreamingSerializableTensor = { ...st, source: proceduralSource };
  const procRes = buildMergedStreamingTensorSegments(proceduralTensor, proceduralSt, {
    rawOverlay: windowedOverlay,
    isWindowed: true,
  });
  assert.equal(procRes.supportsBlobSlice, false);
});

// ============================================================================
// Acceptance Criterion 2:
// Segment-to-Blob assembly produces byte-identical output to
// CompositeByteSliceSource.readSlice for mixed 'slice', 'bytes', and 'zeros'
// segments (including >64 KB zero spans and subarray views).
// ============================================================================
test('buildBlobFromCompositeSegments produces byte-identical output to CompositeByteSliceSource.readSlice across mixed slice, bytes, and zeros segments', async () => {
  const backing = new Uint8Array(4096);
  for (let i = 0; i < backing.length; i++) backing[i] = (i * 31 + 17) & 0xff;
  const fileSrc = makeFakeFileSource(backing, 'backing.bin');
  const memSrc = new MemoryByteSliceSource(backing, 'mem.bin');

  // Non-zero byteOffset subarray view to ensure offset/length are respected
  const inlineFull = new Uint8Array(512);
  for (let i = 0; i < inlineFull.length; i++) inlineFull[i] = (0xf0 ^ (i & 0xff)) & 0xff;
  const inlineSubarray = inlineFull.subarray(73, 73 + 199);

  // Include a >64 KB zero span to verify shared zero buffer chunking
  const segments: CompositeByteSegment[] = [
    { kind: 'bytes', bytes: inlineSubarray },
    { kind: 'slice', source: fileSrc, start: 123, length: 777 },
    { kind: 'zeros', length: 70_000 },
    { kind: 'slice', source: memSrc, start: 2048, length: 512 },
    { kind: 'zeros', length: 19 },
    { kind: 'bytes', bytes: inlineFull.subarray(0, 32) },
  ];

  assert.equal(segmentsSupportBlobSlice(segments), true);
  const parts = buildBlobPartsFromCompositeSegments(segments);
  // First part must be the exact subarray reference (zero copy)
  assert.strictEqual(parts[0], inlineSubarray);

  const blob = buildBlobFromCompositeSegments(segments);
  const composite = new CompositeByteSliceSource(segments, 'mixed.bin');
  assert.equal(blob.size, composite.size);

  const blobBytes = new Uint8Array(await blob.arrayBuffer());
  const readBytes = await composite.readSlice(0, composite.size);
  assert.deepEqual(blobBytes, readBytes);
});

// ============================================================================
// Acceptance Criterion 3:
// Editing one tensor in a 3-shard SafeTensors model exports only the modified
// shard by default, preserves untouched shards, and emits an updated
// model.safetensors.index.json when byte offsets/sizes change.
// ============================================================================
test('Dirty-shard SafeTensors export rewrites only the modified shard in a 3-shard model and emits updated index.json on size change', async () => {
  const shard1Bytes = serializeSafetensors([], [
    { name: 'blk.0.attn_q.weight', dtype: 'F32', logicalShape: [2, 2], rawBytes: makeFloat32Bytes([1, 2, 3, 4]) },
    { name: 'blk.0.attn_k.weight', dtype: 'F32', logicalShape: [2, 2], rawBytes: makeFloat32Bytes([5, 6, 7, 8]) },
  ]);
  const shard2Bytes = serializeSafetensors([], [
    { name: 'blk.1.attn_q.weight', dtype: 'F32', logicalShape: [2, 2], rawBytes: makeFloat32Bytes([9, 10, 11, 12]) },
    { name: 'blk.1.attn_k.weight', dtype: 'F32', logicalShape: [2, 2], rawBytes: makeFloat32Bytes([13, 14, 15, 16]) },
  ]);
  const shard3Bytes = serializeSafetensors([], [
    { name: 'blk.2.attn_q.weight', dtype: 'F32', logicalShape: [2, 2], rawBytes: makeFloat32Bytes([17, 18, 19, 20]) },
    { name: 'blk.2.attn_k.weight', dtype: 'F32', logicalShape: [2, 2], rawBytes: makeFloat32Bytes([21, 22, 23, 24]) },
  ]);

  const src1 = makeFakeFileSource(shard1Bytes, 'model-00001-of-00003.safetensors');
  const src2 = makeFakeFileSource(shard2Bytes, 'model-00002-of-00003.safetensors');
  const src3 = makeFakeFileSource(shard3Bytes, 'model-00003-of-00003.safetensors');

  const shardedModel = await parseShardedSafetensorsStreaming([src1, src2, src3]);
  assert.equal(shardedModel.sourceFiles?.length, 3);
  assert.equal(shardedModel.tensors.length, 6);

  // Edit ONE tensor in shard 2 (same size/dtype)
  const editedName = 'blk.1.attn_q.weight';
  const editedBytes = makeFloat32Bytes([99, 100, 101, 102]);
  const modifiedNames = new Set([editedName]);
  const rawOverlays = new Map<string, Uint8Array>([[editedName, editedBytes]]);

  const streamTensors: StreamingSerializableTensor[] = shardedModel.tensors.map((t) =>
    t.name === editedName
      ? {
          name: t.name,
          dtype: t.dtype,
          logicalShape: t.logicalShape,
          byteLength: editedBytes.byteLength,
          rawBytes: editedBytes,
        }
      : {
          name: t.name,
          dtype: t.dtype,
          logicalShape: t.logicalShape,
          byteLength: t.byteLength,
          source: t.source,
          sourceByteOffset: t.byteOffset,
        },
  );

  const result = await buildDirtyShardSafetensorsExport({
    model: shardedModel,
    streamTensors,
    metadataState: shardedModel.metadata,
    modifiedTensorNames: modifiedNames,
    promotedTensorNames: new Set(),
    rawOverlays,
    windowedTensors: new Set(),
    layerBinaryOverrides: new Map(),
    hasAnyNonFinite: false,
    allowNonFinite: false,
  });

  assert.equal(result.report.passed, true);
  assert.deepEqual(result.shardExport.dirtyShardNames, ['model-00002-of-00003.safetensors']);
  assert.deepEqual(result.shardExport.untouchedShardNames, [
    'model-00001-of-00003.safetensors',
    'model-00003-of-00003.safetensors',
  ]);
  assert.equal(result.shardExport.indexUpdated, false);
  assert.equal(result.shardExport.artifacts.length, 1);

  const exportedShard2 = result.shardExport.artifacts[0];
  assert.equal(exportedShard2.fileName, 'model-00002-of-00003.safetensors');
  assert.ok(exportedShard2.blob, 'Dirty shard must have zero-RAM file-backed Blob');

  // Re-parse exported shard 2 and verify edited + untouched tensors
  const reparsedShard2 = await parseSafetensorsStreaming(exportedShard2.streamSource, exportedShard2.fileName);
  assert.equal(reparsedShard2.tensors.length, 2);
  const reparsedEdited = reparsedShard2.tensors.find((t) => t.name === editedName)!;
  const reparsedUntouched = reparsedShard2.tensors.find((t) => t.name === 'blk.1.attn_k.weight')!;
  const readEdited = await exportedShard2.streamSource.readSlice(
    reparsedEdited.byteOffset,
    reparsedEdited.byteOffset + reparsedEdited.byteLength,
  );
  const readUntouched = await exportedShard2.streamSource.readSlice(
    reparsedUntouched.byteOffset,
    reparsedUntouched.byteOffset + reparsedUntouched.byteLength,
  );
  assert.deepEqual(readEdited, editedBytes);
  assert.deepEqual(readUntouched, makeFloat32Bytes([13, 14, 15, 16]));

  // Now promote blk.1.attn_q.weight to F64 (changes byteLength -> must emit updated model.safetensors.index.json)
  const promotedBytes = new Uint8Array(new Float64Array([99, 100, 101, 102]).buffer);
  const promotedStreamTensors = streamTensors.map((st) =>
    st.name === editedName
      ? { ...st, dtype: 'F64', byteLength: promotedBytes.byteLength, rawBytes: promotedBytes }
      : st,
  );
  const promotedResult = await buildDirtyShardSafetensorsExport({
    model: shardedModel,
    streamTensors: promotedStreamTensors,
    metadataState: shardedModel.metadata,
    modifiedTensorNames: modifiedNames,
    promotedTensorNames: new Set([editedName]),
    rawOverlays: new Map([[editedName, promotedBytes]]),
    windowedTensors: new Set(),
    layerBinaryOverrides: new Map(),
    hasAnyNonFinite: false,
    allowNonFinite: false,
  });

  assert.equal(promotedResult.report.passed, true);
  assert.equal(promotedResult.shardExport.indexUpdated, true);
  assert.equal(promotedResult.shardExport.artifacts.length, 2);
  const indexArtifact = promotedResult.shardExport.artifacts.find(
    (a) => a.fileName === 'model.safetensors.index.json',
  );
  assert.ok(indexArtifact && indexArtifact.bytes, 'Updated model.safetensors.index.json must be emitted');
  const parsedIndex = JSON.parse(new TextDecoder().decode(indexArtifact.bytes)) as {
    metadata: { total_size: number };
    weight_map: Record<string, string>;
  };
  // 5 F32 tensors * 16B + 1 F64 tensor * 32B = 112B
  assert.equal(parsedIndex.metadata.total_size, 112);
  assert.equal(parsedIndex.weight_map['blk.0.attn_q.weight'], 'model-00001-of-00003.safetensors');
  assert.equal(parsedIndex.weight_map['blk.1.attn_q.weight'], 'model-00002-of-00003.safetensors');
  assert.equal(parsedIndex.weight_map['blk.2.attn_k.weight'], 'model-00003-of-00003.safetensors');
});

// ============================================================================
// Acceptance Criterion 4:
// streamArtifactToDisk passes slices directly to writable.write without extra
// 4 MB allocations, and serializeSafetensorsStreamingParts does not copy
// t.rawBytes.
// ============================================================================
test('streamArtifactToDisk passes readSlice buffers directly to writable.write without extra copies and preserves 1.5 GB guard for non-sliceable streams', async () => {
  const returnedSlices: Uint8Array[] = [];
  const writtenChunks: BufferSource[] = [];
  const totalBytes = 6 * 1024 * 1024; // 6 MB -> 2 chunks (4 MB + 2 MB)

  const fakeStreamSource: ByteSliceSource = {
    name: 'test.gguf',
    size: totalBytes,
    async readSlice(start: number, end: number): Promise<Uint8Array> {
      const slice = new Uint8Array(end - start);
      slice[0] = (start >>> 20) & 0xff;
      returnedSlices.push(slice);
      return slice;
    },
  };

  let closed = false;
  const fakeWin = {
    async showSaveFilePicker() {
      return {
        async createWritable() {
          return {
            async write(chunk: BufferSource) {
              writtenChunks.push(chunk);
            },
            async close() {
              closed = true;
            },
            async abort() {},
          };
        },
      };
    },
  };

  const progress: number[] = [];
  const mode = await streamArtifactToDisk(
    {
      fileName: 'test.gguf',
      streamSource: fakeStreamSource,
      isStreamingExport: true,
      report: { passed: true },
    },
    (pct) => progress.push(pct),
    { win: fakeWin },
  );

  assert.equal(mode, 'picker');
  assert.equal(closed, true);
  assert.equal(writtenChunks.length, 2);
  // Strict reference equality proves ZERO extra copy between readSlice and writable.write
  assert.strictEqual(writtenChunks[0], returnedSlices[0]);
  assert.strictEqual(writtenChunks[1], returnedSlices[1]);
  assert.deepEqual(progress, [67, 100]);

  // Verify non-FSA browser still uses zero-RAM artifact.blob even when > 1.5 GB
  let downloadedBlob: Blob | null = null;
  const fakeLargeBlob = { size: MAX_FALLBACK_BLOB_BYTES + 1024 } as Blob;
  const largeBlobMode = await streamArtifactToDisk(
    {
      fileName: 'large-edited.gguf',
      blob: fakeLargeBlob,
      streamSource: { name: 'large-edited.gguf', size: MAX_FALLBACK_BLOB_BYTES + 1024, async readSlice() { return new Uint8Array(0); } },
      isStreamingExport: true,
      report: { passed: true },
    },
    () => {},
    {
      win: {},
      onDownloadBlob: (b) => {
        downloadedBlob = b;
      },
    },
  );
  assert.equal(largeBlobMode, 'blob');
  assert.strictEqual(downloadedBlob, fakeLargeBlob);

  // Verify 1.5 GB guard still blocks non-file-backed procedural streams (artifact.blob === undefined)
  await assert.rejects(
    () =>
      streamArtifactToDisk(
        {
          fileName: 'procedural.gguf',
          streamSource: { name: 'procedural.gguf', size: MAX_FALLBACK_BLOB_BYTES + 1, async readSlice() { return new Uint8Array(0); } },
          isStreamingExport: true,
          report: { passed: true },
        },
        () => {},
        { win: {} },
      ),
    /exceeds browser Blob fallback limit/i,
  );
});

test('serializeSafetensorsStreamingParts does not copy t.rawBytes', () => {
  const rawA = makeFloat32Bytes([1, 2, 3, 4]);
  const rawBFull = makeFloat32Bytes([0, 5, 6, 7, 8, 0]);
  const rawBSub = rawBFull.subarray(4, 20); // non-zero byteOffset subarray

  const { parts } = serializeSafetensorsStreamingParts([], [
    { name: 'a', dtype: 'F32', logicalShape: [4], byteLength: rawA.byteLength, rawBytes: rawA },
    { name: 'b', dtype: 'F32', logicalShape: [4], byteLength: rawBSub.byteLength, rawBytes: rawBSub },
  ]);

  assert.equal(parts.length, 3);
  assert.strictEqual(parts[1], rawA, 'rawA must be passed directly without copying');
  assert.strictEqual(parts[2], rawBSub, 'subarray rawBSub must be passed directly without copying');
});

// ============================================================================
// Acceptance Criterion 5:
// parseSafetensors uses zero-copy subarray, and verifyExportIntegrity runs
// async Web Crypto SHA-256 verification cleanly.
// ============================================================================
test('parseSafetensors uses zero-copy subarray and verifyExportIntegrity hashes asynchronously via Web Crypto', async () => {
  const rawW1 = makeFloat32Bytes([1.25, -2.5, 3.75, 0.5]);
  const rawW2 = makeFloat32Bytes([10, 20, 30, 40]);
  const fullBytes = serializeSafetensors([], [
    { name: 'w1', dtype: 'F32', logicalShape: [2, 2], rawBytes: rawW1 },
    { name: 'w2', dtype: 'F32', logicalShape: [2, 2], rawBytes: rawW2 },
  ]);

  const parsed = parseSafetensors(fullBytes, 'compact.safetensors');
  assert.equal(parsed.tensors.length, 2);
  // Zero-copy subarray shares the underlying ArrayBuffer of fullBytes
  assert.strictEqual(parsed.tensors[0].rawBytes?.buffer, fullBytes.buffer);
  assert.strictEqual(parsed.tensors[1].rawBytes?.buffer, fullBytes.buffer);
  assert.ok((parsed.tensors[0].rawBytes?.byteOffset ?? 0) > 0);

  // Verify sha256BytesHexAsync matches synchronous sha256BytesHex on subarray views
  const syncHex = sha256BytesHex(parsed.tensors[1].rawBytes!);
  const asyncHex = await sha256BytesHexAsync(parsed.tensors[1].rawBytes!);
  assert.equal(asyncHex, syncHex);

  // Spy on crypto.subtle.digest to confirm verifyExportIntegrity uses async Web Crypto
  let subtleDigestCalls = 0;
  const origDigest = globalThis.crypto.subtle.digest.bind(globalThis.crypto.subtle);
  globalThis.crypto.subtle.digest = (async (algorithm: AlgorithmIdentifier, data: BufferSource) => {
    subtleDigestCalls++;
    return origDigest(algorithm, data);
  }) as typeof globalThis.crypto.subtle.digest;

  try {
    const editedW1 = makeFloat32Bytes([9.0, -2.5, 3.75, 0.5]);
    const exportedBytes = serializeSafetensors([], [
      { name: 'w1', dtype: 'F32', logicalShape: [2, 2], rawBytes: editedW1 },
      { name: 'w2', dtype: 'F32', logicalShape: [2, 2], rawBytes: parsed.tensors[1].rawBytes! },
    ]);

    const report = await verifyExportIntegrity(
      parsed,
      exportedBytes,
      'safetensors',
      new Set(['w1']),
      new Set(),
      false,
      false,
    );

    assert.equal(report.passed, true);
    assert.equal(report.verifiedUntouchedCount, 1);
    assert.equal(report.untouchedTensorCount, 1);
    assert.equal(report.modifiedTensorCount, 1);
    assert.ok(subtleDigestCalls >= 4, `Expected async crypto.subtle.digest calls, got ${subtleDigestCalls}`);

    // Verify toBlobPart returns exportedBytes directly without copying
    assert.strictEqual(toBlobPart(exportedBytes), exportedBytes);
  } finally {
    globalThis.crypto.subtle.digest = origDigest;
  }
});
