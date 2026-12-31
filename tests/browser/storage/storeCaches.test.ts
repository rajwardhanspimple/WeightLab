import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  parseSafetensorsStreaming,
  parseShardedSafetensorsStreaming,
  serializeSafetensors,
} from '../../../src/core/formats/formatsCodec';
import { buildInferredArchitectureGraph, serializeGGUF } from '../../../src/core/formats/ggufCodec';
import { encodeFloat32ToTensorBytes } from '../../../src/core/formats/quantCodecs';
import {
  ByteBoundedLruCache,
  CountBoundedLruCache,
  createPreviewLruCache,
  hydrateDiskBackedTensorFloats,
  loadGradientFileModel,
  loadTensorPreviewIntoCache,
  MAX_DONOR_MODEL_CACHE_ENTRIES,
  selectDemandPreviewTensorNames,
} from '../../../src/core/storeCaches';
import { ByteSliceSource, TensorRecord, UnifiedModel } from '../../../src/core/types';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');

function makeDelayedShardSource(
  bytes: Uint8Array,
  name: string,
  delayMs: number,
  tracker: { current: number; max: number; reads: number },
): ByteSliceSource {
  return {
    name,
    size: bytes.byteLength,
    async readSlice(start: number, end: number): Promise<Uint8Array> {
      tracker.current++;
      tracker.reads++;
      if (tracker.current > tracker.max) tracker.max = tracker.current;
      try {
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        return bytes.subarray(start, Math.min(end, bytes.byteLength));
      } finally {
        tracker.current--;
      }
    },
  };
}

function makeLargeStreamingMockFile(headerPrefixBytes: Uint8Array, virtualSize: number, name: string): File {
  const blobLike = {
    name,
    size: virtualSize,
    type: 'application/octet-stream',
    lastModified: 0,
    async arrayBuffer(): Promise<ArrayBuffer> {
      throw new Error('file.arrayBuffer() must not be called for files larger than STREAMING_THRESHOLD_BYTES');
    },
    slice(start = 0, end = virtualSize): Blob {
      const s = Math.max(0, start);
      const e = Math.min(virtualSize, end);
      const len = Math.max(0, e - s);
      const out = new Uint8Array(len);
      if (s < headerPrefixBytes.byteLength) {
        const copyEnd = Math.min(e, headerPrefixBytes.byteLength);
        out.set(headerPrefixBytes.subarray(s, copyEnd), 0);
      }
      return {
        size: len,
        type: '',
        async arrayBuffer(): Promise<ArrayBuffer> {
          return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
        },
      } as Blob;
    },
  };
  return blobLike as unknown as File;
}

test('parseShardedSafetensorsStreaming parses shards concurrently, preserves deterministic order, and builds graph once', async () => {
  const shardCount = 8;
  const tracker = { current: 0, max: 0, reads: 0 };
  const shardSources: ByteSliceSource[] = [];
  const expectedOffsets: number[] = [];

  // Build 8 shards in reverse order of input to also verify deterministic sorting
  for (let i = 0; i < shardCount; i++) {
    const shardName = `model-0000${i + 1}-of-0000${shardCount}.safetensors`;
    const floats = new Float32Array(64).fill((i + 1) * 0.125);
    const bytes = serializeSafetensors(
      [{ key: i === 0 ? 'architecture' : `shard_meta_${i}`, valueType: 'STRING', value: i === 0 ? 'llama' : `v${i}` }],
      [
        {
          name: `model.layers.${i}.self_attn.q_proj.weight`,
          dtype: 'F16',
          logicalShape: [8, 8],
          rawBytes: encodeFloat32ToTensorBytes(floats, 'F16'),
        },
      ],
    );
    expectedOffsets.push(bytes.byteLength);
    // Reverse delay so later shards finish faster if parsed concurrently
    const delayMs = (shardCount - i) * 6;
    shardSources.push(makeDelayedShardSource(bytes, shardName, delayMs, tracker));
  }

  // Verify skipGraph option skips graph construction on single-shard streaming parse
  const skipped = await parseSafetensorsStreaming(shardSources[0], shardSources[0].name, { skipGraph: true });
  assert.equal(skipped.graph.nodes.length, 0);
  assert.equal(skipped.graph.edges.length, 0);

  // Reset tracker before sharded parse
  tracker.current = 0;
  tracker.max = 0;
  tracker.reads = 0;

  let graphBuildCalls = 0;
  let graphTensorCount = 0;
  const spyBuildGraph = (tensors: TensorRecord[]) => {
    graphBuildCalls++;
    graphTensorCount = tensors.length;
    return buildInferredArchitectureGraph(tensors);
  };

  // Pass shards in reverse order to verify deterministic sorting and offset accumulation
  const merged = await parseShardedSafetensorsStreaming([...shardSources].reverse(), undefined, {
    concurrency: 4,
    buildGraph: spyBuildGraph,
  });

  assert.ok(tracker.max > 1, `Expected concurrent shard parsing (max in-flight > 1), got ${tracker.max}`);
  assert.ok(tracker.max <= 4, `Expected bounded concurrency <= 4, got ${tracker.max}`);
  assert.equal(graphBuildCalls, 1, 'buildInferredArchitectureGraph must be invoked exactly once for merged shards');
  assert.equal(graphTensorCount, shardCount);
  assert.equal(merged.tensors.length, shardCount);

  // Verify exact deterministic shard ordering and virtual byte offsets
  let runningVirtualOffset = 0;
  for (let i = 0; i < shardCount; i++) {
    const expectedShard = `model-0000${i + 1}-of-0000${shardCount}.safetensors`;
    assert.equal(merged.tensors[i].sourceShardName, expectedShard);
    assert.equal(merged.tensors[i].name, `model.layers.${i}.self_attn.q_proj.weight`);
    assert.equal(merged.byteMapSegments[i].byteOffset, runningVirtualOffset + merged.tensors[i].byteOffset);
    runningVirtualOffset += expectedOffsets[i];
  }
  assert.equal(merged.byteSize, runningVirtualOffset);
  assert.equal(merged.arch, 'llama');
});

test('demand-driven previews avoid eager full-model fan-out and enforce bounded LRU eviction', async () => {
  const tensorCount = 250;
  const readCounts = new Map<string, number>();
  const sampleRaw = encodeFloat32ToTensorBytes(new Float32Array(256).fill(0.5), 'F32'); // 1024 bytes

  const tensors: TensorRecord[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const name = i % 10 === 0 ? `blk.${i}.ffn_router.weight` : `blk.${i}.attn_q.weight`;
    const role = i % 10 === 0 ? 'ffn_router' : 'attn_q';
    readCounts.set(name, 0);
    const src: ByteSliceSource = {
      name: 'local-250.safetensors',
      size: sampleRaw.byteLength,
      async readSlice(start: number, end: number): Promise<Uint8Array> {
        readCounts.set(name, (readCounts.get(name) ?? 0) + 1);
        return sampleRaw.subarray(start, Math.min(end, sampleRaw.byteLength));
      },
    };
    tensors.push({
      name,
      dtype: 'F32',
      physicalShape: [16, 16],
      logicalShape: [16, 16],
      elementCount: 256,
      byteOffset: 0,
      relativeOffset: 0,
      byteLength: sampleRaw.byteLength,
      layerIndex: i,
      role,
      group: `blk.${i}`,
      isRawOnly: false,
      source: src,
      isDiskBacked: true,
    });
  }

  const localModel: UnifiedModel = {
    id: 'local_250',
    fileName: 'local-250.safetensors',
    format: 'safetensors',
    formatVersion: 'SafeTensors v1',
    byteSize: tensorCount * sampleRaw.byteLength,
    arch: 'llama',
    alignment: 1,
    endianness: 'le',
    isReadOnly: false,
    warnings: [],
    layoutFlags: [],
    metadata: [],
    tensors,
    byteMapSegments: [],
    graph: { nodes: [], edges: [] },
    totalParams: tensorCount * 256,
    isDiskBacked: true,
  };

  // On initial startup (studio + binary), the store effect must NOT fan out across all 250 tensors
  assert.deepEqual(selectDemandPreviewTensorNames(localModel, 'studio', 'binary', false), []);
  assert.deepEqual(selectDemandPreviewTensorNames(localModel, 'studio', 'heatmap', false), []);
  assert.deepEqual(selectDemandPreviewTensorNames(localModel, 'gradients', 'binary', false), []);

  // Entering 3D Model / 3D Neurons requests unhydrated previews on demand
  assert.equal(selectDemandPreviewTensorNames(localModel, 'studio', '3d-model', false).length, tensorCount);
  assert.equal(selectDemandPreviewTensorNames(localModel, 'studio', '3d-neurons', false).length, tensorCount);

  // Entering MoE requests only MoE role previews on demand (25 router tensors, not all 250)
  assert.equal(selectDemandPreviewTensorNames(localModel, 'moe', 'binary', false).length, 25);

  // Live HF models never fan out client-side preview reads
  const liveHfModel: UnifiedModel = { ...localModel, formatVersion: 'SafeTensors · Live HF' };
  assert.deepEqual(selectDemandPreviewTensorNames(liveHfModel, 'studio', '3d-model', false), []);

  // Loading previews for 7 visible BinaryStack tensors only reads those 7 tensors
  const previewCache = createPreviewLruCache(4 * 1024); // 4 KB cap = 4 tensors of 1 KB each
  for (let i = 0; i < 7; i++) {
    const loaded = await loadTensorPreviewIntoCache(tensors[i], previewCache);
    assert.equal(loaded, true);
  }

  const totalTensorsRead = Array.from(readCounts.values()).filter((c) => c > 0).length;
  assert.equal(totalTensorsRead, 7, 'Only the 7 visible tensors should be read from disk');
  assert.equal(readCounts.get(tensors[200].name), 0, 'Unviewed tensors must have zero disk reads');

  // Verify LRU eviction enforced 4 KB cap and released previewBytes/previewRms on evicted tensors
  assert.equal(previewCache.size, 4);
  assert.equal(previewCache.totalBytes, 4 * 1024);
  assert.equal(tensors[0].previewBytes, undefined, 'Evicted oldest tensor must release previewBytes');
  assert.equal(tensors[0].previewRms, undefined, 'Evicted oldest tensor must release previewRms');
  assert.ok(tensors[6].previewBytes && tensors[6].previewBytes.byteLength === 1024);
  assert.ok((tensors[6].previewRms ?? 0) > 0.49);

  // Clearing the preview cache (as done in activateModel) releases remaining previewBytes
  previewCache.clear();
  assert.equal(previewCache.size, 0);
  assert.equal(previewCache.totalBytes, 0);
  assert.equal(tensors[6].previewBytes, undefined);

  // Frame-0 demo model previews remain intact
  const demo = await loadDemoModel('bigllm_2b_stream');
  assert.ok(demo.tensors.every((t) => Boolean(t.previewBytes && t.previewBytes.byteLength > 0)));
});

test('loadGradientFileModel streams >16 MB SafeTensors and GGUF files without file.arrayBuffer() and hydrates slices on demand', async () => {
  const virtualSize = 20 * 1024 * 1024; // 20 MB > 16 MB threshold

  // 1. SafeTensors > 16 MB (header covers full payload including virtual tail tensor)
  const gradValues = new Float32Array([0.25, -0.5, 1.0, -2.0, 0.125, -0.25, 0.75, -0.125]);
  const gradRaw = encodeFloat32ToTensorBytes(gradValues, 'F32');
  const padBytes = virtualSize;
  const stHeaderObj = {
    'blk.0.attn_q.weight': {
      dtype: 'F32',
      shape: [2, 4],
      data_offsets: [0, gradRaw.byteLength],
    },
    'blk.0.ffn_pad.weight': {
      dtype: 'U8',
      shape: [padBytes],
      data_offsets: [gradRaw.byteLength, gradRaw.byteLength + padBytes],
    },
  };
  const stHeaderJson = new TextEncoder().encode(JSON.stringify(stHeaderObj));
  const stPrefix = new Uint8Array(8 + stHeaderJson.byteLength + gradRaw.byteLength);
  new DataView(stPrefix.buffer).setBigUint64(0, BigInt(stHeaderJson.byteLength), true);
  stPrefix.set(stHeaderJson, 8);
  stPrefix.set(gradRaw, 8 + stHeaderJson.byteLength);

  const largeStFile = makeLargeStreamingMockFile(
    stPrefix,
    8 + stHeaderJson.byteLength + gradRaw.byteLength + padBytes,
    'large_grads.safetensors',
  );
  const parsedSt = await loadGradientFileModel(largeStFile);
  assert.equal(parsedSt.isDiskBacked, true);
  assert.equal(parsedSt.format, 'safetensors');
  assert.equal(parsedSt.tensors.length, 2);
  assert.equal(parsedSt.tensors[0].rawBytes, undefined);

  const hydratedSt = await hydrateDiskBackedTensorFloats(parsedSt.tensors[0]);
  assert.equal(hydratedSt.length, gradValues.length);
  for (let i = 0; i < gradValues.length; i++) {
    assert.ok(Math.abs(hydratedSt[i] - gradValues[i]) < 1e-6);
  }

  // 2. GGUF > 16 MB
  const ggufSmall = serializeGGUF(
    [{ key: 'general.architecture', valueType: 'STRING', value: 'llama' }],
    [
      {
        name: 'blk.0.attn_q.weight',
        dtype: 'F32',
        logicalShape: [2, 4],
        rawBytes: gradRaw,
      },
    ],
  );
  const largeGgufFile = makeLargeStreamingMockFile(ggufSmall, virtualSize, 'large_grads.gguf');
  const parsedGguf = await loadGradientFileModel(largeGgufFile);
  assert.equal(parsedGguf.isDiskBacked, true);
  assert.equal(parsedGguf.format, 'gguf');
  assert.equal(parsedGguf.tensors.length, 1);
  assert.equal(parsedGguf.tensors[0].rawBytes, undefined);

  const hydratedGguf = await hydrateDiskBackedTensorFloats(parsedGguf.tensors[0]);
  assert.equal(hydratedGguf.length, gradValues.length);
  for (let i = 0; i < gradValues.length; i++) {
    assert.ok(Math.abs(hydratedGguf[i] - gradValues[i]) < 1e-6);
  }

  // 3. Small SafeTensors (< 16 MB) parses normally via arrayBuffer()
  const smallBytes = serializeSafetensors(
    [],
    [{ name: 'blk.0.attn_q.weight', dtype: 'F32', logicalShape: [2, 4], rawBytes: gradRaw }],
  );
  const smallFile = {
    name: 'small_grads.safetensors',
    size: smallBytes.byteLength,
    async arrayBuffer() {
      return smallBytes.buffer.slice(smallBytes.byteOffset, smallBytes.byteOffset + smallBytes.byteLength);
    },
    slice(start = 0, end = smallBytes.byteLength) {
      const sub = smallBytes.subarray(start, end);
      return {
        async arrayBuffer() {
          return sub.buffer.slice(sub.byteOffset, sub.byteOffset + sub.byteLength);
        },
      };
    },
  } as unknown as File;
  const parsedSmall = await loadGradientFileModel(smallFile);
  assert.equal(parsedSmall.isDiskBacked, false);
  assert.equal(parsedSmall.tensors.length, 1);
  assert.ok(parsedSmall.tensors[0].rawBytes && parsedSmall.tensors[0].rawBytes.byteLength === gradRaw.byteLength);
});

test('ByteBoundedLruCache and CountBoundedLruCache evict oldest entries when caps are exceeded', () => {
  // Byte-bounded LRU cache (e.g., gradFloatCacheRef / compareFloatCacheRef)
  const floatCache = new ByteBoundedLruCache<Float32Array>(32, (v) => v.byteLength); // 32 bytes = 8 floats
  floatCache.set('a', new Float32Array(4)); // 16 bytes
  floatCache.set('b', new Float32Array(4)); // 32 bytes
  assert.equal(floatCache.size, 2);
  assert.equal(floatCache.totalBytes, 32);

  // Touch 'a' so 'b' becomes LRU
  assert.ok(floatCache.get('a'));
  floatCache.set('c', new Float32Array(4)); // 48 -> evicts 'b'
  assert.equal(floatCache.has('b'), false, 'Least-recently-used entry "b" should be evicted');
  assert.equal(floatCache.has('a'), true, 'Recently accessed entry "a" should remain');
  assert.equal(floatCache.has('c'), true);
  assert.equal(floatCache.totalBytes, 32);

  floatCache.clear();
  assert.equal(floatCache.size, 0);
  assert.equal(floatCache.totalBytes, 0);

  // Count-bounded LRU cache (donorModelCacheRef, cap = 2)
  assert.equal(MAX_DONOR_MODEL_CACHE_ENTRIES, 2);
  const donorCache = new CountBoundedLruCache<string>(MAX_DONOR_MODEL_CACHE_ENTRIES);
  donorCache.set('donor_1', 'm1');
  donorCache.set('donor_2', 'm2');
  assert.equal(donorCache.get('donor_1'), 'm1'); // 'donor_2' is now oldest
  donorCache.set('donor_3', 'm3');
  assert.equal(donorCache.size, 2);
  assert.equal(donorCache.has('donor_2'), false, 'Oldest donor model must be evicted');
  assert.equal(donorCache.has('donor_1'), true);
  assert.equal(donorCache.has('donor_3'), true);

  donorCache.clear();
  assert.equal(donorCache.size, 0);
});

test('useWeightLabStore clears compare/donor/preview caches in activateModel and removes eager full-model preview fan-out', () => {
  const storeSource = fs.readFileSync(path.join(ROOT_DIR, 'src/state/useWeightLabStore.ts'), 'utf8');

  // Verify activateModel clears all secondary caches and compareModel
  const activateIdx = storeSource.indexOf('const activateModel = useCallback(');
  assert.ok(activateIdx > 0, 'activateModel must exist');
  const activateBlock = storeSource.slice(activateIdx, activateIdx + 2600);
  assert.match(activateBlock, /compareFloatCacheRef\.current\.clear\(\)/);
  assert.match(activateBlock, /donorModelCacheRef\.current\.clear\(\)/);
  assert.match(activateBlock, /previewLruCacheRef\.current\.clear\(\)/);
  assert.match(activateBlock, /gradFloatCacheRef\.current\.clear\(\)/);
  assert.match(activateBlock, /setCompareModel\(null\)/);

  // Verify eager full-model preview loop is gone and replaced with demand-driven loader
  assert.equal(
    storeSource.includes('for (let i = 0; i < model.tensors.length; i += BATCH)'),
    false,
    'Eager full-model background preview loop must be removed',
  );
  assert.match(storeSource, /selectDemandPreviewTensorNames\(/);
  assert.match(storeSource, /requestTensorPreviews/);

  // Verify attachLocalGradientFile uses streaming loadGradientFileModel instead of unconditional file.arrayBuffer()
  const gradAttachIdx = storeSource.indexOf('const attachLocalGradientFile = useCallback(');
  assert.ok(gradAttachIdx > 0);
  const gradAttachBlock = storeSource.slice(gradAttachIdx, gradAttachIdx + 900);
  assert.match(gradAttachBlock, /loadGradientFileModel\(/);
  assert.equal(
    gradAttachBlock.includes('file.arrayBuffer()'),
    false,
    'attachLocalGradientFile must not unconditionally call file.arrayBuffer()',
  );
});
