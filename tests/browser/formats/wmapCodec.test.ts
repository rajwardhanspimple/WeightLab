import test from 'node:test';
import assert from 'node:assert/strict';
import { buildMicroLlamaGGUFBytes, loadDemoModel } from '../fixtures/testModelFixtures';
import { parseGGUF } from '../../../src/core/formats/ggufCodec';
import { extractMoEArchitecture, makeExpertIdKey, makeExpertSliceKey, MoEExpertStatus } from '../../../src/engines/moe/moeEngine';
import { TensorStats } from '../../../src/core/types';
import { sha256Bytes } from '../../../src/core/weightMath';
import {
  MAX_WMAP_DECODED_TILE_BYTES,
  MAX_WMAP_TENSORS,
  parseWmap,
  recordMoEWmap,
  recordWmap,
  resolveBaseTensorFloats,
} from '../../../src/core/formats/wmapCodec';

const ZERO_STATS: TensorStats = {
  count: 64 * 64,
  min: 0,
  max: 0,
  mean: 0,
  std: 0,
  rms: 0,
  l1Norm: 0,
  l2Norm: 0,
  zeroCount: 64 * 64,
  sparsity: 1,
  nanCount: 0,
  infCount: 0,
  quantiles: { p1: 0, p5: 0, p50: 0, p95: 0, p99: 0 },
  histMin: 0,
  histMax: 0,
  histBins: [],
  topOutliers: [],
};

async function buildRawWmap(
  skeleton: unknown,
  payloadBytes: Uint8Array,
  options: { version?: number; flags?: number; tensorCountHeader?: number } = {},
): Promise<Uint8Array> {
  const jsonBytes = new TextEncoder().encode(JSON.stringify(skeleton));
  const digest = await sha256Bytes(payloadBytes);
  const out = new Uint8Array(32 + jsonBytes.byteLength + payloadBytes.byteLength);
  const dv = new DataView(out.buffer);
  out.set([0x57, 0x4d, 0x41, 0x50], 0); // "WMAP"
  dv.setUint16(4, options.version ?? 1, true);
  dv.setUint16(6, options.flags ?? 0, true);
  const headerCount =
    options.tensorCountHeader ??
    (skeleton && typeof skeleton === 'object' && Array.isArray((skeleton as { tensors?: unknown }).tensors)
      ? (skeleton as { tensors: unknown[] }).tensors.length
      : 0);
  dv.setUint32(8, headerCount, true);
  dv.setUint32(12, jsonBytes.byteLength, true);
  dv.setBigUint64(16, BigInt(payloadBytes.byteLength), true);
  out.set(digest.subarray(0, 8), 24);
  out.set(jsonBytes, 32);
  out.set(payloadBytes, 32 + jsonBytes.byteLength);
  return out;
}

function makeBaseSkeleton(tensors: unknown): Record<string, unknown> {
  return {
    source_name: 'crafted.gguf',
    source_format: 'gguf',
    arch: 'llama',
    total_params: 4096,
    layer_count: 1,
    recorded_at: new Date().toISOString(),
    includes_gradients: false,
    tensors,
  };
}

test('parseWmap rejects 100-entry overlapping tile_offset: 0 amplification payload', async () => {
  const tileBytes = 64 * 64 * 3 * 4; // 49,152 bytes
  const payload = new Uint8Array(tileBytes);
  const tensors = Array.from({ length: 100 }, (_, i) => ({
    name: `layer.0.t_${i}`,
    logical_shape: [64, 64],
    dtype: 'F32',
    layer_idx: 0,
    role: 'weight',
    stats: ZERO_STATS,
    tile_offset: 0,
    tile_lod_dims: [64, 64],
    min_val: 0,
    max_val: 0,
  }));
  const craftedOverlapBuf = await buildRawWmap(makeBaseSkeleton(tensors), payload);
  await assert.rejects(() => parseWmap(craftedOverlapBuf, 'overlap-test.wmap'), /overlap/i);
});

test('parseWmap rejects partially overlapping and contained tile byte ranges', async () => {
  // 2x2 tile = 4 * 3 * 4 = 48 bytes
  const payload = new Uint8Array(96);
  const partialOverlap = await buildRawWmap(
    makeBaseSkeleton([
      {
        name: 'layer.0.a',
        logical_shape: [2, 2],
        dtype: 'F32',
        layer_idx: 0,
        role: 'weight',
        stats: { ...ZERO_STATS, count: 4 },
        tile_offset: 0,
        tile_lod_dims: [2, 2],
        min_val: 0,
        max_val: 0,
      },
      {
        name: 'layer.0.b',
        logical_shape: [2, 2],
        dtype: 'F32',
        layer_idx: 0,
        role: 'weight',
        stats: { ...ZERO_STATS, count: 4 },
        tile_offset: 24, // overlaps [0, 48)
        tile_lod_dims: [2, 2],
        min_val: 0,
        max_val: 0,
      },
    ]),
    payload,
  );
  await assert.rejects(() => parseWmap(partialOverlap, 'partial-overlap.wmap'), /overlap/i);
});

test('parseWmap accepts unsorted non-overlapping tiles and preserves original tensor order', async () => {
  // Two 2x2 tiles (48 bytes each) + 16 trailing bytes (e.g. padding or v2 binary patches)
  const payload = new Uint8Array(48 + 48 + 16);
  const dv = new DataView(payload.buffer);
  // Tile at offset 0: signedMean channel starts at float index 4 (byte 16) -> fill with 1.5
  for (let i = 0; i < 4; i++) dv.setFloat32((4 + i) * 4, 1.5, true);
  // Tile at offset 48: signedMean channel starts at byte 48 + 16 -> fill with -2.25
  for (let i = 0; i < 4; i++) dv.setFloat32(48 + (4 + i) * 4, -2.25, true);

  const buf = await buildRawWmap(
    makeBaseSkeleton([
      {
        name: 'layer.1.second_offset_first_entry',
        logical_shape: [2, 2],
        dtype: 'F32',
        layer_idx: 1,
        role: 'weight',
        stats: { ...ZERO_STATS, count: 4 },
        tile_offset: 48,
        tile_lod_dims: [2, 2],
        min_val: -2.25,
        max_val: -2.25,
      },
      {
        name: 'layer.0.first_offset_second_entry',
        logical_shape: [2, 2],
        dtype: 'F32',
        layer_idx: 0,
        role: 'weight',
        stats: { ...ZERO_STATS, count: 4 },
        tile_offset: 0,
        tile_lod_dims: [2, 2],
        min_val: 1.5,
        max_val: 1.5,
      },
    ]),
    payload,
  );

  const parsed = await parseWmap(buf, 'unsorted.wmap');
  assert.equal(parsed.tensors.length, 2);
  assert.equal(parsed.tensors[0].name, 'layer.1.second_offset_first_entry');
  assert.equal(parsed.tensors[0].relativeOffset, 48);
  assert.deepEqual([...parsed.tensors[0].wmapTile!.signedMean], [-2.25, -2.25, -2.25, -2.25]);
  assert.equal(parsed.tensors[1].name, 'layer.0.first_offset_second_entry');
  assert.equal(parsed.tensors[1].relativeOffset, 0);
  assert.deepEqual([...parsed.tensors[1].wmapTile!.signedMean], [1.5, 1.5, 1.5, 1.5]);
});

test('parseWmap rejects malformed skeleton.tensors structures and unsafe dimensions/offsets', async () => {
  const payload = new Uint8Array(64);

  // Missing tensors array
  const missingTensors = await buildRawWmap({ source_name: 'x', tensors: null }, payload);
  await assert.rejects(() => parseWmap(missingTensors, 'no-tensors.wmap'), /tensors array/i);

  // Non-object entry inside tensors array
  const badEntry = await buildRawWmap(makeBaseSkeleton([null]), payload);
  await assert.rejects(() => parseWmap(badEntry, 'bad-entry.wmap'), /invalid \.wmap tensor entry/i);

  // Missing tile_lod_dims pair
  const missingDims = await buildRawWmap(
    makeBaseSkeleton([
      {
        name: 't0',
        logical_shape: [2, 2],
        dtype: 'F32',
        layer_idx: 0,
        role: 'weight',
        stats: ZERO_STATS,
        tile_offset: 0,
        tile_lod_dims: [2],
        min_val: 0,
        max_val: 0,
      },
    ]),
    payload,
  );
  await assert.rejects(() => parseWmap(missingDims, 'bad-dims.wmap'), /LOD dimensions/i);

  // Overflowing cellCount / chunkByteLen
  const overflowDims = await buildRawWmap(
    makeBaseSkeleton([
      {
        name: 't_overflow',
        logical_shape: [2, 2],
        dtype: 'F32',
        layer_idx: 0,
        role: 'weight',
        stats: ZERO_STATS,
        tile_offset: 0,
        tile_lod_dims: [1_000_000_000, 1_000_000_000],
        min_val: 0,
        max_val: 0,
      },
    ]),
    payload,
  );
  await assert.rejects(() => parseWmap(overflowDims, 'overflow-dims.wmap'), /invalid \.wmap tile size/i);

  // Non-safe-integer tile_offset
  const unsafeOffset = await buildRawWmap(
    makeBaseSkeleton([
      {
        name: 't_offset',
        logical_shape: [2, 2],
        dtype: 'F32',
        layer_idx: 0,
        role: 'weight',
        stats: ZERO_STATS,
        tile_offset: Number.MAX_SAFE_INTEGER,
        tile_lod_dims: [2, 2],
        min_val: 0,
        max_val: 0,
      },
    ]),
    payload,
  );
  await assert.rejects(() => parseWmap(unsafeOffset, 'unsafe-offset.wmap'), /out of payload bounds/i);
});

test('parseWmap enforces tensor count and cumulative decoded tile byte limits', async () => {
  assert.ok(MAX_WMAP_TENSORS > 0);
  assert.ok(MAX_WMAP_DECODED_TILE_BYTES > 0);

  // Three valid sequential 1x1 tiles (12 bytes each = 36 bytes total)
  const payload = new Uint8Array(36);
  const tensors = Array.from({ length: 3 }, (_, i) => ({
    name: `layer.0.t_${i}`,
    logical_shape: [1, 1],
    dtype: 'F32',
    layer_idx: 0,
    role: 'weight',
    stats: { ...ZERO_STATS, count: 1 },
    tile_offset: i * 12,
    tile_lod_dims: [1, 1],
    min_val: 0,
    max_val: 0,
  }));
  const buf = await buildRawWmap(makeBaseSkeleton(tensors), payload);

  // Succeeds under default limits
  const ok = await parseWmap(buf, 'ok.wmap');
  assert.equal(ok.tensors.length, 3);

  // Rejects when tensor count exceeds maxTensors
  await assert.rejects(() => parseWmap(buf, 'too-many.wmap', { maxTensors: 2 }), /tensor count/i);

  // Rejects when cumulative decoded tile bytes exceed maxDecodedTileBytes
  await assert.rejects(() => parseWmap(buf, 'over-budget.wmap', { maxDecodedTileBytes: 24 }), /maximum budget/i);
});

test('recordWmap (v1) and recordMoEWmap (v2 with trailing binaryPatches) round-trip via parseWmap', async () => {
  // v1 sequential round-trip
  const ggufModel = parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  const v1 = await recordWmap(
    ggufModel,
    (name) => resolveBaseTensorFloats(ggufModel.tensors.find((t) => t.name === name)!),
    { resolution: 32 },
  );
  const parsedV1 = await parseWmap(v1.bytes, 'MicroLlama-4L.wmap');
  assert.equal(parsedV1.format, 'wmap');
  assert.equal(parsedV1.tensors.length, ggufModel.tensors.length);

  // v2 MoE round-trip with trailing binaryPatches after tile section
  const qwen = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const qwenArch = extractMoEArchitecture(qwen)!;
  const layer0 = qwenArch.layers[0];
  const gateTensor = layer0.gateTensor!;
  const sliceBytes = new Uint8Array(gateTensor.byteLength / qwenArch.expertsPerLayer);
  const overlays = new Map<string, Uint8Array>([[makeExpertSliceKey(gateTensor.name, 0), sliceBytes]]);
  const modExperts = new Map<string, MoEExpertStatus>([[makeExpertIdKey(0, 0), 'edited']]);

  const v2 = await recordMoEWmap({
    model: qwen,
    moeArchitecture: qwenArch,
    modifiedExperts: modExperts,
    expertBinaryDiffs: new Map(),
    expertSliceOverlays: overlays,
    layerBinaryOverrides: new Map(),
    transfers: [],
  });
  const parsedV2 = await parseWmap(v2.bytes, v2.fileName);
  assert.equal(parsedV2.format, 'wmap');
  assert.equal(parsedV2.formatVersion, 'WMAP v2 · MoE Patches');
  assert.equal(parsedV2.tensors.length, qwen.tensors.length);
});
