import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  buildBinary3DSceneData,
  buildSpatialChunks,
  CORNER_TICK_FLOATS_PER_BOX,
  hydrateBinary3DChunkFloats,
  MAX_BYTESTREAM_TRACK_LABELS,
  selectChunkLodTier,
} from '../../../src/core/visualization/binary3DLayout';
import { encodeFloat32ToTensorBytes } from '../../../src/core/formats/quantCodecs';
import { TensorRecord, UnifiedModel } from '../../../src/core/types';

function makeSyntheticModel(tensorCount: number, elementsPerTensor = 64): UnifiedModel {
  const tensors: TensorRecord[] = [];
  let byteOffset = 0;
  let totalParams = 0;

  for (let i = 0; i < tensorCount; i++) {
    const layerIdx = Math.floor(i / 8);
    const roleIdx = i % 8;
    const roleNames = [
      'attn_q',
      'attn_k',
      'attn_v',
      'attn_output',
      'ffn_gate',
      'ffn_up',
      'ffn_down',
      'attn_norm',
    ] as const;
    const role = roleNames[roleIdx];
    const name = `blk.${layerIdx}.${role}.weight`;
    const isNorm = role === 'attn_norm';
    const logicalShape = isNorm ? [elementsPerTensor] : [8, Math.max(1, Math.floor(elementsPerTensor / 8))];
    const byteLength = elementsPerTensor * 4;
    const rawValues = new Float32Array(elementsPerTensor);
    for (let j = 0; j < elementsPerTensor; j++) {
      rawValues[j] = ((i + j) % 17 - 8) * 0.05;
    }
    const rawBytes = encodeFloat32ToTensorBytes(rawValues, 'F32');
    tensors.push({
      name,
      dtype: 'F32',
      logicalShape,
      physicalShape: logicalShape,
      elementCount: elementsPerTensor,
      byteOffset,
      relativeOffset: byteOffset,
      byteLength,
      layerIndex: layerIdx,
      role,
      group: `blk.${layerIdx}`,
      isRawOnly: false,
      rawBytes,
      previewBytes: rawBytes,
      previewRms: 0.25,
    });
    byteOffset += byteLength;
    totalParams += elementsPerTensor;
  }

  return {
    id: `synthetic-${tensorCount}`,
    fileName: `synthetic-${tensorCount}.gguf`,
    format: 'gguf',
    formatVersion: '3',
    byteSize: byteOffset,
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
    totalParams,
  };
}

test('appendCornerTicks emits flat Float32Array with 144 floats per box and empty array for non-stack shapes', () => {
  const model = makeSyntheticModel(12, 32);
  const tensorMap = new Map(model.tensors.map((t) => [t.name, t]));
  const stackScene = buildBinary3DSceneData({
    model,
    selectedTensorName: model.tensors[0].name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    modelShape: 'stack',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: (n) => tensorMap.get(n)?.rawBytes ?? new Uint8Array(0),
    getResolvedFloats: () => new Float32Array(0),
  });

  assert.ok(stackScene.cornerTickPoints instanceof Float32Array);
  assert.equal(stackScene.cornerTickPoints.length, stackScene.volumes.length * CORNER_TICK_FLOATS_PER_BOX);
  for (let i = 0; i < stackScene.cornerTickPoints.length; i++) {
    assert.ok(Number.isFinite(stackScene.cornerTickPoints[i]));
  }

  const sphereScene = buildBinary3DSceneData({
    model,
    selectedTensorName: model.tensors[0].name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    modelShape: 'sphere',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: (n) => tensorMap.get(n)?.rawBytes ?? new Uint8Array(0),
    getResolvedFloats: () => new Float32Array(0),
  });

  assert.ok(sphereScene.cornerTickPoints instanceof Float32Array);
  assert.equal(sphereScene.cornerTickPoints.length, 0);
});

test('computeSampledRms is strictly scoped to active-scope tensors in exact-tensor, exact-layer, and tensor-cube modes', () => {
  const model = makeSyntheticModel(40, 32);
  const tensorMap = new Map(model.tensors.map((t) => [t.name, t]));

  const queriedExactTensor = new Set<string>();
  buildBinary3DSceneData({
    model,
    selectedTensorName: model.tensors[10].name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    lodScope: 'exact-tensor',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: (n) => tensorMap.get(n)?.rawBytes ?? new Uint8Array(0),
    getResolvedFloats: (n) => {
      queriedExactTensor.add(n);
      return new Float32Array(0);
    },
  });
  assert.deepEqual([...queriedExactTensor], [model.tensors[10].name]);

  const queriedCube = new Set<string>();
  buildBinary3DSceneData({
    model,
    selectedTensorName: model.tensors[15].name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'tensor-cube',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: (n) => tensorMap.get(n)?.rawBytes ?? new Uint8Array(0),
    getResolvedFloats: (n) => {
      queriedCube.add(n);
      return new Float32Array(0);
    },
  });
  assert.deepEqual([...queriedCube], [model.tensors[15].name]);

  const queriedExactLayer = new Set<string>();
  buildBinary3DSceneData({
    model,
    selectedTensorName: model.tensors[16].name, // blk.2.*
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    lodScope: 'exact-layer',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes: (n) => tensorMap.get(n)?.rawBytes ?? new Uint8Array(0),
    getResolvedFloats: (n) => {
      queriedExactLayer.add(n);
      return new Float32Array(0);
    },
  });
  assert.equal(queriedExactLayer.size, 8);
  for (const name of queriedExactLayer) {
    assert.ok(name.startsWith('blk.2.'), `Expected only blk.2.* tensors, got ${name}`);
  }
});

test('bytestream mode bounds label emission and completes 4,240-tensor layout build under 50 ms median', () => {
  const model = makeSyntheticModel(4240, 1);
  const tensorMap = new Map(model.tensors.map((t) => [t.name, t]));
  const getResolvedRawBytes = (n: string) => tensorMap.get(n)?.rawBytes ?? new Uint8Array(0);
  const getResolvedFloats = () => new Float32Array(0);

  // Warmup
  const warmup = buildBinary3DSceneData({
    model,
    selectedTensorName: model.tensors[0].name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'bytestream',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes,
    getResolvedFloats,
  });

  assert.equal(warmup.volumes.length, 4240);
  assert.equal(warmup.glyphCount, 4240);
  assert.ok(
    warmup.labels.length <= MAX_BYTESTREAM_TRACK_LABELS + 1,
    `Expected bounded bytestream labels <= ${MAX_BYTESTREAM_TRACK_LABELS + 1}, got ${warmup.labels.length}`,
  );
  assert.equal(warmup.cornerTickPoints.length, 4240 * CORNER_TICK_FLOATS_PER_BOX);

  const times: number[] = [];
  for (let iter = 0; iter < 9; iter++) {
    const t0 = performance.now();
    buildBinary3DSceneData({
      model,
      selectedTensorName: model.tensors[0].name,
      modifiedTensorNames: new Set(),
      glyphMode: 'bits',
      layoutMode: 'bytestream',
      colorMode: 'role',
      colormap: 'cyan_amber',
      getResolvedRawBytes,
      getResolvedFloats,
    });
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  const medianMs = times[Math.floor(times.length / 2)];
  assert.ok(medianMs < 50, `Expected median 4,240-tensor bytestream build < 50 ms, got ${medianMs.toFixed(2)} ms`);
});

test('buildSpatialChunks, selectChunkLodTier, and hydrateBinary3DChunkFloats partition chunks and transition LOD tiers smoothly', () => {
  const model = makeSyntheticModel(64, 32);
  const tensorMap = new Map(model.tensors.map((t) => [t.name, t]));
  const getResolvedRawBytes = (n: string) => tensorMap.get(n)?.rawBytes ?? new Uint8Array(0);
  const getResolvedFloats = () => new Float32Array(0);

  const scene = buildBinary3DSceneData({
    model,
    selectedTensorName: model.tensors[0].name,
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'architecture',
    colorMode: 'role',
    colormap: 'cyan_amber',
    getResolvedRawBytes,
    getResolvedFloats,
  });

  const chunks = buildSpatialChunks(scene.volumes, scene.positions, 'architecture', 'stack');
  assert.ok(chunks.length >= 4, `Expected multiple spatial layer chunks, got ${chunks.length}`);

  let totalVols = 0;
  let totalGlyphs = 0;
  for (const ch of chunks) {
    assert.ok(ch.radius > 0 && Number.isFinite(ch.radius));
    totalVols += ch.volumeCount;
    totalGlyphs += ch.glyphCount;
  }
  assert.equal(totalVols, scene.volumes.length);
  assert.equal(totalGlyphs, scene.glyphCount);

  // Camera distance LOD transitions: near -> quads, mid -> points, far -> proxy
  const ch0 = chunks[0];
  assert.equal(
    selectChunkLodTier({ distanceToCenter: ch0.radius + 4, chunkRadius: ch0.radius, chunkGlyphCount: ch0.glyphCount }),
    'quads',
  );
  assert.equal(
    selectChunkLodTier({ distanceToCenter: ch0.radius + 32, chunkRadius: ch0.radius, chunkGlyphCount: ch0.glyphCount }),
    'points',
  );
  assert.equal(
    selectChunkLodTier({ distanceToCenter: ch0.radius + 140, chunkRadius: ch0.radius, chunkGlyphCount: ch0.glyphCount }),
    'proxy',
  );

  // On-demand float hydration updates near chunk colors/scales in-place
  const beforeColors = scene.colorsU8.slice();
  const hydrated = hydrateBinary3DChunkFloats({
    chunk: ch0,
    volumes: scene.volumes,
    colorsU8: scene.colorsU8,
    scaleChar: scene.scaleChar,
    layoutMode: 'architecture',
    glyphMode: 'bits',
    colorMode: 'role',
    colormap: 'cyan_amber',
    modifiedTensorNames: new Set(),
    selectedTensorName: model.tensors[0].name,
    getResolvedRawBytes,
    getResolvedFloats,
  });
  assert.equal(hydrated, true);
  let diffCount = 0;
  for (let i = ch0.glyphStart * 3; i < (ch0.glyphStart + ch0.glyphCount) * 3; i++) {
    if (scene.colorsU8[i] !== beforeColors[i]) diffCount++;
  }
  assert.ok(diffCount > 0, 'Expected on-demand chunk float hydration to refine near-chunk glyph shading');
});

test('Scene3DModel and Scene3DNeurons use SharedLabelAtlas, instanced plates, and frustumCulled = true', () => {
  const modelSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/components/spatial/Scene3DModel.tsx'), 'utf8');
  const neuronsSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/components/spatial/Scene3DNeurons.tsx'), 'utf8');

  assert.ok(!modelSrc.includes('createTextLabelSprite'), 'Scene3DModel must not allocate per-label CanvasTexture sprites');
  assert.ok(!neuronsSrc.includes('createTextLabelSprite'), 'Scene3DNeurons must not allocate per-label CanvasTexture sprites');
  assert.ok(modelSrc.includes('SharedLabelAtlas'), 'Scene3DModel must use SharedLabelAtlas');
  assert.ok(neuronsSrc.includes('SharedLabelAtlas'), 'Scene3DNeurons must use SharedLabelAtlas');
  assert.ok(!modelSrc.includes('frustumCulled = false'), 'Scene3DModel must enable frustumCulled = true on spatial chunks');
  assert.ok(!modelSrc.includes('cornerTickPoints.map'), 'Scene3DModel must upload flat Float32Array corner ticks directly');
});
