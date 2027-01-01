import test from 'node:test';
import assert from 'node:assert/strict';
import { register } from 'node:module';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

register(
  `data:text/javascript,${encodeURIComponent(
    'export async function load(url, context, nextLoad) { if (url.endsWith(".css")) return { format: "module", source: "", shortCircuit: true }; return nextLoad(url, context); }',
  )}`,
  import.meta.url,
);
import {
  getBootSplashCopy,
  PROVENANCE_STATES,
  provenanceToEncodingKey,
  resolveLoadingSourceForDemo,
  resolveMoEArchitectureProvenance,
  resolveMoELayerProvenance,
  resolveTensorByteProvenance,
} from '../../../src/core/visualization/provenance';
import { getEncodingToken, getGroupTokens } from '../../../src/core/visualization/visualEncoding';
import { DEFAULT_STARTUP_DEMO_ID, DEMO_FIXTURES } from '../../../src/data/demoModels';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  buildMoE3DSceneData,
  buildMoERoutingLinesByProvenance,
  extractMoEArchitecture,
} from '../../../src/engines/moe/moeEngine';
import type { TensorRecord, UnifiedModel } from '../../../src/core/types';
import type { WeightLabStore } from '../../../src/state/useWeightLabStore';
import { Scene3DMoE } from '../../../src/components/spatial/Scene3DMoE';

test('six provenance states are registered with unique non-color visual tokens', () => {
  assert.equal(PROVENANCE_STATES.length, 6);
  const groupTokens = getGroupTokens('provenance');
  assert.equal(groupTokens.length, 6);

  const keys = new Set(PROVENANCE_STATES.map((s) => provenanceToEncodingKey(s)));
  assert.equal(keys.size, 6);

  const patterns = new Set(groupTokens.map((t) => t.patternKind));
  const glyphs = new Set(groupTokens.map((t) => t.glyph));
  const shapes = new Set(groupTokens.map((t) => t.markerShape));
  const cues3d = new Set(groupTokens.map((t) => t.cue3D));
  assert.equal(patterns.size, 6);
  assert.equal(glyphs.size, 6);
  assert.equal(shapes.size, 6);
  assert.equal(cues3d.size, 6);
});

test('boot splash copy separates synthetic offline fixtures from local files and remote HF streams', () => {
  const defaultFixture = DEMO_FIXTURES.find((f) => f.id === DEFAULT_STARTUP_DEMO_ID);
  assert.ok(defaultFixture);
  assert.equal(resolveLoadingSourceForDemo(defaultFixture), 'local_file');
  assert.equal(resolveLoadingSourceForDemo({ id: 'custom_synth', isLiveHf: false }), 'synthetic_fixture');

  const synth = getBootSplashCopy('synthetic_fixture', null);
  assert.equal(synth.provenance, 'synthetic_demo');
  assert.match(synth.heading, /synthetic offline fixture/i);
  const combinedSynth = `${synth.heading} ${synth.progressLabel} ${synth.defaultMessage} ${synth.helperText}`.toLowerCase();
  assert.ok(!combinedSynth.includes('streaming model weights'), 'synthetic boot must not mention streaming model weights');
  assert.ok(!combinedSynth.includes('remote shard'), 'synthetic boot must not mention remote shards');

  const local = getBootSplashCopy('local_file', 'Parsing model.safetensors...');
  assert.equal(local.provenance, 'loaded_real_bytes');
  assert.match(local.heading, /local model weights/i);

  const liveFixture = DEMO_FIXTURES.find((f) => f.isLiveHf);
  if (liveFixture) {
    assert.equal(resolveLoadingSourceForDemo(liveFixture), 'remote_hf');
  }
  const remote = getBootSplashCopy('remote_hf', 'Streaming real SafeTensors...');
  assert.equal(remote.provenance, 'sampled_bytes');
  assert.match(remote.heading, /remote model weights/i);
});

test('resolveTensorByteProvenance classifies loaded, sampled, synthetic, and unavailable bytes', () => {
  assert.equal(
    resolveTensorByteProvenance({
      synthetic: false,
      rawLength: 64,
      expectedByteLength: 64,
      hasPreviewBytes: false,
      isWindowed: false,
    }),
    'loaded_real_bytes',
  );
  assert.equal(
    resolveTensorByteProvenance({
      synthetic: false,
      rawLength: 32,
      expectedByteLength: 64,
      hasPreviewBytes: false,
      isWindowed: true,
    }),
    'sampled_bytes',
  );
  assert.equal(
    resolveTensorByteProvenance({
      synthetic: false,
      rawLength: 0,
      expectedByteLength: 64,
      hasPreviewBytes: true,
      isWindowed: false,
      allowPreviewAsSample: true,
    }),
    'sampled_bytes',
  );
  assert.equal(
    resolveTensorByteProvenance({
      synthetic: false,
      rawLength: 0,
      expectedByteLength: 64,
      hasPreviewBytes: true,
      isWindowed: false,
      allowPreviewAsSample: false,
    }),
    'unavailable_bytes',
  );
  assert.equal(
    resolveTensorByteProvenance({
      synthetic: true,
      rawLength: 64,
      expectedByteLength: 64,
      hasPreviewBytes: false,
      isWindowed: false,
    }),
    'synthetic_demo',
  );
  assert.equal(
    resolveTensorByteProvenance({
      synthetic: false,
      rawLength: 0,
      expectedByteLength: 64,
      hasPreviewBytes: false,
      isWindowed: false,
    }),
    'unavailable_bytes',
  );
});

test('moeEngine preserves layer provenance and partitions routing arcs while omitting unmeasured layers', async () => {
  const baseModel = await loadDemoModel('qwen4_35b_a3b_nvfp4');

  // 1. Unmeasured architecture without router metrics -> unavailable_bytes and zero routing arcs
  const baseArch = extractMoEArchitecture(baseModel)!;
  assert.equal(baseArch.provenance, 'unavailable_bytes');
  assert.equal(baseArch.layers[0].provenance, 'unavailable_bytes');

  // 1b. Explicit synthetic demo layer -> synthetic arc bucket only
  const synthArch = {
    ...baseArch,
    provenance: 'synthetic_demo' as const,
    layers: baseArch.layers.map((layer, idx) =>
      idx === 0
        ? {
            ...layer,
            isSyntheticDemo: true,
            provenance: 'synthetic_demo' as const,
            routerScores: Float32Array.from({ length: layer.expertCount }, (_, e) => (e < 8 ? 0.9 - e * 0.05 : 0.05)),
            topKIndices: [0, 1, 2, 3, 4, 5, 6, 7],
          }
        : layer,
    ),
  };
  const synthScene = buildMoE3DSceneData(synthArch, {
    layoutMode: 'layer-focus',
    colorMode: 'router',
    selectedLayer: 0,
    selectedExpert: 0,
    showRoutingArcs: true,
    modifiedExperts: new Map(),
  });
  const synthLines = buildMoERoutingLinesByProvenance(synthScene, 0, 0, true);
  assert.ok(synthLines.synthetic.positions.length > 0, 'synthetic demo should populate synthetic arc bucket');
  assert.equal(synthLines.structural.positions.length, 0);
  assert.equal(synthLines.measured.positions.length, 0);

  // 2. Mixed real model: layer 0 static structural prior, layer 1 measured runtime sidecar, layers 2..47 unmeasured
  const scores = new Array(128).fill(0.1);
  scores[3] = 0.98;
  scores[9] = 0.91;
  const rms = new Array(128).fill(0.12);
  const mixedModel: UnifiedModel = {
    ...baseModel,
    realMoEMetrics: {
      sourceLabel: 'Mixed Structural + Runtime Sidecar',
      layers: {
        0: {
          layerIndex: 0,
          metricKind: 'hf_router_weight_l2',
          sourceTensor: 'blk.0.ffn_gate_inp.weight',
          routerScores: scores,
          expertRms: rms,
          minRaw: 0,
          maxRaw: 1,
        },
        1: {
          layerIndex: 1,
          metricKind: 'measured_routing_sidecar',
          hasMeasuredRoutingSidecar: true,
          sourceTensor: 'sidecar.layer1',
          routerScores: scores,
          expertRms: rms,
          minRaw: 0,
          maxRaw: 1,
        },
      },
    },
  };

  const mixedArch = extractMoEArchitecture(mixedModel)!;
  assert.equal(mixedArch.layers[0].provenance, 'structural_inference');
  assert.equal(mixedArch.layers[1].provenance, 'measured_runtime_telemetry');
  assert.equal(mixedArch.layers[2].provenance, 'unavailable_bytes');
  assert.equal(mixedArch.provenance, 'measured_runtime_telemetry');
  assert.equal(resolveMoELayerProvenance(mixedArch.layers[0]), 'structural_inference');
  assert.equal(resolveMoEArchitectureProvenance([mixedArch.layers[0], mixedArch.layers[2]]), 'structural_inference');

  // Layer 0 (structural) -> dashed bucket only
  const structScene = buildMoE3DSceneData(mixedArch, {
    layoutMode: 'layer-focus',
    colorMode: 'router',
    selectedLayer: 0,
    selectedExpert: 3,
    showRoutingArcs: true,
    modifiedExperts: new Map(),
  });
  const structLines = buildMoERoutingLinesByProvenance(structScene, 0, 3, true);
  assert.ok(structLines.structural.positions.length > 0);
  assert.equal(structLines.measured.positions.length, 0);
  assert.equal(structLines.synthetic.positions.length, 0);

  // Layer 1 (measured runtime sidecar) -> solid bucket only
  const runtimeScene = buildMoE3DSceneData(mixedArch, {
    layoutMode: 'layer-focus',
    colorMode: 'router',
    selectedLayer: 1,
    selectedExpert: 3,
    showRoutingArcs: true,
    modifiedExperts: new Map(),
  });
  const runtimeLines = buildMoERoutingLinesByProvenance(runtimeScene, 1, 3, true);
  assert.ok(runtimeLines.measured.positions.length > 0);
  assert.equal(runtimeLines.structural.positions.length, 0);
  assert.equal(runtimeLines.synthetic.positions.length, 0);

  // Layer 2 (unmeasured) -> zero routing arcs across all buckets
  const unmeasuredScene = buildMoE3DSceneData(mixedArch, {
    layoutMode: 'layer-focus',
    colorMode: 'router',
    selectedLayer: 2,
    selectedExpert: 0,
    showRoutingArcs: true,
    modifiedExperts: new Map(),
  });
  const unmeasuredLines = buildMoERoutingLinesByProvenance(unmeasuredScene, 2, 0, true);
  assert.equal(unmeasuredLines.measured.positions.length, 0);
  assert.equal(unmeasuredLines.structural.positions.length, 0);
  assert.equal(unmeasuredLines.synthetic.positions.length, 0);
});

function makeMockBinaryStackStore(options: {
  rawBytes: Uint8Array;
  byteLength: number;
  windowed?: boolean;
}): WeightLabStore {
  const tensor: TensorRecord = {
    name: 'blk.0.attn_q.weight',
    dtype: 'F32',
    physicalShape: [2, 2],
    logicalShape: [2, 2],
    elementCount: 4,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: options.byteLength,
    layerIndex: 0,
    role: 'Attention',
    group: 'Layer 0',
    isRawOnly: false,
    rawBytes: options.rawBytes.length > 0 ? options.rawBytes : undefined,
  };
  const model: UnifiedModel = {
    id: 'mock-model',
    fileName: 'mock-checkpoint.safetensors',
    format: 'safetensors',
    formatVersion: 'SafeTensors',
    byteSize: options.byteLength,
    totalParams: 4,
    arch: 'llama',
    alignment: 32,
    endianness: 'le',
    isReadOnly: false,
    warnings: [],
    layoutFlags: [],
    metadata: [],
    tensors: [tensor],
    byteMapSegments: [],
    graph: { evidence: 'stored-name-scope', nodes: [], edges: [] },
  };
  return {
    model,
    activeTensor: tensor,
    selectTensor: () => {},
    getResolvedDtype: () => 'F32',
    getResolvedRawBytes: () => options.rawBytes,
    getBaseRawBytes: () => (options.rawBytes.length > 0 ? options.rawBytes : undefined),
    modifiedTensorNames: new Set<string>(),
    windowedTensors: options.windowed ? new Set([tensor.name]) : new Set<string>(),
    selectedCell: { row: 0, col: 0 },
    selectedRegion: { rowStart: 0, rowEnd: 0, colStart: 0, colEnd: 0, outerIndex: 0 },
    activeFloats: new Float32Array([0.1, 0.2, 0.3, 0.4]),
    hydratingTensorName: null,
    layerBinaryOverrides: new Map(),
    expertSliceOverlays: new Map(),
    setSelectedRegion: () => {},
    setSelectedCell: () => {},
    flipRawTensorBit: () => {},
  } as unknown as WeightLabStore;
}

test('BinaryStack and isolated BitPlanes display provenance badges and surface framing for all byte states', async () => {
  const { default: BinaryStack } = await import('../../../src/components/inspection/BinaryStack');
  const fullBytes = new Uint8Array(16).fill(0x5a);

  // 1. Synthetic demo in stack view + isolated BitPlanes view
  const synthStore = makeMockBinaryStackStore({ rawBytes: fullBytes, byteLength: 16 });
  const synthStackHtml = renderToStaticMarkup(createElement(BinaryStack, { store: synthStore, synthetic: true }));
  assert.ok(synthStackHtml.includes('data-testid="status-badge-provenance_synthetic_demo"'));
  assert.ok(synthStackHtml.includes('data-provenance="synthetic_demo"'));

  const synthDetailHtml = renderToStaticMarkup(
    createElement(BinaryStack, { store: synthStore, synthetic: true, initialOpened: 'blk.0.attn_q.weight' }),
  );
  assert.ok(synthDetailHtml.includes('data-testid="binary-detail"'));
  assert.ok(synthDetailHtml.includes('data-testid="status-badge-provenance_synthetic_demo"'));
  assert.ok(synthDetailHtml.includes('class="bs-byte" data-provenance="synthetic_demo"'));

  // 2. Loaded real bytes
  const loadedHtml = renderToStaticMarkup(
    createElement(BinaryStack, { store: synthStore, synthetic: false, initialOpened: 'blk.0.attn_q.weight' }),
  );
  assert.ok(loadedHtml.includes('data-testid="status-badge-provenance_loaded_real_bytes"'));
  assert.ok(loadedHtml.includes('class="bs-byte" data-provenance="loaded_real_bytes"'));

  // 3. Sampled / windowed bytes
  const sampledStore = makeMockBinaryStackStore({ rawBytes: fullBytes.slice(0, 8), byteLength: 16, windowed: true });
  const sampledHtml = renderToStaticMarkup(
    createElement(BinaryStack, { store: sampledStore, synthetic: false, initialOpened: 'blk.0.attn_q.weight' }),
  );
  assert.ok(sampledHtml.includes('data-testid="status-badge-provenance_sampled_bytes"'));
  assert.ok(sampledHtml.includes('class="bs-byte" data-provenance="sampled_bytes"'));

  // 4. Unavailable bytes
  const emptyStore = makeMockBinaryStackStore({ rawBytes: new Uint8Array(0), byteLength: 16 });
  const emptyHtml = renderToStaticMarkup(
    createElement(BinaryStack, { store: emptyStore, synthetic: false, initialOpened: 'blk.0.attn_q.weight' }),
  );
  assert.ok(emptyHtml.includes('data-testid="status-badge-provenance_unavailable_bytes"'));
  assert.ok(emptyHtml.includes('class="bs-empty" role="status" data-provenance="unavailable_bytes"'));
});

test('Scene3DMoE surfaces exact active provenance in EncodingLegend, header badge, and accessibleSummary', async () => {
  const baseModel = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const baseArch = extractMoEArchitecture(baseModel)!;
  const synthArch = {
    ...baseArch,
    provenance: 'synthetic_demo' as const,
    layers: baseArch.layers.map((layer, idx) =>
      idx === 0
        ? {
            ...layer,
            isSyntheticDemo: true,
            provenance: 'synthetic_demo' as const,
            routerScores: Float32Array.from({ length: layer.expertCount }, (_, e) => (e < 8 ? 0.9 - e * 0.05 : 0.05)),
            topKIndices: [0, 1, 2, 3, 4, 5, 6, 7],
          }
        : layer,
    ),
  };

  const synthHtml = renderToStaticMarkup(
    createElement(Scene3DMoE, {
      architecture: synthArch,
      selectedLayer: 0,
      selectedExpert: 0,
      modifiedExperts: new Map(),
      expertBinaryDiffs: new Map(),
      healthReport: null,
      colorMode: 'router',
      onColorModeChange: () => {},
      editRevision: 0,
      onSelectExpert: () => {},
    }),
  );
  const synthToken = getEncodingToken('provenance_synthetic_demo');
  assert.ok(synthHtml.includes('data-testid="status-badge-provenance_synthetic_demo"'));
  assert.ok(synthHtml.includes(`Provenance: ${synthToken.label}`));
  assert.ok(synthHtml.includes('data-testid="encoding-legend"'));

  // Structural prior vs measured runtime telemetry
  const scores = new Array(128).fill(0.1);
  scores[0] = 0.99;
  const mixedModel: UnifiedModel = {
    ...baseModel,
    realMoEMetrics: {
      sourceLabel: 'Unit Test HF',
      layers: {
        0: {
          layerIndex: 0,
          metricKind: 'hf_router_bias',
          sourceTensor: 'blk.0.ffn_gate_inp.bias',
          routerScores: scores,
          minRaw: -1,
          maxRaw: 1,
        },
        1: {
          layerIndex: 1,
          metricKind: 'measured_routing_sidecar',
          hasMeasuredRoutingSidecar: true,
          sourceTensor: 'sidecar.layer1',
          routerScores: scores,
          minRaw: 0,
          maxRaw: 1,
        },
      },
    },
  };
  const mixedArch = extractMoEArchitecture(mixedModel)!;

  const structHtml = renderToStaticMarkup(
    createElement(Scene3DMoE, {
      architecture: mixedArch,
      selectedLayer: 0,
      selectedExpert: 0,
      modifiedExperts: new Map(),
      expertBinaryDiffs: new Map(),
      healthReport: null,
      colorMode: 'router',
      onColorModeChange: () => {},
      editRevision: 0,
      onSelectExpert: () => {},
    }),
  );
  assert.ok(structHtml.includes('data-testid="status-badge-provenance_structural_inference"'));
  assert.ok(structHtml.includes(`Provenance: ${getEncodingToken('provenance_structural_inference').label}`));

  const runtimeHtml = renderToStaticMarkup(
    createElement(Scene3DMoE, {
      architecture: mixedArch,
      selectedLayer: 1,
      selectedExpert: 0,
      modifiedExperts: new Map(),
      expertBinaryDiffs: new Map(),
      healthReport: null,
      colorMode: 'router',
      onColorModeChange: () => {},
      editRevision: 0,
      onSelectExpert: () => {},
    }),
  );
  assert.ok(runtimeHtml.includes('data-testid="status-badge-provenance_measured_runtime_telemetry"'));
  assert.ok(runtimeHtml.includes(`Provenance: ${getEncodingToken('provenance_measured_runtime_telemetry').label}`));

  const unmeasuredHtml = renderToStaticMarkup(
    createElement(Scene3DMoE, {
      architecture: mixedArch,
      selectedLayer: 2,
      selectedExpert: 0,
      modifiedExperts: new Map(),
      expertBinaryDiffs: new Map(),
      healthReport: null,
      colorMode: 'router',
      onColorModeChange: () => {},
      editRevision: 0,
      onSelectExpert: () => {},
    }),
  );
  assert.ok(unmeasuredHtml.includes('data-testid="status-badge-provenance_unavailable_bytes"'));
  assert.ok(unmeasuredHtml.includes(`Provenance: ${getEncodingToken('provenance_unavailable_bytes').label}`));
});
