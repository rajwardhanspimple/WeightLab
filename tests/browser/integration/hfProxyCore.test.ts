import assert from 'node:assert/strict';
import test from 'node:test';
import { buildBinary3DSceneData } from '../../../src/core/visualization/binary3DLayout';
import { buildUnifiedModelFromHfManifest, parseApiJsonOrThrow } from '../../../src/core/huggingface/hfLiveLoader';
import {
  clearHfProxyCachesForTests,
  computeRealRouterMetricsFromSlice,
  computeSampledByteRms,
  fetchHfTensorSlice,
  fetchShardHeader,
  getOrLoadHfRepoIndex,
  MAX_HF_SLICE_BYTES,
  parseJsonTextSafely,
  setHfProxyFetcherForTests,
  startOrPollHfRepoManifest,
  validateByteRange,
  validateHfFileName,
  validateHfRepoId,
  validateHfTensorName,
} from '../../../src/core/huggingface/hfProxyCore';
import { extractMoEArchitecture } from '../../../src/engines/moe/moeEngine';
import { inferTensorLayerAndRole } from '../../../src/core/types';

function encodeBf16Array(values: number[]): Uint8Array {
  const out = new Uint8Array(values.length * 2);
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  for (let i = 0; i < values.length; i++) {
    f32[0] = values[i];
    const bf = u32[0] >>> 16;
    out[i * 2] = bf & 0xff;
    out[i * 2 + 1] = (bf >>> 8) & 0xff;
  }
  return out;
}

function buildMockSafeTensorsShard(
  tensors: Array<{ name: string; dtype: string; shape: number[]; bytes: Uint8Array }>,
): Uint8Array {
  const header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};
  let cursor = 0;
  for (const t of tensors) {
    header[t.name] = {
      dtype: t.dtype,
      shape: t.shape,
      data_offsets: [cursor, cursor + t.bytes.byteLength],
    };
    cursor += t.bytes.byteLength;
  }
  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + headerBytes.byteLength + cursor);
  new DataView(out.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);
  let pos = 8 + headerBytes.byteLength;
  for (const t of tensors) {
    out.set(t.bytes, pos);
    pos += t.bytes.byteLength;
  }
  return out;
}

function createMockHfFetcher(files: Record<string, Uint8Array | string>) {
  return async (input: string, init?: RequestInit): Promise<Response> => {
    const url = new URL(input);
    if(url.pathname.startsWith('/api/models/'))return new Response(JSON.stringify({sha:'0123456789abcdef0123456789abcdef01234567'}),{status:200});
    const key = url.pathname.replace(/^\/+/, '').replace('/resolve/0123456789abcdef0123456789abcdef01234567/', '/resolve/main/');
    const payload = files[key];
    if (payload === undefined) {
      return new Response('Not Found', { status: 404 });
    }
    const bytes = typeof payload === 'string' ? new TextEncoder().encode(payload) : payload;
    const headersMap = new Headers(init?.headers);
    const range = headersMap.get('Range');
    if (range) {
      const m = /^bytes=(\d+)-(\d+)$/.exec(range);
      if (m) {
        const start = Number(m[1]);
        const end = Math.min(bytes.byteLength - 1, Number(m[2]));
        const slice = bytes.slice(start, end + 1);
        return new Response(slice.buffer.slice(slice.byteOffset, slice.byteOffset + slice.byteLength) as ArrayBuffer, {
          status: 206,
          headers: {
            'content-type': 'application/octet-stream',
            'content-range': `bytes ${start}-${end}/${bytes.byteLength}`,
          },
        });
      }
    }
    return new Response(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer, {
      status: 200,
      headers: {
        'content-type': typeof payload === 'string' ? 'application/json' : 'application/octet-stream',
      },
    });
  };
}

test('hfProxyCore validators reject path traversal, SSRF targets, and oversized byte slices', () => {
  assert.equal(validateHfRepoId('nvidia/DeepSeek-V4.1-Flash-NVFP4'), 'nvidia/DeepSeek-V4.1-Flash-NVFP4');
  assert.equal(validateHfRepoId('Tesseract3D/ERGO-NVFP4'), 'Tesseract3D/ERGO-NVFP4');

  for (const badRepo of [
    '',
    'just-one-segment',
    '../etc/passwd',
    'nvidia/../secret',
    'http://127.0.0.1:8080/foo',
    'http://169.254.169.254/latest/meta-data',
    'owner/repo/extra',
    'owner/repo?foo=bar',
    'owner/repo#frag',
  ]) {
    assert.throws(() => validateHfRepoId(badRepo), `Expected invalid repo rejection for "${badRepo}"`);
  }

  assert.equal(validateHfFileName('model-00001-of-00065.safetensors'), 'model-00001-of-00065.safetensors');
  for (const badFile of ['', '../secret.safetensors', 'dir/file.safetensors', 'script.js', 'http://evil.com/a.json']) {
    assert.throws(() => validateHfFileName(badFile), `Expected invalid file rejection for "${badFile}"`);
  }

  assert.equal(validateHfTensorName('layers.1.feed_forward.down_proj.weight'), 'layers.1.feed_forward.down_proj.weight');
  for (const badTensor of ['', '../evil', 'layers/0/weight', 'foo?bar=1']) {
    assert.throws(() => validateHfTensorName(badTensor), `Expected invalid tensor rejection for "${badTensor}"`);
  }

  assert.deepEqual(validateByteRange('0', '512'), { start: 0, end: 512 });
  assert.throws(() => validateByteRange('-1', '10'));
  assert.throws(() => validateByteRange('100', '100'));
  assert.throws(() => validateByteRange('0', String(MAX_HF_SLICE_BYTES + 1)));
});

test('parseJsonTextSafely and parseApiJsonOrThrow reject HTML gateway pages cleanly without raw Unexpected token errors', async () => {
  assert.throws(
    () => parseJsonTextSafely('<!doctype html><html><body>504 Gateway Timeout</body></html>', 'config.json'),
    (err: unknown) => {
      assert.ok(err instanceof Error);
      assert.match(err.message, /HTML page instead of JSON/i);
      assert.doesNotMatch(err.message, /Unexpected token/i);
      return true;
    },
  );

  const html504 = new Response('<!doctype html><html><body>504 Gateway Timeout</body></html>', {
    status: 504,
    headers: { 'content-type': 'text/html; charset=utf-8' },
  });
  await assert.rejects(
    () => parseApiJsonOrThrow(html504, 'nvidia/Kimi-K3.1-Pro-NVFP4'),
    (err: unknown) => {
      assert.ok(err instanceof Error);
      assert.match(err.message, /HTTP 504 HTML/i);
      assert.doesNotMatch(err.message, /Unexpected token/i);
      return true;
    },
  );

  const spaHtml200 = new Response('<!doctype html><html><body><div id="root"></div></body></html>', {
    status: 200,
    headers: { 'content-type': 'text/html' },
  });
  await assert.rejects(
    () => parseApiJsonOrThrow(spaHtml200, 'nvidia/Kimi-K3.1-Pro-NVFP4'),
    (err: unknown) => {
      assert.ok(err instanceof Error);
      assert.match(err.message, /SPA HTML page/i);
      return true;
    },
  );

  const okJson = new Response(JSON.stringify({ status: 'loading' }), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
  const parsed = await parseApiJsonOrThrow<{ status: string }>(okJson, 'test');
  assert.equal(parsed.status, 'loading');

  assert.throws(() => startOrPollHfRepoManifest('../invalid'), /Invalid Hugging Face repository ID/);
});

test('computeRealRouterMetricsFromSlice decodes real F32 1D bias, BF16 [E,H], and transposed BF16 [H,E] router slices honestly', () => {
  // 1. 1D F32 router bias [4] (DeepSeek/GLM/Kimi style) — never fabricates pseudo-RMS from bias!
  const biasVals = new Float32Array([11.1, 15.8, 12.4, 14.2]);
  const biasBytes = new Uint8Array(biasVals.buffer);
  const biasMetrics = computeRealRouterMetricsFromSlice(biasBytes, 'F32', [4], 4);
  assert.ok(biasMetrics);
  assert.equal(biasMetrics.metricKind, 'hf_router_bias');
  assert.equal(biasMetrics.routerScores.length, 4);
  assert.equal(biasMetrics.expertRms, undefined, '1D router bias must not fabricate fake expertRms');
  assert.equal(biasMetrics.expertRmsKind, 'unavailable');
  assert.ok(biasMetrics.routerScores[1] > biasMetrics.routerScores[3]);
  assert.ok(biasMetrics.routerScores[3] > biasMetrics.routerScores[2]);
  assert.ok(biasMetrics.routerScores[2] > biasMetrics.routerScores[0]);

  // Degenerate all-equal constant bias returns null so caller falls back to 2D router weight L2
  const constBias = new Uint8Array(new Float32Array([0, 0, 0, 0]).buffer);
  assert.equal(computeRealRouterMetricsFromSlice(constBias, 'F32', [4], 4), null);

  // 2. 2D BF16 [E=3, H=2] router weight (Qwen4 style)
  const qwenBytes = encodeBf16Array([
    0.1, 0.1, // E0 rms ~0.1
    0.8, 0.6, // E1 rms ~0.707
    0.3, 0.4, // E2 rms ~0.353
  ]);
  const qwenMetrics = computeRealRouterMetricsFromSlice(qwenBytes, 'BF16', [3, 2], 3);
  assert.ok(qwenMetrics);
  assert.equal(qwenMetrics.metricKind, 'hf_router_weight_l2');
  assert.ok(qwenMetrics.expertRms && qwenMetrics.expertRmsKind === 'router_derived');
  assert.ok(qwenMetrics.routerScores[1] > qwenMetrics.routerScores[2]);
  assert.ok(qwenMetrics.routerScores[2] > qwenMetrics.routerScores[0]);
  assert.ok(qwenMetrics.expertRms[1] > 0.6 && qwenMetrics.expertRms[0] < 0.15);

  // 3. 2D transposed BF16 [H=2, E=3] router weight (ERGO gate_kernel style)
  const ergoBytes = encodeBf16Array([
    0.2, 0.05, 0.9, // row 0 across E0, E1, E2
    0.2, 0.05, 0.9, // row 1 across E0, E1, E2
  ]);
  const ergoMetrics = computeRealRouterMetricsFromSlice(ergoBytes, 'BF16', [2, 3], 3);
  assert.ok(ergoMetrics);
  assert.equal(ergoMetrics.metricKind, 'hf_router_weight_l2');
  assert.ok(ergoMetrics.routerScores[2] > ergoMetrics.routerScores[0]);
  assert.ok(ergoMetrics.routerScores[0] > ergoMetrics.routerScores[1]);

  // 4. Packed U8 FP4 returns undefined without sidecar scales (no fabricated 0.06 multiplier),
  //    and exact physical RMS when real F8_E4M3 sidecar scale + scale_2 are supplied
  const packedBytes = new Uint8Array([0xf7, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22]); // 16 nibbles (1 block)
  assert.equal(computeSampledByteRms(packedBytes, 'U8'), undefined);
  // F8_E4M3 0x38 = 1.0, scale_2 = 0.25 -> exact physical scale = 0.25
  const withSidecarRms = computeSampledByteRms(packedBytes, 'U8', new Uint8Array([0x38]), 0.25);
  assert.ok(withSidecarRms !== undefined && Number.isFinite(withSidecarRms) && withSidecarRms > 0);
  // 2 weights of ±6.0*0.25=±1.5 (sq=2.25*2=4.5), 14 weights of +1.0*0.25=0.25 (sq=0.0625*14=0.875) -> sqrt(5.375/16)
  const expectedRms = Math.sqrt((2 * 1.5 * 1.5 + 14 * 0.25 * 0.25) / 16);
  assert.ok(Math.abs(withSidecarRms - expectedRms) < 1e-5);
});

test('inferTensorLayerAndRole separates vision blocks & quant_scale sidecars cleanly from Language Layer 0', () => {
  assert.equal(inferTensorLayerAndRole('vision.blocks.12.attn.qkv.weight').group, 'Vision Encoder');
  assert.equal(inferTensorLayerAndRole('vision.blocks.12.attn.qkv.weight').layerIndex, null);
  assert.equal(inferTensorLayerAndRole('model.visual.blocks.4.mlp.fc1.weight').group, 'Vision Encoder');
  assert.equal(inferTensorLayerAndRole('layers.3.attn.wq_a.weight_scale').role, 'quant_scale');
  assert.equal(inferTensorLayerAndRole('layers.3.attn.wq_a.weight').layerIndex, 3);
  assert.equal(inferTensorLayerAndRole('layers.3.attn.wq_a.weight').role, 'attn_q');
});

test('hfProxyCore parses multi-shard packed-3D SafeTensors config, headers, raw byte slices, and real router L2 offline', async () => {
  const repo = 'mock/ERGO-NVFP4-Fixture';
  const routerVals: number[] = [];
  // Transposed [H=4, E=8] router weight where E5 has the strongest norm
  for (let h = 0; h < 4; h++) {
    for (let e = 0; e < 8; e++) {
      routerVals.push(e === 5 ? 0.9 : 0.1 + e * 0.03);
    }
  }
  const kNormBytes = encodeBf16Array([0.5, -0.25, 0.75, -0.5, 0.25, 0.125, -0.75, 1.0]);
  const gateKernelBytes = encodeBf16Array(routerVals);
  // Packed 3D [8, 2, 16] U8 = 256 bytes (each row has 32 FP4 values = 16 bytes, 2 scales/row)
  const packedDown = new Uint8Array(256);
  for (let i = 0; i < packedDown.length; i++) packedDown[i] = ((i * 7 + 3) & 0x77) | 0x11;
  const packedDownScale = new Uint8Array(32).fill(0x38); // F8_E4M3 1.0

  const shard1 = buildMockSafeTensorsShard([
    { name: 'layers.0.attention.k_norm.weight', dtype: 'BF16', shape: [8], bytes: kNormBytes },
    { name: 'layers.1.feed_forward.gate_kernel', dtype: 'BF16', shape: [4, 8], bytes: gateKernelBytes },
  ]);
  const shard2 = buildMockSafeTensorsShard([
    { name: 'layers.1.feed_forward.down_proj.weight', dtype: 'U8', shape: [8, 2, 16], bytes: packedDown },
    { name: 'layers.1.feed_forward.down_proj.weight_scale', dtype: 'F8_E4M3', shape: [8, 2, 2], bytes: packedDownScale },
  ]);

  const indexJson = JSON.stringify({
    weight_map: {
      'layers.0.attention.k_norm.weight': 'model-00001-of-00002.safetensors',
      'layers.1.feed_forward.gate_kernel': 'model-00001-of-00002.safetensors',
      'layers.1.feed_forward.down_proj.weight': 'model-00002-of-00002.safetensors',
      'layers.1.feed_forward.down_proj.weight_scale': 'model-00002-of-00002.safetensors',
    },
  });
  const configJson = JSON.stringify({
    model_type: 'ergo',
    num_hidden_layers: 2,
    hidden_size: 4,
    num_local_experts: 8,
    num_experts_per_tok: 2,
  });

  setHfProxyFetcherForTests(
    createMockHfFetcher({
      [`${repo}/resolve/main/config.json`]: configJson,
      [`${repo}/resolve/main/model.safetensors.index.json`]: indexJson,
      [`${repo}/resolve/main/model-00001-of-00002.safetensors`]: shard1,
      [`${repo}/resolve/main/model-00002-of-00002.safetensors`]: shard2,
    }),
  );
  clearHfProxyCachesForTests();

  try {
    const idx = await getOrLoadHfRepoIndex(repo);
    assert.equal(idx.manifest.repo, repo);
    assert.equal(idx.manifest.numLayers, 2);
    assert.equal(idx.manifest.numExperts, 8);
    assert.equal(idx.manifest.numExpertsPerTok, 2);
    assert.equal(idx.manifest.shardCount, 2);
    assert.equal(idx.manifest.totalRawTensorCount, 4);
    assert.equal(idx.manifest.layoutKind, 'packed_3d');
    assert.ok(idx.manifest.moeMetrics, 'Expected real HF moeMetrics from gate_kernel');
    assert.ok(idx.manifest.moeMetrics.layers[1], 'Expected layer 1 real router metrics');

    // Verify shard 2 real U8 dtype was actually inspected (no synthetic BF16 fallback)
    const downMeta = idx.manifest.tensors.find((t) => t.name === 'layers.1.feed_forward.down_proj.weight');
    assert.ok(downMeta);
    assert.equal(downMeta.dtype, 'U8');
    assert.deepEqual(downMeta.shape, [8, 2, 16]);
    // A U8 tensor and a scale-shaped neighbor do not alone establish NVFP4.
    const unknown=buildUnifiedModelFromHfManifest(idx.manifest);
    assert.equal(unknown.tensors.find(t=>t.name===downMeta.name)?.isRawOnly,true);
    const declared=buildUnifiedModelFromHfManifest({...idx.manifest,config:{...idx.manifest.config,quantization_config:{quant_method:"modelopt",quant_algo:"NVFP4"}}});
    assert.equal(declared.tensors.find(t=>t.name===downMeta.name)?.isRawOnly,false);
    assert.equal(declared.totalParams-unknown.totalParams,256);
    await assert.rejects(()=>fetchHfTensorSlice(repo,"layers.0.attention.k_norm.weight",0,16,"f".repeat(40)),/revision changed/);
    await assert.rejects(()=>fetchHfTensorSlice(repo,"layers.0.attention.k_norm.weight",0,17,idx.manifest.revision),/exceeds/);

    // Cached polling returns ready immediately
    const status = startOrPollHfRepoManifest(repo);
    assert.equal(status.status, 'ready');

    // Stream exact HTTP 206 raw slice from mock shard
    const slice = await fetchHfTensorSlice(repo, 'layers.0.attention.k_norm.weight', 0, 16);
    assert.deepEqual(slice.bytes, kNormBytes);
  } finally {
    setHfProxyFetcherForTests(null);
    clearHfProxyCachesForTests();
  }
});

test('hfProxyCore groups split-expert shards, streams >4 spanned experts cleanly, and builds clean Studio 3D layout offline', async () => {
  const repo = 'mock/DeepSeek-NVFP4-Fixture';
  const numExperts = 6;
  const bias = new Float32Array([0.1, 0.9, 0.3, 0.7, 0.2, 0.5]);
  const shard1Tensors: Array<{ name: string; dtype: string; shape: number[]; bytes: Uint8Array }> = [
    {
      name: 'model.layers.0.mlp.gate.e_score_correction_bias',
      dtype: 'F32',
      shape: [numExperts],
      bytes: new Uint8Array(bias.buffer.slice(0)),
    },
    {
      name: 'vision.blocks.0.attn.qkv.weight',
      dtype: 'BF16',
      shape: [8, 8],
      bytes: encodeBf16Array(new Array(64).fill(0.25)),
    },
  ];
  const shard2Tensors: Array<{ name: string; dtype: string; shape: number[]; bytes: Uint8Array }> = [];
  const weightMap: Record<string, string> = {
    'model.layers.0.mlp.gate.e_score_correction_bias': 'model-00001-of-00002.safetensors',
    'vision.blocks.0.attn.qkv.weight': 'model-00001-of-00002.safetensors',
  };

  for (let e = 0; e < numExperts; e++) {
    for (const proj of ['gate_proj', 'up_proj', 'down_proj']) {
      const name = `model.layers.0.mlp.experts.${e}.${proj}.weight`;
      const bytes = new Uint8Array(64).fill((e + 1) * 0x11);
      const targetList = e < 3 ? shard1Tensors : shard2Tensors;
      targetList.push({ name, dtype: 'U8', shape: [4, 16], bytes });
      weightMap[name] = e < 3 ? 'model-00001-of-00002.safetensors' : 'model-00002-of-00002.safetensors';
    }
  }

  const shard1 = buildMockSafeTensorsShard(shard1Tensors);
  const shard2 = buildMockSafeTensorsShard(shard2Tensors);
  const configJson = JSON.stringify({
    model_type: 'deepseek_v3',
    num_hidden_layers: 1,
    hidden_size: 32,
    n_routed_experts: numExperts,
    num_experts_per_tok: 2,
  });

  setHfProxyFetcherForTests(
    createMockHfFetcher({
      [`${repo}/resolve/main/config.json`]: configJson,
      [`${repo}/resolve/main/model.safetensors.index.json`]: JSON.stringify({ weight_map: weightMap }),
      [`${repo}/resolve/main/model-00001-of-00002.safetensors`]: shard1,
      [`${repo}/resolve/main/model-00002-of-00002.safetensors`]: shard2,
    }),
  );
  clearHfProxyCachesForTests();

  try {
    const idx = await getOrLoadHfRepoIndex(repo);
    assert.equal(idx.manifest.layoutKind, 'split_experts');
    assert.ok(idx.manifest.moeMetrics?.layers[0]);

    const model = buildUnifiedModelFromHfManifest(idx.manifest, async (r, tensor, start, end) => {
      const res = await fetchHfTensorSlice(r, tensor, start, end);
      return res.bytes;
    });

    const arch = extractMoEArchitecture(model);
    assert.ok(arch, 'Expected MoE architecture extracted from split-expert fixture');
    assert.equal(arch.metricsSource, 'hf_real');
    assert.equal(arch.expertsPerLayer, numExperts);
    assert.equal(arch.expertsUsed, 2);

    // Studio 3D must NOT claim .wmap derived and must filter vision clutter
    const scene3d = buildBinary3DSceneData({
      model,
      selectedTensorName: model.tensors[0]?.name ?? null,
      modifiedTensorNames: new Set(),
      glyphMode: 'bits',
      layoutMode: 'architecture',
      colorMode: 'role',
      colormap: 'viridis',
      lodScope: 'all',
      getResolvedRawBytes: (name) => model.tensors.find((t) => t.name === name)?.previewBytes ?? new Uint8Array(0),
      getResolvedFloats: () => new Float32Array(0),
    });
    assert.equal(scene3d.isWmapDerived, false);
    assert.ok(scene3d.volumes.length > 0);

    // UB-008: reading a slice spanning ALL 6 experts (>4!) must return non-zero exact bytes for experts 4 and 5
    const firstLayer = arch.layers[0];
    assert.ok(firstLayer.gateTensor?.source);
    const allSixBytes = await firstLayer.gateTensor.source.readSlice(0, 6 * 64);
    assert.equal(allSixBytes.byteLength, 6 * 64);
    for (let e = 0; e < numExperts; e++) {
      assert.equal(allSixBytes[e * 64], (e + 1) * 0x11, `Expert ${e} byte must not be zero-filled`);
      assert.equal(allSixBytes[e * 64 + 63], (e + 1) * 0x11, `Expert ${e} tail byte must match`);
    }
  } finally {
    setHfProxyFetcherForTests(null);
    clearHfProxyCachesForTests();
  }
});

test('fetchShardHeader coalesces 6 concurrent cold-shard slice calls into one 64 KiB prefix Range request', async () => {
  const repo = 'mock/Coalesce-Cold-Shard';
  const shard1 = buildMockSafeTensorsShard([
    { name: 'model.embed_tokens.weight', dtype: 'BF16', shape: [8, 8], bytes: new Uint8Array(128).fill(1) },
    { name: 'model.layers.0.mlp.experts.0.gate_proj.weight', dtype: 'U8', shape: [4, 16], bytes: new Uint8Array(64).fill(1) },
  ]);
  const shard2 = buildMockSafeTensorsShard([
    { name: 'model.layers.2.mlp.experts.0.gate_proj.weight', dtype: 'U8', shape: [4, 16], bytes: new Uint8Array(64).fill(2) },
  ]);
  const coldTensors = Array.from({ length: 6 }, (_, i) => ({
    name: `model.layers.3.mlp.experts.${i + 1}.gate_proj.weight`,
    dtype: 'U8',
    shape: [4, 16],
    bytes: new Uint8Array(64).fill(0x20 + i),
  }));
  const shard3Cold = buildMockSafeTensorsShard(coldTensors);
  const shard4 = buildMockSafeTensorsShard([
    { name: 'model.layers.3.mlp.experts.0.gate_proj.weight', dtype: 'U8', shape: [4, 16], bytes: new Uint8Array(64).fill(3) },
    { name: 'model.layers.4.mlp.experts.0.gate_proj.weight', dtype: 'U8', shape: [4, 16], bytes: new Uint8Array(64).fill(4) },
    { name: 'lm_head.weight', dtype: 'BF16', shape: [8, 8], bytes: new Uint8Array(128).fill(5) },
  ]);

  const weightMap: Record<string, string> = {
    'model.embed_tokens.weight': 'model-00001-of-00004.safetensors',
    'model.layers.0.mlp.experts.0.gate_proj.weight': 'model-00001-of-00004.safetensors',
    'model.layers.2.mlp.experts.0.gate_proj.weight': 'model-00002-of-00004.safetensors',
    'model.layers.3.mlp.experts.0.gate_proj.weight': 'model-00004-of-00004.safetensors',
    'model.layers.4.mlp.experts.0.gate_proj.weight': 'model-00004-of-00004.safetensors',
    'lm_head.weight': 'model-00004-of-00004.safetensors',
  };
  for (const t of coldTensors) {
    weightMap[t.name] = 'model-00003-of-00004.safetensors';
  }

  const baseFetcher = createMockHfFetcher({
    [`${repo}/resolve/main/config.json`]: JSON.stringify({
      model_type: 'deepseek_v3',
      num_hidden_layers: 5,
      hidden_size: 32,
      n_routed_experts: 7,
      num_experts_per_tok: 2,
    }),
    [`${repo}/resolve/main/model.safetensors.index.json`]: JSON.stringify({ weight_map: weightMap }),
    [`${repo}/resolve/main/model-00001-of-00004.safetensors`]: shard1,
    [`${repo}/resolve/main/model-00002-of-00004.safetensors`]: shard2,
    [`${repo}/resolve/main/model-00003-of-00004.safetensors`]: shard3Cold,
    [`${repo}/resolve/main/model-00004-of-00004.safetensors`]: shard4,
  });

  const coldShardRanges: string[] = [];
  setHfProxyFetcherForTests(async (input, init) => {
    const url = new URL(input);
    const range = new Headers(init?.headers).get('Range');
    if (url.pathname.endsWith('/model-00003-of-00004.safetensors') && range) {
      coldShardRanges.push(range);
      // Yield a tick so all 6 concurrent callers collide while the header request is in flight
      await new Promise((r) => setTimeout(r, 5));
    }
    return baseFetcher(input, init);
  });
  clearHfProxyCachesForTests();

  try {
    await getOrLoadHfRepoIndex(repo);
    assert.equal(coldShardRanges.length, 0, 'Cold shard must remain uncached after manifest load');

    const slices = await Promise.all(
      coldTensors.map((t) => fetchHfTensorSlice(repo, t.name, 0, 64)),
    );
    for (let i = 0; i < coldTensors.length; i++) {
      assert.deepEqual(slices[i].bytes, coldTensors[i].bytes);
    }

    const prefixHeaderReqs = coldShardRanges.filter((r) => r === 'bytes=0-65535');
    const secondHeaderReqs = coldShardRanges.filter((r) => /^bytes=(?:8|65536)-/.test(r));
    assert.equal(prefixHeaderReqs.length, 1, 'Expected exactly 1 coalesced 64 KiB prefix header request');
    assert.equal(secondHeaderReqs.length, 0, 'Expected 0 second header requests when header fits in 64 KiB');
    assert.equal(coldShardRanges.length, 7, 'Expected 1 header request + 6 tensor slice requests');
  } finally {
    setHfProxyFetcherForTests(null);
    clearHfProxyCachesForTests();
  }
});

test('fetchShardHeader fetches only tail bytes=65536-... when SafeTensors header exceeds 65,528 bytes', async () => {
  const repo = 'mock/Large-Header-Shard';
  const shardName = 'model-00001-of-00001.safetensors';
  // Build ~75 KiB JSON header with >700 tensors
  const tensors = Array.from({ length: 750 }, (_, i) => ({
    name: `model.layers.${Math.floor(i / 10)}.mlp.experts.${i % 10}.gate_proj_long_descriptor_name_${String(i).padStart(4, '0')}.weight`,
    dtype: 'BF16',
    shape: [2, 4],
    bytes: new Uint8Array(16).fill(i & 0xff),
  }));
  const shardBytes = buildMockSafeTensorsShard(tensors);
  const headerLen = Number(new DataView(shardBytes.buffer).getBigUint64(0, true));
  assert.ok(headerLen > 65_528, `Expected headerLen (${headerLen}) > 65,528 bytes`);

  const baseFetcher = createMockHfFetcher({
    [`${repo}/resolve/main/${shardName}`]: shardBytes,
  });
  const recordedRanges: string[] = [];
  setHfProxyFetcherForTests(async (input, init) => {
    const range = new Headers(init?.headers).get('Range');
    if (range) recordedRanges.push(range);
    return baseFetcher(input, init);
  });
  clearHfProxyCachesForTests();

  try {
    const parsed = await fetchShardHeader(repo, shardName);
    assert.deepEqual(recordedRanges, ['bytes=0-65535', `bytes=65536-${8 + headerLen - 1}`]);
    assert.equal(parsed.shard, shardName);
    assert.equal(parsed.dataStart, 8 + headerLen);
    assert.equal(parsed.totalBytes, shardBytes.byteLength);
    assert.equal(Object.keys(parsed.entries).length, tensors.length);
    assert.deepEqual(parsed.entries[tensors[0].name], {
      dtype: 'BF16',
      shape: [2, 4],
      data_offsets: [0, 16],
    });
    const lastIdx = tensors.length - 1;
    assert.deepEqual(parsed.entries[tensors[lastIdx].name], {
      dtype: 'BF16',
      shape: [2, 4],
      data_offsets: [lastIdx * 16, (lastIdx + 1) * 16],
    });
  } finally {
    setHfProxyFetcherForTests(null);
    clearHfProxyCachesForTests();
  }
});

test('fetchShardHeader evicts failed in-flight promise so a subsequent retry succeeds', async () => {
  const repo = 'mock/Retry-Eviction';
  const shardName = 'model.safetensors';
  const shardBytes = buildMockSafeTensorsShard([
    { name: 'layers.0.weight', dtype: 'F32', shape: [4], bytes: new Uint8Array(16).fill(7) },
  ]);
  const baseFetcher = createMockHfFetcher({
    [`${repo}/resolve/main/${shardName}`]: shardBytes,
  });

  let shardAttempts = 0;
  setHfProxyFetcherForTests(async (input, init) => {
    const url = new URL(input);
    if (url.pathname.endsWith(`/${shardName}`)) {
      shardAttempts++;
      if (shardAttempts === 1) {
        return new Response('Internal Server Error', { status: 500 });
      }
    }
    return baseFetcher(input, init);
  });
  clearHfProxyCachesForTests();

  try {
    await assert.rejects(() => fetchShardHeader(repo, shardName));
    const retried = await fetchShardHeader(repo, shardName);
    assert.equal(shardAttempts, 2);
    assert.equal(retried.shard, shardName);
    assert.deepEqual(retried.entries['layers.0.weight'].shape, [4]);
  } finally {
    setHfProxyFetcherForTests(null);
    clearHfProxyCachesForTests();
  }
});


