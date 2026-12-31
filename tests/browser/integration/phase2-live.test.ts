import assert from 'node:assert/strict';
import test from 'node:test';
import { buildUnifiedModelFromHfManifest, HF_LIVE_PRESETS, type HfSliceFetcher } from '../../../src/core/huggingface/hfLiveLoader';
import type { HfManifestTensor, HfModelManifestResponse } from '../../../src/core/huggingface/hfProxyCore';
import {
  computeLogicalFingerprint,
  computePhysicalFingerprint,
  layoutDigest,
  verifyPhysicalFingerprint,
} from '../../../src/core/storage/layoutFingerprint';
import { extractMoEArchitecture, readExpertProjectionBytes, type MoEProjectionKey } from '../../../src/engines/moe/moeEngine';
import {
  checkMoexInjectionCompatibility,
  extractExpertsToMoex,
  parseMoex,
  validateMoexManifestAgainstExpxSchema,
  type ParsedMoEXArchive,
} from '../../../src/core/formats/moexCodec';
import { sha256BytesHex } from '../../../src/core/sha256';
import { GGMLType, type UnifiedModel } from '../../../src/core/types';

/**
 * Phase 2 Lane A — LIVE-STREAMED MODEL VERIFICATION (offline, mocked).
 *
 * Proves the live HF path end-to-end for every HF_LIVE_PRESETS family shape
 * without any network: synthetic HfModelManifestResponse + in-memory blob
 * fetcher (patterns reused from hfProxyCore.test.ts / moeEngine.test.ts) ->
 * buildUnifiedModelFromHfManifest -> extractMoEArchitecture ->
 * readExpertProjectionBytes (incl. U8/F8_E4M3 scaleBytes via readScaleSlice)
 * -> extractExpertsToMoex (.moex) -> parseMoex round-trip with BIT-EXACT
 * payloads and Phase-1 layout fingerprints.
 *
 * Preset coverage matrix (fixture E=6 experts, per-expert packed slice
 * [4 rows x 16 packed bytes] = 64 B = 128 FP4 weights; real preset expert
 * counts are asserted against HF_LIVE_PRESETS, fixtures stay tiny/offline):
 *   deepseek_v4_1_flash_nvfp4  -> packed-3D U8 ............ test 1
 *   qwen4_nvfp4                -> packed-3D U8 ............ test 1
 *   kimi_k3_1_pro_nvfp4        -> split-expert GROUPED .... test 2
 *   glm_5_3_nvfp4              -> split-expert DIRECT ..... test 3
 *   ergo_1_nvfp4               -> packed-3D + transposed
 *                                 [H,E] router ............ test 4
 * Test 5 pins the U8 byteLength-derivation risk from Phase 1.
 *
 * Packed-byte convention (codebase-wide, see tensorIO cols*2 for FP4):
 * SafeTensors U8 NVFP4 shapes store PACKED BYTES in the last dim, so
 * product(shape) == byteLength and the logical FP4 weight count is 2x.
 */

const E = 6;
const ROWS = 4;
const COLS_PACKED = 16; // packed U8 bytes per row (= 32 FP4 weights)
const PER_EXPERT_BYTES = ROWS * COLS_PACKED; // 64
const PER_EXPERT_SCALES = PER_EXPERT_BYTES / 8; // 8 F8_E4M3 scales (16 weights/scale, 2 weights/byte)
const HIDDEN = 8;
const PROJS = ['gate', 'up', 'down'] as const satisfies readonly MoEProjectionKey[];
type Proj = (typeof PROJS)[number];

function patternBytes(len: number, seed: number): Uint8Array {
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = (seed * 37 + i * 17 + Math.floor(i / 8) * 11 + ((i >> 2) & 0x3)) & 0xff;
  }
  return out;
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((a, p) => a + p.byteLength, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.byteLength;
  }
  return out;
}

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

/** In-memory HF slice fetcher: serves [start,end) of a named blob, throws on anything unexpected. */
function fetcherFromBlobs(blobs: Map<string, Uint8Array>): HfSliceFetcher {
  return async (_repo, tensorName, start, end) => {
    const blob = blobs.get(tensorName);
    if (!blob) throw new Error(`Mock HF fetcher: no blob for "${tensorName}" [${start}, ${end})`);
    if (start < 0 || end > blob.byteLength || end < start) {
      throw new Error(`Mock HF fetcher: range [${start}, ${end}) out of bounds for "${tensorName}" (${blob.byteLength} B)`);
    }
    return blob.slice(start, end);
  };
}

function makeManifest(p: {
  repo: string;
  modelType: string;
  layoutKind: HfModelManifestResponse['layoutKind'];
  tensors: HfManifestTensor[];
  layerIndex: number;
  routerTensorName: string;
  numLayers?: number;
}): HfModelManifestResponse {
  const scores = Array.from({ length: E }, (_, e) => (e + 1) / (E + 2));
  const totalSizeBytes = p.tensors.reduce((a, t) => a + t.byteLength, 0);
  return {
    repo: p.repo,
    modelType: p.modelType,
    architectures: [`${p.modelType}ForCausalLM`],
    numLayers: p.numLayers ?? p.layerIndex + 1,
    hiddenSize: HIDDEN,
    numExperts: E,
    numExpertsPerTok: 2,
    shardCount: 2,
    totalRawTensorCount: p.tensors.length,
    totalSizeBytes,
    vocabSize: 32000,
    contextLength: 4096,
    config: { model_type: p.modelType, hidden_size: HIDDEN, num_experts: E, quantization_config:{quant_method:"modelopt",quant_algo:"NVFP4"} },
    layoutKind: p.layoutKind,
    tensors: p.tensors.map(t=>t.splitExpertGroup?{...t,nvfp4ScaleLayoutVerified:true}:t),
    moeMetrics: {
      sourceLabel: `Phase2 live fixture · ${p.repo}`,
      layers: {
        [p.layerIndex]: {
          layerIndex: p.layerIndex,
          metricKind: 'hf_router_weight_l2',
          sourceTensor: p.routerTensorName,
          routerScores: scores,
          expertRms: scores.map((s) => s * 0.2),
          expertRmsKind: 'router_derived',
          minRaw: 0.05,
          maxRaw: 1,
        },
      },
    },
  };
}

interface PackedFixture {
  model: UnifiedModel;
  layerIndex: number;
  /** expected raw packed bytes per projection per expert */
  perExpert: Record<Proj, Uint8Array[]>;
  /** expected F8_E4M3 sidecar slice per projection per expert (PER_EXPERT_SCALES bytes) */
  perExpertScales: Record<Proj, Uint8Array[]>;
  routerBytes: Uint8Array;
}

/**
 * Packed-3D U8 fixture: one [E, ROWS, COLS_PACKED] tensor per projection plus
 * its `[E, ROWS, 2]` F8_E4M3 `*_scale` sidecar, and a 2D router tensor.
 * `routerShape`/`routerBytes` are caller-supplied ([E,H] regular or [H,E]
 * transposed ERGO gate_kernel).
 */
function buildPacked3DFixture(opts: {
  repo: string;
  modelType: string;
  layerIndex: number;
  names: Record<Proj, string>;
  routerName: string;
  routerShape: number[];
  routerBytes: Uint8Array;
  seedBase: number;
}): PackedFixture {
  const blobs = new Map<string, Uint8Array>();
  const perExpert = {} as Record<Proj, Uint8Array[]>;
  const perExpertScales = {} as Record<Proj, Uint8Array[]>;
  const tensors: HfManifestTensor[] = [];

  PROJS.forEach((proj, pi) => {
    const name = opts.names[proj];
    const experts = Array.from({ length: E }, (_, e) => patternBytes(PER_EXPERT_BYTES, opts.seedBase + pi * 10 + e));
    const packed = concatBytes(experts);
    const scales = patternBytes(E * PER_EXPERT_SCALES, opts.seedBase + 100 + pi * 10);
    blobs.set(name, packed);
    blobs.set(`${name}_scale`, scales);
    perExpert[proj] = experts;
    perExpertScales[proj] = Array.from({ length: E }, (_, e) =>
      scales.slice(e * PER_EXPERT_SCALES, (e + 1) * PER_EXPERT_SCALES),
    );
    const shard = pi === 0 ? 'model-00001-of-00002.safetensors' : 'model-00002-of-00002.safetensors';
    tensors.push({ name, dtype: 'U8', shape: [E, ROWS, COLS_PACKED], byteLength: packed.byteLength, shard });
    tensors.push({
      name: `${name}_scale`,
      dtype: 'F8_E4M3',
      shape: [E, ROWS, COLS_PACKED / 8],
      byteLength: scales.byteLength,
      shard,
    });
  });

  blobs.set(opts.routerName, opts.routerBytes);
  tensors.push({
    name: opts.routerName,
    dtype: 'BF16',
    shape: opts.routerShape,
    byteLength: opts.routerBytes.byteLength,
    shard: 'model-00001-of-00002.safetensors',
  });

  const manifest = makeManifest({
    repo: opts.repo,
    modelType: opts.modelType,
    layoutKind: 'packed_3d',
    tensors,
    layerIndex: opts.layerIndex,
    routerTensorName: opts.routerName,
  });
  const model = buildUnifiedModelFromHfManifest(manifest, fetcherFromBlobs(blobs));
  return { model, layerIndex: opts.layerIndex, perExpert, perExpertScales, routerBytes: opts.routerBytes };
}

/** Regular [E,H] BF16 router where expert e's row is [e*10+0 .. e*10+H-1] (exact in BF16). */
function regularRouterBytes(): Uint8Array {
  const vals: number[] = [];
  for (let e = 0; e < E; e++) for (let h = 0; h < HIDDEN; h++) vals.push(e * 10 + h);
  return encodeBf16Array(vals);
}

/**
 * Shared sequence (§2 + §3 of the task): architecture detection, per-projection
 * source slices bit-exact (incl. U8 scaleBytes), then one-expert .moex
 * extraction whose parsed payloads are bit-exact vs the source slices and
 * whose fingerprints pin byteLength to the actual payload length.
 */
async function assertBitExactExtraction(opts: {
  fixture: PackedFixture;
  expertIndex: number;
  expectedRouterRow: Uint8Array | null;
  label: string;
}): Promise<{ parsed: ParsedMoEXArchive; extractedBytes: Uint8Array }> {
  const { fixture, expertIndex: e, expectedRouterRow, label } = opts;
  const { model, layerIndex } = fixture;

  const arch = extractMoEArchitecture(model);
  assert.ok(arch, `${label}: extractMoEArchitecture must detect experts`);
  assert.equal(arch.expertsPerLayer, E, `${label}: expertsPerLayer`);
  assert.equal(arch.expertsUsed, 2, `${label}: expertsUsed`);
  assert.equal(arch.layerCount, 1, `${label}: layerCount`);
  assert.equal(arch.metricsSource, 'hf_real', `${label}: metricsSource must be hf_real (manifest moeMetrics)`);
  const layer = arch.layers.find((l) => l.layerIndex === layerIndex);
  assert.ok(layer, `${label}: layer ${layerIndex} present`);
  assert.equal(layer.isMeasured, true, `${label}: layer must be measured from manifest metrics`);
  assert.equal(layer.expertCount, E);

  // §2: source slices (incl. a second expert as an offset sanity check) + scales.
  for (const proj of PROJS) {
    for (const checkE of [e, (e + 1) % E]) {
      const slice = await readExpertProjectionBytes(layer, proj, checkE);
      assert.ok(slice, `${label}: ${proj} expert ${checkE} slice readable`);
      assert.equal(slice.rawBytes.byteLength, PER_EXPERT_BYTES, `${label}: ${proj} E${checkE} byteLength`);
      assert.deepEqual(slice.rawBytes, fixture.perExpert[proj][checkE], `${label}: ${proj} E${checkE} bytes bit-exact`);
      assert.ok(slice.scaleBytes, `${label}: ${proj} E${checkE} must carry F8_E4M3 scaleBytes via readScaleSlice`);
      assert.deepEqual(
        slice.scaleBytes,
        fixture.perExpertScales[proj][checkE],
        `${label}: ${proj} E${checkE} scale slice must be that expert's sidecar segment`,
      );
    }
  }

  // §3: one-expert .moex extraction + parse round-trip.
  const extracted = await extractExpertsToMoex({
    model,
    moeArch: arch,
    options: { layerIndex, expertIndices: [e], includeRouterRow: true },
  });
  const direct = validateMoexManifestAgainstExpxSchema(extracted.manifest);
  assert.equal(direct.valid, true, `${label}: manifest validator must pass: ${direct.errors.join('; ')}`);

  const parsed = await parseMoex(extracted.bytes, extracted.fileName);
  assert.equal(parsed.verification.valid, true, `${label}: parseMoex verification valid: ${parsed.verification.checks.map((c) => c.detail).join('; ')}`);
  assert.equal(parsed.verification.bitExactVerified, true, `${label}: bitExactVerified`);
  assert.equal(parsed.verification.schemaValid, true, `${label}: schemaValid: ${parsed.verification.schemaErrors.join('; ')}`);
  assert.deepEqual(parsed.verification.corruptedTensors, [], `${label}: no corrupted tensors`);
  assert.equal(parsed.manifest.experts.length, 1, `${label}: exactly one extracted expert`);
  assert.equal(parsed.manifest.experts[0].expertIndex, e);
  assert.equal(parsed.manifest.experts[0].layerIndex, layerIndex);

  const expectedByRole: Record<string, Uint8Array> = {
    ffn_gate: fixture.perExpert.gate[e],
    ffn_up: fixture.perExpert.up[e],
    ffn_down: fixture.perExpert.down[e],
  };
  if (expectedRouterRow) expectedByRole.router_row = expectedRouterRow;

  const entries = parsed.manifest.experts[0].tensors;
  for (const role of ['ffn_gate', 'ffn_up', 'ffn_down', ...(expectedRouterRow ? ['router_row'] : [])]) {
    assert.ok(entries.some((t) => t.role === role), `${label}: .moex must contain ${role}`);
  }
  for (const entry of entries) {
    const payload = parsed.getTensorBytes(entry);
    assert.ok(entry.fingerprint && entry.layoutFingerprint, `${label}: ${entry.id} must carry fingerprint+layoutFingerprint`);
    // Regression (Phase 2 live bug): live U8 tensors must not leak ggmlTypeId -1 into .moex.
    assert.ok(
      entry.ggmlTypeId !== undefined && Number.isInteger(entry.ggmlTypeId) && entry.ggmlTypeId >= 0,
      `${label}: ${entry.id} ggmlTypeId must be a valid >= 0 id (got ${entry.ggmlTypeId})`,
    );
    // THE Phase-1 risk assertion: fingerprint byteLength == actual payload length (U8 packed included).
    assert.equal(entry.layoutFingerprint.byteLength, entry.byteLength, `${label}: ${entry.id} lf.byteLength == entry.byteLength`);
    assert.equal(payload.byteLength, entry.byteLength, `${label}: ${entry.id} payload length == entry.byteLength`);
    assert.equal(entry.layoutFingerprint.tensorName, entry.sourceTensorName, `${label}: ${entry.id} lf.tensorName`);
    assert.equal(entry.layoutFingerprint.archRole, entry.role, `${label}: ${entry.id} lf.archRole`);
    assert.deepEqual(entry.layoutFingerprint.logicalShape, entry.logicalShape, `${label}: ${entry.id} lf.logicalShape`);
    assert.equal(layoutDigest(entry.layoutFingerprint), entry.fingerprint, `${label}: ${entry.id} fingerprint == layoutDigest(lf)`);
    assert.equal(sha256BytesHex(payload), entry.sha256, `${label}: ${entry.id} sha256 matches payload`);
    const expected = expectedByRole[entry.role];
    assert.ok(expected, `${label}: unexpected role ${entry.role}`);
    assert.deepEqual(payload, expected, `${label}: ${entry.id} payload BIT-EXACT vs source slice`);
  }
  return { parsed, extractedBytes: extracted.bytes };
}

test('live packed-3D U8 NVFP4 (Qwen4 + DeepSeek-V4.1 styles): manifest -> arch -> slices+scales -> bit-exact .moex', async () => {
  const configs = [
    {
      label: 'Qwen4 packed-3D',
      repo: 'RadixArk/Qwen4-35B-A3B-NVFP4',
      demoId: 'qwen4_nvfp4',
      modelType: 'qwen3_moe',
      names: {
        gate: 'model.layers.0.mlp.experts.gate_proj.weight',
        up: 'model.layers.0.mlp.experts.up_proj.weight',
        down: 'model.layers.0.mlp.experts.down_proj.weight',
      },
      routerName: 'model.layers.0.mlp.gate.weight',
      seedBase: 10,
    },
    {
      label: 'DeepSeek-V4.1 packed-3D',
      repo: 'nvidia/DeepSeek-V4.1-Flash-NVFP4',
      demoId: 'deepseek_v4_1_flash_nvfp4',
      modelType: 'deepseek_v3',
      names: {
        gate: 'model.layers.0.mlp.experts.gate_proj.weight',
        up: 'model.layers.0.mlp.experts.up_proj.weight',
        down: 'model.layers.0.mlp.experts.down_proj.weight',
      },
      routerName: 'model.layers.0.mlp.gate.weight',
      seedBase: 40,
    },
  ] as const;

  for (const cfg of configs) {
    const preset = HF_LIVE_PRESETS.find((p) => p.repoId === cfg.repo);
    assert.ok(preset, `${cfg.label}: preset registered in HF_LIVE_PRESETS`);
    assert.equal(preset.demoId, cfg.demoId);

    const routerBytes = regularRouterBytes();
    const fixture = buildPacked3DFixture({
      repo: cfg.repo,
      modelType: cfg.modelType,
      layerIndex: 0,
      names: cfg.names,
      routerName: cfg.routerName,
      routerShape: [E, HIDDEN],
      routerBytes,
      seedBase: cfg.seedBase,
    });

    // Manifest -> UnifiedModel shape sanity (packed-bytes convention).
    const gateTensor = fixture.model.tensors.find((t) => t.name === cfg.names.gate);
    assert.ok(gateTensor, `${cfg.label}: packed gate tensor present`);
    assert.equal(gateTensor.dtype, 'U8');
    assert.equal(gateTensor.ggmlTypeId, GGMLType.NVFP4, 'packed U8 NVFP4 weight must carry NVFP4 ggml id, not -1/undefined');
    assert.deepEqual(gateTensor.logicalShape, [E, ROWS, COLS_PACKED]);
    assert.equal(gateTensor.elementCount, E * PER_EXPERT_BYTES, 'elementCount counts packed bytes');
    assert.equal(gateTensor.byteLength, E * PER_EXPERT_BYTES);

    const e = 2;
    await assertBitExactExtraction({
      fixture,
      expertIndex: e,
      expectedRouterRow: routerBytes.slice(e * HIDDEN * 2, (e + 1) * HIDDEN * 2),
      label: cfg.label,
    });
  }
});

test('live split-expert GROUPED U8 (Kimi-K3.1 style): virtual packed tensor streams real per-expert keys, >4 span, bit-exact .moex', async () => {
  const repo = 'nvidia/Kimi-K3.1-Pro-NVFP4';
  const preset = HF_LIVE_PRESETS.find((p) => p.repoId === repo);
  assert.ok(preset && preset.demoId === 'kimi_k3_1_pro_nvfp4', 'Kimi preset registered');

  const prefix = 'model.layers.0.mlp.experts.';
  const projName: Record<Proj, string> = { gate: 'gate_proj', up: 'up_proj', down: 'down_proj' };
  const blobs = new Map<string, Uint8Array>();
  const perExpert = {} as Record<Proj, Uint8Array[]>;
  const perExpertScales = {} as Record<Proj, Uint8Array[]>;
  const tensors: HfManifestTensor[] = [];

  PROJS.forEach((proj, pi) => {
    const experts = Array.from({ length: E }, (_, e) => patternBytes(PER_EXPERT_BYTES, 70 + pi * 10 + e));
    const scaleBlobs = Array.from({ length: E }, (_, e) =>
      patternBytes(PER_EXPERT_SCALES, 170 + pi * 10 + e),
    );
    experts.forEach((b, e) => blobs.set(`${prefix}${e}.${projName[proj]}.weight`, b));
    scaleBlobs.forEach((b, e) => blobs.set(`${prefix}${e}.${projName[proj]}.weight_scale`, b));
    perExpert[proj] = experts;
    perExpertScales[proj] = scaleBlobs;
    // Server-grouped canonical tensor (hfProxyCore split grouping): NO blob under this name.
    tensors.push({
      name: `${prefix}${projName[proj]}.weight`,
      dtype: 'U8',
      shape: [E, ROWS, COLS_PACKED],
      byteLength: E * PER_EXPERT_BYTES,
      shard: pi === 0 ? 'model-00001-of-00002.safetensors' : 'model-00002-of-00002.safetensors',
      splitExpertGroup: {
        layerIndex: 0,
        proj,
        expertCount: E,
        perExpertByteLength: PER_EXPERT_BYTES,
        templatePrefix: prefix,
        templateProjName: projName[proj],
      },
    });
  });

  const routerBytes = regularRouterBytes();
  const routerName = 'model.layers.0.mlp.gate.weight';
  blobs.set(routerName, routerBytes);
  tensors.push({
    name: routerName,
    dtype: 'BF16',
    shape: [E, HIDDEN],
    byteLength: routerBytes.byteLength,
    shard: 'model-00001-of-00002.safetensors',
  });

  const manifest = makeManifest({
    repo,
    modelType: 'kimi_k3',
    layoutKind: 'split_experts',
    tensors,
    layerIndex: 0,
    routerTensorName: routerName,
  });
  const model = buildUnifiedModelFromHfManifest(manifest, fetcherFromBlobs(blobs));
  const fixture: PackedFixture = { model, layerIndex: 0, perExpert, perExpertScales, routerBytes };

  // UB-008 spanning read: one readSlice across ALL 6 experts (and a mid-expert window)
  // must stitch the real per-expert HF keys with no zero-fill.
  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'grouped split: arch detected');
  const gateTensor = arch.layers[0].gateTensor;
  assert.ok(gateTensor?.source, 'grouped split: gate tensor has streaming source');
  assert.deepEqual(
    await gateTensor.source.readSlice(0, E * PER_EXPERT_BYTES),
    concatBytes(perExpert.gate),
    'grouped split: full 6-expert span stitches per-expert keys bit-exactly',
  );
  const windowStart = PER_EXPERT_BYTES - 8;
  assert.deepEqual(
    await gateTensor.source.readSlice(windowStart, windowStart + 200),
    concatBytes(perExpert.gate).slice(windowStart, windowStart + 200),
    'grouped split: mid-expert window across experts 0..2 bit-exact',
  );

  const e = 3;
  await assertBitExactExtraction({
    fixture,
    expertIndex: e,
    expectedRouterRow: routerBytes.slice(e * HIDDEN * 2, (e + 1) * HIDDEN * 2),
    label: 'Kimi grouped split',
  });
});

test('live split-expert DIRECT U8 (GLM-5.3 style): per-expert SafeTensors keys + per-expert sidecars -> bit-exact .moex', async () => {
  const repo = 'nvidia/GLM-5.3-NVFP4';
  const preset = HF_LIVE_PRESETS.find((p) => p.repoId === repo);
  assert.ok(preset && preset.demoId === 'glm_5_3_nvfp4', 'GLM preset registered');

  const prefix = 'model.layers.0.mlp.experts.';
  const projName: Record<Proj, string> = { gate: 'gate_proj', up: 'up_proj', down: 'down_proj' };
  const blobs = new Map<string, Uint8Array>();
  const perExpert = {} as Record<Proj, Uint8Array[]>;
  const perExpertScales = {} as Record<Proj, Uint8Array[]>;
  const tensors: HfManifestTensor[] = [];

  PROJS.forEach((proj, pi) => {
    perExpert[proj] = [];
    perExpertScales[proj] = [];
    for (let e = 0; e < E; e++) {
      const name = `${prefix}${e}.${projName[proj]}.weight`;
      const bytes = patternBytes(PER_EXPERT_BYTES, 90 + pi * 10 + e);
      const scales = patternBytes(PER_EXPERT_SCALES, 190 + pi * 10 + e);
      blobs.set(name, bytes);
      blobs.set(`${name}_scale`, scales);
      perExpert[proj].push(bytes);
      perExpertScales[proj].push(scales);
      tensors.push({
        name,
        dtype: 'U8',
        shape: [ROWS, COLS_PACKED],
        byteLength: bytes.byteLength,
        shard: e < 3 ? 'model-00001-of-00002.safetensors' : 'model-00002-of-00002.safetensors',
      });
      tensors.push({name:`${name}_scale`,dtype:'F8_E4M3',shape:[ROWS,COLS_PACKED/8],byteLength:scales.byteLength,shard:e<3?'model-00001-of-00002.safetensors':'model-00002-of-00002.safetensors'});
    }
  });

  const routerBytes = regularRouterBytes();
  const routerName = 'model.layers.0.mlp.gate.weight';
  blobs.set(routerName, routerBytes);
  tensors.push({
    name: routerName,
    dtype: 'BF16',
    shape: [E, HIDDEN],
    byteLength: routerBytes.byteLength,
    shard: 'model-00001-of-00002.safetensors',
  });

  const manifest = makeManifest({
    repo,
    modelType: 'glm4_moe',
    layoutKind: 'split_experts',
    tensors,
    layerIndex: 0,
    routerTensorName: routerName,
  });
  const model = buildUnifiedModelFromHfManifest(manifest, fetcherFromBlobs(blobs));
  const fixture: PackedFixture = { model, layerIndex: 0, perExpert, perExpertScales, routerBytes };

  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'direct split: arch detected');
  assert.equal(arch.layers[0].perExpertGateTensors?.size, E, 'direct split: 6 per-expert gate tensors');
  assert.equal(arch.layers[0].perExpertDownTensors?.size, E, 'direct split: 6 per-expert down tensors');
  assert.equal(arch.layers[0].gateTensor, undefined, 'direct split: no packed gate tensor');

  const e = 4; // lives in shard 2
  await assertBitExactExtraction({
    fixture,
    expertIndex: e,
    expectedRouterRow: routerBytes.slice(e * HIDDEN * 2, (e + 1) * HIDDEN * 2),
    label: 'GLM direct split',
  });
});

test('live ERGO transposed [H,E] router: gathered column row, bit-exact .moex, injection bitExactPossible into matching target', async () => {
  const repo = 'Tesseract3D/ERGO-NVFP4';
  const preset = HF_LIVE_PRESETS.find((p) => p.repoId === repo);
  assert.ok(preset && preset.demoId === 'ergo_1_nvfp4', 'ERGO preset registered');

  // Transposed BF16 [H=8, E=6] gate_kernel: value(h,e) = h*10+e (exact in BF16).
  const routerVals: number[] = [];
  for (let h = 0; h < HIDDEN; h++) for (let e = 0; e < E; e++) routerVals.push(h * 10 + e);
  const routerBytes = encodeBf16Array(routerVals);
  const columnBytes = (e: number) => encodeBf16Array(Array.from({ length: HIDDEN }, (_, h) => h * 10 + e));

  const buildErgo = () =>
    buildPacked3DFixture({
      repo,
      modelType: 'ergo',
      layerIndex: 1,
      names: {
        gate: 'layers.1.feed_forward.gate_proj.weight',
        up: 'layers.1.feed_forward.up_proj.weight',
        down: 'layers.1.feed_forward.down_proj.weight',
      },
      routerName: 'layers.1.feed_forward.gate_kernel',
      routerShape: [HIDDEN, E],
      routerBytes,
      seedBase: 130,
    });

  const fixture = buildErgo();
  const e = 3;

  // §4a: readExpertProjectionBytes('router') gathers the COLUMN, not contiguous bytes (UB-012).
  const arch = extractMoEArchitecture(fixture.model);
  assert.ok(arch, 'ERGO: arch detected');
  assert.equal(arch.layers[0].layerIndex, 1);
  assert.ok(arch.layers[0].routerTensor, 'ERGO: transposed router tensor detected');
  const routerSlice = await readExpertProjectionBytes(arch.layers[0], 'router', e);
  assert.ok(routerSlice, 'ERGO: router slice readable');
  assert.equal(routerSlice.rawBytes.byteLength, HIDDEN * 2);
  assert.deepEqual(routerSlice.rawBytes, columnBytes(e), 'ERGO: router slice == gathered column e (bit-exact)');
  assert.notDeepEqual(
    routerSlice.rawBytes,
    routerBytes.slice(e * HIDDEN * 2, (e + 1) * HIDDEN * 2),
    'ERGO: gathered column must NOT equal a contiguous row-chunk',
  );

  // §4b: extracted router_row payload == gathered column; full .moex bit-exact.
  const { parsed } = await assertBitExactExtraction({
    fixture,
    expertIndex: e,
    expectedRouterRow: columnBytes(e),
    label: 'ERGO transposed',
  });
  const routerEntry = parsed.manifest.experts[0].tensors.find((t) => t.role === 'router_row');
  assert.ok(routerEntry, 'ERGO: router_row entry present');
  assert.deepEqual(parsed.getTensorBytes(routerEntry), columnBytes(e), 'ERGO: router_row payload == gathered column');

  // §4c: injection into a matching target (fresh, identically-shaped ERGO instance).
  const targetFixture = buildErgo();
  const targetArch = extractMoEArchitecture(targetFixture.model);
  assert.ok(targetArch, 'ERGO target: arch detected');
  const compat = checkMoexInjectionCompatibility(parsed, parsed.manifest.experts[0], targetArch, 1);
  assert.equal(compat.bitExactPossible, true, `ERGO injection must be bit-exact possible: ${compat.reason}`);
  assert.equal(compat.mode, 'lossless_direct_splice');
  assert.equal(compat.matchedTensorCount, 3);

  // Gate sanity: no target MoE -> incompatible (never silently bit-exact).
  const noTarget = checkMoexInjectionCompatibility(parsed, parsed.manifest.experts[0], null, 1);
  assert.equal(noTarget.bitExactPossible, false);
  assert.equal(noTarget.mode, 'incompatible');
});

test('U8 packed fingerprint byteLength: derivation matches packed-byte shapes; explicit pin (moex path) always wins', () => {
  // Packed-byte convention: shape cols are packed bytes, so product(shape) IS the byte length.
  for (const [shape, actual] of [
    [[4, 16], 64],
    [[2, 16], 32],
    [[6, 4, 16], 384],
  ] as const) {
    const derived = computeLogicalFingerprint({
      name: 'model.layers.0.mlp.experts.gate_proj.weight',
      dtype: 'U8',
      logicalShape: [...shape],
      role: 'ffn_gate',
    });
    assert.equal(derived.byteLength, actual, `U8 derived byteLength for shape ${shape.join('x')}`);
  }

  // Physical fingerprint pins byteLength to the raw payload and verifies content.
  const raw = patternBytes(64, 7);
  const physical = computePhysicalFingerprint(
    { name: 'x.weight', dtype: 'U8', logicalShape: [4, 16], role: 'ffn_gate' },
    raw,
  );
  assert.equal(physical.byteLength, 64);
  assert.equal(verifyPhysicalFingerprint(physical, raw).ok, true);
  const flipped = new Uint8Array(raw);
  flipped[9] ^= 0x01;
  assert.equal(verifyPhysicalFingerprint(physical, flipped).ok, false);
  assert.equal(
    layoutDigest(physical),
    layoutDigest(computeLogicalFingerprint({ name: 'x.weight', dtype: 'U8', logicalShape: [4, 16], role: 'ffn_gate' })),
    'derived logical fingerprint must reproduce the physical layout digest under the packed-bytes convention',
  );

  // Pin path (exactly what moexCodec pushRawTensor does): if a caller describes the
  // TRUE FP4 weight shape ([4,32] weights = 64 packed bytes), the explicit byteLength
  // must win over derivation ([4,32] alone would derive 128). This is why .moex
  // entries carry byteLength in the fingerprint input.
  const pinned = computeLogicalFingerprint({
    name: 'x.weight',
    dtype: 'U8',
    logicalShape: [4, 32],
    role: 'ffn_gate',
    byteLength: 64,
  });
  assert.equal(pinned.byteLength, 64, 'explicit byteLength pin must win over naive derivation');
});
