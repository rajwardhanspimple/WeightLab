import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { parseByotTelemetry } from '../../../src/engines/experts/byotTelemetry';
import {
  CompiledExpertStrategyPlan,
  ResolvedStrategyOperation,
} from '../../../src/engines/experts/expertStrategy';
import {
  computeExpertBinaryDiff,
  executeCompiledStrategyOperations,
  ExecuteMoeStrategyProgress,
  extractMoEArchitecture,
  makeExpertIdKey,
  makeExpertSliceKey,
  selectKthSmallest,
  transplantCrossArchExpert,
} from '../../../src/engines/moe/moeEngine';
import { extractExpertsToMoex, parseMoex } from '../../../src/core/formats/moexCodec';
import { ByteSliceSource, TensorRecord, UnifiedModel } from '../../../src/core/types';
import { sha256Bytes, sha256Hex } from '../../../src/core/weightMath';

function nodeSha256Hex(bytes: Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex');
}

function makeCountingSource(backing: Uint8Array, delayMs = 0) {
  let totalCalls = 0;
  const perRangeCalls: { start: number; end: number }[] = [];
  let inFlight = 0;
  let maxInFlight = 0;

  const source: ByteSliceSource = {
    name: 'synthetic-counting-source',
    size: backing.byteLength,
    readSlice: async (start: number, end: number) => {
      totalCalls++;
      perRangeCalls.push({ start, end });
      inFlight++;
      if (inFlight > maxInFlight) maxInFlight = inFlight;
      try {
        if (delayMs > 0) {
          await new Promise((r) => setTimeout(r, delayMs));
        }
        const s = Math.max(0, start);
        const e = Math.min(backing.byteLength, end);
        return backing.slice(s, e);
      } finally {
        inFlight--;
      }
    },
  };

  return {
    source,
    getStats: () => ({ totalCalls, maxInFlight, perRangeCalls: [...perRangeCalls] }),
    reset: () => {
      totalCalls = 0;
      maxInFlight = 0;
      perRangeCalls.length = 0;
    },
  };
}

function buildSyntheticMoEModel(opts: {
  id: string;
  fileName: string;
  layers: number;
  experts: number;
  ffnDim: number;
  hiddenDim: number;
  transposedRouter?: boolean;
  includeShared?: boolean;
  delayMs?: number;
  seedOffset?: number;
}) {
  const {
    layers,
    experts,
    ffnDim,
    hiddenDim,
    transposedRouter = false,
    includeShared = false,
    delayMs = 0,
    seedOffset = 0,
  } = opts;

  const gateElems = experts * ffnDim * hiddenDim;
  const upElems = experts * ffnDim * hiddenDim;
  const downElems = experts * hiddenDim * ffnDim;
  const routerElems = experts * hiddenDim;
  const sharedElems = includeShared ? ffnDim * hiddenDim : 0;

  const perLayerBytes = (gateElems + upElems + downElems + routerElems + sharedElems * 3) * 4;
  const totalBytes = layers * perLayerBytes;
  const backing = new Uint8Array(totalBytes);
  const f32 = new Float32Array(backing.buffer);
  for (let i = 0; i < f32.length; i++) {
    const x = Math.sin((i + 1 + seedOffset) * 12.9898) * 43758.5453;
    f32[i] = ((x - Math.floor(x)) * 2 - 1) * 0.2;
  }

  const counted = makeCountingSource(backing, delayMs);
  const tensors: TensorRecord[] = [];
  let offset = 0;

  const pushTensor = (
    name: string,
    layerIndex: number,
    shape: number[],
    role: TensorRecord['role'],
  ): TensorRecord => {
    const elems = shape.reduce((a, b) => a * b, 1);
    const byteLength = elems * 4;
    const rec: TensorRecord = {
      name,
      dtype: 'F32',
      ggmlTypeId: 0,
      logicalShape: shape,
      physicalShape: [...shape].reverse(),
      elementCount: elems,
      relativeOffset: offset,
      byteOffset: offset,
      byteLength,
      layerIndex,
      role,
      group: `blk.${layerIndex}`,
      isRawOnly: false,
      source: counted.source,
    };
    offset += byteLength;
    tensors.push(rec);
    return rec;
  };

  const routerRanges: { start: number; end: number }[] = [];
  const sharedRanges: { start: number; end: number }[] = [];

  for (let l = 0; l < layers; l++) {
    pushTensor(`blk.${l}.ffn_gate_exps.weight`, l, [experts, ffnDim, hiddenDim], 'ffn_gate');
    pushTensor(`blk.${l}.ffn_up_exps.weight`, l, [experts, ffnDim, hiddenDim], 'ffn_up');
    pushTensor(`blk.${l}.ffn_down_exps.weight`, l, [experts, hiddenDim, ffnDim], 'ffn_down');
    const rRec = pushTensor(
      `blk.${l}.ffn_gate_inp.weight`,
      l,
      transposedRouter ? [hiddenDim, experts] : [experts, hiddenDim],
      'ffn_router',
    );
    routerRanges.push({ start: rRec.byteOffset, end: rRec.byteOffset + rRec.byteLength });
    if (includeShared) {
      const sg = pushTensor(`blk.${l}.ffn_gate_shexp.weight`, l, [ffnDim, hiddenDim], 'ffn_gate');
      const su = pushTensor(`blk.${l}.ffn_up_shexp.weight`, l, [ffnDim, hiddenDim], 'ffn_up');
      const sd = pushTensor(`blk.${l}.ffn_down_shexp.weight`, l, [hiddenDim, ffnDim], 'ffn_down');
      sharedRanges.push(
        { start: sg.byteOffset, end: sg.byteOffset + sg.byteLength },
        { start: su.byteOffset, end: su.byteOffset + su.byteLength },
        { start: sd.byteOffset, end: sd.byteOffset + sd.byteLength },
      );
    }
  }

  const model: UnifiedModel = {
    id: opts.id,
    fileName: opts.fileName,
    format: 'gguf',
    formatVersion: '3',
    byteSize: totalBytes,
    arch: 'qwen2moe',
    alignment: 32,
    endianness: 'le',
    warnings: [],
    layoutFlags: [],
    totalParams: f32.length,
    metadata: [
      { key: 'qwen2moe.expert_count', value: experts, valueType: 'uint32' },
      { key: 'qwen2moe.expert_used_count', value: 2, valueType: 'uint32' },
      { key: 'qwen2moe.block_count', value: layers, valueType: 'uint32' },
      { key: 'qwen2moe.embedding_length', value: hiddenDim, valueType: 'uint32' },
      { key: 'qwen2moe.expert_feed_forward_length', value: ffnDim, valueType: 'uint32' },
    ],
    tensors,
    byteMapSegments: [],
    graph: { nodes: [], edges: [] },
    isReadOnly: false,
  };

  return { model, counted, routerRanges, sharedRanges };
}

function buildAuthenticSamples(tokenCount: number, dim: number, phase: number): number[][] {
  const rows: number[][] = [];
  for (let t = 0; t < tokenCount; t++) {
    const row: number[] = new Array(dim);
    for (let d = 0; d < dim; d++) {
      row[d] =
        Math.sin((t + 1) * 1.13 + (d + 1) * 0.71 + phase) * 0.7 +
        Math.cos((t + 1) * 0.57 - (d + 1) * 1.29 + phase * 1.7) * 0.4;
    }
    rows.push(row);
  }
  return rows;
}

test('sha256Bytes hashes full ArrayBuffer views, non-zero-offset subarrays, and SharedArrayBuffer views identically to Node crypto', async () => {
  const full = new Uint8Array(257);
  for (let i = 0; i < full.length; i++) full[i] = (i * 31 + 7) & 0xff;

  const fullHex = await sha256Hex(full);
  assert.equal(fullHex, nodeSha256Hex(full));

  // Non-zero-offset subarray must hash ONLY the subarray slice, not the backing ArrayBuffer
  const sub = full.subarray(19, 173);
  const subHex = await sha256Hex(sub);
  assert.equal(subHex, nodeSha256Hex(sub));
  assert.notEqual(subHex, fullHex);

  // SharedArrayBuffer-backed view must copy cleanly and match Node crypto
  const sab = new SharedArrayBuffer(128);
  const sabView = new Uint8Array(sab);
  for (let i = 0; i < sabView.length; i++) sabView[i] = (i * 13 + 3) & 0xff;
  const sabSub = sabView.subarray(11, 95);
  const sabDigest = await sha256Bytes(sabSub);
  const sabHex = Array.from(sabDigest)
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
  assert.equal(sabHex, nodeSha256Hex(new Uint8Array(sabSub)));
});

test('selectKthSmallest matches Float64Array.sort()[k] across random, sorted, duplicate-heavy, and NaN inputs', () => {
  const cases: Float64Array[] = [
    new Float64Array([5, 1, 9, 3, 7, 2, 8, 4, 6, 0]),
    new Float64Array(200).map((_, i) => i),
    new Float64Array(200).map((_, i) => 200 - i),
    new Float64Array(256).fill(42.5),
    new Float64Array(300).map((_, i) => (i % 5) * 0.25),
    new Float64Array([3, NaN, 1, 2, NaN, 0, -5]),
    new Float64Array(1024).map((_, i) => Math.abs(Math.sin(i * 12.9898) * 43758.5453) % 1),
  ];

  for (const base of cases) {
    const sorted = Float64Array.from(base).sort();
    const probeIndices = [0, 1, Math.floor(base.length / 4), Math.floor(base.length / 2), base.length - 2, base.length - 1]
      .filter((k) => k >= 0 && k < base.length);
    for (const k of probeIndices) {
      const work = Float64Array.from(base);
      const got = selectKthSmallest(work, k);
      const expected = sorted[k];
      if (Number.isNaN(expected)) {
        assert.ok(Number.isNaN(got), `Expected NaN at k=${k}`);
      } else {
        assert.equal(got, expected, `Mismatch at k=${k}: got ${got}, expected ${expected}`);
      }
    }
  }
});

test('transplantCrossArchExpert issues at most 1 router readSlice call with routerCalibration on both [E,H] and [H,E] layouts and honors expertSliceOverlays', async () => {
  for (const transposedRouter of [false, true]) {
    const E = 32;
    const H = 16;
    const target = buildSyntheticMoEModel({
      id: `target_${transposedRouter ? 'HE' : 'EH'}`,
      fileName: `target_${transposedRouter ? 'HE' : 'EH'}.gguf`,
      layers: 1,
      experts: E,
      ffnDim: 20,
      hiddenDim: H,
      transposedRouter,
      seedOffset: 11,
    });
    const donor = buildSyntheticMoEModel({
      id: 'donor_cal',
      fileName: 'donor_cal.gguf',
      layers: 1,
      experts: 8,
      ffnDim: 20,
      hiddenDim: 12,
      seedOffset: 77,
    });

    const targetLayer = extractMoEArchitecture(target.model)!.layers[0]!;
    const routerRange = target.routerRanges[0]!;

    const byotTarget = parseByotTelemetry({
      version: 1,
      kind: 'weightlab-byot',
      source: 'test/router-cal-target',
      pairedActivations: {
        tensorName: 'blk.0.ffn_gate_inp.weight',
        samples: buildAuthenticSamples(24, H, 0.25),
      },
    });
    const byotDonor = parseByotTelemetry({
      version: 1,
      kind: 'weightlab-byot',
      source: 'test/router-cal-donor',
      pairedActivations: {
        tensorName: 'blk.0.ffn_gate_inp.weight',
        samples: buildAuthenticSamples(24, 12, 0.65),
      },
    });

    // Inject a sparse overlay on another expert's router row to ensure in-memory overlays are honored
    const overlays = new Map<string, Uint8Array>();
    const customRow = new Uint8Array(H * 4);
    new Float32Array(customRow.buffer).fill(0.1234);
    overlays.set(makeExpertSliceKey(targetLayer.routerTensor!.name, 5), customRow);

    target.counted.reset();
    const res = await transplantCrossArchExpert({
      donorModel: donor.model,
      donorLayerIndex: 0,
      donorSlotIndex: 1,
      targetLayer,
      targetExpertIndex: 3,
      alignmentMethod: 'coupled_svd_procrustes',
      blendAlpha: 0.7,
      expertSliceOverlays: overlays,
      routerCalibration: {
        targetActivations: byotTarget.pairedActivations!,
        donorActivations: byotDonor.pairedActivations!,
        activationProvenance: byotTarget.source,
        ridgeLambda: 1e-2,
      },
    });

    assert.equal(res.routerCalibration.status, 'calibrated');
    assert.equal(res.routerCalibration.routerUpdated, true);
    assert.ok(res.nextProjectionBytes.router);

    const routerReads = target.counted
      .getStats()
      .perRangeCalls.filter((r) => r.start >= routerRange.start && r.end <= routerRange.end);
    assert.equal(
      routerReads.length,
      1,
      `Expected exactly 1 contiguous router read for ${transposedRouter ? '[H,E]' : '[E,H]'}, got ${routerReads.length}`,
    );
  }
});

test('computeExpertBinaryDiff with preRead buffers matches disk-read diff identically with 0 extra reads', async () => {
  const target = buildSyntheticMoEModel({
    id: 'diff_model',
    fileName: 'diff_model.gguf',
    layers: 1,
    experts: 8,
    ffnDim: 32,
    hiddenDim: 16,
    seedOffset: 3,
  });
  const donor = buildSyntheticMoEModel({
    id: 'diff_donor',
    fileName: 'diff_donor.gguf',
    layers: 1,
    experts: 4,
    ffnDim: 32,
    hiddenDim: 16,
    seedOffset: 19,
  });

  const layer0 = extractMoEArchitecture(target.model)!.layers[0]!;
  const res = await transplantCrossArchExpert({
    donorModel: donor.model,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer: layer0,
    targetExpertIndex: 2,
    alignmentMethod: 'ties_sign_consensus',
    blendAlpha: 0.6,
    tiesTrimPercent: 35,
  });

  const overlays = new Map<string, Uint8Array>([
    [makeExpertSliceKey(layer0.gateTensor!.name, 2), res.nextProjectionBytes.gate!],
    [makeExpertSliceKey(layer0.upTensor!.name, 2), res.nextProjectionBytes.up!],
    [makeExpertSliceKey(layer0.downTensor!.name, 2), res.nextProjectionBytes.down!],
  ]);

  const diskDiff = await computeExpertBinaryDiff(layer0, 2, 'cross_arch_mixed', overlays);

  target.counted.reset();
  const preReadDiff = await computeExpertBinaryDiff(layer0, 2, 'cross_arch_mixed', overlays, undefined, undefined, {
    base: res.targetBeforeBytes,
    current: res.nextProjectionBytes,
  });

  // Zero disk reads for gate/up/down/router when all 4 base bytes + 3 edited current bytes are supplied
  assert.equal(target.counted.getStats().totalCalls, 0, 'Expected 0 disk reads when preRead supplies all buffers');
  assert.equal(preReadDiff.changedBytes, diskDiff.changedBytes);
  assert.equal(preReadDiff.totalBytes, diskDiff.totalBytes);
  assert.equal(preReadDiff.byteDiffPct, diskDiff.byteDiffPct);
  assert.equal(preReadDiff.l2Delta, diskDiff.l2Delta);
  assert.equal(preReadDiff.baseSha256, diskDiff.baseSha256);
  assert.equal(preReadDiff.currentSha256, diskDiff.currentSha256);
  assert.deepEqual(preReadDiff.touchedProjections, diskDiff.touchedProjections);
  assert.equal(preReadDiff.measuredRms, diskDiff.measuredRms);
  assert.equal(preReadDiff.measuredRouterRms, diskDiff.measuredRouterRms);
});

test('executeCompiledStrategyOperations runs distinct slots concurrently, preserves same-slot order, emits progress, and honors AbortSignal', async () => {
  const target = buildSyntheticMoEModel({
    id: 'strat_target',
    fileName: 'strat_target.gguf',
    layers: 2,
    experts: 8,
    ffnDim: 24,
    hiddenDim: 16,
    delayMs: 5,
    seedOffset: 5,
  });
  const donor = buildSyntheticMoEModel({
    id: 'strat_donor',
    fileName: 'strat_donor.gguf',
    layers: 2,
    experts: 8,
    ffnDim: 24,
    hiddenDim: 16,
    delayMs: 5,
    seedOffset: 41,
  });
  const moeArch = extractMoEArchitecture(target.model)!;

  const makeOp = (targetLayerIndex: number, targetExpertIndex: number, donorSlotIndex: number, alpha: number): ResolvedStrategyOperation => ({
    ruleId: 'r1',
    ruleLabel: 'Rule 1',
    donorDemoId: 'custom_donor',
    donorLayerIndex: targetLayerIndex,
    donorSlotIndex,
    targetLayerIndex,
    targetExpertIndex,
    alignmentMethod: 'coupled_svd_procrustes',
    gateRatio: alpha,
    upRatio: alpha,
    downRatio: alpha,
    effectiveAlpha: alpha,
    rmsEnergyMatch: true,
    tiesTrimPercent: 30,
    estimatedBytes: 1024,
  });

  // 8 ops across 6 distinct slots, with slot (L0, E1) targeted TWICE sequentially
  const plan: CompiledExpertStrategyPlan = {
    strategyName: 'Parallel Test Plan',
    activeModelFileName: target.model.fileName,
    activeArch: target.model.arch,
    totalRules: 1,
    enabledRules: 1,
    operations: [
      makeOp(0, 0, 0, 0.5),
      makeOp(0, 1, 1, 0.4), // First write to (0, 1)
      makeOp(0, 2, 2, 0.5),
      makeOp(1, 0, 0, 0.5),
      makeOp(1, 1, 1, 0.5),
      makeOp(0, 1, 3, 0.6), // Second write to (0, 1) - must blend sequentially on top of first!
      makeOp(1, 2, 2, 0.5),
      makeOp(1, 3, 3, 0.5),
    ],
    uniqueLayersTouched: [0, 1],
    uniqueExpertsCount: 7,
    overwrittenConflicts: 1,
    estimatedPatchedBytes: 8192,
    warnings: [],
    avgGateRatio: 0.5,
    avgUpRatio: 0.5,
    avgDownRatio: 0.5,
  };

  let donorLoadCalls = 0;
  const getOrLoadDonorModel = async () => {
    donorLoadCalls++;
    return donor.model;
  };

  // Run sequentially (concurrency = 1) as golden reference
  const seqRes = await executeCompiledStrategyOperations({
    plan,
    moeArchitecture: moeArch,
    getOrLoadDonorModel,
    expertSliceOverlays: new Map(),
    modifiedExperts: new Map(),
    expertBinaryDiffs: new Map(),
    options: { concurrency: 1 },
  });

  // Run concurrently (concurrency = 4) and verify bounded concurrency, progress, and exact equivalence
  target.counted.reset();
  donor.counted.reset();
  donorLoadCalls = 0;
  const progressEvents: ExecuteMoeStrategyProgress[] = [];

  const parRes = await executeCompiledStrategyOperations({
    plan,
    moeArchitecture: moeArch,
    getOrLoadDonorModel,
    expertSliceOverlays: new Map(),
    modifiedExperts: new Map(),
    expertBinaryDiffs: new Map(),
    options: {
      concurrency: 4,
      onProgress: (p) => progressEvents.push(p),
    },
  });

  assert.equal(donorLoadCalls, 1, 'Donor model load should be deduplicated across concurrent workers');
  assert.ok(target.counted.getStats().maxInFlight > 1, 'Expected concurrent reads across distinct slots');
  assert.equal(progressEvents.length, plan.operations.length);
  assert.deepEqual(
    progressEvents.map((p) => p.completed),
    [1, 2, 3, 4, 5, 6, 7, 8],
  );
  assert.ok(progressEvents.every((p) => p.total === plan.operations.length));

  // Verify bit-exact equivalence for every slot including the twice-written (L0, E1) slot!
  assert.equal(parRes.newTransfers.length, seqRes.newTransfers.length);
  for (let i = 0; i < seqRes.newTransfers.length; i++) {
    assert.equal(parRes.newTransfers[i].sha256, seqRes.newTransfers[i].sha256);
    assert.equal(parRes.newTransfers[i].targetLayerIndex, seqRes.newTransfers[i].targetLayerIndex);
    assert.equal(parRes.newTransfers[i].targetExpertIndex, seqRes.newTransfers[i].targetExpertIndex);
  }
  const slot01Key = makeExpertIdKey(0, 1);
  assert.equal(parRes.nextDiffs.get(slot01Key)?.currentSha256, seqRes.nextDiffs.get(slot01Key)?.currentSha256);
  assert.equal(parRes.nextDiffs.get(slot01Key)?.baseSha256, seqRes.nextDiffs.get(slot01Key)?.baseSha256);

  // Verify AbortSignal cancellation (mid-flight)
  const controller = new AbortController();
  let abortedProgressCount = 0;
  await assert.rejects(
    async () => {
      await executeCompiledStrategyOperations({
        plan,
        moeArchitecture: moeArch,
        getOrLoadDonorModel,
        expertSliceOverlays: new Map(),
        modifiedExperts: new Map(),
        expertBinaryDiffs: new Map(),
        options: {
          concurrency: 2,
          signal: controller.signal,
          onProgress: () => {
            abortedProgressCount++;
            controller.abort();
          },
        },
      });
    },
    (err: unknown) => err instanceof Error && err.name === 'AbortError',
  );
  assert.ok(abortedProgressCount < plan.operations.length, 'AbortSignal should stop before all operations finish');
});

test('extractExpertsToMoex reads shared-expert and router tensors once per layer and parseMoex verifies valid and corrupted archives concurrently', async () => {
  for (const transposedRouter of [false, true]) {
    const modelWrap = buildSyntheticMoEModel({
      id: `moex_perf_${transposedRouter ? 'HE' : 'EH'}`,
      fileName: `moex_perf_${transposedRouter ? 'HE' : 'EH'}.gguf`,
      layers: 1,
      experts: 16,
      ffnDim: 32,
      hiddenDim: 24,
      transposedRouter,
      includeShared: true,
      seedOffset: 101,
    });
    const moeArch = extractMoEArchitecture(modelWrap.model)!;
    const indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

    modelWrap.counted.reset();
    const extracted = await extractExpertsToMoex({
      model: modelWrap.model,
      moeArch,
      options: {
        layerIndex: 0,
        expertIndices: indices,
        includeRouterRow: true,
        includeSharedSidecar: true,
      },
    });

    const stats = modelWrap.counted.getStats();
    const routerRange = modelWrap.routerRanges[0]!;
    const routerReads = stats.perRangeCalls.filter((r) => r.start >= routerRange.start && r.end <= routerRange.end);
    assert.equal(routerReads.length, 1, `Expected 1 router read for 12 experts (${transposedRouter ? '[H,E]' : '[E,H]'}), got ${routerReads.length}`);

    for (const sRange of modelWrap.sharedRanges) {
      const sReads = stats.perRangeCalls.filter((r) => r.start >= sRange.start && r.end <= sRange.end);
      assert.equal(sReads.length, 1, `Expected 1 shared-expert tensor read for 12 experts, got ${sReads.length}`);
    }

    // Deterministic sorted expert order
    assert.deepEqual(
      extracted.manifest.experts.map((e) => e.expertIndex),
      indices,
    );

    // Concurrent parseMoex passes on valid archive
    const parsed = await parseMoex(extracted.bytes, extracted.fileName);
    assert.equal(parsed.verification.valid, true);
    assert.equal(parsed.verification.checks.every((c) => c.passed), true);

    // Corrupt a single bit in the last tensor's payload and verify concurrent parseMoex catches it
    const corrupted = new Uint8Array(extracted.bytes);
    corrupted[corrupted.byteLength - 7] ^= 0x01;
    const parsedCorrupt = await parseMoex(corrupted, extracted.fileName);
    assert.equal(parsedCorrupt.verification.valid, false);
    const payloadCheck = parsedCorrupt.verification.checks.find((c) => c.id === 'payload_sha256');
    const perTensorCheck = parsedCorrupt.verification.checks.find((c) => c.id === 'per_tensor_sha256');
    assert.equal(payloadCheck?.passed, false);
    assert.equal(perTensorCheck?.passed, false);
  }
});
