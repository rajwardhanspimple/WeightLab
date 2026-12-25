import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import {
  ByotTelemetryError,
  BYOT_MAX_TOTAL_NUMBERS,
  byotHopeMatrixForLayer,
  byotLayerIndices,
  byotPairedActivationsForLayer,
  byotReapForLayer,
  importByotV2Chunked,
  isByotV2,
  mergeByotTelemetry,
  parseByotTelemetry,
  resolveByotBinaryBlob,
  verifyByotProvenance,
  type ByotTelemetryV2,
} from './byotTelemetry';
import {
  EvalReceiptError,
  parseEvalReceipt,
  verifyCheckpointProvenanceMatch,
} from './evalReceipt';
import {
  AuthenticTelemetryRequiredError,
  evaluateCrossLayerKLTrend,
  evaluateLayerKL,
} from './expertEvaluator';
import { evaluateAlignedLayerExperts } from './expertStrategy';
import { loadDemoModel } from './demoModels';
import { extractMoEArchitecture, analyzeMoEExpertHealth } from './moeEngine';
import { localHessianFromByot } from './localHessianQuant';
import { sha256BytesHex } from './sha256';

function hex64(seed: string): string {
  return sha256BytesHex(new TextEncoder().encode(seed));
}

function makeMinimalSafetensors(tensorName: string, values: Float32Array): Uint8Array {
  const dataBytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  const headerObj = {
    [tensorName]: {
      dtype: 'F32',
      shape: [values.length],
      data_offsets: [0, dataBytes.byteLength],
    },
  };
  const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  const out = new Uint8Array(8 + headerBytes.byteLength + dataBytes.byteLength);
  const dv = new DataView(out.buffer);
  dv.setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);
  out.set(dataBytes, 8 + headerBytes.byteLength);
  return out;
}

function makeByotV2LayerBundle(
  layerIndices: number[],
  expertCount: number,
  provenanceTag: string,
  extraBinaryBlob?: { file: string; sha256: string; count: number; byteLength: number },
): ByotTelemetryV2 {
  const configSha = hex64(`config-${provenanceTag}`);
  const shardSha = hex64(`shard-0-${provenanceTag}`);
  const datasetSha = hex64(`wikitext-${provenanceTag}`);

  return {
    version: 2,
    kind: 'weightlab-byot',
    source: `eval-sidecar:${provenanceTag}`,
    createdAt: '2026-12-25T00:00:00Z',
    provenance: {
      checkpoint: {
        configSha256: configSha,
        shardHashes: { 'model-00001-of-00001.safetensors': shardSha },
      },
      dataset: {
        datasetId: 'wikitext',
        inputSha256: datasetSha,
        sampleCount: 16,
      },
      runtime: 'transformers',
    },
    sidecarFiles: extraBinaryBlob
      ? [
          {
            file: extraBinaryBlob.file,
            kind: 'f32le',
            byteLength: extraBinaryBlob.byteLength,
            sha256: extraBinaryBlob.sha256,
          },
        ]
      : undefined,
    hopeF: layerIndices.map((layerIndex) => {
      const mat = new Array<number>(expertCount * expertCount).fill(0);
      for (let i = 0; i < expertCount; i++) {
        mat[i * expertCount + i] = 1 + 0.01 * layerIndex + 0.001 * i;
      }
      return { layerIndex, expertCount, matrix: mat };
    }),
    reapSaliency: layerIndices.map((layerIndex) => ({
      layerIndex,
      expertCount,
      scores: Array.from({ length: expertCount }, (_, e) => Number((0.1 + ((e + layerIndex) % 7) * 0.1).toFixed(4))),
      routedCounts: Array.from({ length: expertCount }, (_, e) => 10 + ((e * 3 + layerIndex) % 25)),
    })),
    localHessianBlocks: layerIndices.slice(0, 2).map((layerIndex) => {
      const diagBlock = new Array<number>(256).fill(0);
      for (let i = 0; i < 16; i++) diagBlock[i * 16 + i] = 2 + layerIndex * 0.5;
      return {
        tensorName: `blk.${layerIndex}.ffn_gate.weight`,
        blockSize: 16,
        blocks: [diagBlock],
      };
    }),
    pairedActivations: layerIndices.map((layerIndex, idx) => ({
      layerIndex,
      tensorName: `blk.${layerIndex}.ffn_down_exps.weight`,
      expertMetrics: Array.from({ length: expertCount }, (_, e) => ({
        expertIndex: e,
        routedTokens: 16 + (e % 8),
        klForward: e === 3 ? 0.35 + layerIndex * 0.002 : 0.001 + (e % 5) * 0.0005,
        klReverse: e === 3 ? 0.34 + layerIndex * 0.002 : 0.001 + (e % 5) * 0.0005,
        jsDivergence: e === 3 ? 0.14 : 0.0004,
        cosineSimilarity: e === 3 ? 0.45 : 0.996,
        meanOutputRms: e === 3 ? 0.32 : 1.01,
        baseOutputRms: 1.0,
      })),
      ...(idx === 0 && extraBinaryBlob
        ? {
            baselineBlobRef: {
              file: extraBinaryBlob.file,
              kind: 'f32le' as const,
              shape: [extraBinaryBlob.count],
              byteOffset: 0,
              byteLength: extraBinaryBlob.byteLength,
              sha256: extraBinaryBlob.sha256,
            },
          }
        : {}),
    })),
  };
}

test('authentic-eval: BYOT v2 validates 40-layer Qwen3.6-35B-A3B bundle, >4M binary sidecar, chunked import, and multi-layer merge', async () => {
  // > 4,000,000 numbers in a binary f32le sidecar (exceeds v1 JSON cap of 4,000,000 numbers)
  const bigCount = BYOT_MAX_TOTAL_NUMBERS + 100_000;
  const bigFloats = new Float32Array(bigCount);
  bigFloats[0] = 1.25;
  bigFloats[bigCount - 1] = -3.5;
  const bigBytes = new Uint8Array(bigFloats.buffer, bigFloats.byteOffset, bigFloats.byteLength);
  const bigSha = sha256BytesHex(bigBytes);

  const layersFirstHalf = Array.from({ length: 20 }, (_, i) => i);
  const layersSecondHalf = Array.from({ length: 20 }, (_, i) => i + 20);

  const bundleA = makeByotV2LayerBundle(layersFirstHalf, 8, 'qwen36-40l', {
    file: 'paired-activations.f32',
    sha256: bigSha,
    count: bigCount,
    byteLength: bigBytes.byteLength,
  });
  const bundleB = makeByotV2LayerBundle(layersSecondHalf, 8, 'qwen36-40l');

  // Chunked streaming import across 2 chunks (layers 0..19 + layers 20..39 = 40 layers)
  const sidecarBlobs = new Map<string, Uint8Array>([['paired-activations.f32', bigBytes]]);
  const chunkA = new TextEncoder().encode(JSON.stringify(bundleA));
  const chunkB = JSON.stringify(bundleB);
  const streamed40 = await importByotV2Chunked([chunkA, chunkB]);
  assert.ok(isByotV2(streamed40));
  assert.equal(byotLayerIndices(streamed40).length, 40);

  // Resolve >4M binary sidecar blob with SHA-256 verification
  const pa0 = byotPairedActivationsForLayer(streamed40, 0);
  assert.equal(pa0.length, 1);
  const ref = pa0[0].baselineBlobRef;
  assert.ok(ref);
  const resolved = await resolveByotBinaryBlob(ref, sidecarBlobs);
  assert.equal(resolved.values.length, bigCount);
  assert.equal(resolved.values[0], 1.25);
  assert.equal(resolved.values[bigCount - 1], -3.5);

  // Tampered binary sidecar must fail closed on SHA-256 mismatch
  const tamperedBytes = bigBytes.slice();
  tamperedBytes[0] ^= 0xff;
  await assert.rejects(
    () => resolveByotBinaryBlob(ref, new Map([['paired-activations.f32', tamperedBytes]])),
    /SHA-256 mismatch/,
  );

  // SafeTensors binary sidecar decoding
  const stVals = new Float32Array([0.5, -1.5, 2.25, 4.0]);
  const stBytes = makeMinimalSafetensors('layer0.activations', stVals);
  const stPayloadBytes = new Uint8Array(stVals.buffer, stVals.byteOffset, stVals.byteLength);
  const stSha = sha256BytesHex(stPayloadBytes);
  const stDecoded = await resolveByotBinaryBlob(
    {
      file: 'layer0.safetensors',
      kind: 'safetensors',
      tensorName: 'layer0.activations',
      shape: [4],
      byteOffset: 0,
      byteLength: stPayloadBytes.byteLength,
      sha256: stSha,
    },
    new Map([['layer0.safetensors', stBytes]]),
  );
  assert.deepEqual(Array.from(stDecoded.values), [0.5, -1.5, 2.25, 4.0]);

  // Direct multi-layer merge across 40 distinct layers (0..19 + 20..39) without layer-conflict error
  const parsedA = parseByotTelemetry(bundleA);
  const parsedB = parseByotTelemetry(bundleB);
  assert.ok(isByotV2(parsedA) && isByotV2(parsedB));
  const merged40 = mergeByotTelemetry(parsedA, parsedB);
  assert.ok(isByotV2(merged40.merged));
  assert.deepEqual(merged40.replacedLayers, []);
  assert.equal(byotLayerIndices(merged40.merged).length, 40);
  assert.ok(byotHopeMatrixForLayer(merged40.merged, 39));
  assert.ok(byotReapForLayer(merged40.merged, 39));
  assert.equal(byotPairedActivationsForLayer(merged40.merged, 39).length, 1);
  assert.ok(localHessianFromByot(merged40.merged, 'blk.0.ffn_gate.weight'));
  assert.ok(localHessianFromByot(merged40.merged, 'blk.21.ffn_gate.weight'));
});

test('authentic-eval: scripts/eval-sidecar.py executes on real SafeTensors checkpoints + WikiText cohort and emits verified receipt + BYOT v2 bundle', async () => {
  const workDir = mkdtempSync(join(tmpdir(), 'weightlab-sidecar-e2e-'));
  try {
    const baseDir = join(workDir, 'baseline');
    const candDir = join(workDir, 'candidate');
    const outDir = join(workDir, 'out');
    mkdirSync(baseDir, { recursive: true });
    mkdirSync(candDir, { recursive: true });
    mkdirSync(outDir, { recursive: true });

    // Create real native-format SafeTensors checkpoints with config.json + shard + index
    const configJson = JSON.stringify({
      architectures: ['Qwen3MoeForCausalLM'],
      num_hidden_layers: 2,
      num_experts: 4,
      num_experts_per_tok: 2,
      hidden_size: 8,
    });
    const baseShard = makeMinimalSafetensors('model.layers.0.mlp.experts.0.gate_proj.weight', new Float32Array([0.1, -0.2, 0.3, 0.4]));
    const candShard = makeMinimalSafetensors('model.layers.0.mlp.experts.0.gate_proj.weight', new Float32Array([0.1, -0.2, 0.35, 0.42]));
    const indexJson = JSON.stringify({
      metadata: { total_size: baseShard.byteLength },
      weight_map: { 'model.layers.0.mlp.experts.0.gate_proj.weight': 'model-00001-of-00001.safetensors' },
    });

    writeFileSync(join(baseDir, 'config.json'), configJson);
    writeFileSync(join(baseDir, 'model-00001-of-00001.safetensors'), baseShard);
    writeFileSync(join(baseDir, 'model.safetensors.index.json'), indexJson);

    writeFileSync(join(candDir, 'config.json'), configJson);
    writeFileSync(join(candDir, 'model-00001-of-00001.safetensors'), candShard);
    writeFileSync(join(candDir, 'model.safetensors.index.json'), indexJson);

    const datasetPath = join(workDir, 'wikitext-cohort.txt');
    writeFileSync(
      datasetPath,
      [
        'The Valkyria Chronicles series is a tactical role-playing video game series developed by Sega.',
        'In numerical linear algebra, the singular value decomposition is a factorization of a real or complex matrix.',
        'Mixture-of-experts layers route each token to a sparse subset of feed-forward subnetworks.',
        'Cryptographic hash functions map arbitrary-length byte sequences to fixed-size digests.',
      ].join('\n') + '\n',
    );

    const scoresPath = join(workDir, 'native-backend-scores.json');
    const externalScores = {
      runtime: 'transformers-torch-2.6 (external-scores)',
      groups: [
        { groupId: 'doc-0', domain: 'wikitext', scoredTokens: 64, baselineNll: 2.41, candidateNll: 2.36, identityNll: 2.41 },
        { groupId: 'doc-1', domain: 'wikitext', scoredTokens: 72, baselineNll: 2.55, candidateNll: 2.49, identityNll: 2.55 },
        { groupId: 'doc-2', domain: 'wikitext', scoredTokens: 68, baselineNll: 2.32, candidateNll: 2.28, identityNll: 2.32 },
        { groupId: 'doc-3', domain: 'wikitext', scoredTokens: 80, baselineNll: 2.48, candidateNll: 2.43, identityNll: 2.48 },
      ],
      layerActivations: [
        {
          layerIndex: 0,
          tensorName: 'model.layers.0.mlp',
          expertCount: 4,
          topK: 2,
          routedCounts: [90, 66, 70, 58],
          baselineSamples: [[0.2, 0.4], [-0.1, 0.8]],
          candidateSamples: [[0.22, 0.39], [-0.08, 0.79]],
          expertMetrics: [
            { expertIndex: 0, routedTokens: 90, klForward: 0.0021, klReverse: 0.0020, jsDivergence: 0.0006, cosineSimilarity: 0.9985, meanOutputRms: 0.81, baseOutputRms: 0.80 },
            { expertIndex: 1, routedTokens: 66, klForward: 0.0045, klReverse: 0.0044, jsDivergence: 0.0011, cosineSimilarity: 0.9940, meanOutputRms: 0.79, baseOutputRms: 0.80 },
            { expertIndex: 2, routedTokens: 70, klForward: 0.3450, klReverse: 0.3390, jsDivergence: 0.1210, cosineSimilarity: 0.5600, meanOutputRms: 0.32, baseOutputRms: 0.80 },
            { expertIndex: 3, routedTokens: 58, klForward: 0.0018, klReverse: 0.0019, jsDivergence: 0.0005, cosineSimilarity: 0.9990, meanOutputRms: 0.80, baseOutputRms: 0.80 },
          ],
        },
      ],
    };
    writeFileSync(scoresPath, JSON.stringify(externalScores));

    const scriptPath = resolve(process.cwd(), 'scripts/eval-sidecar.py');
    execFileSync(
      'python3',
      [
        scriptPath,
        '--baseline', baseDir,
        '--candidate', candDir,
        '--dataset', 'wikitext',
        '--dataset-file', datasetPath,
        '--backend', 'external-scores',
        '--scores-json', scoresPath,
        '--output-dir', outDir,
      ],
      { stdio: 'pipe' },
    );

    const receiptRaw = readFileSync(join(outDir, 'eval-receipt.json'), 'utf8');
    const receipt = parseEvalReceipt(receiptRaw);
    assert.equal(receipt.format, 'weightlab.expert-eval-report.v1');
    assert.equal(receipt.status, 'scored');
    assert.equal(receipt.evidence, 'model-output');
    assert.equal(receipt.identityPassed, true);
    assert.equal(receipt.identityMismatches, 0);
    assert.ok(receipt.slices.length >= 1);
    assert.ok(receipt.slices[0].contrasts[0].gain > 0, 'Candidate had lower NLL than baseline, so gain must be positive');
    assert.ok(receipt.checkpointProvenance);
    assert.equal(receipt.layerTelemetry.length, 1);

    const manifestRaw = readFileSync(join(outDir, 'byot-v2-manifest.json'), 'utf8');
    const byot = parseByotTelemetry(manifestRaw);
    assert.ok(isByotV2(byot));
    const binBytes = new Uint8Array(readFileSync(join(outDir, 'paired-activations.f32')));
    const blobs = new Map<string, Uint8Array>([['paired-activations.f32', binBytes]]);

    const pa0 = byotPairedActivationsForLayer(byot, 0);
    assert.equal(pa0.length, 1);
    assert.ok(pa0[0].baselineBlobRef);
    const baseActs = await resolveByotBinaryBlob(pa0[0].baselineBlobRef, blobs);
    assert.equal(baseActs.values.length, 4);
    assert.ok(Math.abs(baseActs.values[0] - 0.2) < 1e-6);

    // Provenance verification matches exact checkpoint hashes
    verifyByotProvenance(byot, {
      configSha256: receipt.checkpointProvenance.candidate.configSha256,
      shardHashes: receipt.checkpointProvenance.candidate.shardHashes,
      datasetSha256: receipt.checkpointProvenance.datasetSha256,
    });
    verifyCheckpointProvenanceMatch(receipt, {
      configSha256: receipt.checkpointProvenance.candidate.configSha256,
      datasetSha256: receipt.checkpointProvenance.datasetSha256,
      baselineConfigSha256: receipt.checkpointProvenance.baseline.configSha256,
    });
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('authentic-eval: default gating rejects synthetic probes and authentic BYOT v2 / receipt paths score deterministically without synthetic fallback', async () => {
  const [qwen, inkling] = await Promise.all([
    loadDemoModel('qwen4_35b_a3b_nvfp4'),
    loadDemoModel('inkling_26b_nvfp4'),
  ]);
  const moeArch = extractMoEArchitecture(qwen)!;
  const health = analyzeMoEExpertHealth(moeArch);

  // 1) Default gating: without BYOT v2 or evalReceipt, all three authentic evaluators fail closed
  await assert.rejects(
    () =>
      evaluateLayerKL({
        activeModel: qwen,
        moeArch,
        layerIndex: 0,
        baselineModel: null,
      }),
    AuthenticTelemetryRequiredError,
  );

  await assert.rejects(
    () =>
      evaluateCrossLayerKLTrend({
        activeModel: qwen,
        moeArch,
        baselineModel: null,
      }),
    AuthenticTelemetryRequiredError,
  );

  await assert.rejects(
    () =>
      evaluateAlignedLayerExperts({
        moeArch,
        donorModel: inkling,
        activeLayerIndex: 0,
        donorLayerIndex: 0,
        healthReport: health,
      }),
    AuthenticTelemetryRequiredError,
  );

  // 2) Authentic BYOT v2 pairedActivations -> evaluateLayerKL consumes real metrics without synthetic probes
  const byot = makeByotV2LayerBundle([0, 1], 128, 'qwen4-authentic');
  const layerReport = await evaluateLayerKL({
    activeModel: qwen,
    moeArch,
    layerIndex: 0,
    baselineModel: null,
    byotTelemetry: byot,
  });
  assert.equal(layerReport.probeConfig.isSyntheticStimulus, false);
  assert.equal(layerReport.probeConfig.evidenceSource, 'byot_v2');
  assert.equal(layerReport.expertCount, 128);
  assert.equal(layerReport.worstExpertIndex, 3);
  assert.equal(layerReport.expertByIndex.get(3)?.isDegrading, true);
  assert.match(layerReport.probeConfig.methodologyNote, /Authentic BYOT v2 paired activations/i);

  // 3) Cross-layer KL trend consumes multi-layer BYOT v2 without synthetic probes
  const trendReport = await evaluateCrossLayerKLTrend({
    activeModel: qwen,
    moeArch,
    baselineModel: null,
    byotTelemetry: byot,
  });
  assert.equal(trendReport.points[0].degradingCount, 1);
  assert.ok(trendReport.points[0].maxKL > 0.15);

  // 4) evaluateAlignedLayerExperts consumes BYOT v2 pairedActivations/reapSaliency without 64-weight slice fallback
  const aligned = await evaluateAlignedLayerExperts({
    moeArch,
    donorModel: inkling,
    activeLayerIndex: 0,
    donorLayerIndex: 0,
    healthReport: health,
    byotTelemetry: byot,
  });
  assert.equal(aligned.length, 128);
  assert.ok(aligned.every((c) => c.compatScore >= 0 && c.compatScore <= 100));

  // 5) Fail-closed on mismatched checkpoint SHA-256 hashes
  await assert.rejects(
    () =>
      evaluateLayerKL({
        activeModel: qwen,
        moeArch,
        layerIndex: 0,
        baselineModel: null,
        byotTelemetry: byot,
        expectedCheckpointHashes: {
          configSha256: hex64('wrong-config-hash'),
        },
      }),
    ByotTelemetryError,
  );

  await assert.rejects(
    () =>
      evaluateAlignedLayerExperts({
        moeArch,
        donorModel: inkling,
        activeLayerIndex: 0,
        donorLayerIndex: 0,
        healthReport: health,
        byotTelemetry: byot,
        expectedCheckpointHashes: {
          datasetSha256: hex64('wrong-dataset-hash'),
        },
      }),
    ByotTelemetryError,
  );
});

test('authentic-eval: parseEvalReceipt fails closed on tampered datasetSha256 or NLL/perplexity mismatch', () => {
  const cfgSha = hex64('cfg');
  const shardSha = hex64('shard');
  const dsSha = hex64('dataset');
  const validPayload = {
    format: 'weightlab.expert-eval-report.v1',
    status: 'scored',
    evidence: 'model-output',
    experiment: {
      dataset: { id: 'wikitext' },
      runtime: { id: 'transformers' },
      provenance: 'local',
      inputSha256: dsSha,
    },
    identityControl: {
      passed: true,
      groups: 4,
      mismatchingGroups: 0,
    },
    checkpointProvenance: {
      baseline: { configSha256: cfgSha, shardHashes: { 's0.safetensors': shardSha } },
      candidate: { configSha256: cfgSha, shardHashes: { 's0.safetensors': shardSha } },
      datasetSha256: dsSha,
    },
    quality: {
      kind: 'causal-target-logprobs',
      gainUnit: 'nats per scored token (reference NLL minus treatment NLL)',
      uncertainty: {
        method: 'paired-t',
        confidence: 0.95,
        multiplicityAdjusted: false,
      },
      overall: {
        independentGroups: 4,
        scoredTokens: 200,
        arms: {
          baseline: { meanNll: 2.0, perplexity: Math.exp(2.0) },
          identity: { meanNll: 2.0, perplexity: Math.exp(2.0) },
          candidate: { meanNll: 1.9, perplexity: Math.exp(1.9) },
        },
        contrasts: [
          {
            treatment: 'candidate',
            reference: 'baseline',
            gain: 0.1,
            confidenceInterval: [0.05, 0.15],
            limitation: null,
          },
        ],
      },
      domains: [],
    },
  };

  const ok = parseEvalReceipt(validPayload);
  assert.equal(ok.identityPassed, true);

  // Tampered datasetSha256 != experiment.inputSha256
  const badDs = structuredClone(validPayload);
  badDs.checkpointProvenance.datasetSha256 = hex64('tampered-dataset');
  assert.throws(() => parseEvalReceipt(badDs), EvalReceiptError);

  // Tampered perplexity != exp(meanNll)
  const badPpl = structuredClone(validPayload);
  badPpl.quality.overall.arms.candidate.perplexity = 1.0;
  assert.throws(() => parseEvalReceipt(badPpl), EvalReceiptError);

  // Mismatched expected checkpoint hash
  assert.throws(
    () =>
      verifyCheckpointProvenanceMatch(ok, {
        configSha256: hex64('different-checkpoint'),
      }),
    EvalReceiptError,
  );
});
