import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync, mkdirSync } from 'node:fs';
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
} from '../../../src/engines/experts/byotTelemetry';
import {
  EvalReceiptError,
  parseEvalReceipt,
  verifyCheckpointProvenanceMatch,
} from '../../../src/engines/experts/evalReceipt';
import {
  AuthenticTelemetryRequiredError,
  evaluateCrossLayerKLTrend,
  evaluateLayerKL,
} from '../../../src/engines/experts/expertEvaluator';
import { evaluateAlignedLayerExperts } from '../../../src/engines/experts/expertStrategy';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { extractMoEArchitecture, analyzeMoEExpertHealth } from '../../../src/engines/moe/moeEngine';
import { localHessianFromByot } from '../../../src/engines/quantization/localHessianQuant';
import { sha256BytesHex } from '../../../src/core/sha256';

let cachedPythonExecutable: string | null = null;

/**
 * Resolves a working Python 3 interpreter across POSIX and Windows by probing
 * `sys.executable`, avoiding reliance on a broken `python3` alias on Windows.
 */
function resolvePythonExecutable(): string {
  if (cachedPythonExecutable) return cachedPythonExecutable;

  const candidates: Array<[string, string[]]> = [];
  if (process.env.PYTHON && process.env.PYTHON.trim().length > 0) {
    candidates.push([process.env.PYTHON.trim(), []]);
  }
  if (process.platform === 'win32') {
    candidates.push(['py', ['-3']], ['python', []], ['python3', []]);
  } else {
    candidates.push(['python3', []], ['python', []]);
  }

  for (const [cmd, prefix] of candidates) {
    const res = spawnSync(
      cmd,
      [...prefix, '-c', 'import sys; print(sys.executable)'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] },
    );
    if (res.status === 0 && typeof res.stdout === 'string' && res.stdout.trim().length > 0) {
      cachedPythonExecutable = res.stdout.trim();
      return cachedPythonExecutable;
    }
  }
  throw new Error('Could not locate a working Python 3 interpreter via PYTHON, py -3, python, or python3');
}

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
    const datasetText = [
      'The Valkyria Chronicles series is a tactical role-playing video game series developed by Sega.',
      'In numerical linear algebra, the singular value decomposition is a factorization of a real or complex matrix.',
      'Mixture-of-experts layers route each token to a sparse subset of feed-forward subnetworks.',
      'Cryptographic hash functions map arbitrary-length byte sequences to fixed-size digests.',
    ].join('\n\n') + '\n';
    writeFileSync(datasetPath, datasetText);

    const configSha = sha256BytesHex(new TextEncoder().encode(configJson));
    const indexSha = sha256BytesHex(new TextEncoder().encode(indexJson));
    const baseShardSha = sha256BytesHex(baseShard);
    const candShardSha = sha256BytesHex(candShard);
    const datasetSha = sha256BytesHex(new TextEncoder().encode(datasetText));

    const scoresPath = join(workDir, 'native-backend-scores.json');
    const externalScores = {
      runtimeId: 'transformers-torch-2.6 (external-scores)',
      identityControl: {
        available: true,
        independentRun: true,
      },
      checkpointProvenance: {
        baseline: {
          configSha256: configSha,
          shardIndexSha256: indexSha,
          shardHashes: { 'model-00001-of-00001.safetensors': baseShardSha },
        },
        candidate: {
          configSha256: configSha,
          shardIndexSha256: indexSha,
          shardHashes: { 'model-00001-of-00001.safetensors': candShardSha },
        },
        datasetId: 'wikitext',
        datasetSha256: datasetSha,
      },
      groups: [
        { id: 'group-1', domain: 'wikitext', scoredTokens: 64, baselineNll: 2.41, candidateNll: 2.36, identityNll: 2.41 },
        { id: 'group-2', domain: 'wikitext', scoredTokens: 72, baselineNll: 2.55, candidateNll: 2.49, identityNll: 2.55 },
        { id: 'group-3', domain: 'wikitext', scoredTokens: 68, baselineNll: 2.32, candidateNll: 2.28, identityNll: 2.32 },
        { id: 'group-4', domain: 'wikitext', scoredTokens: 80, baselineNll: 2.48, candidateNll: 2.43, identityNll: 2.48 },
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
    const pythonExe = resolvePythonExecutable();
    execFileSync(
      pythonExe,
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
    assert.equal(receipt.identityAvailable, true);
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

  // Unavailable identity control cannot pass
  const fakePass = structuredClone(validPayload) as Record<string, unknown>;
  fakePass.identityControl = { available: false, passed: true, groups: 4, mismatchingGroups: 0 };
  assert.throws(() => parseEvalReceipt(fakePass), EvalReceiptError);
});

test('authentic-eval: identity control cannot pass by construction (independent run divergence fails; skipped/missing identity is marked unavailable)', () => {
  const workDir = mkdtempSync(join(tmpdir(), 'weightlab-sidecar-identity-'));
  try {
    const scriptPath = resolve(process.cwd(), 'scripts/eval-sidecar.py');
    const pythonExe = resolvePythonExecutable();

    // 1) Verify run_llama_cpp_backend runs an independent identity invocation and fails when identity diverges,
    //    and marks identity unavailable (omitting arms.identity) when skip_identity_control=True.
    const pyCheck = `
import importlib.util, json, math, subprocess, sys
from pathlib import Path
from unittest import mock

spec = importlib.util.spec_from_file_location("eval_sidecar", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

work = Path(sys.argv[2])
base_gguf = work / "base.gguf"
cand_gguf = work / "cand.gguf"
ds = work / "cohort.txt"
base_gguf.write_bytes(b"GGUF-BASE")
cand_gguf.write_bytes(b"GGUF-CAND")
ds.write_text("First authentic block.\\n\\nSecond authentic block.\\n", encoding="utf-8")

samples, ds_sha = mod.load_authentic_dataset("wikitext", ds)
base_prov = mod.hash_checkpoint_provenance(base_gguf)
cand_prov = mod.hash_checkpoint_provenance(cand_gguf)

# Simulate independent baseline, identity (drifted!), and candidate runs
calls = []
ppls = [10.0, 10.5, 9.5]
def fake_run(cmd, capture_output=True, text=True, check=False):
    idx = len(calls)
    calls.append(cmd)
    return subprocess.CompletedProcess(cmd, 0, stdout=f"Final estimate: PPL = {ppls[idx]}\\n", stderr="")

with mock.patch.object(mod.subprocess, "run", side_effect=fake_run):
    eval_data = mod.run_llama_cpp_backend(base_gguf, cand_gguf, ds, "llama-perplexity", samples)

assert len(calls) == 3, f"Expected 3 independent invocations (baseline, identity, candidate), got {len(calls)}"
out_diverged = work / "out-diverged"
receipt_path, _ = mod.write_outputs(out_diverged, "wikitext", ds_sha, base_prov, cand_prov, eval_data, 0, 0)
receipt_diverged = json.loads(receipt_path.read_text(encoding="utf-8"))
assert receipt_diverged["identityControl"]["available"] is True
assert receipt_diverged["identityControl"]["passed"] is False
assert receipt_diverged["identityControl"]["groups"] == 1
assert receipt_diverged["identityControl"]["mismatchingGroups"] == 1
assert receipt_diverged["quality"]["overall"]["independentGroups"] == 1
assert receipt_diverged["quality"]["overall"]["contrasts"][0]["confidenceInterval"] is None
assert receipt_diverged["quality"]["overall"]["contrasts"][0]["limitation"] == "aggregate_only_no_per_sample_nll"
assert receipt_diverged["quality"]["domains"] == []

# Simulate skip_identity_control=True: only 2 invocations, identityControl marked unavailable & failed, no identity arm
calls_skip = []
ppls_skip = [10.0, 9.5]
def fake_run_skip(cmd, capture_output=True, text=True, check=False):
    idx = len(calls_skip)
    calls_skip.append(cmd)
    return subprocess.CompletedProcess(cmd, 0, stdout=f"Final estimate: PPL = {ppls_skip[idx]}\\n", stderr="")

with mock.patch.object(mod.subprocess, "run", side_effect=fake_run_skip):
    eval_skip = mod.run_llama_cpp_backend(base_gguf, cand_gguf, ds, "llama-perplexity", samples, skip_identity_control=True)

assert len(calls_skip) == 2, f"Expected 2 invocations when identity skipped, got {len(calls_skip)}"
out_skipped = work / "out-skipped"
receipt_skip_path, _ = mod.write_outputs(out_skipped, "wikitext", ds_sha, base_prov, cand_prov, eval_skip, 0, 0)
receipt_skipped = json.loads(receipt_skip_path.read_text(encoding="utf-8"))
assert receipt_skipped["identityControl"]["available"] is False
assert receipt_skipped["identityControl"]["passed"] is False
assert receipt_skipped["identityControl"]["groups"] == 1
assert receipt_skipped["identityControl"]["mismatchingGroups"] == 1
assert "identity" not in receipt_skipped["quality"]["overall"]["arms"]
assert receipt_skipped["quality"]["overall"]["independentGroups"] == 1
assert receipt_skipped["quality"]["overall"]["contrasts"][0]["confidenceInterval"] is None
assert receipt_skipped["quality"]["overall"]["contrasts"][0]["limitation"] == "aggregate_only_no_per_sample_nll"
assert receipt_skipped["quality"]["domains"] == []

# 2) Verify run_transformers_backend runs an independent identity pass (not copying baseline loss)
import types
fake_torch = types.ModuleType("torch")
class _NoGrad:
    def __enter__(self): return None
    def __exit__(self, *a): return False
fake_torch.float16 = "float16"
fake_torch.float32 = "float32"
fake_torch.no_grad = _NoGrad
fake_torch.is_tensor = lambda x: False

tf_load_calls = []
tf_losses = [2.40, 2.55, 2.40, 2.61, 2.30, 2.45] # baseline (2), diverged identity (2), candidate (2)
tf_loss_idx = [0]

class _FakeTensor:
    def __init__(self, val, shape=(1, 4)):
        self._val = val
        self.shape = shape
    def to(self, _dev): return self
    def detach(self): return self
    def cpu(self): return self
    def item(self): return self._val

class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0
    @classmethod
    def from_pretrained(cls, *_a, **_kw): return cls()
    def __call__(self, text, **_kw): return {"input_ids": _FakeTensor(0, (1, 5))}

class _FakeModel:
    device = "cpu"
    @classmethod
    def from_pretrained(cls, ckpt, **_kw):
        tf_load_calls.append(ckpt)
        return cls()
    def eval(self): return self
    def named_modules(self): return []
    def __call__(self, input_ids=None, labels=None):
        val = tf_losses[tf_loss_idx[0]]
        tf_loss_idx[0] += 1
        return types.SimpleNamespace(loss=_FakeTensor(val))

fake_transformers = types.ModuleType("transformers")
fake_transformers.AutoModelForCausalLM = _FakeModel
fake_transformers.AutoTokenizer = _FakeTokenizer

with mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
    tf_eval = mod.run_transformers_backend(work / "base_dir", work / "cand_dir", samples, "cpu", 128)
assert len(tf_load_calls) == 3, f"Expected 3 independent model loads in transformers backend, got {len(tf_load_calls)}"
out_tf = work / "out-tf-diverged"
tf_receipt_path, _ = mod.write_outputs(out_tf, "wikitext", ds_sha, base_prov, cand_prov, tf_eval, 0, 0)
tf_receipt = json.loads(tf_receipt_path.read_text(encoding="utf-8"))
assert tf_receipt["identityControl"]["available"] is True
assert tf_receipt["identityControl"]["passed"] is False
assert tf_receipt["identityControl"]["mismatchingGroups"] == 1

tf_load_calls.clear()
tf_loss_idx[0] = 0
with mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
    tf_skip = mod.run_transformers_backend(work / "base_dir", work / "cand_dir", samples, "cpu", 128, skip_identity_control=True)
assert len(tf_load_calls) == 2, f"Expected 2 model loads when identity skipped in transformers backend, got {len(tf_load_calls)}"
out_tf_skip = work / "out-tf-skipped"
tf_skip_path, _ = mod.write_outputs(out_tf_skip, "wikitext", ds_sha, base_prov, cand_prov, tf_skip, 0, 0)
tf_skip_receipt = json.loads(tf_skip_path.read_text(encoding="utf-8"))
assert tf_skip_receipt["identityControl"]["available"] is False
assert tf_skip_receipt["identityControl"]["passed"] is False
assert "identity" not in tf_skip_receipt["quality"]["overall"]["arms"]

print(json.dumps({"diverged": str(receipt_path), "skipped": str(receipt_skip_path), "tfDiverged": str(tf_receipt_path), "tfSkipped": str(tf_skip_path)}))
`;
    const out = execFileSync(pythonExe, ['-B', '-c', pyCheck, scriptPath, workDir], { encoding: 'utf8' });
    const paths = JSON.parse(out.trim()) as { diverged: string; skipped: string; tfDiverged: string; tfSkipped: string };

    // Verify TypeScript parseEvalReceipt agrees on all receipts
    const divergedReceipt = parseEvalReceipt(readFileSync(paths.diverged, 'utf8'));
    assert.equal(divergedReceipt.identityAvailable, true);
    assert.equal(divergedReceipt.identityPassed, false);
    assert.equal(divergedReceipt.identityMismatches, 1);
    assert.equal(divergedReceipt.slices.length, 1);
    assert.equal(divergedReceipt.slices[0].independentGroups, 1);
    assert.equal(divergedReceipt.slices[0].contrasts[0].confidenceInterval, null);
    assert.equal(divergedReceipt.slices[0].contrasts[0].limitation, 'aggregate_only_no_per_sample_nll');

    const skippedReceipt = parseEvalReceipt(readFileSync(paths.skipped, 'utf8'));
    assert.equal(skippedReceipt.identityAvailable, false);
    assert.equal(skippedReceipt.identityPassed, false);
    assert.equal(skippedReceipt.identityMismatches, 1);
    assert.equal(skippedReceipt.slices[0].arms.identity, undefined);
    assert.equal(skippedReceipt.slices[0].contrasts[0].confidenceInterval, null);
    assert.equal(skippedReceipt.slices[0].contrasts[0].limitation, 'aggregate_only_no_per_sample_nll');

    const tfDivergedReceipt = parseEvalReceipt(readFileSync(paths.tfDiverged, 'utf8'));
    assert.equal(tfDivergedReceipt.identityAvailable, true);
    assert.equal(tfDivergedReceipt.identityPassed, false);
    assert.equal(tfDivergedReceipt.identityMismatches, 1);

    const tfSkippedReceipt = parseEvalReceipt(readFileSync(paths.tfSkipped, 'utf8'));
    assert.equal(tfSkippedReceipt.identityAvailable, false);
    assert.equal(tfSkippedReceipt.identityPassed, false);
    assert.equal(tfSkippedReceipt.slices[0].arms.identity, undefined);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('authentic-eval: external-scores rejects mismatched or unbound checkpoint/cohort scores as unverified', () => {
  const workDir = mkdtempSync(join(tmpdir(), 'weightlab-sidecar-binding-'));
  try {
    const baseDir = join(workDir, 'baseline');
    const candDir = join(workDir, 'candidate');
    mkdirSync(baseDir, { recursive: true });
    mkdirSync(candDir, { recursive: true });

    const configJson = JSON.stringify({ architectures: ['Qwen3MoeForCausalLM'], num_hidden_layers: 1, num_experts: 4 });
    const baseShard = makeMinimalSafetensors('model.layers.0.mlp.weight', new Float32Array([0.1, 0.2]));
    const candShard = makeMinimalSafetensors('model.layers.0.mlp.weight', new Float32Array([0.1, 0.25]));
    writeFileSync(join(baseDir, 'config.json'), configJson);
    writeFileSync(join(baseDir, 'model-00001-of-00001.safetensors'), baseShard);
    writeFileSync(join(candDir, 'config.json'), configJson);
    writeFileSync(join(candDir, 'model-00001-of-00001.safetensors'), candShard);

    const datasetPath = join(workDir, 'wikitext-cohort.txt');
    const datasetText = 'First cohort block.\n\nSecond cohort block.\n';
    writeFileSync(datasetPath, datasetText);

    const configSha = sha256BytesHex(new TextEncoder().encode(configJson));
    const baseShardSha = sha256BytesHex(baseShard);
    const candShardSha = sha256BytesHex(candShard);
    const datasetSha = sha256BytesHex(new TextEncoder().encode(datasetText));

    const validScores = {
      runtimeId: 'transformers-torch-2.6 (external-scores)',
      checkpointProvenance: {
        baseline: {
          configSha256: configSha,
          shardHashes: { 'model-00001-of-00001.safetensors': baseShardSha },
        },
        candidate: {
          configSha256: configSha,
          shardHashes: { 'model-00001-of-00001.safetensors': candShardSha },
        },
        datasetId: 'wikitext',
        datasetSha256: datasetSha,
      },
      groups: [
        { id: 'group-1', domain: 'wikitext', scoredTokens: 32, baselineNll: 2.4, candidateNll: 2.35, identityNll: 2.4 },
        { id: 'group-2', domain: 'wikitext', scoredTokens: 32, baselineNll: 2.5, candidateNll: 2.45, identityNll: 2.5 },
      ],
    };

    const scriptPath = resolve(process.cwd(), 'scripts/eval-sidecar.py');
    const pythonExe = resolvePythonExecutable();

    const runCase = (tag: string, mutate: (obj: Record<string, unknown>) => void, expectedErrRe: RegExp) => {
      const payload = structuredClone(validScores) as Record<string, unknown>;
      mutate(payload);
      const scoresPath = join(workDir, `scores-${tag}.json`);
      const outDir = join(workDir, `out-${tag}`);
      writeFileSync(scoresPath, JSON.stringify(payload));
      const res = spawnSync(
        pythonExe,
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
        { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] },
      );
      assert.notEqual(res.status, 0, `Case ${tag} must fail closed`);
      assert.match(res.stderr, expectedErrRe, `Case ${tag} stderr mismatch`);
      assert.equal(existsSync(join(outDir, 'eval-receipt.json')), false, `Case ${tag} must not emit verified receipt`);
    };

    runCase('missing-provenance', (o) => { delete o.checkpointProvenance; }, /Unverified external scores rejected.*checkpointProvenance/i);
    runCase('wrong-candidate-shard', (o) => {
      const cp = o.checkpointProvenance as Record<string, Record<string, unknown>>;
      cp.candidate.shardHashes = { 'model-00001-of-00001.safetensors': hex64('wrong-shard') };
    }, /Unverified external scores rejected.*candidate shardHashes/i);
    runCase('wrong-baseline-config', (o) => {
      const cp = o.checkpointProvenance as Record<string, Record<string, unknown>>;
      cp.baseline.configSha256 = hex64('wrong-config');
    }, /Unverified external scores rejected.*baseline configSha256/i);
    runCase('wrong-dataset-sha', (o) => {
      const cp = o.checkpointProvenance as Record<string, unknown>;
      cp.datasetSha256 = hex64('wrong-dataset');
    }, /Unverified external scores rejected.*datasetSha256/i);
    runCase('wrong-dataset-id', (o) => {
      const cp = o.checkpointProvenance as Record<string, unknown>;
      cp.datasetId = 'mmlu';
    }, /Unverified external scores rejected.*datasetId/i);
    runCase('wrong-cohort-group-count', (o) => {
      const gs = o.groups as Array<Record<string, unknown>>;
      gs.pop();
    }, /Unverified external scores rejected.*cohort group count/i);
    runCase('wrong-cohort-group-id', (o) => {
      const gs = o.groups as Array<Record<string, unknown>>;
      gs[0].id = 'different-doc-99';
    }, /Unverified external scores rejected.*cohort group\[0\] id/i);

    // Omitting identityNll in external-scores must mark identityControl unavailable & failed (never pass by construction)
    const missingIdScores = structuredClone(validScores);
    for (const g of missingIdScores.groups) {
      delete (g as { identityNll?: number }).identityNll;
    }
    const missingIdPath = join(workDir, 'scores-missing-identity.json');
    const missingIdOut = join(workDir, 'out-missing-identity');
    writeFileSync(missingIdPath, JSON.stringify(missingIdScores));
    execFileSync(
      pythonExe,
      [
        scriptPath,
        '--baseline', baseDir,
        '--candidate', candDir,
        '--dataset', 'wikitext',
        '--dataset-file', datasetPath,
        '--backend', 'external-scores',
        '--scores-json', missingIdPath,
        '--output-dir', missingIdOut,
      ],
      { stdio: 'pipe' },
    );
    const parsedMissingId = parseEvalReceipt(readFileSync(join(missingIdOut, 'eval-receipt.json'), 'utf8'));
    assert.equal(parsedMissingId.identityAvailable, false);
    assert.equal(parsedMissingId.identityPassed, false);
    assert.equal(parsedMissingId.identityMismatches, 2);
    assert.equal(parsedMissingId.slices[0].arms.identity, undefined);

    // Regression: omitting identityControl.independentRun in external-scores must NOT default to independent/passing
    // even when identityNll matches baselineNll on every group.
    const omittedIndepPath = join(workDir, 'scores-omitted-independent-run.json');
    const omittedIndepOut = join(workDir, 'out-omitted-independent-run');
    writeFileSync(omittedIndepPath, JSON.stringify(validScores));
    execFileSync(
      pythonExe,
      [
        scriptPath,
        '--baseline', baseDir,
        '--candidate', candDir,
        '--dataset', 'wikitext',
        '--dataset-file', datasetPath,
        '--backend', 'external-scores',
        '--scores-json', omittedIndepPath,
        '--output-dir', omittedIndepOut,
      ],
      { stdio: 'pipe' },
    );
    const rawOmittedIndep = JSON.parse(readFileSync(join(omittedIndepOut, 'eval-receipt.json'), 'utf8'));
    assert.equal(rawOmittedIndep.identityControl.available, false);
    assert.equal(rawOmittedIndep.identityControl.passed, false);
    assert.equal(rawOmittedIndep.identityControl.mismatchingGroups, 2);
    assert.equal('identity' in rawOmittedIndep.quality.overall.arms, false);
    const parsedOmittedIndep = parseEvalReceipt(rawOmittedIndep);
    assert.equal(parsedOmittedIndep.identityAvailable, false);
    assert.equal(parsedOmittedIndep.identityPassed, false);
    assert.equal(parsedOmittedIndep.identityMismatches, 2);
    assert.equal(parsedOmittedIndep.slices[0].arms.identity, undefined);

    // Regression: --skip-identity-control must override external-scores even when identityControl.independentRun=true
    // and identityNll values are present in the imported scores JSON.
    const explicitIndepScores = {
      ...structuredClone(validScores),
      identityControl: { available: true, independentRun: true },
    };
    const skipExtPath = join(workDir, 'scores-explicit-indep-but-skipped.json');
    const skipExtOut = join(workDir, 'out-explicit-indep-but-skipped');
    writeFileSync(skipExtPath, JSON.stringify(explicitIndepScores));
    execFileSync(
      pythonExe,
      [
        scriptPath,
        '--baseline', baseDir,
        '--candidate', candDir,
        '--dataset', 'wikitext',
        '--dataset-file', datasetPath,
        '--backend', 'external-scores',
        '--scores-json', skipExtPath,
        '--skip-identity-control',
        '--output-dir', skipExtOut,
      ],
      { stdio: 'pipe' },
    );
    const rawSkipExt = JSON.parse(readFileSync(join(skipExtOut, 'eval-receipt.json'), 'utf8'));
    assert.equal(rawSkipExt.identityControl.available, false);
    assert.equal(rawSkipExt.identityControl.passed, false);
    assert.equal(rawSkipExt.identityControl.mismatchingGroups, 2);
    assert.equal('identity' in rawSkipExt.quality.overall.arms, false);
    const parsedSkipExt = parseEvalReceipt(rawSkipExt);
    assert.equal(parsedSkipExt.identityAvailable, false);
    assert.equal(parsedSkipExt.identityPassed, false);
    assert.equal(parsedSkipExt.identityMismatches, 2);
    assert.equal(parsedSkipExt.slices[0].arms.identity, undefined);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('authentic-eval: llama.cpp honors --max-samples via temp cohort file, emits aggregate-only receipt (ci95: null, independentGroups: 1, non-null limitation), and never fabricates word-count scoredTokens', () => {
  const workDir = mkdtempSync(join(tmpdir(), 'weightlab-llama-maxsamples-'));
  try {
    const scriptPath = resolve(process.cwd(), 'scripts/eval-sidecar.py');
    const pythonExe = resolvePythonExecutable();

    const pyCheck = `
import importlib.util, json, subprocess, sys
from pathlib import Path
from unittest import mock

spec = importlib.util.spec_from_file_location("eval_sidecar", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

work = Path(sys.argv[2])
base_gguf = work / "base.gguf"
cand_gguf = work / "cand.gguf"
ds = work / "cohort.txt"
base_gguf.write_bytes(b"GGUF-BASE")
cand_gguf.write_bytes(b"GGUF-CAND")
ds.write_text(
    "SAMPLE_ONE alpha beta gamma delta\\n\\n"
    "SAMPLE_TWO epsilon zeta eta theta\\n\\n"
    "SAMPLE_THREE iota kappa lambda mu\\n\\n"
    "SAMPLE_FOUR nu xi omicron pi\\n",
    encoding="utf-8",
)

seen_cohort_texts = []
seen_cohort_paths = []
ppls = [12.0, 12.0, 11.4]
idx = [0]

def fake_run(cmd, capture_output=True, text=True, check=False):
    f_idx = cmd.index("-f") + 1
    p = Path(cmd[f_idx])
    seen_cohort_paths.append(p)
    seen_cohort_texts.append(p.read_text(encoding="utf-8"))
    val = ppls[idx[0]]
    idx[0] += 1
    return subprocess.CompletedProcess(cmd, 0, stdout=f"Final estimate: PPL = {val}\\n", stderr="")

out_dir = work / "out-max2"
with mock.patch.object(mod.subprocess, "run", side_effect=fake_run):
    rc = mod.main([
        "--baseline", str(base_gguf),
        "--candidate", str(cand_gguf),
        "--dataset", "wikitext",
        "--dataset-file", str(ds),
        "--backend", "llama.cpp",
        "--max-samples", "2",
        "--output-dir", str(out_dir),
    ])
assert rc == 0
assert len(seen_cohort_texts) == 3
for txt in seen_cohort_texts:
    assert "SAMPLE_ONE" in txt and "SAMPLE_TWO" in txt
    assert "SAMPLE_THREE" not in txt and "SAMPLE_FOUR" not in txt
# Temp cohort file must be cleaned up after run
assert not seen_cohort_paths[0].exists()
assert seen_cohort_paths[0] != ds

receipt = json.loads((out_dir / "eval-receipt.json").read_text(encoding="utf-8"))
overall = receipt["quality"]["overall"]
assert overall["independentGroups"] == 1
assert overall["scoredTokens"] == 1, f"Must not fabricate whitespace word count; got {overall['scoredTokens']}"
assert overall["contrasts"][0]["confidenceInterval"] is None
assert overall["contrasts"][0]["limitation"] == "aggregate_only_no_per_sample_nll"
assert receipt["quality"]["domains"] == []
print(str(out_dir / "eval-receipt.json"))
`;
    const out = execFileSync(pythonExe, ['-B', '-c', pyCheck, scriptPath, workDir], { encoding: 'utf8' });
    const receiptPath = out.trim().split('\n').at(-1)!;
    const parsed = parseEvalReceipt(readFileSync(receiptPath, 'utf8'));
    assert.equal(parsed.identityAvailable, true);
    assert.equal(parsed.identityPassed, true);
    assert.equal(parsed.slices.length, 1);
    assert.equal(parsed.slices[0].independentGroups, 1);
    assert.equal(parsed.slices[0].scoredTokens, 1);
    assert.equal(parsed.slices[0].contrasts[0].confidenceInterval, null);
    assert.equal(parsed.slices[0].contrasts[0].limitation, 'aggregate_only_no_per_sample_nll');
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('authentic-eval: sidecar hardening rejects weight_map path traversal, omits routingFrequencies when unhooked, binds --identity in external-scores, and uses no shell=True', () => {
  const scriptPath = resolve(process.cwd(), 'scripts/eval-sidecar.py');
  const scriptSource = readFileSync(scriptPath, 'utf8');
  assert.doesNotMatch(scriptSource, /shell\s*=\s*True/, 'scripts/eval-sidecar.py must never use shell=True');

  const workDir = mkdtempSync(join(tmpdir(), 'weightlab-sidecar-hardening-'));
  try {
    const pythonExe = resolvePythonExecutable();

    // 1. weight_map path traversal rejection
    const ckptDir = join(workDir, 'ckpt-traversal');
    mkdirSync(ckptDir, { recursive: true });
    writeFileSync(join(workDir, 'outside.safetensors'), makeMinimalSafetensors('w', new Float32Array([1, 2])));
    writeFileSync(join(ckptDir, 'config.json'), JSON.stringify({ num_hidden_layers: 1 }));
    writeFileSync(
      join(ckptDir, 'model.safetensors.index.json'),
      JSON.stringify({ weight_map: { 'model.w': '../outside.safetensors' } }),
    );

    const pyTraversal = `
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("eval_sidecar", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
try:
    mod.hash_checkpoint_provenance(Path(sys.argv[2]))
    sys.exit(2)
except ValueError as exc:
    assert "Path traversal rejected" in str(exc), str(exc)
    print("TRAVERSAL_REJECTED")
`;
    const travOut = execFileSync(pythonExe, ['-B', '-c', pyTraversal, scriptPath, ckptDir], { encoding: 'utf8' });
    assert.match(travOut, /TRAVERSAL_REJECTED/);

    // 2. Omitted routingFrequencies when no router hook fired + --identity hash binding in external-scores
    const baseDir = join(workDir, 'base');
    const candDir = join(workDir, 'cand');
    const identDir = join(workDir, 'ident');
    mkdirSync(baseDir, { recursive: true });
    mkdirSync(candDir, { recursive: true });
    mkdirSync(identDir, { recursive: true });

    const cfgJson = JSON.stringify({ num_hidden_layers: 1, num_experts: 2 });
    const baseShard = makeMinimalSafetensors('w', new Float32Array([0.1, 0.2]));
    const candShard = makeMinimalSafetensors('w', new Float32Array([0.1, 0.3]));
    const identShard = makeMinimalSafetensors('w', new Float32Array([0.1, 0.21]));
    for (const [d, s] of [[baseDir, baseShard], [candDir, candShard], [identDir, identShard]] as const) {
      writeFileSync(join(d, 'config.json'), cfgJson);
      writeFileSync(join(d, 'model-00001-of-00001.safetensors'), s);
    }

    const dsPath = join(workDir, 'cohort.txt');
    const dsText = 'Block one.\n\nBlock two.\n';
    writeFileSync(dsPath, dsText);

    const cfgSha = sha256BytesHex(new TextEncoder().encode(cfgJson));
    const baseSha = sha256BytesHex(baseShard);
    const candSha = sha256BytesHex(candShard);
    const identSha = sha256BytesHex(identShard);
    const dsSha = sha256BytesHex(new TextEncoder().encode(dsText));

    const makeExtScores = (identityProv?: Record<string, unknown>) => ({
      runtimeId: 'transformers-native',
      identityControl: { available: true, independentRun: true },
      checkpointProvenance: {
        baseline: { configSha256: cfgSha, shardHashes: { 'model-00001-of-00001.safetensors': baseSha } },
        candidate: { configSha256: cfgSha, shardHashes: { 'model-00001-of-00001.safetensors': candSha } },
        ...(identityProv ? { identity: identityProv } : {}),
        datasetId: 'wikitext',
        datasetSha256: dsSha,
      },
      groups: [
        { id: 'group-1', domain: 'wikitext', scoredTokens: 16, baselineNll: 2.1, candidateNll: 2.0, identityNll: 2.1 },
        { id: 'group-2', domain: 'wikitext', scoredTokens: 16, baselineNll: 2.2, candidateNll: 2.1, identityNll: 2.2 },
      ],
      layerActivations: [
        {
          layerIndex: 0,
          tensorName: 'model.layers.0.mlp',
          baselineSamples: [[0.5, 0.2], [0.3, 0.4]],
          candidateSamples: [[0.6, 0.1], [0.25, 0.45]],
          // No routedCounts => no router hook fired => routingFrequencies must be omitted (never [1.0])
        },
      ],
    });

    // Missing identity provenance when --identity is passed must fail closed
    const missingIdProvPath = join(workDir, 'scores-missing-ident-prov.json');
    writeFileSync(missingIdProvPath, JSON.stringify(makeExtScores()));
    const badRes1 = spawnSync(
      pythonExe,
      [
        scriptPath,
        '--baseline', baseDir,
        '--candidate', candDir,
        '--identity', identDir,
        '--dataset', 'wikitext',
        '--dataset-file', dsPath,
        '--backend', 'external-scores',
        '--scores-json', missingIdProvPath,
        '--output-dir', join(workDir, 'out-bad-ident-1'),
      ],
      { encoding: 'utf8' },
    );
    assert.notEqual(badRes1.status, 0);
    assert.match(badRes1.stderr, /missing identity checkpoint provenance binding/i);

    // Mismatched identity shard hash when --identity is passed must fail closed
    const wrongIdProvPath = join(workDir, 'scores-wrong-ident-prov.json');
    writeFileSync(
      wrongIdProvPath,
      JSON.stringify(
        makeExtScores({
          configSha256: cfgSha,
          shardHashes: { 'model-00001-of-00001.safetensors': hex64('wrong-ident-shard') },
        }),
      ),
    );
    const badRes2 = spawnSync(
      pythonExe,
      [
        scriptPath,
        '--baseline', baseDir,
        '--candidate', candDir,
        '--identity', identDir,
        '--dataset', 'wikitext',
        '--dataset-file', dsPath,
        '--backend', 'external-scores',
        '--scores-json', wrongIdProvPath,
        '--output-dir', join(workDir, 'out-bad-ident-2'),
      ],
      { encoding: 'utf8' },
    );
    assert.notEqual(badRes2.status, 0);
    assert.match(badRes2.stderr, /identity shardHashes do not match/i);

    // Matching identity provenance succeeds AND omits fabricated routingFrequencies when unhooked
    const okIdProvPath = join(workDir, 'scores-ok-ident-prov.json');
    const okOutDir = join(workDir, 'out-ok-ident');
    writeFileSync(
      okIdProvPath,
      JSON.stringify(
        makeExtScores({
          configSha256: cfgSha,
          shardHashes: { 'model-00001-of-00001.safetensors': identSha },
        }),
      ),
    );
    execFileSync(
      pythonExe,
      [
        scriptPath,
        '--baseline', baseDir,
        '--candidate', candDir,
        '--identity', identDir,
        '--dataset', 'wikitext',
        '--dataset-file', dsPath,
        '--backend', 'external-scores',
        '--scores-json', okIdProvPath,
        '--output-dir', okOutDir,
      ],
      { stdio: 'pipe' },
    );
    const rawOk = JSON.parse(readFileSync(join(okOutDir, 'eval-receipt.json'), 'utf8'));
    assert.equal('routingFrequencies' in rawOk.layerTelemetry[0], false, 'Must omit fabricated routingFrequencies when unhooked');
    const parsedOk = parseEvalReceipt(rawOk);
    assert.equal(parsedOk.layerTelemetry[0].routingFrequencies, undefined);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('useWeightLabStore: activateModel clears stale evalReceipt, evalReceiptFileName, and byotSidecarBlobs on model switch', () => {
  const storeSource = readFileSync(resolve(process.cwd(), 'src/state/useWeightLabStore.ts'), 'utf8');
  const startIdx = storeSource.indexOf('const activateModel = useCallback(');
  assert.ok(startIdx >= 0, 'activateModel must exist in useWeightLabStore.ts');
  const endIdx = storeSource.indexOf('[pickPreferredTensor, showToast]', startIdx);
  assert.ok(endIdx > startIdx, 'activateModel closing dependency array must exist');
  const body = storeSource.slice(startIdx, endIdx);
  assert.match(body, /setByotTelemetry\(null\)/);
  assert.match(body, /setByotReport\(null\)/);
  assert.match(body, /setByotSidecarBlobs\(new Map\(\)\)/);
  assert.match(body, /setEvalReceipt\(null\)/);
  assert.match(body, /setEvalReceiptFileName\(null\)/);
});

