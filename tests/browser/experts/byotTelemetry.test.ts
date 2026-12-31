import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ByotTelemetryError,
  mergeByotTelemetry,
  parseByotTelemetry,
  resolveByotBinaryBlob,
  validateByotTelemetry,
  type ByotBinaryBlobRef,
  type ByotTelemetryV1,
  type ByotTelemetryV2,
} from '../../../src/engines/experts/byotTelemetry';
import { sha256BytesHex } from '../../../src/core/sha256';

function hex64(seed: string): string {
  return sha256BytesHex(new TextEncoder().encode(seed));
}

function buildSafetensorsFile(
  headerObj: Record<string, unknown>,
  rawData: Uint8Array,
): Uint8Array {
  const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  const out = new Uint8Array(8 + headerBytes.byteLength + rawData.byteLength);
  const dv = new DataView(out.buffer);
  dv.setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);
  out.set(rawData, 8 + headerBytes.byteLength);
  return out;
}

function makeV2Bundle(layerIndex: number): ByotTelemetryV2 {
  return {
    version: 2,
    kind: 'weightlab-byot',
    source: 'eval-sidecar',
    provenance: {
      checkpoint: {
        checkpointId: 'cand',
        configSha256: hex64('cand-cfg'),
        shardHashes: { 'model-00001-of-00001.safetensors': hex64('cand-shard') },
      },
      dataset: {
        datasetId: 'wikitext',
        inputSha256: hex64('wikitext-v1'),
      },
    },
    hopeF: [
      {
        layerIndex,
        expertCount: 2,
        matrix: [1, 0, 0, 1],
      },
    ],
  };
}

function makeV1Bundle(layerIndex: number): ByotTelemetryV1 {
  return {
    version: 1,
    kind: 'weightlab-byot',
    source: 'legacy-v1-script',
    hopeF: {
      layerIndex,
      expertCount: 2,
      matrix: [2, 0, 0, 2],
    },
  };
}

test('byotTelemetry: resolveByotBinaryBlob rejects out-of-bounds SafeTensors slices and shape/length mismatches', async () => {
  const f32 = new Float32Array([1.0, 2.0, 3.0, 4.0]);
  const raw = new Uint8Array(f32.buffer.slice(0));
  const sha = sha256BytesHex(raw);

  // 1. Valid SafeTensors F32 blob resolves cleanly
  const validSt = buildSafetensorsFile(
    { act: { dtype: 'F32', shape: [2, 2], data_offsets: [0, 16] } },
    raw,
  );
  const validRef: ByotBinaryBlobRef = {
    kind: 'safetensors',
    file: 'acts.safetensors',
    tensorName: 'act',
    byteOffset: 0,
    byteLength: 16,
    shape: [2, 2],
    sha256: sha,
  };
  const ok = await resolveByotBinaryBlob(validRef, new Map([['acts.safetensors', validSt]]));
  assert.deepEqual(Array.from(ok.values), [1, 2, 3, 4]);
  assert.deepEqual(ok.shape, [2, 2]);

  // 2. Out-of-bounds relEnd > dataSectionLength
  const oobEndSt = buildSafetensorsFile(
    { act: { dtype: 'F32', shape: [2, 2], data_offsets: [4, 20] } },
    raw,
  );
  await assert.rejects(
    () => resolveByotBinaryBlob(validRef, new Map([['acts.safetensors', oobEndSt]])),
    (err: unknown) => err instanceof ByotTelemetryError && /data_offsets/i.test(err.message),
  );

  // 3. Reversed offsets (relEnd < relStart)
  const reversedSt = buildSafetensorsFile(
    { act: { dtype: 'F32', shape: [2, 2], data_offsets: [16, 0] } },
    raw,
  );
  await assert.rejects(
    () => resolveByotBinaryBlob(validRef, new Map([['acts.safetensors', reversedSt]])),
    (err: unknown) => err instanceof ByotTelemetryError && /data_offsets/i.test(err.message),
  );

  // 4. Negative relStart
  const negStartSt = buildSafetensorsFile(
    { act: { dtype: 'F32', shape: [2, 2], data_offsets: [-4, 12] } },
    raw,
  );
  await assert.rejects(
    () => resolveByotBinaryBlob(validRef, new Map([['acts.safetensors', negStartSt]])),
    (err: unknown) => err instanceof ByotTelemetryError && /data_offsets/i.test(err.message),
  );

  // 5. Header entry.shape mismatches declared blobRef.shape
  const wrongShapeSt = buildSafetensorsFile(
    { act: { dtype: 'F32', shape: [1, 4], data_offsets: [0, 16] } },
    raw,
  );
  await assert.rejects(
    () => resolveByotBinaryBlob(validRef, new Map([['acts.safetensors', wrongShapeSt]])),
    (err: unknown) => err instanceof ByotTelemetryError && /shape/i.test(err.message),
  );

  // 6. dataLen != elemCount * bytesPerElem (F64 declared as 16 bytes for [2, 2] which needs 32)
  const f64WrongLenSt = buildSafetensorsFile(
    { act: { dtype: 'F64', shape: [2, 2], data_offsets: [0, 16] } },
    raw,
  );
  await assert.rejects(
    () => resolveByotBinaryBlob(validRef, new Map([['acts.safetensors', f64WrongLenSt]])),
    (err: unknown) => err instanceof ByotTelemetryError && /byte length 16 != shape/i.test(err.message),
  );

  // 7. Schema-level validateByotTelemetry rejects safetensors byteLength incompatible with shape
  const badSchema = {
    ...makeV2Bundle(0),
    pairedActivations: [
      {
        layerIndex: 0,
        tensorName: 'model.layers.0.mlp',
        blobRef: {
          kind: 'safetensors',
          file: 'acts.safetensors',
          tensorName: 'act',
          byteOffset: 0,
          byteLength: 12, // neither 16 (F32) nor 32 (F64) for [2, 2]
          shape: [2, 2],
          sha256: sha,
        },
      },
    ],
  };
  const checked = validateByotTelemetry(badSchema);
  assert.equal(checked.ok, false);
  assert.ok(checked.errors.some((e) => /byteLength/.test(e)));
});

test('byotTelemetry: mergeByotTelemetry refuses to launder v1 records with v2 provenance while preserving v1+v1 compatibility', () => {
  const v2 = makeV2Bundle(0);
  const v1 = makeV1Bundle(1);

  // Merging v2 + v1 or v1 + v2 must fail closed instead of stamping v2 provenance onto unverified v1
  assert.throws(
    () => mergeByotTelemetry(v2, v1),
    (err: unknown) => err instanceof ByotTelemetryError && /provenance/i.test(err.message),
  );
  assert.throws(
    () => mergeByotTelemetry(v1, v2),
    (err: unknown) => err instanceof ByotTelemetryError && /provenance/i.test(err.message),
  );

  // v1 + v1 remains backwards-compatible and preserves unverified v1 (no provenance field)
  const v1a = parseByotTelemetry(JSON.stringify(makeV1Bundle(0)));
  const v1b = parseByotTelemetry(
    JSON.stringify({
      version: 1,
      kind: 'weightlab-byot',
      source: 'legacy-reap',
      reapSaliency: { layerIndex: 0, expertCount: 2, scores: [0.3, 0.7] },
    }),
  );
  const { merged } = mergeByotTelemetry(v1a, v1b);
  assert.equal(merged.version, 1);
  assert.equal('provenance' in merged, false);
  assert.ok(merged.hopeF);
  assert.ok(merged.reapSaliency);
});
