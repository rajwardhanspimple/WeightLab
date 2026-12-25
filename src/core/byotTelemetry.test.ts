import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ByotTelemetryError,
  mergeByotTelemetry,
  parseByotTelemetry,
  resolveByotBinaryBlob,
  validateByotTelemetry,
  type ByotTelemetryV1,
  type ByotTelemetryV2,
} from './byotTelemetry';
import { sha256BytesHex } from './sha256';

function buildRawSafetensors(headerObj: Record<string, unknown>, payload: Uint8Array): Uint8Array {
  const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  const out = new Uint8Array(8 + headerBytes.byteLength + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);
  out.set(payload, 8 + headerBytes.byteLength);
  return out;
}

test('byotTelemetry: resolveByotBinaryBlob rejects out-of-bounds, reversed, shape-mismatched, and byte-length-mismatched SafeTensors slices', async () => {
  const vals = new Float32Array([1.0, 2.0, 3.0, 4.0]);
  const payload = new Uint8Array(vals.buffer, vals.byteOffset, vals.byteLength);
  const sha = sha256BytesHex(payload);

  // 1. Out-of-bounds relEnd > payload.byteLength
  const oobFile = buildRawSafetensors(
    {
      'layer0.act': {
        dtype: 'F32',
        shape: [4],
        data_offsets: [0, 32],
      },
    },
    payload,
  );
  await assert.rejects(
    () =>
      resolveByotBinaryBlob(
        {
          file: 'oob.safetensors',
          kind: 'safetensors',
          tensorName: 'layer0.act',
          shape: [4],
          byteOffset: 0,
          byteLength: 32,
          sha256: sha,
        },
        new Map([['oob.safetensors', oobFile]]),
      ),
    (err: unknown) => err instanceof ByotTelemetryError && /out of bounds/i.test(err.message),
  );

  // 2. Reversed offsets (relStart > relEnd)
  const reversedFile = buildRawSafetensors(
    {
      'layer0.act': {
        dtype: 'F32',
        shape: [4],
        data_offsets: [16, 0],
      },
    },
    payload,
  );
  await assert.rejects(
    () =>
      resolveByotBinaryBlob(
        {
          file: 'rev.safetensors',
          kind: 'safetensors',
          tensorName: 'layer0.act',
          shape: [4],
          byteOffset: 0,
          byteLength: 16,
          sha256: sha,
        },
        new Map([['rev.safetensors', reversedFile]]),
      ),
    (err: unknown) => err instanceof ByotTelemetryError && /out of bounds/i.test(err.message),
  );

  // 3. entry.shape mismatch with declared blobRef.shape
  const badShapeFile = buildRawSafetensors(
    {
      'layer0.act': {
        dtype: 'F32',
        shape: [2, 2],
        data_offsets: [0, 16],
      },
    },
    payload,
  );
  await assert.rejects(
    () =>
      resolveByotBinaryBlob(
        {
          file: 'shape.safetensors',
          kind: 'safetensors',
          tensorName: 'layer0.act',
          shape: [4],
          byteOffset: 0,
          byteLength: 16,
          sha256: sha,
        },
        new Map([['shape.safetensors', badShapeFile]]),
      ),
    (err: unknown) => err instanceof ByotTelemetryError && /shape/i.test(err.message),
  );

  // 4. dataLen !== elemCount * bytesPerElem (e.g. shape [2] F32 = 8 bytes, but slice is 16 bytes)
  const badElemBytesFile = buildRawSafetensors(
    {
      'layer0.act': {
        dtype: 'F32',
        shape: [2],
        data_offsets: [0, 16],
      },
    },
    payload,
  );
  await assert.rejects(
    () =>
      resolveByotBinaryBlob(
        {
          file: 'len.safetensors',
          kind: 'safetensors',
          tensorName: 'layer0.act',
          shape: [2],
          byteOffset: 0,
          byteLength: 16,
          sha256: sha,
        },
        new Map([['len.safetensors', badElemBytesFile]]),
      ),
    (err: unknown) => err instanceof ByotTelemetryError && /shape element bytes/i.test(err.message),
  );

  // 5. Manifest-level validation rejects safetensors byteLength inconsistent with shape * (4 or 8)
  const invalidManifest = {
    version: 2,
    kind: 'weightlab-byot',
    provenance: {
      checkpoint: {
        configSha256: 'a'.repeat(64),
        shardHashes: { 's0.safetensors': 'b'.repeat(64) },
      },
      dataset: { datasetId: 'wikitext', inputSha256: 'c'.repeat(64) },
    },
    pairedActivations: [
      {
        layerIndex: 0,
        tensorName: 'layer0.act',
        blobRef: {
          file: 'bad.safetensors',
          kind: 'safetensors',
          tensorName: 'layer0.act',
          shape: [4],
          byteOffset: 0,
          byteLength: 12,
          sha256: sha,
        },
      },
    ],
  };
  const checked = validateByotTelemetry(invalidManifest);
  assert.equal(checked.ok, false);
  assert.ok(checked.errors.some((e) => /safetensors shape/i.test(e)));
});

test('byotTelemetry: mergeByotTelemetry refuses to stamp v2 provenance onto unverified v1 records while preserving v1+v1 compatibility', () => {
  const v1A: ByotTelemetryV1 = {
    version: 1,
    kind: 'weightlab-byot',
    source: 'unverified-v1-a',
    hopeF: { layerIndex: 0, expertCount: 2, matrix: [1, 0, 0, 1] },
  };
  const v1B: ByotTelemetryV1 = {
    version: 1,
    kind: 'weightlab-byot',
    source: 'unverified-v1-b',
    reapSaliency: { layerIndex: 0, expertCount: 2, scores: [0.4, 0.6] },
  };
  const v2: ByotTelemetryV2 = {
    version: 2,
    kind: 'weightlab-byot',
    source: 'verified-v2',
    provenance: {
      checkpoint: {
        configSha256: 'a'.repeat(64),
        shardHashes: { 's0.safetensors': 'b'.repeat(64) },
      },
      dataset: { datasetId: 'wikitext', inputSha256: 'c'.repeat(64) },
    },
    hopeF: [{ layerIndex: 1, expertCount: 2, matrix: [1, 0, 0, 1] }],
  };

  // v1 + v1 continues to merge cleanly and remains unverified v1 (no provenance stamped)
  const mergedV1 = mergeByotTelemetry(v1A, v1B);
  assert.equal(mergedV1.merged.version, 1);
  assert.equal('provenance' in mergedV1.merged, false);
  assert.ok(parseByotTelemetry(v1A).version === 1);

  // v2 + v1 and v1 + v2 must fail closed instead of laundering v1 under v2 provenance
  assert.throws(
    () => mergeByotTelemetry(v2, v1A),
    (err: unknown) => err instanceof ByotTelemetryError && /refusing to stamp v2 provenance/i.test(err.message),
  );
  assert.throws(
    () => mergeByotTelemetry(v1A, v2),
    (err: unknown) => err instanceof ByotTelemetryError && /refusing to stamp v2 provenance/i.test(err.message),
  );
});
