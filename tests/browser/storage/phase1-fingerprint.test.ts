import assert from 'node:assert/strict';
import test from 'node:test';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  computeLogicalFingerprint,
  computePhysicalFingerprint,
  describeScaleLayout,
  fingerprintDigest,
  layoutDigest,
  LayoutFingerprintInput,
  verifyPhysicalFingerprint,
} from '../../../src/core/storage/layoutFingerprint';
import { extractMoEArchitecture } from '../../../src/engines/moe/moeEngine';
import {
  extractExpertsToMoex,
  parseMoex,
  validateMoexManifestAgainstExpxSchema,
} from '../../../src/core/formats/moexCodec';
import { sha256BytesHex } from '../../../src/core/sha256';
import { TensorRecord } from '../../../src/core/types';

function makeTensorRecord(overrides: Partial<TensorRecord> = {}): TensorRecord {
  return {
    name: 'blk.0.ffn_gate_exps.weight',
    dtype: 'NVFP4',
    ggmlTypeId: 40,
    physicalShape: [64, 16],
    logicalShape: [16, 64],
    elementCount: 1024,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: 576,
    layerIndex: 0,
    role: 'ffn_gate',
    group: 'expert',
    isRawOnly: false,
    ...overrides,
  };
}

test('(a) same tensor with different bytes: same layoutDigest, different contentSha256', () => {
  const input: LayoutFingerprintInput = {
    name: 'blk.0.ffn_gate_exps.weight',
    dtype: 'NVFP4',
    logicalShape: [16, 64],
    role: 'ffn_gate',
    ggmlTypeId: 40,
  };
  const bytesA = new Uint8Array(576).fill(0x11);
  const bytesB = new Uint8Array(576).fill(0x22);

  const physicalA = computePhysicalFingerprint(input, bytesA);
  const physicalB = computePhysicalFingerprint(input, bytesB);

  assert.equal(physicalA.byteLength, 576);
  assert.equal(physicalA.scaleLayout, 'ue4m3-per-16');
  assert.deepEqual(physicalA.blockShape, { blockElements: 64, bytesPerBlock: 36 });
  assert.equal(layoutDigest(physicalA), layoutDigest(physicalB));
  assert.equal(
    layoutDigest(computeLogicalFingerprint(input)),
    layoutDigest(physicalA),
    'logical fingerprint (derived byteLength) must reproduce the physical layout digest',
  );
  assert.notEqual(physicalA.contentSha256, physicalB.contentSha256);
  assert.equal(physicalA.contentSha256, sha256BytesHex(bytesA));
  assert.notEqual(fingerprintDigest(physicalA), fingerprintDigest(physicalB));

  // A TensorRecord is accepted directly as fingerprint input. Its reversed
  // physicalShape ([64,16] vs logical [16,64]) derives gguf-ne storage.
  const fromRecord = computeLogicalFingerprint(makeTensorRecord());
  assert.equal(fromRecord.storageOrder, 'gguf-ne');
  assert.equal(fromRecord.transposeState, 'gguf-ne-reversed');
  assert.deepEqual(
    fromRecord,
    computeLogicalFingerprint({ ...input, storageOrder: 'gguf-ne' }),
  );
  assert.equal(layoutDigest(fromRecord), layoutDigest(computeLogicalFingerprint({ ...input, storageOrder: 'gguf-ne' })));
});

test('(b) transposed shape [8,16] vs [16,8]: different layout digests', () => {
  const base = { name: 'blk.1.ffn_up_exps.weight', dtype: 'F32', role: 'ffn_up' };
  const tall = computeLogicalFingerprint({ ...base, logicalShape: [8, 16] });
  const wide = computeLogicalFingerprint({ ...base, logicalShape: [16, 8] });
  assert.equal(tall.byteLength, wide.byteLength);
  assert.notDeepEqual(tall.logicalShape, wide.logicalShape);
  assert.notEqual(layoutDigest(tall), layoutDigest(wide));
  assert.notEqual(fingerprintDigest(tall), fingerprintDigest(wide));
});

test('describeScaleLayout maps NVFP4/MXFP4 and K-quants, null for plain floats', () => {
  assert.equal(describeScaleLayout('NVFP4'), 'ue4m3-per-16');
  assert.equal(describeScaleLayout('MXFP4'), 'e8m0-per-32');
  assert.equal(describeScaleLayout('nvfp4'), 'ue4m3-per-16');
  assert.equal(describeScaleLayout('Q4_K'), 'f16-scale-min-per-256');
  assert.equal(describeScaleLayout('Q6_K'), 'f16-scale-per-256');
  assert.equal(describeScaleLayout('Q4_0'), 'f16-scale-per-32');
  assert.equal(describeScaleLayout('F32'), null);
  assert.equal(describeScaleLayout('F16'), null);
});

test('(c) real extraction round-trip: fingerprints match recompute, validator passes, tampered digest fails', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const moeArch = extractMoEArchitecture(model);
  assert.ok(moeArch, 'Qwen4-35B-A3B NVFP4 must expose MoE architecture');

  const extracted = await extractExpertsToMoex({
    model,
    moeArch,
    options: { layerIndex: 0, expertIndices: [0], includeRouterRow: true },
  });

  const tensors = extracted.manifest.experts.flatMap((e) => e.tensors);
  assert.ok(tensors.length >= 3, 'expected gate/up/down (+ router) tensors');
  for (const entry of tensors) {
    assert.match(entry.fingerprint ?? '', /^[0-9a-f]{64}$/, `${entry.id}.fingerprint must be 64-hex`);
    assert.ok(entry.layoutFingerprint, `${entry.id} must carry a layoutFingerprint`);
    assert.equal(entry.layoutFingerprint.tensorName, entry.sourceTensorName);
    assert.equal(entry.layoutFingerprint.archRole, entry.role);
    assert.deepEqual(entry.layoutFingerprint.logicalShape, entry.logicalShape);
    assert.equal(entry.layoutFingerprint.byteLength, entry.byteLength);
    assert.equal(
      layoutDigest(entry.layoutFingerprint),
      entry.fingerprint,
      `${entry.id}.fingerprint must equal the recomputed layoutDigest`,
    );
    // NVFP4 expert tensors describe their UE4M3 micro-scale layout.
    if (entry.dtype.toUpperCase() === 'NVFP4') {
      assert.equal(entry.layoutFingerprint.scaleLayout, 'ue4m3-per-16');
    }
  }

  const direct = validateMoexManifestAgainstExpxSchema(extracted.manifest);
  assert.equal(direct.valid, true, direct.errors.join('; '));

  const parsed = await parseMoex(extracted.bytes, extracted.fileName);
  assert.equal(parsed.verification.schemaValid, true, parsed.verification.schemaErrors.join('; '));
  for (const entry of parsed.manifest.experts.flatMap((e) => e.tensors)) {
    assert.ok(entry.fingerprint && entry.layoutFingerprint, `${entry.id} fingerprint must survive parseMoex`);
    assert.equal(layoutDigest(entry.layoutFingerprint), entry.fingerprint);
  }

  // Tampered digest -> validator must fail on that tensor.
  const tampered = JSON.parse(JSON.stringify(extracted.manifest));
  const first = tampered.experts[0].tensors[0];
  first.fingerprint = '0'.repeat(64);
  const tamperedResult = validateMoexManifestAgainstExpxSchema(tampered);
  assert.equal(tamperedResult.valid, false);
  assert.ok(
    tamperedResult.errors.some((e) => e.includes('fingerprint')),
    `expected a fingerprint error, got: ${tamperedResult.errors.join('; ')}`,
  );

  // Tampered layout field (without fixing the digest) must also fail.
  const tamperedLayout = JSON.parse(JSON.stringify(extracted.manifest));
  tamperedLayout.experts[0].tensors[0].layoutFingerprint.transposeState = 'none';
  const tamperedLayoutResult = validateMoexManifestAgainstExpxSchema(tamperedLayout);
  assert.equal(tamperedLayoutResult.valid, false);
});

test('(d) verifyPhysicalFingerprint detects a single-byte flip', () => {
  const input: LayoutFingerprintInput = {
    name: 'blk.2.ffn_down_exps.weight',
    dtype: 'MXFP4',
    logicalShape: [32, 32],
    role: 'ffn_down',
  };
  const raw = new Uint8Array(544).fill(0x5a); // 1024 elems / 32-per-block * 17B
  const fp = computePhysicalFingerprint(input, raw);
  assert.equal(fp.scaleLayout, 'e8m0-per-32');
  assert.equal(fp.byteLength, 544);

  const okResult = verifyPhysicalFingerprint(fp, raw);
  assert.deepEqual(okResult, { ok: true, expected: fp.contentSha256, actual: sha256BytesHex(raw) });

  const flipped = new Uint8Array(raw);
  flipped[17] ^= 0x01;
  const badResult = verifyPhysicalFingerprint(fp, flipped);
  assert.equal(badResult.ok, false);
  assert.equal(badResult.expected, fp.contentSha256);
  assert.equal(badResult.actual, sha256BytesHex(flipped));
  assert.notEqual(badResult.actual, badResult.expected);
});
