import test from 'node:test';
import assert from 'node:assert/strict';
import {
  encodeFloat32ToTensorBytes,
  encodeFloat32ToTensorBytesWithCertificates,
  summarizeQuantCertificates,
} from '../../../src/core/formats/quantCodecs';
import { transformExpertBinarySlice } from '../../../src/engines/moe/moeEngine';
import type { JournalEntry } from '../../../src/core/types';
import { mulberry32 } from '../../../src/core/weightMath';

function seededFloats(len: number, seed: number, scale = 1.0): Float32Array {
  const rng = mulberry32(seed);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = (rng() * 2 - 1) * scale;
  }
  return out;
}

test('JC-1: legacy-shaped JournalEntry (no Phase 5 fields) type-checks and round-trips JSON', () => {
  const legacy: JournalEntry = {
    id: 'je_1_1700000000000',
    seq: 1,
    timestamp: 1700000000000,
    tensorName: 'blk.0.ffn_gate_exps.weight',
    editMode: 'moe_edit',
    summary: 'MoE L0·E0 [gate]: Scaled weights ×1.1',
    affectedCount: 64,
    maxAbsDelta: 0.25,
    hasNonFinite: false,
  };
  assert.equal(legacy.quantCertificates, undefined);
  assert.equal(legacy.quantCertificateSummary, undefined);
  assert.equal(legacy.patchRecords, undefined);

  const parsed = JSON.parse(JSON.stringify(legacy)) as JournalEntry;
  assert.equal(parsed.id, legacy.id);
  assert.equal(parsed.seq, 1);
  assert.equal(parsed.quantCertificateSummary, undefined);
});

test('JC-2: transformExpertBinarySlice returns structured certificates matching summary MSE (NVFP4 & F32)', () => {
  // Block-quantized NVFP4 slice (2 blocks = 128 elements)
  const vals = seededFloats(128, 5101, 2.5);
  const rawNvfp4 = encodeFloat32ToTensorBytes(vals, 'NVFP4');
  const resFast = transformExpertBinarySlice(rawNvfp4, 'NVFP4', [16, 8], { kind: 'scale', factor: 1.35 });

  assert.ok(resFast.certificates && resFast.certificates.length === 2);
  assert.ok(resFast.certificateSummary);
  assert.equal(resFast.certificateSummary.blocks, 2);
  assert.ok(resFast.summary.includes(`cert MSE ${resFast.certificateSummary.mseAgg.toExponential(2)}`));

  // Exhaustive tier reflected in both summary string and structured summary
  const resExh = transformExpertBinarySlice(
    rawNvfp4,
    'NVFP4',
    [16, 8],
    { kind: 'scale', factor: 1.35 },
    { scaleSearch: 'exhaustive' },
  );
  assert.ok(resExh.certificateSummary);
  assert.equal(resExh.certificateSummary.searchTier, 'exhaustive');
  assert.ok(resExh.summary.includes('(exhaustive)'));

  // Scalar F32 slice produces no block certificates
  const rawF32 = encodeFloat32ToTensorBytes(vals, 'F32');
  const resF32 = transformExpertBinarySlice(rawF32, 'F32', [16, 8], { kind: 'scale', factor: 1.1 });
  assert.equal(resF32.certificates, undefined);
  assert.equal(resF32.certificateSummary, undefined);
});

test('JC-3: summarizeQuantCertificates handles empty list, aggregates clips/MSE/maxAbsErr, and preserves metadata', () => {
  assert.equal(summarizeQuantCertificates([]), undefined);
  assert.equal(summarizeQuantCertificates(undefined), undefined);

  // Inject an extreme outlier into a 64-element NVFP4 block to induce clipping or measurable error
  const vals = seededFloats(128, 5103, 0.5);
  vals[0] = 5000.0; // beyond UE4M3 max 448 * 6 = 2688 => guaranteed clip!
  const encoded = encodeFloat32ToTensorBytesWithCertificates(vals, 'NVFP4', { scaleSearch: 'exhaustive' });

  const summary = summarizeQuantCertificates(encoded.certificates, {
    objective: 'hessian',
    adaroundFlips: 7,
  });
  assert.ok(summary);
  assert.equal(summary.blocks, encoded.certificates.length);
  assert.ok(summary.clipCount >= 1, `expected at least 1 clip, got ${summary.clipCount}`);
  assert.ok(summary.mseAgg > 0);
  assert.ok(summary.maxAbsErr > 0);
  assert.equal(summary.searchTier, 'exhaustive');
  assert.equal(summary.objective, 'hessian');
  assert.equal(summary.adaroundFlips, 7);
});
