import assert from 'node:assert/strict';
import test from 'node:test';
import {
  parseStrictFiniteNumber,
  validateBulkOpInputs,
  type BulkOpInputDrafts,
} from '../../../src/core/editing/numericInputValidation';

const baseDrafts: BulkOpInputDrafts = {
  kind: 'scale',
  factor: '1.1',
  delta: '0.01',
  clampMin: '-0.5',
  clampMax: '0.5',
  pruneThresh: '0.05',
  prunePct: '20',
  noiseSigma: '0.02',
  noiseSeed: '42',
  setVal: '0',
};

test('parseStrictFiniteNumber rejects blank, whitespace, non-numeric, and non-finite inputs', () => {
  for (const blank of ['', ' ', '   ', '\t\n']) {
    const res = parseStrictFiniteNumber(blank, 'Cell value');
    assert.equal(res.ok, false, `expected ${JSON.stringify(blank)} to fail`);
    if (!res.ok) assert.match(res.error, /required/i);
  }

  for (const invalid of ['abc', 'NaN', 'nan', 'Infinity', '-Infinity', '+Infinity', '1e400', '-1e400', '1.2.3', '--1']) {
    const res = parseStrictFiniteNumber(invalid, 'Cell value');
    assert.equal(res.ok, false, `expected ${JSON.stringify(invalid)} to fail`);
    if (!res.ok) assert.match(res.error, /finite number/i);
  }
});

test('parseStrictFiniteNumber accepts valid decimals, negative values, zero, and scientific notation', () => {
  const cases: [string, number][] = [
    ['0', 0],
    ['-0', -0],
    ['42', 42],
    ['-3.14159', -3.14159],
    ['  1.25  ', 1.25],
    ['1e-5', 1e-5],
    ['-2.5E+3', -2500],
    ['.5', 0.5],
  ];
  for (const [raw, expected] of cases) {
    const res = parseStrictFiniteNumber(raw);
    assert.equal(res.ok, true, `expected ${JSON.stringify(raw)} to pass`);
    if (res.ok) assert.equal(res.value, expected);
  }
});

test('validateBulkOpInputs rejects empty set value instead of silently zeroing', () => {
  const empty = validateBulkOpInputs({ ...baseDrafts, kind: 'set', setVal: '' });
  assert.equal(empty.ok, false);
  if (!empty.ok) {
    assert.deepEqual(empty.invalidFields, ['setVal']);
    assert.match(empty.error, /required/i);
  }

  const whitespace = validateBulkOpInputs({ ...baseDrafts, kind: 'set', setVal: '   ' });
  assert.equal(whitespace.ok, false);

  const valid = validateBulkOpInputs({ ...baseDrafts, kind: 'set', setVal: '0' });
  assert.deepEqual(valid, { ok: true, op: { kind: 'set', value: 0 } });
});

test('validateBulkOpInputs validates scale and shift', () => {
  const badScale = validateBulkOpInputs({ ...baseDrafts, kind: 'scale', factor: 'Infinity' });
  assert.equal(badScale.ok, false);
  if (!badScale.ok) assert.deepEqual(badScale.invalidFields, ['factor']);

  const okScale = validateBulkOpInputs({ ...baseDrafts, kind: 'scale', factor: '2.5e-1' });
  assert.deepEqual(okScale, { ok: true, op: { kind: 'scale', factor: 0.25 } });

  const badShift = validateBulkOpInputs({ ...baseDrafts, kind: 'shift', delta: 'abc' });
  assert.equal(badShift.ok, false);
  if (!badShift.ok) assert.deepEqual(badShift.invalidFields, ['delta']);

  const okShift = validateBulkOpInputs({ ...baseDrafts, kind: 'shift', delta: '-0.25' });
  assert.deepEqual(okShift, { ok: true, op: { kind: 'shift', delta: -0.25 } });
});

test('validateBulkOpInputs validates clamp min <= max and non-empty bounds', () => {
  const inverted = validateBulkOpInputs({ ...baseDrafts, kind: 'clamp', clampMin: '1', clampMax: '-1' });
  assert.equal(inverted.ok, false);
  if (!inverted.ok) {
    assert.deepEqual(inverted.invalidFields, ['clampMin', 'clampMax']);
    assert.match(inverted.error, /<=|less than or equal/i);
  }

  const missingMax = validateBulkOpInputs({ ...baseDrafts, kind: 'clamp', clampMin: '-1', clampMax: '' });
  assert.equal(missingMax.ok, false);
  if (!missingMax.ok) assert.deepEqual(missingMax.invalidFields, ['clampMax']);

  const equal = validateBulkOpInputs({ ...baseDrafts, kind: 'clamp', clampMin: '0.5', clampMax: '0.5' });
  assert.deepEqual(equal, { ok: true, op: { kind: 'clamp', min: 0.5, max: 0.5 } });

  const ordered = validateBulkOpInputs({ ...baseDrafts, kind: 'clamp', clampMin: '-0.5', clampMax: '0.5' });
  assert.deepEqual(ordered, { ok: true, op: { kind: 'clamp', min: -0.5, max: 0.5 } });
});

test('validateBulkOpInputs validates prune_threshold >= 0', () => {
  const neg = validateBulkOpInputs({ ...baseDrafts, kind: 'prune_threshold', pruneThresh: '-0.01' });
  assert.equal(neg.ok, false);
  if (!neg.ok) assert.deepEqual(neg.invalidFields, ['pruneThresh']);

  const zero = validateBulkOpInputs({ ...baseDrafts, kind: 'prune_threshold', pruneThresh: '0' });
  assert.deepEqual(zero, { ok: true, op: { kind: 'prune_threshold', threshold: 0 } });

  const pos = validateBulkOpInputs({ ...baseDrafts, kind: 'prune_threshold', pruneThresh: '1e-3' });
  assert.deepEqual(pos, { ok: true, op: { kind: 'prune_threshold', threshold: 0.001 } });
});

test('validateBulkOpInputs validates prune_percent strictly in (0, 100)', () => {
  for (const invalid of ['', 'abc', '-5', '0', '100', '105', 'NaN']) {
    const res = validateBulkOpInputs({ ...baseDrafts, kind: 'prune_percent', prunePct: invalid });
    assert.equal(res.ok, false, `expected prune_percent ${JSON.stringify(invalid)} to fail`);
    if (!res.ok) assert.deepEqual(res.invalidFields, ['prunePct']);
  }

  for (const [raw, expected] of [['0.5', 0.5], ['50', 50], ['99.9', 99.9]] as const) {
    const res = validateBulkOpInputs({ ...baseDrafts, kind: 'prune_percent', prunePct: raw });
    assert.deepEqual(res, { ok: true, op: { kind: 'prune_percent', percent: expected } });
  }
});

test('validateBulkOpInputs validates gaussian_noise sigma >= 0 and finite seed', () => {
  const negSigma = validateBulkOpInputs({ ...baseDrafts, kind: 'gaussian_noise', noiseSigma: '-0.1', noiseSeed: '42' });
  assert.equal(negSigma.ok, false);
  if (!negSigma.ok) assert.deepEqual(negSigma.invalidFields, ['noiseSigma']);

  const badSeed = validateBulkOpInputs({ ...baseDrafts, kind: 'gaussian_noise', noiseSigma: '0.02', noiseSeed: '' });
  assert.equal(badSeed.ok, false);
  if (!badSeed.ok) assert.deepEqual(badSeed.invalidFields, ['noiseSeed']);

  const zeroSigma = validateBulkOpInputs({ ...baseDrafts, kind: 'gaussian_noise', noiseSigma: '0', noiseSeed: '7' });
  assert.deepEqual(zeroSigma, { ok: true, op: { kind: 'gaussian_noise', sigma: 0, seed: 7 } });
});
