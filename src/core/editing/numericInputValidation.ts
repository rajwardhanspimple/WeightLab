import type { BulkOpSpec } from '../weightMath';

export type ParseFiniteResult =
  | { ok: true; value: number }
  | { ok: false; error: string };

export type BulkInputField =
  | 'factor'
  | 'delta'
  | 'clampMin'
  | 'clampMax'
  | 'pruneThresh'
  | 'prunePct'
  | 'noiseSigma'
  | 'noiseSeed'
  | 'setVal';

export interface BulkOpInputDrafts {
  kind: BulkOpSpec['kind'];
  factor: string;
  delta: string;
  clampMin: string;
  clampMax: string;
  pruneThresh: string;
  prunePct: string;
  noiseSigma: string;
  noiseSeed: string;
  setVal: string;
}

export type BulkOpValidationResult =
  | { ok: true; op: BulkOpSpec }
  | { ok: false; error: string; invalidFields: BulkInputField[] };

const fail = (error: string, ...invalidFields: BulkInputField[]): BulkOpValidationResult => ({
  ok: false,
  error,
  invalidFields,
});

/**
 * Strictly parses a finite numeric string.
 * Rejects empty/whitespace strings (which JS `Number("")` coerces to 0),
 * non-numeric text, `NaN`, `Infinity`, and `-Infinity`.
 */
export function parseStrictFiniteNumber(raw: string, fieldLabel = 'Value'): ParseFiniteResult {
  const trimmed = raw.trim();
  if (!trimmed) return { ok: false, error: `${fieldLabel} is required.` };
  const value = Number(trimmed);
  return Number.isFinite(value)
    ? { ok: true, value }
    : { ok: false, error: `${fieldLabel} must be a finite number.` };
}

/**
 * Validates draft string inputs for a Bulk Math Transform operation and returns
 * either a typed `BulkOpSpec` or a concise validation error with invalid field keys.
 */
export function validateBulkOpInputs(d: BulkOpInputDrafts): BulkOpValidationResult {
  if (d.kind === 'scale') {
    const r = parseStrictFiniteNumber(d.factor, 'Scale factor');
    return r.ok ? { ok: true, op: { kind: 'scale', factor: r.value } } : fail(r.error, 'factor');
  }
  if (d.kind === 'shift') {
    const r = parseStrictFiniteNumber(d.delta, 'Additive delta');
    return r.ok ? { ok: true, op: { kind: 'shift', delta: r.value } } : fail(r.error, 'delta');
  }
  if (d.kind === 'clamp') {
    const min = parseStrictFiniteNumber(d.clampMin, 'Clamp min');
    const max = parseStrictFiniteNumber(d.clampMax, 'Clamp max');
    if (!min.ok) return fail(min.error, ...(!max.ok ? (['clampMin', 'clampMax'] as const) : (['clampMin'] as const)));
    if (!max.ok) return fail(max.error, 'clampMax');
    if (min.value > max.value) return fail('Clamp min must be <= max.', 'clampMin', 'clampMax');
    return { ok: true, op: { kind: 'clamp', min: min.value, max: max.value } };
  }
  if (d.kind === 'prune_threshold') {
    const r = parseStrictFiniteNumber(d.pruneThresh, 'Threshold');
    if (!r.ok) return fail(r.error, 'pruneThresh');
    return r.value < 0
      ? fail('Threshold must be >= 0.', 'pruneThresh')
      : { ok: true, op: { kind: 'prune_threshold', threshold: r.value } };
  }
  if (d.kind === 'prune_percent') {
    const r = parseStrictFiniteNumber(d.prunePct, 'Sparsity target');
    if (!r.ok) return fail(r.error, 'prunePct');
    return r.value <= 0 || r.value >= 100
      ? fail('Sparsity target must be between 0 and 100.', 'prunePct')
      : { ok: true, op: { kind: 'prune_percent', percent: r.value } };
  }
  if (d.kind === 'gaussian_noise') {
    const sigma = parseStrictFiniteNumber(d.noiseSigma, 'Sigma');
    const seed = parseStrictFiniteNumber(d.noiseSeed, 'PRNG seed');
    if (!sigma.ok) return fail(sigma.error, ...(!seed.ok ? (['noiseSigma', 'noiseSeed'] as const) : (['noiseSigma'] as const)));
    if (!seed.ok) return fail(seed.error, 'noiseSeed');
    return sigma.value < 0
      ? fail('Sigma must be >= 0.', 'noiseSigma')
      : { ok: true, op: { kind: 'gaussian_noise', sigma: sigma.value, seed: seed.value } };
  }
  const r = parseStrictFiniteNumber(d.setVal, 'Constant value');
  return r.ok ? { ok: true, op: { kind: 'set', value: r.value } } : fail(r.error, 'setVal');
}
