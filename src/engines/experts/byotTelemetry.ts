// BYOT (Bring-Your-Own-Telemetry) ingestion — WP 3.1 / Lane A.
//
// A token-free browser editor cannot compute calibration statistics
// (HOPE F-matrix, REAP saliencies, local-Hessian blocks, imatrix channel
// sums). Users generate them elsewhere (GPU sidecar / llama.cpp CPU) and
// import a small versioned JSON file validated here. Lane B (HOPE solver)
// consumes `hopeF`; Lane D (Procrustes) may consume `pairedActivations`.
//
// Schema notes (deliberate, stable for downstream lanes):
// - Flat envelope (`version` + `kind`), ONE hopeF and ONE reapSaliency per
//   file (singular slots). Multi-layer calibration = multiple files, or a
//   later schema version. Merging two files whose hopeF/reap layers differ
//   fails closed instead of silently discarding a matrix (see merge).
// - Validation is model-agnostic: lengths are checked against the file's
//   own declared `expertCount`/`blockSize`, never against a loaded model.
//   Consumers MUST still match `expertCount` to the target architecture
//   before indexing (the accessors return null on layer/length mismatch).
// - Strict: unknown keys (top-level and nested) are errors, listed by name.
// - Total numeric elements are capped (BYOT_MAX_TOTAL_NUMBERS).

export interface ByotHopeF {
  layerIndex: number;
  expertCount: number;
  /** Row-major E*E interaction matrix F. */
  matrix: number[];
}

export interface ByotReapSaliency {
  layerIndex: number;
  expertCount: number;
  /** Length E, finite, >= 0. */
  scores: number[];
  /** Optional length-E routed-token counts, nonnegative integers. */
  routedCounts?: number[];
}

export interface ByotImatrixEntry {
  tensorName: string;
  /** Per-input-channel sum of squares (llama.cpp imatrix style), finite >= 0, nonempty. */
  channelSumsSq: number[];
}

export interface ByotLocalHessianBlocks {
  tensorName: string;
  blockSize: number;
  /** Each block is blockSize x blockSize, finite and symmetric (Gram). */
  blocks: number[][];
}

export interface ByotPairedActivations {
  tensorName: string;
  /** Rows [tokens][dim]: nonempty, rectangular, finite. */
  samples: number[][];
}

export interface ByotTelemetry {
  version: 1;
  kind: 'weightlab-byot';
  /** Free-form provenance label, e.g. 'llama.cpp imatrix', 'gpu-sidecar'. */
  source?: string;
  /** ISO timestamp if provided. */
  createdAt?: string;
  /** Row-major E*E interaction matrix F (one layer per file). */
  hopeF?: ByotHopeF;
  reapSaliency?: ByotReapSaliency;
  /** One tensor per entry — singular form. */
  imatrix?: ByotImatrixEntry;
  /** Array form for multiple tensors. Tensor names unique across both forms. */
  imatrices?: ByotImatrixEntry[];
  /** Per-block Gram blocks (typically 16x16), flattened rows per block. */
  localHessianBlocks?: ByotLocalHessianBlocks;
  /** Optional rows [tokens][dim] for the Procrustes lane. */
  pairedActivations?: ByotPairedActivations;
}

export interface ByotMergeResult {
  merged: ByotTelemetry;
  /** Layer indices whose base hopeF/reapSaliency was replaced by incoming. Sorted, unique. */
  replacedLayers: number[];
}

export class ByotTelemetryError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ByotTelemetryError';
  }
}

export const BYOT_KIND = 'weightlab-byot' as const;
export const BYOT_VERSION = 1 as const;
/** Cap on declared expertCount for hopeF / reapSaliency (matrix <= 1024^2). */
export const BYOT_MAX_EXPERTS = 1024;
/** Cap on total numeric elements across all payloads (decoded-element budget). */
export const BYOT_MAX_TOTAL_NUMBERS = 4_000_000;
/** Cap on a local-Hessian block dimension. */
export const BYOT_MAX_BLOCK_SIZE = 1024;
/** Relative tolerance for Gram-block symmetry: |a-b| <= tol * max(1,|a|,|b|). */
export const BYOT_SYMMETRY_TOL = 1e-6;

const TOP_LEVEL_KEYS = new Set([
  'version', 'kind', 'source', 'createdAt',
  'hopeF', 'reapSaliency', 'imatrix', 'imatrices', 'localHessianBlocks', 'pairedActivations',
]);
const HOPE_F_KEYS = new Set(['layerIndex', 'expertCount', 'matrix']);
const REAP_KEYS = new Set(['layerIndex', 'expertCount', 'scores', 'routedCounts']);
const IMATRIX_KEYS = new Set(['tensorName', 'channelSumsSq']);
const HESSIAN_KEYS = new Set(['tensorName', 'blockSize', 'blocks']);
const PAIRED_KEYS = new Set(['tensorName', 'samples']);

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function has(o: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(o, key) && o[key] !== undefined;
}

function fmtVal(v: unknown): string {
  if (typeof v === 'string') return JSON.stringify(v);
  if (v === undefined) return 'undefined';
  try {
    const s = JSON.stringify(v);
    return s === undefined ? String(v) : s;
  } catch {
    return String(v);
  }
}

function unknownKeys(o: Record<string, unknown>, allowed: Set<string>, path: string, errors: string[]): void {
  const bad = Object.keys(o).filter((k) => !allowed.has(k)).sort();
  if (bad.length > 0) errors.push(`${path}: unknown key(s): ${bad.join(', ')}`);
}

interface IntSpec { min: number; max?: number }

/** Validates an integer field; returns its value when valid, else undefined (error pushed). */
function checkIntField(
  o: Record<string, unknown>, key: string, path: string, errors: string[], spec: IntSpec,
): number | undefined {
  const v = o[key];
  if (typeof v !== 'number' || !Number.isFinite(v) || !Number.isInteger(v)) {
    errors.push(`${path}.${key}: must be an integer, got ${fmtVal(v)}`);
    return undefined;
  }
  if (v < spec.min) {
    errors.push(`${path}.${key}: must be >= ${spec.min}, got ${v}`);
    return undefined;
  }
  if (spec.max !== undefined && v > spec.max) {
    errors.push(`${path}.${key}: must be <= ${spec.max}, got ${v}`);
    return undefined;
  }
  return v;
}

function checkTensorName(o: Record<string, unknown>, path: string, errors: string[]): string | undefined {
  const v = o.tensorName;
  if (typeof v !== 'string' || v.length === 0) {
    errors.push(`${path}.tensorName: must be a non-empty string, got ${fmtVal(v)}`);
    return undefined;
  }
  return v;
}

interface NumberArraySpec {
  expectedLength?: number;
  minLength?: number;
  nonnegative?: boolean;
  integers?: boolean;
}

/** Validates a numeric array; pushes at most one entry-level error (first violation). */
function checkNumberArray(
  v: unknown, path: string, errors: string[], spec: NumberArraySpec = {},
): void {
  if (!Array.isArray(v)) {
    errors.push(`${path}: must be an array, got ${fmtVal(v)}`);
    return;
  }
  if (spec.expectedLength !== undefined && v.length !== spec.expectedLength) {
    errors.push(`${path}: expected length ${spec.expectedLength}, got ${v.length}`);
  }
  if (spec.minLength !== undefined && v.length < spec.minLength) {
    errors.push(`${path}: must have length >= ${spec.minLength}, got ${v.length}`);
  }
  for (let i = 0; i < v.length; i++) {
    const x = v[i];
    if (typeof x !== 'number' || !Number.isFinite(x)) {
      errors.push(`${path}[${i}]: must be a finite number, got ${fmtVal(x)}`);
      return;
    }
    if (spec.integers && !Number.isInteger(x)) {
      errors.push(`${path}[${i}]: must be an integer, got ${x}`);
      return;
    }
    if (spec.nonnegative && x < 0) {
      errors.push(`${path}[${i}]: must be >= 0, got ${x}`);
      return;
    }
  }
}

function countNumbers(state: { total: number }, v: unknown): void {
  if (Array.isArray(v)) state.total += v.length;
}

/** Validates one imatrix-shaped entry object at `path`; returns its tensorName when valid. */
function checkImatrixEntry(v: unknown, path: string, errors: string[], state: { total: number }): string | undefined {
  if (!isRecord(v)) {
    errors.push(`${path}: must be an object, got ${fmtVal(v)}`);
    return undefined;
  }
  unknownKeys(v, IMATRIX_KEYS, path, errors);
  const name = checkTensorName(v, path, errors);
  countNumbers(state, v.channelSumsSq);
  checkNumberArray(v.channelSumsSq, `${path}.channelSumsSq`, errors, { minLength: 1, nonnegative: true });
  return name;
}

function collectValidation(input: unknown): { errors: string[]; value?: ByotTelemetry } {
  const errors: string[] = [];
  const state = { total: 0 };

  let raw: unknown = input;
  if (typeof raw === 'string') {
    const text = raw.charCodeAt(0) === 0xFEFF ? raw.slice(1) : raw;
    try {
      raw = JSON.parse(text);
    } catch (e) {
      return { errors: [`input: invalid JSON (${(e as Error).message})`] };
    }
  }
  if (!isRecord(raw)) {
    return { errors: [`input: must be an object (BYOT telemetry envelope), got ${fmtVal(raw)}`] };
  }

  const unknownTop = Object.keys(raw).filter((k) => !TOP_LEVEL_KEYS.has(k)).sort();
  if (unknownTop.length > 0) errors.push(`unknown top-level key(s): ${unknownTop.join(', ')}`);

  if (raw.version !== BYOT_VERSION) {
    errors.push(`version: must be 1, got ${fmtVal(raw.version)}`);
  }
  if (raw.kind !== BYOT_KIND) {
    errors.push(`kind: must be ${JSON.stringify(BYOT_KIND)}, got ${fmtVal(raw.kind)}`);
  }
  if (has(raw, 'source') && typeof raw.source !== 'string') {
    errors.push(`source: must be a string, got ${fmtVal(raw.source)}`);
  }
  if (has(raw, 'createdAt')) {
    const c = raw.createdAt;
    if (typeof c !== 'string' || !/^\d{4}-\d{2}-\d{2}/.test(c) || Number.isNaN(Date.parse(c))) {
      errors.push(`createdAt: must be an ISO-8601 timestamp string, got ${fmtVal(c)}`);
    }
  }

  // hopeF
  if (has(raw, 'hopeF')) {
    const h = raw.hopeF;
    if (!isRecord(h)) {
      errors.push(`hopeF: must be an object, got ${fmtVal(h)}`);
    } else {
      unknownKeys(h, HOPE_F_KEYS, 'hopeF', errors);
      checkIntField(h, 'layerIndex', 'hopeF', errors, { min: 0 });
      const e = checkIntField(h, 'expertCount', 'hopeF', errors, { min: 2, max: BYOT_MAX_EXPERTS });
      countNumbers(state, h.matrix);
      checkNumberArray(h.matrix, 'hopeF.matrix', errors, {
        expectedLength: e !== undefined ? e * e : undefined,
      });
    }
  }

  // reapSaliency
  if (has(raw, 'reapSaliency')) {
    const r = raw.reapSaliency;
    if (!isRecord(r)) {
      errors.push(`reapSaliency: must be an object, got ${fmtVal(r)}`);
    } else {
      unknownKeys(r, REAP_KEYS, 'reapSaliency', errors);
      checkIntField(r, 'layerIndex', 'reapSaliency', errors, { min: 0 });
      const e = checkIntField(r, 'expertCount', 'reapSaliency', errors, { min: 1, max: BYOT_MAX_EXPERTS });
      countNumbers(state, r.scores);
      checkNumberArray(r.scores, 'reapSaliency.scores', errors, {
        expectedLength: e,
        nonnegative: true,
      });
      if (has(r, 'routedCounts')) {
        countNumbers(state, r.routedCounts);
        checkNumberArray(r.routedCounts, 'reapSaliency.routedCounts', errors, {
          expectedLength: e,
          nonnegative: true,
          integers: true,
        });
      }
    }
  }

  // imatrix (singular) + imatrices (array); tensor names unique across both.
  const imatrixNames: string[] = [];
  if (has(raw, 'imatrix')) {
    const name = checkImatrixEntry(raw.imatrix, 'imatrix', errors, state);
    if (name !== undefined) imatrixNames.push(name);
  }
  if (has(raw, 'imatrices')) {
    const list = raw.imatrices;
    if (!Array.isArray(list)) {
      errors.push(`imatrices: must be an array, got ${fmtVal(list)}`);
    } else {
      list.forEach((entry, i) => {
        const name = checkImatrixEntry(entry, `imatrices[${i}]`, errors, state);
        if (name !== undefined) imatrixNames.push(name);
      });
    }
  }
  const dupName = imatrixNames.find((n, i) => imatrixNames.indexOf(n) !== i);
  if (dupName !== undefined) {
    errors.push(`imatrix: duplicate tensorName ${JSON.stringify(dupName)} (names must be unique across imatrix/imatrices)`);
  }

  // localHessianBlocks
  if (has(raw, 'localHessianBlocks')) {
    const hb = raw.localHessianBlocks;
    if (!isRecord(hb)) {
      errors.push(`localHessianBlocks: must be an object, got ${fmtVal(hb)}`);
    } else {
      unknownKeys(hb, HESSIAN_KEYS, 'localHessianBlocks', errors);
      checkTensorName(hb, 'localHessianBlocks', errors);
      const bs = checkIntField(hb, 'blockSize', 'localHessianBlocks', errors, { min: 1, max: BYOT_MAX_BLOCK_SIZE });
      const blocks = hb.blocks;
      if (!Array.isArray(blocks)) {
        errors.push(`localHessianBlocks.blocks: must be an array, got ${fmtVal(blocks)}`);
      } else {
        if (blocks.length < 1) {
          errors.push(`localHessianBlocks.blocks: must have length >= 1, got ${blocks.length}`);
        }
        let symmetryReported = false;
        blocks.forEach((block, bi) => {
          countNumbers(state, block);
          const path = `localHessianBlocks.blocks[${bi}]`;
          checkNumberArray(block, path, errors, { expectedLength: bs !== undefined ? bs * bs : undefined });
          if (bs === undefined || !Array.isArray(block) || block.length !== bs * bs) return;
          // Symmetry within relative tolerance; entries already finite-checked above.
          for (let i = 0; i < bs && !symmetryReported; i++) {
            for (let j = i + 1; j < bs; j++) {
              const a = block[i * bs + j] as number;
              const b = block[j * bs + i] as number;
              if (typeof a !== 'number' || typeof b !== 'number') continue;
              const tol = BYOT_SYMMETRY_TOL * Math.max(1, Math.abs(a), Math.abs(b));
              if (Math.abs(a - b) > tol) {
                errors.push(
                  `localHessianBlocks.blocks[${bi}]: asymmetric at (${i},${j}) vs (${j},${i}): ${a} vs ${b} exceeds symmetry tolerance ${tol}`,
                );
                symmetryReported = true;
                break;
              }
            }
          }
        });
      }
    }
  }

  // pairedActivations
  if (has(raw, 'pairedActivations')) {
    const p = raw.pairedActivations;
    if (!isRecord(p)) {
      errors.push(`pairedActivations: must be an object, got ${fmtVal(p)}`);
    } else {
      unknownKeys(p, PAIRED_KEYS, 'pairedActivations', errors);
      checkTensorName(p, 'pairedActivations', errors);
      const samples = p.samples;
      if (!Array.isArray(samples)) {
        errors.push(`pairedActivations.samples: must be an array, got ${fmtVal(samples)}`);
      } else {
        if (samples.length < 1) {
          errors.push(`pairedActivations.samples: must be non-empty, got ${samples.length}`);
        }
        let width: number | undefined;
        let structuralReported = false;
        samples.forEach((row, ri) => {
          countNumbers(state, row);
          const path = `pairedActivations.samples[${ri}]`;
          if (!Array.isArray(row)) {
            if (!structuralReported) {
              errors.push(`${path}: must be an array, got ${fmtVal(row)}`);
              structuralReported = true;
            }
            return;
          }
          if (row.length < 1) {
            if (!structuralReported) {
              errors.push(`${path}: must be a non-empty array`);
              structuralReported = true;
            }
            return;
          }
          if (width === undefined) {
            width = row.length;
          } else if (row.length !== width && !structuralReported) {
            errors.push(`${path}: expected length ${width} (rectangular samples), got ${row.length}`);
            structuralReported = true;
          }
          checkNumberArray(row, path, errors);
        });
      }
    }
  }

  if (state.total > BYOT_MAX_TOTAL_NUMBERS) {
    errors.push(`input: total numeric elements ${state.total} exceeds cap ${BYOT_MAX_TOTAL_NUMBERS}`);
  }

  if (errors.length > 0) return { errors };
  return { errors, value: normalizeCopied(raw) };
}

/** Deep-copies an already-valid envelope into canonical key order. Assumes validated. */
function normalizeCopied(raw: Record<string, unknown>): ByotTelemetry {
  const numArr = (v: unknown): number[] => [...(v as number[])];
  const out: ByotTelemetry = { version: BYOT_VERSION, kind: BYOT_KIND };
  if (has(raw, 'source')) out.source = raw.source as string;
  if (has(raw, 'createdAt')) out.createdAt = raw.createdAt as string;
  if (has(raw, 'hopeF')) {
    const h = raw.hopeF as Record<string, unknown>;
    out.hopeF = {
      layerIndex: h.layerIndex as number,
      expertCount: h.expertCount as number,
      matrix: numArr(h.matrix),
    };
  }
  if (has(raw, 'reapSaliency')) {
    const r = raw.reapSaliency as Record<string, unknown>;
    out.reapSaliency = {
      layerIndex: r.layerIndex as number,
      expertCount: r.expertCount as number,
      scores: numArr(r.scores),
      ...(has(r, 'routedCounts') ? { routedCounts: numArr(r.routedCounts) } : {}),
    };
  }
  const copyImatrix = (v: unknown): ByotImatrixEntry => {
    const e = v as Record<string, unknown>;
    return { tensorName: e.tensorName as string, channelSumsSq: numArr(e.channelSumsSq) };
  };
  if (has(raw, 'imatrix')) out.imatrix = copyImatrix(raw.imatrix);
  if (has(raw, 'imatrices')) out.imatrices = (raw.imatrices as unknown[]).map(copyImatrix);
  if (has(raw, 'localHessianBlocks')) {
    const hb = raw.localHessianBlocks as Record<string, unknown>;
    out.localHessianBlocks = {
      tensorName: hb.tensorName as string,
      blockSize: hb.blockSize as number,
      blocks: (hb.blocks as unknown[][]).map((b) => numArr(b)),
    };
  }
  if (has(raw, 'pairedActivations')) {
    const p = raw.pairedActivations as Record<string, unknown>;
    out.pairedActivations = {
      tensorName: p.tensorName as string,
      samples: (p.samples as unknown[][]).map((row) => numArr(row)),
    };
  }
  return out;
}

/**
 * Parses and strictly validates BYOT telemetry from an object or JSON string.
 * Returns a deep-copied, normalized envelope (mutating the input afterwards
 * cannot affect the result). Throws ByotTelemetryError with precise messages.
 */
export function parseByotTelemetry(input: unknown): ByotTelemetry {
  let result: { errors: string[]; value?: ByotTelemetry };
  try {
    result = collectValidation(input);
  } catch (e) {
    throw new ByotTelemetryError(`input: ${(e as Error).message}`);
  }
  if (result.errors.length > 0 || result.value === undefined) {
    throw new ByotTelemetryError(result.errors.join('; '));
  }
  return result.value;
}

/** Non-throwing twin of parseByotTelemetry: collects all validation errors. */
export function validateByotTelemetry(input: unknown): { ok: boolean; errors: string[]; value?: ByotTelemetry } {
  try {
    const { errors, value } = collectValidation(input);
    if (errors.length > 0) return { ok: false, errors };
    return { ok: true, errors, value };
  } catch (e) {
    return { ok: false, errors: [`input: ${(e as Error).message}`] };
  }
}

/**
 * Returns a COPY of the HOPE F matrix (length E*E, Float64Array) for
 * `layerIndex`, or null when absent / layer mismatch / length inconsistent
 * with the declared expertCount. Mutating the result never affects `t`.
 * Precondition: `t` came from parseByotTelemetry / validateByotTelemetry.
 */
export function byotHopeMatrixForLayer(t: ByotTelemetry, layerIndex: number): Float64Array | null {
  const h = t.hopeF;
  if (!h || h.layerIndex !== layerIndex) return null;
  if (h.matrix.length !== h.expertCount * h.expertCount) return null;
  return Float64Array.from(h.matrix);
}

/**
 * Returns COPIES of REAP scores (and routedCounts when present and
 * length-consistent) for `layerIndex`, or null when absent / mismatch.
 */
export function byotReapForLayer(
  t: ByotTelemetry, layerIndex: number,
): { scores: Float64Array; routedCounts?: Float64Array } | null {
  const r = t.reapSaliency;
  if (!r || r.layerIndex !== layerIndex) return null;
  if (r.scores.length !== r.expertCount) return null;
  const out: { scores: Float64Array; routedCounts?: Float64Array } = {
    scores: Float64Array.from(r.scores),
  };
  if (r.routedCounts !== undefined && r.routedCounts.length === r.expertCount) {
    out.routedCounts = Float64Array.from(r.routedCounts);
  }
  return out;
}

/**
 * Returns a COPY of the per-channel sums-of-squares for `tensorName`,
 * searching the singular `imatrix` first, then `imatrices`. Null when absent.
 */
export function byotImatrixForTensor(t: ByotTelemetry, tensorName: string): Float64Array | null {
  if (t.imatrix && t.imatrix.tensorName === tensorName) {
    return Float64Array.from(t.imatrix.channelSumsSq);
  }
  const entry = t.imatrices?.find((e) => e.tensorName === tensorName);
  return entry ? Float64Array.from(entry.channelSumsSq) : null;
}

/**
 * Serializes to deterministic JSON: canonical (fixed) key order at every
 * level, compact separators. Throws ByotTelemetryError if `t` is invalid.
 * parseByotTelemetry(serializeByotTelemetry(t)) deep-equals `t`.
 */
export function serializeByotTelemetry(t: ByotTelemetry): string {
  const checked = validateByotTelemetry(t);
  if (!checked.ok || checked.value === undefined) {
    throw new ByotTelemetryError(checked.errors.join('; '));
  }
  const v = checked.value;
  const ordered: Record<string, unknown> = { version: v.version, kind: v.kind };
  if (v.source !== undefined) ordered.source = v.source;
  if (v.createdAt !== undefined) ordered.createdAt = v.createdAt;
  if (v.hopeF !== undefined) {
    ordered.hopeF = {
      layerIndex: v.hopeF.layerIndex,
      expertCount: v.hopeF.expertCount,
      matrix: v.hopeF.matrix,
    };
  }
  if (v.reapSaliency !== undefined) {
    const reap: Record<string, unknown> = {
      layerIndex: v.reapSaliency.layerIndex,
      expertCount: v.reapSaliency.expertCount,
      scores: v.reapSaliency.scores,
    };
    if (v.reapSaliency.routedCounts !== undefined) reap.routedCounts = v.reapSaliency.routedCounts;
    ordered.reapSaliency = reap;
  }
  if (v.imatrix !== undefined) {
    ordered.imatrix = { tensorName: v.imatrix.tensorName, channelSumsSq: v.imatrix.channelSumsSq };
  }
  if (v.imatrices !== undefined) {
    ordered.imatrices = v.imatrices.map((e) => ({ tensorName: e.tensorName, channelSumsSq: e.channelSumsSq }));
  }
  if (v.localHessianBlocks !== undefined) {
    ordered.localHessianBlocks = {
      tensorName: v.localHessianBlocks.tensorName,
      blockSize: v.localHessianBlocks.blockSize,
      blocks: v.localHessianBlocks.blocks,
    };
  }
  if (v.pairedActivations !== undefined) {
    ordered.pairedActivations = {
      tensorName: v.pairedActivations.tensorName,
      samples: v.pairedActivations.samples,
    };
  }
  return JSON.stringify(ordered);
}

/**
 * Merges `incoming` onto `base` (both validated; fresh deep copies are made,
 * inputs are never mutated or aliased).
 *
 * - Same-layer hopeF / reapSaliency: incoming REPLACES base wholesale
 *   (never blended); the layer index is reported in `replacedLayers`.
 * - Differing-layer hopeF / reapSaliency present on both sides: throws
 *   ByotTelemetryError — v1 carries one such payload per file, and silently
 *   dropping either matrix would corrupt downstream solves.
 * - imatrices merge by tensorName (incoming replaces same-name entries);
 *   the singular `imatrix` slot is incoming's when present, else base's
 *   unless an incoming list entry supersedes it by name.
 * - Remaining fields: incoming wins when present, else base is kept.
 */
export function mergeByotTelemetry(base: ByotTelemetry, incoming: ByotTelemetry): ByotMergeResult {
  const bChecked = validateByotTelemetry(base);
  if (!bChecked.ok || bChecked.value === undefined) {
    throw new ByotTelemetryError(`mergeByotTelemetry: base invalid: ${bChecked.errors.join('; ')}`);
  }
  const iChecked = validateByotTelemetry(incoming);
  if (!iChecked.ok || iChecked.value === undefined) {
    throw new ByotTelemetryError(`mergeByotTelemetry: incoming invalid: ${iChecked.errors.join('; ')}`);
  }
  const b = bChecked.value;
  const inc = iChecked.value;

  const replaced = new Set<number>();
  if (b.hopeF && inc.hopeF) {
    if (b.hopeF.layerIndex !== inc.hopeF.layerIndex) {
      throw new ByotTelemetryError(
        `mergeByotTelemetry: hopeF layerIndex conflict (base ${b.hopeF.layerIndex} vs incoming ${inc.hopeF.layerIndex}); ` +
        'BYOT v1 carries one hopeF per file — merge same-layer telemetry only',
      );
    }
    replaced.add(b.hopeF.layerIndex);
  }
  if (b.reapSaliency && inc.reapSaliency) {
    if (b.reapSaliency.layerIndex !== inc.reapSaliency.layerIndex) {
      throw new ByotTelemetryError(
        `mergeByotTelemetry: reapSaliency layerIndex conflict (base ${b.reapSaliency.layerIndex} vs incoming ${inc.reapSaliency.layerIndex}); ` +
        'BYOT v1 carries one reapSaliency per file — merge same-layer telemetry only',
      );
    }
    replaced.add(b.reapSaliency.layerIndex);
  }

  const merged: ByotTelemetry = { version: BYOT_VERSION, kind: BYOT_KIND };
  const source = inc.source ?? b.source;
  if (source !== undefined) merged.source = source;
  const createdAt = inc.createdAt ?? b.createdAt;
  if (createdAt !== undefined) merged.createdAt = createdAt;

  const hopeF = inc.hopeF ?? b.hopeF;
  if (hopeF !== undefined) merged.hopeF = hopeF;
  const reapSaliency = inc.reapSaliency ?? b.reapSaliency;
  if (reapSaliency !== undefined) merged.reapSaliency = reapSaliency;

  // Imatrix slots: keep tensor names unique across singular + list forms.
  let mergedImatrix = inc.imatrix ?? b.imatrix;
  let mergedList: ByotImatrixEntry[] = b.imatrices ? [...b.imatrices] : [];
  if (inc.imatrix) {
    mergedList = mergedList.filter((e) => e.tensorName !== inc.imatrix!.tensorName);
  }
  for (const entry of inc.imatrices ?? []) {
    const idx = mergedList.findIndex((e) => e.tensorName === entry.tensorName);
    if (idx >= 0) mergedList[idx] = entry;
    else mergedList.push(entry);
  }
  if (!inc.imatrix && b.imatrix && (inc.imatrices ?? []).some((e) => e.tensorName === b.imatrix!.tensorName)) {
    mergedImatrix = undefined;
  }
  if (mergedImatrix !== undefined) merged.imatrix = mergedImatrix;
  if (b.imatrices !== undefined || inc.imatrices !== undefined) merged.imatrices = mergedList;

  const localHessianBlocks = inc.localHessianBlocks ?? b.localHessianBlocks;
  if (localHessianBlocks !== undefined) merged.localHessianBlocks = localHessianBlocks;
  const pairedActivations = inc.pairedActivations ?? b.pairedActivations;
  if (pairedActivations !== undefined) merged.pairedActivations = pairedActivations;

  return { merged, replacedLayers: [...replaced].sort((x, y) => x - y) };
}
