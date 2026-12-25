// BYOT (Bring-Your-Own-Telemetry) ingestion — v1 (single-layer) & v2 (multi-layer + binary sidecar).
//
// A token-free browser editor cannot run 35B forward passes to compute calibration
// statistics (HOPE F-matrix, REAP saliencies, local-Hessian blocks, imatrix channel
// sums, or real token pairedActivations). Users generate them via the local
// evaluation sidecar (PyTorch/Transformers or llama.cpp) and import either:
//   - BYOT v1 (`version: 1`): single-layer flat JSON envelope (<= 4,000,000 inline numbers).
//   - BYOT v2 (`version: 2`): multi-layer JSON manifest with SHA-256 checkpoint & dataset
//     provenance, per-layer arrays, chunked streaming import, and binary typed-array
//     sidecar blobs (`f32le`, `f64le`, `safetensors`) that scale past 40+ layers safely.

import { sha256BytesHex } from './sha256';
import type { ByteSliceSource } from './types';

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

export type ByotBinaryBlobKind = 'f32le' | 'f64le' | 'safetensors';

export interface ByotBinaryBlobRef {
  kind: ByotBinaryBlobKind;
  /** Relative filename inside the sidecar bundle (no path traversal). */
  file: string;
  /** Required when kind === 'safetensors'. */
  tensorName?: string;
  byteOffset: number;
  byteLength: number;
  shape: number[];
  /** 64-char lowercase hex SHA-256 of the referenced byte range (or tensor payload). */
  sha256: string;
}

export interface ByotSidecarFileEntry {
  file: string;
  kind: ByotBinaryBlobKind;
  byteLength: number;
  sha256: string;
}

export interface ByotExpertActivationMetric {
  expertIndex: number;
  routedTokens: number;
  meanOutputRms: number;
  baseOutputRms: number;
  cosineSimilarity: number;
  klForward: number;
  klReverse: number;
  jsDivergence: number;
  baseHist?: number[];
  expertHist?: number[];
}

export interface ByotPairedActivationsV2 {
  layerIndex: number;
  tensorName: string;
  expertIndex?: number;
  /** Inline [tokens][dim] activation matrix (optional when blobRef or expertMetrics is provided). */
  samples?: number[][];
  /** Optional inline baseline [tokens][dim] activations for paired drift scoring. */
  baselineSamples?: number[][];
  /** Binary typed-array sidecar reference for candidate/active activations. */
  blobRef?: ByotBinaryBlobRef;
  /** Binary typed-array sidecar reference for baseline activations. */
  baselineBlobRef?: ByotBinaryBlobRef;
  /** Optional pre-aggregated per-expert authentic activation metrics for fast multi-layer rendering. */
  expertMetrics?: ByotExpertActivationMetric[];
}

export interface ByotCheckpointProvenance {
  checkpointId?: string;
  configSha256: string;
  shardIndexSha256?: string;
  shardHashes: Record<string, string>;
}

export interface ByotDatasetProvenance {
  datasetId: string;
  inputSha256: string;
  tokenCount?: number;
  sampleCount?: number;
}

export interface ByotProvenance {
  checkpoint: ByotCheckpointProvenance;
  dataset: ByotDatasetProvenance;
  baselineCheckpoint?: ByotCheckpointProvenance;
  runtime?: string;
}

export interface ByotTelemetryV1 {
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

export interface ByotTelemetryV2 {
  version: 2;
  kind: 'weightlab-byot';
  source?: string;
  createdAt?: string;
  provenance: ByotProvenance;
  hopeF?: ByotHopeF[];
  reapSaliency?: ByotReapSaliency[];
  imatrices?: ByotImatrixEntry[];
  localHessianBlocks?: ByotLocalHessianBlocks[];
  pairedActivations?: ByotPairedActivationsV2[];
  sidecarFiles?: ByotSidecarFileEntry[];
}

export type ByotTelemetry = ByotTelemetryV1 | ByotTelemetryV2;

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
export const BYOT_V2_VERSION = 2 as const;
/** Cap on declared expertCount for hopeF / reapSaliency (matrix <= 1024^2). */
export const BYOT_MAX_EXPERTS = 1024;
/** Cap on total inline numeric elements for BYOT v1 JSON files. */
export const BYOT_MAX_TOTAL_NUMBERS = 4_000_000;
/** Higher inline JSON cap for BYOT v2 (binary sidecar blobs are unbounded by this JSON cap). */
export const BYOT_V2_MAX_INLINE_NUMBERS = 64_000_000;
/** Cap on a local-Hessian block dimension. */
export const BYOT_MAX_BLOCK_SIZE = 1024;
/** Relative tolerance for Gram-block symmetry: |a-b| <= tol * max(1,|a|,|b|). */
export const BYOT_SYMMETRY_TOL = 1e-6;

const SHA256_RE = /^[0-9a-f]{64}$/;

const V1_TOP_LEVEL_KEYS = new Set([
  'version', 'kind', 'source', 'createdAt',
  'hopeF', 'reapSaliency', 'imatrix', 'imatrices', 'localHessianBlocks', 'pairedActivations',
]);
const V2_TOP_LEVEL_KEYS = new Set([
  'version', 'kind', 'source', 'createdAt', 'provenance',
  'hopeF', 'reapSaliency', 'imatrices', 'localHessianBlocks', 'pairedActivations', 'sidecarFiles',
]);
const PROVENANCE_KEYS = new Set(['checkpoint', 'baselineCheckpoint', 'dataset', 'runtime']);
const CHECKPOINT_PROV_KEYS = new Set(['checkpointId', 'configSha256', 'shardIndexSha256', 'shardHashes']);
const DATASET_PROV_KEYS = new Set(['datasetId', 'inputSha256', 'tokenCount', 'sampleCount']);
const HOPE_F_KEYS = new Set(['layerIndex', 'expertCount', 'matrix']);
const REAP_KEYS = new Set(['layerIndex', 'expertCount', 'scores', 'routedCounts']);
const IMATRIX_KEYS = new Set(['tensorName', 'channelSumsSq']);
const HESSIAN_KEYS = new Set(['tensorName', 'blockSize', 'blocks']);
const PAIRED_V1_KEYS = new Set(['tensorName', 'samples']);
const PAIRED_V2_KEYS = new Set([
  'layerIndex', 'tensorName', 'expertIndex',
  'samples', 'baselineSamples', 'blobRef', 'baselineBlobRef', 'expertMetrics',
]);
const BLOB_REF_KEYS = new Set(['kind', 'file', 'tensorName', 'byteOffset', 'byteLength', 'shape', 'sha256']);
const SIDECAR_FILE_KEYS = new Set(['file', 'kind', 'byteLength', 'sha256']);
const EXPERT_METRIC_KEYS = new Set([
  'expertIndex', 'routedTokens', 'meanOutputRms', 'baseOutputRms',
  'cosineSimilarity', 'klForward', 'klReverse', 'jsDivergence', 'baseHist', 'expertHist',
]);
const BLOB_KINDS = new Set<ByotBinaryBlobKind>(['f32le', 'f64le', 'safetensors']);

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

function isSafeRelativeFile(file: unknown): file is string {
  if (typeof file !== 'string' || file.length === 0 || file.length > 260) return false;
  if (file.startsWith('/') || file.startsWith('\\') || file.includes('\0')) return false;
  const parts = file.split(/[\\/]/);
  return !parts.some((p) => p === '..' || p === '');
}

function checkSha256(v: unknown, path: string, errors: string[]): string | undefined {
  if (typeof v !== 'string' || !SHA256_RE.test(v)) {
    errors.push(`${path}: must be a 64-character lowercase hex SHA-256 digest, got ${fmtVal(v)}`);
    return undefined;
  }
  return v;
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

function checkFiniteField(
  o: Record<string, unknown>, key: string, path: string, errors: string[],
  spec: { min?: number; max?: number } = {},
): number | undefined {
  const v = o[key];
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    errors.push(`${path}.${key}: must be a finite number, got ${fmtVal(v)}`);
    return undefined;
  }
  if (spec.min !== undefined && v < spec.min) {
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

function checkHopeFEntry(v: unknown, path: string, errors: string[], state: { total: number }): number | undefined {
  if (!isRecord(v)) {
    errors.push(`${path}: must be an object, got ${fmtVal(v)}`);
    return undefined;
  }
  unknownKeys(v, HOPE_F_KEYS, path, errors);
  const layerIdx = checkIntField(v, 'layerIndex', path, errors, { min: 0 });
  const e = checkIntField(v, 'expertCount', path, errors, { min: 2, max: BYOT_MAX_EXPERTS });
  countNumbers(state, v.matrix);
  checkNumberArray(v.matrix, `${path}.matrix`, errors, {
    expectedLength: e !== undefined ? e * e : undefined,
  });
  return layerIdx;
}

function checkReapEntry(v: unknown, path: string, errors: string[], state: { total: number }): number | undefined {
  if (!isRecord(v)) {
    errors.push(`${path}: must be an object, got ${fmtVal(v)}`);
    return undefined;
  }
  unknownKeys(v, REAP_KEYS, path, errors);
  const layerIdx = checkIntField(v, 'layerIndex', path, errors, { min: 0 });
  const e = checkIntField(v, 'expertCount', path, errors, { min: 1, max: BYOT_MAX_EXPERTS });
  countNumbers(state, v.scores);
  checkNumberArray(v.scores, `${path}.scores`, errors, {
    expectedLength: e,
    nonnegative: true,
  });
  if (has(v, 'routedCounts')) {
    countNumbers(state, v.routedCounts);
    checkNumberArray(v.routedCounts, `${path}.routedCounts`, errors, {
      expectedLength: e,
      nonnegative: true,
      integers: true,
    });
  }
  return layerIdx;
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

function checkHessianEntry(v: unknown, path: string, errors: string[], state: { total: number }): string | undefined {
  if (!isRecord(v)) {
    errors.push(`${path}: must be an object, got ${fmtVal(v)}`);
    return undefined;
  }
  unknownKeys(v, HESSIAN_KEYS, path, errors);
  const name = checkTensorName(v, path, errors);
  const bs = checkIntField(v, 'blockSize', path, errors, { min: 1, max: BYOT_MAX_BLOCK_SIZE });
  const blocks = v.blocks;
  if (!Array.isArray(blocks)) {
    errors.push(`${path}.blocks: must be an array, got ${fmtVal(blocks)}`);
  } else {
    if (blocks.length < 1) {
      errors.push(`${path}.blocks: must have length >= 1, got ${blocks.length}`);
    }
    let symmetryReported = false;
    blocks.forEach((block, bi) => {
      countNumbers(state, block);
      const bPath = `${path}.blocks[${bi}]`;
      checkNumberArray(block, bPath, errors, { expectedLength: bs !== undefined ? bs * bs : undefined });
      if (bs === undefined || !Array.isArray(block) || block.length !== bs * bs) return;
      for (let i = 0; i < bs && !symmetryReported; i++) {
        for (let j = i + 1; j < bs; j++) {
          const a = block[i * bs + j] as number;
          const b = block[j * bs + i] as number;
          if (typeof a !== 'number' || typeof b !== 'number') continue;
          const tol = BYOT_SYMMETRY_TOL * Math.max(1, Math.abs(a), Math.abs(b));
          if (Math.abs(a - b) > tol) {
            errors.push(
              `${path}.blocks[${bi}]: asymmetric at (${i},${j}) vs (${j},${i}): ${a} vs ${b} exceeds symmetry tolerance ${tol}`,
            );
            symmetryReported = true;
            break;
          }
        }
      }
    });
  }
  return name;
}

function checkSampleMatrix(samples: unknown, path: string, errors: string[], state: { total: number }): void {
  if (!Array.isArray(samples)) {
    errors.push(`${path}: must be an array, got ${fmtVal(samples)}`);
    return;
  }
  if (samples.length < 1) {
    errors.push(`${path}: must be non-empty, got ${samples.length}`);
    return;
  }
  let width: number | undefined;
  let structuralReported = false;
  samples.forEach((row, ri) => {
    countNumbers(state, row);
    const rPath = `${path}[${ri}]`;
    if (!Array.isArray(row)) {
      if (!structuralReported) {
        errors.push(`${rPath}: must be an array, got ${fmtVal(row)}`);
        structuralReported = true;
      }
      return;
    }
    if (row.length < 1) {
      if (!structuralReported) {
        errors.push(`${rPath}: must be a non-empty array`);
        structuralReported = true;
      }
      return;
    }
    if (width === undefined) {
      width = row.length;
    } else if (row.length !== width && !structuralReported) {
      errors.push(`${rPath}: expected length ${width} (rectangular samples), got ${row.length}`);
      structuralReported = true;
    }
    checkNumberArray(row, rPath, errors);
  });
}

function checkBlobRef(v: unknown, path: string, errors: string[]): void {
  if (!isRecord(v)) {
    errors.push(`${path}: must be an object, got ${fmtVal(v)}`);
    return;
  }
  unknownKeys(v, BLOB_REF_KEYS, path, errors);
  if (typeof v.kind !== 'string' || !BLOB_KINDS.has(v.kind as ByotBinaryBlobKind)) {
    errors.push(`${path}.kind: must be one of f32le, f64le, safetensors, got ${fmtVal(v.kind)}`);
  }
  if (!isSafeRelativeFile(v.file)) {
    errors.push(`${path}.file: must be a safe relative filename, got ${fmtVal(v.file)}`);
  }
  if (v.kind === 'safetensors' && (typeof v.tensorName !== 'string' || v.tensorName.length === 0)) {
    errors.push(`${path}.tensorName: required non-empty string when kind is "safetensors"`);
  } else if (has(v, 'tensorName') && (typeof v.tensorName !== 'string' || v.tensorName.length === 0)) {
    errors.push(`${path}.tensorName: must be a non-empty string`);
  }
  checkIntField(v, 'byteOffset', path, errors, { min: 0 });
  const byteLength = checkIntField(v, 'byteLength', path, errors, { min: 1 });
  if (!Array.isArray(v.shape) || v.shape.length < 1) {
    errors.push(`${path}.shape: must be a non-empty array of positive integers`);
  } else {
    let elemCount = 1;
    for (let i = 0; i < v.shape.length; i++) {
      const d = v.shape[i];
      if (typeof d !== 'number' || !Number.isInteger(d) || d < 1) {
        errors.push(`${path}.shape[${i}]: must be an integer >= 1, got ${fmtVal(d)}`);
        elemCount = 0;
        break;
      }
      elemCount *= d;
    }
    if (elemCount > 0 && byteLength !== undefined) {
      if (v.kind === 'f32le' && byteLength !== elemCount * 4) {
        errors.push(`${path}.byteLength: expected ${elemCount * 4} bytes for f32le shape ${JSON.stringify(v.shape)}, got ${byteLength}`);
      } else if (v.kind === 'f64le' && byteLength !== elemCount * 8) {
        errors.push(`${path}.byteLength: expected ${elemCount * 8} bytes for f64le shape ${JSON.stringify(v.shape)}, got ${byteLength}`);
      } else if (v.kind === 'safetensors' && byteLength !== elemCount * 4 && byteLength !== elemCount * 8) {
        errors.push(`${path}.byteLength: expected ${elemCount * 4} (F32) or ${elemCount * 8} (F64) bytes for safetensors shape ${JSON.stringify(v.shape)}, got ${byteLength}`);
      }
    }
  }
  checkSha256(v.sha256, `${path}.sha256`, errors);
}

function checkCheckpointProvenance(v: unknown, path: string, errors: string[]): void {
  if (!isRecord(v)) {
    errors.push(`${path}: must be an object, got ${fmtVal(v)}`);
    return;
  }
  unknownKeys(v, CHECKPOINT_PROV_KEYS, path, errors);
  if (has(v, 'checkpointId') && (typeof v.checkpointId !== 'string' || v.checkpointId.length === 0)) {
    errors.push(`${path}.checkpointId: must be a non-empty string`);
  }
  checkSha256(v.configSha256, `${path}.configSha256`, errors);
  if (has(v, 'shardIndexSha256')) {
    checkSha256(v.shardIndexSha256, `${path}.shardIndexSha256`, errors);
  }
  if (!isRecord(v.shardHashes)) {
    errors.push(`${path}.shardHashes: must be an object mapping shard filename to SHA-256`);
  } else {
    const keys = Object.keys(v.shardHashes);
    if (keys.length === 0) {
      errors.push(`${path}.shardHashes: must contain at least one shard hash`);
    }
    for (const k of keys) {
      if (!isSafeRelativeFile(k)) {
        errors.push(`${path}.shardHashes[${JSON.stringify(k)}]: invalid shard filename`);
      }
      checkSha256(v.shardHashes[k], `${path}.shardHashes[${JSON.stringify(k)}]`, errors);
    }
  }
}

function checkProvenance(v: unknown, path: string, errors: string[]): void {
  if (!isRecord(v)) {
    errors.push(`${path}: must be an object with checkpoint and dataset SHA-256 provenance`);
    return;
  }
  unknownKeys(v, PROVENANCE_KEYS, path, errors);
  checkCheckpointProvenance(v.checkpoint, `${path}.checkpoint`, errors);
  if (has(v, 'baselineCheckpoint')) {
    checkCheckpointProvenance(v.baselineCheckpoint, `${path}.baselineCheckpoint`, errors);
  }
  if (!isRecord(v.dataset)) {
    errors.push(`${path}.dataset: must be an object`);
  } else {
    unknownKeys(v.dataset, DATASET_PROV_KEYS, `${path}.dataset`, errors);
    if (typeof v.dataset.datasetId !== 'string' || v.dataset.datasetId.length === 0) {
      errors.push(`${path}.dataset.datasetId: must be a non-empty string`);
    }
    checkSha256(v.dataset.inputSha256, `${path}.dataset.inputSha256`, errors);
    if (has(v.dataset, 'tokenCount')) checkIntField(v.dataset, 'tokenCount', `${path}.dataset`, errors, { min: 1 });
    if (has(v.dataset, 'sampleCount')) checkIntField(v.dataset, 'sampleCount', `${path}.dataset`, errors, { min: 1 });
  }
  if (has(v, 'runtime') && (typeof v.runtime !== 'string' || v.runtime.length === 0)) {
    errors.push(`${path}.runtime: must be a non-empty string`);
  }
}

function checkExpertActivationMetric(v: unknown, path: string, errors: string[], state: { total: number }): void {
  if (!isRecord(v)) {
    errors.push(`${path}: must be an object`);
    return;
  }
  unknownKeys(v, EXPERT_METRIC_KEYS, path, errors);
  checkIntField(v, 'expertIndex', path, errors, { min: 0 });
  checkIntField(v, 'routedTokens', path, errors, { min: 0 });
  checkFiniteField(v, 'meanOutputRms', path, errors, { min: 0 });
  checkFiniteField(v, 'baseOutputRms', path, errors, { min: 0 });
  checkFiniteField(v, 'cosineSimilarity', path, errors, { min: -1, max: 1 });
  checkFiniteField(v, 'klForward', path, errors, { min: 0 });
  checkFiniteField(v, 'klReverse', path, errors, { min: 0 });
  checkFiniteField(v, 'jsDivergence', path, errors, { min: 0 });
  if (has(v, 'baseHist')) {
    countNumbers(state, v.baseHist);
    checkNumberArray(v.baseHist, `${path}.baseHist`, errors, { minLength: 1, nonnegative: true });
  }
  if (has(v, 'expertHist')) {
    countNumbers(state, v.expertHist);
    checkNumberArray(v.expertHist, `${path}.expertHist`, errors, { minLength: 1, nonnegative: true });
  }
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

  const version = raw.version;
  if (version !== BYOT_VERSION && version !== BYOT_V2_VERSION) {
    errors.push(`version: must be 1 or 2, got ${fmtVal(version)}`);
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

  if (version === BYOT_V2_VERSION) {
    const unknownTop = Object.keys(raw).filter((k) => !V2_TOP_LEVEL_KEYS.has(k)).sort();
    if (unknownTop.length > 0) errors.push(`unknown top-level key(s): ${unknownTop.join(', ')}`);

    checkProvenance(raw.provenance, 'provenance', errors);

    if (has(raw, 'hopeF')) {
      if (!Array.isArray(raw.hopeF)) {
        errors.push(`hopeF: in BYOT v2 must be an array of per-layer entries, got ${fmtVal(raw.hopeF)}`);
      } else {
        const seen = new Set<number>();
        raw.hopeF.forEach((entry, i) => {
          const layerIdx = checkHopeFEntry(entry, `hopeF[${i}]`, errors, state);
          if (layerIdx !== undefined) {
            if (seen.has(layerIdx)) errors.push(`hopeF[${i}]: duplicate layerIndex ${layerIdx}`);
            seen.add(layerIdx);
          }
        });
      }
    }

    if (has(raw, 'reapSaliency')) {
      if (!Array.isArray(raw.reapSaliency)) {
        errors.push(`reapSaliency: in BYOT v2 must be an array of per-layer entries, got ${fmtVal(raw.reapSaliency)}`);
      } else {
        const seen = new Set<number>();
        raw.reapSaliency.forEach((entry, i) => {
          const layerIdx = checkReapEntry(entry, `reapSaliency[${i}]`, errors, state);
          if (layerIdx !== undefined) {
            if (seen.has(layerIdx)) errors.push(`reapSaliency[${i}]: duplicate layerIndex ${layerIdx}`);
            seen.add(layerIdx);
          }
        });
      }
    }

    if (has(raw, 'imatrices')) {
      if (!Array.isArray(raw.imatrices)) {
        errors.push(`imatrices: must be an array, got ${fmtVal(raw.imatrices)}`);
      } else {
        const seen = new Set<string>();
        raw.imatrices.forEach((entry, i) => {
          const name = checkImatrixEntry(entry, `imatrices[${i}]`, errors, state);
          if (name !== undefined) {
            if (seen.has(name)) errors.push(`imatrices: duplicate tensorName ${JSON.stringify(name)}`);
            seen.add(name);
          }
        });
      }
    }

    if (has(raw, 'localHessianBlocks')) {
      if (!Array.isArray(raw.localHessianBlocks)) {
        errors.push(`localHessianBlocks: in BYOT v2 must be an array, got ${fmtVal(raw.localHessianBlocks)}`);
      } else {
        const seen = new Set<string>();
        raw.localHessianBlocks.forEach((entry, i) => {
          const name = checkHessianEntry(entry, `localHessianBlocks[${i}]`, errors, state);
          if (name !== undefined) {
            if (seen.has(name)) errors.push(`localHessianBlocks: duplicate tensorName ${JSON.stringify(name)}`);
            seen.add(name);
          }
        });
      }
    }

    if (has(raw, 'pairedActivations')) {
      if (!Array.isArray(raw.pairedActivations)) {
        errors.push(`pairedActivations: in BYOT v2 must be an array, got ${fmtVal(raw.pairedActivations)}`);
      } else {
        raw.pairedActivations.forEach((entry, i) => {
          const path = `pairedActivations[${i}]`;
          if (!isRecord(entry)) {
            errors.push(`${path}: must be an object, got ${fmtVal(entry)}`);
            return;
          }
          unknownKeys(entry, PAIRED_V2_KEYS, path, errors);
          checkIntField(entry, 'layerIndex', path, errors, { min: 0 });
          checkTensorName(entry, path, errors);
          if (has(entry, 'expertIndex')) {
            checkIntField(entry, 'expertIndex', path, errors, { min: 0 });
          }
          const hasPayload =
            has(entry, 'samples') || has(entry, 'blobRef') || has(entry, 'expertMetrics');
          if (!hasPayload) {
            errors.push(`${path}: must include at least one of samples, blobRef, or expertMetrics`);
          }
          if (has(entry, 'samples')) checkSampleMatrix(entry.samples, `${path}.samples`, errors, state);
          if (has(entry, 'baselineSamples')) checkSampleMatrix(entry.baselineSamples, `${path}.baselineSamples`, errors, state);
          if (has(entry, 'blobRef')) checkBlobRef(entry.blobRef, `${path}.blobRef`, errors);
          if (has(entry, 'baselineBlobRef')) checkBlobRef(entry.baselineBlobRef, `${path}.baselineBlobRef`, errors);
          if (has(entry, 'expertMetrics')) {
            if (!Array.isArray(entry.expertMetrics) || entry.expertMetrics.length === 0) {
              errors.push(`${path}.expertMetrics: must be a non-empty array`);
            } else {
              entry.expertMetrics.forEach((m, mi) =>
                checkExpertActivationMetric(m, `${path}.expertMetrics[${mi}]`, errors, state),
              );
            }
          }
        });
      }
    }

    if (has(raw, 'sidecarFiles')) {
      if (!Array.isArray(raw.sidecarFiles)) {
        errors.push(`sidecarFiles: must be an array`);
      } else {
        const seenFiles = new Set<string>();
        raw.sidecarFiles.forEach((sf, i) => {
          const path = `sidecarFiles[${i}]`;
          if (!isRecord(sf)) {
            errors.push(`${path}: must be an object`);
            return;
          }
          unknownKeys(sf, SIDECAR_FILE_KEYS, path, errors);
          if (!isSafeRelativeFile(sf.file)) {
            errors.push(`${path}.file: must be a safe relative filename`);
          } else if (seenFiles.has(sf.file)) {
            errors.push(`${path}.file: duplicate sidecar file ${JSON.stringify(sf.file)}`);
          } else {
            seenFiles.add(sf.file);
          }
          if (typeof sf.kind !== 'string' || !BLOB_KINDS.has(sf.kind as ByotBinaryBlobKind)) {
            errors.push(`${path}.kind: must be one of f32le, f64le, safetensors`);
          }
          checkIntField(sf, 'byteLength', path, errors, { min: 1 });
          checkSha256(sf.sha256, `${path}.sha256`, errors);
        });
      }
    }

    if (state.total > BYOT_V2_MAX_INLINE_NUMBERS) {
      errors.push(`input: inline numeric elements ${state.total} exceeds BYOT v2 inline cap ${BYOT_V2_MAX_INLINE_NUMBERS}; offload large matrices to binary sidecar blobs`);
    }

    if (errors.length > 0) return { errors };
    return { errors, value: normalizeCopiedV2(raw) };
  }

  // ---- BYOT v1 validation (strict backward compatibility) ----
  const unknownTop = Object.keys(raw).filter((k) => !V1_TOP_LEVEL_KEYS.has(k)).sort();
  if (unknownTop.length > 0) errors.push(`unknown top-level key(s): ${unknownTop.join(', ')}`);

  if (has(raw, 'hopeF')) {
    checkHopeFEntry(raw.hopeF, 'hopeF', errors, state);
  }
  if (has(raw, 'reapSaliency')) {
    checkReapEntry(raw.reapSaliency, 'reapSaliency', errors, state);
  }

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

  if (has(raw, 'localHessianBlocks')) {
    checkHessianEntry(raw.localHessianBlocks, 'localHessianBlocks', errors, state);
  }

  if (has(raw, 'pairedActivations')) {
    const p = raw.pairedActivations;
    if (!isRecord(p)) {
      errors.push(`pairedActivations: must be an object, got ${fmtVal(p)}`);
    } else {
      unknownKeys(p, PAIRED_V1_KEYS, 'pairedActivations', errors);
      checkTensorName(p, 'pairedActivations', errors);
      checkSampleMatrix(p.samples, 'pairedActivations.samples', errors, state);
    }
  }

  if (state.total > BYOT_MAX_TOTAL_NUMBERS) {
    errors.push(`input: total numeric elements ${state.total} exceeds cap ${BYOT_MAX_TOTAL_NUMBERS}`);
  }

  if (errors.length > 0) return { errors };
  return { errors, value: normalizeCopiedV1(raw) };
}

function copyHopeF(v: unknown): ByotHopeF {
  const h = v as Record<string, unknown>;
  return {
    layerIndex: h.layerIndex as number,
    expertCount: h.expertCount as number,
    matrix: [...(h.matrix as number[])],
  };
}

function copyReap(v: unknown): ByotReapSaliency {
  const r = v as Record<string, unknown>;
  return {
    layerIndex: r.layerIndex as number,
    expertCount: r.expertCount as number,
    scores: [...(r.scores as number[])],
    ...(has(r, 'routedCounts') ? { routedCounts: [...(r.routedCounts as number[])] } : {}),
  };
}

function copyImatrix(v: unknown): ByotImatrixEntry {
  const e = v as Record<string, unknown>;
  return { tensorName: e.tensorName as string, channelSumsSq: [...(e.channelSumsSq as number[])] };
}

function copyHessian(v: unknown): ByotLocalHessianBlocks {
  const hb = v as Record<string, unknown>;
  return {
    tensorName: hb.tensorName as string,
    blockSize: hb.blockSize as number,
    blocks: (hb.blocks as number[][]).map((b) => [...b]),
  };
}

function copyBlobRef(v: unknown): ByotBinaryBlobRef {
  const b = v as Record<string, unknown>;
  return {
    kind: b.kind as ByotBinaryBlobKind,
    file: b.file as string,
    ...(has(b, 'tensorName') ? { tensorName: b.tensorName as string } : {}),
    byteOffset: b.byteOffset as number,
    byteLength: b.byteLength as number,
    shape: [...(b.shape as number[])],
    sha256: b.sha256 as string,
  };
}

function copyCheckpointProv(v: unknown): ByotCheckpointProvenance {
  const c = v as Record<string, unknown>;
  const shardHashes: Record<string, string> = {};
  for (const k of Object.keys(c.shardHashes as Record<string, string>).sort()) {
    shardHashes[k] = (c.shardHashes as Record<string, string>)[k];
  }
  return {
    ...(has(c, 'checkpointId') ? { checkpointId: c.checkpointId as string } : {}),
    configSha256: c.configSha256 as string,
    ...(has(c, 'shardIndexSha256') ? { shardIndexSha256: c.shardIndexSha256 as string } : {}),
    shardHashes,
  };
}

function normalizeCopiedV1(raw: Record<string, unknown>): ByotTelemetryV1 {
  const out: ByotTelemetryV1 = { version: BYOT_VERSION, kind: BYOT_KIND };
  if (has(raw, 'source')) out.source = raw.source as string;
  if (has(raw, 'createdAt')) out.createdAt = raw.createdAt as string;
  if (has(raw, 'hopeF')) out.hopeF = copyHopeF(raw.hopeF);
  if (has(raw, 'reapSaliency')) out.reapSaliency = copyReap(raw.reapSaliency);
  if (has(raw, 'imatrix')) out.imatrix = copyImatrix(raw.imatrix);
  if (has(raw, 'imatrices')) out.imatrices = (raw.imatrices as unknown[]).map(copyImatrix);
  if (has(raw, 'localHessianBlocks')) out.localHessianBlocks = copyHessian(raw.localHessianBlocks);
  if (has(raw, 'pairedActivations')) {
    const p = raw.pairedActivations as Record<string, unknown>;
    out.pairedActivations = {
      tensorName: p.tensorName as string,
      samples: (p.samples as number[][]).map((row) => [...row]),
    };
  }
  return out;
}

function normalizeCopiedV2(raw: Record<string, unknown>): ByotTelemetryV2 {
  const prov = raw.provenance as Record<string, unknown>;
  const ds = prov.dataset as Record<string, unknown>;
  const out: ByotTelemetryV2 = {
    version: BYOT_V2_VERSION,
    kind: BYOT_KIND,
    ...(has(raw, 'source') ? { source: raw.source as string } : {}),
    ...(has(raw, 'createdAt') ? { createdAt: raw.createdAt as string } : {}),
    provenance: {
      checkpoint: copyCheckpointProv(prov.checkpoint),
      ...(has(prov, 'baselineCheckpoint') ? { baselineCheckpoint: copyCheckpointProv(prov.baselineCheckpoint) } : {}),
      dataset: {
        datasetId: ds.datasetId as string,
        inputSha256: ds.inputSha256 as string,
        ...(has(ds, 'tokenCount') ? { tokenCount: ds.tokenCount as number } : {}),
        ...(has(ds, 'sampleCount') ? { sampleCount: ds.sampleCount as number } : {}),
      },
      ...(has(prov, 'runtime') ? { runtime: prov.runtime as string } : {}),
    },
  };
  if (has(raw, 'hopeF')) out.hopeF = (raw.hopeF as unknown[]).map(copyHopeF);
  if (has(raw, 'reapSaliency')) out.reapSaliency = (raw.reapSaliency as unknown[]).map(copyReap);
  if (has(raw, 'imatrices')) out.imatrices = (raw.imatrices as unknown[]).map(copyImatrix);
  if (has(raw, 'localHessianBlocks')) out.localHessianBlocks = (raw.localHessianBlocks as unknown[]).map(copyHessian);
  if (has(raw, 'pairedActivations')) {
    out.pairedActivations = (raw.pairedActivations as Record<string, unknown>[]).map((p) => ({
      layerIndex: p.layerIndex as number,
      tensorName: p.tensorName as string,
      ...(has(p, 'expertIndex') ? { expertIndex: p.expertIndex as number } : {}),
      ...(has(p, 'samples') ? { samples: (p.samples as number[][]).map((row) => [...row]) } : {}),
      ...(has(p, 'baselineSamples') ? { baselineSamples: (p.baselineSamples as number[][]).map((row) => [...row]) } : {}),
      ...(has(p, 'blobRef') ? { blobRef: copyBlobRef(p.blobRef) } : {}),
      ...(has(p, 'baselineBlobRef') ? { baselineBlobRef: copyBlobRef(p.baselineBlobRef) } : {}),
      ...(has(p, 'expertMetrics')
        ? {
            expertMetrics: (p.expertMetrics as ByotExpertActivationMetric[]).map((m) => ({
              expertIndex: m.expertIndex,
              routedTokens: m.routedTokens,
              meanOutputRms: m.meanOutputRms,
              baseOutputRms: m.baseOutputRms,
              cosineSimilarity: m.cosineSimilarity,
              klForward: m.klForward,
              klReverse: m.klReverse,
              jsDivergence: m.jsDivergence,
              ...(m.baseHist ? { baseHist: [...m.baseHist] } : {}),
              ...(m.expertHist ? { expertHist: [...m.expertHist] } : {}),
            })),
          }
        : {}),
    }));
  }
  if (has(raw, 'sidecarFiles')) {
    out.sidecarFiles = (raw.sidecarFiles as ByotSidecarFileEntry[]).map((sf) => ({
      file: sf.file,
      kind: sf.kind,
      byteLength: sf.byteLength,
      sha256: sf.sha256,
    }));
  }
  return out;
}

export function isByotV2(t: ByotTelemetry): t is ByotTelemetryV2 {
  return t.version === BYOT_V2_VERSION;
}

/**
 * Parses and strictly validates BYOT telemetry (v1 or v2) from an object or JSON string.
 * Returns a deep-copied, normalized envelope. Throws ByotTelemetryError on invalid input.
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
 * Verifies BYOT v2 checkpoint & dataset SHA-256 provenance against expected hashes.
 * Fails closed with ByotTelemetryError on any mismatch or missing v2 provenance.
 */
export function verifyByotProvenance(
  t: ByotTelemetry,
  expected: {
    configSha256?: string;
    shardIndexSha256?: string;
    datasetSha256?: string;
    shardHashes?: Record<string, string>;
  },
): void {
  if (!isByotV2(t)) {
    throw new ByotTelemetryError('verifyByotProvenance: BYOT v1 envelope lacks SHA-256 checkpoint/dataset provenance');
  }
  const { checkpoint, dataset } = t.provenance;
  if (expected.configSha256 && checkpoint.configSha256 !== expected.configSha256) {
    throw new ByotTelemetryError(
      `Checkpoint config.json SHA-256 mismatch: expected ${expected.configSha256}, got ${checkpoint.configSha256}`,
    );
  }
  if (expected.shardIndexSha256 && checkpoint.shardIndexSha256 !== expected.shardIndexSha256) {
    throw new ByotTelemetryError(
      `Checkpoint shard index SHA-256 mismatch: expected ${expected.shardIndexSha256}, got ${checkpoint.shardIndexSha256 ?? 'absent'}`,
    );
  }
  if (expected.datasetSha256 && dataset.inputSha256 !== expected.datasetSha256) {
    throw new ByotTelemetryError(
      `Dataset input SHA-256 mismatch: expected ${expected.datasetSha256}, got ${dataset.inputSha256}`,
    );
  }
  if (expected.shardHashes) {
    for (const [shard, hash] of Object.entries(expected.shardHashes)) {
      if (checkpoint.shardHashes[shard] !== hash) {
        throw new ByotTelemetryError(
          `Checkpoint shard ${JSON.stringify(shard)} SHA-256 mismatch: expected ${hash}, got ${checkpoint.shardHashes[shard] ?? 'missing'}`,
        );
      }
    }
  }
}

/**
 * Resolves and cryptographically verifies a binary typed-array sidecar blob (`f32le`, `f64le`,
 * or `safetensors`) referenced by a BYOT v2 `blobRef`. Supports in-memory Uint8Array or
 * streaming ByteSliceSource so 40+ layer activation bundles bypass JSON parsing limits.
 */
export async function resolveByotBinaryBlob(
  blobRef: ByotBinaryBlobRef,
  sidecarSources: Map<string, Uint8Array | ByteSliceSource>,
): Promise<{ values: Float32Array | Float64Array; shape: number[] }> {
  const source = sidecarSources.get(blobRef.file);
  if (!source) {
    throw new ByotTelemetryError(
      `Missing binary sidecar file ${JSON.stringify(blobRef.file)} referenced by BYOT v2 blobRef`,
    );
  }

  const readRange = async (start: number, length: number): Promise<Uint8Array> => {
    if (source instanceof Uint8Array) {
      if (start < 0 || start + length > source.byteLength) {
        throw new ByotTelemetryError(
          `Sidecar blob range [${start}..${start + length}) out of bounds for ${blobRef.file} (${source.byteLength} bytes)`,
        );
      }
      return source.subarray(start, start + length);
    }
    if (start < 0 || start + length > source.size) {
      throw new ByotTelemetryError(
        `Sidecar blob range [${start}..${start + length}) out of bounds for ${blobRef.file} (${source.size} bytes)`,
      );
    }
    return source.readSlice(start, start + length);
  };

  const totalBytes = source instanceof Uint8Array ? source.byteLength : source.size;
  const elemCount = blobRef.shape.reduce((a, b) => a * b, 1);
  if (!Number.isSafeInteger(elemCount) || elemCount < 1) {
    throw new ByotTelemetryError(`Invalid blob shape ${JSON.stringify(blobRef.shape)} for ${blobRef.file}`);
  }

  let payload: Uint8Array;
  let dtypeKind: 'f32le' | 'f64le' = blobRef.kind === 'f64le' ? 'f64le' : 'f32le';

  if (blobRef.kind === 'safetensors') {
    const headerLenBytes = await readRange(0, 8);
    const dv = new DataView(headerLenBytes.buffer, headerLenBytes.byteOffset, 8);
    const headerLen = Number(dv.getBigUint64(0, true));
    if (!Number.isSafeInteger(headerLen) || headerLen <= 0 || headerLen > 64 * 1024 * 1024) {
      throw new ByotTelemetryError(`Invalid SafeTensors header length ${headerLen} in ${blobRef.file}`);
    }
    const dataSectionStart = 8 + headerLen;
    if (dataSectionStart > totalBytes) {
      throw new ByotTelemetryError(
        `SafeTensors header (${dataSectionStart} bytes) exceeds sidecar size (${totalBytes} bytes) in ${blobRef.file}`,
      );
    }
    const dataSectionLength = totalBytes - dataSectionStart;
    const headerBytes = await readRange(8, headerLen);
    let header: Record<string, { dtype?: string; shape?: unknown; data_offsets?: unknown }>;
    try {
      const parsedHeader = JSON.parse(new TextDecoder().decode(headerBytes));
      if (!isRecord(parsedHeader)) {
        throw new Error('header is not a JSON object');
      }
      header = parsedHeader as Record<string, { dtype?: string; shape?: unknown; data_offsets?: unknown }>;
    } catch (err) {
      throw new ByotTelemetryError(
        `Invalid SafeTensors JSON header in ${blobRef.file}: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    const tensorName = blobRef.tensorName ?? '';
    const entry = header[tensorName];
    if (!isRecord(entry) || !Array.isArray(entry.data_offsets) || entry.data_offsets.length !== 2) {
      throw new ByotTelemetryError(`Tensor ${JSON.stringify(tensorName)} not found in SafeTensors sidecar ${blobRef.file}`);
    }
    const [relStart, relEnd] = entry.data_offsets;
    if (
      typeof relStart !== 'number' ||
      !Number.isSafeInteger(relStart) ||
      relStart < 0 ||
      typeof relEnd !== 'number' ||
      !Number.isSafeInteger(relEnd) ||
      relEnd < relStart ||
      relEnd > dataSectionLength
    ) {
      throw new ByotTelemetryError(
        `Invalid SafeTensors data_offsets [${String(relStart)}, ${String(relEnd)}] for ${JSON.stringify(tensorName)} in ${blobRef.file} (data section ${dataSectionLength} bytes)`,
      );
    }
    if (
      !Array.isArray(entry.shape) ||
      entry.shape.length !== blobRef.shape.length ||
      entry.shape.some((d, idx) => typeof d !== 'number' || !Number.isInteger(d) || d !== blobRef.shape[idx])
    ) {
      throw new ByotTelemetryError(
        `SafeTensors tensor ${JSON.stringify(tensorName)} shape ${JSON.stringify(entry.shape)} != declared ${JSON.stringify(blobRef.shape)}`,
      );
    }
    if (entry.dtype === 'F64') dtypeKind = 'f64le';
    else if (entry.dtype === 'F32') dtypeKind = 'f32le';
    else {
      throw new ByotTelemetryError(`Unsupported SafeTensors sidecar dtype ${String(entry.dtype)}; expected F32 or F64`);
    }
    const bytesPerElem = dtypeKind === 'f64le' ? 8 : 4;
    const dataLen = relEnd - relStart;
    if (dataLen !== elemCount * bytesPerElem) {
      throw new ByotTelemetryError(
        `SafeTensors tensor ${JSON.stringify(tensorName)} byte length ${dataLen} != shape ${JSON.stringify(blobRef.shape)} * ${bytesPerElem} (${elemCount * bytesPerElem})`,
      );
    }
    if (dataLen !== blobRef.byteLength) {
      throw new ByotTelemetryError(
        `SafeTensors tensor ${JSON.stringify(tensorName)} byte length ${dataLen} != declared ${blobRef.byteLength}`,
      );
    }
    payload = await readRange(dataSectionStart + relStart, dataLen);
  } else {
    const bytesPerElem = dtypeKind === 'f64le' ? 8 : 4;
    if (blobRef.byteLength !== elemCount * bytesPerElem) {
      throw new ByotTelemetryError(
        `Binary sidecar ${blobRef.file} byteLength ${blobRef.byteLength} != shape ${JSON.stringify(blobRef.shape)} * ${bytesPerElem} (${elemCount * bytesPerElem})`,
      );
    }
    payload = await readRange(blobRef.byteOffset, blobRef.byteLength);
  }

  const bytesPerElem = dtypeKind === 'f64le' ? 8 : 4;
  if (payload.byteLength !== elemCount * bytesPerElem) {
    throw new ByotTelemetryError(
      `Binary sidecar ${blobRef.file} payload length ${payload.byteLength} != expected ${elemCount * bytesPerElem}`,
    );
  }

  const actualSha = sha256BytesHex(payload);
  if (actualSha !== blobRef.sha256) {
    throw new ByotTelemetryError(
      `Binary sidecar SHA-256 mismatch for ${blobRef.file}@${blobRef.byteOffset}: expected ${blobRef.sha256}, got ${actualSha}`,
    );
  }
  if (dtypeKind === 'f64le') {
    const out = new Float64Array(elemCount);
    const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    for (let i = 0; i < elemCount; i++) {
      const v = dv.getFloat64(i * 8, true);
      if (!Number.isFinite(v)) {
        throw new ByotTelemetryError(`Non-finite float64 value at index ${i} in sidecar ${blobRef.file}`);
      }
      out[i] = v;
    }
    return { values: out, shape: [...blobRef.shape] };
  }

  const out = new Float32Array(elemCount);
  const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  for (let i = 0; i < elemCount; i++) {
    const v = dv.getFloat32(i * 4, true);
    if (!Number.isFinite(v)) {
      throw new ByotTelemetryError(`Non-finite float32 value at index ${i} in sidecar ${blobRef.file}`);
    }
    out[i] = v;
  }
  return { values: out, shape: [...blobRef.shape] };
}

/**
 * Chunked streaming importer for BYOT v2 bundles: accepts an iterable or async iterable
 * of JSON / NDJSON chunk strings or Uint8Array buffers (e.g. one chunk per layer or layer group)
 * and merges all layers into a single validated ByotTelemetryV2 envelope.
 */
export async function importByotV2Chunked(
  chunks: Iterable<string | Uint8Array> | AsyncIterable<string | Uint8Array>,
): Promise<ByotTelemetryV2> {
  const decoder = new TextDecoder();
  let accumulated: ByotTelemetryV2 | null = null;

  const ingestJsonObject = (text: string): void => {
    const trimmed = text.trim();
    if (!trimmed) return;
    const parsed = parseByotTelemetry(trimmed);
    if (!isByotV2(parsed)) {
      throw new ByotTelemetryError('importByotV2Chunked: expected BYOT v2 chunks (got version 1)');
    }
    if (accumulated === null) {
      accumulated = parsed;
    } else {
      const { merged } = mergeByotTelemetry(accumulated, parsed);
      accumulated = merged as ByotTelemetryV2;
    }
  };

  for await (const chunk of chunks) {
    const text = typeof chunk === 'string' ? chunk : decoder.decode(chunk);
    const trimmed = text.trim();
    if (!trimmed) continue;
    // Support either a complete JSON object per chunk or NDJSON lines within a chunk.
    if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
      try {
        ingestJsonObject(trimmed);
        continue;
      } catch (singleErr) {
        if (!trimmed.includes('\n')) throw singleErr;
      }
    }
    for (const line of trimmed.split(/\r?\n/)) {
      if (line.trim()) ingestJsonObject(line);
    }
  }

  if (!accumulated) {
    throw new ByotTelemetryError('importByotV2Chunked: no valid BYOT v2 chunks received');
  }
  return accumulated;
}

/**
 * Returns a COPY of the HOPE F matrix (length E*E, Float64Array) for `layerIndex`,
 * supporting both BYOT v1 and multi-layer BYOT v2 envelopes.
 */
export function byotHopeMatrixForLayer(t: ByotTelemetry, layerIndex: number): Float64Array | null {
  const h = isByotV2(t)
    ? t.hopeF?.find((entry) => entry.layerIndex === layerIndex)
    : t.hopeF;
  if (!h || h.layerIndex !== layerIndex) return null;
  if (h.matrix.length !== h.expertCount * h.expertCount) return null;
  return Float64Array.from(h.matrix);
}

/**
 * Returns COPIES of REAP scores (and routedCounts when present) for `layerIndex`,
 * supporting both BYOT v1 and multi-layer BYOT v2 envelopes.
 */
export function byotReapForLayer(
  t: ByotTelemetry, layerIndex: number,
): { scores: Float64Array; routedCounts?: Float64Array } | null {
  const r = isByotV2(t)
    ? t.reapSaliency?.find((entry) => entry.layerIndex === layerIndex)
    : t.reapSaliency;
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
 * searching singular `imatrix` (v1) then `imatrices` (v1 & v2). Null when absent.
 */
export function byotImatrixForTensor(t: ByotTelemetry, tensorName: string): Float64Array | null {
  if (!isByotV2(t) && t.imatrix && t.imatrix.tensorName === tensorName) {
    return Float64Array.from(t.imatrix.channelSumsSq);
  }
  const entry = t.imatrices?.find((e) => e.tensorName === tensorName);
  return entry ? Float64Array.from(entry.channelSumsSq) : null;
}

/**
 * Returns all BYOT v2 paired activation records for `layerIndex` (empty array when absent).
 */
export function byotPairedActivationsForLayer(
  t: ByotTelemetry,
  layerIndex: number,
): ByotPairedActivationsV2[] {
  if (!isByotV2(t)) return [];
  return (t.pairedActivations ?? []).filter((p) => p.layerIndex === layerIndex);
}

/**
 * Returns the sorted unique layer indices covered across hopeF, reapSaliency, and pairedActivations.
 */
export function byotLayerIndices(t: ByotTelemetry): number[] {
  const layers = new Set<number>();
  if (isByotV2(t)) {
    for (const h of t.hopeF ?? []) layers.add(h.layerIndex);
    for (const r of t.reapSaliency ?? []) layers.add(r.layerIndex);
    for (const p of t.pairedActivations ?? []) layers.add(p.layerIndex);
  } else {
    if (t.hopeF) layers.add(t.hopeF.layerIndex);
    if (t.reapSaliency) layers.add(t.reapSaliency.layerIndex);
  }
  return [...layers].sort((a, b) => a - b);
}

/**
 * Serializes to deterministic JSON: canonical (fixed) key order at every level,
 * compact separators. Throws ByotTelemetryError if `t` is invalid.
 */
export function serializeByotTelemetry(t: ByotTelemetry): string {
  const checked = validateByotTelemetry(t);
  if (!checked.ok || checked.value === undefined) {
    throw new ByotTelemetryError(checked.errors.join('; '));
  }
  const v = checked.value;
  if (isByotV2(v)) {
    const ordered: Record<string, unknown> = { version: v.version, kind: v.kind };
    if (v.source !== undefined) ordered.source = v.source;
    if (v.createdAt !== undefined) ordered.createdAt = v.createdAt;
    ordered.provenance = v.provenance;
    if (v.hopeF !== undefined) ordered.hopeF = v.hopeF;
    if (v.reapSaliency !== undefined) ordered.reapSaliency = v.reapSaliency;
    if (v.imatrices !== undefined) ordered.imatrices = v.imatrices;
    if (v.localHessianBlocks !== undefined) ordered.localHessianBlocks = v.localHessianBlocks;
    if (v.pairedActivations !== undefined) ordered.pairedActivations = v.pairedActivations;
    if (v.sidecarFiles !== undefined) ordered.sidecarFiles = v.sidecarFiles;
    return JSON.stringify(ordered);
  }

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

function mergeByotV2(b: ByotTelemetryV2, inc: ByotTelemetryV2): ByotMergeResult {
  if (b.provenance.checkpoint.configSha256 !== inc.provenance.checkpoint.configSha256) {
    throw new ByotTelemetryError(
      `mergeByotTelemetry: checkpoint configSha256 mismatch (base ${b.provenance.checkpoint.configSha256} vs incoming ${inc.provenance.checkpoint.configSha256})`,
    );
  }
  if (b.provenance.dataset.inputSha256 !== inc.provenance.dataset.inputSha256) {
    throw new ByotTelemetryError(
      `mergeByotTelemetry: dataset inputSha256 mismatch (base ${b.provenance.dataset.inputSha256} vs incoming ${inc.provenance.dataset.inputSha256})`,
    );
  }

  const replaced = new Set<number>();

  // Merge hopeF by layerIndex
  const hopeMap = new Map<number, ByotHopeF>();
  for (const h of b.hopeF ?? []) hopeMap.set(h.layerIndex, h);
  for (const h of inc.hopeF ?? []) {
    if (hopeMap.has(h.layerIndex)) replaced.add(h.layerIndex);
    hopeMap.set(h.layerIndex, h);
  }

  // Merge reapSaliency by layerIndex
  const reapMap = new Map<number, ByotReapSaliency>();
  for (const r of b.reapSaliency ?? []) reapMap.set(r.layerIndex, r);
  for (const r of inc.reapSaliency ?? []) {
    if (reapMap.has(r.layerIndex)) replaced.add(r.layerIndex);
    reapMap.set(r.layerIndex, r);
  }

  // Merge imatrices by tensorName
  const imatrixMap = new Map<string, ByotImatrixEntry>();
  for (const e of b.imatrices ?? []) imatrixMap.set(e.tensorName, e);
  for (const e of inc.imatrices ?? []) imatrixMap.set(e.tensorName, e);

  // Merge localHessianBlocks by tensorName
  const hessianMap = new Map<string, ByotLocalHessianBlocks>();
  for (const hb of b.localHessianBlocks ?? []) hessianMap.set(hb.tensorName, hb);
  for (const hb of inc.localHessianBlocks ?? []) hessianMap.set(hb.tensorName, hb);

  // Merge pairedActivations by (layerIndex, tensorName, expertIndex)
  const pairedKey = (p: ByotPairedActivationsV2) => `${p.layerIndex}::${p.tensorName}::${p.expertIndex ?? 'all'}`;
  const pairedMap = new Map<string, ByotPairedActivationsV2>();
  for (const p of b.pairedActivations ?? []) pairedMap.set(pairedKey(p), p);
  for (const p of inc.pairedActivations ?? []) {
    if (pairedMap.has(pairedKey(p))) replaced.add(p.layerIndex);
    pairedMap.set(pairedKey(p), p);
  }

  // Merge sidecarFiles by filename, failing closed on hash conflict
  const sidecarMap = new Map<string, ByotSidecarFileEntry>();
  for (const sf of b.sidecarFiles ?? []) sidecarMap.set(sf.file, sf);
  for (const sf of inc.sidecarFiles ?? []) {
    const existing = sidecarMap.get(sf.file);
    if (existing && (existing.sha256 !== sf.sha256 || existing.byteLength !== sf.byteLength)) {
      throw new ByotTelemetryError(
        `mergeByotTelemetry: sidecar file ${JSON.stringify(sf.file)} SHA-256 conflict`,
      );
    }
    sidecarMap.set(sf.file, sf);
  }

  // Union shard hashes (fail closed on conflict)
  const mergedShardHashes: Record<string, string> = { ...b.provenance.checkpoint.shardHashes };
  for (const [shard, hash] of Object.entries(inc.provenance.checkpoint.shardHashes)) {
    if (mergedShardHashes[shard] && mergedShardHashes[shard] !== hash) {
      throw new ByotTelemetryError(
        `mergeByotTelemetry: checkpoint shard ${JSON.stringify(shard)} SHA-256 conflict`,
      );
    }
    mergedShardHashes[shard] = hash;
  }

  const merged: ByotTelemetryV2 = {
    version: BYOT_V2_VERSION,
    kind: BYOT_KIND,
    ...(inc.source ?? b.source ? { source: inc.source ?? b.source } : {}),
    ...(inc.createdAt ?? b.createdAt ? { createdAt: inc.createdAt ?? b.createdAt } : {}),
    provenance: {
      checkpoint: {
        ...b.provenance.checkpoint,
        ...inc.provenance.checkpoint,
        shardHashes: mergedShardHashes,
      },
      ...(inc.provenance.baselineCheckpoint ?? b.provenance.baselineCheckpoint
        ? { baselineCheckpoint: inc.provenance.baselineCheckpoint ?? b.provenance.baselineCheckpoint }
        : {}),
      dataset: { ...b.provenance.dataset, ...inc.provenance.dataset },
      ...(inc.provenance.runtime ?? b.provenance.runtime
        ? { runtime: inc.provenance.runtime ?? b.provenance.runtime }
        : {}),
    },
  };

  if (hopeMap.size > 0) merged.hopeF = [...hopeMap.values()].sort((x, y) => x.layerIndex - y.layerIndex);
  if (reapMap.size > 0) merged.reapSaliency = [...reapMap.values()].sort((x, y) => x.layerIndex - y.layerIndex);
  if (imatrixMap.size > 0) merged.imatrices = [...imatrixMap.values()];
  if (hessianMap.size > 0) merged.localHessianBlocks = [...hessianMap.values()];
  if (pairedMap.size > 0) {
    merged.pairedActivations = [...pairedMap.values()].sort(
      (x, y) => x.layerIndex - y.layerIndex || x.tensorName.localeCompare(y.tensorName),
    );
  }
  if (sidecarMap.size > 0) merged.sidecarFiles = [...sidecarMap.values()];

  return { merged, replacedLayers: [...replaced].sort((x, y) => x - y) };
}

/**
 * Merges `incoming` onto `base` (both validated; fresh deep copies are made,
 * inputs are never mutated or aliased).
 *
 * - BYOT v2 + v2: merges distinct layers cleanly across all per-layer arrays
 *   (`hopeF`, `reapSaliency`, `imatrices`, `localHessianBlocks`, `pairedActivations`,
 *   `sidecarFiles`) while failing closed on checkpoint/dataset SHA-256 conflicts.
 * - BYOT v1 + v2 (or v2 + v1): rejected with ByotTelemetryError so unverified v1
 *   records are never stamped with a v2 bundle's cryptographic provenance.
 * - BYOT v1 + v1: preserves exact v1 backward compatibility (same-layer replacement;
 *   differing-layer hopeF/reapSaliency throws ByotTelemetryError).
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

  if (isByotV2(b) && isByotV2(inc)) {
    return mergeByotV2(b, inc);
  }
  if (isByotV2(b) !== isByotV2(inc)) {
    throw new ByotTelemetryError(
      'mergeByotTelemetry: cannot merge unverified BYOT v1 telemetry with a provenance-bound BYOT v2 bundle ' +
      '(v1 lacks cryptographic checkpoint/dataset provenance); re-export as BYOT v2 or merge v1+v1 separately',
    );
  }

  // Both are BYOT v1 — preserve exact v1 semantics.
  const b1 = b as ByotTelemetryV1;
  const inc1 = inc as ByotTelemetryV1;
  const replaced = new Set<number>();
  if (b1.hopeF && inc1.hopeF) {
    if (b1.hopeF.layerIndex !== inc1.hopeF.layerIndex) {
      throw new ByotTelemetryError(
        `mergeByotTelemetry: hopeF layerIndex conflict (base ${b1.hopeF.layerIndex} vs incoming ${inc1.hopeF.layerIndex}); ` +
        'BYOT v1 carries one hopeF per file — merge same-layer telemetry only',
      );
    }
    replaced.add(b1.hopeF.layerIndex);
  }
  if (b1.reapSaliency && inc1.reapSaliency) {
    if (b1.reapSaliency.layerIndex !== inc1.reapSaliency.layerIndex) {
      throw new ByotTelemetryError(
        `mergeByotTelemetry: reapSaliency layerIndex conflict (base ${b1.reapSaliency.layerIndex} vs incoming ${inc1.reapSaliency.layerIndex}); ` +
        'BYOT v1 carries one reapSaliency per file — merge same-layer telemetry only',
      );
    }
    replaced.add(b1.reapSaliency.layerIndex);
  }

  const merged: ByotTelemetryV1 = { version: BYOT_VERSION, kind: BYOT_KIND };
  const source = inc1.source ?? b1.source;
  if (source !== undefined) merged.source = source;
  const createdAt = inc1.createdAt ?? b1.createdAt;
  if (createdAt !== undefined) merged.createdAt = createdAt;

  const hopeF = inc1.hopeF ?? b1.hopeF;
  if (hopeF !== undefined) merged.hopeF = hopeF;
  const reapSaliency = inc1.reapSaliency ?? b1.reapSaliency;
  if (reapSaliency !== undefined) merged.reapSaliency = reapSaliency;

  let mergedImatrix = inc1.imatrix ?? b1.imatrix;
  let mergedList: ByotImatrixEntry[] = b1.imatrices ? [...b1.imatrices] : [];
  if (inc1.imatrix) {
    mergedList = mergedList.filter((e) => e.tensorName !== inc1.imatrix!.tensorName);
  }
  for (const entry of inc1.imatrices ?? []) {
    const idx = mergedList.findIndex((e) => e.tensorName === entry.tensorName);
    if (idx >= 0) mergedList[idx] = entry;
    else mergedList.push(entry);
  }
  if (!inc1.imatrix && b1.imatrix && (inc1.imatrices ?? []).some((e) => e.tensorName === b1.imatrix!.tensorName)) {
    mergedImatrix = undefined;
  }
  if (mergedImatrix !== undefined) merged.imatrix = mergedImatrix;
  if (b1.imatrices !== undefined || inc1.imatrices !== undefined) merged.imatrices = mergedList;

  const localHessianBlocks = inc1.localHessianBlocks ?? b1.localHessianBlocks;
  if (localHessianBlocks !== undefined) merged.localHessianBlocks = localHessianBlocks;
  const pairedActivations = inc1.pairedActivations ?? b1.pairedActivations;
  if (pairedActivations !== undefined) merged.pairedActivations = pairedActivations;

  return { merged, replacedLayers: [...replaced].sort((x, y) => x - y) };
}
