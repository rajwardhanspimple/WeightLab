import type { ByotPairedActivations } from '../experts/byotTelemetry';
import { JACOBI_EIGH_MAX_DIM, rectangularProcrustes } from '../translation/procrustesTransport';
import {
  decodeTensorBytesToFloat32,
  encodeFloat32ToTensorBytes,
  type Fp4ScaleSearchOptions,
} from '../../core/formats/quantCodecs';
import { sha256Hex } from '../../core/weightMath';

export interface CrossArchRouterCalibrationInput {
  /**
   * Authentic target layer input activations (rows [tokens x targetHiddenDim])
   * from real text (e.g. `ByotTelemetry.pairedActivations` or native text capture).
   */
  targetActivations: ByotPairedActivations;
  /**
   * Optional authentic donor layer input activations (rows [tokens x srcHiddenDim])
   * paired token-for-token with `targetActivations` for rectangular Procrustes alignment
   * when `alignmentMap` is not precomputed.
   */
  donorActivations?: ByotPairedActivations;
  /**
   * Optional precomputed semi-orthogonal hidden-space alignment matrix `T` of shape
   * `[srcHiddenDim x targetHiddenDim]` (row-major, `h_tgt ~= h_src @ T`) from
   * `rectangularProcrustes`.
   */
  alignmentMap?: Float64Array | Float32Array;
  /**
   * Optional provenance label for the authentic activation samples (e.g. BYOT `source`).
   * Defaults to `targetActivations.tensorName`.
   */
  activationProvenance?: string;
  /**
   * Optional SHA-256 hex digest (64 hex chars) of the target checkpoint file.
   * Bound into `weightlab.router-calibration-receipt/1` so native `stageCalibratedRouterRow`
   * can verify exact checkpoint identity.
   */
  sourceSHA256?: string;
  /**
   * Positive ridge regularization parameter lambda for closed-form logit calibration.
   * Defaults to `1e-2`.
   */
  ridgeLambda?: number;
  /**
   * Optional desired top-k selection occupancy in `[0, 1]`.
   * Defaults to matching the target slot's baseline top-k occupancy (bounded by `maxTopKOccupancy`).
   */
  targetTopKOccupancy?: number;
  /**
   * Optional upper bound on top-k selection occupancy in `[0, 1]`.
   * Defaults to `min(1, max(preTopKOccupancy, topK / expertCount))`.
   */
  maxTopKOccupancy?: number;
  /**
   * Optional upper bound on per-token selected softmax mass in `(0, 1)`.
   * Defaults to `min(0.95, max(preMeanSoftmaxMass * 1.25, min(0.95, 1.5 / topK)))`.
   */
  maxSoftmaxMass?: number;
}

export interface CrossArchRouterCalibrationReceipt {
  schema: 'weightlab.router-calibration-receipt/1';
  status: 'calibrated' | 'skipped' | 'failed_closed' | 'rejected';
  routerUpdated: boolean;
  sourceSHA256: string | null;
  reason: string;
  layerIndex: number;
  targetExpertIndex: number;
  routerTensorName: string | null;
  routerDtype: string | null;
  routerOrientation: 'row-expert' | 'transposed-expert' | 'unavailable';
  initSource: 'procrustes_donor_row' | 'target_slot_row' | 'none';
  activationProvenance: string;
  sampleCount: number;
  hiddenDim: number;
  ridgeLambda: number | null;
  procrustesResidual: number | null;
  procrustesOrthogonalityError: number | null;
  preTopKOccupancy: number | null;
  postTopKOccupancy: number | null;
  preMeanSoftmaxMass: number | null;
  postMeanSoftmaxMass: number | null;
  beforeRowSha256: string | null;
  afterRowSha256: string | null;
  targetTopK: number;
  expertCount: number;
}

export interface CalibrateRouterRowParams {
  layerIndex: number;
  targetExpertIndex: number;
  expertCount: number;
  targetTopK: number;
  targetHiddenDim: number;
  srcHiddenDim: number;
  donorIsDenseFFN: boolean;
  routerTensorName: string | null;
  routerDtype: string | null;
  routerOrientation: 'row-expert' | 'transposed-expert' | 'unavailable';
  /** All target router rows [expertCount][targetHiddenDim] decoded from native checkpoint bytes. */
  targetRouterRows: Float32Array[] | null;
  /** Exact raw bytes of target slot's existing router row (for beforeRowSha256). */
  targetSlotRawBytes: Uint8Array | null;
  /** Decoded donor router row [srcHiddenDim] when donor is an MoE model; null for dense FFN. */
  donorRouterRow: Float32Array | null;
  /** Optional target checkpoint SHA-256 hex digest (64 hex chars) for native staging binding. */
  sourceSHA256?: string | null;
  calibration?: CrossArchRouterCalibrationInput;
  scaleSearchOptions?: Fp4ScaleSearchOptions;
}

export interface CalibrateRouterRowResult {
  nextRouterBytes?: Uint8Array;
  beforeFloats?: Float32Array;
  afterFloats?: Float32Array;
  receipt: CrossArchRouterCalibrationReceipt;
}

const DEFAULT_RIDGE_LAMBDA = 1e-2;
const STD_EPS = 1e-9;
const MIN_ACTIVATION_ENERGY = 1e-24;
const CAP_EPS = 1e-9;
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;

function normalizeSha256Hex(
  value: string | null | undefined,
): { ok: true; value: string | null } | { ok: false; error: string } {
  if (value === undefined || value === null) {
    return { ok: true, value: null };
  }
  if (typeof value !== 'string') {
    return { ok: false, error: 'sourceSHA256 must be a 64-character hex SHA-256 digest string' };
  }
  const normalized = value.trim().toLowerCase();
  if (!SHA256_HEX_RE.test(normalized)) {
    return { ok: false, error: 'sourceSHA256 must be a 64-character hex SHA-256 digest' };
  }
  return { ok: true, value: normalized };
}

function makeNoOpReceipt(
  params: CalibrateRouterRowParams,
  status: 'skipped' | 'failed_closed' | 'rejected',
  reason: string,
  provenance = 'none',
  sampleCount = 0,
  beforeRowSha256: string | null = null,
  sourceSHA256?: string | null,
): CrossArchRouterCalibrationReceipt {
  const resolvedSourceSha =
    sourceSHA256 !== undefined
      ? sourceSHA256
      : (() => {
          const calSha = normalizeSha256Hex(params.calibration?.sourceSHA256);
          if (calSha.ok && calSha.value) return calSha.value;
          const paramSha = normalizeSha256Hex(params.sourceSHA256);
          return paramSha.ok ? paramSha.value : null;
        })();
  return {
    schema: 'weightlab.router-calibration-receipt/1',
    status,
    routerUpdated: false,
    sourceSHA256: resolvedSourceSha,
    reason,
    layerIndex: params.layerIndex,
    targetExpertIndex: params.targetExpertIndex,
    routerTensorName: params.routerTensorName,
    routerDtype: params.routerDtype,
    routerOrientation: params.routerOrientation,
    initSource: 'none',
    activationProvenance: provenance,
    sampleCount,
    hiddenDim: params.targetHiddenDim,
    ridgeLambda: null,
    procrustesResidual: null,
    procrustesOrthogonalityError: null,
    preTopKOccupancy: null,
    postTopKOccupancy: null,
    preMeanSoftmaxMass: null,
    postMeanSoftmaxMass: null,
    beforeRowSha256,
    afterRowSha256: beforeRowSha256,
    targetTopK: params.targetTopK,
    expertCount: params.expertCount,
  };
}

function validateSamplesMatrix(
  activations: ByotPairedActivations | undefined,
  expectedDim: number,
  label: string,
): { ok: true; flat64: Float64Array; flat32: Float32Array; tokens: number } | { ok: false; error: string } {
  if (!activations || typeof activations !== 'object') {
    return { ok: false, error: `${label} missing` };
  }
  if (typeof activations.tensorName !== 'string' || activations.tensorName.length === 0) {
    return { ok: false, error: `${label}.tensorName must be a non-empty string` };
  }
  const rows = activations.samples;
  if (!Array.isArray(rows) || rows.length === 0) {
    return { ok: false, error: `${label}.samples must be a non-empty 2D array of authentic activations` };
  }
  const tokens = rows.length;
  const flat64 = new Float64Array(tokens * expectedDim);
  const flat32 = new Float32Array(tokens * expectedDim);
  for (let t = 0; t < tokens; t++) {
    const row = rows[t];
    if (!Array.isArray(row) || row.length !== expectedDim) {
      return {
        ok: false,
        error: `${label}.samples[${t}] hidden dimension mismatch: expected ${expectedDim}, got ${Array.isArray(row) ? row.length : typeof row}`,
      };
    }
    const off = t * expectedDim;
    for (let j = 0; j < expectedDim; j++) {
      const v = row[j];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        return {
          ok: false,
          error: `${label}.samples[${t}][${j}] is non-finite (${String(v)})`,
        };
      }
      flat64[off + j] = v;
      flat32[off + j] = v;
    }
  }
  return { ok: true, flat64, flat32, tokens };
}

function allFinite(arr: ArrayLike<number>): boolean {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) return false;
  }
  return true;
}

/**
 * Solve symmetric positive-definite linear system `A x = b` via Cholesky factorization
 * (`A = L L^T`, row-major `n x n`). Returns null if `A` is not numerically SPD.
 */
function solveSpdCholesky(A: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const iOff = i * n;
    for (let j = 0; j <= i; j++) {
      const jOff = j * n;
      let sum = A[iOff + j]!;
      for (let k = 0; k < j; k++) {
        sum -= L[iOff + k]! * L[jOff + k]!;
      }
      if (i === j) {
        if (!Number.isFinite(sum) || sum <= 0) return null;
        L[iOff + j] = Math.sqrt(sum);
      } else {
        const diag = L[jOff + j]!;
        if (diag === 0) return null;
        L[iOff + j] = sum / diag;
      }
    }
  }

  // Forward substitution: L z = b
  const z = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const iOff = i * n;
    let sum = b[i]!;
    for (let k = 0; k < i; k++) {
      sum -= L[iOff + k]! * z[k]!;
    }
    z[i] = sum / L[iOff + i]!;
  }

  // Backward substitution: L^T x = z
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = z[i]!;
    for (let k = i + 1; k < n; k++) {
      sum -= L[k * n + i]! * x[k]!;
    }
    x[i] = sum / L[i * n + i]!;
  }
  return allFinite(x) ? x : null;
}

/**
 * Closed-form ridge least-squares anchored at `wInit`:
 *   argmin_w ||X w - y||_2^2 + lambda ||w - wInit||_2^2
 *
 * Uses primal form `(X^T X + lambda I) dw = X^T r` when `H <= N`, and dual Woodbury form
 * `(X X^T + lambda I) alpha = r; dw = X^T alpha` when `N < H`. Both produce the identical
 * unique minimizer in `O(min(N, H)^3 + N * H * min(N, H))` time.
 */
export function solveAnchoredRidge(
  X: Float64Array,
  N: number,
  H: number,
  y: Float64Array,
  wInit: Float64Array,
  lambda: number,
): Float64Array | null {
  if (N <= 0 || H <= 0 || !Number.isFinite(lambda) || lambda <= 0) {
    return null;
  }
  // Reject non-finite or zero-energy (rank-0) activations before forming X^T X + lambda * I.
  let totalEnergy = 0;
  const totalElems = N * H;
  for (let i = 0; i < totalElems; i++) {
    const v = X[i]!;
    if (!Number.isFinite(v)) return null;
    totalEnergy += v * v;
  }
  if (!Number.isFinite(totalEnergy) || totalEnergy <= MIN_ACTIVATION_ENERGY) {
    return null;
  }

  // r = y - X @ wInit
  const r = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    const xOff = n * H;
    let dot = 0;
    for (let j = 0; j < H; j++) dot += X[xOff + j]! * wInit[j]!;
    r[n] = y[n]! - dot;
  }

  const dw = new Float64Array(H);
  if (H <= N) {
    // Primal: (X^T X + lambda I_H) dw = X^T r
    const A = new Float64Array(H * H);
    const rhs = new Float64Array(H);
    for (let n = 0; n < N; n++) {
      const xOff = n * H;
      const rn = r[n]!;
      for (let i = 0; i < H; i++) {
        const xi = X[xOff + i]!;
        rhs[i]! += xi * rn;
        if (xi === 0) continue;
        const aOff = i * H;
        for (let j = i; j < H; j++) {
          A[aOff + j]! += xi * X[xOff + j]!;
        }
      }
    }
    for (let i = 0; i < H; i++) {
      A[i * H + i]! += lambda;
      for (let j = i + 1; j < H; j++) {
        A[j * H + i] = A[i * H + j]!;
      }
    }
    const solved = solveSpdCholesky(A, rhs, H);
    if (!solved) return null;
    dw.set(solved);
  } else {
    // Dual (Woodbury): (X X^T + lambda I_N) alpha = r, dw = X^T alpha
    const G = new Float64Array(N * N);
    for (let i = 0; i < N; i++) {
      const iOff = i * H;
      for (let j = i; j < N; j++) {
        const jOff = j * H;
        let dot = 0;
        for (let d = 0; d < H; d++) dot += X[iOff + d]! * X[jOff + d]!;
        G[i * N + j] = dot;
        G[j * N + i] = dot;
      }
      G[i * N + i]! += lambda;
    }
    const alpha = solveSpdCholesky(G, r, N);
    if (!alpha) return null;
    for (let n = 0; n < N; n++) {
      const an = alpha[n]!;
      if (an === 0) continue;
      const xOff = n * H;
      for (let j = 0; j < H; j++) {
        dw[j]! += X[xOff + j]! * an;
      }
    }
  }

  const wCal = new Float64Array(H);
  for (let j = 0; j < H; j++) {
    wCal[j] = wInit[j]! + dw[j]!;
  }
  return allFinite(wCal) ? wCal : null;
}

interface SlotRoutingStats {
  topKOccupancy: number;
  meanSoftmaxMass: number;
}

/**
 * Evaluate exact top-k selection occupancy and mean selected softmax mass for `slot`
 * over `N` tokens given precomputed competitor logits `baseLogits[n * E + j]` and
 * slot logits `slotLogits[n]`.
 *
 * Tie-breaking: higher logit wins; exact ties break in favor of lower slot index
 * (matching WeightLab Studio Native router audition semantics).
 */
function evaluateSlotRouting(
  baseLogits: Float64Array,
  slotLogits: Float64Array,
  N: number,
  E: number,
  K: number,
  slot: number,
): SlotRoutingStats {
  const safeK = Math.max(1, Math.min(E, K));
  let selectedTokens = 0;
  let totalMass = 0;
  const order = new Int32Array(E);

  for (let n = 0; n < N; n++) {
    const rowOff = n * E;
    for (let e = 0; e < E; e++) order[e] = e;
    const scoreOf = (e: number) => (e === slot ? slotLogits[n]! : baseLogits[rowOff + e]!);
    order.sort((a, b) => {
      const diff = scoreOf(b) - scoreOf(a);
      return diff !== 0 ? diff : a - b;
    });

    let inTopK = false;
    let maxLogit = -Infinity;
    for (let k = 0; k < safeK; k++) {
      const idx = order[k]!;
      if (idx === slot) inTopK = true;
      const s = scoreOf(idx);
      if (s > maxLogit) maxLogit = s;
    }
    if (inTopK) {
      selectedTokens++;
      let denom = 0;
      for (let k = 0; k < safeK; k++) {
        denom += Math.exp(scoreOf(order[k]!) - maxLogit);
      }
      if (denom > 0) {
        totalMass += Math.exp(slotLogits[n]! - maxLogit) / denom;
      }
    }
  }

  return {
    topKOccupancy: N > 0 ? selectedTokens / N : 0,
    meanSoftmaxMass: N > 0 ? totalMass / N : 0,
  };
}

function meanAndStd(values: Float64Array): { mean: number; std: number } {
  const n = values.length;
  if (n === 0) return { mean: 0, std: 0 };
  let sum = 0;
  for (let i = 0; i < n; i++) sum += values[i]!;
  const mean = sum / n;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const d = values[i]! - mean;
    sq += d * d;
  }
  return { mean, std: Math.sqrt(sq / n) };
}

/**
 * Transport donor router row (or initialize from target slot for dense FFN donors) and
 * calibrate its logits over authentic target layer activations via closed-form ridge
 * least-squares.
 *
 * Strictly zero synthetic probes or synthetic distillation traces. Fails closed and leaves
 * the router untouched whenever authentic activation samples are missing, non-finite, or
 * mismatched in hidden dimension.
 */
export async function calibrateTransplantedRouterRow(
  params: CalibrateRouterRowParams,
): Promise<CalibrateRouterRowResult> {
  const {
    targetExpertIndex,
    expertCount,
    targetTopK,
    targetHiddenDim,
    srcHiddenDim,
    donorIsDenseFFN,
    routerDtype,
    routerOrientation,
    targetRouterRows,
    targetSlotRawBytes,
    donorRouterRow,
    calibration,
    scaleSearchOptions,
  } = params;

  const beforeRowSha256 = targetSlotRawBytes ? await sha256Hex(targetSlotRawBytes) : null;

  if (!calibration) {
    return {
      receipt: makeNoOpReceipt(
        params,
        'skipped',
        'No authentic target activation samples supplied; router weights left unchanged.',
        'none',
        0,
        beforeRowSha256,
      ),
    };
  }

  const provenance =
    calibration.activationProvenance && calibration.activationProvenance.trim().length > 0
      ? calibration.activationProvenance.trim()
      : calibration.targetActivations?.tensorName?.trim() || 'none';

  const calShaCheck = normalizeSha256Hex(calibration.sourceSHA256);
  if (!calShaCheck.ok) {
    return {
      receipt: makeNoOpReceipt(
        params,
        'failed_closed',
        `${calShaCheck.error}; router left unchanged.`,
        provenance,
        0,
        beforeRowSha256,
        null,
      ),
    };
  }
  const paramShaCheck = normalizeSha256Hex(params.sourceSHA256);
  if (!paramShaCheck.ok) {
    return {
      receipt: makeNoOpReceipt(
        params,
        'failed_closed',
        `${paramShaCheck.error}; router left unchanged.`,
        provenance,
        0,
        beforeRowSha256,
        null,
      ),
    };
  }
  if (calShaCheck.value && paramShaCheck.value && calShaCheck.value !== paramShaCheck.value) {
    return {
      receipt: makeNoOpReceipt(
        params,
        'failed_closed',
        'sourceSHA256 mismatch between calibration input and target checkpoint; router left unchanged.',
        provenance,
        0,
        beforeRowSha256,
        null,
      ),
    };
  }
  const boundSourceSHA256 = calShaCheck.value ?? paramShaCheck.value;

  if (provenance === 'none' || provenance === 'unrecorded') {
    return {
      receipt: makeNoOpReceipt(
        params,
        'failed_closed',
        'Calibration requires an authentic activationProvenance label; router left unchanged.',
        provenance,
        0,
        beforeRowSha256,
        boundSourceSHA256,
      ),
    };
  }

  // Fail closed if target router tensor is unavailable or geometry is invalid.
  if (
    routerOrientation === 'unavailable' ||
    !routerDtype ||
    !targetRouterRows ||
    !targetSlotRawBytes ||
    targetRouterRows.length !== expertCount ||
    targetExpertIndex < 0 ||
    targetExpertIndex >= expertCount
  ) {
    return {
      receipt: makeNoOpReceipt(
        params,
        'failed_closed',
        'Target layer has no compatible 2D router weight matrix; router left unchanged.',
        provenance,
        0,
        beforeRowSha256,
      ),
    };
  }

  // Validate ridge regularization parameter.
  const ridgeLambda = calibration.ridgeLambda ?? DEFAULT_RIDGE_LAMBDA;
  if (!Number.isFinite(ridgeLambda) || ridgeLambda <= 0) {
    return {
      receipt: makeNoOpReceipt(
        params,
        'failed_closed',
        `Invalid ridgeLambda (${String(ridgeLambda)}): must be finite and > 0; router left unchanged.`,
        provenance,
        0,
        beforeRowSha256,
      ),
    };
  }

  // Validate authentic target activation samples.
  const tgtCheck = validateSamplesMatrix(calibration.targetActivations, targetHiddenDim, 'targetActivations');
  if (!tgtCheck.ok) {
    return {
      receipt: makeNoOpReceipt(
        params,
        'failed_closed',
        `${tgtCheck.error}; router left unchanged.`,
        provenance,
        0,
        beforeRowSha256,
      ),
    };
  }
  const N = tgtCheck.tokens;
  const X = tgtCheck.flat64;

  // Reject zero-energy (rank-0) target activations before forming X^T X + lambda * I.
  let targetEnergy = 0;
  for (let i = 0; i < X.length; i++) {
    const v = X[i]!;
    targetEnergy += v * v;
  }
  if (!Number.isFinite(targetEnergy) || targetEnergy <= MIN_ACTIVATION_ENERGY) {
    return {
      receipt: makeNoOpReceipt(
        params,
        'rejected',
        `Target activations have zero/near-zero energy (sum(x^2)=${targetEnergy.toExponential(3)} <= ${MIN_ACTIVATION_ENERGY.toExponential(0)}); router left unchanged.`,
        provenance,
        N,
        beforeRowSha256,
        boundSourceSHA256,
      ),
    };
  }

  // Validate decoded target router rows are finite and match targetHiddenDim.
  for (let e = 0; e < expertCount; e++) {
    const row = targetRouterRows[e];
    if (!row || row.length !== targetHiddenDim || !allFinite(row)) {
      return {
        receipt: makeNoOpReceipt(
          params,
          'failed_closed',
          `Target router row ${e} has invalid length or non-finite values; router left unchanged.`,
          provenance,
          N,
          beforeRowSha256,
        ),
      };
    }
  }

  const targetSlotRow = targetRouterRows[targetExpertIndex]!;

  // Step 1: Initialize w_init in target hidden space.
  // - MoE donor: transport donor router row via semi-orthogonal Procrustes map T (w_init = w_donor @ T).
  // - Dense FFN donor: initialize directly from target slot router row.
  const wInit = new Float64Array(targetHiddenDim);
  let initSource: 'procrustes_donor_row' | 'target_slot_row' = 'target_slot_row';
  let procrustesResidual: number | null = null;
  let procrustesOrthogonalityError: number | null = null;

  if (!donorIsDenseFFN && donorRouterRow) {
    if (donorRouterRow.length !== srcHiddenDim || !allFinite(donorRouterRow)) {
      return {
        receipt: makeNoOpReceipt(
          params,
          'failed_closed',
          `Donor router row has invalid length or non-finite values; router left unchanged.`,
          provenance,
          N,
          beforeRowSha256,
        ),
      };
    }

    let T: Float64Array | Float32Array | null = null;
    if (calibration.alignmentMap) {
      if (calibration.alignmentMap.length !== srcHiddenDim * targetHiddenDim) {
        return {
          receipt: makeNoOpReceipt(
            params,
            'failed_closed',
            `alignmentMap length ${calibration.alignmentMap.length} != srcHiddenDim*targetHiddenDim (${srcHiddenDim * targetHiddenDim}); router left unchanged.`,
            provenance,
            N,
            beforeRowSha256,
          ),
        };
      }
      if (!allFinite(calibration.alignmentMap)) {
        return {
          receipt: makeNoOpReceipt(
            params,
            'failed_closed',
            'alignmentMap contains non-finite values; router left unchanged.',
            provenance,
            N,
            beforeRowSha256,
          ),
        };
      }
      T = calibration.alignmentMap;
    } else if (calibration.donorActivations) {
      const srcCheck = validateSamplesMatrix(calibration.donorActivations, srcHiddenDim, 'donorActivations');
      if (!srcCheck.ok) {
        return {
          receipt: makeNoOpReceipt(
            params,
            'failed_closed',
            `${srcCheck.error}; router left unchanged.`,
            provenance,
            N,
            beforeRowSha256,
          ),
        };
      }
      if (srcCheck.tokens !== N) {
        return {
          receipt: makeNoOpReceipt(
            params,
            'failed_closed',
            `Paired activation token count mismatch: donor=${srcCheck.tokens}, target=${N}; router left unchanged.`,
            provenance,
            N,
            beforeRowSha256,
          ),
        };
      }
      let donorEnergy = 0;
      for (let i = 0; i < srcCheck.flat64.length; i++) {
        const v = srcCheck.flat64[i]!;
        donorEnergy += v * v;
      }
      if (!Number.isFinite(donorEnergy) || donorEnergy <= MIN_ACTIVATION_ENERGY) {
        return {
          receipt: makeNoOpReceipt(
            params,
            'rejected',
            `Donor activations have zero/near-zero energy (sum(x^2)=${donorEnergy.toExponential(3)} <= ${MIN_ACTIVATION_ENERGY.toExponential(0)}); router left unchanged.`,
            provenance,
            N,
            beforeRowSha256,
            boundSourceSHA256,
          ),
        };
      }
      if (Math.min(srcHiddenDim, targetHiddenDim) > JACOBI_EIGH_MAX_DIM) {
        return {
          receipt: makeNoOpReceipt(
            params,
            'failed_closed',
            `Online rectangularProcrustes requires min(dSrc, dTgt) <= ${JACOBI_EIGH_MAX_DIM} (got min(${srcHiddenDim}, ${targetHiddenDim})); supply a precomputed alignmentMap; router left unchanged.`,
            provenance,
            N,
            beforeRowSha256,
          ),
        };
      }
      const proc = rectangularProcrustes(srcCheck.flat32, tgtCheck.flat32, N, srcHiddenDim, targetHiddenDim);
      T = proc.T;
      procrustesResidual = proc.residual;
      procrustesOrthogonalityError = proc.orthogonalityError;
    } else if (srcHiddenDim === targetHiddenDim) {
      // Same hidden dimension without an explicit map: direct identity transport.
      for (let j = 0; j < targetHiddenDim; j++) wInit[j] = donorRouterRow[j]!;
      initSource = 'procrustes_donor_row';
    } else {
      return {
        receipt: makeNoOpReceipt(
          params,
          'failed_closed',
          `MoE donor hiddenDim (${srcHiddenDim}) != target hiddenDim (${targetHiddenDim}) without alignmentMap or donorActivations; router left unchanged.`,
          provenance,
          N,
          beforeRowSha256,
        ),
      };
    }

    if (T) {
      // Row-vector transport: h_tgt ~= h_src @ T => w_init = w_donor @ T ([1 x dTgt])
      for (let j = 0; j < targetHiddenDim; j++) {
        let acc = 0;
        for (let i = 0; i < srcHiddenDim; i++) {
          acc += donorRouterRow[i]! * T[i * targetHiddenDim + j]!;
        }
        wInit[j] = acc;
      }
      initSource = 'procrustes_donor_row';
    }
  } else {
    // Dense FFN donor (or MoE donor without a router tensor): initialize from target slot row.
    for (let j = 0; j < targetHiddenDim; j++) wInit[j] = targetSlotRow[j]!;
    initSource = 'target_slot_row';
  }

  // Step 2: Compute baseline target router logits across all experts on authentic activations.
  const baseLogits = new Float64Array(N * expertCount);
  const zOld = new Float64Array(N);
  const zInit = new Float64Array(N);

  for (let n = 0; n < N; n++) {
    const xOff = n * targetHiddenDim;
    const lOff = n * expertCount;
    for (let e = 0; e < expertCount; e++) {
      const row = targetRouterRows[e]!;
      let dot = 0;
      for (let j = 0; j < targetHiddenDim; j++) dot += X[xOff + j]! * row[j]!;
      baseLogits[lOff + e] = dot;
    }
    zOld[n] = baseLogits[lOff + targetExpertIndex]!;
    let initDot = 0;
    for (let j = 0; j < targetHiddenDim; j++) initDot += X[xOff + j]! * wInit[j]!;
    zInit[n] = initDot;
  }

  const safeK = Math.max(1, Math.min(expertCount, targetTopK));
  const preStats = evaluateSlotRouting(baseLogits, zOld, N, expertCount, safeK, targetExpertIndex);

  // Per-token competitor thresholds (K-th largest other expert logit) and top-(K-1) logsumexp.
  const tau = new Float64Array(N);
  const otherTopLogSumExp = new Float64Array(N);
  const otherScores = new Float64Array(Math.max(0, expertCount - 1));

  for (let n = 0; n < N; n++) {
    const lOff = n * expertCount;
    let idx = 0;
    for (let e = 0; e < expertCount; e++) {
      if (e !== targetExpertIndex) otherScores[idx++] = baseLogits[lOff + e]!;
    }
    otherScores.sort(); // ascending
    if (safeK <= otherScores.length) {
      // K-th largest among other experts
      tau[n] = otherScores[otherScores.length - safeK]!;
    } else {
      tau[n] = -Infinity;
    }
    if (safeK > 1 && otherScores.length > 0) {
      const topOtherCount = Math.min(safeK - 1, otherScores.length);
      const maxOther = otherScores[otherScores.length - 1]!;
      let sumExp = 0;
      for (let k = 0; k < topOtherCount; k++) {
        sumExp += Math.exp(otherScores[otherScores.length - 1 - k]! - maxOther);
      }
      otherTopLogSumExp[n] = maxOther + Math.log(sumExp);
    } else {
      otherTopLogSumExp[n] = -Infinity;
    }
  }

  // Step 3: Construct bounded target logits `y` preserving donor directional ranking while
  // matching target logit scale, top-k occupancy bounds, and selected softmax mass limits.
  const oldDist = meanAndStd(zOld);
  const initDist = meanAndStd(zInit);
  const finiteTau = tau.filter((v) => Number.isFinite(v));
  const tauDist = finiteTau.length > 0 ? meanAndStd(Float64Array.from(finiteTau)) : { mean: 0, std: 1 };
  const targetScale = oldDist.std > STD_EPS ? oldDist.std : tauDist.std > STD_EPS ? tauDist.std : 1.0;

  const y = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    if (initDist.std > STD_EPS) {
      y[n] = oldDist.mean + ((zInit[n]! - initDist.mean) * targetScale) / initDist.std;
    } else {
      y[n] = zOld[n]!;
    }
  }

  // Enforce top-k occupancy bounds via a minimal scalar shift on target logits y (before ridge solve).
  const defaultMaxOcc = Math.min(1, Math.max(preStats.topKOccupancy, safeK / expertCount));
  const maxOcc =
    calibration.maxTopKOccupancy !== undefined && Number.isFinite(calibration.maxTopKOccupancy)
      ? Math.max(0, Math.min(1, calibration.maxTopKOccupancy))
      : defaultMaxOcc;
  const targetOcc =
    calibration.targetTopKOccupancy !== undefined && Number.isFinite(calibration.targetTopKOccupancy)
      ? Math.max(0, Math.min(maxOcc, calibration.targetTopKOccupancy))
      : Math.min(maxOcc, preStats.topKOccupancy);

  if (safeK < expertCount) {
    const margins = new Float64Array(N);
    let currentSelected = 0;
    for (let n = 0; n < N; n++) {
      margins[n] = y[n]! - tau[n]!;
      if (margins[n]! > 0) currentSelected++;
    }
    const maxCount = Math.floor(maxOcc * N + 1e-9);
    const minCount = Math.min(maxCount, Math.round(targetOcc * N));

    if (currentSelected > maxCount || currentSelected < minCount) {
      const sortedDesc = Float64Array.from(margins).sort((a, b) => b - a);
      const desiredCount = currentSelected > maxCount ? maxCount : minCount;
      let shift = 0;
      if (desiredCount <= 0) {
        shift = -(sortedDesc[0]! + 1e-3);
      } else if (desiredCount >= N) {
        shift = -(sortedDesc[N - 1]! - 1e-3);
      } else {
        const boundary = 0.5 * (sortedDesc[desiredCount - 1]! + sortedDesc[desiredCount]!);
        shift = -boundary;
      }
      if (Number.isFinite(shift) && shift !== 0) {
        for (let n = 0; n < N; n++) y[n]! += shift;
      }
    }
  }

  // Enforce selected softmax mass cap so the transplanted slot does not destabilize unselected slots.
  const defaultMaxMass = Math.min(
    0.95,
    Math.max(preStats.meanSoftmaxMass * 1.25, Math.min(0.95, 1.5 / safeK)),
  );
  const maxMass =
    calibration.maxSoftmaxMass !== undefined && Number.isFinite(calibration.maxSoftmaxMass)
      ? Math.max(1e-6, Math.min(0.999999, calibration.maxSoftmaxMass))
      : defaultMaxMass;

  if (safeK > 1) {
    const logitCapOffset = Math.log(maxMass / (1 - maxMass));
    for (let n = 0; n < N; n++) {
      if (Number.isFinite(otherTopLogSumExp[n]!)) {
        const cap = otherTopLogSumExp[n]! + logitCapOffset;
        if (y[n]! > cap) y[n] = cap;
      }
    }
  }

  // Step 4: Closed-form anchored ridge solve.
  const wCal = solveAnchoredRidge(X, N, targetHiddenDim, y, wInit, ridgeLambda);
  if (!wCal) {
    return {
      receipt: makeNoOpReceipt(
        params,
        'failed_closed',
        'Closed-form ridge solve failed numerical SPD check; router left unchanged.',
        provenance,
        N,
        beforeRowSha256,
      ),
    };
  }

  // Step 5: Re-encode calibrated router row in target router dtype and evaluate exact post-encode routing.
  const wCalF32 = Float32Array.from(wCal);
  const nextRouterBytes = encodeFloat32ToTensorBytes(wCalF32, routerDtype, scaleSearchOptions);
  const decodedAfter = decodeTensorBytesToFloat32(nextRouterBytes, routerDtype, targetHiddenDim);
  if (!allFinite(decodedAfter)) {
    return {
      receipt: makeNoOpReceipt(
        params,
        'failed_closed',
        `Re-encoded router row in ${routerDtype} produced non-finite values; router left unchanged.`,
        provenance,
        N,
        beforeRowSha256,
      ),
    };
  }

  const zPost = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    const xOff = n * targetHiddenDim;
    let dot = 0;
    for (let j = 0; j < targetHiddenDim; j++) dot += X[xOff + j]! * decodedAfter[j]!;
    zPost[n] = dot;
  }
  const postStats = evaluateSlotRouting(baseLogits, zPost, N, expertCount, safeK, targetExpertIndex);

  // Re-verify occupancy and softmax-mass caps after quantizing and dequantizing to target dtype.
  const occBreached = postStats.topKOccupancy > maxOcc + CAP_EPS;
  const massBreached = postStats.meanSoftmaxMass > maxMass + CAP_EPS;
  if (occBreached || massBreached) {
    const violations: string[] = [];
    if (occBreached) {
      violations.push(
        `post-quantization topKOccupancy ${(postStats.topKOccupancy * 100).toFixed(2)}% > maxTopKOccupancy ${(maxOcc * 100).toFixed(2)}%`,
      );
    }
    if (massBreached) {
      violations.push(
        `post-quantization meanSoftmaxMass ${(postStats.meanSoftmaxMass * 100).toFixed(2)}% > maxSoftmaxMass ${(maxMass * 100).toFixed(2)}%`,
      );
    }
    return {
      receipt: {
        schema: 'weightlab.router-calibration-receipt/1',
        status: 'rejected',
        routerUpdated: false,
        sourceSHA256: boundSourceSHA256,
        reason: `Rejected after ${routerDtype} quantization: ${violations.join('; ')}; router left unchanged.`,
        layerIndex: params.layerIndex,
        targetExpertIndex,
        routerTensorName: params.routerTensorName,
        routerDtype,
        routerOrientation,
        initSource,
        activationProvenance: provenance,
        sampleCount: N,
        hiddenDim: targetHiddenDim,
        ridgeLambda,
        procrustesResidual,
        procrustesOrthogonalityError,
        preTopKOccupancy: preStats.topKOccupancy,
        postTopKOccupancy: postStats.topKOccupancy,
        preMeanSoftmaxMass: preStats.meanSoftmaxMass,
        postMeanSoftmaxMass: postStats.meanSoftmaxMass,
        beforeRowSha256,
        afterRowSha256: beforeRowSha256,
        targetTopK: safeK,
        expertCount,
      },
    };
  }

  const afterRowSha256 = await sha256Hex(nextRouterBytes);

  return {
    nextRouterBytes,
    beforeFloats: new Float32Array(targetSlotRow),
    afterFloats: decodedAfter,
    receipt: {
      schema: 'weightlab.router-calibration-receipt/1',
      status: 'calibrated',
      routerUpdated: true,
      sourceSHA256: boundSourceSHA256,
      reason: `Calibrated router row via ${initSource} + closed-form ridge (lambda=${ridgeLambda}) over ${N} authentic activations.`,
      layerIndex: params.layerIndex,
      targetExpertIndex,
      routerTensorName: params.routerTensorName,
      routerDtype,
      routerOrientation,
      initSource,
      activationProvenance: provenance,
      sampleCount: N,
      hiddenDim: targetHiddenDim,
      ridgeLambda,
      procrustesResidual,
      procrustesOrthogonalityError,
      preTopKOccupancy: preStats.topKOccupancy,
      postTopKOccupancy: postStats.topKOccupancy,
      preMeanSoftmaxMass: preStats.meanSoftmaxMass,
      postMeanSoftmaxMass: postStats.meanSoftmaxMass,
      beforeRowSha256,
      afterRowSha256,
      targetTopK: safeK,
      expertCount,
    },
  };
}
