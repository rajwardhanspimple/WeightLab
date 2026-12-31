// Local-Hessian NVFP4 scale selection — Phase 4 Lane B (WP 4.2, CONTEXT.md
// Appendix C item 7 / Appendix E WP 4.2).
//
// Method (NVIDIA ModelOpt local-Hessian announcement): for each 16-element
// NVFP4 micro-block, choose the FP8 (UE4M3) scale `s` minimizing the OUTPUT
// error
//
//   E_b(s) = Δ_b (X_b X_b^T) Δ_b^T,   Δ_b = Q(W_b, s) − W_b,
//
// where X_b holds the calibration inputs for those 16 input channels and
// H_b = X_b X_b^T is the 16×16 second-moment (Gram) block. The joint search
// across micro-blocks is intractable (M^(Cin/16)), so this uses the standard
// block-diagonal approximation: micro-block errors are scored independently
// and cross-block Δ interactions are ignored.
//
// Evidence origin: 'calibration-required'. H_b cannot be derived from the
// weights alone — it must come from BYOT telemetry
// (`ByotTelemetry.localHessianBlocks`, Phase 3) or caller-supplied Grams.
// This module NEVER claims data-free equivalence to calibration: if
// H_b ∝ I (identity / synthetic Gram), the weighted objective degenerates to
// plain SSE and the result is exactly plain MSE scale search — that
// degenerate case is pinned by tests (identity ⇒ fast-mode bytes identical
// to `quantizeBlock`; exhaustive ⇒ weightedError == plainSse and
// MSE ≤ the fast certificate).
//
// Lane A dependency: imports `nearestE2M1Code(v, scale)` and
// `ue4m3Value(code)` from `quantCodecs.ts` (Phase 4 Lane A exports; bodies
// are the historical private `fp4E2M1Code` / `ue4m3ToF32` verbatim).
// `e8m0Value` exists for MXFP4 only and is intentionally unused here.
// The one helper kept local is `f32ToUe4m3Local`, still private upstream —
// it replicates quantCodecs' `f32ToUe4m3` exactly (clamp to [0,448], nearest
// code scanning 0..126) on top of the imported `ue4m3Value`.
//
// Byte layout is GGUF NVFP4, identical to `quantizeBlock(.., 'NVFP4')`:
// 36 bytes = 4 UE4M3 scale bytes (one per 16-elem micro-block) + 32 packed
// nibble bytes; per micro-block byte i holds element i in the low nibble and
// element i+8 in the high nibble. There is no HF/ModelOpt "global" scale in
// GGUF NVFP4 (see CONTEXT.md §7, Appendix C item 7).
//
// Hessian handling (documented, deterministic):
// - Each supplied H is copied and symmetrized, H_sym = (H + H^T)/2. Exact
//   symmetry of the input is NOT required; scoring uses H_sym only.
// - No jitter / diagonal loading is applied (unlike the WP-4.2 sketch's
//   optional `H + λI` guard): adding λI would change reported weighted
//   errors and break the identity ⇒ weightedError == plainSse pin. Instead,
//   after symmetrization, any diagonal entry ≤ 0 throws RangeError — a Gram
//   matrix X X^T must have positive diagonal (per-channel energy), so a
//   non-positive diagonal is corrupt input, not a PSD-repair case. A
//   symmetric matrix with positive diagonal but negative eigenvalues is
//   still scored as-is (Δ^T H Δ may then be negative for some candidate;
//   the argmin is still deterministic). Callers needing PSD repair should
//   repair upstream and document it.
//
// Scope: NVFP4 micro-blocks are 16-wide, so BYOT blocks align exactly only
// at blockSize 16. `localHessianFromByot` returns null for any other size
// (NVFP4-only scope); MXFP4 (32-wide) would need a blockdiag(H16, H16)
// approximation and is out of scope here.

import { f32ToUe4m3, ue4m3Value } from '../../core/formats/quantCodecs';
import type { ByotTelemetry } from '../experts/byotTelemetry';

/** Evidence origin for every Hessian consumed by this module. */
export const LOCAL_HESSIAN_EVIDENCE_ORIGIN = 'calibration-required' as const;

const E2M1_MAG_F64 = new Float64Array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);

/**
 * Branchless, division-free E2M1 code (0..15) using precomputed `invScale = 1 / scale`
 * for `scale > 0`. Matches `nearestE2M1Code(v, scale)` including NaN handling.
 */
function e2m1CodeWithInvScale(v: number, invScale: number): number {
  const a = Math.abs(v) * invScale;
  const magIdx =
    +!(a < 0.25) +
    +!(a < 0.75) +
    +!(a < 1.25) +
    +!(a < 1.75) +
    +!(a < 2.5) +
    +!(a < 3.5) +
    +!(a < 5.0);
  return (v < 0 ? 8 : 0) + magIdx;
}

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

export interface LocalHessianBlockResult {
  /** Global micro-block index (0-based; continues across 64-elem blocks). */
  microBlockIndex: number;
  /** Chosen UE4M3 scale code (0..127; exhaustive search uses 1..127). */
  scaleCode: number;
  /** Decoded UE4M3 scale value for `scaleCode` (0 only for fast-mode code 0). */
  scaleValue: number;
  /** Δ^T H_sym Δ for the chosen scale, in Float64 arithmetic. */
  weightedError: number;
  /** Plain Σ Δ² for the chosen scale (the MSE-search objective). */
  plainSse: number;
}

export interface LocalHessianQuantOptions {
  /**
   * false (default): fast candidate set mirroring `searchNVFP4SubblockScale`
   * — amax/6 code, amax/4 (four-over-six) code, then base ±1..±4, evaluated
   * in that order with strict `<` (earliest candidate wins ties, exactly as
   * in quantCodecs). With H = I this reproduces `quantizeBlock` bytes.
   * true: exhaustive sweep over all UE4M3 codes 1..127, ascending
   * (smallest code wins ties).
   */
  exhaustive?: boolean;
}

// ---------------------------------------------------------------------------
// Validation / Hessian preparation
// ---------------------------------------------------------------------------

const MICRO = 16;
const MICRO_HESSIAN_LEN = MICRO * MICRO; // 256
const BLOCK_ELEMS = 64;
const BLOCK_BYTES = 36;

/**
 * Validate one 16×16 Hessian and return its symmetrized copy (H+H^T)/2.
 * Throws RangeError on wrong length, non-finite entries, or any
 * non-positive diagonal after symmetrization. See header for rationale.
 */
function symmetrizeHessian(h: Float64Array, label: string): Float64Array {
  if (!h || h.length !== MICRO_HESSIAN_LEN) {
    throw new RangeError(
      `${label}: expected a ${MICRO_HESSIAN_LEN}-entry (16x16) Hessian, got length ${h ? h.length : 'none'}`,
    );
  }
  for (let i = 0; i < MICRO_HESSIAN_LEN; i++) {
    if (!Number.isFinite(h[i])) {
      throw new RangeError(`${label}: Hessian entry ${i} is not finite (${h[i]})`);
    }
  }
  const sym = new Float64Array(MICRO_HESSIAN_LEN);
  for (let r = 0; r < MICRO; r++) {
    for (let c = 0; c < MICRO; c++) {
      sym[r * MICRO + c] = (h[r * MICRO + c] + h[c * MICRO + r]) / 2;
    }
  }
  for (let i = 0; i < MICRO; i++) {
    const d = sym[i * MICRO + i]; // symmetrization leaves the diagonal unchanged
    if (!(d > 0)) {
      throw new RangeError(
        `${label}: Hessian diagonal[${i}] must be > 0 after symmetrization, got ${d} (Gram X X^T channels carry positive energy)`,
      );
    }
  }
  return sym;
}

function assertFiniteValues(values: Float32Array, label: string): void {
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) {
      throw new RangeError(`${label}: value[${i}] is not finite (${values[i]})`);
    }
  }
}

// ---------------------------------------------------------------------------
// Candidate scoring
// ---------------------------------------------------------------------------

// Reusable scratch buffers to eliminate per-micro-block heap allocations.
const LH_CAND_SCRATCH = new Int32Array(10);
const LH_DELTA_SCRATCH = new Float64Array(MICRO);
const LH_CODES_SCRATCH = new Uint8Array(MICRO);

function fillFastCandidateCodes(values: Float32Array, offset: number, out: Int32Array): number {
  let amax = 0;
  for (let i = 0; i < MICRO; i++) {
    const v = values[offset + i];
    const av = v < 0 ? -v : v;
    if (av > amax) amax = av;
  }
  const baseCode = f32ToUe4m3(amax / 6);
  let count = 0;
  out[count++] = baseCode;
  const fourOverSix = f32ToUe4m3(amax / 4); // four-over-six candidate (max -> 4 instead of 6)
  if (fourOverSix !== baseCode) {
    out[count++] = fourOverSix;
  }
  for (let delta = 1; delta <= 4; delta++) {
    const lo = baseCode - delta;
    if (lo >= 0 && lo !== fourOverSix) {
      out[count++] = lo;
    }
    const hi = baseCode + delta;
    if (hi <= 127 && hi !== fourOverSix) {
      out[count++] = hi;
    }
  }
  return count;
}

function chooseMicroScaleInto(
  values: Float32Array,
  offset: number,
  hSym: Float64Array,
  exhaustive: boolean,
  outBytes: Uint8Array,
  blockByteOff: number,
  sb: number,
  microBlockIndex: number,
): LocalHessianBlockResult {
  const delta = LH_DELTA_SCRATCH;
  let bestCode: number;
  let bestScale: number;
  let bestWeighted = Infinity;
  let bestPlain = Infinity;

  let candCount: number;
  if (exhaustive) {
    bestCode = 1;
    bestScale = ue4m3Value(1);
    candCount = 127;
  } else {
    candCount = fillFastCandidateCodes(values, offset, LH_CAND_SCRATCH);
    bestCode = LH_CAND_SCRATCH[0];
    bestScale = ue4m3Value(bestCode);
  }

  for (let cIdx = 0; cIdx < candCount; cIdx++) {
    const code = exhaustive ? cIdx + 1 : LH_CAND_SCRATCH[cIdx];
    const scale = ue4m3Value(code);
    let plain = 0;
    if (scale > 0) {
      const invScale = 1 / scale;
      for (let i = 0; i < MICRO; i++) {
        const v = values[offset + i];
        const a = Math.abs(v) * invScale;
        const magIdx =
          +!(a < 0.25) +
          +!(a < 0.75) +
          +!(a < 1.25) +
          +!(a < 1.75) +
          +!(a < 2.5) +
          +!(a < 3.5) +
          +!(a < 5.0);
        const mag = E2M1_MAG_F64[magIdx] * scale;
        const d = (v < 0 ? -mag : mag) - v;
        delta[i] = d;
        plain += d * d;
      }
    } else {
      for (let i = 0; i < MICRO; i++) {
        const v = values[offset + i];
        const d = -v;
        delta[i] = d;
        plain += d * d;
      }
    }
    // weighted = Δ^T H_sym Δ (Float64; JS numbers are Float64).
    let weighted = 0;
    for (let r = 0; r < MICRO; r++) {
      let hd = 0;
      const row = r * MICRO;
      for (let c = 0; c < MICRO; c++) hd += hSym[row + c] * delta[c];
      weighted += delta[r] * hd;
    }
    // Strict `<`: exhaustive iterates ascending (smallest code wins ties);
    // fast iterates in quantCodecs evaluation order (earliest wins ties).
    if (weighted < bestWeighted) {
      bestWeighted = weighted;
      bestPlain = plain;
      bestCode = code;
      bestScale = scale;
    }
  }

  // Encode nibbles exactly like quantizeBlock's NVFP4 branch: `scaleValue || 1`
  // so a chosen code-0 scale packs codes against scale 1 (only reachable in fast
  // mode on a near-zero micro-block, where every value still rounds to code 0).
  const invEncodeScale = 1 / (bestScale !== 0 ? bestScale : 1);
  const codes = LH_CODES_SCRATCH;
  for (let i = 0; i < MICRO; i++) {
    codes[i] = e2m1CodeWithInvScale(values[offset + i], invEncodeScale);
  }
  outBytes[blockByteOff + sb] = bestCode;
  const qBase = blockByteOff + 4 + sb * 8;
  for (let i = 0; i < 8; i++) {
    outBytes[qBase + i] = codes[i] | (codes[i + 8] << 4);
  }

  return {
    microBlockIndex,
    scaleCode: bestCode,
    scaleValue: bestScale,
    weightedError: bestWeighted,
    plainSse: bestPlain,
  };
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Quantize one 64-element NVFP4 block with local-Hessian scale selection.
 *
 * @param values  Exactly 64 finite values (4 micro-blocks of 16).
 * @param hessians Exactly 4 Float64Array(256) Grams H_b = X_b X_b^T, one per
 *        micro-block in order. Evidence origin is calibration
 *        ('calibration-required'): caller-supplied or BYOT — never derived
 *        from the weights. Each is symmetrized internally, see header.
 * @param options `{ exhaustive: true }` sweeps all UE4M3 codes 1..127;
 *        otherwise the quantCodecs fast candidate set is used.
 * @returns 36 GGUF NVFP4 bytes (identical layout to `quantizeBlock`) plus
 *          one LocalHessianBlockResult per micro-block (indices 0..3).
 * @throws RangeError on wrong lengths, non-finite values/Hessian entries,
 *         or a non-positive Hessian diagonal after symmetrization.
 */
export function quantizeNvfp4BlockLocalHessian(
  values: Float32Array,
  hessians: Float64Array[],
  options?: LocalHessianQuantOptions,
): { bytes: Uint8Array; blocks: LocalHessianBlockResult[] } {
  if (!values || values.length !== BLOCK_ELEMS) {
    throw new RangeError(
      `quantizeNvfp4BlockLocalHessian: expected exactly ${BLOCK_ELEMS} values, got ${values ? values.length : 'none'}`,
    );
  }
  if (!hessians || hessians.length !== 4) {
    throw new RangeError(
      `quantizeNvfp4BlockLocalHessian: expected exactly 4 micro-block Hessians (16x16 each), got ${hessians ? hessians.length : 'none'}`,
    );
  }
  assertFiniteValues(values, 'quantizeNvfp4BlockLocalHessian');
  const syms = hessians.map((h, i) => symmetrizeHessian(h, `quantizeNvfp4BlockLocalHessian hessians[${i}]`));

  const bytes = new Uint8Array(BLOCK_BYTES);
  const blocks = new Array<LocalHessianBlockResult>(4);
  const exhaustive = options?.exhaustive === true;
  for (let sb = 0; sb < 4; sb++) {
    blocks[sb] = chooseMicroScaleInto(values, sb * MICRO, syms[sb], exhaustive, bytes, 0, sb, sb);
  }
  return { bytes, blocks };
}

/**
 * Quantize a whole tensor (length a multiple of 64) NVFP4 block by block
 * with local-Hessian scale selection.
 *
 * @param values Finite values, length divisible by 64.
 * @param hessiansByMicroBlock One 16×16 Gram per micro-block, in tensor
 *        order (4 per 64-elem block). Must supply at least
 *        `values.length / 16` entries; extra entries are ignored.
 *        Evidence origin: 'calibration-required' (see block API).
 * @returns Concatenated GGUF NVFP4 bytes (36 per 64 values) and one result
 *          per micro-block with global (tensor-wide) microBlockIndex.
 * @throws RangeError if `values` length is not a positive multiple of 64,
 *         if Hessians are insufficient/invalid, or on non-finite values.
 */
export function quantizeNvfp4TensorLocalHessian(
  values: Float32Array,
  hessiansByMicroBlock: Float64Array[],
  options?: LocalHessianQuantOptions,
): { bytes: Uint8Array; blocks: LocalHessianBlockResult[] } {
  if (!values || values.length === 0 || values.length % BLOCK_ELEMS !== 0) {
    throw new RangeError(
      `quantizeNvfp4TensorLocalHessian: values length must be a positive multiple of ${BLOCK_ELEMS}, got ${values ? values.length : 'none'}`,
    );
  }
  const numBlocks = values.length / BLOCK_ELEMS;
  const needed = numBlocks * 4;
  if (!hessiansByMicroBlock || hessiansByMicroBlock.length < needed) {
    throw new RangeError(
      `quantizeNvfp4TensorLocalHessian: expected at least ${needed} micro-block Hessians for ${values.length} values, got ${hessiansByMicroBlock ? hessiansByMicroBlock.length : 'none'}`,
    );
  }
  assertFiniteValues(values, 'quantizeNvfp4TensorLocalHessian');
  const syms: Float64Array[] = [];
  for (let i = 0; i < needed; i++) {
    syms.push(symmetrizeHessian(hessiansByMicroBlock[i], `quantizeNvfp4TensorLocalHessian hessiansByMicroBlock[${i}]`));
  }

  const bytes = new Uint8Array(numBlocks * BLOCK_BYTES);
  const blocks = new Array<LocalHessianBlockResult>(needed);
  const exhaustive = options?.exhaustive === true;
  for (let b = 0; b < numBlocks; b++) {
    const byteOff = b * BLOCK_BYTES;
    const valBlockOff = b * BLOCK_ELEMS;
    for (let sb = 0; sb < 4; sb++) {
      const microIndex = b * 4 + sb;
      blocks[microIndex] = chooseMicroScaleInto(
        values,
        valBlockOff + sb * MICRO,
        syms[microIndex],
        exhaustive,
        bytes,
        byteOff,
        sb,
        microIndex,
      );
    }
  }
  return { bytes, blocks };
}

/**
 * Adapt a BYOT telemetry object's local-Hessian blocks to Float64Array[].
 *
 * Returns null (no usable Hessian — caller should fall back to plain MSE
 * and badge it as such, never as calibration evidence) when:
 * - the telemetry carries no `localHessianBlocks`, or
 * - its `tensorName` does not match `tensorName`, or
 * - its `blockSize` is not 16. NVFP4 micro-blocks are 16-wide, so this
 *   adapter is NVFP4-only; other BYOT block sizes (e.g. 32 for MXFP4-style
 *   Grams) are deliberately unsupported here rather than reshaped/guessed.
 *
 * On a match, each flat `number[]` block is copied to a Float64Array.
 * Throws RangeError if a matching block has the wrong length (!= 256) or a
 * non-finite entry — corrupt calibration data fails closed instead of being
 * silently dropped. Symmetry/diagonal validation happens in the quantize
 * functions (symmetrized copy; diagonal > 0 required).
 */
export function localHessianFromByot(t: ByotTelemetry, tensorName: string): Float64Array[] | null {
  const raw = t?.localHessianBlocks;
  if (!raw) return null;
  const entry = Array.isArray(raw) ? raw.find((item) => item.tensorName === tensorName) : raw;
  if (!entry) return null;
  if (entry.tensorName !== tensorName) return null;
  if (entry.blockSize !== MICRO) return null;
  if (!Array.isArray(entry.blocks)) {
    throw new RangeError(`localHessianFromByot: blocks for tensor "${tensorName}" is not an array`);
  }
  return entry.blocks.map((block: number[], i: number) => {
    if (!block || block.length !== MICRO_HESSIAN_LEN) {
      throw new RangeError(
        `localHessianFromByot: block ${i} for tensor "${tensorName}" expected ${MICRO_HESSIAN_LEN} entries (16x16), got ${block ? block.length : 'none'}`,
      );
    }
    const out = new Float64Array(MICRO_HESSIAN_LEN);
    for (let k = 0; k < MICRO_HESSIAN_LEN; k++) {
      const v = block[k];
      if (!Number.isFinite(v)) {
        throw new RangeError(`localHessianFromByot: block ${i} entry ${k} is not finite (${v})`);
      }
      out[k] = v;
    }
    return out;
  });
}
