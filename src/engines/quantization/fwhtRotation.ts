/**
 * FWHT incoherence-rotation experiment (Phase 4, CONTEXT.md Appendix C §17
 * and Appendix E WP 4.4). EXPERIMENT ONLY: nothing in this module is wired
 * into transplant/moeEngine. A lead may wire it later behind a flag.
 *
 * Math (verified):
 * - Unnormalized Sylvester Hadamard H (radix-2 FWHT, additions/subtractions
 *   only, O(n log n)): H = H^T and H^2 = n*I for n a power of two.
 * - Normalized Q = H / sqrt(n) is orthogonal, symmetric (Q = Q^T), and its
 *   own inverse: Q^2 = I. Orthogonality => norm preservation
 *   (||Qx|| = ||x||) and dot-product invariance ((Qa)·(Qx) = a·x).
 * - QuaRot/QuIP#-style incoherence processing: rotating weight rows by Q
 *   spreads outlier-channel mass across coordinates, reducing kurtosis
 *   (claims: kappa > 200 -> ~3) which improves block quantization. This
 *   module proves the algebra and measures that benefit; it makes no
 *   accuracy claim beyond the measured fixtures in phase4-fwht.test.ts.
 *
 * Limits / honest scope:
 * - Powers of two only for a full-row rotation. For non-power-of-two cols,
 *   `blockwise: true` partitions columns greedily into the largest
 *   power-of-two blocks (e.g. 5120 = 4096 + 1024, 48 = 32 + 16) and rotates
 *   within each block independently. That block-diagonal map is still
 *   orthogonal and norm-preserving, but it is NOT a full Hadamard rotation:
 *   mass never crosses block boundaries, so kurtosis reduction is weaker.
 *   A trailing block of size 1 is the identity. Without `blockwise`, a
 *   non-power-of-two cols throws (no silent padding).
 * - Deterministic Walsh ordering, no randomized sign flips. Appendix C's
 *   formula R = H*diag(s)/sqrt(d) with seeded signs s in {+-1}^d is a
 *   future extension; signs would have to be applied/inverted consistently
 *   on both sides of every fused pair.
 * - SiLU non-fusibility (WP 4.4 gotcha): rotating the intermediate
 *   (post-SiLU) channel space is NOT fusible, because
 *   silu(gate x) * (up x) does not commute with a Hadamard mix. The only
 *   fusion implemented here rotates the hidden axis, which stays linear
 *   across gate/up (pre-activation) and down (post-product).
 * - Full QuaRot wiring additionally needs RMSNorm / residual-stream /
 *   embedding / lm_head handling. That is out of scope here; the fusion
 *   helper below documents the experiment's consistent input+output
 *   hidden-axis rotation and is algebraically exact pre-quantization.
 * - Quantizing rotated weights is a decode -> rotate -> requantize
 *   measurement. Pre-quantization identities are exact; after quantization
 *   they hold only up to quantization error (that error is the point:
 *   measureQuantizationBenefit compares it plain vs rotated).
 * - The MSE benefit is format- and fixture-dependent, not a theorem. In
 *   the phase4-fwht.test.ts probe grid (NVFP4, cols=64): a single outlier
 *   channel x20 wins (rotated/plain MSE ratio 0.78), but a single x50
 *   channel loses (ratio 1.05) because NVFP4's per-16 micro-scales already
 *   localize one extreme subblock, and spreading hurts there; outliers in
 *   every 16-wide subblock win even at x50 (ratio 0.81). Measure before
 *   claiming a benefit for any specific dtype/fixture.
 */
import { isPowerOfTwo } from '../../core/formats/ggufCodec';
import { decodeTensorBytesToFloat32, encodeFloat32ToTensorBytes } from '../../core/formats/quantCodecs';

export { isPowerOfTwo };

export interface RotateRowsOptions {
  /**
   * When true and cols is not a power of two, partition each row into
   * greedy largest-power-of-two blocks and rotate within each block
   * (block-diagonal orthogonal map). When false/omitted, non-power-of-two
   * cols throws.
   */
  blockwise?: boolean;
}

function assertPositiveInt(value: number, name: string): void {
  if (!Number.isInteger(value) || value <= 0) {
    throw new RangeError(`${name} must be a positive integer, got ${value}`);
  }
}

function assertMatrixLength(matrix: Float32Array, rows: number, cols: number): void {
  assertPositiveInt(rows, 'rows');
  assertPositiveInt(cols, 'cols');
  if (matrix.length !== rows * cols) {
    throw new RangeError(
      `matrix length ${matrix.length} does not match rows*cols (${rows}*${cols}=${rows * cols})`,
    );
  }
}

/** Largest power of two <= n (n >= 1). */
function largestPowerOfTwoAtMost(n: number): number {
  let p = 1;
  while (p * 2 <= n) p *= 2;
  return p;
}

/** Greedy largest-power-of-two partition of cols, e.g. 48 -> [32, 16]. */
function partitionIntoPowerOfTwoBlocks(cols: number): number[] {
  const blocks: number[] = [];
  let remaining = cols;
  while (remaining > 0) {
    const block = largestPowerOfTwoAtMost(remaining);
    blocks.push(block);
    remaining -= block;
  }
  return blocks;
}

/** Apply the normalized transform to one segment in place. */
function applyNormalizedSegmentInPlace(a: Float32Array, offset: number, n: number): void {
  fwhtInPlace(a, offset, n);
  const scale = 1 / Math.sqrt(n);
  for (let i = 0; i < n; i++) a[offset + i] *= scale;
}

/**
 * Iterative radix-2 Fast Walsh-Hadamard Transform, in place, UNNORMALIZED
 * (Sylvester ordering). Only additions/subtractions. n must be a power of
 * two and offset+n must fit in `a`; throws RangeError otherwise.
 * Properties: H = H^T, H(Hx) = n*x, ||Hx||^2 = n*||x||^2.
 */
export function fwhtInPlace(a: Float32Array, offset = 0, n: number = a.length): void {
  if (!Number.isInteger(offset) || offset < 0) {
    throw new RangeError(`offset must be a non-negative integer, got ${offset}`);
  }
  if (!isPowerOfTwo(n)) {
    throw new RangeError(`fwhtInPlace length n must be a power of two, got ${n}`);
  }
  if (offset + n > a.length) {
    throw new RangeError(
      `fwhtInPlace segment [${offset}, ${offset + n}) exceeds array length ${a.length}`,
    );
  }
  for (let len = 1; len < n; len <<= 1) {
    const step = len << 1;
    for (let i = 0; i < n; i += step) {
      for (let j = 0; j < len; j++) {
        const u = a[offset + i + j];
        const v = a[offset + i + j + len];
        a[offset + i + j] = u + v;
        a[offset + i + j + len] = u - v;
      }
    }
  }
}

/**
 * Normalized FWHT: copy + unnormalized FWHT + scale 1/sqrt(n).
 * Q = H/sqrt(n) is orthogonal, symmetric, and its own inverse:
 * fwhtNormalized(fwhtNormalized(v)) == v (up to float rounding), and
 * ||fwhtNormalized(v)|| == ||v||. Throws if vec.length is not a power of two.
 * The input is not mutated.
 */
export function fwhtNormalized(vec: Float32Array): Float32Array {
  if (!isPowerOfTwo(vec.length)) {
    throw new RangeError(
      `fwhtNormalized length must be a power of two, got ${vec.length}`,
    );
  }
  const out = new Float32Array(vec);
  applyNormalizedSegmentInPlace(out, 0, out.length);
  return out;
}

/**
 * Return a copy of `matrix` (row-major, rows x cols) with each row rotated
 * by the normalized Hadamard transform.
 *
 * - cols a power of two: one full-row rotation per row.
 * - cols not a power of two and options.blockwise: greedy largest
 *   power-of-two blocks (48 -> 32+16, 5120 -> 4096+1024), each block rotated
 *   independently and normalized by 1/sqrt(blockSize). The result is a
 *   block-diagonal orthogonal map: norm-preserving, but mass does not cross
 *   block boundaries.
 * - cols not a power of two without blockwise: throws RangeError.
 *
 * Norm preservation: ||rotated row|| == ||row|| for every row.
 * The input is not mutated.
 */
export function rotateRowsHadamard(
  matrix: Float32Array,
  rows: number,
  cols: number,
  options?: RotateRowsOptions,
): Float32Array {
  assertMatrixLength(matrix, rows, cols);
  let blocks: number[];
  if (isPowerOfTwo(cols)) {
    blocks = [cols];
  } else if (options?.blockwise) {
    blocks = partitionIntoPowerOfTwoBlocks(cols);
  } else {
    throw new RangeError(
      `rotateRowsHadamard cols=${cols} is not a power of two; ` +
        'pass { blockwise: true } for a block-diagonal rotation or use a power-of-two cols',
    );
  }
  const out = new Float32Array(matrix);
  for (let r = 0; r < rows; r++) {
    const rowStart = r * cols;
    let col = 0;
    for (const block of blocks) {
      applyNormalizedSegmentInPlace(out, rowStart + col, block);
      col += block;
    }
  }
  return out;
}

/**
 * Fuse a hidden-space Hadamard rotation into a SwiGLU expert's
 * gate/up/down weights. EXPERIMENT helper; all three matrices are stored
 * [ffn rows x hidden cols] (downT is down transposed: down is
 * [hidden x ffn], so downT row k is down's column k).
 *
 * Convention (row-vector storage, Q symmetric so the convention saves us):
 * - Input rotation x' = Qx. Exactness needs W' = W Q^T so W'x' = Wx.
 *   Stored row i of W' is row_i(W) Q^T = (Q row_i(W)^T)^T; with Q^T = Q
 *   that is exactly fwhtNormalized(row_i) applied to the stored row.
 *   Dot-product invariance: (Q g)·(Q x) = g·x, so gate/up pre-activations
 *   (and hence silu(gate x) * (up x)) are unchanged. This is the ONLY
 *   fusible place: rotating the post-SiLU intermediate space would not be.
 * - Output rotation y' = Qy (the experiment rotates the output hidden axis
 *   consistently, in addition to the input axis): down' = Q @ down, i.e.
 *   downT' rows = fwhtNormalized(each downT row), because a downT row is a
 *   down column as a vector.
 *
 * So the implementation is: fwhtNormalized every row of gate, up, and
 * downT. Pre-quantization functional identity (tested):
 *   down @ (silu(gate x) ⊙ (up x))
 *     == Q @ down' @ (silu(gate' (Qx)) ⊙ (up' (Qx)))   (Q symmetric: Q^T=Q)
 *
 * Out of scope (documented, WP 4.4): RMSNorm/residual-stream fusion and
 * embedding/lm_head pairs. A production QuaRot rotation must also rotate
 * every other producer/consumer of the residual stream consistently.
 *
 * Requires hidden to be a power of two (full-row rotation); throws
 * RangeError otherwise. Inputs are not mutated; returns fresh copies.
 */
export function fuseRotationIntoGateUpDown(
  gate: Float32Array,
  up: Float32Array,
  downT: Float32Array,
  rows: number /* ffn */,
  hidden: number,
): { gate: Float32Array; up: Float32Array; downT: Float32Array } {
  assertMatrixLength(gate, rows, hidden);
  assertMatrixLength(up, rows, hidden);
  assertMatrixLength(downT, rows, hidden);
  if (!isPowerOfTwo(hidden)) {
    throw new RangeError(
      `fuseRotationIntoGateUpDown hidden=${hidden} is not a power of two; ` +
        'full-row Hadamard fusion requires a power-of-two hidden dim',
    );
  }
  return {
    gate: rotateRowsHadamard(gate, rows, hidden),
    up: rotateRowsHadamard(up, rows, hidden),
    downT: rotateRowsHadamard(downT, rows, hidden),
  };
}

/**
 * Population excess kurtosis over all values: m4/m2^2 - 3, where m2/m4 are
 * the central second/fourth moments. Returns 0 for empty or constant input
 * (m2 = 0). Gaussian => ~0; a single outlier channel drives it large.
 */
export function excessKurtosis(values: Float32Array): number {
  const n = values.length;
  if (n === 0) return 0;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += values[i];
  mean /= n;
  let m2 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = values[i] - mean;
    const d2 = d * d;
    m2 += d2;
    m4 += d2 * d2;
  }
  m2 /= n;
  m4 /= n;
  if (m2 === 0) return 0;
  return m4 / (m2 * m2) - 3;
}

function quantizedRowsMse(source: Float32Array, rows: number, cols: number, dtype: string): number {
  let sse = 0;
  for (let r = 0; r < rows; r++) {
    const start = r * cols;
    const row = source.subarray(start, start + cols);
    const bytes = encodeFloat32ToTensorBytes(row, dtype);
    const decoded = decodeTensorBytesToFloat32(bytes, dtype, cols);
    if (decoded.length < cols) {
      throw new Error(
        `decodeTensorBytesToFloat32('${dtype}') returned ${decoded.length} values for a ${cols}-element row`,
      );
    }
    for (let c = 0; c < cols; c++) {
      const d = row[c] - decoded[c];
      sse += d * d;
    }
  }
  return sse / (rows * cols);
}

/**
 * Measure the quantization benefit of Hadamard rotation on one matrix.
 *
 * Plain path: per-row encode/decode with `dtype`
 * (encodeFloat32ToTensorBytes / decodeTensorBytesToFloat32, which zero-pad
 * a final partial block; decoding with elementCount=cols trims padding)
 * and MSE against the original matrix.
 * Rotated path: rotateRowsHadamard(matrix, rows, cols, { blockwise: true })
 * (full-row when cols is a power of two, block-diagonal otherwise), then
 * the same per-row quantize/dequantize, MSE against the ROTATED matrix.
 * Because the rotation is orthogonal (per block), rotated-domain MSE equals
 * original-domain MSE after inverse-rotating the decoded values
 * (Q^-1 = Q), up to float rounding.
 *
 * Kurtosis is the population excess kurtosis over all matrix values,
 * before (plain) and after (rotated) rotation.
 *
 * Note: importing quantize/dequantize only — this module never edits
 * quantCodecs (GitNexus upstream impact for quantizeBlock is CRITICAL;
 * import-only use is the safe surface).
 */
export function measureQuantizationBenefit(
  matrix: Float32Array,
  rows: number,
  cols: number,
  dtype: string,
): { plainMse: number; rotatedMse: number; plainKurtosis: number; rotatedKurtosis: number } {
  assertMatrixLength(matrix, rows, cols);
  if (typeof dtype !== 'string' || dtype.length === 0) {
    throw new RangeError('dtype must be a non-empty string');
  }
  const rotated = rotateRowsHadamard(matrix, rows, cols, { blockwise: true });
  return {
    plainMse: quantizedRowsMse(matrix, rows, cols, dtype),
    rotatedMse: quantizedRowsMse(rotated, rows, cols, dtype),
    plainKurtosis: excessKurtosis(matrix),
    rotatedKurtosis: excessKurtosis(rotated),
  };
}
