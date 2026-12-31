import { decodeTensorBytesToFloat32, getDtypeSpecForName } from '../../core/formats/quantCodecs';
import { decodePackedFp4 } from '../../core/storage/tensorIO';

/**
 * Expert / neuron bipartite matching (Phase 3, WP 3.3): pure, deterministic
 * linear-assignment primitives with no DOM/store/state dependencies.
 *
 * Algorithm: the classic O(n^3) Hungarian (shortest-augmenting-path) method
 * with u/v potentials (cp-algorithms formulation), run on typed arrays.
 * This is the same complexity class as Jonker-Volgenant; the potentials
 * formulation is used here because it is short, textbook, and auditable
 * against brute force (see `phase3-matching.test.ts`).
 *
 * Rectangular semantics: the smaller side is matched in full
 * (`min(rows, cols)` real pairs); rows/cols on the larger side that lose
 * the assignment are reported as `-1`. Internally rows > cols is handled
 * by transposing, and the problem is padded to a square `N = max(rows, cols)`
 * by dummy rows whose shifted cost is 0. Dummy rows constrain nothing:
 * in a square bijection they always take exactly the columns left over by
 * the real rows, contributing a constant 0, so minimising the padded
 * square problem minimises the real rectangular sum. Dummy assignments
 * are filtered out of every result.
 *
 * Costs may be any finite numbers (negative allowed): all real costs are
 * shifted by the global minimum before solving (the potentials method
 * needs non-negative costs) and dummy cost 0 is in that shifted space.
 * Because the number of real pairs is fixed at `min(rows, cols)`, the
 * shift changes the objective by a constant and does not change the
 * optimum. `totalCost` is always recomputed from the *original* costs
 * over real pairs only. There is no infinity/forbidden sentinel: callers
 * that want forbidden pairs should use a large finite cost.
 *
 * Tie-breaking is deterministic: every scan is in ascending index order
 * and comparisons are strict (`<`), so the smallest row/column index
 * wins ties.
 *
 * Gated-MLP constraint (Git Re-Basin): neuron permutations must be ONE
 * shared permutation across the gate rows, up rows, and down columns.
 * This module does not enforce that coupling by itself — it provides the
 * bipartite solver (usable at expert-slot level here, and at neuron level
 * by the lead) plus {@link applyNeuronPermutation} as the primitive for
 * applying one permutation coherently to all three projections.
 */

export interface AssignmentResult {
  /** Length `rows`; `-1` for unmatched rows (only when rows > cols). */
  rowToCol: number[];
  /** Length `cols`; `-1` for unmatched cols (only when cols > rows). */
  colToRow: number[];
  /** Sum of original costs over real matched pairs only. */
  totalCost: number;
}

export interface ExpertSignatureMatch {
  pairs: { a: number; b: number; distance: number }[];
  unmatchedA: number[];
  unmatchedB: number[];
  method: 'hungarian' | 'greedy';
  totalCost: number;
}

function validateCost(cost: Float64Array, rows: number, cols: number): void {
  if (!Number.isInteger(rows) || rows < 0) {
    throw new RangeError(`rows must be a non-negative integer, got ${rows}`);
  }
  if (!Number.isInteger(cols) || cols < 0) {
    throw new RangeError(`cols must be a non-negative integer, got ${cols}`);
  }
  const needed = rows * cols;
  if (cost.length < needed) {
    throw new RangeError(`cost has ${cost.length} entries but ${rows}x${cols} needs ${needed}`);
  }
  for (let i = 0; i < needed; i++) {
    if (!Number.isFinite(cost[i]!)) {
      throw new TypeError(`cost[${i}] must be finite, got ${cost[i]!}`);
    }
  }
}

/**
 * Square Hungarian solver on a 1-indexed `(n+1) x (n+1)` matrix `a`
 * (row-major, stride n+1) with non-negative entries. Returns the
 * 0-based row -> column assignment. Strict `<` scans give deterministic
 * smallest-index tie-breaking.
 */
function solveSquareHungarian(a: Float64Array, n: number): number[] {
  const m = n;
  const u = new Float64Array(n + 1);
  const v = new Float64Array(m + 1);
  const p = new Int32Array(m + 1); // p[j] = row assigned to column j (1-based), 0 = none
  const way = new Int32Array(m + 1);
  const stride = n + 1;

  for (let i = 1; i <= n; i++) {
    p[0] = i;
    const minv = new Float64Array(m + 1).fill(Infinity);
    const used = new Uint8Array(m + 1);
    let j0 = 0;
    do {
      used[j0] = 1;
      const i0 = p[j0]!;
      let delta = Infinity;
      let j1 = -1;
      const base = i0 * stride;
      const ui0 = u[i0]!;
      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const cur = a[base + j]! - ui0 - v[j]!;
        if (cur < minv[j]!) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j]! < delta) {
          delta = minv[j]!;
          j1 = j;
        }
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) {
          u[p[j]!]! += delta;
          v[j]! -= delta;
        } else {
          minv[j]! -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0]!;
      p[j0] = p[j1]!;
      j0 = j1;
    } while (j0 !== 0);
  }

  const rowToCol = new Array<number>(n).fill(-1);
  for (let j = 1; j <= m; j++) {
    if (p[j]! !== 0) rowToCol[p[j]! - 1] = j - 1;
  }
  return rowToCol;
}

/**
 * Exact minimum-cost rectangular linear assignment (Hungarian, O(n^3)).
 * `cost` is row-major `rows x cols`. See module doc for padding/shift
 * semantics. Throws on non-finite costs or bad dimensions.
 */
export function hungarianAssignment(
  cost: Float64Array,
  rows: number,
  cols: number,
): AssignmentResult {
  validateCost(cost, rows, cols);
  const rowToCol = new Array<number>(rows).fill(-1);
  const colToRow = new Array<number>(cols).fill(-1);
  if (rows === 0 || cols === 0) return { rowToCol, colToRow, totalCost: 0 };

  const transposed = rows > cols;
  const solverRows = transposed ? cols : rows;
  const solverCols = transposed ? rows : cols;
  const n = solverCols; // square size after dummy-row padding

  let minCost = Infinity;
  for (let i = 0; i < rows * cols; i++) if (cost[i]! < minCost) minCost = cost[i]!;

  // 1-indexed square matrix; dummy rows stay 0 (shifted space).
  const a = new Float64Array((n + 1) * (n + 1));
  const stride = n + 1;
  for (let i = 1; i <= solverRows; i++) {
    for (let j = 1; j <= solverCols; j++) {
      const orig = transposed ? cost[(j - 1) * cols + (i - 1)]! : cost[(i - 1) * cols + (j - 1)]!;
      a[i * stride + j] = orig - minCost;
    }
  }

  const solverRowToCol = solveSquareHungarian(a, n);

  // Verify the solver produced a genuine partial permutation of real pairs.
  const seenCol = new Uint8Array(cols);
  for (let sr = 0; sr < solverRows; sr++) {
    const sc = solverRowToCol[sr]!;
    if (sc < 0 || sc >= solverCols) {
      throw new Error(`hungarianAssignment: solver left row ${sr} unassigned`);
    }
    const r = transposed ? sc : sr;
    const c = transposed ? sr : sc;
    if (rowToCol[r] !== -1 || seenCol[c]) {
      throw new Error('hungarianAssignment: solver produced a colliding assignment');
    }
    rowToCol[r] = c;
    colToRow[c] = r;
    seenCol[c] = 1;
  }

  let totalCost = 0;
  for (let r = 0; r < rows; r++) {
    const c = rowToCol[r]!;
    if (c >= 0) totalCost += cost[r * cols + c]!;
  }
  return { rowToCol, colToRow, totalCost };
}

/**
 * Greedy assignment by ascending cost (ties: smallest row, then smallest
 * column). Approximate — NOT optimal in general — but O(rows*cols log)
 * and usable as a fallback for very large problems where the O(n^3)
 * exact solver is too slow. Always a valid partial permutation matching
 * `min(rows, cols)` pairs.
 */
export function greedyAssignment(
  cost: Float64Array,
  rows: number,
  cols: number,
): AssignmentResult {
  validateCost(cost, rows, cols);
  const rowToCol = new Array<number>(rows).fill(-1);
  const colToRow = new Array<number>(cols).fill(-1);
  if (rows === 0 || cols === 0) return { rowToCol, colToRow, totalCost: 0 };

  const indices = Array.from({ length: rows * cols }, (_, i) => i);
  indices.sort((x, y) => {
    const d = cost[x]! - cost[y]!;
    if (d !== 0) return d;
    const rx = Math.floor(x / cols);
    const ry = Math.floor(y / cols);
    if (rx !== ry) return rx - ry;
    return (x % cols) - (y % cols);
  });

  let totalCost = 0;
  for (const idx of indices) {
    const r = Math.floor(idx / cols);
    const c = idx % cols;
    if (rowToCol[r] !== -1 || colToRow[c] !== -1) continue;
    rowToCol[r] = c;
    colToRow[c] = r;
    totalCost += cost[idx]!;
  }
  return { rowToCol, colToRow, totalCost };
}

/** 1 - cosine distance with the documented zero-vector rules. */
function signatureDistance(a: Float32Array, b: Float32Array): number {
  const len = Math.min(a.length, b.length);
  let dot = 0;
  let normA2 = 0;
  let normB2 = 0;
  for (let i = 0; i < len; i++) {
    const x = Number.isFinite(a[i]!) ? a[i]! : 0;
    const y = Number.isFinite(b[i]!) ? b[i]! : 0;
    dot += x * y;
    normA2 += x * x;
    normB2 += y * y;
  }
  const aZero = normA2 === 0;
  const bZero = normB2 === 0;
  if (aZero && bZero) return 0;
  if (aZero || bZero) return 1;
  let cos = dot / (Math.sqrt(normA2) * Math.sqrt(normB2));
  if (cos > 1) cos = 1;
  else if (cos < -1) cos = -1;
  return 1 - cos;
}

/**
 * Match two signature sets by cosine distance (`1 - cos`).
 * Zero-vector rules: both-zero cost 0, exactly-one-zero cost 1.
 * Signatures of different lengths are compared over their common prefix.
 * Uses the exact Hungarian solver unless `max(rows, cols)` exceeds
 * `options.maxExactSize` (default 512), in which case greedy is used.
 */
export function matchExpertsBySignature(
  sigA: Float32Array[],
  sigB: Float32Array[],
  options?: { maxExactSize?: number },
): ExpertSignatureMatch {
  const maxExactSize = options?.maxExactSize ?? 512;
  if (!Number.isInteger(maxExactSize) || maxExactSize < 0) {
    throw new RangeError(`maxExactSize must be a non-negative integer, got ${maxExactSize}`);
  }
  const rows = sigA.length;
  const cols = sigB.length;
  const cost = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      cost[i * cols + j] = signatureDistance(sigA[i]!, sigB[j]!);
    }
  }

  const method: ExpertSignatureMatch['method'] =
    Math.max(rows, cols) > maxExactSize ? 'greedy' : 'hungarian';
  const sol =
    method === 'hungarian' ? hungarianAssignment(cost, rows, cols) : greedyAssignment(cost, rows, cols);

  const pairs: ExpertSignatureMatch['pairs'] = [];
  const unmatchedA: number[] = [];
  for (let i = 0; i < rows; i++) {
    const j = sol.rowToCol[i]!;
    if (j >= 0) pairs.push({ a: i, b: j, distance: cost[i * cols + j]! });
    else unmatchedA.push(i);
  }
  const unmatchedB: number[] = [];
  for (let j = 0; j < cols; j++) if (sol.colToRow[j] === -1) unmatchedB.push(j);

  return { pairs, unmatchedA, unmatchedB, method, totalCost: sol.totalCost };
}

/**
 * Deterministic L2-normalised signature of a projection slice, for
 * matching only (not a faithful decompression). All chunks in
 * `bytesList` are concatenated in order and decoded, then linspace-
 * sampled to `sampleDim` values (indices `round(i*(N-1)/(sampleDim-1))`,
 * index 0 when sampleDim is 1; indices repeat when N < sampleDim) and
 * L2-normalised. A zero decoded vector stays zero; non-finite decoded
 * values are treated as 0.
 *
 * `U8` handling: bytes are decoded as packed FP4 via `decodePackedFp4`
 * with null scales, i.e. unscaled E2M1 nibble values. This deliberately
 * skips per-block/global scales — a signature only needs a consistent
 * representation on both sides of a match, and applying the same
 * unscaled decode to target and donor keeps cosines comparable. It is
 * NOT the true weight values when scales are present in the model.
 * All other dtypes use `decodeTensorBytesToFloat32` with an explicit
 * element count derived from the dtype's block geometry.
 */
export function expertWeightSignature(
  bytesList: Uint8Array[],
  dtype: string,
  sampleDim = 256,
): Float32Array {
  if (!Number.isInteger(sampleDim) || sampleDim <= 0) {
    throw new RangeError(`sampleDim must be a positive integer, got ${sampleDim}`);
  }
  let total = 0;
  for (const chunk of bytesList) if (chunk && chunk.byteLength > 0) total += chunk.byteLength;
  const concat = new Uint8Array(total);
  let off = 0;
  for (const chunk of bytesList) {
    if (!chunk || chunk.byteLength === 0) continue;
    concat.set(chunk, off);
    off += chunk.byteLength;
  }

  let decoded: Float32Array = new Float32Array(0);
  if (total > 0) {
    const upper = dtype.toUpperCase();
    if (upper === 'U8') {
      decoded = decodePackedFp4(concat, null);
    } else {
      const spec = getDtypeSpecForName(upper);
      const count =
        spec.bytesPerBlock > 0 && spec.blockElements > 0
          ? Math.floor(total / spec.bytesPerBlock) * spec.blockElements
          : total;
      decoded = decodeTensorBytesToFloat32(concat, upper, count, count);
    }
  }

  const out = new Float32Array(sampleDim);
  const n = decoded.length;
  if (n > 0) {
    for (let i = 0; i < sampleDim; i++) {
      const idx = sampleDim === 1 ? 0 : Math.round((i * (n - 1)) / (sampleDim - 1));
      const v = decoded[idx]!;
      out[i] = Number.isFinite(v) ? v : 0;
    }
  }
  let norm2 = 0;
  for (let i = 0; i < sampleDim; i++) norm2 += out[i]! * out[i]!;
  const norm = Math.sqrt(norm2);
  if (norm > 0 && Number.isFinite(norm)) {
    for (let i = 0; i < sampleDim; i++) out[i] = out[i]! / norm;
  }
  return out;
}

/**
 * Gather row blocks by a permutation: `out` row `i` is input row
 * `perm[i]` (each row is `rowLength` consecutive floats). Returns a new
 * array; the input is untouched. `perm` must be a full permutation of
 * `0..rowsCount-1`.
 *
 * For gated MLP: call with the SAME `perm` for the gate and up row
 * blocks, and with the same values indexing the down projection's
 * neuron axis (its columns, i.e. row blocks of down-transposed) — that
 * shared permutation is what keeps the SwiGLU function unchanged.
 */
export function applyNeuronPermutation(
  rows: Float32Array,
  rowsCount: number,
  rowLength: number,
  perm: number[],
): Float32Array {
  if (!Number.isInteger(rowsCount) || rowsCount < 0) {
    throw new RangeError(`rowsCount must be a non-negative integer, got ${rowsCount}`);
  }
  if (!Number.isInteger(rowLength) || rowLength < 0) {
    throw new RangeError(`rowLength must be a non-negative integer, got ${rowLength}`);
  }
  if (rows.length !== rowsCount * rowLength) {
    throw new RangeError(
      `rows has ${rows.length} entries but ${rowsCount}x${rowLength} needs ${rowsCount * rowLength}`,
    );
  }
  if (perm.length !== rowsCount) {
    throw new RangeError(`perm has length ${perm.length} but rowsCount is ${rowsCount}`);
  }
  const seen = new Uint8Array(rowsCount);
  for (let i = 0; i < rowsCount; i++) {
    const p = perm[i]!;
    if (!Number.isInteger(p) || p < 0 || p >= rowsCount) {
      throw new RangeError(`perm[${i}] = ${p} is not a valid row index for ${rowsCount} rows`);
    }
    if (seen[p]) throw new RangeError(`perm contains duplicate index ${p}`);
    seen[p] = 1;
  }

  const out = new Float32Array(rows.length);
  for (let dest = 0; dest < rowsCount; dest++) {
    const src = perm[dest]!;
    out.set(rows.subarray(src * rowLength, (src + 1) * rowLength), dest * rowLength);
  }
  return out;
}
