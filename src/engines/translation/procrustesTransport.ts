/**
 * Rectangular orthogonal Procrustes transport + ACTMat covariance cores (Phase 3, WP 3.4).
 *
 * This is a NEW core-only module. It does not modify the legacy
 * `coupled_svd_procrustes` path in `moeEngine.ts` (`projectHiddenVectorOrthonormal`,
 * a deterministic stride fold) — saved strategies keep their historical behaviour.
 *
 * ## Conventions (load-bearing — pinned by `phase3-procrustes.test.ts`)
 *
 * Activations are ROW vectors: `H` is `[tokens x dim]`, one token per row.
 * A weight matrix `W` is stored `[dout x din]` and acts as `H @ W^T`
 * (row token `x` maps to `x @ W^T`, i.e. column `W @ x`).
 *
 * `rectangularProcrustes(srcAct, tgtAct, ...)` returns `T` of shape
 * `[dSrc x dTgt]` reducing `||H_src @ T - H_tgt||_F` over semi-orthogonal
 * `T`, i.e. row activations transport as `h_tgt ~= h_src @ T`:
 *  - `dSrc <= dTgt`: `T @ T^T = I_{dSrc}` (orthonormal rows; isometric embedding),
 *  - `dSrc >  dTgt`: `T^T @ T = I_{dTgt}` (orthonormal columns).
 * With cross-covariance `C = H_src^T @ H_tgt = U Σ V^T` (thin SVD), start at `T = U @ V^T`.
 *
 * ## Task-vector transport orientation (derived, then test-pinned)
 *
 * Let `Tin  : [dinA  x dinB ]` and `Tout : [doutA x doutB]` be the maps above for
 * the layer's input and output activations (`h_B ~= h_A @ T`). A task vector
 * `tauA` (`[doutA x dinA]`, a weight *update*, not base weights) must satisfy,
 * for corresponding tokens,
 *
 *   `h_in_B @ tauB^T  ~=  (h_in_A @ tauA^T) @ Tout`
 *                        (delta output of A, transported to B output coords).
 *
 * Since `h_in_B ~= h_in_A @ Tin`, the left side is `h_in_A @ (Tin @ tauB^T)`.
 * Matching coefficients and transposing gives `tauB @ Tin^T = Tout^T @ tauA`,
 * hence the transported update used here:
 *
 *   **`tauB = Tout^T @ tauA @ Tin`**  (`[doutB x dinB]`)
 *
 * In the expanding case (`dinB >= dinA`, `doutB >= doutA`, both maps row-
 * orthonormal) this is exact: `Tin @ Tin^T = I` and `Tout @ Tout^T = I`, so the
 * functional identity above holds token-for-token and `||tauB||_F = ||tauA||_F`.
 * In the shrinking case it is the least-squares/projection transport
 * (`||tauB||_F <= ||tauA||_F`; components outside the target row space are dropped).
 *
 * Note on the Theseus paper formula `tauB = T_out @ tauA @ T_in^T`
 * (Rinaldi et al., arXiv:2602.12952, CONTEXT.md Appendix C §11): that formula is
 * stated for maps defined in the *opposite* direction (B->A) / transposed weight
 * storage. With this module's `T` shapes (`Tout` is `[doutA x doutB]`) the literal
 * paper product does not even type-check against `[doutA x dinA]`. Orientation is
 * therefore pinned functionally in tests, not by copying the paper's letters.
 *
 * ## Caps
 *
 * `jacobiEigh` is cyclic Jacobi: `O(d^3)` work per sweep. It is capped at
 * `d <= JACOBI_EIGH_MAX_DIM (256)`. `svdViaGram` only ever eigendecomposes the
 * smaller Gram matrix, whose dimension is `k = min(rows, cols)`, so it inherits
 * the cap `k <= 256`. ACTMat covariance helpers use the same cap, since a full
 * `dim x dim` covariance is only useful here together with its eigendecomposition.
 */

/** Maximum dimension for the cyclic-Jacobi eigensolver (O(d^3) per sweep). */
export const JACOBI_EIGH_MAX_DIM = 256;

export interface JacobiEighResult {
  /** Eigenvalues, descending. Length `d`. */
  values: Float64Array;
  /** `d x d` row-major; COLUMN `j` is the eigenvector for `values[j]`. */
  vectors: Float64Array;
}

export interface SvdViaGramResult {
  /** `rows x k`, orthonormal columns. */
  U: Float64Array;
  /** Singular values, descending, length `k = min(rows, cols)`. */
  S: Float64Array;
  /** `k x cols`, orthonormal rows. */
  Vt: Float64Array;
  k: number;
}

export type ProcrustesTransportMode = 'orthogonal' | 'whitened';

export interface RandomizedSvdOptions {
  /** Target rank `r <= min(rows, cols)`. Defaults to `min(rows, cols, 128)`. */
  targetRank?: number;
  /** Oversampling columns `p`. Defaults to 16. */
  oversampling?: number;
  /** Subspace power iterations `q`. Defaults to 2. */
  powerIterations?: number;
  /** Deterministic PRNG seed. Defaults to 0x574c5356. */
  seed?: number;
}

export interface ScalableSvdOptions extends RandomizedSvdOptions {
  /** `'auto'` (default), `'exact'`, or `'randomized'`. */
  svdMode?: 'auto' | 'exact' | 'randomized';
}

export interface RectangularProcrustesOptions extends ScalableSvdOptions {
  /**
   * Basis transport mode:
   * - `'orthogonal'` (default): semi-orthogonal polar factor `U V^T`.
   * - `'whitened'`: ridge-whitened source covariance `(G_src + lambda I)^{-1/2} C`
   *   projected to a semi-orthogonal map (reduces shrinking-case anisotropy error).
   */
  mode?: ProcrustesTransportMode;
  /** Relative ridge regularization factor for `'whitened'` (default `1e-4`, must be >= 0). */
  ridge?: number;
}

export interface RectangularProcrustesResult {
  /** `[dSrc x dTgt]` transport map, `h_tgt ~= h_src @ T`. */
  T: Float64Array;
  /** `||H_src @ T - H_tgt||_F / ||H_tgt||_F` (see zero-target note in fn doc). */
  residual: number;
  /** `||T T^T - I||_F` if `dSrc <= dTgt`, else `||T^T T - I||_F` (for CCA, measured on the semi-orthogonal canonical factor). */
  orthogonalityError: number;
  /** Transport mode used. */
  mode?: ProcrustesTransportMode;
  /** Canonical correlations when `mode === 'cca'`. */
  canonicalCorrelations?: Float64Array;
  /** Effective rank used in the solve. */
  rankUsed?: number;
}

function assertFiniteArray(values: ArrayLike<number>, label: string): void {
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) {
      throw new RangeError(`${label} must contain only finite values (index ${i} = ${values[i]})`);
    }
  }
}

/**
 * Cyclic Jacobi eigensolver for a real symmetric matrix, WITH eigenvectors.
 *
 * Reuses the rotation pattern of `computeSymmetricEigenvaluesDesc`
 * (`moeHealthEngine.ts:544`) but accumulates the rotation product `V`, so
 * `A ~= V @ diag(values) @ V^T` with orthonormal columns in `V`.
 *
 * - `matrix`: `d x d` row-major, symmetrised internally `(A + A^T) / 2`.
 * - `values` are returned DESCENDING and are NOT clamped (general symmetric
 *   matrices may have negative eigenvalues; Gram callers clamp themselves).
 * - Cap: `1 <= d <= 256` (`JACOBI_EIGH_MAX_DIM`); cost is O(d^3) per sweep.
 *
 * @throws RangeError on bad dimension, wrong length, or non-finite entries.
 */
export function jacobiEigh(matrix: Float64Array, d: number): JacobiEighResult {
  if (!Number.isInteger(d) || d < 1 || d > JACOBI_EIGH_MAX_DIM) {
    throw new RangeError(
      `jacobiEigh: d must be an integer in [1, ${JACOBI_EIGH_MAX_DIM}] (O(d^3) sweeps), got ${d}`,
    );
  }
  if (matrix.length !== d * d) {
    throw new RangeError(`jacobiEigh: matrix length ${matrix.length} != d*d (${d * d})`);
  }
  assertFiniteArray(matrix, 'jacobiEigh matrix');

  // Symmetrised working copy.
  const A = new Float64Array(d * d);
  for (let i = 0; i < d; i++) {
    for (let j = i; j < d; j++) {
      const v = i === j ? matrix[i * d + j]! : (matrix[i * d + j]! + matrix[j * d + i]!) / 2;
      A[i * d + j] = v;
      A[j * d + i] = v;
    }
  }
  const V = new Float64Array(d * d);
  for (let i = 0; i < d; i++) V[i * d + i] = 1;

  if (d === 1) {
    return { values: new Float64Array([A[0]!]), vectors: V };
  }

  let scale = 0;
  for (let i = 0; i < A.length; i++) scale += A[i]! * A[i]!;
  scale = Math.sqrt(scale);
  if (scale === 0) {
    return { values: new Float64Array(d), vectors: V };
  }

  const maxSweeps = 60;
  const offTol = 1e-14 * scale;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let offSq = 0;
    for (let p = 0; p < d - 1; p++) {
      for (let q = p + 1; q < d; q++) {
        const v = A[p * d + q]!;
        offSq += v * v;
      }
    }
    if (Math.sqrt(offSq) <= offTol) break;

    for (let p = 0; p < d - 1; p++) {
      for (let q = p + 1; q < d; q++) {
        const apq = A[p * d + q]!;
        if (apq === 0) continue;
        const app = A[p * d + p]!;
        const aqq = A[q * d + q]!;
        // Rotation J (Jpp = Jqq = c, Jpq = s, Jqp = -s) with A <- J^T A J
        // annihilating (p,q): t = s/c solves t^2 + 2*tau*t - 1 = 0.
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        // A <- A @ J  (columns p, q)
        for (let i = 0; i < d; i++) {
          const aip = A[i * d + p]!;
          const aiq = A[i * d + q]!;
          A[i * d + p] = c * aip - s * aiq;
          A[i * d + q] = s * aip + c * aiq;
        }
        // A <- J^T @ A  (rows p, q)
        for (let j = 0; j < d; j++) {
          const apj = A[p * d + j]!;
          const aqj = A[q * d + j]!;
          A[p * d + j] = c * apj - s * aqj;
          A[q * d + j] = s * apj + c * aqj;
        }
        // V <- V @ J  (columns p, q) so that diag(A_final) = V^T A_orig V.
        for (let i = 0; i < d; i++) {
          const vip = V[i * d + p]!;
          const viq = V[i * d + q]!;
          V[i * d + p] = c * vip - s * viq;
          V[i * d + q] = s * vip + c * viq;
        }
      }
    }
  }

  // Sort eigenvalues descending (stable tie-break on original index).
  const order = Array.from({ length: d }, (_, i) => i);
  order.sort((a, b) => {
    const diff = A[b * d + b]! - A[a * d + a]!;
    return diff !== 0 ? diff : a - b;
  });
  const values = new Float64Array(d);
  const vectors = new Float64Array(d * d);
  for (let col = 0; col < d; col++) {
    const src = order[col]!;
    values[col] = A[src * d + src]!;
    for (let row = 0; row < d; row++) {
      vectors[row * d + col] = V[row * d + src]!;
    }
  }
  return { values, vectors };
}

/** Deterministic xorshift32 PRNG for randomized SVD (no Math.random). */
function makeDeterministicGaussian(seed: number): () => number {
  let state = (seed >>> 0) || 0x574c5356;
  const nextU01 = () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return ((state >>> 0) + 0.5) / 4294967296;
  };
  return () => {
    const u1 = Math.max(nextU01(), 1e-12);
    const u2 = nextU01();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
}

/**
 * Scalable symmetric eigensolver with NO 256-dimension cap.
 *
 * - For `d <= JACOBI_EIGH_MAX_DIM (256)`: delegates to `jacobiEigh`.
 * - For `d > 256`: Householder tridiagonalization (`tred2`) followed by
 *   implicit QR with Wilkinson shifts (`tql2`), O(d^3) total with deterministic
 *   descending eigenvalue ordering.
 */
export function symmetricEigh(matrix: Float64Array, d: number): JacobiEighResult {
  if (!Number.isInteger(d) || d < 1) {
    throw new RangeError(`symmetricEigh: d must be a positive integer, got ${d}`);
  }
  if (matrix.length !== d * d) {
    throw new RangeError(`symmetricEigh: matrix length ${matrix.length} != d*d (${d * d})`);
  }
  if (d <= JACOBI_EIGH_MAX_DIM) {
    return jacobiEigh(matrix, d);
  }
  assertFiniteArray(matrix, 'symmetricEigh matrix');

  // Symmetrised working copy Z (will hold eigenvectors in columns after tred2 + tql2).
  const Z = new Float64Array(d * d);
  for (let i = 0; i < d; i++) {
    for (let j = i; j < d; j++) {
      const v = i === j ? matrix[i * d + j]! : (matrix[i * d + j]! + matrix[j * d + i]!) / 2;
      Z[i * d + j] = v;
      Z[j * d + i] = v;
    }
  }

  const diag = new Float64Array(d);
  const off = new Float64Array(d);

  // EISPACK/Golub-Van Loan tred2: Householder reduction to symmetric tridiagonal form.
  for (let i = d - 1; i > 0; i--) {
    const l = i - 1;
    let h = 0;
    let scale = 0;
    if (l > 0) {
      for (let k = 0; k <= l; k++) scale += Math.abs(Z[i * d + k]!);
      if (scale === 0) {
        off[i] = Z[i * d + l]!;
      } else {
        for (let k = 0; k <= l; k++) {
          const v = Z[i * d + k]! / scale;
          Z[i * d + k] = v;
          h += v * v;
        }
        let f = Z[i * d + l]!;
        const g = f >= 0 ? -Math.sqrt(h) : Math.sqrt(h);
        off[i] = scale * g;
        h -= f * g;
        Z[i * d + l] = f - g;
        f = 0;
        for (let j = 0; j <= l; j++) {
          Z[j * d + i] = Z[i * d + j]! / h;
          let gSum = 0;
          for (let k = 0; k <= j; k++) gSum += Z[j * d + k]! * Z[i * d + k]!;
          for (let k = j + 1; k <= l; k++) gSum += Z[k * d + j]! * Z[i * d + k]!;
          off[j] = gSum / h;
          f += off[j]! * Z[i * d + j]!;
        }
        const hh = f / (h + h);
        for (let j = 0; j <= l; j++) {
          const fVal = Z[i * d + j]!;
          const gVal = off[j]! - hh * fVal;
          off[j] = gVal;
          const rowOff = j * d;
          for (let k = 0; k <= j; k++) {
            Z[rowOff + k]! -= fVal * off[k]! + gVal * Z[i * d + k]!;
          }
        }
      }
    } else {
      off[i] = Z[i * d + l]!;
    }
    diag[i] = h;
  }
  diag[0] = 0;
  off[0] = 0;

  // Accumulate orthogonal transformation matrix Q in Z.
  for (let i = 0; i < d; i++) {
    const l = i - 1;
    if (diag[i]! !== 0) {
      for (let j = 0; j <= l; j++) {
        let gSum = 0;
        for (let k = 0; k <= l; k++) gSum += Z[i * d + k]! * Z[k * d + j]!;
        for (let k = 0; k <= l; k++) Z[k * d + j]! -= gSum * Z[k * d + i]!;
      }
    }
    diag[i] = Z[i * d + i]!;
    Z[i * d + i] = 1;
    for (let j = 0; j <= l; j++) {
      Z[j * d + i] = 0;
      Z[i * d + j] = 0;
    }
  }

  // Shift off-diagonal down by 1 for tql2: e[0..d-2] = off[1..d-1], e[d-1] = 0.
  for (let i = 1; i < d; i++) off[i - 1] = off[i]!;
  off[d - 1] = 0;

  // EISPACK tql2: implicit QL/QR algorithm with Wilkinson shifts.
  const eps = Number.EPSILON;
  for (let l = 0; l < d; l++) {
    let iter = 0;
    while (true) {
      let m = l;
      for (; m < d - 1; m++) {
        const dd = Math.abs(diag[m]!) + Math.abs(diag[m + 1]!);
        if (Math.abs(off[m]!) <= eps * dd) break;
      }
      if (m === l) break;
      if (++iter > 100) {
        throw new Error(`symmetricEigh: implicit QL did not converge for eigenvalue ${l}`);
      }
      let g = (diag[l + 1]! - diag[l]!) / (2 * off[l]!);
      let r = Math.hypot(g, 1);
      g = diag[m]! - diag[l]! + off[l]! / (g + (g >= 0 ? Math.abs(r) : -Math.abs(r)));
      let s = 1;
      let c = 1;
      let p = 0;
      for (let i = m - 1; i >= l; i--) {
        let f = s * off[i]!;
        const b = c * off[i]!;
        r = Math.hypot(f, g);
        off[i + 1] = r;
        if (r === 0) {
          diag[i + 1]! -= p;
          off[m] = 0;
          break;
        }
        s = f / r;
        c = g / r;
        g = diag[i + 1]! - p;
        r = (diag[i]! - g) * s + 2 * c * b;
        p = s * r;
        diag[i + 1] = g + p;
        g = c * r - b;
        for (let k = 0; k < d; k++) {
          const idx = k * d + i;
          f = Z[idx + 1]!;
          Z[idx + 1] = s * Z[idx]! + c * f;
          Z[idx] = c * Z[idx]! - s * f;
        }
      }
      if (r === 0 && iter > 0) continue;
      diag[l]! -= p;
      off[l] = g;
      off[m] = 0;
    }
  }

  // Sort descending.
  const order = Array.from({ length: d }, (_, i) => i);
  order.sort((a, b) => {
    const diff = diag[b]! - diag[a]!;
    return diff !== 0 ? diff : a - b;
  });
  const values = new Float64Array(d);
  const vectors = new Float64Array(d * d);
  for (let col = 0; col < d; col++) {
    const src = order[col]!;
    values[col] = diag[src]!;
    for (let row = 0; row < d; row++) {
      vectors[row * d + col] = Z[row * d + src]!;
    }
  }
  return { values, vectors };
}

/**
 * Thin column orthonormalization of `A` (`rows x cols`) via two-pass modified
 * Gram-Schmidt, dropping numerically zero columns (`norm <= tol`).
 * Returns `{ Q: [rows x r], R: [r x cols], r }`.
 */
function thinQrMgs(
  A: Float64Array,
  rows: number,
  cols: number,
  tol = 1e-12,
): { Q: Float64Array; R: Float64Array; r: number } {
  const maxR = Math.min(rows, cols);
  const qCols: Float64Array[] = [];
  const rRows: Float64Array[] = [];

  for (let j = 0; j < cols; j++) {
    const v = new Float64Array(rows);
    for (let i = 0; i < rows; i++) v[i] = A[i * cols + j]!;
    const coeffs = new Float64Array(qCols.length);
    for (let pass = 0; pass < 2; pass++) {
      for (let k = 0; k < qCols.length; k++) {
        const q = qCols[k]!;
        let dot = 0;
        for (let i = 0; i < rows; i++) dot += v[i]! * q[i]!;
        coeffs[k]! += dot;
        if (dot !== 0) {
          for (let i = 0; i < rows; i++) v[i]! -= dot * q[i]!;
        }
      }
    }
    let normSq = 0;
    for (let i = 0; i < rows; i++) normSq += v[i]! * v[i]!;
    const norm = Math.sqrt(normSq);
    for (let k = 0; k < qCols.length; k++) {
      rRows[k]![j] = coeffs[k]!;
    }
    if (norm > tol && qCols.length < maxR) {
      const inv = 1 / norm;
      for (let i = 0; i < rows; i++) v[i]! *= inv;
      qCols.push(v);
      const rRow = new Float64Array(cols);
      rRow[j] = norm;
      rRows.push(rRow);
    }
  }

  const r = qCols.length;
  const Q = new Float64Array(rows * r);
  const R = new Float64Array(r * cols);
  for (let k = 0; k < r; k++) {
    const q = qCols[k]!;
    for (let i = 0; i < rows; i++) Q[i * r + k] = q[i]!;
    R.set(rRows[k]!, k * cols);
  }
  return { Q, R, r };
}

/**
 * Computes `r` Householder reflections representing an orthogonal extension
 * `Q = H_0 H_1 ... H_{r-1}` whose first `r` columns equal `U * diag(signs)`.
 * `U` is `[n x r]` with orthonormal columns (`r <= n`).
 */
function householderFromOrthonormalCols(
  U: Float64Array,
  n: number,
  r: number,
): { vs: Float64Array[]; betas: Float64Array; signs: Float64Array } {
  const work = new Float64Array(U);
  const vs: Float64Array[] = [];
  const betas = new Float64Array(r);
  const signs = new Float64Array(r);

  for (let k = 0; k < r; k++) {
    const len = n - k;
    const v = new Float64Array(len);
    let normSq = 0;
    for (let i = 0; i < len; i++) {
      const val = work[(k + i) * r + k]!;
      v[i] = val;
      normSq += val * val;
    }
    const norm = Math.sqrt(normSq);
    if (norm === 0) {
      signs[k] = 1;
      betas[k] = 0;
      vs.push(v);
      continue;
    }
    const s = v[0]! >= 0 ? -norm : norm;
    signs[k] = s >= 0 ? 1 : -1;
    v[0]! -= s;
    let vNormSq = 0;
    for (let i = 0; i < len; i++) vNormSq += v[i]! * v[i]!;
    const beta = vNormSq > 0 ? 2 / vNormSq : 0;
    betas[k] = beta;
    vs.push(v);

    // Apply H_k to remaining columns k+1 .. r-1 of work.
    if (beta !== 0) {
      for (let col = k + 1; col < r; col++) {
        let dot = 0;
        for (let i = 0; i < len; i++) dot += v[i]! * work[(k + i) * r + col]!;
        const scale = beta * dot;
        if (scale !== 0) {
          for (let i = 0; i < len; i++) work[(k + i) * r + col]! -= scale * v[i]!;
        }
      }
    }
  }
  return { vs, betas, signs };
}

/**
 * Completes a rank-`r` orthonormal pair `(Ur [rows x r], Vr [cols x r])`
 * into a full semi-orthogonal matrix `T [rows x cols]` satisfying:
 * - `rows >= cols`: `T^T T = I_{cols}` and `T @ Vr = Ur`,
 * - `rows <  cols`: `T T^T = I_{rows}` and `Ur^T @ T = Vr^T`.
 * Cost: `O(rows * cols * r)` with machine-precision orthogonality (`< 1e-12`).
 */
function completeSemiOrthogonalPolar(
  Ur: Float64Array,
  Vr: Float64Array,
  rows: number,
  cols: number,
  r: number,
): Float64Array {
  const T = new Float64Array(rows * cols);
  const k = Math.min(rows, cols);
  if (r === 0) {
    for (let i = 0; i < k; i++) T[i * cols + i] = 1;
    return T;
  }

  const hhU = householderFromOrthonormalCols(Ur, rows, r);
  const hhV = householderFromOrthonormalCols(Vr, cols, r);

  // Initialize T = [diag(D); 0] (rows >= cols) or [diag(D), 0] (rows < cols).
  for (let i = 0; i < k; i++) {
    T[i * cols + i] = i < r ? hhU.signs[i]! * hhV.signs[i]! : 1;
  }

  // Left-multiply T by Q_U = H_0 H_1 ... H_{r-1} (apply in reverse: k = r-1 down to 0).
  for (let step = r - 1; step >= 0; step--) {
    const beta = hhU.betas[step]!;
    if (beta === 0) continue;
    const v = hhU.vs[step]!;
    const len = rows - step;
    // w[j] = sum_i v[i] * T[(step + i), j]
    const w = new Float64Array(cols);
    for (let i = 0; i < len; i++) {
      const vi = v[i]!;
      if (vi === 0) continue;
      const rowOff = (step + i) * cols;
      for (let j = 0; j < cols; j++) w[j]! += vi * T[rowOff + j]!;
    }
    for (let i = 0; i < len; i++) {
      const factor = beta * v[i]!;
      if (factor === 0) continue;
      const rowOff = (step + i) * cols;
      for (let j = 0; j < cols; j++) T[rowOff + j]! -= factor * w[j]!;
    }
  }

  // Right-multiply T by Q_V^T = G_{r-1} ... G_0 (apply in reverse: k = r-1 down to 0).
  for (let step = r - 1; step >= 0; step--) {
    const beta = hhV.betas[step]!;
    if (beta === 0) continue;
    const v = hhV.vs[step]!;
    const len = cols - step;
    for (let i = 0; i < rows; i++) {
      const rowOff = i * cols + step;
      let dot = 0;
      for (let j = 0; j < len; j++) dot += T[rowOff + j]! * v[j]!;
      const scale = beta * dot;
      if (scale !== 0) {
        for (let j = 0; j < len; j++) T[rowOff + j]! -= scale * v[j]!;
      }
    }
  }

  return T;
}

/**
 * Randomized thin SVD (Halko-Martinsson-Tropp) for large matrices (up to 7168+).
 *
 * Computes `C ~= U @ diag(S) @ Vt` of rank `k = min(rows, cols, targetRank)`
 * with deterministic Gaussian range finder, `oversampling` extra columns, and
 * `powerIterations` subspace iterations.
 */
export function randomizedSvd(
  C: Float64Array,
  rows: number,
  cols: number,
  options?: RandomizedSvdOptions,
): SvdViaGramResult {
  if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows < 1 || cols < 1) {
    throw new RangeError(`randomizedSvd: rows/cols must be positive integers, got ${rows} x ${cols}`);
  }
  if (C.length !== rows * cols) {
    throw new RangeError(`randomizedSvd: C length ${C.length} != rows*cols (${rows * cols})`);
  }
  assertFiniteArray(C, 'randomizedSvd C');

  const minDim = Math.min(rows, cols);
  const targetRank = Math.max(1, Math.min(minDim, options?.targetRank ?? Math.min(minDim, 128)));
  const oversampling = Math.max(0, options?.oversampling ?? 16);
  const powerIterations = Math.max(0, options?.powerIterations ?? 2);
  const l = Math.min(minDim, targetRank + oversampling);
  const gauss = makeDeterministicGaussian(options?.seed ?? 0x574c5356);

  // Build Omega [cols x l] and Y = C @ Omega [rows x l].
  const Omega = new Float64Array(cols * l);
  for (let i = 0; i < Omega.length; i++) Omega[i] = gauss();

  let Y = new Float64Array(rows * l);
  for (let i = 0; i < rows; i++) {
    const cOff = i * cols;
    const yOff = i * l;
    for (let j = 0; j < cols; j++) {
      const cij = C[cOff + j]!;
      if (cij === 0) continue;
      const oOff = j * l;
      for (let p = 0; p < l; p++) Y[yOff + p]! += cij * Omega[oOff + p]!;
    }
  }

  let { Q, r } = thinQrMgs(Y, rows, l);

  // Power iterations: Q = orth(C (C^T Q)) to sharpen singular-value decay.
  for (let iter = 0; iter < powerIterations && r > 0; iter++) {
    // Z = C^T @ Q [cols x r]
    const Z = new Float64Array(cols * r);
    for (let i = 0; i < rows; i++) {
      const cOff = i * cols;
      const qOff = i * r;
      for (let j = 0; j < cols; j++) {
        const cij = C[cOff + j]!;
        if (cij === 0) continue;
        const zOff = j * r;
        for (let p = 0; p < r; p++) Z[zOff + p]! += cij * Q[qOff + p]!;
      }
    }
    const zQr = thinQrMgs(Z, cols, r);
    const Qz = zQr.Q;
    const rz = zQr.r;
    if (rz === 0) break;
    // Y = C @ Qz [rows x rz]
    Y = new Float64Array(rows * rz);
    for (let i = 0; i < rows; i++) {
      const cOff = i * cols;
      const yOff = i * rz;
      for (let j = 0; j < cols; j++) {
        const cij = C[cOff + j]!;
        if (cij === 0) continue;
        const qzOff = j * rz;
        for (let p = 0; p < rz; p++) Y[yOff + p]! += cij * Qz[qzOff + p]!;
      }
    }
    const yQr = thinQrMgs(Y, rows, rz);
    Q = yQr.Q;
    r = yQr.r;
  }

  if (r === 0) {
    return {
      U: new Float64Array(rows * targetRank),
      S: new Float64Array(targetRank),
      Vt: new Float64Array(targetRank * cols),
      k: targetRank,
    };
  }

  // B = Q^T @ C [r x cols]
  const B = new Float64Array(r * cols);
  for (let i = 0; i < rows; i++) {
    const qOff = i * r;
    const cOff = i * cols;
    for (let p = 0; p < r; p++) {
      const qip = Q[qOff + p]!;
      if (qip === 0) continue;
      const bOff = p * cols;
      for (let j = 0; j < cols; j++) B[bOff + j]! += qip * C[cOff + j]!;
    }
  }

  // Exact SVD of small B [r x cols] via B B^T [r x r].
  const G = new Float64Array(r * r);
  for (let i = 0; i < r; i++) {
    for (let j = i; j < r; j++) {
      let acc = 0;
      const bi = i * cols;
      const bj = j * cols;
      for (let c = 0; c < cols; c++) acc += B[bi + c]! * B[bj + c]!;
      G[i * r + j] = acc;
      G[j * r + i] = acc;
    }
  }
  const { values, vectors } = symmetricEigh(G, r);
  const k = Math.min(targetRank, r);
  const S = new Float64Array(k);
  const U = new Float64Array(rows * k);
  const Vt = new Float64Array(k * cols);
  for (let i = 0; i < k; i++) S[i] = Math.sqrt(Math.max(values[i]!, 0));

  // U = Q @ vectors[:, 0..k-1]  [rows x k]
  for (let i = 0; i < rows; i++) {
    const qOff = i * r;
    const uOff = i * k;
    for (let p = 0; p < r; p++) {
      const qip = Q[qOff + p]!;
      if (qip === 0) continue;
      const vOff = p * r;
      for (let c = 0; c < k; c++) U[uOff + c]! += qip * vectors[vOff + c]!;
    }
  }

  // Vt row i = (vectors[:, i]^T @ B) / S[i]
  const tol = S[0]! * Math.sqrt(Math.max(rows, cols) * Number.EPSILON);
  const basisRows: Float64Array[] = [];
  for (let i = 0; i < k; i++) {
    if (S[i]! > tol) {
      const inv = 1 / S[i]!;
      const row = new Float64Array(cols);
      for (let p = 0; p < r; p++) {
        const vp = vectors[p * r + i]!;
        if (vp === 0) continue;
        const bOff = p * cols;
        for (let j = 0; j < cols; j++) row[j]! += vp * B[bOff + j]!;
      }
      for (let j = 0; j < cols; j++) {
        row[j]! *= inv;
        Vt[i * cols + j] = row[j]!;
      }
      basisRows.push(row);
    } else {
      const row = orthonormalComplement(basisRows, cols);
      Vt.set(row, i * cols);
      basisRows.push(row);
    }
  }

  return { U, S, Vt, k };
}

/**
 * One orthonormal vector in R^n orthogonal to `basis` (assumed orthonormal;
 * two modified Gram-Schmidt passes for stability). Picks the standard-basis
 * candidate with the largest residual, so it degrades gracefully.
 * Callers append the result to `basis` before asking for the next one.
 */
function orthonormalComplement(basis: readonly Float64Array[], n: number): Float64Array {
  let best: Float64Array | null = null;
  let bestNorm = 0;
  for (let j = 0; j < n; j++) {
    const v = new Float64Array(n);
    v[j] = 1;
    for (let pass = 0; pass < 2; pass++) {
      for (const b of basis) {
        let dot = 0;
        for (let i = 0; i < n; i++) dot += v[i]! * b[i]!;
        if (dot !== 0) {
          for (let i = 0; i < n; i++) v[i]! -= dot * b[i]!;
        }
      }
    }
    let normSq = 0;
    for (let i = 0; i < n; i++) normSq += v[i]! * v[i]!;
    const norm = Math.sqrt(normSq);
    if (norm > bestNorm) {
      bestNorm = norm;
      best = v;
    }
  }
  if (best === null || bestNorm <= 1e-12) {
    throw new Error('orthonormalComplement: no vector left in the orthogonal complement');
  }
  for (let i = 0; i < n; i++) best[i]! /= bestNorm;
  return best;
}

/**
 * Scalable thin SVD `C ~= U @ diag(S) @ Vt` via the SMALLER Gram matrix
 * (no 256-dimension cap).
 *
 * - `k = min(rows, cols) <= 256`: uses `jacobiEigh` on the smaller Gram matrix.
 * - `k > 256`: uses `symmetricEigh` (Householder tridiagonalization + implicit
 *   QL) for exact thin SVD, or `randomizedSvd` when `options.svdMode === 'randomized'`.
 *
 * @throws RangeError on bad shapes/lengths/non-finite entries.
 */
export function scalableThinSvd(
  C: Float64Array,
  rows: number,
  cols: number,
  options?: ScalableSvdOptions,
): SvdViaGramResult {
  if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows < 1 || cols < 1) {
    throw new RangeError(`svdViaGram: rows/cols must be positive integers, got ${rows} x ${cols}`);
  }
  if (C.length !== rows * cols) {
    throw new RangeError(`svdViaGram: C length ${C.length} != rows*cols (${rows * cols})`);
  }
  assertFiniteArray(C, 'svdViaGram C');

  const k = Math.min(rows, cols);
  if (options?.svdMode === 'randomized' && k > JACOBI_EIGH_MAX_DIM) {
    return randomizedSvd(C, rows, cols, options);
  }

  const U = new Float64Array(rows * k);
  const Vt = new Float64Array(k * cols);
  const S = new Float64Array(k);

  if (rows <= cols) {
    // Gram G = C C^T (rows x rows); U = eigenvectors, S = sqrt(eigenvalues).
    const G = new Float64Array(rows * rows);
    for (let i = 0; i < rows; i++) {
      const ci = i * cols;
      for (let j = i; j < rows; j++) {
        let acc = 0;
        const cj = j * cols;
        for (let c = 0; c < cols; c++) acc += C[ci + c]! * C[cj + c]!;
        G[i * rows + j] = acc;
        G[j * rows + i] = acc;
      }
    }
    const { values, vectors } = symmetricEigh(G, rows);
    for (let i = 0; i < rows; i++) S[i] = Math.sqrt(Math.max(values[i]!, 0));
    U.set(vectors);
    const tol = S[0]! * Math.sqrt(Math.max(rows, cols) * Number.EPSILON);
    const basisRows: Float64Array[] = [];
    for (let i = 0; i < k; i++) {
      if (S[i]! > tol) {
        const inv = 1 / S[i]!;
        const row = new Float64Array(cols);
        for (let r = 0; r < rows; r++) {
          const ur = vectors[r * rows + i]!;
          if (ur === 0) continue;
          const cOff = r * cols;
          for (let j = 0; j < cols; j++) row[j]! += ur * C[cOff + j]!;
        }
        for (let j = 0; j < cols; j++) {
          row[j]! *= inv;
          Vt[i * cols + j] = row[j]!;
        }
        basisRows.push(row);
      } else {
        const row = orthonormalComplement(basisRows, cols);
        Vt.set(row, i * cols);
        basisRows.push(row);
      }
    }
  } else {
    // Gram G = C^T C (cols x cols); Vt from eigenvectors, U derived from C.
    const G = new Float64Array(cols * cols);
    for (let r = 0; r < rows; r++) {
      const cOff = r * cols;
      for (let i = 0; i < cols; i++) {
        const ci = C[cOff + i]!;
        if (ci === 0) continue;
        const gOff = i * cols;
        for (let j = i; j < cols; j++) {
          G[gOff + j]! += ci * C[cOff + j]!;
        }
      }
    }
    for (let i = 0; i < cols; i++) {
      for (let j = i + 1; j < cols; j++) {
        G[j * cols + i] = G[i * cols + j]!;
      }
    }
    const { values, vectors } = symmetricEigh(G, cols);
    for (let i = 0; i < cols; i++) S[i] = Math.sqrt(Math.max(values[i]!, 0));
    for (let i = 0; i < k; i++) {
      for (let j = 0; j < cols; j++) {
        Vt[i * cols + j] = vectors[j * cols + i]!;
      }
    }
    const tol = S[0]! * Math.sqrt(Math.max(rows, cols) * Number.EPSILON);
    const basisCols: Float64Array[] = [];
    for (let i = 0; i < k; i++) {
      if (S[i]! > tol) {
        const inv = 1 / S[i]!;
        const col = new Float64Array(rows);
        for (let r = 0; r < rows; r++) {
          let acc = 0;
          const cOff = r * cols;
          const vOff = i * cols;
          for (let c = 0; c < cols; c++) acc += C[cOff + c]! * Vt[vOff + c]!;
          col[r] = acc * inv;
          U[r * k + i] = col[r]!;
        }
        basisCols.push(col);
      } else {
        const col = orthonormalComplement(basisCols, rows);
        for (let r = 0; r < rows; r++) U[r * k + i] = col[r]!;
        basisCols.push(col);
      }
    }
  }

  return { U, S, Vt, k };
}

/**
 * Thin SVD `C ~= U @ diag(S) @ Vt` via the SMALLER Gram matrix.
 * Delegates to `scalableThinSvd` so dimensions above 256 (e.g. 7168x2048,
 * 3584x2048) succeed without throwing `RangeError`.
 */
export function svdViaGram(
  C: Float64Array,
  rows: number,
  cols: number,
  options?: ScalableSvdOptions,
): SvdViaGramResult {
  return scalableThinSvd(C, rows, cols, options);
}

/**
 * Streaming cross-covariance accumulator `C = H_src^T @ H_tgt` for browser
 * execution without materializing full `[tokens x dSrc]` and `[tokens x dTgt]`
 * matrices simultaneously. Also tracks per-channel source/target second moments
 * (`diag(H_src^T H_src)` and `diag(H_tgt^T H_tgt)`) for diagonal whitening.
 */
export class CrossCovarianceAccumulator {
  readonly dSrc: number;
  readonly dTgt: number;
  readonly C: Float64Array;
  readonly srcDiagSq: Float64Array;
  readonly tgtDiagSq: Float64Array;
  private _tokens = 0;

  constructor(dSrc: number, dTgt: number) {
    if (!Number.isInteger(dSrc) || !Number.isInteger(dTgt) || dSrc < 1 || dTgt < 1) {
      throw new RangeError(`CrossCovarianceAccumulator: invalid dims ${dSrc} x ${dTgt}`);
    }
    this.dSrc = dSrc;
    this.dTgt = dTgt;
    this.C = new Float64Array(dSrc * dTgt);
    this.srcDiagSq = new Float64Array(dSrc);
    this.tgtDiagSq = new Float64Array(dTgt);
  }

  get tokenCount(): number {
    return this._tokens;
  }

  /** Accumulate one paired batch (`batchTokens x dSrc`, `batchTokens x dTgt`). */
  addBatch(srcBatch: ArrayLike<number>, tgtBatch: ArrayLike<number>, batchTokens: number): void {
    if (!Number.isInteger(batchTokens) || batchTokens < 1) {
      throw new RangeError(`CrossCovarianceAccumulator.addBatch: batchTokens must be >= 1, got ${batchTokens}`);
    }
    if (srcBatch.length !== batchTokens * this.dSrc) {
      throw new RangeError(
        `CrossCovarianceAccumulator.addBatch: srcBatch length ${srcBatch.length} != ${batchTokens * this.dSrc}`,
      );
    }
    if (tgtBatch.length !== batchTokens * this.dTgt) {
      throw new RangeError(
        `CrossCovarianceAccumulator.addBatch: tgtBatch length ${tgtBatch.length} != ${batchTokens * this.dTgt}`,
      );
    }
    assertFiniteArray(srcBatch, 'CrossCovarianceAccumulator srcBatch');
    assertFiniteArray(tgtBatch, 'CrossCovarianceAccumulator tgtBatch');

    for (let tok = 0; tok < batchTokens; tok++) {
      const sOff = tok * this.dSrc;
      const tOff = tok * this.dTgt;
      for (let j = 0; j < this.dTgt; j++) {
        const tv = tgtBatch[tOff + j]!;
        this.tgtDiagSq[j]! += tv * tv;
      }
      for (let i = 0; i < this.dSrc; i++) {
        const sv = srcBatch[sOff + i]!;
        if (sv === 0) continue;
        this.srcDiagSq[i]! += sv * sv;
        const cOff = i * this.dTgt;
        for (let j = 0; j < this.dTgt; j++) {
          this.C[cOff + j]! += sv * tgtBatch[tOff + j]!;
        }
      }
    }
    this._tokens += batchTokens;
  }

  /**
   * Solve the semi-orthogonal Procrustes map `T = U V^T` directly from the
   * accumulated cross-covariance `C` (supports optional randomized SVD for
   * very large matrices).
   */
  solveProcrustes(options?: ScalableSvdOptions): { T: Float64Array; orthogonalityError: number; rankUsed: number } {
    if (this._tokens < 1) {
      throw new RangeError('CrossCovarianceAccumulator.solveProcrustes: no batches accumulated');
    }
    const minDim = Math.min(this.dSrc, this.dTgt);
    const useRand =
      options?.svdMode === 'randomized' ||
      (options?.svdMode !== 'exact' && minDim > 512);

    let T: Float64Array;
    let rankUsed: number;
    if (useRand) {
      const rank = Math.min(minDim, options?.targetRank ?? Math.min(this._tokens, 128));
      const { U, S, Vt, k } = randomizedSvd(this.C, this.dSrc, this.dTgt, { ...options, targetRank: rank });
      const tol = S[0]! * Math.sqrt(Math.max(this.dSrc, this.dTgt) * Number.EPSILON);
      let r = 0;
      while (r < k && S[r]! > tol) r++;
      const Ur = new Float64Array(this.dSrc * r);
      const Vr = new Float64Array(this.dTgt * r);
      for (let i = 0; i < this.dSrc; i++) {
        for (let c = 0; c < r; c++) Ur[i * r + c] = U[i * k + c]!;
      }
      for (let c = 0; c < r; c++) {
        for (let j = 0; j < this.dTgt; j++) Vr[j * r + c] = Vt[c * this.dTgt + j]!;
      }
      T = completeSemiOrthogonalPolar(Ur, Vr, this.dSrc, this.dTgt, r);
      rankUsed = r;
    } else {
      const { U, S, Vt, k } = scalableThinSvd(this.C, this.dSrc, this.dTgt, options);
      T = new Float64Array(this.dSrc * this.dTgt);
      for (let i = 0; i < this.dSrc; i++) {
        for (let l = 0; l < k; l++) {
          const uil = U[i * k + l]!;
          if (uil === 0) continue;
          const vOff = l * this.dTgt;
          const tOff = i * this.dTgt;
          for (let j = 0; j < this.dTgt; j++) T[tOff + j]! += uil * Vt[vOff + j]!;
        }
      }
      rankUsed = countSignificantSingularValues(S, k, Math.max(this.dSrc, this.dTgt));
    }

    const orthogonalityError = computeSemiOrthogonalityError(T, this.dSrc, this.dTgt);
    return { T, orthogonalityError, rankUsed };
  }
}

function countSignificantSingularValues(S: Float64Array, k: number, maxDim: number): number {
  if (k <= 0) return 0;
  const s0 = S[0]!;
  if (!(s0 > 0) || !Number.isFinite(s0)) return 0;
  const tol = s0 * Math.sqrt(maxDim * Number.EPSILON);
  let r = 0;
  while (r < k && S[r]! > tol) r++;
  return r;
}

function computeSemiOrthogonalityError(T: Float64Array, dSrc: number, dTgt: number): number {
  let orthSq = 0;
  if (dSrc <= dTgt) {
    // ||T T^T - I_{dSrc}||_F
    for (let i = 0; i < dSrc; i++) {
      const ti = i * dTgt;
      for (let j = i; j < dSrc; j++) {
        const tj = j * dTgt;
        let acc = 0;
        for (let c = 0; c < dTgt; c++) acc += T[ti + c]! * T[tj + c]!;
        const diff = acc - (i === j ? 1 : 0);
        orthSq += i === j ? diff * diff : 2 * diff * diff;
      }
    }
  } else {
    // ||T^T T - I_{dTgt}||_F
    const G = new Float64Array(dTgt * dTgt);
    for (let r = 0; r < dSrc; r++) {
      const tOff = r * dTgt;
      for (let i = 0; i < dTgt; i++) {
        const ti = T[tOff + i]!;
        if (ti === 0) continue;
        const gOff = i * dTgt;
        for (let j = i; j < dTgt; j++) G[gOff + j]! += ti * T[tOff + j]!;
      }
    }
    for (let i = 0; i < dTgt; i++) {
      for (let j = i; j < dTgt; j++) {
        const diff = G[i * dTgt + j]! - (i === j ? 1 : 0);
        orthSq += i === j ? diff * diff : 2 * diff * diff;
      }
    }
  }
  return Math.sqrt(orthSq);
}

function computeActivationResidual(
  srcAct: Float32Array,
  tgtAct: Float32Array,
  T: Float64Array,
  tokens: number,
  dSrc: number,
  dTgt: number,
): number {
  let numSq = 0;
  let denSq = 0;
  const pred = new Float64Array(dTgt);
  for (let tok = 0; tok < tokens; tok++) {
    pred.fill(0);
    const sOff = tok * dSrc;
    const tOff = tok * dTgt;
    for (let i = 0; i < dSrc; i++) {
      const sv = srcAct[sOff + i]!;
      if (sv === 0) continue;
      const rowOff = i * dTgt;
      for (let j = 0; j < dTgt; j++) pred[j]! += sv * T[rowOff + j]!;
    }
    for (let j = 0; j < dTgt; j++) {
      const tv = tgtAct[tOff + j]!;
      const diff = pred[j]! - tv;
      numSq += diff * diff;
      denSq += tv * tv;
    }
  }
  return denSq > 0 ? Math.sqrt(numSq / denSq) : numSq === 0 ? 0 : Infinity;
}

/**
 * Computes symmetric power `A^power` (`power = -0.5` or `+0.5`) of a small
 * `r x r` PSD matrix `A + lambda * I` via `symmetricEigh`.
 */
function smallRegSymPow(A: Float64Array, r: number, lambda: number, power: number): Float64Array {
  const reg = new Float64Array(A);
  for (let i = 0; i < r; i++) reg[i * r + i]! += lambda;
  const { values, vectors } = symmetricEigh(reg, r);
  const scaled = new Float64Array(r);
  for (let i = 0; i < r; i++) {
    const v = Math.max(values[i]!, lambda);
    scaled[i] = Math.pow(v, power);
  }
  const out = new Float64Array(r * r);
  for (let i = 0; i < r; i++) {
    for (let j = i; j < r; j++) {
      let acc = 0;
      for (let l = 0; l < r; l++) acc += vectors[i * r + l]! * scaled[l]! * vectors[j * r + l]!;
      out[i * r + j] = acc;
      out[j * r + i] = acc;
    }
  }
  return out;
}

function mulDense(A: Float64Array, rA: number, cA: number, B: Float64Array, cB: number): Float64Array {
  const out = new Float64Array(rA * cB);
  for (let i = 0; i < rA; i++) {
    const aOff = i * cA;
    const oOff = i * cB;
    for (let k = 0; k < cA; k++) {
      const aik = A[aOff + k]!;
      if (aik === 0) continue;
      const bOff = k * cB;
      for (let j = 0; j < cB; j++) out[oOff + j]! += aik * B[bOff + j]!;
    }
  }
  return out;
}

function transposeDense(A: Float64Array, rows: number, cols: number): Float64Array {
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    const rOff = i * cols;
    for (let j = 0; j < cols; j++) out[j * rows + i] = A[rOff + j]!;
  }
  return out;
}

/**
 * Rectangular orthogonal Procrustes map between paired activations.
 *
 * `srcAct` is `[tokens x dSrc]`, `tgtAct` is `[tokens x dTgt]` (same tokens,
 * same order). The polar factor is exact for widening. For narrowing,
 * source covariance affects the objective. Refine on the Stiefel manifold
 * with a bounded projected descent. No global optimality guarantee.
 *  - `residual = ||H_src @ T - H_tgt||_F / ||H_tgt||_F`
 *    (if `||H_tgt||_F = 0`: residual is 0 when the numerator is also 0, else Infinity),
 *  - `orthogonalityError = ||T T^T - I_{dSrc}||_F` when `dSrc <= dTgt`,
 *    else `||T^T T - I_{dTgt}||_F`.
 *
 * @throws RangeError on inconsistent shapes/lengths or `min(dSrc, dTgt) > 256`.
 */
export function rectangularProcrustes(
  srcAct: Float32Array,
  tgtAct: Float32Array,
  tokens: number,
  dSrc: number,
  dTgt: number,
  options?: RectangularProcrustesOptions,
): RectangularProcrustesResult {
  if (
    !Number.isInteger(tokens) ||
    !Number.isInteger(dSrc) ||
    !Number.isInteger(dTgt) ||
    tokens < 1 ||
    dSrc < 1 ||
    dTgt < 1
  ) {
    throw new RangeError(
      `rectangularProcrustes: tokens/dSrc/dTgt must be positive integers, got ${tokens}/${dSrc}/${dTgt}`,
    );
  }
  if (srcAct.length !== tokens * dSrc) {
    throw new RangeError(
      `rectangularProcrustes: srcAct length ${srcAct.length} != tokens*dSrc (${tokens * dSrc})`,
    );
  }
  if (tgtAct.length !== tokens * dTgt) {
    throw new RangeError(
      `rectangularProcrustes: tgtAct length ${tgtAct.length} != tokens*dTgt (${tokens * dTgt})`,
    );
  }
  assertFiniteArray(srcAct, 'rectangularProcrustes srcAct');
  assertFiniteArray(tgtAct, 'rectangularProcrustes tgtAct');

  const rawMode = (options?.mode ?? 'orthogonal') as string;
  if (rawMode === 'cca') {
    throw new RangeError(
      "rectangularProcrustes: mode 'cca' is not supported; use 'orthogonal' or 'whitened'",
    );
  }
  if (rawMode !== 'orthogonal' && rawMode !== 'whitened') {
    throw new RangeError(
      `rectangularProcrustes: unsupported mode '${rawMode}' (expected 'orthogonal' or 'whitened')`,
    );
  }
  const mode: ProcrustesTransportMode = rawMode;
  const ridge = options?.ridge ?? 1e-4;
  if (typeof ridge !== 'number' || !Number.isFinite(ridge) || ridge < 0) {
    throw new RangeError(`rectangularProcrustes: ridge must be a finite number >= 0, got ${ridge}`);
  }
  const minDim = Math.min(dSrc, dTgt);

  // Fast exact low-rank QR path when tokens < min(dSrc, dTgt) and dims exceed
  // Jacobi cap, or whenever whitened/CCA mode is requested on high widths.
  const useLowRankQr =
    tokens < minDim && (minDim > JACOBI_EIGH_MAX_DIM || mode !== 'orthogonal');

  if (useLowRankQr) {
    // H_src^T [dSrc x tokens] = Q_s [dSrc x r_s] @ R_s [r_s x tokens]
    const HsT = new Float64Array(dSrc * tokens);
    for (let tok = 0; tok < tokens; tok++) {
      const sOff = tok * dSrc;
      for (let i = 0; i < dSrc; i++) HsT[i * tokens + tok] = srcAct[sOff + i]!;
    }
    const HtT = new Float64Array(dTgt * tokens);
    for (let tok = 0; tok < tokens; tok++) {
      const tOff = tok * dTgt;
      for (let j = 0; j < dTgt; j++) HtT[j * tokens + tok] = tgtAct[tOff + j]!;
    }
    const { Q: Qs, R: Rs, r: rs } = thinQrMgs(HsT, dSrc, tokens);
    const { Q: Qt, R: Rt, r: rt } = thinQrMgs(HtT, dTgt, tokens);

    if (rs === 0 || rt === 0) {
      const T = completeSemiOrthogonalPolar(new Float64Array(0), new Float64Array(0), dSrc, dTgt, 0);
      return {
        T,
        residual: computeActivationResidual(srcAct, tgtAct, T, tokens, dSrc, dTgt),
        orthogonalityError: computeSemiOrthogonalityError(T, dSrc, dTgt),
        mode,
        rankUsed: 0,
      };
    }

    // M = Rs @ Rt^T [rs x rt]
    const RtT = transposeDense(Rt, rt, tokens);
    const M = mulDense(Rs, rs, tokens, RtT, rt);

    if (mode === 'orthogonal') {
      const { U: Um, S, Vt: Vmt, k: km } = scalableThinSvd(M, rs, rt);
      const tol = S[0]! * Math.sqrt(Math.max(dSrc, dTgt) * Number.EPSILON);
      let r = 0;
      while (r < km && S[r]! > tol) r++;
      const UmR = new Float64Array(rs * r);
      const VmR = new Float64Array(rt * r);
      for (let i = 0; i < rs; i++) {
        for (let c = 0; c < r; c++) UmR[i * r + c] = Um[i * km + c]!;
      }
      for (let c = 0; c < r; c++) {
        for (let j = 0; j < rt; j++) VmR[j * r + c] = Vmt[c * rt + j]!;
      }
      const Ur = mulDense(Qs, dSrc, rs, UmR, r);
      const Vr = mulDense(Qt, dTgt, rt, VmR, r);
      const T = completeSemiOrthogonalPolar(Ur, Vr, dSrc, dTgt, r);
      return {
        T,
        residual: computeActivationResidual(srcAct, tgtAct, T, tokens, dSrc, dTgt),
        orthogonalityError: computeSemiOrthogonalityError(T, dSrc, dTgt),
        mode,
        rankUsed: r,
      };
    }

    // G_s = Rs @ Rs^T [rs x rs]
    const RsT = transposeDense(Rs, rs, tokens);
    const Gs = mulDense(Rs, rs, tokens, RsT, rs);
    let trS = 0;
    for (let i = 0; i < rs; i++) trS += Gs[i * rs + i]!;
    const lamS = Math.max(1e-12, ridge * (trS / rs));
    const GsInvSqrt = smallRegSymPow(Gs, rs, lamS, -0.5);

    // Whitened cross-covariance in Q_s / Q_t coords: W = Gs^{-1/2} @ M
    const W = mulDense(GsInvSqrt, rs, rs, M, rt);
    const { U: Uw, S, Vt: Vwt, k: kw } = scalableThinSvd(W, rs, rt);
    const tol = S[0]! * Math.sqrt(Math.max(dSrc, dTgt) * Number.EPSILON);
    let r = 0;
    while (r < kw && S[r]! > tol) r++;
    const UwR = new Float64Array(rs * r);
    const VwR = new Float64Array(rt * r);
    for (let i = 0; i < rs; i++) {
      for (let c = 0; c < r; c++) UwR[i * r + c] = Uw[i * kw + c]!;
    }
    for (let c = 0; c < r; c++) {
      for (let j = 0; j < rt; j++) VwR[j * r + c] = Vwt[c * rt + j]!;
    }
    const Ur = mulDense(Qs, dSrc, rs, UwR, r);
    const Vr = mulDense(Qt, dTgt, rt, VwR, r);
    const T = completeSemiOrthogonalPolar(Ur, Vr, dSrc, dTgt, r);
    return {
      T,
      residual: computeActivationResidual(srcAct, tgtAct, T, tokens, dSrc, dTgt),
      orthogonalityError: computeSemiOrthogonalityError(T, dSrc, dTgt),
      mode,
      rankUsed: r,
    };
  }

  // Standard / streaming cross-covariance path: C = H_src^T H_tgt [dSrc x dTgt].
  const acc = new CrossCovarianceAccumulator(dSrc, dTgt);
  acc.addBatch(srcAct, tgtAct, tokens);
  const C = acc.C;

  if (mode === 'whitened') {
    // Dense G_src = H_src^T H_src [dSrc x dSrc] (used when tokens >= minDim).
    const Gs = new Float64Array(dSrc * dSrc);
    for (let tok = 0; tok < tokens; tok++) {
      const sOff = tok * dSrc;
      for (let i = 0; i < dSrc; i++) {
        const si = srcAct[sOff + i]!;
        if (si === 0) continue;
        const gOff = i * dSrc;
        for (let j = i; j < dSrc; j++) Gs[gOff + j]! += si * srcAct[sOff + j]!;
      }
    }
    for (let i = 0; i < dSrc; i++) {
      for (let j = i + 1; j < dSrc; j++) Gs[j * dSrc + i] = Gs[i * dSrc + j]!;
    }
    let trS = 0;
    for (let i = 0; i < dSrc; i++) trS += Gs[i * dSrc + i]!;
    const lamS = Math.max(1e-12, ridge * (trS / dSrc));
    const GsInvSqrt = smallRegSymPow(Gs, dSrc, lamS, -0.5);

    const W = mulDense(GsInvSqrt, dSrc, dSrc, C, dTgt);
    const { U, S, Vt, k } = scalableThinSvd(W, dSrc, dTgt, options);
    const T = mulDense(U, dSrc, k, Vt, dTgt);
    const rankUsed = countSignificantSingularValues(S, k, Math.max(dSrc, dTgt));
    return {
      T,
      residual: computeActivationResidual(srcAct, tgtAct, T, tokens, dSrc, dTgt),
      orthogonalityError: computeSemiOrthogonalityError(T, dSrc, dTgt),
      mode,
      rankUsed,
    };
  }

  // Orthogonal polar factor T = U @ Vt, with bounded Stiefel manifold refinement
  // for narrowing (dSrc > dTgt) when within compute budget.
  const initial = acc.solveProcrustes(options);
  let T = initial.T;
  let orthogonalityError = initial.orthogonalityError;
  const { rankUsed } = initial;

  const budget =
    dSrc > dTgt
      ? Math.min(24, Math.floor(48_000_000 / (dSrc * dTgt * (tokens + 10 * dTgt))))
      : 0;

  if (budget === 0) {
    const residual = computeActivationResidual(srcAct, tgtAct, T, tokens, dSrc, dTgt);
    return { T, residual, orthogonalityError, mode, rankUsed };
  }

  function polar(matrix: Float64Array): Float64Array {
    const { U, Vt, k } = scalableThinSvd(matrix, dSrc, dTgt, options);
    const map = new Float64Array(dSrc * dTgt);
    for (let i = 0; i < dSrc; i++) {
      for (let l = 0; l < k; l++) {
        const u = U[i * k + l]!;
        for (let j = 0; j < dTgt; j++) map[i * dTgt + j]! += u * Vt[l * dTgt + j]!;
      }
    }
    return map;
  }

  // Accumulate X^T(XT-Y) directly, avoiding a dSrc x dSrc covariance.
  function evaluate(map: Float64Array, gradient?: Float64Array): number {
    let loss = 0;
    if (gradient) gradient.fill(0);
    for (let tok = 0; tok < tokens; tok++) {
      const sOff = tok * dSrc;
      const tOff = tok * dTgt;
      for (let j = 0; j < dTgt; j++) {
        let pred = 0;
        for (let i = 0; i < dSrc; i++) pred += srcAct[sOff + i]! * map[i * dTgt + j]!;
        const diff = pred - tgtAct[tOff + j]!;
        loss += diff * diff;
        if (gradient) {
          for (let i = 0; i < dSrc; i++) gradient[i * dTgt + j]! += srcAct[sOff + i]! * diff;
        }
      }
    }
    return loss;
  }

  let denSq = 0;
  for (const v of tgtAct) denSq += v * v;
  let numSq = evaluate(T);
  let refined = false;
  // For narrow, overdetermined fits, also project a regularized least-squares
  // map onto the orthogonal constraint. This removes the source covariance
  // bias of polar(X'Y). Keep the original map if its residual is lower.
  if (dSrc <= 128 && tokens >= dSrc && tokens * dSrc * dSrc <= 16_000_000) {
    const gram = new Float64Array(dSrc * dSrc);
    for (let row = 0; row < srcAct.length; row += dSrc) {
      for (let i = 0; i < dSrc; i++) {
        const x = srcAct[row + i]!;
        for (let j = 0; j <= i; j++) gram[i * dSrc + j]! += x * srcAct[row + j]!;
      }
    }
    for (let i = 0; i < dSrc; i++) {
      for (let j = 0; j < i; j++) gram[j * dSrc + i] = gram[i * dSrc + j]!;
    }
    const { values, vectors: V } = jacobiEigh(gram, dSrc);
    if (values[0]! > 0) {
      const seed = new Float64Array(C.length);
      for (let i = 0; i < dSrc; i++) {
        const norm = Math.max(0, values[i]!) + values[0]! * 1e-8;
        for (let j = 0; j < dTgt; j++) {
          let dot = 0;
          for (let k = 0; k < dSrc; k++) dot += V[k * dSrc + i]! * C[k * dTgt + j]!;
          for (let k = 0; k < dSrc; k++) seed[k * dTgt + j]! += V[k * dSrc + i]! * (dot / norm);
        }
      }
      const candidate = polar(seed);
      const loss = evaluate(candidate);
      if (loss < numSq) {
        T = candidate;
        numSq = loss;
        refined = true;
      }
    }
  }
  const gradient = new Float64Array(T.length);
  evaluate(T, gradient);
  let energy = 0;
  for (const v of srcAct) energy += v * v;
  let step = energy > 0 ? dSrc / energy : 0;
  const trial = new Float64Array(T.length);
  for (let i = 0; i < budget && energy > 0 && numSq > 0; i++) {
    for (let j = 0; j < T.length; j++) trial[j] = T[j]! - step * gradient[j]!;
    const next = polar(trial);
    const loss = evaluate(next);
    if (!Number.isFinite(loss) || loss >= numSq) {
      step *= 0.5;
      continue;
    }
    const improvement = numSq - loss;
    T = next;
    numSq = loss;
    refined = true;
    if (improvement <= 1e-10 * numSq || i + 1 === budget) break;
    evaluate(T, gradient);
  }

  const residual = denSq > 0 ? Math.sqrt(numSq / denSq) : numSq === 0 ? 0 : Infinity;
  if (refined) {
    orthogonalityError = computeSemiOrthogonalityError(T, dSrc, dTgt);
  }
  return { T, residual, orthogonalityError, mode, rankUsed };
}

/**
 * Transport a task vector (weight update) from model A coordinates to model B.
 *
 * `tauA` is `[doutA x dinA]` (Float32). `Tin` is `[dinA x dinB]` and `Tout` is
 * `[doutA x doutB]`, as returned by `rectangularProcrustes` for the layer's
 * input / output paired activations. Target dims are derived from the map
 * lengths (`dinB = Tin.length / dinA`, `doutB = Tout.length / doutA`).
 *
 * Returns `tauB = Tout^T @ tauA @ Tin` as Float64 `[doutB x dinB]`.
 * See the module header for the derivation and why this is the transpose of
 * the Theseus paper's letters under this module's `T` convention.
 * Expanding case (`dinB >= dinA`, `doutB >= doutA`): Frobenius norm preserved.
 *
 * @throws RangeError on inconsistent shapes/lengths or non-finite entries.
 */
export type TransportMapInput = Float64Array | Int32Array | 'identity';

export function transportTaskVector(
  tauA: Float32Array,
  doutA: number,
  dinA: number,
  Tin: TransportMapInput,
  Tout: TransportMapInput,
): Float64Array {
  if (!Number.isInteger(doutA) || !Number.isInteger(dinA) || doutA < 1 || dinA < 1) {
    throw new RangeError(`transportTaskVector: doutA/dinA must be positive integers, got ${doutA}/${dinA}`);
  }
  if (tauA.length !== doutA * dinA) {
    throw new RangeError(
      `transportTaskVector: tauA length ${tauA.length} != doutA*dinA (${doutA * dinA})`,
    );
  }
  assertFiniteArray(tauA, 'transportTaskVector tauA');

  let dinB: number;
  if (Tin === 'identity') {
    dinB = dinA;
  } else if (Tin instanceof Int32Array) {
    if (Tin.length === 0) {
      throw new RangeError('transportTaskVector: Tin permutation must be non-empty');
    }
    for (let j = 0; j < Tin.length; j++) {
      const idx = Tin[j]!;
      if (idx < 0 || idx >= dinA) {
        throw new RangeError(`transportTaskVector: Tin permutation index ${idx} out of range [0, ${dinA})`);
      }
    }
    dinB = Tin.length;
  } else {
    if (Tin.length % dinA !== 0 || Tin.length === 0) {
      throw new RangeError(`transportTaskVector: Tin length ${Tin.length} is not a positive multiple of dinA=${dinA}`);
    }
    assertFiniteArray(Tin, 'transportTaskVector Tin');
    dinB = Tin.length / dinA;
  }

  let doutB: number;
  if (Tout === 'identity') {
    doutB = doutA;
  } else if (Tout instanceof Int32Array) {
    if (Tout.length === 0) {
      throw new RangeError('transportTaskVector: Tout permutation must be non-empty');
    }
    for (let p = 0; p < Tout.length; p++) {
      const idx = Tout[p]!;
      if (idx < 0 || idx >= doutA) {
        throw new RangeError(`transportTaskVector: Tout permutation index ${idx} out of range [0, ${doutA})`);
      }
    }
    doutB = Tout.length;
  } else {
    if (Tout.length % doutA !== 0 || Tout.length === 0) {
      throw new RangeError(
        `transportTaskVector: Tout length ${Tout.length} is not a positive multiple of doutA=${doutA}`,
      );
    }
    assertFiniteArray(Tout, 'transportTaskVector Tout');
    doutB = Tout.length / doutA;
  }

  // Step 1: Temp = tauA @ Tin  ([doutA x dinB]).
  let temp: Float64Array;
  if (Tin === 'identity') {
    temp = Float64Array.from(tauA);
  } else if (Tin instanceof Int32Array) {
    temp = new Float64Array(doutA * dinB);
    for (let i = 0; i < doutA; i++) {
      const srcOff = i * dinA;
      const dstOff = i * dinB;
      for (let j = 0; j < dinB; j++) {
        temp[dstOff + j] = tauA[srcOff + Tin[j]!]!;
      }
    }
  } else {
    temp = new Float64Array(doutA * dinB);
    for (let i = 0; i < doutA; i++) {
      for (let kk = 0; kk < dinA; kk++) {
        const a = tauA[i * dinA + kk]!;
        if (a === 0) continue;
        const tOff = kk * dinB;
        const oOff = i * dinB;
        for (let j = 0; j < dinB; j++) {
          temp[oOff + j]! += a * Tin[tOff + j]!;
        }
      }
    }
  }

  // Step 2: tauB = Tout^T @ Temp  ([doutB x dinB]).
  if (Tout === 'identity') {
    return temp;
  }
  if (Tout instanceof Int32Array) {
    const tauB = new Float64Array(doutB * dinB);
    for (let p = 0; p < doutB; p++) {
      const srcRow = Tout[p]!;
      tauB.set(temp.subarray(srcRow * dinB, (srcRow + 1) * dinB), p * dinB);
    }
    return tauB;
  }
  const tauB = new Float64Array(doutB * dinB);
  for (let p = 0; p < doutB; p++) {
    for (let i = 0; i < doutA; i++) {
      const a = Tout[i * doutB + p]!;
      if (a === 0) continue;
      const tOff = i * dinB;
      const oOff = p * dinB;
      for (let j = 0; j < dinB; j++) {
        tauB[oOff + j]! += a * temp[tOff + j]!;
      }
    }
  }
  return tauB;
}

/**
 * ACTMat covariance estimate from a set of delta (task/update) vectors.
 *
 * Each delta is a flattened vector of length `dim` (for a task *matrix*, the
 * caller flattens it row-major; this function treats deltas as vectors in
 * R^dim). Returns `C = (1/n) Σ_t Δ_t Δ_t^T` (`[dim x dim]`, Float64), the
 * uncentred second moment — i.e. the covariance about zero, matching how
 * ACTMat-style probe covariance is consumed downstream (caller centres first
 * if a centred covariance is wanted).
 *
 * Cap: `dim <= 256` (same working cap as `jacobiEigh`; see `covarianceSqrt`).
 *
 * @throws RangeError on empty input, bad dim, wrong delta lengths, non-finite.
 */
export function estimateCovarianceFromDeltas(deltas: Float32Array[], dim: number): Float64Array {
  if (!Number.isInteger(dim) || dim < 1 || dim > JACOBI_EIGH_MAX_DIM) {
    throw new RangeError(
      `estimateCovarianceFromDeltas: dim must be an integer in [1, ${JACOBI_EIGH_MAX_DIM}], got ${dim}`,
    );
  }
  if (deltas.length === 0) {
    throw new RangeError('estimateCovarianceFromDeltas: at least one delta vector is required');
  }
  const C = new Float64Array(dim * dim);
  for (let t = 0; t < deltas.length; t++) {
    const delta = deltas[t]!;
    if (delta.length !== dim) {
      throw new RangeError(
        `estimateCovarianceFromDeltas: delta ${t} length ${delta.length} != dim (${dim})`,
      );
    }
    assertFiniteArray(delta, `estimateCovarianceFromDeltas delta ${t}`);
    for (let i = 0; i < dim; i++) {
      const di = delta[i]!;
      if (di === 0) continue;
      const off = i * dim;
      for (let j = 0; j < dim; j++) {
        C[off + j]! += di * delta[j]!;
      }
    }
  }
  const invN = 1 / deltas.length;
  for (let i = 0; i < C.length; i++) C[i]! *= invN;
  return C;
}

/**
 * Symmetric PSD square root of a covariance matrix: `S = V diag(sqrt(λ₊)) V^T`
 * via `jacobiEigh`, with eigenvalues clamped at 0. Intended for sampling
 * probes (`probe = S @ z` for Gaussian `z` gives covariance `C` when `C` is PSD).
 *
 * If the input is indefinite (negative eigenvalues beyond rounding noise), the
 * result is the sqrt of its PSD projection (`λ -> max(λ, 0)`), so
 * `S @ S` is the clamped matrix, not the input. `C` is symmetrised inside
 * `jacobiEigh`. Cap: `dim <= 256`.
 *
 * @throws RangeError on bad dim/length or non-finite entries.
 */
export function covarianceSqrt(C: Float64Array, dim: number): Float64Array {
  if (!Number.isInteger(dim) || dim < 1 || dim > JACOBI_EIGH_MAX_DIM) {
    throw new RangeError(
      `covarianceSqrt: dim must be an integer in [1, ${JACOBI_EIGH_MAX_DIM}], got ${dim}`,
    );
  }
  if (C.length !== dim * dim) {
    throw new RangeError(`covarianceSqrt: C length ${C.length} != dim*dim (${dim * dim})`);
  }
  const { values, vectors } = jacobiEigh(C, dim);
  const sqrtVals = new Float64Array(dim);
  for (let i = 0; i < dim; i++) sqrtVals[i] = Math.sqrt(Math.max(values[i]!, 0));
  const S = new Float64Array(dim * dim);
  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < dim; j++) {
      let acc = 0;
      for (let l = 0; l < dim; l++) {
        acc += vectors[i * dim + l]! * sqrtVals[l]! * vectors[j * dim + l]!;
      }
      S[i * dim + j] = acc;
    }
  }
  return S;
}
