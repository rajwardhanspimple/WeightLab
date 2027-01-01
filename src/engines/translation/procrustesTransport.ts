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

export interface RectangularProcrustesResult {
  /** `[dSrc x dTgt]` semi-orthogonal map, `h_tgt ~= h_src @ T`. */
  T: Float64Array;
  /** `||H_src @ T - H_tgt||_F / ||H_tgt||_F` (see zero-target note in fn doc). */
  residual: number;
  /** `||T T^T - I||_F` if `dSrc <= dTgt`, else `||T^T T - I||_F`. */
  orthogonalityError: number;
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
 * Thin SVD `C ~= U @ diag(S) @ Vt` via the SMALLER Gram matrix.
 *
 * - `rows <= cols`: eigh of `C C^T` (rows x rows) gives `U`, `S`, and
 *   `Vt = diag(1/S) @ U^T @ C`.
 * - `cols <  rows`: eigh of `C^T C` (cols x cols) gives `Vt`, `S`, and
 *   `U = C @ V @ diag(1/S)`.
 *
 * `k = min(rows, cols)` must be `<= 256` (the Gram dimension handed to
 * `jacobiEigh`). Singular values `<= Smax * sqrt(max(rows,cols) * eps)` are
 * treated as zero — that is the Gram route's noise floor: forming `C C^T`
 * squares the condition number, so singular values below ~1e-7 relative to
 * `Smax` are not resolvable from the Gram matrix in Float64 (a direct SVD
 * could resolve them; this routine deliberately does not pretend to). For
 * those, the missing factor directions are filled with an
 * orthonormal complement, so `U` keeps orthonormal columns and `Vt` keeps
 * orthonormal rows and `U @ diag(S) @ Vt` still reconstructs `C` (zero terms
 * contribute nothing). Note the polar factor `U @ Vt` is genuinely
 * discontinuous at rank-deficient `C`: the complement choice fixes a
 * semi-orthogonal representative, it does not recover information `C` lacks.
 *
 * @throws RangeError on bad shapes/lengths/non-finite entries or `k > 256`.
 */
export function svdViaGram(C: Float64Array, rows: number, cols: number): SvdViaGramResult {
  if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows < 1 || cols < 1) {
    throw new RangeError(`svdViaGram: rows/cols must be positive integers, got ${rows} x ${cols}`);
  }
  const k = Math.min(rows, cols);
  if (k > JACOBI_EIGH_MAX_DIM) {
    throw new RangeError(
      `svdViaGram: min(rows, cols) = ${k} exceeds Jacobi cap ${JACOBI_EIGH_MAX_DIM}`,
    );
  }
  if (C.length !== rows * cols) {
    throw new RangeError(`svdViaGram: C length ${C.length} != rows*cols (${rows * cols})`);
  }
  assertFiniteArray(C, 'svdViaGram C');

  const U = new Float64Array(rows * k);
  const Vt = new Float64Array(k * cols);
  const S = new Float64Array(k);

  if (rows <= cols) {
    // Gram G = C C^T (rows x rows); U = eigenvectors, S = sqrt(eigenvalues).
    const G = new Float64Array(rows * rows);
    for (let i = 0; i < rows; i++) {
      for (let j = i; j < rows; j++) {
        let acc = 0;
        for (let c = 0; c < cols; c++) acc += C[i * cols + c]! * C[j * cols + c]!;
        G[i * rows + j] = acc;
        G[j * rows + i] = acc;
      }
    }
    const { values, vectors } = jacobiEigh(G, rows);
    for (let i = 0; i < rows; i++) S[i] = Math.sqrt(Math.max(values[i]!, 0));
    // U = vectors (rows x rows = rows x k).
    U.set(vectors);
    const tol = S[0]! * Math.sqrt(Math.max(rows, cols) * Number.EPSILON);
    const basisRows: Float64Array[] = [];
    for (let i = 0; i < k; i++) {
      if (S[i]! > tol) {
        // Vt row i = (u_i^T C) / sigma_i.
        const inv = 1 / S[i]!;
        const row = new Float64Array(cols);
        for (let j = 0; j < cols; j++) {
          let acc = 0;
          for (let r = 0; r < rows; r++) acc += vectors[r * rows + i]! * C[r * cols + j]!;
          row[j] = acc * inv;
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
    for (let i = 0; i < cols; i++) {
      for (let j = i; j < cols; j++) {
        let acc = 0;
        for (let r = 0; r < rows; r++) acc += C[r * cols + i]! * C[r * cols + j]!;
        G[i * cols + j] = acc;
        G[j * cols + i] = acc;
      }
    }
    const { values, vectors } = jacobiEigh(G, cols);
    for (let i = 0; i < cols; i++) S[i] = Math.sqrt(Math.max(values[i]!, 0));
    // Vt row i = eigenvector column i, transposed.
    for (let i = 0; i < k; i++) {
      for (let j = 0; j < cols; j++) {
        Vt[i * cols + j] = vectors[j * cols + i]!;
      }
    }
    const tol = S[0]! * Math.sqrt(Math.max(rows, cols) * Number.EPSILON);
    const basisCols: Float64Array[] = [];
    for (let i = 0; i < k; i++) {
      if (S[i]! > tol) {
        // U column i = (C v_i) / sigma_i.
        const inv = 1 / S[i]!;
        const col = new Float64Array(rows);
        for (let r = 0; r < rows; r++) {
          let acc = 0;
          for (let c = 0; c < cols; c++) acc += C[r * cols + c]! * Vt[i * cols + c]!;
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

  // C = H_src^T H_tgt  ([dSrc x dTgt], Float64 accumulation).
  const C = new Float64Array(dSrc * dTgt);
  for (let tok = 0; tok < tokens; tok++) {
    const sOff = tok * dSrc;
    const tOff = tok * dTgt;
    for (let i = 0; i < dSrc; i++) {
      const sv = srcAct[sOff + i]!;
      if (sv === 0) continue;
      const cOff = i * dTgt;
      for (let j = 0; j < dTgt; j++) {
        C[cOff + j]! += sv * tgtAct[tOff + j]!;
      }
    }
  }

  function polar(matrix: Float64Array) {
    const { U, Vt, k } = svdViaGram(matrix, dSrc, dTgt);
    const map = new Float64Array(dSrc * dTgt);
    for (let i = 0; i < dSrc; i++) {
      for (let l = 0; l < k; l++) {
        const u = U[i * k + l]!;
        for (let j = 0; j < dTgt; j++) map[i*dTgt+j]! += u * Vt[l*dTgt+j]!;
      }
    }
    return map;
  }

  // Accumulate X^T(XT-Y) directly, avoiding a dSrc x dSrc covariance.
  function evaluate(map: Float64Array, gradient?: Float64Array): number {
    let loss = 0;
    if (gradient) gradient.fill(0);
    for (let tok = 0; tok < tokens; tok++) {
      for (let j = 0; j < dTgt; j++) {
        let pred = 0;
        for (let i = 0; i < dSrc; i++) pred += srcAct[tok*dSrc+i]! * map[i*dTgt+j]!;
        const diff = pred - tgtAct[tok*dTgt+j]!;
        loss += diff * diff;
        if (gradient) {
          for (let i = 0; i < dSrc; i++) gradient[i*dTgt+j]! += srcAct[tok*dSrc+i]! * diff;
        }
      }
    }
    return loss;
  }

  let T = polar(C);
  let denSq = 0;
  for (const v of tgtAct) denSq += v*v;
  // Budget includes backtracking. Large jobs keep their original polar map.
  const budget = dSrc > dTgt
    ? Math.min(24, Math.floor(48_000_000 / (dSrc*dTgt*(tokens + 10*dTgt)))) : 0;
  const gradient = budget ? new Float64Array(T.length) : undefined;
  let numSq = evaluate(T);
  // For narrow, overdetermined fits, also project a regularized least-squares
  // map onto the orthogonal constraint. This removes the source covariance
  // bias of polar(X'Y). Keep the original map if its residual is lower.
  if (budget && dSrc <= 128 && tokens >= dSrc && tokens*dSrc*dSrc <= 16_000_000) {
    const gram = new Float64Array(dSrc*dSrc);
    for (let row = 0; row < srcAct.length; row += dSrc) {
      for (let i = 0; i < dSrc; i++) {
        const x = srcAct[row+i]!;
        for (let j = 0; j <= i; j++) gram[i*dSrc+j]! += x*srcAct[row+j]!;
      }
    }
    for (let i = 0; i < dSrc; i++)
      for (let j = 0; j < i; j++) gram[j*dSrc+i] = gram[i*dSrc+j]!;
    const {values, vectors: V} = jacobiEigh(gram, dSrc);
    if (values[0]! > 0) {
      const seed = new Float64Array(C.length);
      for (let i = 0; i < dSrc; i++) {
        const norm = Math.max(0, values[i]!) + values[0]!*1e-8;
        for (let j = 0; j < dTgt; j++) {
          let dot = 0;
          for (let k = 0; k < dSrc; k++) dot += V[k*dSrc+i]!*C[k*dTgt+j]!;
          for (let k = 0; k < dSrc; k++) seed[k*dTgt+j]! += V[k*dSrc+i]!*(dot/norm);
        }
      }
      const candidate = polar(seed);
      const loss = evaluate(candidate);
      if (loss < numSq) {
        T = candidate;
        numSq = loss;
      }
    }
  }
  if (gradient) {
    evaluate(T, gradient);
    let energy = 0;
    for (const v of srcAct) energy += v*v;
    let step = dSrc / energy;
    const trial = new Float64Array(T.length);
    for (let i = 0; i < budget && energy > 0 && numSq > 0; i++) {
      for (let j = 0; j < T.length; j++) trial[j] = T[j]! - step*gradient[j]!;
      const next = polar(trial);
      const loss = evaluate(next);
      if (!Number.isFinite(loss) || loss >= numSq) {
        step *= .5;
        continue;
      }
      const improvement = numSq - loss;
      T = next;
      numSq = loss;
      if (improvement <= 1e-10 * numSq || i + 1 === budget) break;
      evaluate(T, gradient);
    }
  }
  const residual = denSq > 0 ? Math.sqrt(numSq / denSq) : numSq === 0 ? 0 : Infinity;

  // Semi-orthogonality error on the constrained side.
  let orthSq = 0;
  if (dSrc <= dTgt) {
    // ||T T^T - I_{dSrc}||_F
    for (let i = 0; i < dSrc; i++) {
      for (let j = 0; j < dSrc; j++) {
        let acc = 0;
        for (let c = 0; c < dTgt; c++) acc += T[i * dTgt + c]! * T[j * dTgt + c]!;
        const diff = acc - (i === j ? 1 : 0);
        orthSq += diff * diff;
      }
    }
  } else {
    // ||T^T T - I_{dTgt}||_F
    for (let i = 0; i < dTgt; i++) {
      for (let j = 0; j < dTgt; j++) {
        let acc = 0;
        for (let r = 0; r < dSrc; r++) acc += T[r * dTgt + i]! * T[r * dTgt + j]!;
        const diff = acc - (i === j ? 1 : 0);
        orthSq += diff * diff;
      }
    }
  }

  return { T, residual, orthogonalityError: Math.sqrt(orthSq) };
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
export function transportTaskVector(
  tauA: Float32Array,
  doutA: number,
  dinA: number,
  Tin: Float64Array,
  Tout: Float64Array,
): Float64Array {
  if (!Number.isInteger(doutA) || !Number.isInteger(dinA) || doutA < 1 || dinA < 1) {
    throw new RangeError(`transportTaskVector: doutA/dinA must be positive integers, got ${doutA}/${dinA}`);
  }
  if (tauA.length !== doutA * dinA) {
    throw new RangeError(
      `transportTaskVector: tauA length ${tauA.length} != doutA*dinA (${doutA * dinA})`,
    );
  }
  if (Tin.length % dinA !== 0 || Tin.length === 0) {
    throw new RangeError(`transportTaskVector: Tin length ${Tin.length} is not a positive multiple of dinA=${dinA}`);
  }
  if (Tout.length % doutA !== 0 || Tout.length === 0) {
    throw new RangeError(
      `transportTaskVector: Tout length ${Tout.length} is not a positive multiple of doutA=${doutA}`,
    );
  }
  assertFiniteArray(tauA, 'transportTaskVector tauA');
  assertFiniteArray(Tin, 'transportTaskVector Tin');
  assertFiniteArray(Tout, 'transportTaskVector Tout');

  const dinB = Tin.length / dinA;
  const doutB = Tout.length / doutA;

  // Temp = tauA @ Tin  ([doutA x dinB]).
  const temp = new Float64Array(doutA * dinB);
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
  // tauB = Tout^T @ Temp  ([doutB x dinB]): tauB[p,j] = sum_i Tout[i,p] Temp[i,j].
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
