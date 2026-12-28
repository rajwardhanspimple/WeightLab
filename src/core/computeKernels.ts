export type SpectralHealthZone =
  | 'optimal_heavy_tail'
  | 'over_correlated'
  | 'under_trained'
  | 'rank_collapsed'
  | 'dead_zero';

export interface SpectralAlphaLargeEstimate {
  /** Hill alpha on the deflated tail, clamped to [1, 10] like the legacy path; null when the tail is degenerate/empty. */
  alpha: number | null;
  /** Eigenvalues above xmin actually used in the Hill fit. */
  tailCount: number;
  /** True only when tailCount >= SPECTRAL_ALPHA_MIN_TAIL (50), the WeightWatcher min_evals gate. */
  alphaReliable: boolean;
  /** Bootstrap 90% CI (B=200, xmin fixed); null when tailCount < 3. */
  alphaCi90: [number, number] | null;
  /** Human-readable honesty note when alpha is unreliable, degenerate, or undefined. */
  alphaNote?: string;
  /** Squared singular values (eigenvalues of the Gram), descending. Exact on the direct path, sketched otherwise. */
  eigenvalues: number[];
  method: 'direct' | 'randomized-sketch';
  /** Sketch width q when method is 'randomized-sketch'; null on the direct path. */
  sketchWidth: number | null;
  /** Exact Frobenius norm over the given matrix. */
  frobenius: number;
  /** ||W||_F^2 / sigma1^2 from the largest eigenvalue; null for a zero matrix. */
  stableRank: number | null;
}

export interface ExpertSpectralMetricsResult {
  alpha: number;
  effectiveRankRatio: number;
  spectralSpikeRatio: number;
  conditionNumberProxy: number;
  singularValuesNorm: number[];
  spectralZone: SpectralHealthZone;
  tailCount: number;
  alphaReliable: boolean;
  alphaCi90?: [number, number] | null;
  alphaNote?: string;
}

export interface KLMetricsKernel {
  klForward: number;
  klReverse: number;
  jsDivergence: number;
}

export interface KLProbeBatchItemInput {
  expertIndex: number;
  curG: Float32Array;
  curU: Float32Array;
  curD: Float32Array;
  baseG?: Float32Array;
  baseU?: Float32Array;
  baseD?: Float32Array;
  useCurAsBase?: boolean;
}

export interface KLProbeDenseBaseline {
  outputs: Float32Array;
  rms: number;
  std: number;
  prob: Float32Array;
  hist: number[];
}

export interface KLProbeBatchItemResult {
  expertIndex: number;
  klForward: number;
  klReverse: number;
  jsDivergence: number;
  cosineSimilarity: number;
  rmsRatio: number;
  expertOutputRms: number;
  baseOutputRms: number;
  hasNonFinite: boolean;
  baseHist: number[];
  expertHist: number[];
}

function mulberry32Local(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** WeightWatcher gate: a Hill tail fit is only reliable with at least this many tail eigenvalues. */
export const SPECTRAL_ALPHA_MIN_TAIL = 50;

/**
 * Symmetric Jacobi eigensolver for a small d x d Gram matrix to obtain
 * exact eigenvalues (squared singular values) in pure TypeScript.
 */
export function computeSymmetricEigenvaluesDesc(matrix: Float64Array, d: number): Float64Array {
  const A = new Float64Array(matrix);
  const maxSweeps = 18;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < d - 1; p++) {
      for (let q = p + 1; q < d; q++) {
        const apq = A[p * d + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-11) continue;

        const app = A[p * d + p];
        const aqq = A[q * d + q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        A[p * d + p] = app - t * apq;
        A[q * d + q] = aqq + t * apq;
        A[p * d + q] = 0;
        A[q * d + p] = 0;

        for (let r = 0; r < d; r++) {
          if (r === p || r === q) continue;
          const arp = A[r * d + p];
          const arq = A[r * d + q];
          const nrp = c * arp - s * arq;
          const nrq = s * arp + c * arq;
          A[r * d + p] = nrp;
          A[p * d + r] = nrp;
          A[r * d + q] = nrq;
          A[q * d + r] = nrq;
        }
      }
    }
    if (maxOff < 1e-10) break;
  }

  const eigs = new Float64Array(d);
  for (let i = 0; i < d; i++) {
    eigs[i] = Math.max(0, A[i * d + i]);
  }
  eigs.sort((a, b) => b - a);
  return eigs;
}

function hillAlphaFromTail(tailValues: readonly number[], xmin: number): number | null {
  let n = 0;
  let logSum = 0;
  for (const lam of tailValues) {
    if (lam > xmin && Number.isFinite(lam)) {
      logSum += Math.log(lam / xmin);
      n++;
    }
  }
  return n > 0 && logSum > 1e-12 ? 1 + n / logSum : null;
}

function bootstrapHillCi90(
  tailValues: readonly number[],
  xmin: number,
  seed = 1234,
  replicates = 200,
): [number, number] | null {
  const usable = tailValues.filter((lam) => lam > xmin && Number.isFinite(lam));
  const n = usable.length;
  if (n < 3 || !(xmin > 0)) return null;
  const rng = mulberry32Local(seed);
  const estimates: number[] = [];
  for (let b = 0; b < replicates; b++) {
    let logSum = 0;
    for (let i = 0; i < n; i++) {
      const lam = usable[Math.floor(rng() * n)]!;
      logSum += Math.log(lam / xmin);
    }
    if (logSum > 1e-12) estimates.push(1 + n / logSum);
  }
  if (estimates.length < 10) return null;
  estimates.sort((a, b) => a - b);
  const lo = estimates[Math.max(0, Math.floor(0.05 * estimates.length))]!;
  const hi = estimates[Math.min(estimates.length - 1, Math.ceil(0.95 * estimates.length) - 1)]!;
  return [lo, hi];
}

export function computeStableRank(
  weights: Float32Array,
  rows: number,
  cols: number,
  options?: { iterations?: number; seed?: number },
): { stableRank: number | null; sigma1: number; frobenius: number } {
  const r = Math.max(0, Math.floor(rows));
  const c = Math.max(0, Math.floor(cols));
  const n = Math.min(r * c, weights.length);
  if (r <= 0 || c <= 0 || n <= 0) return { stableRank: null, sigma1: 0, frobenius: 0 };

  let frobSq = 0;
  for (let i = 0; i < n; i++) {
    const v = weights[i]!;
    if (Number.isFinite(v)) frobSq += v * v;
  }
  const frobenius = Math.sqrt(frobSq);
  if (!(frobenius > 0)) return { stableRank: null, sigma1: 0, frobenius: 0 };

  const maxIters = Math.min(500, Math.max(1, Math.floor(options?.iterations ?? 30)));
  const rng = mulberry32Local(options?.seed ?? 1234);
  let v = new Float64Array(c);
  let vNorm = 0;
  for (let j = 0; j < c; j++) {
    v[j] = 2 * rng() - 1;
    vNorm += v[j]! * v[j]!;
  }
  vNorm = Math.sqrt(vNorm);
  if (!(vNorm > 0)) {
    v[0] = 1;
  } else {
    for (let j = 0; j < c; j++) v[j]! /= vNorm;
  }

  const u = new Float64Array(r);
  const vNext = new Float64Array(c);
  const applyW = (vec: Float64Array, out: Float64Array) => {
    out.fill(0);
    for (let i = 0; i < r; i++) {
      const rowOff = i * c;
      let acc = 0;
      const lim = Math.min(c, n - rowOff);
      for (let j = 0; j < lim; j++) {
        const w = weights[rowOff + j]!;
        if (Number.isFinite(w)) acc += w * vec[j]!;
      }
      out[i] = acc;
    }
  };
  const applyWT = (vec: Float64Array, out: Float64Array) => {
    out.fill(0);
    for (let i = 0; i < r; i++) {
      const vi = vec[i]!;
      if (vi === 0) continue;
      const rowOff = i * c;
      const lim = Math.min(c, n - rowOff);
      for (let j = 0; j < lim; j++) {
        const w = weights[rowOff + j]!;
        if (Number.isFinite(w)) out[j]! += w * vi;
      }
    }
  };

  let sigma1 = 0;
  for (let iter = 0; iter < maxIters; iter++) {
    applyW(v, u);
    let uNorm = 0;
    for (let i = 0; i < r; i++) uNorm += u[i]! * u[i]!;
    uNorm = Math.sqrt(uNorm);
    if (!(uNorm > 0)) {
      sigma1 = 0;
      break;
    }
    sigma1 = uNorm;
    for (let i = 0; i < r; i++) u[i]! /= uNorm;
    applyWT(u, vNext);
    let vn = 0;
    for (let j = 0; j < c; j++) vn += vNext[j]! * vNext[j]!;
    vn = Math.sqrt(vn);
    if (!(vn > 0)) break;
    let dot = 0;
    for (let j = 0; j < c; j++) {
      vNext[j]! /= vn;
      dot += vNext[j]! * v[j]!;
    }
    v = vNext.slice();
    if (Math.abs(dot) > 1 - 1e-12) break;
  }

  applyW(v, u);
  let uNorm = 0;
  for (let i = 0; i < r; i++) uNorm += u[i]! * u[i]!;
  sigma1 = Math.sqrt(uNorm);
  if (!(sigma1 > 0)) return { stableRank: null, sigma1: 0, frobenius };

  let sr = frobSq / (sigma1 * sigma1);
  const maxSr = Math.min(r, c);
  if (sr < 1) sr = 1;
  if (sr > maxSr) sr = maxSr;
  return { stableRank: sr, sigma1, frobenius };
}

function seededGaussian(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function orthonormalizeColumns(matrix: Float64Array, nRows: number, q: number): void {
  for (let col = 0; col < q; col++) {
    for (let pass = 0; pass < 2; pass++) {
      for (let prev = 0; prev < col; prev++) {
        let dot = 0;
        for (let i = 0; i < nRows; i++) dot += matrix[i * q + col]! * matrix[i * q + prev]!;
        if (dot === 0) continue;
        for (let i = 0; i < nRows; i++) matrix[i * q + col]! -= dot * matrix[i * q + prev]!;
      }
    }
    let norm = 0;
    for (let i = 0; i < nRows; i++) norm += matrix[i * q + col]! * matrix[i * q + col]!;
    norm = Math.sqrt(norm);
    if (norm > 1e-12) {
      for (let i = 0; i < nRows; i++) matrix[i * q + col]! /= norm;
    } else {
      for (let i = 0; i < nRows; i++) matrix[i * q + col] = 0;
    }
  }
}

export function estimateSpectralAlphaLarge(
  weights: Float32Array,
  rows: number,
  cols: number,
  options?: { maxEvals?: number; seed?: number },
): SpectralAlphaLargeEstimate {
  const r = Math.max(0, Math.floor(rows));
  const c = Math.max(0, Math.floor(cols));
  const n = Math.min(r * c, weights.length);
  const minDim = Math.min(r, c);
  const seed = options?.seed ?? 1234;

  const zeroResult = (method: SpectralAlphaLargeEstimate['method'], sketchWidth: number | null): SpectralAlphaLargeEstimate => ({
    alpha: null,
    tailCount: 0,
    alphaReliable: false,
    alphaCi90: null,
    alphaNote: 'Zero/empty matrix: spectrum is empty, alpha is undefined. Insufficient tail (0 < 50).',
    eigenvalues: [],
    method,
    sketchWidth,
    frobenius: 0,
    stableRank: null,
  });

  if (r <= 0 || c <= 0 || n <= 0) return zeroResult('direct', null);

  let frobSq = 0;
  for (let i = 0; i < n; i++) {
    const v = weights[i]!;
    if (Number.isFinite(v)) frobSq += v * v;
  }
  const frobenius = Math.sqrt(frobSq);
  if (!(frobenius > 0)) return zeroResult('direct', null);

  const at = (i: number, j: number): number => {
    const idx = i * c + j;
    if (idx >= n) return 0;
    const v = weights[idx]!;
    return Number.isFinite(v) ? v : 0;
  };

  let eigs: Float64Array;
  let method: SpectralAlphaLargeEstimate['method'];
  let sketchWidth: number | null = null;

  if (minDim <= 256) {
    method = 'direct';
    if (c <= r) {
      const gram = new Float64Array(c * c);
      for (let i = 0; i < c; i++) {
        for (let j = i; j < c; j++) {
          let dot = 0;
          for (let k = 0; k < r; k++) dot += at(k, i) * at(k, j);
          gram[i * c + j] = dot;
          gram[j * c + i] = dot;
        }
      }
      eigs = computeSymmetricEigenvaluesDesc(gram, c);
    } else {
      const gram = new Float64Array(r * r);
      for (let i = 0; i < r; i++) {
        for (let j = i; j < r; j++) {
          let dot = 0;
          for (let k = 0; k < c; k++) dot += at(i, k) * at(j, k);
          gram[i * r + j] = dot;
          gram[j * r + i] = dot;
        }
      }
      eigs = computeSymmetricEigenvaluesDesc(gram, r);
    }
  } else {
    method = 'randomized-sketch';
    const q = Math.min(minDim, Math.min(256, Math.max(1, Math.floor(options?.maxEvals ?? 64))));
    sketchWidth = q;
    const rng = mulberry32Local(seed);
    const omega = new Float64Array(c * q);
    for (let i = 0; i < c * q; i++) omega[i] = seededGaussian(rng);
    const matMulW = (colsXq: Float64Array, nIn: number, out: Float64Array) => {
      for (let i = 0; i < r; i++) {
        for (let k = 0; k < q; k++) {
          let acc = 0;
          for (let j = 0; j < nIn; j++) acc += at(i, j) * colsXq[j * q + k]!;
          out[i * q + k] = acc;
        }
      }
    };
    const matMulWT = (rowsXq: Float64Array, out: Float64Array) => {
      for (let j = 0; j < c; j++) {
        for (let k = 0; k < q; k++) {
          let acc = 0;
          for (let i = 0; i < r; i++) acc += at(i, j) * rowsXq[i * q + k]!;
          out[j * q + k] = acc;
        }
      }
    };
    let y = new Float64Array(r * q);
    matMulW(omega, c, y);
    orthonormalizeColumns(y, r, q);
    for (let round = 0; round < 2; round++) {
      const z = new Float64Array(c * q);
      matMulWT(y, z);
      const yNext = new Float64Array(r * q);
      matMulW(z, c, yNext);
      orthonormalizeColumns(yNext, r, q);
      y = yNext;
    }
    const b = new Float64Array(q * c);
    for (let k = 0; k < q; k++) {
      for (let j = 0; j < c; j++) {
        let acc = 0;
        for (let i = 0; i < r; i++) acc += y[i * q + k]! * at(i, j);
        b[k * c + j] = acc;
      }
    }
    const gram = new Float64Array(q * q);
    for (let i = 0; i < q; i++) {
      for (let j = i; j < q; j++) {
        let dot = 0;
        for (let k = 0; k < c; k++) dot += b[i * c + k]! * b[j * c + k]!;
        gram[i * q + j] = dot;
        gram[j * q + i] = dot;
      }
    }
    eigs = computeSymmetricEigenvaluesDesc(gram, q);
  }

  const m = eigs.length;
  const dropTop = m > 16 ? 4 : 0;
  const tailAll = Array.from(eigs.slice(dropTop));
  const xmin = tailAll.length > 0 ? tailAll[tailAll.length - 1]! : 0;
  const tailValues = tailAll.filter((lam) => lam > xmin * 1.0001 && lam > 0);
  const tailCount = tailValues.length;
  const alphaRaw = hillAlphaFromTail(tailValues, xmin);
  const alpha = alphaRaw === null ? null : Math.max(1.0, Math.min(10.0, alphaRaw));
  const alphaReliable = tailCount >= SPECTRAL_ALPHA_MIN_TAIL;
  const alphaCi90 = bootstrapHillCi90(tailValues, xmin, (seed ^ 0xb007) >>> 0);

  let alphaNote: string | undefined;
  if (tailCount === 0 || alpha === null) {
    alphaNote =
      'Degenerate tail: eigenvalues above xmin have ~zero log-spread (flat spectrum) — Hill alpha is undefined, no value reported.';
  } else if (!alphaReliable) {
    alphaNote = `Insufficient tail: only ${tailCount} eigenvalues above xmin (WeightWatcher gate is >=${SPECTRAL_ALPHA_MIN_TAIL}) — alpha is indicative only, not reliable.`;
  }

  const lambda1 = m > 0 ? eigs[0]! : 0;
  let stableRank: number | null = null;
  if (lambda1 > 0) {
    stableRank = frobSq / lambda1;
    const maxSr = minDim;
    if (stableRank < 1) stableRank = 1;
    if (stableRank > maxSr) stableRank = maxSr;
  }

  return {
    alpha,
    tailCount,
    alphaReliable,
    alphaCi90,
    ...(alphaNote ? { alphaNote } : {}),
    eigenvalues: Array.from(eigs),
    method,
    sketchWidth,
    frobenius,
    stableRank,
  };
}

export function computeSpectralMetricsFromMatrix(
  weights: Float32Array,
  rows: number,
  cols: number,
): ExpertSpectralMetricsResult {
  const d = Math.min(16, Math.max(2, Math.min(rows, cols)));
  const colSample = Math.min(64, Math.max(d, cols));
  const rowStride = Math.max(1, Math.floor(rows / d));
  const colStride = Math.max(1, Math.floor(cols / colSample));

  const sub = new Float64Array(d * colSample);
  let totalEnergy = 0;
  for (let i = 0; i < d; i++) {
    const r = Math.min(rows - 1, i * rowStride);
    const rowOff = r * cols;
    for (let j = 0; j < colSample; j++) {
      const c = Math.min(cols - 1, j * colStride);
      const idx = rowOff + c;
      const v = idx < weights.length && Number.isFinite(weights[idx]) ? weights[idx] : 0;
      sub[i * colSample + j] = v;
      totalEnergy += v * v;
    }
  }

  if (totalEnergy <= 1e-14) {
    return {
      alpha: 0,
      effectiveRankRatio: 0,
      spectralSpikeRatio: 0,
      conditionNumberProxy: 0,
      singularValuesNorm: new Array(12).fill(0),
      spectralZone: 'dead_zero',
      tailCount: 0,
      alphaReliable: false,
      alphaCi90: null,
      alphaNote:
        'Zero matrix (dead_zero): no tail eigenvalues — legacy alpha=0 is a placeholder, not a WeightWatcher fit. Insufficient tail (0 < 50); do not interpret alpha.',
    };
  }

  const gram = new Float64Array(d * d);
  for (let i = 0; i < d; i++) {
    const offI = i * colSample;
    for (let j = i; j < d; j++) {
      const offJ = j * colSample;
      let dot = 0;
      for (let k = 0; k < colSample; k++) {
        dot += sub[offI + k] * sub[offJ + k];
      }
      gram[i * d + j] = dot;
      gram[j * d + i] = dot;
    }
  }

  const eigs = computeSymmetricEigenvaluesDesc(gram, d);
  const sigmas = new Float64Array(d);
  let sigmaSum = 0;
  for (let i = 0; i < d; i++) {
    sigmas[i] = Math.sqrt(Math.max(0, eigs[i]));
    sigmaSum += sigmas[i];
  }

  let specEntropy = 0;
  if (sigmaSum > 1e-12) {
    for (let i = 0; i < d; i++) {
      const p = sigmas[i] / sigmaSum;
      if (p > 1e-12) specEntropy -= p * Math.log(p);
    }
  }
  const effectiveRankRatio = Math.max(0, Math.min(1, Math.exp(specEntropy) / d));

  let eigSum = 0;
  for (let i = 0; i < d; i++) eigSum += eigs[i];
  const meanEig = eigSum / Math.max(1, d);
  const activeCount = Array.from(eigs).filter((ev) => ev >= meanEig * 0.04).length;
  const effectiveD = Math.max(3, activeCount);
  const kTail = Math.max(2, Math.floor(effectiveD * 0.65));
  const lambdaMin = Math.max(1e-12, eigs[Math.min(effectiveD - 1, kTail)]);
  let logRatioSum = 0;
  let validTail = 0;
  const tailValues: number[] = [];
  for (let i = 0; i < kTail; i++) {
    if (eigs[i] > lambdaMin * 1.0001) {
      logRatioSum += Math.log(eigs[i] / lambdaMin);
      validTail++;
      tailValues.push(eigs[i]!);
    }
  }
  const rawAlpha = validTail >= 2 && logRatioSum > 1e-6 ? 1 + validTail / logRatioSum : 6.0;
  const alpha = Math.max(1.0, Math.min(10.0, rawAlpha));

  const maxSig = Math.max(1e-12, sigmas[0]);
  const secondSig = d > 1 ? sigmas[1] : 0;
  const tailSig = sigmas[Math.max(0, Math.min(d - 1, 7))];
  const spectralSpikeRatio = Math.min(50, secondSig > 1e-9 ? maxSig / secondSig : 50);
  const conditionNumberProxy = Math.min(500, tailSig > 1e-9 ? maxSig / tailSig : 500);

  const singularValuesNorm: number[] = [];
  for (let i = 0; i < 12; i++) {
    singularValuesNorm.push(i < d ? sigmas[i] / maxSig : 0);
  }

  let spectralZone: SpectralHealthZone = 'optimal_heavy_tail';
  if (effectiveRankRatio < 0.36) {
    spectralZone = 'rank_collapsed';
  } else if (alpha < 2.0) {
    spectralZone = 'over_correlated';
  } else if (alpha > 5.0) {
    spectralZone = 'under_trained';
  }

  const tailCount = validTail;
  const alphaReliable = tailCount >= SPECTRAL_ALPHA_MIN_TAIL;
  const alphaCi90 = bootstrapHillCi90(tailValues, lambdaMin, 1234);

  return {
    alpha,
    effectiveRankRatio,
    spectralSpikeRatio,
    conditionNumberProxy,
    singularValuesNorm,
    spectralZone,
    tailCount,
    alphaReliable,
    alphaCi90,
    alphaNote: alphaReliable
      ? undefined
      : `Insufficient tail: legacy d<=16 Gram fit Hill alpha on only ${tailCount} eigenvalues above lambdaMin; WeightWatcher requires >=${SPECTRAL_ALPHA_MIN_TAIL} tail eigenvalues for a reliable alpha (Hill sd ~ (alpha-1)/sqrt(n), so n=${tailCount} is statistically meaningless). Treat alpha as indicative only — consumers must show this insufficient-tail warning; use estimateSpectralAlphaLarge/computeStableRank for gated estimates.`,
  };
}

export function cosineSimKernel(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    const va = Number.isFinite(a[i]) ? a[i] : 0;
    const vb = Number.isFinite(b[i]) ? b[i] : 0;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na * nb);
  return denom > 1e-12 ? Math.max(-1, Math.min(1, dot / denom)) : 0;
}

export function computePairwiseBestTwinsKernel(
  entries: { expertIndex: number; fingerprint: Float32Array }[],
): { expertIndex: number; nearestTwinExpert: number; nearestTwinCosine: number }[] {
  const out: { expertIndex: number; nearestTwinExpert: number; nearestTwinCosine: number }[] = [];
  for (let i = 0; i < entries.length; i++) {
    const a = entries[i]!;
    let bestTwin = a.expertIndex;
    let bestCos = 0;
    let found = false;
    for (let j = 0; j < entries.length; j++) {
      if (i === j) continue;
      const b = entries[j]!;
      const c = cosineSimKernel(a.fingerprint, b.fingerprint);
      if (!found || Math.abs(c) > Math.abs(bestCos)) {
        bestCos = c;
        bestTwin = b.expertIndex;
        found = true;
      }
    }
    if (found) {
      out.push({ expertIndex: a.expertIndex, nearestTwinExpert: bestTwin, nearestTwinCosine: bestCos });
    }
  }
  return out;
}

const PROBE_TOKENS = 8;
const PROBE_DIM = 32;
const PROBE_HIDDEN = 16;
const KL_EPS = 1e-7;
const HIST_BINS = 10;

export function computeKLAndJSDivergenceKernel(pRaw: Float32Array, qRaw: Float32Array): KLMetricsKernel {
  const n = Math.min(pRaw.length, qRaw.length);
  if (n === 0) return { klForward: 0, klReverse: 0, jsDivergence: 0 };

  let sumP = 0;
  let sumQ = 0;
  for (let i = 0; i < n; i++) {
    const pv = Number.isFinite(pRaw[i]) && pRaw[i] > 0 ? pRaw[i] : 0;
    const qv = Number.isFinite(qRaw[i]) && qRaw[i] > 0 ? qRaw[i] : 0;
    sumP += pv + KL_EPS;
    sumQ += qv + KL_EPS;
  }

  let klForward = 0;
  let klReverse = 0;
  let jsHalf = 0;
  const invP = sumP > 0 ? 1 / sumP : 1 / n;
  const invQ = sumQ > 0 ? 1 / sumQ : 1 / n;

  for (let i = 0; i < n; i++) {
    const p = ((Number.isFinite(pRaw[i]) && pRaw[i] > 0 ? pRaw[i] : 0) + KL_EPS) * invP;
    const q = ((Number.isFinite(qRaw[i]) && qRaw[i] > 0 ? qRaw[i] : 0) + KL_EPS) * invQ;
    const m = 0.5 * (p + q);
    klForward += p * Math.log(p / q);
    klReverse += q * Math.log(q / p);
    jsHalf += p * Math.log(p / m) + q * Math.log(q / m);
  }

  return {
    klForward: Math.max(0, Number.isFinite(klForward) ? klForward : 0),
    klReverse: Math.max(0, Number.isFinite(klReverse) ? klReverse : 0),
    jsDivergence: Math.max(0, Number.isFinite(jsHalf) ? 0.5 * jsHalf : 0),
  };
}

export function logitsToSoftmaxProbKernel(logits: Float32Array, temperature: number): Float32Array {
  const n = logits.length;
  const out = new Float32Array(n);
  if (n === 0) return out;
  const invT = 1 / Math.max(0.02, temperature);
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(logits[i]) ? logits[i] * invT : 0;
    if (v > maxVal) maxVal = v;
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(logits[i]) ? logits[i] * invT : 0;
    const e = Math.exp(Math.max(-40, Math.min(40, v - maxVal)));
    out[i] = e;
    sum += e;
  }
  if (sum <= 0 || !Number.isFinite(sum)) {
    out.fill(1 / n);
    return out;
  }
  const invSum = 1 / sum;
  for (let i = 0; i < n; i++) out[i] *= invSum;
  return out;
}

export function buildCompactHistogramKernel(logits: Float32Array, scale: number): number[] {
  const bins = new Array<number>(HIST_BINS).fill(0);
  if (logits.length === 0) return bins;
  const span = Math.max(0.05, scale * 2.4);
  for (let i = 0; i < logits.length; i++) {
    const v = Number.isFinite(logits[i]) ? logits[i] : 0;
    const norm = (v + span) / (2 * span);
    const idx = Math.max(0, Math.min(HIST_BINS - 1, Math.floor(norm * HIST_BINS)));
    bins[idx] += 1;
  }
  const inv = 1 / logits.length;
  for (let b = 0; b < HIST_BINS; b++) bins[b] = Number((bins[b] * inv).toFixed(4));
  return bins;
}

export function computeStdKernel(arr: Float32Array): number {
  if (arr.length === 0) return 0;
  let mean = 0;
  for (let i = 0; i < arr.length; i++) mean += arr[i];
  mean /= arr.length;
  let v = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - mean;
    v += d * d;
  }
  return Math.sqrt(v / arr.length);
}

export function runProbeSwiGLUKernel(
  X: Float32Array,
  gateW: Float32Array,
  upW: Float32Array,
  downW: Float32Array,
): { outputs: Float32Array; rms: number; hasNonFinite: boolean } {
  const outputs = new Float32Array(PROBE_TOKENS * PROBE_DIM);
  const hidden = new Float32Array(PROBE_HIDDEN);
  let hasNonFinite = false;
  let sumSq = 0;

  for (let t = 0; t < PROBE_TOKENS; t++) {
    const xBase = t * PROBE_DIM;
    for (let h = 0; h < PROBE_HIDDEN; h++) {
      let g = 0;
      let u = 0;
      const wBase = h * PROBE_DIM;
      for (let d = 0; d < PROBE_DIM; d++) {
        const xv = X[xBase + d];
        const gw = wBase + d < gateW.length ? gateW[wBase + d] : 0;
        const uw = wBase + d < upW.length ? upW[wBase + d] : 0;
        if (!Number.isFinite(gw) || !Number.isFinite(uw)) {
          hasNonFinite = true;
        } else {
          g += gw * xv;
          u += uw * xv;
        }
      }
      const silu = g / (1 + Math.exp(-Math.max(-20, Math.min(20, g))));
      hidden[h] = silu * u;
    }

    for (let d = 0; d < PROBE_DIM; d++) {
      let y = 0;
      const dBase = d * PROBE_HIDDEN;
      for (let h = 0; h < PROBE_HIDDEN; h++) {
        const dw = dBase + h < downW.length ? downW[dBase + h] : 0;
        if (!Number.isFinite(dw)) {
          hasNonFinite = true;
        } else {
          y += dw * hidden[h];
        }
      }
      if (!Number.isFinite(y)) {
        hasNonFinite = true;
        outputs[xBase + d] = 0;
      } else {
        outputs[xBase + d] = y;
        sumSq += y * y;
      }
    }
  }

  const rms = Math.sqrt(sumSq / Math.max(1, outputs.length));
  return { outputs, rms, hasNonFinite };
}

export function evaluateKLProbeBatchKernel(
  probeX: Float32Array,
  items: KLProbeBatchItemInput[],
  denseBaseline: KLProbeDenseBaseline | null,
): KLProbeBatchItemResult[] {
  const results: KLProbeBatchItemResult[] = new Array(items.length);
  for (let i = 0; i < items.length; i++) {
    const item = items[i]!;
    const curRes = runProbeSwiGLUKernel(probeX, item.curG, item.curU, item.curD);

    let baseOutputs: Float32Array;
    let baseRms: number;
    let baseStd: number;
    let baseProb: Float32Array;
    let baseHist: number[];

    if (denseBaseline) {
      baseOutputs = denseBaseline.outputs;
      baseRms = denseBaseline.rms;
      baseStd = denseBaseline.std;
      baseProb = denseBaseline.prob;
      baseHist = denseBaseline.hist;
    } else {
      const bRes =
        item.useCurAsBase || !item.baseG || !item.baseU || !item.baseD
          ? curRes
          : runProbeSwiGLUKernel(probeX, item.baseG, item.baseU, item.baseD);
      baseOutputs = bRes.outputs;
      baseRms = bRes.rms;
      baseStd = Math.max(0.05, computeStdKernel(baseOutputs));
      const temp = Math.max(0.14, baseStd * 1.35);
      baseProb = logitsToSoftmaxProbKernel(baseOutputs, temp);
      baseHist = buildCompactHistogramKernel(baseOutputs, baseStd);
    }

    const temp = Math.max(0.14, baseStd * 1.35);
    const curProb = logitsToSoftmaxProbKernel(curRes.outputs, temp);
    const kl = computeKLAndJSDivergenceKernel(baseProb, curProb);
    const cos = cosineSimKernel(baseOutputs, curRes.outputs);
    const rmsRatio = baseRms > 1e-8 ? curRes.rms / baseRms : curRes.rms > 1e-8 ? 2.0 : 1.0;

    results[i] = {
      expertIndex: item.expertIndex,
      klForward: kl.klForward,
      klReverse: kl.klReverse,
      jsDivergence: kl.jsDivergence,
      cosineSimilarity: cos,
      rmsRatio,
      expertOutputRms: curRes.rms,
      baseOutputRms: baseRms,
      hasNonFinite: curRes.hasNonFinite,
      baseHist,
      expertHist: buildCompactHistogramKernel(curRes.outputs, baseStd),
    };
  }
  return results;
}

export async function sha256BytesZeroCopy(bytes: Uint8Array): Promise<Uint8Array> {
  const input: BufferSource =
    typeof SharedArrayBuffer !== 'undefined' && bytes.buffer instanceof SharedArrayBuffer
      ? bytes.slice()
      : (bytes as Uint8Array<ArrayBuffer>);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', input);
  return new Uint8Array(digest);
}

export async function hashBytesHexAsync(bytes: Uint8Array): Promise<string> {
  const digest = await sha256BytesZeroCopy(bytes);
  let hex = '';
  for (let i = 0; i < digest.length; i++) {
    hex += digest[i].toString(16).padStart(2, '0');
  }
  return hex;
}
