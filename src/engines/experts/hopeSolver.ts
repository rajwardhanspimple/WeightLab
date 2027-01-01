import { mulberry32 } from '../../core/weightMath';

/**
 * HOPE prune-set QP solver (CONTEXT.md Appendix C §2, WP 3.2).
 *
 * Solves  min_p  p^T F p   s.t.  p in {0,1}^E, sum(p) = P
 * where F is an IMPORTED pairwise-interaction matrix (BYOT lane; this module
 * never computes activations). F_ij = E[g_i g_j ||f_i|| ||f_j||] over
 * co-selected tokens; diag F_kk = E[a_k^2], a = g*||f|| — NOT squared REAP
 * (REAP diag would be (E[a])^2; HOPE diag differs by Var(a)).
 *
 * Relaxation (llm-compressor uses SciPy SLSQP in the paper's reference code;
 * here TS-native): projected gradient on the capped simplex
 * {p in [0,1]^E, sum p = P}, projection by bisection on theta with
 * p_i = clip(v_i - theta, 0, 1). Step = 1/L with L = 2*lambda_max(F)
 * (Lipschitz constant of grad f = 2Fp), lambda_max estimated by seeded
 * power iteration. Then top-P rounding (ties -> lower index) and 1-for-1
 * swap refinement (best improving swap, maintained row sums, layer-sized budget).
 * The diagonal greedy set (P smallest F_ii, reported as `greedyObjective`)
 * and an interaction-aware forward-greedy set are refined the same way and
 * the best refined set is returned, so the result is never worse than the
 * greedy baseline.
 *
 * F is symmetrized ((F+F^T)/2) internally; p^T F p is unchanged by this.
 * Deterministic throughout: the only randomness is the seeded power-
 * iteration start vector (mulberry32); all tie-breaks go to the lower index.
 */

export interface HopeSolveResult {
  prunedIndices: number[];
  objective: number;
  relaxationObjective: number;
  greedyObjective: number;
  iterations: number;
  converged: boolean;
  /** Whether the returned set passed a final exhaustive one-for-one swap scan. */
  swapStable: boolean;
  swaps: number;
}

const DEFAULT_MAX_ITERATIONS = 1000;
const DEFAULT_TOLERANCE = 1e-10;
const DEFAULT_SEED = 0x9e3779b9;
const MAX_EXCHANGE_PHASES = 20;
const POWER_ITERATIONS = 200;
const PROJECTION_BISECTION_ITERS = 80;

function validateExpertCount(E: number): void {
  if (!Number.isInteger(E) || E < 1) {
    throw new RangeError(`E must be a positive integer, got ${E}`);
  }
}

function validatePruneCount(pruneCount: number, E: number): void {
  if (!Number.isInteger(pruneCount) || pruneCount < 0 || pruneCount > E) {
    throw new RangeError(`pruneCount must be an integer in [0, ${E}], got ${pruneCount}`);
  }
}

/** Validates length/finiteness and returns a symmetrized Float64 copy. */
function validateAndSymmetrize(F: ArrayLike<number>, E: number): Float64Array {
  validateExpertCount(E);
  if (F.length !== E * E) {
    throw new RangeError(`F length must be E*E = ${E * E}, got ${F.length}`);
  }
  const S = new Float64Array(E * E);
  for (let i = 0; i < E * E; i++) {
    const v = F[i]!;
    if (!Number.isFinite(v)) {
      throw new RangeError(`F[${i}] is not finite: ${v}`);
    }
    S[i] = v;
  }
  for (let i = 0; i < E; i++) {
    for (let j = i + 1; j < E; j++) {
      const avg = 0.5 * (S[i * E + j]! + S[j * E + i]!);
      S[i * E + j] = avg;
      S[j * E + i] = avg;
    }
  }
  return S;
}

/** p^T F p for a binary prune vector given by its index set (raw F, index order). */
export function hopeObjective(F: ArrayLike<number>, E: number, pruned: Iterable<number>): number {
  validateExpertCount(E);
  if (F.length !== E * E) {
    throw new RangeError(`F length must be E*E = ${E * E}, got ${F.length}`);
  }
  for (let i = 0; i < E * E; i++) {
    if (!Number.isFinite(F[i]!)) {
      throw new RangeError(`F[${i}] is not finite: ${F[i]}`);
    }
  }
  const idx = [...new Set(pruned)].sort((a, b) => a - b);
  for (const i of idx) {
    if (!Number.isInteger(i) || i < 0 || i >= E) {
      throw new RangeError(`pruned index ${i} out of range [0, ${E})`);
    }
  }
  let acc = 0;
  for (const i of idx) {
    let row = 0;
    for (const j of idx) row += F[i * E + j]!;
    acc += row;
  }
  return acc;
}

function matVec(S: Float64Array, E: number, x: Float64Array, out: Float64Array): void {
  for (let i = 0; i < E; i++) {
    let acc = 0;
    const base = i * E;
    for (let j = 0; j < E; j++) acc += S[base + j]! * x[j]!;
    out[i] = acc;
  }
}

function quadForm(S: Float64Array, E: number, p: Float64Array): number {
  const Fp = new Float64Array(E);
  matVec(S, E, p, Fp);
  let acc = 0;
  for (let i = 0; i < E; i++) acc += p[i]! * Fp[i]!;
  return acc;
}

function setObjective(S: Float64Array, E: number, set: readonly number[]): number {
  let acc = 0;
  for (const i of set) {
    let row = 0;
    const base = i * E;
    for (const j of set) row += S[base + j]!;
    acc += row;
  }
  return acc;
}

/** Spectral-norm estimate |lambda_dom| via seeded power iteration. */
function spectralNormEstimate(S: Float64Array, E: number, seed: number): number {
  const rng = mulberry32(seed);
  const v = new Float64Array(E);
  let norm = 0;
  for (let i = 0; i < E; i++) {
    v[i] = rng() * 2 - 1;
    norm += v[i]! * v[i]!;
  }
  norm = Math.sqrt(norm);
  if (norm === 0) return 0;
  for (let i = 0; i < E; i++) v[i]! /= norm;

  const w = new Float64Array(E);
  let lambda = 0;
  for (let iter = 0; iter < POWER_ITERATIONS; iter++) {
    matVec(S, E, v, w);
    let n = 0;
    for (let i = 0; i < E; i++) n += w[i]! * w[i]!;
    n = Math.sqrt(n);
    if (n === 0) return 0;
    for (let i = 0; i < E; i++) v[i] = w[i]! / n;
    const rel = Math.abs(n - lambda) / (1 + Math.abs(lambda));
    lambda = n;
    if (iter > 0 && rel < 1e-13) break;
  }
  return lambda;
}

/** Euclidean projection onto {p in [0,1]^E, sum p = P} via bisection on theta. */
function projectCappedSimplex(v: Float64Array, E: number, P: number, out: Float64Array): void {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < E; i++) {
    if (v[i]! < lo) lo = v[i]!;
    if (v[i]! > hi) hi = v[i]!;
  }
  lo -= 1; // theta = min(v)-1 projects everything to 1 -> sum = E >= P
  // theta = max(v) projects everything to 0 -> sum = 0 <= P
  for (let iter = 0; iter < PROJECTION_BISECTION_ITERS; iter++) {
    const theta = 0.5 * (lo + hi);
    let sum = 0;
    for (let i = 0; i < E; i++) {
      const t = v[i]! - theta;
      sum += t < 0 ? 0 : t > 1 ? 1 : t;
    }
    if (sum > P) lo = theta;
    else hi = theta;
  }
  const theta = 0.5 * (lo + hi);
  for (let i = 0; i < E; i++) {
    const t = v[i]! - theta;
    out[i] = t < 0 ? 0 : t > 1 ? 1 : t;
  }
}

/**
 * Swap refinement. Maintains r_i = sum_{j in P} F_ij for all i;
 * swapping pruned i out and kept j in has delta
 *   -2 r_i + F_ii + 2 (r_j - F_ji) + F_jj,
 * so each candidate pair is O(1) after an O(E) row-sum update per swap.
 * Applies the single best strictly-improving 1-for-1 swap per sweep
 * (ties -> lowest i, then lowest j), until locally stable or the scan budget runs out.
 * When an m-exchange candidate count C(P,m)*C(E-P,m) is small enough
 * (<= 2M pairs, m = 2, 3, ...), a best-improving m-for-m exchange phase
 * follows each 1-swap phase. On large layers, shortlist promising pairs
 * from the previous single-swap deltas and search all pairs on that list.
 */
function refineSwaps(S: Float64Array, E: number, initial: readonly number[]) {
  const pruned = new Array<boolean>(E).fill(false);
  for (const i of initial) pruned[i] = true;

  const r = new Float64Array(E);
  for (let i = 0; i < E; i++) {
    let acc = 0;
    const base = i * E;
    for (let j = 0; j < E; j++) if (pruned[j]) acc += S[base + j]!;
    r[i] = acc;
  }
  let objective = 0;
  for (let i = 0; i < E; i++) if (pruned[i]) objective += r[i]!;

  const P = initial.length;
  const K = E - P;
  const prunedList: number[] = [];
  const keptList: number[] = [];

  const binom = (n: number, k: number): number => {
    let v = 1;
    for (let i = 0; i < k; i++) v = (v * (n - i)) / (i + 1);
    return v;
  };

  /** Best strictly-improving m-for-m exchange, or null. Deterministic scan. */
  const findBestExchange = (
    m: number,
  ): { delta: number; outIdx: number[]; inIdx: number[] } | null => {
    prunedList.length = 0;
    keptList.length = 0;
    for (let i = 0; i < E; i++) (pruned[i] ? prunedList : keptList).push(i);
    if (m === 2 && binom(P, 2) * binom(K, 2) > 2_000_000) {
      // A single swap may be costly alone but beneficial with a second one.
      // Rank each endpoint by its cheapest swap across the entire partition.
      const cost = new Float64Array(E).fill(Infinity);
      for (const i of prunedList) for (const j of keptList) {
        const delta = S[i*E+i]! + S[j*E+j]! + 2*(r[j]! - r[i]! - S[j*E+i]!);
        cost[i] = Math.min(cost[i]!, delta);
        cost[j] = Math.min(cost[j]!, delta);
      }
      for (const side of [prunedList, keptList]) {
        side.sort((i,j) => cost[i]! - cost[j]! || i-j);
        side.length = Math.min(24, side.length);
        side.sort((i,j) => i-j);
      }
    }
    let bestDelta = -(1e-12 * (1 + Math.abs(objective)));
    let bestOut: number[] | null = null;
    let bestIn: number[] | null = null;
    const outSel = new Array<number>(m).fill(0);
    const inSel = new Array<number>(m).fill(0);

    const evaluate = (): void => {
      let internalOut = 0;
      let outCross = 0;
      for (let a = 0; a < m; a++) {
        const x = outSel[a]!;
        let cross = r[x]!;
        for (let b = 0; b < m; b++) {
          internalOut += S[x * E + outSel[b]!]!;
          cross -= S[x * E + outSel[b]!]!;
        }
        outCross += cross;
      }
      let internalIn = 0;
      let inCross = 0;
      for (let a = 0; a < m; a++) {
        const y = inSel[a]!;
        let cross = r[y]!;
        for (let b = 0; b < m; b++) {
          internalIn += S[y * E + inSel[b]!]!;
          cross -= S[y * E + outSel[b]!]!;
        }
        inCross += cross;
      }
      const delta = internalIn - internalOut + 2 * (inCross - outCross);
      if (delta < bestDelta) {
        bestDelta = delta;
        bestOut = [...outSel];
        bestIn = [...inSel];
      }
    };
    const searchIn = (depth: number, start: number): void => {
      if (depth === m) {
        evaluate();
        return;
      }
      for (let idx = start; idx <= keptList.length - (m - depth); idx++) {
        inSel[depth] = keptList[idx]!;
        searchIn(depth + 1, idx + 1);
      }
    };
    const searchOut = (depth: number, start: number): void => {
      if (depth === m) {
        searchIn(0, 0);
        return;
      }
      for (let idx = start; idx <= prunedList.length - (m - depth); idx++) {
        outSel[depth] = prunedList[idx]!;
        searchOut(depth + 1, idx + 1);
      }
    };
    searchOut(0, 0);
    return bestOut && bestIn ? { delta: bestDelta, outIdx: bestOut, inIdx: bestIn } : null;
  };

  // A single pass inspects P*K pairs. Allow an entire large set to turn
  // over, bounding total work across phases for very large layers.
  let stable = false;
  let swaps = 0;
  let scans = Math.max(20, Math.min(2 * E, Math.floor(32_000_000 / (P * K))));
  for (let phase = 0; phase <= MAX_EXCHANGE_PHASES; phase++) {
    while (scans > 0) {
      scans--;
      const eps = 1e-12 * (1 + Math.abs(objective));
      let bestDelta = -eps;
      let bestOut = -1;
      let bestIn = -1;
      for (let i = 0; i < E; i++) {
        if (!pruned[i]) continue;
        for (let j = 0; j < E; j++) {
          if (pruned[j]) continue;
          const delta =
            -2 * r[i]! + S[i * E + i]! + 2 * (r[j]! - S[j * E + i]!) + S[j * E + j]!;
          if (delta < bestDelta) {
            bestDelta = delta;
            bestOut = i;
            bestIn = j;
          }
        }
      }
      if (bestOut < 0) {
        stable = true;
        break;
      }
      swaps++;
      for (let k = 0; k < E; k++) {
        r[k] = r[k]! + S[k * E + bestIn]! - S[k * E + bestOut]!;
      }
      pruned[bestOut] = false;
      pruned[bestIn] = true;
      objective += bestDelta;
    }
    if (!scans || phase === MAX_EXCHANGE_PHASES) break;
    // Best-improving m-for-m exchange for the smallest m (2, 3, ...) whose
    // candidate count fits the budget; then back to 1-swaps.
    let appliedExchange = false;
    for (let m = 2; m <= Math.min(P, K); m++) {
      // Bound quadratic work per combination, including near-complete swaps
      // on balanced layers where the combination count falls again.
      if (m > 2 && binom(P, m) * binom(K, m) * m * m > 18_000_000) continue;
      const best = findBestExchange(m);
      if (!best) continue;
      for (let k = 0; k < E; k++) {
        let dr = 0;
        for (const j of best.inIdx) dr += S[k * E + j]!;
        for (const i of best.outIdx) dr -= S[k * E + i]!;
        r[k] = r[k]! + dr;
      }
      for (const i of best.outIdx) pruned[i] = false;
      for (const j of best.inIdx) pruned[j] = true;
      objective += best.delta;
      stable = false;
      appliedExchange = true;
      break;
    }
    if (!appliedExchange) break;
  }

  const out: number[] = [];
  for (let i = 0; i < E; i++) if (pruned[i]) out.push(i);
  return { prunedIndices: out, swaps, swapStable: stable };
}

export function solveHopePruning(
  F: ArrayLike<number> | Float64Array,
  E: number,
  pruneCount: number,
  options?: { maxIterations?: number; tolerance?: number; seed?: number },
): HopeSolveResult {
  const S = validateAndSymmetrize(F, E);
  validatePruneCount(pruneCount, E);
  const maxIterations = options?.maxIterations ?? DEFAULT_MAX_ITERATIONS;
  const tolerance = options?.tolerance ?? DEFAULT_TOLERANCE;
  const seed = options?.seed ?? DEFAULT_SEED;
  if (!Number.isInteger(maxIterations) || maxIterations < 0) {
    throw new RangeError(`maxIterations must be a non-negative integer, got ${maxIterations}`);
  }
  if (!(tolerance >= 0) || !Number.isFinite(tolerance)) {
    throw new RangeError(`tolerance must be a finite non-negative number, got ${tolerance}`);
  }
  const P = pruneCount;

  // Diagonal greedy baseline: P smallest F_ii (ties -> lower index).
  const byDiag = Array.from({ length: E }, (_, i) => i).sort(
    (a, b) => S[a * E + a]! - S[b * E + b]! || a - b,
  );
  const greedySet = byDiag.slice(0, P).sort((a, b) => a - b);
  const greedyObjective = setObjective(S, E, greedySet);

  if (P === 0) {
    return { prunedIndices: [], objective: 0, relaxationObjective: 0, greedyObjective, iterations: 0, converged: true, swaps: 0, swapStable: true };
  }
  if (P === E) {
    const all = Array.from({ length: E }, (_, i) => i);
    const obj = setObjective(S, E, all);
    return { prunedIndices: all, objective: obj, relaxationObjective: obj, greedyObjective, iterations: 0, converged: true, swaps: 0, swapStable: true };
  }

  // Projected gradient on the capped simplex from the uniform point.
  const lambda = spectralNormEstimate(S, E, seed);
  const step = lambda > 0 ? 1 / (2 * lambda) : 1; // 1/L, L = Lipschitz const of 2Fp
  const p = new Float64Array(E).fill(P / E);
  const Fp = new Float64Array(E);
  const v = new Float64Array(E);
  const pNext = new Float64Array(E);
  let prevObj = quadForm(S, E, p);
  let relaxationObjective = prevObj;
  let iterations = 0;
  let converged = false;

  for (let iter = 1; iter <= maxIterations; iter++) {
    matVec(S, E, p, Fp);
    for (let i = 0; i < E; i++) v[i] = p[i]! - step * 2 * Fp[i]!;
    projectCappedSimplex(v, E, P, pNext);
    const obj = quadForm(S, E, pNext);
    p.set(pNext);
    relaxationObjective = obj;
    iterations = iter;
    const relChange = Math.abs(obj - prevObj) / (1 + Math.abs(prevObj));
    prevObj = obj;
    if (relChange <= tolerance) {
      converged = true;
      break;
    }
  }

  // Top-P rounding (ties -> lower index first).
  const byP = Array.from({ length: E }, (_, i) => i).sort((a, b) => p[b]! - p[a]! || a - b);
  const roundedSet = byP.slice(0, P).sort((a, b) => a - b);

  // Interaction-aware forward-greedy candidate: repeatedly add the expert
  // with the smallest incremental cost F_ii + 2*sum_{j selected} F_ij
  // (ties -> lower index). A third deterministic start for swap refinement.
  const forwardSet: number[] = [];
  {
    const selected = new Array<boolean>(E).fill(false);
    const rowSum = new Float64Array(E); // sum_{j selected} F_ij
    for (let step = 0; step < P; step++) {
      let bestIdx = -1;
      let bestCost = Infinity;
      for (let i = 0; i < E; i++) {
        if (selected[i]) continue;
        const cost = S[i * E + i]! + 2 * rowSum[i]!;
        if (cost < bestCost) {
          bestCost = cost;
          bestIdx = i;
        }
      }
      selected[bestIdx] = true;
      forwardSet.push(bestIdx);
      for (let i = 0; i < E; i++) rowSum[i] = rowSum[i]! + S[i * E + bestIdx]!;
    }
    forwardSet.sort((a, b) => a - b);
  }

  // Swap-refine the rounded, greedy, and forward-greedy sets; keep the best
  // (earlier candidates win exact ties — deterministic).
  let choice = refineSwaps(S, E, roundedSet);
  let objective = setObjective(S, E, choice.prunedIndices);
  for (const candidate of [greedySet, forwardSet]) {
    const refined = refineSwaps(S, E, candidate);
    const refinedObj = setObjective(S, E, refined.prunedIndices);
    const eps = 1e-12 * (1 + Math.abs(objective));
    if (refinedObj < objective - eps) {
      choice = refined;
      objective = refinedObj;
    }
  }

  return { ...choice, objective, relaxationObjective, greedyObjective, iterations, converged };
}

/** Exhaustive optimum for validation at small E (E <= 24). Combinations are
 * enumerated lexicographically; ties keep the lexicographically first set. */
export function bruteForceHope(
  F: ArrayLike<number> | Float64Array,
  E: number,
  pruneCount: number,
): { indices: number[]; objective: number } {
  const S = validateAndSymmetrize(F, E);
  validatePruneCount(pruneCount, E);
  if (E > 24) {
    throw new RangeError(`bruteForceHope is only for E <= 24, got ${E}`);
  }
  const P = pruneCount;
  let bestObjective = Infinity;
  let bestIndices: number[] = [];
  const chosen: number[] = [];

  const dfs = (start: number, currentObj: number): void => {
    if (chosen.length === P) {
      if (currentObj < bestObjective) {
        bestObjective = currentObj;
        bestIndices = [...chosen];
      }
      return;
    }
    const remaining = P - chosen.length;
    for (let idx = start; idx <= E - remaining; idx++) {
      let add = S[idx * E + idx]!;
      for (const c of chosen) add += 2 * S[idx * E + c]!;
      chosen.push(idx);
      dfs(idx + 1, currentObj + add);
      chosen.pop();
    }
  };
  dfs(0, 0);
  return { indices: bestIndices, objective: bestObjective };
}
