import { readExpertProjectionBytes, type MoELayerRecord } from './moeEngine';
import { decodeTensorBytesToFloat32 } from '../../core/formats/quantCodecs';
import type { CompositeByteSegment, EvidenceLabel } from '../../core/types';
import { mulberry32 } from '../../core/weightMath';

/**
 * Router geometry (Phase 2, WP 2.3): weight-only pairwise structure of a layer's router
 * matrix — per-expert L2 norms, near-duplicate expert pairs (|cos| > threshold), dead
 * (zero-norm) experts, and a synthetic-probe z-loss proxy. This complements, and does not
 * duplicate, `computeRealRouterMetricsFromSlice` (hfProxyCore), which computes RMS/bias
 * priors; this module computes pairwise geometry only.
 *
 * Orientation logic mirrors the Phase 0 predicate in `moeEngine.readExpertProjectionBytes`
 * (transposed iff 2D, shape[1] === E and shape[0] !== E) and `getExpertSliceByteRange`:
 * - [E, H]  -> 'row-expert'        (expert vector = contiguous row e; square [E,E] lands
 *                                   here too, since the predicate requires shape[0] !== E
 *                                   for transposed — flagged in evidenceNote, never guessed)
 * - [H, E]  -> 'transposed-expert' (expert vector = strided column e, gathered by the
 *                                   Phase 0 gather in readExpertProjectionBytes)
 * - [E]     -> 'bias-only'         (1D bias: no weight matrix, geometry n/a)
 * - absent / unreadable / shape mismatch -> 'unavailable'
 *
 * Cost: E expert reads + decode = O(E·H) (worst router 256×8192 ≈ 2M floats, fine);
 * pairwise cosine O(E²·H/2) with pre-normalized rows and Float64 accumulators
 * (E=256, H=8192 ⇒ ~268M mult-adds ≈ 1–3 s in JS — acceptable for a per-layer diagnostic,
 * tests use small E); z-loss probes O(P·E·H), P=16 default. Note the transposed gather
 * re-reads the full matrix per expert inside readExpertProjectionBytes — inherent to
 * reusing that CRITICAL-upstream API rather than bypassing its overlay semantics.
 *
 * Evidence honesty: norms/cosines are computed directly from checkpoint bytes (`exact`);
 * `zLossProxy` uses seeded Gaussian probes through the real weights (`synthetic` at field
 * level — not token activations), so a 2D report's overall evidence is `approximate`.
 * Bias-only/unavailable reports are `exact` (they assert only byte presence/absence).
 */

export interface RouterGeometryReport {
  layerIndex: number;
  expertCount: number;
  orientation: 'row-expert' | 'transposed-expert' | 'bias-only' | 'unavailable';
  /** Per-expert L2 norms of the router weight vectors (null for bias-only/unavailable). */
  rowNorms: number[] | null;
  /** Pairs with |cos| > threshold, sorted descending by |cos| (cosine stored signed). */
  redundantPairs: { a: number; b: number; cosine: number }[];
  /** Experts whose vector norm is < 1e-12 (excluded from cosine pairs). Empty for bias-only. */
  deadExperts: number[];
  /** Max |cos| over non-flagged pairs; null when no such pair exists. */
  orphanCosineMax: number | null;
  /** Synthetic-probe router z-loss: mean(logsumexp(W·x)²) over seeded Gaussian probes. Null for bias-only/unavailable. */
  zLossProxy: number | null;
  evidence: EvidenceLabel;
  evidenceNote: string;
}

export interface AnalyzeRouterGeometryOptions {
  /** Flag pairs with |cos| above this (default 0.9). */
  cosineThreshold?: number;
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
  /** Number of seeded Gaussian probes for zLossProxy (default 16). */
  probeCount?: number;
}

const DEAD_NORM_EPSILON = 1e-12;
const DEFAULT_COSINE_THRESHOLD = 0.9;
const DEFAULT_PROBE_COUNT = 16;
const MAX_PROBE_COUNT = 4096;

function unavailableReport(layer: MoELayerRecord, note: string): RouterGeometryReport {
  return {
    layerIndex: layer.layerIndex,
    expertCount: layer.expertCount,
    orientation: 'unavailable',
    rowNorms: null,
    redundantPairs: [],
    deadExperts: [],
    orphanCosineMax: null,
    zLossProxy: null,
    evidence: 'exact',
    evidenceNote: note,
  };
}

/** Deterministic standard-normal generator (Box-Muller over mulberry32, spare cached). */
function makeGaussianGenerator(rng: () => number): () => number {
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    // 1 - rng() ∈ (0, 1] keeps log() finite without rejection loops.
    const u1 = 1 - rng();
    const u2 = rng();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    spare = r * Math.sin(theta);
    return r * Math.cos(theta);
  };
}

export async function analyzeRouterGeometry(
  layer: MoELayerRecord,
  options?: AnalyzeRouterGeometryOptions,
): Promise<RouterGeometryReport> {
  const threshold =
    options?.cosineThreshold !== undefined && Number.isFinite(options.cosineThreshold)
      ? options.cosineThreshold
      : DEFAULT_COSINE_THRESHOLD;
  const probeCountRaw = options?.probeCount;
  const probeCount =
    probeCountRaw !== undefined && Number.isFinite(probeCountRaw) && probeCountRaw > 0
      ? Math.min(MAX_PROBE_COUNT, Math.max(1, Math.floor(probeCountRaw)))
      : DEFAULT_PROBE_COUNT;

  const tensor = layer.routerTensor;
  const expertCount = layer.expertCount;
  if (!tensor || !(expertCount > 0)) {
    return unavailableReport(layer, 'No router tensor on this layer (or expertCount <= 0): geometry unavailable.');
  }

  const shape = tensor.logicalShape;

  // 1D bias [E]: no weight matrix exists, so pairwise geometry is n/a. Confirm the bytes
  // are actually readable before claiming bias-only; otherwise this is 'unavailable'.
  if (shape.length === 1 && shape[0] === expertCount) {
    const probe = await readExpertProjectionBytes(
      layer,
      'router',
      0,
      options?.expertSliceOverlays,
      options?.layerBinaryOverrides,
      options?.rawOverlays,
    );
    if (!probe) {
      return unavailableReport(layer, `Router bias tensor [${shape.join(', ')}] present but its bytes were unreadable.`);
    }
    return {
      layerIndex: layer.layerIndex,
      expertCount,
      orientation: 'bias-only',
      rowNorms: null,
      redundantPairs: [],
      deadExperts: [],
      orphanCosineMax: null,
      zLossProxy: null,
      evidence: 'exact',
      evidenceNote:
        '1D bias-only router: geometry n/a (no [E,H] weight matrix; per-expert bias priors are handled by computeRealRouterMetricsFromSlice).',
    };
  }

  // Orientation for 2D routers — mirrors the Phase 0 transposed predicate exactly:
  // transposed iff shape[1] === E && shape[0] !== E. Square [E,E] therefore defaults to
  // row-expert (and is called out in the note below rather than silently guessed).
  let orientation: 'row-expert' | 'transposed-expert' | null = null;
  let hiddenDim = 0;
  if (shape.length === 2 && shape[1] === expertCount && shape[0] !== expertCount) {
    orientation = 'transposed-expert';
    hiddenDim = shape[0];
  } else if (shape.length === 2 && shape[0] === expertCount) {
    orientation = 'row-expert';
    hiddenDim = shape[1];
  }
  if (!orientation || !(hiddenDim > 0)) {
    return unavailableReport(
      layer,
      `Router tensor shape [${shape.join(', ')}] matches neither [E,H], [H,E], nor [E] for expertCount=${expertCount}: geometry unavailable.`,
    );
  }

  // Gather the full [E, H] expert-vector matrix, one expert at a time, through the Phase 0
  // API (handles sparse overlays, layer overrides, raw overlays, and the transposed column
  // gather). decodeTensorBytesToFloat32 is given the explicit elementCount for both the
  // expected count and the cap, so F32/F16/BF16 (and any scalar dtype) decode in full.
  const matrix = new Float32Array(expertCount * hiddenDim);
  for (let e = 0; e < expertCount; e++) {
    const read = await readExpertProjectionBytes(
      layer,
      'router',
      e,
      options?.expertSliceOverlays,
      options?.layerBinaryOverrides,
      options?.rawOverlays,
    );
    if (!read) {
      return unavailableReport(
        layer,
        `Router bytes unreadable for expert ${e} of ${expertCount} (${orientation} [${shape.join(', ')}]): geometry unavailable rather than partial.`,
      );
    }
    const decoded = decodeTensorBytesToFloat32(read.rawBytes, read.tensor.dtype, read.elementCount, read.elementCount);
    const base = e * hiddenDim;
    const n = Math.min(hiddenDim, decoded.length);
    for (let i = 0; i < n; i++) {
      const v = decoded[i];
      matrix[base + i] = Number.isFinite(v) ? v : 0;
    }
    // Any missing tail stays 0 (short reads decode fewer elements; never invent values).
  }

  // Per-expert L2 norms (Float64 accumulators) + normalized copy for pairwise cosine.
  const rowNorms = new Array<number>(expertCount).fill(0);
  const normalized = new Float32Array(expertCount * hiddenDim);
  const deadExperts: number[] = [];
  for (let e = 0; e < expertCount; e++) {
    const base = e * hiddenDim;
    let sumSq = 0;
    for (let i = 0; i < hiddenDim; i++) {
      const v = matrix[base + i];
      sumSq += v * v;
    }
    const norm = Math.sqrt(sumSq);
    rowNorms[e] = norm;
    if (norm < DEAD_NORM_EPSILON) {
      deadExperts.push(e);
      continue;
    }
    for (let i = 0; i < hiddenDim; i++) normalized[base + i] = matrix[base + i] / norm;
  }
  const deadSet = new Set(deadExperts);

  // Pairwise cosine over alive experts on normalized rows. Dead (zero-norm) experts are
  // excluded — their cosine is undefined and must never surface as a cos=1.0 artifact.
  const redundantPairs: { a: number; b: number; cosine: number }[] = [];
  let orphanCosineMax: number | null = null;
  for (let a = 0; a < expertCount; a++) {
    if (deadSet.has(a)) continue;
    const baseA = a * hiddenDim;
    for (let b = a + 1; b < expertCount; b++) {
      if (deadSet.has(b)) continue;
      const baseB = b * hiddenDim;
      let dot = 0;
      for (let i = 0; i < hiddenDim; i++) dot += normalized[baseA + i] * normalized[baseB + i];
      const cosine = Math.max(-1, Math.min(1, dot));
      const absCos = Math.abs(cosine);
      if (absCos > threshold) {
        redundantPairs.push({ a, b, cosine });
      } else if (orphanCosineMax === null || absCos > orphanCosineMax) {
        orphanCosineMax = absCos;
      }
    }
  }
  redundantPairs.sort((x, y) => Math.abs(y.cosine) - Math.abs(x.cosine) || x.a - y.a || x.b - y.b);

  // z-loss proxy: seeded Gaussian probes x ~ N(0, I_H) (mulberry32, seed = layerIndex + 1),
  // logits = W_router · x over the raw (unnormalized) expert vectors,
  // z = mean(logsumexp(logits)²). Synthetic — isotropic probes, not token activations.
  const gauss = makeGaussianGenerator(mulberry32((layer.layerIndex + 1) >>> 0));
  const probe = new Float32Array(hiddenDim);
  const logits = new Float64Array(expertCount);
  let zSum = 0;
  for (let p = 0; p < probeCount; p++) {
    for (let i = 0; i < hiddenDim; i++) probe[i] = gauss();
    let maxLogit = -Infinity;
    for (let e = 0; e < expertCount; e++) {
      const base = e * hiddenDim;
      let dot = 0;
      for (let i = 0; i < hiddenDim; i++) dot += matrix[base + i] * probe[i];
      logits[e] = dot;
      if (dot > maxLogit) maxLogit = dot;
    }
    let expSum = 0;
    for (let e = 0; e < expertCount; e++) expSum += Math.exp(logits[e] - maxLogit);
    const lse = maxLogit + Math.log(expSum);
    zSum += lse * lse;
  }
  const zLossProxy = zSum / probeCount;

  const squareNote =
    shape[0] === shape[1]
      ? ' Square [E,E] shape is orientation-ambiguous; treated as row-expert per the Phase 0 predicate (transposed requires shape[0] !== E).'
      : '';

  return {
    layerIndex: layer.layerIndex,
    expertCount,
    orientation,
    rowNorms,
    redundantPairs,
    deadExperts,
    orphanCosineMax,
    zLossProxy: Number.isFinite(zLossProxy) ? zLossProxy : null,
    evidence: 'approximate',
    evidenceNote:
      `Per-expert norms and cosine similarities computed from router ${tensor.dtype} bytes (${orientation}, shape [${shape.join(', ')}]); ` +
      `zLossProxy is a synthetic-probe estimate — mean(logsumexp(W·x)²) over ${probeCount} seeded Gaussian probes in R^${hiddenDim} ` +
      `(mulberry32 seed=${layer.layerIndex + 1}), not token activations; true z-loss requires activations. ` +
      `Any router bias is not included in this weight-only geometry.${squareNote}`,
  };
}
