import {
  SPECTRAL_ALPHA_MIN_TAIL,
  computePairwiseBestTwinsKernel,
  computeSpectralMetricsFromMatrix,
  computeStableRank,
  computeSymmetricEigenvaluesDesc,
  cosineSimKernel,
  estimateSpectralAlphaLarge,
  type ExpertSpectralMetricsResult,
  type SpectralAlphaLargeEstimate,
  type SpectralHealthZone,
} from './computeKernels';
import { runComputeTask, throwIfAborted } from './computeWorkerPool';
import {
  MoEArchitectureInfo,
  MoEExpertHealthMetric,
  MoEExpertStatus,
  MoEHealthReport,
  MoELayerRecord,
  makeExpertIdKey,
  readExpertProjectionBytes,
} from './moeEngine';
import { decodeTensorBytesToFloat32, getDtypeSpecForName } from './quantCodecs';
import { decodePackedFp4 } from './tensorIO';
import { CompositeByteSegment, EvidenceLabel } from './types';

export {
  SPECTRAL_ALPHA_MIN_TAIL,
  computeSpectralMetricsFromMatrix,
  computeStableRank,
  computeSymmetricEigenvaluesDesc,
  estimateSpectralAlphaLarge,
};
export type { SpectralAlphaLargeEstimate, SpectralHealthZone };

export type RouterHealthRegime = 'healthy_specialized' | 'over_dispersed' | 'collapsed' | 'n-a';

export type ExpertActionRecommendation =
  | 'protect_super_expert'
  | 'protect_specialist'
  | 'keep_nominal'
  | 'safe_prune_mesa'
  | 'repair_or_replace'
  | 'revert_ablated';

export type QuantRiskTier = 'low' | 'moderate' | 'high';

export interface MoELayerRouterHealth {
  layerIndex: number;
  expertCount: number;
  expertsUsed: number;
  normalizedEntropy: number | null; // H(p) / ln(E) in [0, 1], or null without measured routing sidecar
  effectiveExperts: number | null; // exp(H(p)) in [1, E], or null without measured routing sidecar
  giniImbalance: number | null; // Gini coefficient in [0, 1], or null without measured routing sidecar
  topKMassShare: number | null; // Fraction of router probability mass held by Top-K, or null without measured routing sidecar
  regime: RouterHealthRegime;
  mesaPruningWarning: boolean; // True if over-dispersed routing makes naive frequency pruning unsafe
  meanQuality: number | null;
  minQuality: number | null;
  bestCount: number;
  degradingCount: number;
  redundantCount: number;
  diagnosis: string;
  evidence: EvidenceLabel;
  evidenceNote?: string;
}

export interface MoEModelHealthOverview {
  layerSummaries: MoELayerRouterHealth[];
  avgNormalizedEntropy: number | null;
  avgGiniImbalance: number | null;
  collapsedLayerCount: number;
  overDispersedLayerCount: number;
  healthyLayerCount: number;
  worstLayerIndex: number | null;
  bestLayerIndex: number | null;
  globalMesaWarning: boolean;
  overallVerdict: 'nominal' | 'attention_needed' | 'critical';
  summaryText: string;
}

export interface ExpertSpectralScan {
  layerIndex: number;
  expertIndex: number;
  scannedAt: number;
  sampleElementsPerProj: number;
  /** WeightWatcher HT-SR power-law exponent alpha (optimal ~2.0..4.0) */
  weightWatcherAlpha: number;
  /**
   * Stable rank ||W||_F^2 / sigma1^2 of the primary projection sample, via seeded
   * power iteration (computeStableRank); null for a zero matrix. Computed on the
   * same capped decoded sample as the legacy spectral stats.
   */
  stableRank: number | null;
  /**
   * True only when the legacy Hill tail fit used >=50 eigenvalues (WeightWatcher's
   * min_evals gate). Always false on the legacy d<=16 Gram path — see alphaNote
   * on computeSpectralMetricsFromMatrix; use estimateSpectralAlphaLarge for a
   * gated estimate on larger matrices.
   */
  alphaReliable: boolean;
  /** Number of eigenvalues actually used in the legacy Hill tail fit. */
  alphaTailCount: number;
  spectralZone: SpectralHealthZone;
  /** Continuous effective rank ratio exp(H(sigma)) / rankDim in [0, 1] */
  effectiveRankRatio: number;
  /** Marchenko-Pastur dominant spike ratio sigma_1 / sigma_2 */
  spectralSpikeRatio: number;
  /** Subspace condition number proxy sigma_1 / sigma_min */
  conditionNumberProxy: number;
  /** Normalized top singular values (length 12) for mini spectrum chart */
  singularValuesNorm: number[];
  /** Real excess kurtosis across decoded Gate+Up+Down weights (Gaussian = 0) */
  excessKurtosis: number;
  /** Fraction of weights with |w| > 4*sigma */
  outlier4SigmaPct: number;
  /** RMS of Gate, Up, and Down projections */
  gateRms: number;
  upRms: number;
  downRms: number;
  /** Crest factor max(|W|)/RMS of down_proj vs Gate/Up average (Super-Expert detector) */
  downProjCrestFactor: number;
  downProjDominanceRatio: number;
  superWeightScore: number;
  isSuperExpertCandidate: boolean;
  /** NVFP4 / 4-bit quantization clipping risk (0..100) & dynamic range dB */
  dynamicRangeDb: number;
  quantRiskScore: number;
  quantRiskTier: QuantRiskTier;
  quantPrecisionAdvice: string;
  /** Cosine similarity between Gate and Up projections in SwiGLU/SiTU */
  gateUpAlignmentCos: number;
  /** Gate/Up/Down energy harmony in [0, 1] */
  swigluEnergyHarmony: number;
  /** Fraction of SwiGLU hidden channels dead/saturated under latent probes */
  swigluDeadNeuronPct: number;
  /** Real HOPE second-order similarity against sampled sibling experts in the same layer */
  nearestTwinExpert: number;
  nearestTwinCosine: number;
  meanSiblingCosine: number;
  realHopeUniqueness: number; // 1 - max(0, nearestTwinCosine)
  /** Non-finite count detected directly in raw decoded bytes */
  nonFiniteCount: number;
  recommendation: ExpertActionRecommendation;
  headlineDiagnosis: string;
  evidence: EvidenceLabel;
  evidenceNote?: string;
  findings: { severity: 'good' | 'warn' | 'critical'; label: string; detail: string; evidence: EvidenceLabel }[];
}

export interface LayerDeepScanExpertRow {
  expertIndex: number;
  isTopK: boolean;
  weightWatcherAlpha: number;
  spectralZone: SpectralHealthZone;
  effectiveRankRatio: number;
  spectralSpikeRatio: number;
  isSuperExpertCandidate: boolean;
  downProjCrestFactor: number;
  quantRiskScore: number;
  quantRiskTier: QuantRiskTier;
  nearestTwinExpert: number;
  nearestTwinCosine: number;
  recommendation: ExpertActionRecommendation;
}

export interface LayerDeepScanReport {
  layerIndex: number;
  scannedAt: number;
  scannedCount: number;
  totalExperts: number;
  meanAlpha: number;
  meanEffectiveRankRatio: number;
  meanQuantRiskScore: number;
  superExpertIndices: number[];
  rankCollapsedIndices: number[];
  highQuantRiskIndices: number[];
  redundantTwinIndices: number[];
  rows: LayerDeepScanExpertRow[];
  summaryText: string;
}

export interface MoEHealthResearchPaper {
  id: string;
  shortName: string;
  title: string;
  citation: string;
  metricRole: string;
}

export const MOE_HEALTH_RESEARCH_PAPERS: MoEHealthResearchPaper[] = [
  {
    id: 'super_experts',
    shortName: 'Super Experts & Super Weights',
    title: 'Unveiling Super Experts in Mixture-of-Experts Large Language Models',
    citation: 'arXiv:2507.23279 (2025) & The Super Weight (2025)',
    metricRole:
      'Detects rare down_proj crest outliers that anchor attention sinks — pruning even 3 Super Experts or quantizing them naively causes perplexity collapse.',
  },
  {
    id: 'reap',
    shortName: 'REAP',
    title: 'Router-weighted Expert Activation Pruning',
    citation: 'Cerebras Systems, arXiv:2510.13999 (2025)',
    metricRole:
      'Combines router gate saliency with expert output norm ||W||₂ to protect generative specialists without subspace collapse.',
  },
  {
    id: 'hope',
    shortName: 'HOPE',
    title: 'Higher-Order Pruning of Experts',
    citation: 'Amazon Science, arXiv:2609.18916 (2026)',
    metricRole:
      'Measures second-order pairwise functional redundancy & co-activation twins so pruning preserves complementary Top-K partnerships.',
  },
  {
    id: 'mesa',
    shortName: 'Over-Dispersed / MESA',
    title: 'When Load-Balancing Goes Too Far: Expert Pruning in Over-Dispersed MoEs',
    citation: 'arXiv:2609.04453 (2026)',
    metricRole:
      'Detects flat over-dispersed routing (high entropy, low Gini) where router-frequency pruning fails, switching to MESA minimax protection.',
  },
  {
    id: 'latent_moe_qb',
    shortName: 'LatentMoE & Quantile Balancing',
    title: 'Stable LatentMoE, Quantile Balancing & Lossless MXFP4/NVFP4 Micro-Scaling',
    citation: 'Moonshot AI Kimi K3 Technical Report (2026)',
    metricRole:
      'Evaluates auxiliary-loss-free routing balance at 896-expert sparsity and flags NVFP4 E2M1 micro-block clipping sensitivity on heavy-tailed projections.',
  },
  {
    id: 'htsr',
    shortName: 'WeightWatcher α & Effective Rank',
    title: 'Heavy-Tailed Self-Regularization (HT-SR) & Spectral Rank Collapse',
    citation: 'Martin & Mahoney, JMLR (2021); MoE-SVD Spectral Diagnostics (2025–2026)',
    metricRole:
      'Data-free empirical spectral density (ESD) power-law exponent α (healthy 2.0–4.0), spike ratio σ₁/σ₂, and effective rank detect collapsed or under-trained experts.',
  },
  {
    id: 'repetition_curse',
    shortName: 'Router Stress & Collapse',
    title: 'RepetitionCurse: Router Imbalance & Entropy Collapse in MoE LLMs',
    citation: 'arXiv:2512.23995 (2025)',
    metricRole:
      'Tracks layer-wise Gini load imbalance and Top-K concentration spikes that starve dormant experts and bottleneck Expert Parallelism.',
  },
];

/**
 * Convert raw router scores (which may already be in [0, 1] or logits) into a calibrated
 * probability distribution for Shannon entropy & Gini load-imbalance diagnostics.
 */
export function normalizeRouterDistribution(scores: Float32Array | number[]): Float64Array {
  const n = scores.length;
  const probs = new Float64Array(n);
  if (n === 0) return probs;

  let minV = Infinity;
  let maxV = -Infinity;
  let sumPos = 0;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(scores[i]) ? scores[i] : 0;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
    if (v > 0) sumPos += v;
  }

  // If all values are non-negative and have non-zero sum, use direct mass normalization
  // (amplified slightly if values are raw normalized scores in [0,1] with real variance)
  if (minV >= 0 && sumPos > 1e-12) {
    for (let i = 0; i < n; i++) {
      probs[i] = Math.max(0, scores[i]) / sumPos;
    }
    return probs;
  }

  // Softmax fallback for signed router logits
  let sumExp = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(Math.max(-30, Math.min(30, (scores[i] ?? 0) - maxV)));
    probs[i] = e;
    sumExp += e;
  }
  const inv = sumExp > 1e-12 ? 1 / sumExp : 1 / n;
  for (let i = 0; i < n; i++) probs[i] *= inv;
  return probs;
}

/**
 * Compute exact Gini coefficient on a non-negative probability/load vector in [0, 1].
 */
export function computeGiniCoefficient(values: Float64Array | Float32Array | number[]): number {
  const n = values.length;
  if (n <= 1) return 0;
  const sorted = Float64Array.from(values, (v) => (Number.isFinite(v) && v > 0 ? v : 0));
  sorted.sort();
  let sum = 0;
  let weightedSum = 0;
  for (let i = 0; i < n; i++) {
    sum += sorted[i];
    weightedSum += (2 * (i + 1) - n - 1) * sorted[i];
  }
  if (sum <= 1e-12) return 0;
  return Math.max(0, Math.min(1, weightedSum / (n * sum)));
}

/**
 * Compute layer-level router entropy, Gini load imbalance, MESA over-dispersion risk,
 * and aggregate expert health counts for a single MoE layer.
 */
export function computeLayerRouterHealth(
  layer: MoELayerRecord,
  healthReport: MoEHealthReport,
): MoELayerRouterHealth {
  const E = Math.max(1, layer.expertCount);
  let qSum = 0;
  let minQ = 100;
  let measuredCount = 0;
  let bestCount = 0;
  let degradingCount = 0;
  let redundantCount = 0;
  for (let e = 0; e < E; e++) {
    const m = healthReport.expertMap.get(makeExpertIdKey(layer.layerIndex, e));
    if (!m || m.qualityScore === null || m.grade === 'n-a') continue;
    measuredCount++;
    qSum += m.qualityScore;
    if (m.qualityScore < minQ) minQ = m.qualityScore;
    if (m.grade === 'best') bestCount++;
    else if (m.grade === 'degrading') degradingCount++;
    else if (m.grade === 'redundant') redundantCount++;
  }
  const meanQuality = measuredCount > 0 ? Math.round(qSum / measuredCount) : null;
  const minQuality = measuredCount > 0 ? minQ : null;

  const hasNonZeroPriors = layer.routerScores.some((s) => s > 0);
  if (!layer.isMeasured && !layer.isSyntheticDemo && !hasNonZeroPriors) {
    return {
      layerIndex: layer.layerIndex,
      expertCount: E,
      expertsUsed: layer.expertsUsed,
      normalizedEntropy: null,
      effectiveExperts: null,
      giniImbalance: null,
      topKMassShare: null,
      regime: 'n-a',
      mesaPruningWarning: false,
      meanQuality: null,
      minQuality: null,
      bestCount: 0,
      degradingCount: 0,
      redundantCount: 0,
      diagnosis: 'Router metrics not yet streamed for this layer — run Deep Spectral Audit to inspect raw weights.',
      evidence: 'calibration-required',
      evidenceNote:
        'No measured routing sidecar or router priors streamed yet — representative routing counts are required to calibrate entropy/Gini/N_eff.',
    };
  }

  const hasMeasuredRoutingSidecar = Boolean(
    layer.hasMeasuredRoutingSidecar || layer.realMetricKind === 'measured_routing_sidecar',
  );

  // Never compute Entropy / Gini / N_eff on static weight or bias priors (such as sigmoid(b - mean));
  // only compute routing distribution metrics when a measured token-routing sidecar is present.
  if (!hasMeasuredRoutingSidecar) {
    const priorKindLabel =
      layer.realMetricKind === 'hf_router_bias'
        ? '1D router bias prior'
        : layer.realMetricKind === 'hf_router_weight_l2'
          ? '2D router weight L2 norm prior'
          : 'synthetic demo prior';
    return {
      layerIndex: layer.layerIndex,
      expertCount: E,
      expertsUsed: layer.expertsUsed,
      normalizedEntropy: null,
      effectiveExperts: null,
      giniImbalance: null,
      topKMassShare: null,
      regime: 'n-a',
      mesaPruningWarning: false,
      meanQuality,
      minQuality,
      bestCount,
      degradingCount,
      redundantCount,
      diagnosis: `Static ${priorKindLabel} only (no measured token-routing sidecar) — Entropy H, Gini, and N_eff are n-a without runtime routing counts.`,
      evidence: 'approximate',
      evidenceNote: `Static ${priorKindLabel} is only an approximation — entropy/Gini/N_eff are n-a until representative token-routing counts are measured.`,
    };
  }

  const probs = normalizeRouterDistribution(layer.routerScores);
  let entropy = 0;
  for (let i = 0; i < E; i++) {
    const p = probs[i];
    if (p > 1e-12) entropy -= p * Math.log(p);
  }
  const maxEntropy = E > 1 ? Math.log(E) : 1;
  const normalizedEntropy = Math.max(0, Math.min(1, entropy / maxEntropy));
  const effectiveExperts = Math.exp(entropy);
  const giniImbalance = computeGiniCoefficient(probs);

  let topKMassShare = 0;
  for (const idx of layer.topKIndices) {
    if (idx >= 0 && idx < probs.length) topKMassShare += probs[idx];
  }

  let regime: RouterHealthRegime = 'healthy_specialized';
  let mesaPruningWarning = false;
  let diagnosis = `[Measured Routing Sidecar] Balanced expert routing dispersion (H=${normalizedEntropy.toFixed(3)}, Gini=${giniImbalance.toFixed(3)}).`;

  if (normalizedEntropy < 0.72 || giniImbalance > 0.45) {
    regime = 'collapsed';
    diagnosis = `[Measured Routing Sidecar] Routing concentration (H=${normalizedEntropy.toFixed(2)}, Gini=${giniImbalance.toFixed(2)}): Top-${layer.expertsUsed} holds ${(topKMassShare * 100).toFixed(1)}% of routed token mass.`;
  } else if (normalizedEntropy > 0.985 && giniImbalance < 0.085) {
    regime = 'over_dispersed';
    mesaPruningWarning = true;
    diagnosis = `[Measured Routing Sidecar] Near-uniform routing dispersion (H=${normalizedEntropy.toFixed(3)}, Gini=${giniImbalance.toFixed(3)}) — rely on MESA minimax + WeightWatcher spectral audit.`;
  }

  return {
    layerIndex: layer.layerIndex,
    expertCount: E,
    expertsUsed: layer.expertsUsed,
    normalizedEntropy,
    effectiveExperts,
    giniImbalance,
    topKMassShare,
    regime,
    mesaPruningWarning,
    meanQuality,
    minQuality,
    bestCount,
    degradingCount,
    redundantCount,
    diagnosis,
    evidence: 'exact',
    evidenceNote: 'Computed from a measured token-routing sidecar (runtime routing counts in routerScores/topKIndices).',
  };
}

/**
 * Aggregate layer-by-layer router & health diagnostics across the entire MoE model.
 */
export function buildModelHealthOverview(
  arch: MoEArchitectureInfo,
  healthReport: MoEHealthReport,
): MoEModelHealthOverview {
  const layerSummaries = arch.layers.map((layer) => computeLayerRouterHealth(layer, healthReport));

  if (layerSummaries.length === 0) {
    return {
      layerSummaries: [],
      avgNormalizedEntropy: null,
      avgGiniImbalance: null,
      collapsedLayerCount: 0,
      overDispersedLayerCount: 0,
      healthyLayerCount: 0,
      worstLayerIndex: null,
      bestLayerIndex: null,
      globalMesaWarning: false,
      overallVerdict: 'nominal',
      summaryText: 'No MoE layers detected.',
    };
  }

  let entropySum = 0;
  let giniSum = 0;
  let sidecarLayerCount = 0;
  let collapsedLayerCount = 0;
  let overDispersedLayerCount = 0;
  let healthyLayerCount = 0;
  let worstLayer: MoELayerRouterHealth | null = null;
  let bestLayer: MoELayerRouterHealth | null = null;

  for (const s of layerSummaries) {
    if (s.normalizedEntropy !== null && s.giniImbalance !== null) {
      entropySum += s.normalizedEntropy;
      giniSum += s.giniImbalance;
      sidecarLayerCount++;
    }
    if (s.regime === 'collapsed') collapsedLayerCount++;
    else if (s.regime === 'over_dispersed') overDispersedLayerCount++;
    else if (s.regime === 'healthy_specialized') healthyLayerCount++;

    if (s.meanQuality !== null) {
      if (
        worstLayer === null ||
        worstLayer.meanQuality === null ||
        s.meanQuality < worstLayer.meanQuality ||
        (s.meanQuality === worstLayer.meanQuality && s.degradingCount > worstLayer.degradingCount)
      ) {
        worstLayer = s;
      }
      if (bestLayer === null || bestLayer.meanQuality === null || s.meanQuality > bestLayer.meanQuality) {
        bestLayer = s;
      }
    }
  }

  const avgNormalizedEntropy = sidecarLayerCount > 0 ? entropySum / sidecarLayerCount : null;
  const avgGiniImbalance = sidecarLayerCount > 0 ? giniSum / sidecarLayerCount : null;
  const globalMesaWarning =
    sidecarLayerCount > 0 && overDispersedLayerCount > sidecarLayerCount * 0.35;
  const measuredExpertsCount = Math.max(0, healthReport.totalExperts - (healthReport.unmeasuredCount ?? 0));
  const degradingPct =
    measuredExpertsCount > 0 ? (healthReport.degradingCount / measuredExpertsCount) * 100 : 0;
  const isSim = arch.metricsSource === 'synthetic_demo';
  const sourceBanner = isSim
    ? '[Synthetic Demo Fixture — Procedural priors, not measured from a trained checkpoint] '
    : sidecarLayerCount > 0
      ? '[Measured Routing Sidecar] '
      : '[Static Router Gate-Norm/Bias Priors · Token-Free] ';

  let overallVerdict: 'nominal' | 'attention_needed' | 'critical' = 'nominal';
  if (
    (sidecarLayerCount > 0 && collapsedLayerCount > sidecarLayerCount * 0.25) ||
    degradingPct > 10
  ) {
    overallVerdict = 'critical';
  } else if (collapsedLayerCount > 0 || globalMesaWarning || degradingPct > 3.5) {
    overallVerdict = 'attention_needed';
  }

  const measuredLayersCount = layerSummaries.filter((s) => s.meanQuality !== null).length;
  const summaryText =
    measuredLayersCount === 0
      ? 'No measured router priors streamed yet — run Deep Spectral Audit to measure expert weights directly.'
      : avgNormalizedEntropy === null || avgGiniImbalance === null
        ? `${sourceBanner}Profiled ${measuredLayersCount}/${layerSummaries.length} layers (${healthReport.degradingCount} flagged experts, ${degradingPct.toFixed(1)}%). Entropy H / Gini / N_eff are n-a on static priors without a measured routing sidecar.${worstLayer ? ` Lowest prior score in blk.${worstLayer.layerIndex}.` : ''}`
        : overallVerdict === 'critical'
          ? `${sourceBanner}${collapsedLayerCount} collapsed routing blocks and ${healthReport.degradingCount} flagged experts (${degradingPct.toFixed(1)}%).`
          : globalMesaWarning
            ? `${sourceBanner}${overDispersedLayerCount}/${sidecarLayerCount} layers show over-dispersed routing (avg H=${avgNormalizedEntropy.toFixed(3)}) — rely on WeightWatcher α spectral checks.`
            : `${sourceBanner}Balanced routing dispersion across ${healthyLayerCount}/${sidecarLayerCount} blocks (avg H=${avgNormalizedEntropy.toFixed(3)}, Gini=${avgGiniImbalance.toFixed(3)}).${worstLayer ? ` Lowest score in blk.${worstLayer.layerIndex}.` : ''}`;

  return {
    layerSummaries,
    avgNormalizedEntropy,
    avgGiniImbalance,
    collapsedLayerCount,
    overDispersedLayerCount,
    healthyLayerCount,
    worstLayerIndex: worstLayer ? worstLayer.layerIndex : null,
    bestLayerIndex: bestLayer ? bestLayer.layerIndex : null,
    globalMesaWarning,
    overallVerdict,
    summaryText,
  };
}

/**
 * Worker-offloaded async variant of `estimateSpectralAlphaLarge` with optional `AbortSignal`.
 * Preserves caller-owned `weights.buffer` (never transfers/detaches) and falls back
 * in-process when `Worker` is unavailable (e.g. Node.js tests).
 */
export async function estimateSpectralAlphaLargeAsync(
  weights: Float32Array,
  rows: number,
  cols: number,
  options?: { maxEvals?: number; seed?: number; signal?: AbortSignal },
): Promise<SpectralAlphaLargeEstimate> {
  throwIfAborted(options?.signal);
  return runComputeTask<SpectralAlphaLargeEstimate>(
    {
      type: 'spectralAlphaLarge',
      weights,
      rows,
      cols,
      maxEvals: options?.maxEvals,
      seed: options?.seed,
    },
    () => estimateSpectralAlphaLarge(weights, rows, cols, options),
    { signal: options?.signal },
  );
}

/**
 * Unpacks Hugging Face SafeTensors packed NVFP4 / MXFP4 U8 bytes (2 signed E2M1 nibbles per byte).
 * When real ModelOpt F8_E4M3 sidecar scale bytes are supplied, multiplies each 16-element micro-block
 * by the exact FP8 scale * scale2; otherwise returns unscaled E2M1 nibbles (zero hardcoded magic multipliers).
 */
export function decodePackedFp4E2M1Bytes(
  rawBytes: Uint8Array,
  maxElements = 8192,
  sidecarScaleBytes?: Uint8Array,
  scale2 = 1.0,
): Float32Array {
  const count = Math.min(maxElements, rawBytes.byteLength * 2);
  if (count <= 0) return new Float32Array(0);
  const byteSlice = rawBytes.subarray(0, Math.ceil(count / 2));
  const decoded =
    sidecarScaleBytes && sidecarScaleBytes.byteLength > 0
      ? decodePackedFp4(byteSlice, sidecarScaleBytes, scale2, 16, 'F8_E4M3')
      : decodePackedFp4(byteSlice, null, 1.0, 16);
  return decoded.length > count ? decoded.subarray(0, count) : decoded;
}

function decodeHealthFloats(
  rawBytes: Uint8Array,
  dtype: string,
  sampleElems: number,
  sidecarScaleBytes?: Uint8Array,
  scale2 = 1.0,
): Float32Array {
  if (dtype.toUpperCase() === 'U8') {
    return decodePackedFp4E2M1Bytes(rawBytes, sampleElems, sidecarScaleBytes, scale2);
  }
  return decodeTensorBytesToFloat32(rawBytes, dtype, sampleElems);
}

/**
 * Row-strided projection sampler (US-008): samples complete aligned row prefixes
 * at true `fullCols` row stride so spectral Gram matrices and SwiGLU probes never
 * fold a single contiguous row into fake multiple rows.
 */
function decodeProjectionSample(
  rawBytes: Uint8Array,
  dtype: string,
  sliceShape: number[],
  maxElements = 8192,
  sidecarScaleBytes?: Uint8Array,
): { floats: Float32Array; rows: number; cols: number } {
  const upper = dtype.toUpperCase();
  const fullRows = Math.max(1, sliceShape[0] ?? 1);
  const fullCols = Math.max(1, sliceShape[1] ?? 1);
  const effectiveCols = upper === 'U8' ? fullCols * 2 : fullCols;

  const spec = getDtypeSpecForName(upper);
  const blockElems = upper === 'U8' ? 2 : Math.max(1, spec.blockElements);
  const blockBytes = upper === 'U8' ? 1 : Math.max(1, spec.bytesPerBlock);

  const sampleRows = Math.max(1, Math.min(fullRows, 32));
  const sampleCols = Math.max(1, Math.min(effectiveCols, Math.floor(maxElements / sampleRows)));
  const rowStride = fullRows > sampleRows ? Math.floor(fullRows / sampleRows) : 1;

  // Check if rawBytes contains enough bytes for true row-strided access across fullRows
  const totalElements = fullRows * effectiveCols;
  const fullExpectedBytes = Math.ceil(totalElements / blockElems) * blockBytes;
  if (rawBytes.byteLength >= fullExpectedBytes && fullRows > 1 && effectiveCols >= 1) {
    const out = new Float32Array(sampleRows * sampleCols);
    for (let sr = 0; sr < sampleRows; sr++) {
      const r = Math.min(fullRows - 1, sr * rowStride);
      const elemStart = r * effectiveCols;
      const firstBlock = Math.floor(elemStart / blockElems);
      const lastBlock = Math.ceil((elemStart + sampleCols) / blockElems);
      const byteStart = firstBlock * blockBytes;
      const byteEnd = Math.min(rawBytes.byteLength, lastBlock * blockBytes);
      const decodeElems = (lastBlock - firstBlock) * blockElems;
      const slice = rawBytes.subarray(byteStart, byteEnd);
      const rowScaleSlice =
        upper === 'U8' && sidecarScaleBytes && sidecarScaleBytes.byteLength > 0
          ? sidecarScaleBytes.subarray(
              Math.min(sidecarScaleBytes.byteLength, Math.floor(byteStart / 8)),
              Math.min(sidecarScaleBytes.byteLength, Math.ceil(byteEnd / 8)),
            )
          : undefined;
      const dec = decodeHealthFloats(slice, upper, decodeElems, rowScaleSlice);
      const localOff = elemStart - firstBlock * blockElems;
      const copyLen = Math.min(sampleCols, Math.max(0, dec.length - localOff));
      if (copyLen > 0) {
        out.set(dec.subarray(localOff, localOff + copyLen), sr * sampleCols);
      }
    }
    return { floats: out, rows: sampleRows, cols: sampleCols };
  }

  // Fallback for partial/sampled byte slices: decode only complete rows actually present
  const maxPresentElems = Math.floor(rawBytes.byteLength / blockBytes) * blockElems;
  const usableRows = Math.max(1, Math.min(fullRows, Math.floor(maxPresentElems / Math.max(1, effectiveCols))));
  if (usableRows >= 2 && effectiveCols >= 1) {
    const pickedRows = Math.min(usableRows, sampleRows);
    const pickedCols = Math.max(1, Math.min(effectiveCols, Math.floor(maxElements / pickedRows)));
    const localRowStride = usableRows > pickedRows ? Math.floor(usableRows / pickedRows) : 1;
    const out = new Float32Array(pickedRows * pickedCols);
    for (let sr = 0; sr < pickedRows; sr++) {
      const r = Math.min(usableRows - 1, sr * localRowStride);
      const elemStart = r * effectiveCols;
      const firstBlock = Math.floor(elemStart / blockElems);
      const lastBlock = Math.ceil((elemStart + pickedCols) / blockElems);
      const byteStart = firstBlock * blockBytes;
      const byteEnd = Math.min(rawBytes.byteLength, lastBlock * blockBytes);
      const decodeElems = (lastBlock - firstBlock) * blockElems;
      const slice = rawBytes.subarray(byteStart, byteEnd);
      const rowScaleSlice =
        upper === 'U8' && sidecarScaleBytes && sidecarScaleBytes.byteLength > 0
          ? sidecarScaleBytes.subarray(
              Math.min(sidecarScaleBytes.byteLength, Math.floor(byteStart / 8)),
              Math.min(sidecarScaleBytes.byteLength, Math.ceil(byteEnd / 8)),
            )
          : undefined;
      const dec = decodeHealthFloats(slice, upper, decodeElems, rowScaleSlice);
      const localOff = elemStart - firstBlock * blockElems;
      const copyLen = Math.min(pickedCols, Math.max(0, dec.length - localOff));
      if (copyLen > 0) {
        out.set(dec.subarray(localOff, localOff + copyLen), sr * pickedCols);
      }
    }
    return { floats: out, rows: pickedRows, cols: pickedCols };
  }

  const sampleElems = Math.min(maxElements, usableRows * effectiveCols, maxPresentElems);
  const floats = decodeHealthFloats(rawBytes, upper, sampleElems, sidecarScaleBytes);
  const cols = Math.min(effectiveCols, floats.length);
  const rows = Math.max(1, Math.floor(floats.length / Math.max(1, cols)));
  return { floats: floats.subarray(0, rows * cols), rows, cols };
}

export interface ProjectionDistStats {
  rms: number;
  std: number;
  maxAbs: number;
  medianAbs: number;
  crestFactor: number;
  excessKurtosis: number;
  outlier4SigmaPct: number;
  outlier6SigmaPct: number;
  nonFiniteCount: number;
}

const EMPTY_DIST_STATS: ProjectionDistStats = {
  rms: 0,
  std: 0,
  maxAbs: 0,
  medianAbs: 0,
  crestFactor: 0,
  excessKurtosis: 0,
  outlier4SigmaPct: 0,
  outlier6SigmaPct: 0,
  nonFiniteCount: 0,
};

function computeDistStats(arr: Float32Array): ProjectionDistStats {
  let n = 0;
  let nonFiniteCount = 0;
  let sum = 0;
  let sumSq = 0;
  let maxAbs = 0;
  const absSample: number[] = [];
  const sampleStep = Math.max(1, Math.floor(arr.length / 512));

  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) {
      nonFiniteCount++;
      continue;
    }
    n++;
    sum += v;
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > maxAbs) maxAbs = a;
    if (i % sampleStep === 0 && a > 0) absSample.push(a);
  }
  if (n === 0) {
    return { ...EMPTY_DIST_STATS, nonFiniteCount };
  }
  const mean = sum / n;
  const rms = Math.sqrt(sumSq / n);
  let m2 = 0;
  let m4 = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) continue;
    const d = v - mean;
    const d2 = d * d;
    m2 += d2;
    m4 += d2 * d2;
  }
  const variance = m2 / n;
  const std = Math.sqrt(variance);
  const excessKurtosis = variance > 1e-14 ? m4 / n / (variance * variance) - 3 : 0;

  let outliers4 = 0;
  let outliers6 = 0;
  if (std > 1e-9) {
    const thr4 = 4 * std;
    const thr6 = 6 * std;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) continue;
      const dist = Math.abs(v - mean);
      if (dist > thr4) {
        outliers4++;
        if (dist > thr6) outliers6++;
      }
    }
  }

  let medianAbs = rms * 0.6745;
  if (absSample.length > 0) {
    absSample.sort((a, b) => a - b);
    medianAbs = absSample[Math.floor(absSample.length / 2)];
  }
  const crestFactor = rms > 1e-10 ? maxAbs / rms : 0;

  return {
    rms,
    std,
    maxAbs,
    medianAbs,
    crestFactor,
    excessKurtosis: Math.max(-3, Math.min(80, excessKurtosis)),
    outlier4SigmaPct: (outliers4 / n) * 100,
    outlier6SigmaPct: (outliers6 / n) * 100,
    nonFiniteCount,
  };
}

/**
 * Pure detector for Super-Experts (down_proj outlier anchors for attention sinks)
 * and NVFP4 / 4-bit micro-block quantization clipping risk.
 */
export function analyzeSuperWeightAndQuantRisk(params: {
  gateStats: ProjectionDistStats;
  upStats: ProjectionDistStats;
  downStats: ProjectionDistStats;
  excessKurtosis: number;
  outlier4SigmaPct: number;
}): {
  downProjCrestFactor: number;
  downProjDominanceRatio: number;
  superWeightScore: number;
  isSuperExpertCandidate: boolean;
  dynamicRangeDb: number;
  quantRiskScore: number;
  quantRiskTier: QuantRiskTier;
  quantPrecisionAdvice: string;
} {
  const { gateStats, upStats, downStats, excessKurtosis, outlier4SigmaPct } = params;
  const downCrest = downStats.crestFactor;
  const refCrests = [gateStats.crestFactor, upStats.crestFactor].filter((c) => c > 0);
  const avgGateUpCrest =
    refCrests.length > 0 ? refCrests.reduce((a, b) => a + b, 0) / refCrests.length : downCrest;
  const downProjDominanceRatio =
    avgGateUpCrest > 1e-6 ? downCrest / avgGateUpCrest : downCrest > 0 ? 1 : 0;

  // Super-Expert signal: extreme down_proj crest factor relative to Gate/Up + >6σ spike mass
  const crestTerm = Math.max(0, Math.min(1, (downCrest - 3.6) / 4.2));
  const domTerm = Math.max(0, Math.min(1, (downProjDominanceRatio - 1.05) / 0.65));
  const tail6Term = Math.max(0, Math.min(1, downStats.outlier6SigmaPct / 0.25));
  const superWeightScore = Math.max(
    0,
    Math.min(1, 0.45 * crestTerm + 0.3 * domTerm + 0.25 * tail6Term),
  );
  const isSuperExpertCandidate =
    (downCrest >= 5.2 && (downProjDominanceRatio >= 1.22 || downStats.outlier6SigmaPct >= 0.08)) ||
    downCrest >= 7.5;

  // Dynamic range dB across active projections: 20 * log10(maxAbs / medianAbs)
  const active = [gateStats, upStats, downStats].filter((s) => s.maxAbs > 1e-9);
  let dynamicRangeDb = 0;
  if (active.length > 0) {
    let drSum = 0;
    for (const s of active) {
      const ratio = s.maxAbs / Math.max(1e-6, s.medianAbs);
      drSum += 20 * Math.log10(Math.max(1, ratio));
    }
    dynamicRangeDb = drSum / active.length;
  }

  // NVFP4 E2M1 quantization clipping sensitivity score [0..100]
  const kurtRisk = Math.max(0, Math.min(1, (excessKurtosis - 1.5) / 10));
  const tailRisk = Math.max(0, Math.min(1, outlier4SigmaPct / 1.8));
  const rangeRisk = Math.max(0, Math.min(1, (dynamicRangeDb - 14) / 22));
  const crestRisk = Math.max(0, Math.min(1, (Math.max(downCrest, avgGateUpCrest) - 3.2) / 5.0));
  const quantRiskScore = Math.round(
    Math.max(0, Math.min(100, (0.3 * kurtRisk + 0.25 * tailRisk + 0.2 * rangeRisk + 0.25 * crestRisk) * 100)),
  );
  const quantRiskTier: QuantRiskTier =
    quantRiskScore >= 68 || isSuperExpertCandidate
      ? 'high'
      : quantRiskScore >= 38
        ? 'moderate'
        : 'low';
  const quantPrecisionAdvice =
    isSuperExpertCandidate
      ? 'Protect down_proj in FP8/BF16 — Super-Expert outlier spikes clip catastrophically in 4-bit.'
      : quantRiskTier === 'high'
        ? 'High outlier pressure — prefer FP8 or fine-grained NVFP4 (block-16) scaling.'
        : quantRiskTier === 'moderate'
          ? 'Moderate tails — NVFP4 dual-scale micro-blocks safe; avoid coarse INT4.'
          : 'Well-behaved weight range — safe for NVFP4 E2M1 4-bit quantization.';

  return {
    downProjCrestFactor: downCrest,
    downProjDominanceRatio,
    superWeightScore,
    isSuperExpertCandidate,
    dynamicRangeDb,
    quantRiskScore,
    quantRiskTier,
    quantPrecisionAdvice,
  };
}

function cosineSim(a: Float32Array, b: Float32Array): number {
  return cosineSimKernel(a, b);
}

/**
 * Perform a real, data-free deep spectral & SwiGLU health audit on the actual decoded
 * binary weight slices (Gate, Up, Down) of a specific MoE expert + sibling comparison.
 */
export async function inspectExpertDeepHealth(params: {
  arch: MoEArchitectureInfo;
  layerIndex: number;
  expertIndex: number;
  status?: MoEExpertStatus;
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
  skipSiblingReads?: boolean;
  signal?: AbortSignal;
}): Promise<ExpertSpectralScan | null> {
  const {
    arch,
    layerIndex,
    expertIndex,
    status,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
    skipSiblingReads = false,
    signal,
  } = params;

  throwIfAborted(signal);
  const layer = arch.layers.find((l) => l.layerIndex === layerIndex);
  if (!layer) return null;

  const sampleReadCapBytes = 131072; // 128 KB streamed prefix covers 32+ full rows + exact F8_E4M3 block-16 scales

  // Pre-build HOPE sibling candidates (2 Top-K + 1 strided distant) so they stream in parallel with Gate/Up/Down
  const siblingCandidates = new Set<number>();
  if (!skipSiblingReads) {
    for (const tk of layer.topKIndices) {
      if (tk !== expertIndex) siblingCandidates.add(tk);
      if (siblingCandidates.size >= 2) break;
    }
    const stride = Math.max(1, Math.floor(layer.expertCount / 3));
    for (let s = 0; s < layer.expertCount && siblingCandidates.size < 3; s += stride) {
      if (s !== expertIndex) siblingCandidates.add(s);
    }
  }
  const hasGateProj = Boolean(layer.gateTensor || (layer.perExpertGateTensors && layer.perExpertGateTensors.size > 0));
  const hasUpProj = Boolean(layer.upTensor || (layer.perExpertUpTensors && layer.perExpertUpTensors.size > 0));
  const preSiblingProj: 'gate' | 'up' | 'down' = hasGateProj ? 'gate' : hasUpProj ? 'up' : 'down';

  const [[gateSlice, upSlice, downSlice], siblingRawReads] = await Promise.all([
    Promise.all([
      readExpertProjectionBytes(layer, 'gate', expertIndex, expertSliceOverlays, layerBinaryOverrides, rawOverlays, sampleReadCapBytes),
      readExpertProjectionBytes(layer, 'up', expertIndex, expertSliceOverlays, layerBinaryOverrides, rawOverlays, sampleReadCapBytes),
      readExpertProjectionBytes(layer, 'down', expertIndex, expertSliceOverlays, layerBinaryOverrides, rawOverlays, sampleReadCapBytes),
    ]),
    Promise.all(
      Array.from(siblingCandidates).map(async (sibIdx) => {
        const sib = await readExpertProjectionBytes(
          layer,
          preSiblingProj,
          sibIdx,
          expertSliceOverlays,
          layerBinaryOverrides,
          rawOverlays,
          sampleReadCapBytes,
        );
        return sib ? { sibIdx, sib } : null;
      }),
    ),
  ]);

  const primary = gateSlice ?? upSlice ?? downSlice;
  if (!primary) return null;

  const sampleCap = 8192;
  // Decode primary to the same capped prefix sibling reads use: the sampler picks
  // coordinates from the bytes present (full bytes = full-matrix strided rows,
  // capped prefix = rows within the prefix), so a full-length overlay/rawBytes
  // primary vs capped siblings would compare mismatched coordinates.
  const prefixBytes = (b: Uint8Array) => b.subarray(0, sampleReadCapBytes);
  let gateDec = gateSlice
    ? decodeProjectionSample(prefixBytes(gateSlice.rawBytes), gateSlice.tensor.dtype, gateSlice.sliceShape, sampleCap, gateSlice.scaleBytes)
    : null;
  let upDec = upSlice
    ? decodeProjectionSample(prefixBytes(upSlice.rawBytes), upSlice.tensor.dtype, upSlice.sliceShape, sampleCap, upSlice.scaleBytes)
    : null;
  const downDec = downSlice
    ? decodeProjectionSample(prefixBytes(downSlice.rawBytes), downSlice.tensor.dtype, downSlice.sliceShape, sampleCap, downSlice.scaleBytes)
    : null;

  // Fused Gate+Up SwiGLU projection support (e.g. ERGO feed_forward.up_proj [E, 4096, 4096] with no separate gate_proj)
  if (!gateDec && upDec && upDec.rows >= 4) {
    const halfRows = Math.floor(upDec.rows / 2);
    const halfElems = halfRows * upDec.cols;
    gateDec = {
      floats: upDec.floats.subarray(0, halfElems),
      rows: halfRows,
      cols: upDec.cols,
    };
    upDec = {
      floats: upDec.floats.subarray(halfElems, halfElems * 2),
      rows: halfRows,
      cols: upDec.cols,
    };
  }

  const gateStats = gateDec ? computeDistStats(gateDec.floats) : { ...EMPTY_DIST_STATS };
  const upStats = upDec ? computeDistStats(upDec.floats) : { ...EMPTY_DIST_STATS };
  const downStats = downDec ? computeDistStats(downDec.floats) : { ...EMPTY_DIST_STATS };

  const primaryDec = gateDec ?? upDec ?? downDec!;
  throwIfAborted(signal);
  const { spectral, stableRankEst } = await runComputeTask<{
    spectral: ExpertSpectralMetricsResult;
    stableRankEst: { stableRank: number | null; sigma1: number; frobenius: number };
  }>(
    {
      type: 'expertSpectral',
      weights: primaryDec.floats,
      rows: primaryDec.rows,
      cols: primaryDec.cols,
    },
    () => ({
      spectral: computeSpectralMetricsFromMatrix(primaryDec.floats, primaryDec.rows, primaryDec.cols),
      stableRankEst: computeStableRank(primaryDec.floats, primaryDec.rows, primaryDec.cols),
    }),
    { signal },
  );
  throwIfAborted(signal);

  const nonFiniteCount = gateStats.nonFiniteCount + upStats.nonFiniteCount + downStats.nonFiniteCount;
  const activeProjs = [gateStats, upStats, downStats].filter((s) => s.rms > 0 || s.nonFiniteCount > 0);
  const excessKurtosis =
    activeProjs.length > 0
      ? activeProjs.reduce((acc, s) => acc + s.excessKurtosis, 0) / activeProjs.length
      : 0;
  const outlier4SigmaPct =
    activeProjs.length > 0
      ? activeProjs.reduce((acc, s) => acc + s.outlier4SigmaPct, 0) / activeProjs.length
      : 0;

  const superQuant = analyzeSuperWeightAndQuantRisk({
    gateStats,
    upStats,
    downStats,
    excessKurtosis,
    outlier4SigmaPct,
  });

  // Gate <-> Up projection cosine alignment (healthy SwiGLU/SiTU keeps gating independent, |cos| < 0.65)
  const gateUpAlignmentCos = gateDec && upDec ? cosineSim(gateDec.floats, upDec.floats) : 0;

  // SwiGLU Energy Harmony across Gate, Up, Down RMS
  const rmsVals = [gateStats.rms, upStats.rms, downStats.rms].filter((r) => r > 1e-10);
  let swigluEnergyHarmony = 0;
  if (rmsVals.length >= 2) {
    const minR = Math.min(...rmsVals);
    const maxR = Math.max(...rmsVals);
    swigluEnergyHarmony = Math.max(0, Math.min(1, minR / Math.max(1e-9, maxR)));
  } else if (rmsVals.length === 1) {
    swigluEnergyHarmony = 0.5;
  }

  // Real SwiGLU Dead-Neuron Probe across 32 hidden channels × 8 deterministic orthogonal input probes
  let swigluDeadNeuronPct = 0;
  if (gateDec && upDec) {
    const chCount = Math.min(32, gateDec.rows, upDec.rows);
    const inDim = Math.min(64, gateDec.cols, upDec.cols);
    const peakPerChannel = new Float32Array(chCount);
    let maxGlobal = 0;
    const gateProbeNorm =
      gateStats.rms > 1.0 ? 1 / (gateStats.rms * Math.sqrt(Math.max(1, inDim) * 0.25)) : 1.0;
    const upProbeNorm =
      upStats.rms > 1.0 ? 1 / (upStats.rms * Math.sqrt(Math.max(1, inDim) * 0.25)) : 1.0;

    for (let probe = 0; probe < 8; probe++) {
      for (let ch = 0; ch < chCount; ch++) {
        let gAcc = 0;
        let uAcc = 0;
        const gRowOff = ch * gateDec.cols;
        const uRowOff = ch * upDec.cols;
        for (let k = 0; k < inDim; k++) {
          const x = Math.sin((probe + 1) * (k + 1) * 0.41 + probe * 1.37) * 0.65;
          gAcc += (gateDec.floats[gRowOff + k] ?? 0) * x;
          uAcc += (upDec.floats[uRowOff + k] ?? 0) * x;
        }
        const gScaled = gAcc * gateProbeNorm;
        const uScaled = uAcc * upProbeNorm;
        const siluG = gScaled / (1 + Math.exp(-Math.max(-18, Math.min(18, gScaled))));
        const act = Math.abs(siluG * uScaled);
        if (act > peakPerChannel[ch]) peakPerChannel[ch] = act;
        if (act > maxGlobal) maxGlobal = act;
      }
    }

    if (maxGlobal <= 1e-10) {
      swigluDeadNeuronPct = 100;
    } else {
      let dead = 0;
      const deadThresh = maxGlobal * 0.04;
      for (let ch = 0; ch < chCount; ch++) {
        if (peakPerChannel[ch] < deadThresh) dead++;
      }
      swigluDeadNeuronPct = (dead / chCount) * 100;
    }
  } else if (spectral.spectralZone === 'dead_zero') {
    swigluDeadNeuronPct = 100;
  }

  // Real HOPE second-order redundancy scan against parallel-fetched sibling experts (Top-K + strided)
  let nearestTwinExpert = expertIndex === 0 ? Math.min(1, layer.expertCount - 1) : 0;
  let nearestTwinCosine = 0;
  let siblingCosSum = 0;
  let siblingMeasured = 0;

  // Compare like-with-like: decode siblings through the SAME row-strided sampler and
  // projection as the primary sample. (Previously the primary fingerprint was a
  // strided-sample prefix compared against a sibling's contiguous head prefix —
  // cosine between mismatched coordinates.)
  const primaryByProj = { gate: gateDec, up: upDec, down: downDec };
  const myFingerprint = (primaryByProj[preSiblingProj] ?? primaryDec).floats;
  const siblingReads = siblingRawReads.map((entry) => {
    if (!entry) return null;
    const dec = decodeProjectionSample(
      prefixBytes(entry.sib.rawBytes),
      entry.sib.tensor.dtype,
      entry.sib.sliceShape,
      sampleCap,
      entry.sib.scaleBytes,
    );
    return { sibIdx: entry.sibIdx, cos: cosineSim(myFingerprint, dec.floats) };
  });

  for (const item of siblingReads) {
    if (!item) continue;
    siblingMeasured++;
    siblingCosSum += item.cos;
    if (siblingMeasured === 1 || Math.abs(item.cos) > Math.abs(nearestTwinCosine)) {
      nearestTwinCosine = item.cos;
      nearestTwinExpert = item.sibIdx;
    }
  }

  const meanSiblingCosine = siblingMeasured > 0 ? siblingCosSum / siblingMeasured : 0;
  const realHopeUniqueness = Math.max(0, Math.min(1, 1 - Math.abs(nearestTwinCosine)));

  // Assemble research-grounded findings & actionable recommendation.
  // Evidence mapping (Phase 1): nonFinite/deadZero/spectralZone/superWeight (incl. quant risk from decoded
  // dist stats) = 'exact' from decoded checkpoint bytes; gateUpAlignment + dead-neuron (sine-probe) findings
  // = 'synthetic' (assumed probe distribution through real weights); HOPE twin cosine (sampled/strided
  // coordinates vs siblings) = 'approximate'. Scan-level evidence is 'exact' (headline dist/spectral stats
  // are from decoded bytes); per-finding evidence below refines the probe/sampled findings.
  const findings: { severity: 'good' | 'warn' | 'critical'; label: string; detail: string; evidence: EvidenceLabel }[] = [];

  if (nonFiniteCount > 0) {
    findings.push({
      severity: 'critical',
      label: 'Non-Finite Weight Corruption',
      detail: `${nonFiniteCount} NaN/Inf values decoded inside raw expert slices — revert or replace immediately.`,
      evidence: 'exact',
    });
  }
  if (superQuant.isSuperExpertCandidate && status !== 'ablated' && spectral.spectralZone !== 'dead_zero') {
    findings.push({
      severity: 'warn',
      label: 'Super-Expert down_proj Outlier Anchor',
      detail: `down_proj crest ${superQuant.downProjCrestFactor.toFixed(2)}× (${superQuant.downProjDominanceRatio.toFixed(2)}× Gate/Up) — likely anchors attention sinks; do NOT blind-prune or clip to coarse INT4.`,
      evidence: 'exact',
    });
  }
  if (status === 'ablated' || spectral.spectralZone === 'dead_zero') {
    findings.push({
      severity: 'critical',
      label: 'Zero / Dead Expert Subspace',
      detail: 'Effective rank is 0% (zeroed weights). If still routed in Top-K, this causes silent residual drop.',
      evidence: 'exact',
    });
  } else if (spectral.spectralZone === 'rank_collapsed') {
    findings.push({
      severity: 'critical',
      label: 'Spectral Rank Collapse',
      detail: `Effective rank ${(spectral.effectiveRankRatio * 100).toFixed(1)}% (<36%) with σ₁/σ₂=${spectral.spectralSpikeRatio.toFixed(2)} indicates severe dimensional collapse.`,
      evidence: 'exact',
    });
  } else if (spectral.spectralZone === 'over_correlated') {
    findings.push({
      severity: 'warn',
      label: 'Over-Correlated Heavy Tail (α < 2)',
      detail: `WeightWatcher α=${spectral.alpha.toFixed(2)} (σ₁/σ₂=${spectral.spectralSpikeRatio.toFixed(2)}) signals brittle outlier-dominated directions; blend conservatively.`,
      evidence: 'exact',
    });
  } else if (spectral.spectralZone === 'under_trained') {
    findings.push({
      severity: 'warn',
      label: 'Under-Trained Spectrum (α > 5)',
      detail: `WeightWatcher α=${spectral.alpha.toFixed(2)} approaches random bulk — prime candidate for pruning or donor replacement.`,
      evidence: 'exact',
    });
  } else {
    findings.push({
      severity: 'good',
      label: 'Healthy HT-SR Spectrum',
      detail: `WeightWatcher α=${spectral.alpha.toFixed(2)} (optimal 2–4), σ₁/σ₂=${spectral.spectralSpikeRatio.toFixed(2)}, ${(spectral.effectiveRankRatio * 100).toFixed(0)}% effective rank.`,
      evidence: 'exact',
    });
  }

  if (superQuant.quantRiskTier === 'high' || excessKurtosis > 6.5 || outlier4SigmaPct > 1.2) {
    findings.push({
      severity: 'warn',
      label: `Quantization Sensitivity (${superQuant.quantRiskScore}/100)`,
      detail: `Dynamic range ${superQuant.dynamicRangeDb.toFixed(1)} dB, κ=${excessKurtosis.toFixed(2)} (${outlier4SigmaPct.toFixed(2)}% > 4σ). ${superQuant.quantPrecisionAdvice}`,
      evidence: 'exact',
    });
  }

  if (Math.abs(gateUpAlignmentCos) > 0.72) {
    findings.push({
      severity: 'warn',
      label: 'Gate↔Up Subspace Collapse',
      detail: `High Gate/Up cosine (|cos|=${Math.abs(gateUpAlignmentCos).toFixed(2)}) reduces SwiGLU multiplicative expressivity.`,
      evidence: 'synthetic',
    });
  }

  if (Math.abs(nearestTwinCosine) > 0.72) {
    findings.push({
      severity: 'warn',
      label: `HOPE Redundant Twin (E${nearestTwinExpert})`,
      detail: `High weight-space similarity (|cos|=${Math.abs(nearestTwinCosine).toFixed(3)}) with E${nearestTwinExpert} — safe to prune or specialize.`,
      evidence: 'approximate',
    });
  } else {
    findings.push({
      severity: 'good',
      label: 'Distinct HOPE Subspace',
      detail: `Max sibling |cos|=${Math.abs(nearestTwinCosine).toFixed(3)} (vs E${nearestTwinExpert}) confirms non-redundant representation.`,
      evidence: 'approximate',
    });
  }

  if (swigluDeadNeuronPct > 35) {
    findings.push({
      severity: 'warn',
      label: 'SwiGLU Dead Channels',
      detail: `${swigluDeadNeuronPct.toFixed(0)}% of probed SwiGLU channels are near-silent (<4% peak energy).`,
      evidence: 'synthetic',
    });
  }

  const isTopK = layer.topKIndices.includes(expertIndex);
  let recommendation: ExpertActionRecommendation = 'keep_nominal';
  let headlineDiagnosis = 'Spectral tail, SwiGLU energy harmony, and sibling uniqueness are within healthy bounds.';

  if (status === 'ablated' || nonFiniteCount > 0) {
    recommendation = 'revert_ablated';
    headlineDiagnosis =
      nonFiniteCount > 0
        ? 'Corrupted non-finite weights detected — revert expert or splice a verified donor.'
        : 'Expert is zero-ablated — revert or transplant a healthy donor before export.';
  } else if (superQuant.isSuperExpertCandidate && spectral.spectralZone !== 'rank_collapsed') {
    recommendation = 'protect_super_expert';
    headlineDiagnosis =
      'Super-Expert candidate (down_proj outlier anchor) — protect from pruning and retain mixed precision (FP8/BF16) on down_proj.';
  } else if (
    spectral.spectralZone === 'rank_collapsed' ||
    excessKurtosis > 12 ||
    swigluEnergyHarmony < 0.35
  ) {
    recommendation = 'repair_or_replace';
    headlineDiagnosis = 'Degraded spectral structure or imbalanced SwiGLU projections — repair with donor cluster or zero-ablate.';
  } else if (
    !isTopK &&
    (Math.abs(nearestTwinCosine) > 0.72 || spectral.spectralZone === 'under_trained')
  ) {
    recommendation = 'safe_prune_mesa';
    headlineDiagnosis = 'Redundant or under-trained dormant expert — safe target for MESA/HOPE pruning or specialization.';
  } else if (isTopK && spectral.spectralZone === 'optimal_heavy_tail' && realHopeUniqueness >= 0.45) {
    recommendation = 'protect_specialist';
    headlineDiagnosis = 'Core Top-K specialist with healthy HT-SR α and high HOPE uniqueness — protect from pruning.';
  }

  return {
    layerIndex,
    expertIndex,
    scannedAt: Date.now(),
    sampleElementsPerProj: primaryDec.floats.length,
    weightWatcherAlpha: spectral.alpha,
    stableRank: stableRankEst.stableRank,
    alphaReliable: spectral.alphaReliable,
    alphaTailCount: spectral.tailCount,
    spectralZone: spectral.spectralZone,
    effectiveRankRatio: spectral.effectiveRankRatio,
    spectralSpikeRatio: spectral.spectralSpikeRatio,
    conditionNumberProxy: spectral.conditionNumberProxy,
    singularValuesNorm: spectral.singularValuesNorm,
    excessKurtosis,
    outlier4SigmaPct,
    gateRms: gateStats.rms,
    upRms: upStats.rms,
    downRms: downStats.rms,
    downProjCrestFactor: superQuant.downProjCrestFactor,
    downProjDominanceRatio: superQuant.downProjDominanceRatio,
    superWeightScore: superQuant.superWeightScore,
    isSuperExpertCandidate: superQuant.isSuperExpertCandidate,
    dynamicRangeDb: superQuant.dynamicRangeDb,
    quantRiskScore: superQuant.quantRiskScore,
    quantRiskTier: superQuant.quantRiskTier,
    quantPrecisionAdvice: superQuant.quantPrecisionAdvice,
    gateUpAlignmentCos,
    swigluEnergyHarmony,
    swigluDeadNeuronPct,
    nearestTwinExpert,
    nearestTwinCosine,
    meanSiblingCosine,
    realHopeUniqueness,
    nonFiniteCount,
    recommendation,
    headlineDiagnosis,
    evidence: 'exact',
    evidenceNote:
      'Distribution/spectral stats computed from decoded checkpoint bytes; per-finding evidence refines synthetic probe and approximate sampled-neighbour findings.',
    findings,
  };
}

/**
 * Performs a real multi-expert batch deep spectral & Super-Expert sweep across strategic experts
 * (Top-K specialists + suspected worst + strided baseline) in the selected MoE layer.
 */
export async function scanLayerExpertsDeepHealth(params: {
  arch: MoEArchitectureInfo;
  healthReport: MoEHealthReport;
  layerIndex: number;
  maxExperts?: number;
  modifiedExperts?: Map<string, MoEExpertStatus>;
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
  onProgress?: (completed: number, total: number) => void;
  signal?: AbortSignal;
}): Promise<LayerDeepScanReport | null> {
  const {
    arch,
    healthReport,
    layerIndex,
    maxExperts = 12,
    modifiedExperts,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
    onProgress,
    signal,
  } = params;

  throwIfAborted(signal);
  const layer = arch.layers.find((l) => l.layerIndex === layerIndex);
  if (!layer) return null;

  const cap = Math.min(layer.expertCount, Math.max(4, maxExperts));
  const selected = new Set<number>();
  const topKSet = new Set(layer.topKIndices);

  // 1) Top-K routed specialists
  for (const tk of layer.topKIndices) {
    if (selected.size >= Math.min(4, cap)) break;
    selected.add(tk);
  }
  // 2) Suspected degrading / lowest quality experts in this layer
  const worstInLayer = filterHealthMetrics(healthReport, {
    scope: 'layer',
    layerIndex,
    category: 'all',
    limit: 8,
  });
  for (const m of worstInLayer) {
    if (selected.size >= Math.min(8, cap)) break;
    selected.add(m.expertIndex);
  }
  // 3) Evenly strided baseline experts across [0, E)
  const stride = Math.max(1, Math.floor(layer.expertCount / Math.max(1, cap)));
  for (let e = 0; e < layer.expertCount && selected.size < cap; e += stride) {
    selected.add(e);
  }
  for (let e = 0; e < layer.expertCount && selected.size < cap; e++) {
    selected.add(e);
  }

  const targets = Array.from(selected);
  const rows: LayerDeepScanExpertRow[] = [];
  let done = 0;
  onProgress?.(0, targets.length);

  const BATCH = 4;
  const fingerprints = new Map<number, Float32Array>();
  const primaryProj = layer.bytesPerExpertProjection.gate > 0 ? 'gate' : layer.bytesPerExpertProjection.up > 0 ? 'up' : 'down';

  for (let i = 0; i < targets.length; i += BATCH) {
    throwIfAborted(signal);
    const batch = targets.slice(i, i + BATCH);
    const scans = await Promise.all(
      batch.map(async (expertIdx) => {
        throwIfAborted(signal);
        const [sc, primarySlice] = await Promise.all([
          inspectExpertDeepHealth({
            arch,
            layerIndex,
            expertIndex: expertIdx,
            status: modifiedExperts?.get(makeExpertIdKey(layerIndex, expertIdx)),
            expertSliceOverlays,
            layerBinaryOverrides,
            rawOverlays,
            skipSiblingReads: true,
            signal,
          }),
          readExpertProjectionBytes(
            layer,
            primaryProj,
            expertIdx,
            expertSliceOverlays,
            layerBinaryOverrides,
            rawOverlays,
            8192,
          ),
        ]);
        throwIfAborted(signal);
        if (primarySlice) {
          fingerprints.set(
            expertIdx,
            decodeHealthFloats(primarySlice.rawBytes, primarySlice.tensor.dtype, 2048, primarySlice.scaleBytes),
          );
        }
        return sc;
      }),
    );
    throwIfAborted(signal);
    for (const sc of scans) {
      done++;
      if (!sc) continue;
      rows.push({
        expertIndex: sc.expertIndex,
        isTopK: topKSet.has(sc.expertIndex),
        weightWatcherAlpha: sc.weightWatcherAlpha,
        spectralZone: sc.spectralZone,
        effectiveRankRatio: sc.effectiveRankRatio,
        spectralSpikeRatio: sc.spectralSpikeRatio,
        isSuperExpertCandidate: sc.isSuperExpertCandidate,
        downProjCrestFactor: sc.downProjCrestFactor,
        quantRiskScore: sc.quantRiskScore,
        quantRiskTier: sc.quantRiskTier,
        nearestTwinExpert: sc.nearestTwinExpert,
        nearestTwinCosine: sc.nearestTwinCosine,
        recommendation: sc.recommendation,
      });
    }
    onProgress?.(done, targets.length);
  }

  // Compute real pairwise HOPE twin cosine across all decoded sweep experts in worker (zero extra HF Range requests)
  throwIfAborted(signal);
  const fpEntries = Array.from(fingerprints.entries()).map(([expertIndex, fingerprint]) => ({
    expertIndex,
    fingerprint,
  }));
  if (fpEntries.length >= 2) {
    const twinResults = await runComputeTask<
      { expertIndex: number; nearestTwinExpert: number; nearestTwinCosine: number }[]
    >(
      { type: 'pairwiseCosine', entries: fpEntries },
      () => computePairwiseBestTwinsKernel(fpEntries),
      { signal },
    );
    throwIfAborted(signal);
    const twinMap = new Map(twinResults.map((t) => [t.expertIndex, t]));
    for (const r of rows) {
      const twin = twinMap.get(r.expertIndex);
      if (twin) {
        r.nearestTwinExpert = twin.nearestTwinExpert;
        r.nearestTwinCosine = twin.nearestTwinCosine;
      }
    }
  }

  const superExpertIndices: number[] = [];
  const rankCollapsedIndices: number[] = [];
  const highQuantRiskIndices: number[] = [];
  const redundantTwinIndices: number[] = [];
  let alphaSum = 0;
  let alphaCount = 0;
  let rankSum = 0;
  let quantSum = 0;

  for (const r of rows) {
    if (r.spectralZone !== 'dead_zero') {
      alphaSum += r.weightWatcherAlpha;
      alphaCount++;
    }
    rankSum += r.effectiveRankRatio;
    quantSum += r.quantRiskScore;
    if (r.isSuperExpertCandidate) superExpertIndices.push(r.expertIndex);
    if (r.spectralZone === 'rank_collapsed' || r.spectralZone === 'dead_zero') {
      rankCollapsedIndices.push(r.expertIndex);
    }
    if (r.quantRiskTier === 'high') highQuantRiskIndices.push(r.expertIndex);
    if (Math.abs(r.nearestTwinCosine) > 0.72) redundantTwinIndices.push(r.expertIndex);
  }

  const priority = (r: LayerDeepScanExpertRow): number => {
    if (r.spectralZone === 'dead_zero' || r.spectralZone === 'rank_collapsed') return 0;
    if (r.isSuperExpertCandidate) return 1;
    if (r.quantRiskTier === 'high' || Math.abs(r.nearestTwinCosine) > 0.72) return 2;
    if (r.isTopK) return 3;
    return 4;
  };
  rows.sort((a, b) => priority(a) - priority(b) || b.quantRiskScore - a.quantRiskScore);

  const meanAlpha = alphaCount > 0 ? alphaSum / alphaCount : 0;
  const meanEffectiveRankRatio = rows.length > 0 ? rankSum / rows.length : 0;
  const meanQuantRiskScore = rows.length > 0 ? Math.round(quantSum / rows.length) : 0;

  const summaryParts: string[] = [];
  if (superExpertIndices.length > 0) {
    summaryParts.push(`${superExpertIndices.length} Super-Expert candidate${superExpertIndices.length === 1 ? '' : 's'} (protect down_proj)`);
  }
  if (rankCollapsedIndices.length > 0) {
    summaryParts.push(`${rankCollapsedIndices.length} collapsed/dead`);
  }
  if (redundantTwinIndices.length > 0) {
    summaryParts.push(`${redundantTwinIndices.length} redundant twin${redundantTwinIndices.length === 1 ? '' : 's'}`);
  }
  if (highQuantRiskIndices.length > 0) {
    summaryParts.push(`${highQuantRiskIndices.length} high NVFP4 quant-risk`);
  }
  const summaryText =
    summaryParts.length > 0
      ? `Scanned ${rows.length}/${layer.expertCount} experts in blk.${layerIndex}: ${summaryParts.join(' · ')}.`
      : `Scanned ${rows.length}/${layer.expertCount} experts in blk.${layerIndex}: nominal HT-SR α (${meanAlpha.toFixed(2)}) and full subspace rank (${(meanEffectiveRankRatio * 100).toFixed(0)}%).`;

  return {
    layerIndex,
    scannedAt: Date.now(),
    scannedCount: rows.length,
    totalExperts: layer.expertCount,
    meanAlpha,
    meanEffectiveRankRatio,
    meanQuantRiskScore,
    superExpertIndices,
    rankCollapsedIndices,
    highQuantRiskIndices,
    redundantTwinIndices,
    rows,
    summaryText,
  };
}

/**
 * Filter expert health metrics cleanly by scope (current layer vs whole model) and triage category.
 */
export function filterHealthMetrics(
  report: MoEHealthReport,
  options: {
    scope: 'layer' | 'global';
    layerIndex: number;
    category: 'all' | 'degrading' | 'redundant' | 'best';
    limit?: number;
  },
): MoEExpertHealthMetric[] {
  const { scope, layerIndex, category, limit = 24 } = options;
  const list: MoEExpertHealthMetric[] = [];
  for (const m of report.expertMap.values()) {
    if (m.qualityScore === null || m.grade === 'n-a') continue;
    if (scope === 'layer' && m.layerIndex !== layerIndex) continue;
    if (category !== 'all' && m.grade !== category) continue;
    list.push(m);
  }
  if (category === 'best') {
    list.sort((a, b) => (b.qualityScore ?? 0) - (a.qualityScore ?? 0));
  } else if (category === 'degrading' || category === 'redundant') {
    list.sort((a, b) => (a.qualityScore ?? 0) - (b.qualityScore ?? 0));
  } else {
    list.sort((a, b) => (a.qualityScore ?? 0) - (b.qualityScore ?? 0));
  }
  return list.slice(0, limit);
}

/**
 * Generate a structured downloadable JSON audit report combining model-wide router regimes,
 * REAP/HOPE counts, per-layer summaries, optional deep spectral scan telemetry, and layer batch sweep.
 */
export function buildHealthAuditJsonReport(params: {
  arch: MoEArchitectureInfo;
  healthReport: MoEHealthReport;
  overview: MoEModelHealthOverview;
  activeScan?: ExpertSpectralScan | null;
  layerDeepScan?: LayerDeepScanReport | null;
}): string {
  const { arch, healthReport, overview, activeScan, layerDeepScan } = params;
  return JSON.stringify(
    {
      schema: 'weightlab.moe-health-audit.v2',
      generatedAt: new Date().toISOString(),
      model: {
        fileName: arch.modelFileName,
        arch: arch.arch,
        dtype: arch.dtype,
        layers: arch.layerCount,
        expertsPerLayer: arch.expertsPerLayer,
        expertsUsedTopK: arch.expertsUsed,
        totalExperts: arch.totalExperts,
        metricsSource: arch.metricsSource,
      },
      summary: {
        overallVerdict: overview.overallVerdict,
        avgQuality: healthReport.avgQuality,
        bestCount: healthReport.bestCount,
        healthyCount: healthReport.healthyCount,
        redundantCount: healthReport.redundantCount,
        degradingCount: healthReport.degradingCount,
        unmeasuredCount: healthReport.unmeasuredCount,
        avgNormalizedEntropy:
          overview.avgNormalizedEntropy !== null
            ? Number(overview.avgNormalizedEntropy.toFixed(4))
            : null,
        avgGiniImbalance:
          overview.avgGiniImbalance !== null
            ? Number(overview.avgGiniImbalance.toFixed(4))
            : null,
        collapsedLayerCount: overview.collapsedLayerCount,
        overDispersedLayerCount: overview.overDispersedLayerCount,
        globalMesaWarning: overview.globalMesaWarning,
        summaryText: overview.summaryText,
      },
      activeExpertSpectralScan: activeScan ?? null,
      layerDeepBatchScan: layerDeepScan ?? null,
      topDegradingExperts: healthReport.topWorstExperts.slice(0, 12),
      topSpecialistExperts: healthReport.topBestExperts.slice(0, 12),
      layerRouterDiagnostics: overview.layerSummaries,
      methodology: MOE_HEALTH_RESEARCH_PAPERS,
    },
    null,
    2,
  );
}
