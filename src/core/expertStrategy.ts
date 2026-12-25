import {
  ByotCheckpointProvenance,
  byotPairedActivationsForLayer,
  byotReapForLayer,
  ByotTelemetry,
  resolveByotBinaryBlob,
  verifyByotProvenance,
} from './byotTelemetry';
import { DemoModelId } from './demoModels';
import {
  buildSidecarCommand,
  VerifiedEvalReceipt,
  verifyCheckpointProvenanceMatch,
} from './evalReceipt';
import {
  AuthenticTelemetryRequiredError,
  CompatibilityVerdict,
  evaluateLayerPairCompatibility,
  extractModelStructuralSummary,
  ModelStructuralSummary,
} from './expertEvaluator';
import {
  CrossArchAlignmentMethod,
  extractMoEArchitecture,
  getExpertSliceByteRange,
  inspectCrossArchDonorModel,
  makeExpertIdKey,
  MoEArchitectureInfo,
  MoEExpertStatus,
  MoEHealthReport,
  resolveMoEProjectionTensor,
} from './moeEngine';
import { decodeTensorBytesToFloat32, getDtypeSpecForName } from './quantCodecs';
import { decodePackedFp4, TensorDataUnavailableError } from './tensorIO';
import { ByteSliceSource, TensorRecord, UnifiedModel } from './types';

// ============================================================================
// PART 1: EXPERT STRATEGY BUILDER (CUSTOM WEIGHTING RATIOS, ZERO MERGEKIT)
// ============================================================================

export type StrategyDonorId = DemoModelId | 'custom_donor';
export type DonorLayerMappingMode = 'depth_proportional' | 'exact_index' | 'fixed_layer';
export type DonorSlotMappingMode = 'matched_stride' | 'fixed_cluster';

export interface ExpertStrategyRule {
  id: string;
  label: string;
  enabled: boolean;
  donorDemoId: StrategyDonorId;
  targetLayerStart: number;
  targetLayerEnd: number;
  targetExperts: number[]; // Explicit list of target expert slots (e.g. [4, 19, 42])
  donorLayerMapping: DonorLayerMappingMode;
  fixedDonorLayer: number;
  donorSlotMapping: DonorSlotMappingMode;
  donorSlotStart: number;
  alignmentMethod: CrossArchAlignmentMethod;
  /** Independent per-projection donor weighting ratios (0 = 100% active Qwen, 1 = 100% donor Inkling) */
  gateRatio: number;
  upRatio: number;
  downRatio: number;
  rmsEnergyMatch: boolean;
  tiesTrimPercent: number;
}

export interface ResolvedStrategyOperation {
  ruleId: string;
  ruleLabel: string;
  donorDemoId: StrategyDonorId;
  donorLayerIndex: number;
  donorSlotIndex: number;
  targetLayerIndex: number;
  targetExpertIndex: number;
  alignmentMethod: CrossArchAlignmentMethod;
  gateRatio: number;
  upRatio: number;
  downRatio: number;
  effectiveAlpha: number;
  rmsEnergyMatch: boolean;
  tiesTrimPercent: number;
  estimatedBytes: number;
}

export interface CompiledExpertStrategyPlan {
  strategyName: string;
  activeModelFileName: string;
  activeArch: string;
  totalRules: number;
  enabledRules: number;
  operations: ResolvedStrategyOperation[];
  uniqueLayersTouched: number[];
  uniqueExpertsCount: number;
  overwrittenConflicts: number;
  estimatedPatchedBytes: number;
  warnings: string[];
  avgGateRatio: number;
  avgUpRatio: number;
  avgDownRatio: number;
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(1, v));
}

function clampInt(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return Math.max(lo, Math.min(hi, Math.round(v)));
}

/**
 * Parses a human-entered expert selector string such as "0, 4, 12-15, 42" into sorted unique expert indices.
 */
export function parseExpertIndexList(input: string, maxExpertIndex: number): number[] {
  const out = new Set<number>();
  const tokens = input
    .split(/[,\s;]+/)
    .map((t) => t.trim())
    .filter(Boolean);

  for (const tok of tokens) {
    const clean = tok.replace(/^[eE#]+/, '');
    const rangeMatch = clean.match(/^(\d+)\s*[-–:]\s*(\d+)$/);
    if (rangeMatch) {
      const a = Number.parseInt(rangeMatch[1], 10);
      const b = Number.parseInt(rangeMatch[2], 10);
      if (Number.isFinite(a) && Number.isFinite(b)) {
        const lo = clampInt(Math.min(a, b), 0, maxExpertIndex);
        const hi = clampInt(Math.max(a, b), 0, maxExpertIndex);
        for (let i = lo; i <= hi && out.size < 64; i++) out.add(i);
      }
      continue;
    }
    const single = Number.parseInt(clean, 10);
    if (Number.isFinite(single)) {
      out.add(clampInt(single, 0, maxExpertIndex));
    }
  }
  return Array.from(out).sort((a, b) => a - b);
}

/**
 * Formats an array of expert indices cleanly for compact display (e.g. "E0, E4, E12–E15").
 */
export function formatExpertIndexList(indices: number[]): string {
  if (indices.length === 0) return 'None';
  const sorted = Array.from(new Set(indices)).sort((a, b) => a - b);
  const parts: string[] = [];
  let runStart = sorted[0];
  let prev = sorted[0];
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i] === prev + 1) {
      prev = sorted[i];
    } else {
      parts.push(runStart === prev ? `E${runStart}` : `E${runStart}–E${prev}`);
      runStart = sorted[i];
      prev = sorted[i];
    }
  }
  parts.push(runStart === prev ? `E${runStart}` : `E${runStart}–E${prev}`);
  return parts.join(', ');
}

/**
 * Compiles a list of custom ExpertStrategyRules into a validated, deterministic batch execution plan
 * that runs directly through our native SwiGLU/Procrustes/TIES engine (zero MergeKit dependency).
 */
export function compileExpertStrategyPlan(params: {
  strategyName: string;
  moeArch: MoEArchitectureInfo;
  rules: ExpertStrategyRule[];
  donorSpecs?: Partial<Record<StrategyDonorId, { layerCount: number; slotsPerLayer: number }>>;
}): CompiledExpertStrategyPlan {
  const { strategyName, moeArch, rules, donorSpecs } = params;
  const maxLayer = moeArch.layers[moeArch.layers.length - 1]?.layerIndex ?? 0;
  const minLayer = moeArch.layers[0]?.layerIndex ?? 0;
  const maxExpert = Math.max(0, moeArch.expertsPerLayer - 1);

  const layerByIdx = new Map(moeArch.layers.map((l) => [l.layerIndex, l]));
  const opByKey = new Map<string, ResolvedStrategyOperation>();
  const warnings: string[] = [];
  let overwrittenConflicts = 0;
  let enabledRules = 0;

  for (const rule of rules) {
    if (!rule.enabled) continue;
    enabledRules++;

    const lStart = clampInt(Math.min(rule.targetLayerStart, rule.targetLayerEnd), minLayer, maxLayer);
    const lEnd = clampInt(Math.max(rule.targetLayerStart, rule.targetLayerEnd), minLayer, maxLayer);
    const uniqueExperts = Array.from(
      new Set(rule.targetExperts.map((e) => clampInt(e, 0, maxExpert))),
    ).sort((a, b) => a - b);

    if (uniqueExperts.length === 0) {
      warnings.push(`Rule "${rule.label}" has no valid target experts selected and was skipped.`);
      continue;
    }

    const gR = clamp01(rule.gateRatio);
    const uR = clamp01(rule.upRatio);
    const dR = clamp01(rule.downRatio);
    if (gR <= 1e-4 && uR <= 1e-4 && dR <= 1e-4) {
      warnings.push(`Rule "${rule.label}" has 0% donor ratio across Gate, Up, and Down (no-op).`);
      continue;
    }

    if (dR > 0.75 && rule.donorDemoId !== 'qwen4_35b_a3b_coder_nvfp4' && rule.donorDemoId !== 'qwen4_35b_a3b_nvfp4') {
      warnings.push(
        `Rule "${rule.label}": Down projection ratio ${Math.round(dR * 100)}% is aggressive for cross-arch Inkling→Qwen; keeping Down ≤ 50% helps protect the 2048d residual stream.`,
      );
    }

    const donorInfo = donorSpecs?.[rule.donorDemoId] ?? {
      layerCount: rule.donorDemoId === 'bigllm_2b_stream' ? 24 : rule.donorDemoId === 'microllama_gguf' ? 4 : 48,
      slotsPerLayer:
        rule.donorDemoId === 'qwen4_35b_a3b_coder_nvfp4' || rule.donorDemoId === 'qwen4_35b_a3b_nvfp4'
          ? 128
          : 32,
    };
    const donorMaxLayer = Math.max(0, donorInfo.layerCount - 1);
    const donorSlots = Math.max(1, donorInfo.slotsPerLayer);

    for (let lIdx = lStart; lIdx <= lEnd; lIdx++) {
      const layerRec = layerByIdx.get(lIdx);
      if (!layerRec) continue;

      let donorLayerIndex = lIdx;
      if (rule.donorLayerMapping === 'fixed_layer') {
        donorLayerIndex = clampInt(rule.fixedDonorLayer, 0, donorMaxLayer);
      } else if (rule.donorLayerMapping === 'exact_index') {
        donorLayerIndex = clampInt(lIdx, 0, donorMaxLayer);
      } else {
        const rel = moeArch.layerCount > 1 ? lIdx / (moeArch.layerCount - 1) : 0;
        donorLayerIndex = clampInt(Math.round(rel * donorMaxLayer), 0, donorMaxLayer);
      }

      const bytesPerOp =
        layerRec.bytesPerExpertProjection.gate +
        layerRec.bytesPerExpertProjection.up +
        layerRec.bytesPerExpertProjection.down;

      for (let ei = 0; ei < uniqueExperts.length; ei++) {
        const targetExpertIndex = uniqueExperts[ei];
        const donorSlotIndex =
          rule.donorSlotMapping === 'fixed_cluster'
            ? clampInt(rule.donorSlotStart, 0, donorSlots - 1)
            : (clampInt(rule.donorSlotStart, 0, donorSlots - 1) + ei) % donorSlots;

        const key = makeExpertIdKey(lIdx, targetExpertIndex);
        if (opByKey.has(key)) {
          overwrittenConflicts++;
        }

        const effectiveAlpha = Number(((gR + uR + dR) / 3).toFixed(4));
        opByKey.set(key, {
          ruleId: rule.id,
          ruleLabel: rule.label,
          donorDemoId: rule.donorDemoId,
          donorLayerIndex,
          donorSlotIndex,
          targetLayerIndex: lIdx,
          targetExpertIndex,
          alignmentMethod: rule.alignmentMethod,
          gateRatio: gR,
          upRatio: uR,
          downRatio: dR,
          effectiveAlpha,
          rmsEnergyMatch: rule.rmsEnergyMatch,
          tiesTrimPercent: clampInt(rule.tiesTrimPercent, 0, 90),
          estimatedBytes: bytesPerOp,
        });
      }
    }
  }

  const operations = Array.from(opByKey.values()).sort((a, b) =>
    a.targetLayerIndex !== b.targetLayerIndex
      ? a.targetLayerIndex - b.targetLayerIndex
      : a.targetExpertIndex - b.targetExpertIndex,
  );

  const layerSet = new Set<number>();
  let estimatedPatchedBytes = 0;
  let sumG = 0;
  let sumU = 0;
  let sumD = 0;
  for (const op of operations) {
    layerSet.add(op.targetLayerIndex);
    estimatedPatchedBytes += op.estimatedBytes;
    sumG += op.gateRatio;
    sumU += op.upRatio;
    sumD += op.downRatio;
  }

  if (overwrittenConflicts > 0) {
    warnings.push(
      `${overwrittenConflicts} overlapping expert target(s) resolved deterministically (later rule overrides earlier rule).`,
    );
  }

  const n = Math.max(1, operations.length);
  return {
    strategyName,
    activeModelFileName: moeArch.modelFileName,
    activeArch: moeArch.arch,
    totalRules: rules.length,
    enabledRules,
    operations,
    uniqueLayersTouched: Array.from(layerSet).sort((a, b) => a - b),
    uniqueExpertsCount: operations.length,
    overwrittenConflicts,
    estimatedPatchedBytes,
    warnings,
    avgGateRatio: operations.length > 0 ? Number((sumG / n).toFixed(3)) : 0,
    avgUpRatio: operations.length > 0 ? Number((sumU / n).toFixed(3)) : 0,
    avgDownRatio: operations.length > 0 ? Number((sumD / n).toFixed(3)) : 0,
  };
}

/**
 * Generates ready-to-run native cross-architecture strategy presets (zero MergeKit).
 */
export function createPresetStrategyRules(
  presetId: 'mid_reasoning_graft' | 'degrading_rescue' | 'gate_heavy_ties',
  moeArch: MoEArchitectureInfo,
  healthReport?: MoEHealthReport | null,
): { name: string; rules: ExpertStrategyRule[] } {
  const maxL = moeArch.layers[moeArch.layers.length - 1]?.layerIndex ?? 47;
  const midStart = Math.min(maxL, Math.round(maxL * 0.33));
  const midEnd = Math.min(maxL, midStart + 2);

  if (presetId === 'degrading_rescue') {
    const worst = healthReport?.topWorstExperts.slice(0, 4) ?? [];
    if (worst.length > 0) {
      return {
        name: 'Degrading Expert Rescue (Inkling SwiGLU Graft)',
        rules: worst.map((m, idx) => ({
          id: `rule_rescue_${idx}_${m.layerIndex}_${m.expertIndex}`,
          label: `Rescue blk.${m.layerIndex}·E${m.expertIndex} (Q${m.qualityScore})`,
          enabled: true,
          donorDemoId: 'inkling_26b_nvfp4',
          targetLayerStart: m.layerIndex,
          targetLayerEnd: m.layerIndex,
          targetExperts: [m.expertIndex],
          donorLayerMapping: 'depth_proportional',
          fixedDonorLayer: m.layerIndex,
          donorSlotMapping: 'fixed_cluster',
          donorSlotStart: m.expertIndex % 32,
          alignmentMethod: 'coupled_svd_procrustes',
          gateRatio: 0.75,
          upRatio: 0.70,
          downRatio: 0.45,
          rmsEnergyMatch: true,
          tiesTrimPercent: 25,
        })),
      };
    }
  }

  if (presetId === 'gate_heavy_ties') {
    return {
      name: 'Gate-Heavy Selective SwiGLU Graft (TIES)',
      rules: [
        {
          id: `rule_ties_mid_${midStart}`,
          label: `Gate-Selective Inkling → blk.${midStart}–${midEnd}`,
          enabled: true,
          donorDemoId: 'inkling_26b_nvfp4',
          targetLayerStart: midStart,
          targetLayerEnd: midEnd,
          targetExperts: [2, 9],
          donorLayerMapping: 'depth_proportional',
          fixedDonorLayer: midStart,
          donorSlotMapping: 'matched_stride',
          donorSlotStart: 4,
          alignmentMethod: 'ties_sign_consensus',
          gateRatio: 0.80,
          upRatio: 0.35,
          downRatio: 0.25,
          rmsEnergyMatch: true,
          tiesTrimPercent: 35,
        },
      ],
    };
  }

  // Default: Mid-Layer Reasoning Injection (conservative Down ratio protects Qwen residual stream)
  return {
    name: 'Qwen4 × Inkling Mid-Block Reasoning Strategy',
    rules: [
      {
        id: `rule_reason_mid_${midStart}`,
        label: `Inkling Clusters → Qwen blk.${midStart}–${midStart + 1}`,
        enabled: true,
        donorDemoId: 'inkling_26b_nvfp4',
        targetLayerStart: midStart,
        targetLayerEnd: Math.min(maxL, midStart + 1),
        targetExperts: [3, 11],
        donorLayerMapping: 'depth_proportional',
        fixedDonorLayer: midStart,
        donorSlotMapping: 'matched_stride',
        donorSlotStart: 0,
        alignmentMethod: 'coupled_svd_procrustes',
        gateRatio: 0.65,
        upRatio: 0.60,
        downRatio: 0.35,
        rmsEnergyMatch: true,
        tiesTrimPercent: 30,
      },
    ],
  };
}

// ============================================================================
// PART 2: LAYER ALIGNMENT MAP (ATTENTION HEADS & FFN BLOCKS: QWEN VS INKLING)
// ============================================================================

export interface AttentionHeadTopology {
  qHeads: number;
  kvHeads: number;
  headDim: number;
  gqaGroupSize: number; // Q heads per KV head
  qDim: number;
  kvDim: number;
  hiddenDim: number;
  hasQKNorm: boolean;
  ropeFreqBase: number | null;
}

export interface AttentionGroupAlignment {
  activeKvIndex: number;
  activeQRange: [number, number]; // [startHead, endHead] inclusive
  donorKvRange: [number, number]; // mapped donor KV head(s)
  donorQRange: [number, number];
  headDimMatch: boolean;
  status: 'exact_aligned' | 'gqa_mismatch_lock';
}

export interface FfnBlockTopology {
  isMoE: boolean;
  slotCount: number; // 128 MoE experts for Qwen, 32 coupled 896-neuron SwiGLU clusters for Dense Inkling 26B
  slotWidth: number; // 896 neurons per expert / cluster
  totalFfnDim: number; // 128*896 or 29440
  activeFfnDim: number; // 8*896=7168 for Top-8 Qwen, or 29440 for Dense Inkling
  hiddenDim: number;
  dtype: string;
  hasSwiGLU: boolean;
}

export interface AlignedLayerPairSummary {
  activeLayerIndex: number;
  donorLayerIndex: number;
  depthZone: 'early' | 'middle' | 'deep';
  architectureScore: number;
  attentionAlignScore: number;
  attentionLocked: boolean;
  ffnAlignScore: number;
  ffnVerdict: CompatibilityVerdict;
  recommendedBridge: CrossArchAlignmentMethod | 'exact_binary' | 'interpolate_blend' | 'none';
  recommendedRatios: { gate: number; up: number; down: number };
}

export interface ModelLayerAlignmentMap {
  activeFileName: string;
  activeArch: string;
  activeLayerCount: number;
  donorFileName: string;
  donorArch: string;
  donorLayerCount: number;
  activeAttention: AttentionHeadTopology;
  donorAttention: AttentionHeadTopology;
  attentionHeadDimMatch: boolean;
  attentionLocked: boolean;
  attentionDiagnosis: string;
  attentionGroups: AttentionGroupAlignment[];
  activeFfn: FfnBlockTopology;
  donorFfn: FfnBlockTopology;
  ffnVerdict: CompatibilityVerdict;
  ffnBridgeSummary: string;
  layers: AlignedLayerPairSummary[];
}

export type ExpertSwapSuitability = 'prime_swap' | 'compatible' | 'caution' | 'protected';

export interface AlignedExpertCandidate {
  layerIndex: number;
  expertIndex: number;
  donorLayerIndex: number;
  recommendedDonorSlot: number;
  compatScore: number; // 0..100 manual swap compatibility rating
  subspaceCosine: number; // [-1, 1] lightweight weight-probe alignment
  rmsRatio: number;
  routerScore: number | null;
  isTopK: boolean;
  healthScore: number | null;
  healthGrade: string;
  suitability: ExpertSwapSuitability;
  rationale: string;
  suggestedRatios: { gate: number; up: number; down: number };
  isModified: boolean;
  status?: MoEExpertStatus;
}

function readMetaNumber(model: UnifiedModel, suffix: string): number | null {
  for (const m of model.metadata) {
    if (m.isDeleted) continue;
    if (m.key === suffix || m.key.endsWith(`.${suffix}`)) {
      const n = Number(m.value);
      if (Number.isFinite(n) && n > 0) return n;
    }
  }
  return null;
}

function extractAttentionTopology(
  model: UnifiedModel,
  summary: ModelStructuralSummary,
): AttentionHeadTopology {
  const metaQHeads = readMetaNumber(model, 'attention.head_count');
  const metaKVHeads = readMetaNumber(model, 'attention.head_count_kv');
  const metaHeadDim = readMetaNumber(model, 'attention.key_length');
  const ropeFreqBase = readMetaNumber(model, 'rope.freq_base');

  const qDim = Math.max(64, summary.attnQDim || summary.hiddenDim);
  const kvDim = Math.max(64, summary.attnKVDim || qDim);
  const qHeads = Math.max(1, Math.round(metaQHeads ?? (metaHeadDim ? qDim / metaHeadDim : Math.max(1, qDim / 128))));
  const headDim = Math.max(16, Math.round(metaHeadDim ?? qDim / Math.max(1, qHeads)));
  const kvHeads = Math.max(1, Math.round(metaKVHeads ?? Math.max(1, kvDim / headDim)));
  const gqaGroupSize = Math.max(1, Math.round((qHeads / kvHeads) * 10) / 10);

  return {
    qHeads,
    kvHeads,
    headDim,
    gqaGroupSize,
    qDim,
    kvDim,
    hiddenDim: summary.hiddenDim,
    hasQKNorm: summary.hasQKNorm,
    ropeFreqBase,
  };
}

function extractFfnTopology(
  model: UnifiedModel,
  summary: ModelStructuralSummary,
): FfnBlockTopology {
  const donorInfo = inspectCrossArchDonorModel(model);
  const moe = extractMoEArchitecture(model);
  if (moe) {
    const l0 = moe.layers[0];
    const slotWidth = l0?.expertGateShape[0] ?? summary.ffnDim;
    return {
      isMoE: true,
      slotCount: moe.expertsPerLayer,
      slotWidth,
      totalFfnDim: moe.expertsPerLayer * slotWidth,
      activeFfnDim: moe.expertsUsed * slotWidth,
      hiddenDim: l0?.expertGateShape[1] ?? summary.hiddenDim,
      dtype: moe.dtype,
      hasSwiGLU: true,
    };
  }
  const ffnDim = donorInfo?.ffnDim ?? summary.ffnDim;
  const slotCount = donorInfo?.slotsPerLayer ?? Math.max(1, Math.floor(ffnDim / 896));
  const slotWidth = Math.min(ffnDim, 896);
  return {
    isMoE: false,
    slotCount,
    slotWidth,
    totalFfnDim: ffnDim,
    activeFfnDim: ffnDim,
    hiddenDim: donorInfo?.hiddenDim ?? summary.hiddenDim,
    dtype: donorInfo?.dtype ?? summary.dtype,
    hasSwiGLU: Boolean(summary.layers[0]?.hasSwiGLU),
  };
}

/**
 * Builds the complete visual Layer Alignment Map between the active model (e.g. Qwen4-35B-A3B)
 * and a donor model (e.g. Inkling-2-Mini 26B), explicitly aligning Attention Head GQA groups
 * and Feed-Forward SwiGLU blocks layer-by-layer so users know exactly what to keep locked vs swap.
 */
export function buildLayerAlignmentMap(
  activeModel: UnifiedModel,
  donorModel: UnifiedModel,
): ModelLayerAlignmentMap {
  const activeSummary = extractModelStructuralSummary(activeModel);
  const donorSummary = extractModelStructuralSummary(donorModel);

  const activeAttention = extractAttentionTopology(activeModel, activeSummary);
  const donorAttention = extractAttentionTopology(donorModel, donorSummary);
  const activeFfn = extractFfnTopology(activeModel, activeSummary);
  const donorFfn = extractFfnTopology(donorModel, donorSummary);

  const attentionHeadDimMatch = activeAttention.headDim === donorAttention.headDim;
  const attentionExactMatch =
    activeAttention.hiddenDim === donorAttention.hiddenDim &&
    activeAttention.qHeads === donorAttention.qHeads &&
    activeAttention.kvHeads === donorAttention.kvHeads &&
    attentionHeadDimMatch &&
    activeAttention.hasQKNorm === donorAttention.hasQKNorm;
  const attentionLocked = !attentionExactMatch;

  // Map each active KV group to its proportional donor KV/Q head band
  const attentionGroups: AttentionGroupAlignment[] = [];
  const activeGroupSize = Math.max(1, Math.round(activeAttention.qHeads / Math.max(1, activeAttention.kvHeads)));
  const donorGroupSize = Math.max(1, Math.round(donorAttention.qHeads / Math.max(1, donorAttention.kvHeads)));

  for (let kv = 0; kv < activeAttention.kvHeads; kv++) {
    const aQStart = kv * activeGroupSize;
    const aQEnd = Math.min(activeAttention.qHeads - 1, aQStart + activeGroupSize - 1);
    const dKvStart = Math.floor((kv * donorAttention.kvHeads) / Math.max(1, activeAttention.kvHeads));
    const dKvEnd = Math.max(
      dKvStart,
      Math.min(
        donorAttention.kvHeads - 1,
        Math.floor(((kv + 1) * donorAttention.kvHeads) / Math.max(1, activeAttention.kvHeads)) - 1,
      ),
    );
    const dQStart = dKvStart * donorGroupSize;
    const dQEnd = Math.min(donorAttention.qHeads - 1, (dKvEnd + 1) * donorGroupSize - 1);

    attentionGroups.push({
      activeKvIndex: kv,
      activeQRange: [aQStart, aQEnd],
      donorKvRange: [dKvStart, dKvEnd],
      donorQRange: [dQStart, dQEnd],
      headDimMatch: attentionHeadDimMatch,
      status: attentionLocked ? 'gqa_mismatch_lock' : 'exact_aligned',
    });
  }

  let attentionDiagnosis: string;
  if (!attentionLocked) {
    attentionDiagnosis = `Exact Attention Parity (${activeAttention.qHeads}Q/${activeAttention.kvHeads}KV · d=${activeAttention.headDim} · ${activeAttention.hasQKNorm ? 'QK-Norm' : 'Standard'}) — attention heads align 1:1.`;
  } else {
    const reasons: string[] = [];
    if (activeAttention.qHeads !== donorAttention.qHeads || activeAttention.kvHeads !== donorAttention.kvHeads) {
      reasons.push(
        `GQA ${activeAttention.qHeads}Q/${activeAttention.kvHeads}KV (${activeAttention.gqaGroupSize}:1) vs ${donorAttention.qHeads}Q/${donorAttention.kvHeads}KV (${donorAttention.gqaGroupSize}:1)`,
      );
    }
    if (activeAttention.hiddenDim !== donorAttention.hiddenDim) {
      reasons.push(`residual ${activeAttention.hiddenDim}d vs ${donorAttention.hiddenDim}d`);
    }
    if (activeAttention.hasQKNorm !== donorAttention.hasQKNorm) {
      reasons.push(activeAttention.hasQKNorm ? 'QK-Norm asymmetric (active has QK-Norm, donor lacks it)' : 'QK-Norm asymmetric');
    }
    attentionDiagnosis = `Keep Attention Locked: ${reasons.join(' · ')}. ${attentionHeadDimMatch ? `Head dim d=${activeAttention.headDim} matches, ` : ''}route cross-model swaps strictly through FFN SwiGLU experts.`;
  }

  const activeLayerCount = activeSummary.layers.length;
  const donorLayerCount = donorSummary.layers.length;
  const layers: AlignedLayerPairSummary[] = activeSummary.layers.map((aSpec, idx) => {
    const rel = activeLayerCount > 1 ? idx / (activeLayerCount - 1) : 0;
    const donorIdx = Math.min(donorLayerCount - 1, Math.round(rel * Math.max(0, donorLayerCount - 1)));
    const dSpec = donorSummary.layers[donorIdx] ?? donorSummary.layers[0];
    const compat = evaluateLayerPairCompatibility(aSpec, dSpec, activeLayerCount, donorLayerCount);

    const depthZone: 'early' | 'middle' | 'deep' =
      rel < 0.33 ? 'early' : rel < 0.67 ? 'middle' : 'deep';
    const ffnComp = compat.components.find((c) => c.component === 'FFN / Experts');
    const ffnVerdict = ffnComp?.verdict ?? compat.verdict;
    const attentionAlignScore = Math.round((compat.breakdown.attentionScore / 15) * 100);
    const ffnAlignScore = Math.min(
      100,
      Math.round(
        ((compat.breakdown.topologyScore + compat.breakdown.ffnDimScore + compat.breakdown.precisionScore) / 50) * 100,
      ),
    );

    // Depth-calibrated default Gate / Up / Down weighting ratios (bypassing uniform MergeKit alpha)
    let recommendedRatios: { gate: number; up: number; down: number };
    if (ffnVerdict === 'direct_swap') {
      recommendedRatios = { gate: 0.85, up: 0.85, down: 0.80 };
    } else if (ffnVerdict === 'safe_interpolate') {
      recommendedRatios = { gate: 0.65, up: 0.60, down: 0.50 };
    } else if (ffnVerdict === 'subspace_bridge') {
      // Middle semantic layers tolerate higher Gate/Up injection than early/deep residual layers
      recommendedRatios =
        depthZone === 'middle'
          ? { gate: 0.65, up: 0.60, down: 0.35 }
          : depthZone === 'early'
            ? { gate: 0.45, up: 0.40, down: 0.25 }
            : { gate: 0.50, up: 0.45, down: 0.30 };
    } else {
      recommendedRatios = { gate: 0.20, up: 0.20, down: 0.15 };
    }

    return {
      activeLayerIndex: aSpec.layerIndex,
      donorLayerIndex: dSpec.layerIndex,
      depthZone,
      architectureScore: compat.architectureScore,
      attentionAlignScore,
      attentionLocked,
      ffnAlignScore,
      ffnVerdict,
      recommendedBridge: compat.recommendedBridge,
      recommendedRatios,
    };
  });

  const midLayer = layers[Math.floor(layers.length / 2)] ?? layers[0];
  const ffnVerdict: CompatibilityVerdict = midLayer?.ffnVerdict ?? 'incompatible';
  const ffnBridgeSummary =
    ffnVerdict === 'direct_swap'
      ? `Direct 1:1 MoE SwiGLU Parity (${activeFfn.slotCount}E × ${activeFfn.slotWidth}×${activeFfn.hiddenDim}) — verbatim binary or custom ratio blend.`
      : ffnVerdict === 'subspace_bridge'
        ? `Coupled SwiGLU Subspace Bridge: ${donorFfn.isMoE ? `${donorFfn.slotCount}E` : `Dense ${donorFfn.totalFfnDim}d → ${donorFfn.slotCount} clusters × ${donorFfn.slotWidth}`} (${donorFfn.hiddenDim}d) → ${activeFfn.slotCount}E × ${activeFfn.slotWidth} (${activeFfn.hiddenDim}d) via Orthonormal Procrustes + RMS match.`
        : `Shape/precision bridge required (${donorFfn.slotWidth}×${donorFfn.hiddenDim} → ${activeFfn.slotWidth}×${activeFfn.hiddenDim}).`;

  return {
    activeFileName: activeModel.fileName,
    activeArch: activeModel.arch,
    activeLayerCount,
    donorFileName: donorModel.fileName,
    donorArch: donorModel.arch,
    donorLayerCount,
    activeAttention,
    donorAttention,
    attentionHeadDimMatch,
    attentionLocked,
    attentionDiagnosis,
    attentionGroups,
    activeFfn,
    donorFfn,
    ffnVerdict,
    ffnBridgeSummary,
    layers,
  };
}

const ALIGN_PROBE_ELEMS = 64;

async function readTinyProbeVector(tensor: TensorRecord, byteOffsetRel: number): Promise<Float32Array> {
  if (!tensor.rawBytes && !tensor.source) {
    throw new TensorDataUnavailableError(
      tensor.name,
      'Raw weight bytes or streaming ByteSliceSource unavailable for alignment probe.',
    );
  }

  const isPackedU8 = tensor.dtype === 'U8';
  const spec = getDtypeSpecForName(tensor.dtype);
  const blockElems = isPackedU8 ? 2 : Math.max(1, spec.blockElements);
  const blockBytes = isPackedU8 ? 1 : Math.max(1, spec.bytesPerBlock);
  const blocks = Math.max(1, Math.ceil(ALIGN_PROBE_ELEMS / blockElems));
  const readLen = Math.min(tensor.byteLength, blocks * blockBytes);
  const safeOff = Math.max(0, Math.min(tensor.byteLength - readLen, Math.floor(byteOffsetRel / blockBytes) * blockBytes));

  let bytes: Uint8Array;
  if (tensor.rawBytes && tensor.rawBytes.byteLength >= safeOff + readLen) {
    bytes = tensor.rawBytes.subarray(safeOff, safeOff + readLen);
  } else if (tensor.source) {
    bytes = await tensor.source.readSlice(tensor.byteOffset + safeOff, tensor.byteOffset + safeOff + readLen);
  } else {
    throw new TensorDataUnavailableError(
      tensor.name,
      `Requested probe slice [${safeOff}..${safeOff + readLen}) exceeds available tensor bytes.`,
    );
  }

  const decoded = isPackedU8
    ? decodePackedFp4(bytes, undefined, 1.0, ALIGN_PROBE_ELEMS)
    : decodeTensorBytesToFloat32(bytes, tensor.dtype, ALIGN_PROBE_ELEMS, ALIGN_PROBE_ELEMS);
  if (decoded.length >= ALIGN_PROBE_ELEMS) return decoded.subarray(0, ALIGN_PROBE_ELEMS);
  const out = new Float32Array(ALIGN_PROBE_ELEMS);
  out.set(decoded);
  return out;
}

function vecRmsAndCos(a: Float32Array, b: Float32Array): { cos: number; rmsA: number; rmsB: number } {
  const n = Math.min(a.length, b.length);
  let dot = 0;
  let sqA = 0;
  let sqB = 0;
  for (let i = 0; i < n; i++) {
    const av = Number.isFinite(a[i]) ? a[i] : 0;
    const bv = Number.isFinite(b[i]) ? b[i] : 0;
    dot += av * bv;
    sqA += av * av;
    sqB += bv * bv;
  }
  const rmsA = Math.sqrt(sqA / Math.max(1, n));
  const rmsB = Math.sqrt(sqB / Math.max(1, n));
  const denom = Math.sqrt(sqA * sqB);
  const cos = denom > 1e-12 ? Math.max(-1, Math.min(1, dot / denom)) : 0;
  return { cos, rmsA, rmsB };
}

/**
 * Evaluates experts in the selected active layer against donor SwiGLU clusters/experts
 * at the aligned donor layer using authentic BYOT v2 `pairedActivations` / `reapSaliency`
 * or verified sidecar evaluation receipts.
 *
 * Legacy 64-weight slice scoring (`readTinyProbeVector`) is gated OFF by default
 * (`allowSyntheticFallback = false`) and throws `AuthenticTelemetryRequiredError`.
 */
export async function evaluateAlignedLayerExperts(params: {
  moeArch: MoEArchitectureInfo;
  donorModel: UnifiedModel;
  activeLayerIndex: number;
  donorLayerIndex: number;
  healthReport?: MoEHealthReport | null;
  modifiedExperts?: Map<string, MoEExpertStatus>;
  byotTelemetry?: ByotTelemetry | null;
  donorByotTelemetry?: ByotTelemetry | null;
  evalReceipt?: VerifiedEvalReceipt | null;
  sidecarBlobs?: Map<string, Uint8Array | ByteSliceSource>;
  expectedCheckpointHashes?: Partial<ByotCheckpointProvenance> & { datasetSha256?: string };
  allowSyntheticFallback?: boolean;
}): Promise<AlignedExpertCandidate[]> {
  const {
    moeArch,
    donorModel,
    activeLayerIndex,
    donorLayerIndex,
    healthReport,
    modifiedExperts,
    byotTelemetry,
    donorByotTelemetry,
    evalReceipt,
    sidecarBlobs,
    expectedCheckpointHashes,
    allowSyntheticFallback = false,
  } = params;
  const activeLayer =
    moeArch.layers.find((l) => l.layerIndex === activeLayerIndex) ?? moeArch.layers[0];
  if (!activeLayer) return [];

  if (expectedCheckpointHashes) {
    if (byotTelemetry) {
      verifyByotProvenance(byotTelemetry, {
        configSha256: expectedCheckpointHashes.configSha256,
        shardIndexSha256: expectedCheckpointHashes.shardIndexSha256,
        datasetSha256: expectedCheckpointHashes.datasetSha256,
        shardHashes: expectedCheckpointHashes.shardHashes,
      });
    }
    if (evalReceipt) {
      verifyCheckpointProvenanceMatch(evalReceipt, {
        configSha256: expectedCheckpointHashes.configSha256,
        shardIndexSha256: expectedCheckpointHashes.shardIndexSha256,
        datasetSha256: expectedCheckpointHashes.datasetSha256,
      });
    }
  }

  const donorSummary = inspectCrossArchDonorModel(donorModel);
  if (!donorSummary || donorSummary.layers.length === 0) return [];
  const donorLayer =
    donorSummary.layers.find((l) => l.layerIndex === donorLayerIndex) ??
    donorSummary.layers[Math.min(donorLayerIndex, donorSummary.layers.length - 1)];

  const activePaired = byotTelemetry ? byotPairedActivationsForLayer(byotTelemetry, activeLayer.layerIndex) : [];
  const activeReap = byotTelemetry ? byotReapForLayer(byotTelemetry, activeLayer.layerIndex) : null;
  const receiptIdentityVerified =
    evalReceipt?.identityAvailable === true && evalReceipt?.identityPassed === true;
  const receiptLayer = receiptIdentityVerified
    ? (evalReceipt.layerTelemetry.find((l) => l.layerIndex === activeLayer.layerIndex) ?? null)
    : null;

  // Authentic alignment path (no 64-weight readTinyProbeVector)
  if (activePaired.length > 0 || activeReap !== null || receiptLayer !== null) {
    const donorPaired = donorByotTelemetry
      ? byotPairedActivationsForLayer(donorByotTelemetry, donorLayer.layerIndex)
      : [];
    const donorVecs = new Map<number, Float32Array>();
    for (const dp of donorPaired) {
      let arr: Float32Array | null = null;
      if (dp.samples) {
        arr = Float32Array.from(dp.samples.flat());
      } else if (dp.blobRef && sidecarBlobs) {
        const res = await resolveByotBinaryBlob(dp.blobRef, sidecarBlobs);
        arr = res.values instanceof Float32Array ? res.values : Float32Array.from(res.values);
      }
      if (arr && arr.length > 0) {
        donorVecs.set(dp.expertIndex ?? donorVecs.size, arr);
      }
    }

    const activeVecByExpert = new Map<number, Float32Array>();
    const metricByExpert = new Map<number, { cos: number; rmsRatio: number; routedTokens: number; kl: number }>();

    for (const ap of activePaired) {
      if (ap.expertMetrics) {
        for (const m of ap.expertMetrics) {
          const ratio = m.baseOutputRms > 1e-8 ? m.meanOutputRms / m.baseOutputRms : 1.0;
          metricByExpert.set(m.expertIndex, {
            cos: m.cosineSimilarity,
            rmsRatio: ratio,
            routedTokens: m.routedTokens,
            kl: m.klForward,
          });
        }
      }
      let arr: Float32Array | null = null;
      if (ap.samples) arr = Float32Array.from(ap.samples.flat());
      else if (ap.blobRef && sidecarBlobs) {
        const res = await resolveByotBinaryBlob(ap.blobRef, sidecarBlobs);
        arr = res.values instanceof Float32Array ? res.values : Float32Array.from(res.values);
      }
      if (arr && arr.length > 0 && ap.expertIndex !== undefined) {
        activeVecByExpert.set(ap.expertIndex, arr);
      }
    }

    if (receiptLayer?.expertMetrics) {
      for (const m of receiptLayer.expertMetrics) {
        if (!metricByExpert.has(m.expertIndex)) {
          const ratio = m.baseOutputRms > 1e-8 ? m.meanOutputRms / m.baseOutputRms : 1.0;
          metricByExpert.set(m.expertIndex, {
            cos: m.cosineSimilarity,
            rmsRatio: ratio,
            routedTokens: m.routedTokens,
            kl: m.klForward,
          });
        }
      }
    }

    const topKSet = new Set(activeLayer.topKIndices);
    const candidates: AlignedExpertCandidate[] = [];
    for (let e = 0; e < activeLayer.expertCount; e++) {
      let bestDonorSlot = e % Math.max(1, donorLayer.slotCount);
      let bestCos = receiptLayer?.activationSummary.meanCosineSimilarity ?? 0.5;
      let bestRmsRatio =
        receiptLayer && receiptLayer.activationSummary.baseOutputRms > 1e-8
          ? receiptLayer.activationSummary.meanOutputRms / receiptLayer.activationSummary.baseOutputRms
          : 1.0;

      const activeVec = activeVecByExpert.get(e);
      if (activeVec && donorVecs.size > 0) {
        let bestMetric = -Infinity;
        for (const [slotIdx, dVec] of donorVecs.entries()) {
          const { cos, rmsA, rmsB } = vecRmsAndCos(activeVec, dVec);
          const rmsRatio = rmsA > 1e-7 ? rmsB / rmsA : 1.0;
          const rmsPenalty = Math.abs(Math.log(Math.max(0.25, Math.min(4.0, rmsRatio))));
          const score = Math.abs(cos) * 0.65 + Math.max(0, cos) * 0.25 - rmsPenalty * 0.35;
          if (score > bestMetric) {
            bestMetric = score;
            bestDonorSlot = slotIdx % Math.max(1, donorLayer.slotCount);
            bestCos = cos;
            bestRmsRatio = rmsRatio;
          }
        }
      } else if (metricByExpert.has(e)) {
        const m = metricByExpert.get(e)!;
        bestCos = m.cos;
        bestRmsRatio = m.rmsRatio;
      }

      const eid = makeExpertIdKey(activeLayer.layerIndex, e);
      const health = healthReport?.expertMap.get(eid);
      const healthScore: number | null = health?.qualityScore ?? null;
      const healthGrade = health?.grade ?? 'n-a';
      const isTopK = topKSet.has(e);
      const reapScore = activeReap && e < activeReap.scores.length ? activeReap.scores[e] : null;
      const receiptFreq =
        receiptLayer?.routingFrequencies && e < receiptLayer.routingFrequencies.length
          ? receiptLayer.routingFrequencies[e]
          : null;
      const routerScore: number | null = reapScore ?? receiptFreq;
      const status = modifiedExperts?.get(eid);

      const absCos = Math.abs(bestCos);
      const cosPts = Math.min(46, Math.max(0, absCos * 46));
      const rmsPts = Math.max(0, 26 - Math.abs(Math.log(Math.max(0.25, Math.min(4, bestRmsRatio)))) * 38);
      const klPenalty = metricByExpert.has(e) ? Math.min(20, metricByExpert.get(e)!.kl * 25) : 0;
      const headRoomPts =
        healthScore === null || healthGrade === 'n-a'
          ? 12
          : healthGrade === 'degrading'
            ? 24
            : healthGrade === 'redundant'
              ? 18
              : isTopK && healthGrade === 'best'
                ? 0
                : 10;
      const compatScore = Math.max(10, Math.min(99, Math.round(cosPts + rmsPts + headRoomPts - klPenalty)));

      let suitability: ExpertSwapSuitability;
      let rationale: string;
      let suggestedRatios: { gate: number; up: number; down: number };
      if (isTopK && (healthGrade === 'best' || (healthScore !== null && healthScore >= 68))) {
        suitability = 'protected';
        rationale = `Authentic activations: core Top-K expert — protect or keep Down ≤ 20% (cos ${bestCos.toFixed(3)} · RMS ${bestRmsRatio.toFixed(2)}×).`;
        suggestedRatios = { gate: 0.25, up: 0.20, down: 0.15 };
      } else if (compatScore >= 74) {
        suitability = 'prime_swap';
        rationale = `Authentic activations: strong alignment to Donor #${bestDonorSlot} (cos ${bestCos.toFixed(3)} · RMS ${bestRmsRatio.toFixed(2)}×).`;
        suggestedRatios = donorLayer.isDenseFFN
          ? { gate: 0.70, up: 0.65, down: 0.40 }
          : { gate: 0.85, up: 0.85, down: 0.80 };
      } else if (compatScore >= 52) {
        suitability = 'compatible';
        rationale = `Authentic activations: compatible with Donor #${bestDonorSlot} via Procrustes bridge (cos ${bestCos.toFixed(3)} · RMS ${bestRmsRatio.toFixed(2)}×).`;
        suggestedRatios = donorLayer.isDenseFFN
          ? { gate: 0.55, up: 0.50, down: 0.30 }
          : { gate: 0.65, up: 0.60, down: 0.55 };
      } else {
        suitability = 'caution';
        rationale = `Authentic activations: lower activation alignment (cos ${bestCos.toFixed(3)} · RMS ${bestRmsRatio.toFixed(2)}×) — use conservative ratios.`;
        suggestedRatios = { gate: 0.35, up: 0.30, down: 0.20 };
      }

      candidates.push({
        layerIndex: activeLayer.layerIndex,
        expertIndex: e,
        donorLayerIndex: donorLayer.layerIndex,
        recommendedDonorSlot: bestDonorSlot,
        compatScore,
        subspaceCosine: Number(bestCos.toFixed(3)),
        rmsRatio: Number(bestRmsRatio.toFixed(3)),
        routerScore: routerScore !== null ? Number(routerScore.toFixed(4)) : null,
        isTopK,
        healthScore,
        healthGrade,
        suitability,
        rationale,
        suggestedRatios,
        isModified: Boolean(status),
        status,
      });
    }
    return candidates;
  }

  if (!allowSyntheticFallback) {
    const cmd = buildSidecarCommand({ checkpointName: moeArch.modelId });
    throw new AuthenticTelemetryRequiredError(
      `Authentic BYOT v2 pairedActivations/reapSaliency or a verified evaluation receipt is required for blk.${activeLayer.layerIndex} alignment. 64-weight slice scoring is disabled by default.`,
      cmd,
      activeLayer.layerIndex,
    );
  }

  // Read lightweight 64-weight signature probes for up to 32 donor clusters/slots (1 NVFP4 block = 36 bytes each!)
  const probeSlotCount = Math.min(32, Math.max(1, donorLayer.slotCount));
  const donorProbes: { slotIndex: number; vec: Float32Array; rms: number }[] = [];
  const donorSpec = getDtypeSpecForName(donorLayer.gateTensor.dtype);
  const donorBlockBytes = Math.max(1, donorSpec.bytesPerBlock);

  await Promise.all(
    Array.from({ length: probeSlotCount }, async (_, s) => {
      const slotIdx = Math.floor((s * donorLayer.slotCount) / probeSlotCount);
      let byteOff = 0;
      if (donorLayer.isDenseFFN) {
        const strideBytes = Math.floor(donorLayer.gateTensor.byteLength / Math.max(1, donorLayer.slotCount));
        byteOff = Math.floor((slotIdx * strideBytes) / donorBlockBytes) * donorBlockBytes;
      } else {
        const range = getExpertSliceByteRange(donorLayer.gateTensor, slotIdx, donorLayer.slotCount);
        byteOff = range.relativeByteOffset;
      }
      const vec = await readTinyProbeVector(donorLayer.gateTensor, byteOff);
      const { rmsA } = vecRmsAndCos(vec, vec);
      donorProbes[s] = { slotIndex: slotIdx, vec, rms: rmsA };
    }),
  );

  const topKSet = new Set(activeLayer.topKIndices);
  const resolvedGate = resolveMoEProjectionTensor(activeLayer, 'gate', 0);
  const candidates: AlignedExpertCandidate[] = new Array(activeLayer.expertCount);

  const BATCH = 16;
  for (let start = 0; start < activeLayer.expertCount; start += BATCH) {
    const end = Math.min(activeLayer.expertCount, start + BATCH);
    const jobs: Promise<void>[] = [];
    for (let e = start; e < end; e++) {
      jobs.push(
        (async () => {
          let activeVec: Float32Array;
          if (resolvedGate) {
            const range = getExpertSliceByteRange(
              resolvedGate.tensor,
              e,
              resolvedGate.isPacked ? activeLayer.expertCount : 1,
            );
            activeVec = await readTinyProbeVector(resolvedGate.tensor, range.relativeByteOffset);
          } else {
            activeVec = new Float32Array(ALIGN_PROBE_ELEMS);
          }

          // Match this Qwen expert to the best-aligned Inkling cluster (max |cos| + closest RMS energy)
          let bestDonorSlot = e % Math.max(1, donorLayer.slotCount);
          let bestAlignMetric = -Infinity;
          let bestCos = 0;
          let bestRmsRatio = 1.0;

          for (const dp of donorProbes) {
            if (!dp) continue;
            const { cos, rmsA, rmsB } = vecRmsAndCos(activeVec, dp.vec);
            const rmsRatio = rmsA > 1e-7 ? rmsB / rmsA : 1.0;
            const rmsPenalty = Math.abs(Math.log(Math.max(0.25, Math.min(4.0, rmsRatio))));
            // Procrustes can flip sign, so |cos| measures subspace colinearity while positive cos is bonus
            const metric = Math.abs(cos) * 0.65 + Math.max(0, cos) * 0.25 - rmsPenalty * 0.35;
            if (metric > bestAlignMetric) {
              bestAlignMetric = metric;
              bestDonorSlot = dp.slotIndex;
              bestCos = cos;
              bestRmsRatio = rmsRatio;
            }
          }

          const eid = makeExpertIdKey(activeLayer.layerIndex, e);
          const health = healthReport?.expertMap.get(eid);
          const healthScore: number | null = health?.qualityScore ?? null;
          const healthGrade = health?.grade ?? 'n-a';
          const isTopK = topKSet.has(e);
          const hasLayerScore =
            (activeLayer.isMeasured || Boolean(activeLayer.isSyntheticDemo)) &&
            e < activeLayer.routerScores.length;
          const routerScore: number | null = hasLayerScore ? activeLayer.routerScores[e] : null;
          const status = modifiedExperts?.get(eid);

          // Calibrated compatibility score (0..100): differentiates genuine high-cosine subspace matches
          // in 64-d NVFP4 probe space while prioritizing degrading/redundant experts and protecting Top-K core.
          // When healthScore is null (unmeasured layer), headRoomPts is 0 (no fabricated ?? 55 placeholder).
          const absCos = Math.abs(bestCos);
          const cosPts = Math.min(44, Math.max(0, (absCos - 0.10) * 110 + Math.max(0, bestCos) * 18));
          const rmsPts = Math.max(0, 24 - Math.abs(Math.log(Math.max(0.25, Math.min(4, bestRmsRatio)))) * 38);
          const headRoomPts =
            healthScore === null || healthGrade === 'n-a'
              ? 0
              : healthGrade === 'degrading'
                ? 22 + Math.max(0, 35 - healthScore) * 0.18
                : healthGrade === 'redundant'
                  ? 17
                  : isTopK && healthGrade === 'best'
                    ? 0
                    : isTopK
                      ? 5
                      : 10 + Math.max(0, 60 - healthScore) * 0.08;
          const compatScore = Math.max(12, Math.min(98, Math.round(cosPts + rmsPts + headRoomPts)));

          let suitability: ExpertSwapSuitability;
          let rationale: string;
          let suggestedRatios: { gate: number; up: number; down: number };
          const qBadge = healthScore !== null ? `Q${healthScore}` : 'Q n-a';

          if (isTopK && (healthGrade === 'best' || (healthScore !== null && healthScore >= 68))) {
            suitability = 'protected';
            rationale = `Core Top-K specialist (${qBadge}) — protect or keep Down ≤ 20% if blending.`;
            suggestedRatios = { gate: 0.25, up: 0.20, down: 0.15 };
          } else if (compatScore >= 76 || (healthGrade === 'degrading' && compatScore >= 68)) {
            suitability = 'prime_swap';
            rationale =
              healthGrade === 'degrading'
                ? `Degrading Qwen expert (${qBadge}) — prime replacement with Donor #${bestDonorSlot} (|cos| ${absCos.toFixed(2)} · RMS ${bestRmsRatio.toFixed(2)}×).`
                : `Strong subspace match to Donor #${bestDonorSlot} (|cos| ${absCos.toFixed(2)} · RMS ${bestRmsRatio.toFixed(2)}×) — prime manual swap target.`;
            suggestedRatios = donorLayer.isDenseFFN
              ? { gate: 0.70, up: 0.65, down: 0.40 }
              : { gate: 0.85, up: 0.85, down: 0.80 };
          } else if (compatScore >= 54) {
            suitability = 'compatible';
            rationale = `Cross-compatible with Donor #${bestDonorSlot} via Procrustes bridge (|cos| ${absCos.toFixed(2)} · RMS ${bestRmsRatio.toFixed(2)}×).`;
            suggestedRatios = donorLayer.isDenseFFN
              ? { gate: 0.55, up: 0.50, down: 0.30 }
              : { gate: 0.65, up: 0.60, down: 0.55 };
          } else {
            suitability = 'caution';
            rationale = `Lower subspace alignment (|cos| ${absCos.toFixed(2)} · RMS ${bestRmsRatio.toFixed(2)}×) — use conservative Gate/Down ratios.`;
            suggestedRatios = { gate: 0.35, up: 0.30, down: 0.20 };
          }

          candidates[e] = {
            layerIndex: activeLayer.layerIndex,
            expertIndex: e,
            donorLayerIndex: donorLayer.layerIndex,
            recommendedDonorSlot: bestDonorSlot,
            compatScore,
            subspaceCosine: Number(bestCos.toFixed(3)),
            rmsRatio: Number(bestRmsRatio.toFixed(3)),
            routerScore: routerScore !== null ? Number(routerScore.toFixed(3)) : null,
            isTopK,
            healthScore,
            healthGrade,
            suitability,
            rationale,
            suggestedRatios,
            isModified: Boolean(status),
            status,
          };
        })(),
      );
    }
    await Promise.all(jobs);
  }

  return candidates;
}
