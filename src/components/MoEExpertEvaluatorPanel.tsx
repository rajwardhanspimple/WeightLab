import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Check,
  CheckCircle2,
  ClipboardCopy,
  FileCheck2,
  GitCompareArrows,
  GitMerge,
  Info,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
  TrendingUp,
  Upload,
  ZapOff,
} from 'lucide-react';
import { byotLayerIndices, ByotTelemetry, isByotV2 } from '../core/byotTelemetry';
import { DemoModelId } from '../core/demoModels';
import { buildSidecarCommand, VerifiedEvalReceipt } from '../core/evalReceipt';
import {
  AuthenticTelemetryRequiredError,
  CompatibilityVerdict,
  CrossLayerKLTrendReport,
  evaluateLayerPairCompatibility,
  ExpertKLEvalMetric,
  LayerCompatibilityResult,
  LayerKLEvaluationReport,
  ModelStructuralCompatibilityReport,
  SwapConfidenceLevel,
  SwapConfidenceReport,
} from '../core/expertEvaluator';
import { CrossArchAlignmentMethod, MoEArchitectureInfo } from '../core/moeEngine';
import { KLLayerTrendChart } from './KLLayerTrendChart';
import { useAnnounce } from './LiveAnnouncer';
import { ActionButton } from './ui';
import { TabList, TabPanel, useTabGroup } from './ui/TabList';
import { ToggleChip, ToggleGroup } from './ui/ToggleChip';

type EvalSubTab = 'kl' | 'compat';
type KLFilterMode = 'all' | 'degrading' | 'top';
type KLSortMode = 'worst_kl' | 'best_kl' | 'expert_idx';
type CompatFilterMode = 'all' | CompatibilityVerdict;

interface MoEExpertEvaluatorPanelProps {
  activeDemoId: DemoModelId | 'custom';
  moeArchitecture: MoEArchitectureInfo;
  selectedLayer: number;
  selectedExpert: number;
  editRevision: number;
  isReadOnly: boolean;
  modelFileName?: string;
  byotTelemetry?: ByotTelemetry | null;
  byotReport?: string | null;
  evalReceipt?: VerifiedEvalReceipt | null;
  evalReceiptFileName?: string | null;
  onImportByotBundle?: (files: File[]) => Promise<boolean>;
  onClearByotTelemetry?: () => void;
  onImportEvalReceipt?: (file: File) => Promise<boolean>;
  onClearEvalReceipt?: () => void;
  onSelectExpert: (layerIndex: number, expertIndex: number) => void;
  evaluateMoeLayerKL: (
    layerIndex: number,
    baselineId: 'self_base' | import('../core/expertStrategy').StrategyDonorId,
  ) => Promise<LayerKLEvaluationReport | null>;
  evaluateMoeCrossLayerKLTrend: (
    baselineId: 'self_base' | import('../core/expertStrategy').StrategyDonorId,
  ) => Promise<CrossLayerKLTrendReport | null>;
  checkMoeStructuralCompatibility: (
    compareDemoId: import('../core/expertStrategy').StrategyDonorId,
  ) => Promise<ModelStructuralCompatibilityReport | null>;
  generateMoeSwapConfidence: (
    compareDemoId: import('../core/expertStrategy').StrategyDonorId,
    options?: {
      structuralReport?: ModelStructuralCompatibilityReport;
      targetLayerIndex?: number;
      compareLayerIndex?: number;
    },
  ) => Promise<SwapConfidenceReport | null>;
  onQuickAblateExpert: (layerIndex: number, expertIndex: number) => Promise<void>;
  onQuickRevertExpert: (layerIndex: number, expertIndex: number) => void;
  onJumpToMixer: (params: {
    donorDemoId: import('../core/expertStrategy').StrategyDonorId;
    donorLayerIndex: number;
    targetLayerIndex: number;
    targetExpertIndex: number;
    alignmentMethod?: CrossArchAlignmentMethod;
    alpha?: number;
  }) => void;
}

const KL_BASELINE_OPTIONS: { id: 'self_base' | DemoModelId; label: string; tag: string }[] = [
  {
    id: 'qwen4_35b_a3b_coder_nvfp4',
    label: 'Qwen4-35B-A3B-Coder · NVFP4',
    tag: 'Same-Arch MoE',
  },
  {
    id: 'self_base',
    label: 'Original Base (Self-Diff)',
    tag: 'Untouched Active',
  },
  {
    id: 'deepseek_v4_1_flash_nvfp4',
    label: 'DeepSeek-V4.1-Flash · NVFP4 [Live HF]',
    tag: '40L 384E Live HF',
  },
  {
    id: 'kimi_k3_1_pro_nvfp4',
    label: 'Kimi-K3.1-Pro · NVFP4 [Live HF]',
    tag: '93L 896E Live HF',
  },
  {
    id: 'glm_5_3_nvfp4',
    label: 'GLM-5.3 · NVFP4 [Live HF]',
    tag: '78L 256E Live HF',
  },
  {
    id: 'qwen4_nvfp4',
    label: 'Qwen4-35B-A3B · NVFP4 [Live HF]',
    tag: '40L 256E Live HF',
  },
  {
    id: 'ergo_1_nvfp4',
    label: 'Amazon Ergo-1.0 · NVFP4 [Live HF]',
    tag: '64L 256E Live HF',
  },
  {
    id: 'inkling_26b_nvfp4',
    label: 'Inkling-2-Mini 26B · NVFP4',
    tag: 'Cross-Arch Dense',
  },
  {
    id: 'qwen4_35b_a3b_nvfp4',
    label: 'Qwen4-35B-A3B · NVFP4',
    tag: 'Same-Arch MoE',
  },
  {
    id: 'bigllm_26b_stream',
    label: 'Inkling-2-Mini 26B · Q4_K_M',
    tag: 'Cross-Arch Dense',
  },
];

const COMPAT_COMPARE_OPTIONS: { id: DemoModelId; label: string; archHint: string }[] = [
  {
    id: 'inkling_26b_nvfp4',
    label: 'Inkling-2-Mini 26B · NVFP4',
    archHint: '48L Dense h=5120',
  },
  {
    id: 'deepseek_v4_1_flash_nvfp4',
    label: 'DeepSeek-V4.1-Flash · NVFP4 [Live HF]',
    archHint: '40L MoE 384E h=5120',
  },
  {
    id: 'kimi_k3_1_pro_nvfp4',
    label: 'Kimi-K3.1-Pro · NVFP4 [Live HF]',
    archHint: '93L MoE 896E h=7168',
  },
  {
    id: 'glm_5_3_nvfp4',
    label: 'GLM-5.3 · NVFP4 [Live HF]',
    archHint: '78L MoE 256E h=6144',
  },
  {
    id: 'qwen4_nvfp4',
    label: 'Qwen4-35B-A3B · NVFP4 [Live HF]',
    archHint: '40L MoE 256E h=2048',
  },
  {
    id: 'ergo_1_nvfp4',
    label: 'Amazon Ergo-1.0 · NVFP4 [Live HF]',
    archHint: '64L MoE 256E h=8192',
  },
  {
    id: 'qwen4_35b_a3b_coder_nvfp4',
    label: 'Qwen4-35B-A3B-Coder · NVFP4',
    archHint: '48L MoE 128E h=2048',
  },
  {
    id: 'bigllm_26b_stream',
    label: 'Inkling-2-Mini 26B · Q4_K_M',
    archHint: '48L Dense Q4_K',
  },
  {
    id: 'bigllm_2b_stream',
    label: 'Inkling-2-Mini 2B · Q4_K_M',
    archHint: '24L Dense h=2304',
  },
  {
    id: 'qwen4_35b_a3b_nvfp4',
    label: 'Qwen4-35B-A3B · NVFP4',
    archHint: '48L MoE 128E h=2048',
  },
  {
    id: 'microllama_gguf',
    label: 'MicroLlama-4L (GGUF)',
    archHint: '4L Dense Compact',
  },
];

function verdictStyle(verdict: CompatibilityVerdict): {
  label: string;
  shortLabel: string;
  text: string;
  border: string;
  bg: string;
  bar: string;
} {
  if (verdict === 'direct_swap') {
    return {
      label: 'Direct Binary Swap Safe',
      shortLabel: 'Direct Swap',
      text: 'text-[#34D399]',
      border: 'border-[#10B981]/50',
      bg: 'bg-[#10B981]/12',
      bar: 'bg-[#10B981]',
    };
  }
  if (verdict === 'safe_interpolate') {
    return {
      label: 'Safe to Interpolate',
      shortLabel: 'Interpolate',
      text: 'text-[#38BDF8]',
      border: 'border-[#0EA5E9]/50',
      bg: 'bg-[#0EA5E9]/12',
      bar: 'bg-[#0EA5E9]',
    };
  }
  if (verdict === 'subspace_bridge') {
    return {
      label: 'Subspace Bridge Only',
      shortLabel: 'Bridge Mix',
      text: 'text-[#D8B4FE]',
      border: 'border-[#A855F7]/55',
      bg: 'bg-[#A855F7]/15',
      bar: 'bg-[#A855F7]',
    };
  }
  return {
    label: 'Incompatible / Unsafe',
    shortLabel: 'Unsafe',
    text: 'text-[#FDA4AF]',
    border: 'border-[#F43F5E]/50',
    bg: 'bg-[#F43F5E]/12',
    bar: 'bg-[#F43F5E]',
  };
}

function gradeBadgeClass(grade: ExpertKLEvalMetric['grade']): string {
  if (grade === 'optimal') return 'text-[#34D399] border-[#10B981]/50 bg-[#10B981]/12';
  if (grade === 'aligned') return 'text-[#7DD3FC] border-[#38BDF8]/40 bg-[#38BDF8]/10';
  if (grade === 'drifting') return 'text-[#FDE68A] border-[#F59E0B]/45 bg-[#F59E0B]/12';
  return 'text-[#FDA4AF] border-[#F43F5E]/55 bg-[#F43F5E]/15';
}

function confidenceStyle(level: SwapConfidenceLevel): {
  label: string;
  text: string;
  border: string;
  bg: string;
  bar: string;
} {
  if (level === 'high') {
    return {
      label: 'HIGH · GO',
      text: 'text-[#34D399]',
      border: 'border-[#10B981]/50',
      bg: 'bg-[#10B981]/12',
      bar: 'bg-[#10B981]',
    };
  }
  if (level === 'moderate') {
    return {
      label: 'MODERATE · CAUTION',
      text: 'text-[#38BDF8]',
      border: 'border-[#0EA5E9]/50',
      bg: 'bg-[#0EA5E9]/12',
      bar: 'bg-[#0EA5E9]',
    };
  }
  if (level === 'guarded') {
    return {
      label: 'GUARDED · BRIDGE',
      text: 'text-[#FDE68A]',
      border: 'border-[#F59E0B]/55',
      bg: 'bg-[#F59E0B]/12',
      bar: 'bg-[#F59E0B]',
    };
  }
  return {
    label: 'LOW · HOLD',
    text: 'text-[#FDA4AF]',
    border: 'border-[#F43F5E]/55',
    bg: 'bg-[#F43F5E]/15',
    bar: 'bg-[#F43F5E]',
  };
}

export function MoEExpertEvaluatorPanel({
  activeDemoId,
  moeArchitecture,
  selectedLayer,
  selectedExpert,
  editRevision,
  isReadOnly,
  modelFileName,
  byotTelemetry,
  byotReport,
  evalReceipt,
  evalReceiptFileName,
  onImportByotBundle,
  onClearByotTelemetry,
  onImportEvalReceipt,
  onClearEvalReceipt,
  onSelectExpert,
  evaluateMoeLayerKL,
  evaluateMoeCrossLayerKLTrend,
  checkMoeStructuralCompatibility,
  generateMoeSwapConfidence,
  onQuickAblateExpert,
  onQuickRevertExpert,
  onJumpToMixer,
}: MoEExpertEvaluatorPanelProps) {
  const announce = useAnnounce();
  const manualEvalRequestedRef = useRef(false);
  const [subTab, setSubTab] = useState<EvalSubTab>('kl');
  const evalTabs = useTabGroup();
  const subTabRef = useRef<EvalSubTab>(subTab);
  subTabRef.current = subTab;

  // ---- KL Evaluator State ----
  const defaultBaseline: 'self_base' | DemoModelId =
    activeDemoId === 'qwen4_35b_a3b_coder_nvfp4'
      ? 'qwen4_35b_a3b_nvfp4'
      : 'qwen4_35b_a3b_coder_nvfp4';
  const [baselineId, setBaselineId] = useState<'self_base' | DemoModelId>(defaultBaseline);
  const [klReport, setKlReport] = useState<LayerKLEvaluationReport | null>(null);
  const [klLoading, setKlLoading] = useState<boolean>(false);
  const [authenticGateError, setAuthenticGateError] = useState<{ message: string; command: string } | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);
  const [trendReport, setTrendReport] = useState<CrossLayerKLTrendReport | null>(null);
  const [trendLoading, setTrendLoading] = useState<boolean>(false);
  const [klFilter, setKlFilter] = useState<KLFilterMode>('all');
  const [klSort, setKlSort] = useState<KLSortMode>('worst_kl');
  const [evalNonce, setEvalNonce] = useState<number>(0);

  // ---- Structural Compatibility & Swap Confidence State ----
  const [compareDemoId, setCompareDemoId] = useState<DemoModelId>('inkling_26b_nvfp4');
  const [compatReport, setCompatReport] = useState<ModelStructuralCompatibilityReport | null>(null);
  const [compatLoading, setCompatLoading] = useState<boolean>(false);
  const [swapConfidence, setSwapConfidence] = useState<SwapConfidenceReport | null>(null);
  const [confidenceLoading, setConfidenceLoading] = useState<boolean>(false);
  const [copiedReport, setCopiedReport] = useState<boolean>(false);
  const [compatFilter, setCompatFilter] = useState<CompatFilterMode>('all');
  const [customCompareLayer, setCustomCompareLayer] = useState<number | null>(null);

  // Keep default baseline non-identical when user switches active model
  useEffect(() => {
    if (baselineId !== 'self_base' && baselineId === activeDemoId) {
      setBaselineId(
        activeDemoId === 'qwen4_35b_a3b_coder_nvfp4'
          ? 'qwen4_35b_a3b_nvfp4'
          : 'qwen4_35b_a3b_coder_nvfp4',
      );
    }
  }, [activeDemoId, baselineId]);

  // Run authentic KL-divergence evaluation whenever layer, baseline, telemetry, or edits change
  useEffect(() => {
    let alive = true;
    setKlLoading(true);
    setAuthenticGateError(null);
    evaluateMoeLayerKL(selectedLayer, baselineId)
      .then((rep) => {
        if (!alive) return;
        setKlReport(rep);
        setAuthenticGateError(null);
        setKlLoading(false);
        if (manualEvalRequestedRef.current) {
          manualEvalRequestedRef.current = false;
          if (rep) {
            announce(`KL divergence evaluation complete for layer ${selectedLayer}.`, 'polite');
          }
        }
      })
      .catch((err) => {
        if (!alive) return;
        setKlReport(null);
        if (err instanceof AuthenticTelemetryRequiredError) {
          setAuthenticGateError({ message: err.message, command: err.sidecarCommand });
        } else {
          setAuthenticGateError({
            message: err instanceof Error ? err.message : String(err),
            command: buildSidecarCommand({ checkpointName: modelFileName ?? moeArchitecture.modelId }),
          });
        }
        setKlLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [selectedLayer, baselineId, editRevision, evalNonce, moeArchitecture.modelId, modelFileName, evaluateMoeLayerKL]);

  // Run cross-layer KL-divergence trend whenever baseline, model, telemetry, or edits change
  useEffect(() => {
    let alive = true;
    setTrendLoading(true);
    evaluateMoeCrossLayerKLTrend(baselineId)
      .then((rep) => {
        if (!alive) return;
        setTrendReport(rep);
        setTrendLoading(false);
      })
      .catch(() => {
        if (!alive) return;
        setTrendReport(null);
        setTrendLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [baselineId, editRevision, evalNonce, moeArchitecture.modelId, evaluateMoeCrossLayerKLTrend]);

  // Run structural compatibility checker whenever compare model or active model changes
  useEffect(() => {
    let alive = true;
    setCompatLoading(true);
    checkMoeStructuralCompatibility(compareDemoId)
      .then((rep) => {
        if (!alive) return;
        setCompatReport(rep);
        setCustomCompareLayer(null);
        setCompatLoading(false);
        if (rep && subTabRef.current === 'compat') {
          announce(
            `Compatibility score ${rep.overallScore} out of 100: ${rep.summaryHeadline}`,
            { politeness: 'polite', throttleKey: 'moe-compat-scan', throttleMs: 600 },
          );
        }
      })
      .catch(() => {
        if (!alive) return;
        setCompatLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [compareDemoId, moeArchitecture.modelId, checkMoeStructuralCompatibility]);

  // Run Swap Confidence Score & Latent Mismatch Pre-Flight Probe
  useEffect(() => {
    if (!compatReport) return;
    let alive = true;
    setConfidenceLoading(true);
    const defaultMatch =
      compatReport.layers.find((l) => l.targetLayerIndex === selectedLayer) ??
      compatReport.layers[0];
    const targetL = selectedLayer;
    const compareL = customCompareLayer ?? defaultMatch?.compareLayerIndex ?? 0;

    generateMoeSwapConfidence(compareDemoId, {
      structuralReport: compatReport,
      targetLayerIndex: targetL,
      compareLayerIndex: compareL,
    })
      .then((rep) => {
        if (!alive) return;
        setSwapConfidence(rep);
        setConfidenceLoading(false);
        if (rep && subTabRef.current === 'compat') {
          announce(`Swap confidence ${rep.swapConfidenceScore} out of 100.`, {
            politeness: 'polite',
            throttleKey: 'moe-swap-confidence',
            throttleMs: 600,
          });
        }
      })
      .catch(() => {
        if (!alive) return;
        setConfidenceLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [compatReport, compareDemoId, selectedLayer, customCompareLayer, generateMoeSwapConfidence]);

  const selectedMetric: ExpertKLEvalMetric | null = useMemo(() => {
    if (!klReport) return null;
    return klReport.expertByIndex.get(selectedExpert) ?? klReport.experts[0] ?? null;
  }, [klReport, selectedExpert]);

  const filteredKLExperts: ExpertKLEvalMetric[] = useMemo(() => {
    if (!klReport) return [];
    let list = [...klReport.experts];
    if (klFilter === 'degrading') {
      list = list.filter((e) => e.isDegrading || e.grade === 'drifting');
    } else if (klFilter === 'top') {
      list = list.slice(0, 16);
    }

    if (klSort === 'worst_kl') {
      list.sort((a, b) => {
        if (a.isDegrading !== b.isDegrading) return a.isDegrading ? -1 : 1;
        return b.klDivergence - a.klDivergence;
      });
    } else if (klSort === 'best_kl') {
      list.sort((a, b) => a.rank - b.rank);
    } else {
      list.sort((a, b) => a.expertIndex - b.expertIndex);
    }
    return list;
  }, [klReport, klFilter, klSort]);

  // Active custom or depth-aligned layer pair result
  const activePairResult: LayerCompatibilityResult | null = useMemo(() => {
    if (!compatReport || compatReport.layers.length === 0) return null;
    const defaultMatch =
      compatReport.layers.find((l) => l.targetLayerIndex === selectedLayer) ??
      compatReport.layers[0];
    if (customCompareLayer === null) return defaultMatch;

    const tSpec = compatReport.activeModel.layers.find((l) => l.layerIndex === selectedLayer) ??
      compatReport.activeModel.layers[0];
    const cSpec = compatReport.compareModel.layers.find((l) => l.layerIndex === customCompareLayer) ??
      compatReport.compareModel.layers[0];
    if (!tSpec || !cSpec) return defaultMatch;

    return evaluateLayerPairCompatibility(
      tSpec,
      cSpec,
      compatReport.activeModel.layerCount,
      compatReport.compareModel.layerCount,
    );
  }, [compatReport, selectedLayer, customCompareLayer]);

  const filteredCompatLayers = useMemo(() => {
    if (!compatReport) return [];
    if (compatFilter === 'all') return compatReport.layers;
    return compatReport.layers.filter((l) => l.verdict === compatFilter);
  }, [compatReport, compatFilter]);

  const klScaleMax = useMemo(() => {
    if (!klReport) return 0.5;
    return Math.max(0.15, klReport.maxKL);
  }, [klReport]);

  return (
    <div className="space-y-3">
      {/* Sub-module Switcher: KL Evaluator vs Structural Arch Score */}
      <TabList
        idPrefix={evalTabs.idPrefix}
        ariaLabel="Expert evaluator views"
        activeId={subTab}
        onChange={setSubTab}
        className="grid grid-cols-2 gap-1.5 bg-[#0B0F17] p-1 rounded border border-border-subtle"
        tabClassName="py-1.5 px-2 rounded text-[11px] font-mono font-semibold flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
        items={[
          {
            id: 'kl',
            activeClassName: 'bg-[#141B29] text-[#22D3EE] border border-[#06B6D4]/45',
            inactiveClassName: 'text-[#94A3B8] hover:text-[#E2E8F0] border border-transparent',
            label: (
              <>
                <BarChart3 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>KL Evaluator</span>
              </>
            ),
          },
          {
            id: 'compat',
            activeClassName: 'bg-[#141B29] text-[#D8B4FE] border border-[#A855F7]/45',
            inactiveClassName: 'text-[#94A3B8] hover:text-[#E2E8F0] border border-transparent',
            label: (
              <>
                <GitCompareArrows className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>Arch Score</span>
              </>
            ),
          },
        ]}
      />

      <TabPanel idPrefix={evalTabs.idPrefix} tabId={subTab}>
      {/* ============================================================ */}
      {/* SUB-TAB 1: EXPERT EVALUATOR (KL-DIVERGENCE VS BASELINE)      */}
      {/* ============================================================ */}
      {subTab === 'kl' && (
        <div className="space-y-3">
          {/* Baseline Model Selector & Run Controls */}
          <div className="p-3 rounded border border-border-subtle bg-[#0B0F17] space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-[#22D3EE]">
                Authentic Expert Evaluator · blk.{selectedLayer}
              </div>
              <ActionButton
                onClick={() => {
                  manualEvalRequestedRef.current = true;
                  announce(`Evaluating KL divergence for layer ${selectedLayer}.`, 'polite');
                  setEvalNonce((n) => n + 1);
                }}
                disabled={klLoading}
                className="gap-1 text-[10px] font-mono disabled:opacity-50"
              >
                <RefreshCw className={`w-3 h-3 ${klLoading ? 'animate-spin' : ''}`} aria-hidden="true" />
                <span>{klLoading ? 'Running…' : 'Re-Eval'}</span>
              </ActionButton>
            </div>

            {/* Authentic BYOT v2 & Sidecar Receipt Loader Strip */}
            <div className="flex flex-wrap items-center gap-1.5 pt-0.5" data-testid="authentic-telemetry-controls">
              {onImportByotBundle && (
                <label className="px-2 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#06B6D4]/40 text-[10px] font-mono text-[#22D3EE] flex items-center gap-1 cursor-pointer">
                  <Upload className="w-3 h-3" aria-hidden="true" />
                  <span>Import BYOT v2 (.json + .f32)</span>
                  <input
                    type="file"
                    multiple
                    accept=".json,.jsonl,.ndjson,.f32,.f64,.safetensors"
                    className="hidden"
                    data-testid="eval-byot-v2-input"
                    onChange={async (e) => {
                      const files = Array.from(e.target.files ?? []);
                      if (files.length > 0) {
                        await onImportByotBundle(files);
                        setEvalNonce((n) => n + 1);
                      }
                      e.target.value = '';
                    }}
                  />
                </label>
              )}
              {onImportEvalReceipt && (
                <label className="px-2 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#10B981]/40 text-[10px] font-mono text-[#34D399] flex items-center gap-1 cursor-pointer">
                  <FileCheck2 className="w-3 h-3" aria-hidden="true" />
                  <span>Import Eval Receipt (.json)</span>
                  <input
                    type="file"
                    accept=".json"
                    className="hidden"
                    data-testid="eval-receipt-input"
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      if (file) {
                        await onImportEvalReceipt(file);
                        setEvalNonce((n) => n + 1);
                      }
                      e.target.value = '';
                    }}
                  />
                </label>
              )}
              {byotTelemetry && onClearByotTelemetry && (
                <button
                  type="button"
                  onClick={() => {
                    onClearByotTelemetry();
                    setEvalNonce((n) => n + 1);
                  }}
                  className="px-2 py-1 rounded border border-[#334155] text-[10px] font-mono text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer"
                >
                  Clear BYOT
                </button>
              )}
              {evalReceipt && onClearEvalReceipt && (
                <button
                  type="button"
                  onClick={() => {
                    onClearEvalReceipt();
                    setEvalNonce((n) => n + 1);
                  }}
                  className="px-2 py-1 rounded border border-[#334155] text-[10px] font-mono text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer"
                >
                  Clear Receipt
                </button>
              )}
            </div>

            {(byotTelemetry || evalReceipt) && (
              <div className="px-2 py-1.5 rounded border border-[#10B981]/35 bg-[#0D1A18] text-[10px] font-mono text-[#6EE7B7] space-y-0.5" data-testid="authentic-telemetry-status">
                {byotTelemetry && (
                  <div>
                    BYOT v{byotTelemetry.version}: {byotReport ?? `${byotLayerIndices(byotTelemetry).length} layer(s)`}
                    {isByotV2(byotTelemetry) && ` · cfg ${byotTelemetry.provenance.checkpoint.configSha256.slice(0, 10)}…`}
                  </div>
                )}
                {evalReceipt && (
                  <div>
                    Receipt ({evalReceiptFileName ?? evalReceipt.dataset}): {evalReceipt.dataset} · {evalReceipt.layerTelemetry.length}L · identity {evalReceipt.identityAvailable ? (evalReceipt.identityPassed ? 'PASS' : 'FAIL') : 'UNAVAILABLE'}
                  </div>
                )}
              </div>
            )}

            <div>
              <label
                htmlFor="kl-baseline-select"
                className="block text-[10px] font-mono uppercase tracking-wider text-text-muted mb-1"
              >
                Baseline Reference Model (P_base)
              </label>
              <select
                id="kl-baseline-select"
                value={baselineId}
                onChange={(e) => setBaselineId(e.target.value as 'self_base' | DemoModelId)}
                className="w-full bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1.5 text-[11px] font-mono text-[#F8FAFC] focus:border-[#06B6D4]"
              >
                {KL_BASELINE_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label} ({opt.tag})
                  </option>
                ))}
              </select>
            </div>

            {authenticGateError && !klReport && (
              <div
                data-testid="authentic-telemetry-gate"
                className="p-3 rounded border border-[#F59E0B]/45 bg-[#1C160D] space-y-2 text-[11px]"
              >
                <div className="flex items-start gap-2 text-[#FDE68A] font-semibold">
                  <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5 text-[#F59E0B]" aria-hidden="true" />
                  <span>Authentic telemetry or sidecar receipt required (synthetic 32×16 scoring disabled)</span>
                </div>
                <p className="text-[10px] text-[#CBD5E1] leading-relaxed">
                  {authenticGateError.message}
                </p>
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[10px] font-mono text-[#94A3B8]">
                    <span className="flex items-center gap-1">
                      <Terminal className="w-3 h-3 text-[#22D3EE]" aria-hidden="true" />
                      Local Evaluation Sidecar Command
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        navigator.clipboard?.writeText(authenticGateError.command);
                        setCopiedCmd(true);
                        window.setTimeout(() => setCopiedCmd(false), 1800);
                      }}
                      className="px-1.5 py-0.5 rounded border border-[#334155] bg-[#0B111B] text-[#CBD5E1] hover:text-[#F8FAFC] flex items-center gap-1 cursor-pointer"
                    >
                      {copiedCmd ? <Check className="w-3 h-3 text-[#34D399]" /> : <ClipboardCopy className="w-3 h-3" />}
                      <span>{copiedCmd ? 'Copied' : 'Copy'}</span>
                    </button>
                  </div>
                  <pre className="p-2 rounded bg-[#080E18] border border-[#263449] text-[10px] font-mono text-[#7DD3FC] overflow-x-auto whitespace-pre-wrap break-all">
                    {authenticGateError.command}
                  </pre>
                </div>
              </div>
            )}

            {klReport && (
              <div className="space-y-1.5">
                <div className="text-[10px] font-mono text-[#94A3B8] flex items-center justify-between">
                  <span>
                    {klReport.probeConfig.isSyntheticStimulus
                      ? `Submatrix probe (${klReport.probeConfig.probeHidden}×${klReport.probeConfig.probeDim} · ${klReport.probeConfig.coveragePct}% of matrix · ${klReport.probeConfig.probeTokens} synthetic vectors)`
                      : `Verified authentic telemetry (${klReport.probeConfig.probeTokens.toLocaleString()} tokens · ${klReport.probeConfig.provenanceSummary ?? 'BYOT v2'})`}
                  </span>
                  <span className="tabular-nums text-text-muted">{klReport.durationMs} ms</span>
                </div>
                <div
                  data-testid="kl-probe-methodology-note"
                  className={`px-2 py-1.5 rounded border text-[10px] leading-snug ${
                    klReport.probeConfig.isSyntheticStimulus
                      ? 'border-[#F59E0B]/35 bg-[#1C160D] text-[#FDE68A]'
                      : 'border-[#10B981]/35 bg-[#0D1A18] text-[#6EE7B7]'
                  }`}
                >
                  {klReport.probeConfig.methodologyNote}
                </div>
              </div>
            )}
          </div>

          {/* Layer KL Summary KPI Strip */}
          {klReport && (
            <div className="grid grid-cols-4 gap-1.5 font-mono">
              <div className="p-2 rounded border border-border-subtle bg-[#101521]">
                <div className="text-[9px] uppercase text-text-muted">Mean KL</div>
                <div className="text-xs font-bold text-[#F8FAFC] tabular-nums mt-0.5">
                  {klReport.meanKL.toFixed(3)}
                </div>
              </div>
              <div className="p-2 rounded border border-border-subtle bg-[#101521]">
                <div className="text-[9px] uppercase text-text-muted">Max KL</div>
                <div className="text-xs font-bold text-[#F59E0B] tabular-nums mt-0.5">
                  {klReport.maxKL.toFixed(3)}
                </div>
              </div>
              <div className="p-2 rounded border border-[#F43F5E]/35 bg-[#1B1016]">
                <div className="text-[9px] uppercase text-[#FDA4AF]">Degrading</div>
                <div className="text-xs font-bold text-[#F43F5E] tabular-nums mt-0.5">
                  {klReport.degradingCount}
                </div>
              </div>
              <div className="p-2 rounded border border-[#10B981]/35 bg-[#0D1A18]">
                <div className="text-[9px] uppercase text-[#6EE7B7]">Best</div>
                <div className="text-xs font-bold text-[#34D399] tabular-nums mt-0.5">
                  E{klReport.bestExpertIndex}
                </div>
              </div>
            </div>
          )}

          {/* Cross-Layer KL-Divergence Trend Visualization (All Blocks) */}
          <div className="p-3 rounded border border-border-subtle bg-[#0B0F17] space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-[10px] font-mono font-semibold uppercase tracking-wider text-[#22D3EE]">
                <TrendingUp className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>Cross-Layer KL Trend ({moeArchitecture.layerCount}L)</span>
              </div>
              <span className="text-[9px] font-mono text-text-muted tabular-nums">
                {trendLoading
                  ? 'Scanning depth…'
                  : trendReport
                    ? `Peak blk.${trendReport.peakDegradationLayer} · ${trendReport.durationMs}ms`
                    : ''}
              </span>
            </div>

            {trendReport && (
              <>
                {/* Compact Legend */}
                <div className="flex items-center justify-between gap-2 text-[9px] font-mono text-[#94A3B8]">
                  <span className="flex items-center gap-2 flex-wrap">
                    <span className="text-[#22D3EE]">━ Mean KL</span>
                    <span className="text-[#F59E0B]">━ Peak</span>
                    <span className="text-[#F43F5E]">┄ Threshold</span>
                    <span className="text-[#D8B4FE]">◆ Swapped</span>
                  </span>
                  <span className="text-text-muted">Click block to jump</span>
                </div>

                <KLLayerTrendChart
                  report={trendReport}
                  selectedLayer={selectedLayer}
                  onSelectLayer={(layerIdx) => onSelectExpert(layerIdx, selectedExpert)}
                />

                {/* Depth-Zone Degradation Breakdown (Early / Middle / Deep) */}
                <div className="grid grid-cols-3 gap-1.5 font-mono">
                  {trendReport.depthZones.map((z) => {
                    const isWorst =
                      trendReport.overallMaxKL > 1e-4 && z.zone === trendReport.worstDepthZone;
                    return (
                      <button
                        key={z.zone}
                        type="button"
                        onClick={() => onSelectExpert(z.layerStart, selectedExpert)}
                        className={`p-1.5 rounded border text-left transition-colors cursor-pointer ${
                          isWorst
                            ? 'border-[#F43F5E]/50 bg-[#1B1016]'
                            : 'border-control-border bg-[#101521] hover:border-control-border-hover'
                        }`}
                      >
                        <div className="flex items-center justify-between text-[9px]">
                          <span className={isWorst ? 'text-[#FDA4AF] font-semibold' : 'text-[#94A3B8]'}>
                            {z.label} L{z.layerStart}–{z.layerEnd}
                          </span>
                          {isWorst && <span className="text-[#F43F5E] font-bold">HOT</span>}
                        </div>
                        <div className="text-[11px] font-bold text-[#F8FAFC] tabular-nums mt-0.5">
                          KL {z.meanKL.toFixed(3)}
                        </div>
                        <div className="text-[9px] text-text-muted tabular-nums">
                          {z.degradingRatePct}% deg{z.modifiedLayers > 0 ? ` · ${z.modifiedLayers}L mod` : ''}
                        </div>
                      </button>
                    );
                  })}
                </div>

                {/* Clickable Degradation Hotspot Blocks */}
                {trendReport.hotspotLayers.length > 0 && (
                  <div className="space-y-1">
                    <div className="text-[9px] font-mono uppercase tracking-wider text-[#94A3B8]">
                      Degrading Depth Hotspots (click to inspect)
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {trendReport.hotspotLayers.slice(0, 5).map((hp) => (
                        <button
                          key={hp.layerIndex}
                          type="button"
                          onClick={() => onSelectExpert(hp.layerIndex, selectedExpert)}
                          className={`px-1.5 py-0.5 rounded border text-[10px] font-mono tabular-nums cursor-pointer transition-colors ${
                            hp.layerIndex === selectedLayer
                              ?'border-[#06B6D4] bg-[#06B6D4]/20 text-[#F8FAFC]'
                              : hp.modifiedCount > 0
                                ? 'border-[#A855F7]/55 bg-[#A855F7]/15 text-[#E9D5FF]'
                                : 'border-[#F43F5E]/45 bg-[#1B1016] text-[#FDA4AF] hover:border-[#F43F5E]'
                          }`}
                        >
                          blk.{hp.layerIndex} · {hp.meanKL.toFixed(2)}
                          {hp.modifiedCount > 0 ? ' ★' : ''}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>

          {/* Focused Expert KL Distribution Detail Card */}
          {selectedMetric && (
            <div className="p-3 rounded border border-border-subtle bg-[#101521] space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 font-mono">
                  <span className="text-xs font-bold text-[#F8FAFC] tabular-nums">
                    E{selectedMetric.expertIndex}
                  </span>
                  <span className="text-[10px] text-[#94A3B8] tabular-nums">
                    Rank #{selectedMetric.rank}/{klReport?.expertCount ?? 128}
                  </span>
                </div>
                <span
                  className={`text-[10px] font-mono uppercase px-1.5 py-0.5 rounded border tabular-nums ${gradeBadgeClass(selectedMetric.grade)}`}
                >
                  {selectedMetric.grade} · {selectedMetric.performanceScore}
                </span>
              </div>

              <div className="grid grid-cols-4 gap-1.5 text-[10px] font-mono tabular-nums">
                <div className="bg-[#0B0F17] border border-border-subtle rounded px-1.5 py-1">
                  <div className="text-text-muted text-[9px]">D_KL</div>
                  <div className="text-[#F8FAFC] font-semibold">
                    {selectedMetric.klDivergence.toFixed(4)}
                  </div>
                </div>
                <div className="bg-[#0B0F17] border border-border-subtle rounded px-1.5 py-1">
                  <div className="text-text-muted text-[9px]">JS Div</div>
                  <div className="text-[#CBD5E1] font-semibold">
                    {selectedMetric.jsDivergence.toFixed(4)}
                  </div>
                </div>
                <div className="bg-[#0B0F17] border border-border-subtle rounded px-1.5 py-1">
                  <div className="text-text-muted text-[9px]">Cosine</div>
                  <div className="text-[#22D3EE] font-semibold">
                    {selectedMetric.cosineSimilarity.toFixed(2)}
                  </div>
                </div>
                <div className="bg-[#0B0F17] border border-border-subtle rounded px-1.5 py-1">
                  <div className="text-text-muted text-[9px]">RMS ×</div>
                  <div className="text-[#CBD5E1] font-semibold">
                    {selectedMetric.rmsRatio.toFixed(2)}×
                  </div>
                </div>
              </div>

              {/* 10-Bin Output Distribution Overlay (Baseline vs Expert) */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[9px] font-mono text-text-muted">
                  <span>Output Distribution Overlay (10 logit bins)</span>
                  <span className="flex items-center gap-2">
                    <span className="text-[#22D3EE]">■ Base</span>
                    <span className={selectedMetric.isDegrading ? 'text-[#F43F5E]' : 'text-[#F59E0B]'}>
                      ■ E{selectedMetric.expertIndex}
                    </span>
                  </span>
                </div>
                <div className="h-12 px-1.5 py-1 rounded bg-[#0B0F17] border border-border-subtle grid grid-cols-10 gap-1 items-end">
                  {selectedMetric.baseHist.map((bv, idx) => {
                    const ev = selectedMetric.expertHist[idx] ?? 0;
                    const maxBin = Math.max(0.25, ...selectedMetric.baseHist, ...selectedMetric.expertHist);
                    const bH = Math.max(6, Math.round((bv / maxBin) * 100));
                    const eH = Math.max(6, Math.round((ev / maxBin) * 100));
                    return (
                      <div key={idx} className="h-full flex items-end justify-center gap-0.5">
                        <div
                          className="w-1.5 rounded-t-xs bg-[#06B6D4]/80"
                          style={{ height: `${bH}%` }}
                          title={`Bin ${idx}: Base ${(bv * 100).toFixed(1)}%`}
                        />
                        <div
                          className={`w-1.5 rounded-t-xs ${
                            selectedMetric.isDegrading ?'bg-[#F43F5E]' : 'bg-[#F59E0B]/85'
                          }`}
                          style={{ height: `${eH}%` }}
                          title={`Bin ${idx}: E${selectedMetric.expertIndex} ${(ev * 100).toFixed(1)}%`}
                        />
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="text-[10px] text-[#94A3B8] leading-snug">{selectedMetric.reason}</div>

              {/* Remediation Actions for Degrading / Focused Expert */}
              {!isReadOnly && (
                <div className="flex items-center gap-1.5 pt-0.5">
                  <button
                    type="button"
                    onClick={() =>
                      onJumpToMixer({
                        donorDemoId: 'inkling_26b_nvfp4',
                        donorLayerIndex: selectedLayer,
                        targetLayerIndex: selectedLayer,
                        targetExpertIndex: selectedMetric.expertIndex,
                        alignmentMethod: 'coupled_svd_procrustes',
                        alpha: 0.55,
                      })
                    }
                    className="flex-1 py-1.5 px-2 rounded bg-[#A855F7]/20 hover:bg-[#A855F7]/30 border border-[#A855F7]/50 text-[#E9D5FF] text-[10px] font-mono font-semibold flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <Sparkles className="w-3 h-3" />
                    <span>Bridge Fix w/ Inkling</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => void onQuickAblateExpert(selectedLayer, selectedMetric.expertIndex)}
                    className="py-1.5 px-2 rounded bg-[#F43F5E]/15 hover:bg-[#F43F5E]/25 border border-[#F43F5E]/45 text-[#FDA4AF] text-[10px] font-mono font-semibold flex items-center gap-1 cursor-pointer"
                    title="Zero out this expert"
                  >
                    <ZapOff className="w-3 h-3" />
                    <span>Ablate</span>
                  </button>
                  {selectedMetric.isModified && (
                    <button
                      type="button"
                      onClick={() => onQuickRevertExpert(selectedLayer, selectedMetric.expertIndex)}
                      className="py-1.5 px-2 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#CBD5E1] text-[10px] font-mono flex items-center gap-1 cursor-pointer"
                      title="Revert expert to original base bytes"
                    >
                      <RotateCcw className="w-3 h-3" />
                      <span>Revert</span>
                    </button>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Ranked Experts Table */}
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <ToggleGroup ariaLabel="Filter evaluated experts" className="flex items-center gap-1 text-[10px] font-mono">
                {(
                  [
                    { id: 'all', label: `All (${klReport?.expertCount ?? 0})` },
                    { id: 'degrading', label: `Degrading (${klReport?.degradingCount ?? 0})` },
                    { id: 'top', label: 'Top 16' },
                  ] as const
                ).map((f) => (
                  <ToggleChip
                    key={f.id}
                    pressed={klFilter === f.id}
                    onClick={() => setKlFilter(f.id)}
                    className={`px-2 py-1 rounded border cursor-pointer transition-colors ${
                      klFilter === f.id
                        ? 'bg-[#141B29] border-[#06B6D4]/50 text-[#F8FAFC]'
                        : 'bg-[#0B0F17] border-control-border hover:border-control-border-hover text-[#94A3B8] hover:text-[#E2E8F0]'
                    }`}
                  >
                    {f.label}
                  </ToggleChip>
                ))}
              </ToggleGroup>

              <select
                aria-label="Sort evaluated experts"
                value={klSort}
                onChange={(e) => setKlSort(e.target.value as KLSortMode)}
                className="bg-[#0B0F17] border border-control-border hover:border-control-border-hover rounded px-1.5 py-1 text-[10px] font-mono text-[#CBD5E1]"
              >
                <option value="worst_kl">Worst KL ↓</option>
                <option value="best_kl">Best Rank ↑</option>
                <option value="expert_idx">Expert #</option>
              </select>
            </div>

            <div className="max-h-[300px] overflow-y-auto space-y-1 pr-0.5">
              {filteredKLExperts.length === 0 ? (
                <div className="p-3 rounded border border-border-subtle bg-[#0B0F17] text-[11px] font-mono text-[#94A3B8] text-center">
                  {klFilter === 'degrading'
                    ? 'No degrading or drifting experts detected in this layer against baseline.'
                    : 'Evaluating layer experts…'}
                </div>
              ) : (
                filteredKLExperts.map((m) => {
                  const isSel = m.expertIndex === selectedExpert;
                  const barPct = Math.max(4, Math.min(100, (m.klDivergence / klScaleMax) * 100));
                  return (
                    <button
                      key={m.expertIndex}
                      type="button"
                      onClick={() => onSelectExpert(m.layerIndex, m.expertIndex)}
                      className={`w-full text-left px-2.5 py-1.5 rounded border transition-colors cursor-pointer ${
                        isSel
                          ?'bg-[#141B29] border-[#06B6D4]/60'
                          : m.isDegrading
                            ? 'bg-[#181016] border-[#F43F5E]/35 hover:border-[#F43F5E]/60'
                            : 'bg-[#0B0F17] border-control-border hover:border-control-border-hover'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className="text-[10px] text-text-muted w-7 tabular-nums">#{m.rank}</span>
                          <span className="font-bold text-[#F8FAFC] tabular-nums">E{m.expertIndex}</span>
                          {m.isDegrading && (
                            <AlertTriangle className="w-3 h-3 text-[#F43F5E] shrink-0" aria-hidden="true" />
                          )}
                          {m.isModified && (
                            <span className="text-[9px] text-[#F59E0B] uppercase">MOD</span>
                          )}
                        </div>
                        <div className="flex items-center gap-2 tabular-nums">
                          <span className="text-[10px] text-[#CBD5E1]">
                            KL {m.klDivergence.toFixed(4)}
                          </span>
                          <span
                            className={`text-[9px] uppercase px-1 py-0.5 rounded border ${gradeBadgeClass(m.grade)}`}
                          >
                            {m.grade}
                          </span>
                        </div>
                      </div>
                      <div className="mt-1 flex items-center gap-2">
                        <div className="flex-1 h-1 rounded-xs bg-[#1E293B] overflow-hidden">
                          <div
                            className={`h-full ${
                              m.isDegrading
                                ?'bg-[#F43F5E]'
                                : m.grade === 'drifting'
                                  ? 'bg-[#F59E0B]'
                                  : m.grade === 'optimal'
                                    ? 'bg-[#10B981]'
                                    : 'bg-[#06B6D4]'
                            }`}
                            style={{ width: `${barPct}%` }}
                          />
                        </div>
                        <span className="text-[9px] font-mono text-text-muted tabular-nums w-20 text-right">
                          cos {m.cosineSimilarity.toFixed(2)} · {m.rmsRatio.toFixed(2)}×
                        </span>
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </div>
      )}

      {/* ============================================================ */}
      {/* SUB-TAB 2: STRUCTURAL COMPATIBILITY CHECKER (ARCH SCORE)     */}
      {/* ============================================================ */}
      {subTab === 'compat' && (
        <div className="space-y-3">
          {/* Target/Compare Model Picker */}
          <div className="p-3 rounded border border-border-subtle bg-[#0B0F17] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-mono font-semibold uppercase tracking-wider text-[#D8B4FE]">
                Structural Compatibility Checker
              </span>
              {compatLoading && (
                <span className="text-[10px] font-mono text-[#94A3B8]">Scanning…</span>
              )}
            </div>
            <div>
              <label
                htmlFor="compat-compare-select"
                className="block text-[10px] font-mono uppercase tracking-wider text-text-muted mb-1"
              >
                Compare Active Model Against
              </label>
              <select
                id="compat-compare-select"
                value={compareDemoId}
                onChange={(e) => setCompareDemoId(e.target.value as DemoModelId)}
                className="w-full bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1.5 text-[11px] font-mono text-[#F8FAFC] focus:border-[#A855F7]"
              >
                {COMPAT_COMPARE_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label} ({opt.archHint})
                  </option>
                ))}
              </select>
            </div>
          </div>

          {compatReport && (
            <>
              {/* Hero Architecture Score Card */}
              {(() => {
                const st = verdictStyle(compatReport.verdict);
                return (
                  <div className={`p-3 rounded border ${st.border} bg-[#101521] space-y-2.5`}>
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="text-[10px] font-mono uppercase tracking-wider text-[#94A3B8]">
                          Architecture Score
                        </div>
                        <div className="flex items-baseline gap-1.5 font-mono mt-0.5">
                          <span className={`text-2xl font-bold tabular-nums ${st.text}`}>
                            {compatReport.overallScore}
                          </span>
                          <span className="text-xs text-text-muted">/ 100</span>
                        </div>
                      </div>
                      <span
                        className={`text-[10px] font-mono font-semibold uppercase px-2 py-1 rounded border ${st.text} ${st.border} ${st.bg} flex items-center gap-1`}
                      >
                        {compatReport.verdict === 'direct_swap' ||
                        compatReport.verdict === 'safe_interpolate' ? (
                          <ShieldCheck className="w-3.5 h-3.5" />
                        ) : (
                          <ShieldAlert className="w-3.5 h-3.5" />
                        )}
                        <span>{st.shortLabel}</span>
                      </span>
                    </div>

                    <div className="w-full h-2 rounded-xs bg-[#1E293B] overflow-hidden">
                      <div
                        className={`h-full transition-all ${st.bar}`}
                        style={{ width: `${compatReport.overallScore}%` }}
                      />
                    </div>

                    <div className="text-[11px] font-medium text-[#F8FAFC]">
                      {compatReport.summaryHeadline}
                    </div>

                    {/* Side-by-side Structural Spec Diff */}
                    <div className="grid grid-cols-2 gap-1.5 font-mono text-[10px]">
                      <div className="p-2 rounded bg-[#0B0F17] border border-border-subtle space-y-0.5">
                        <div className="text-[#22D3EE] font-semibold truncate">
                          Active ({compatReport.activeModel.arch})
                        </div>
                        <div className="text-[#CBD5E1] tabular-nums">
                          {compatReport.activeModel.layerCount}L · h={compatReport.activeModel.hiddenDim}
                        </div>
                        <div className="text-[#94A3B8] tabular-nums">
                          {compatReport.activeModel.isMoE
                            ? `${compatReport.activeModel.expertsPerLayer}E × ${compatReport.activeModel.ffnDim}`
                            : `Dense ${compatReport.activeModel.ffnDim}`}
                          {' · '}
                          {compatReport.activeModel.dtype}
                        </div>
                      </div>
                      <div className="p-2 rounded bg-[#0B0F17] border border-border-subtle space-y-0.5">
                        <div className="text-[#D8B4FE] font-semibold truncate">
                          Compare ({compatReport.compareModel.arch})
                        </div>
                        <div className="text-[#CBD5E1] tabular-nums">
                          {compatReport.compareModel.layerCount}L · h={compatReport.compareModel.hiddenDim}
                        </div>
                        <div className="text-[#94A3B8] tabular-nums">
                          {compatReport.compareModel.isMoE
                            ? `${compatReport.compareModel.expertsPerLayer}E × ${compatReport.compareModel.ffnDim}`
                            : `Dense ${compatReport.compareModel.ffnDim}`}
                          {' · '}
                          {compatReport.compareModel.dtype}
                        </div>
                      </div>
                    </div>

                    {/* Guidance Notes */}
                    <div className="space-y-1">
                      {compatReport.guidanceNotes.map((note, idx) => (
                        <div
                          key={idx}
                          className="text-[10px] text-[#CBD5E1] leading-snug flex items-start gap-1.5"
                        >
                          <ArrowRight className="w-3 h-3 text-text-muted shrink-0 mt-0.5" />
                          <span>{note}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })()}

              {/* Swap Confidence Score & Pre-Swap Latent Space Mismatch Report */}
              {swapConfidence && (() => {
                const cs = confidenceStyle(swapConfidence.confidenceLevel);
                return (
                  <div className={`p-3 rounded border ${cs.border} bg-[#0B0F17] space-y-2.5`}>
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="text-[10px] font-mono uppercase tracking-wider text-[#94A3B8]">
                          Heuristic Pre-Flight Compatibility Index (Unvalidated)
                        </div>
                        <div className="flex items-baseline gap-1.5 font-mono mt-0.5">
                          <span className={`text-2xl font-bold tabular-nums ${cs.text}`}>
                            {swapConfidence.swapConfidenceScore}
                          </span>
                          <span className="text-xs text-text-muted">/ 100</span>
                          {confidenceLoading && (
                            <span className="text-[9px] text-text-muted ml-1">probing…</span>
                          )}
                        </div>
                      </div>

                      <div className="flex flex-col items-end gap-1">
                        <span
                          className={`text-[9px] font-mono font-bold uppercase px-1.5 py-0.5 rounded border ${cs.text} ${cs.border} ${cs.bg}`}
                        >
                          {cs.label}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            if (typeof navigator !== 'undefined' && navigator.clipboard) {
                              void navigator.clipboard.writeText(
                                JSON.stringify(swapConfidence, null, 2),
                              );
                              setCopiedReport(true);
                              announce('Copied swap confidence JSON report to clipboard.', 'polite');
                              window.setTimeout(() => setCopiedReport(false), 1800);
                            }
                          }}
                          className="px-1.5 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[9px] font-mono text-[#CBD5E1] flex items-center gap-1 cursor-pointer"
                          title="Copy Swap Confidence JSON Report"
                        >
                          {copiedReport ? (
                            <Check className="w-2.5 h-2.5 text-[#34D399]" />
                          ) : (
                            <ClipboardCopy className="w-2.5 h-2.5" />
                          )}
                          <span>{copiedReport ? 'Copied' : 'Copy JSON'}</span>
                        </button>
                      </div>
                    </div>

                    <div className="w-full h-1.5 rounded-xs bg-[#1E293B] overflow-hidden">
                      <div
                        className={`h-full transition-all ${cs.bar}`}
                        style={{ width: `${swapConfidence.swapConfidenceScore}%` }}
                      />
                    </div>

                    <div className={`text-[11px] font-mono font-semibold leading-snug ${cs.text}`}>
                      {swapConfidence.preflightDecision}
                    </div>

                    <div
                      data-testid="swap-confidence-methodology-disclaimer"
                      className="px-2 py-1.5 rounded border border-[#F59E0B]/35 bg-[#1C160D] text-[10px] text-[#FDE68A] leading-snug"
                    >
                      {swapConfidence.methodologyDisclaimer}
                    </div>

                    {/* Structural vs Submatrix Probe Sub-Scores */}
                    <div className="grid grid-cols-2 gap-1.5 font-mono text-[10px] tabular-nums">
                      <div className="p-1.5 rounded bg-[#101521] border border-border-subtle flex items-center justify-between">
                        <span className="text-[#94A3B8]">Shape / Arch</span>
                        <span className="font-bold text-[#F8FAFC]">
                          {swapConfidence.structuralScore}/100
                        </span>
                      </div>
                      <div className="p-1.5 rounded bg-[#101521] border border-border-subtle flex items-center justify-between">
                        <span className="text-[#94A3B8]">Submatrix Probe</span>
                        <span className="font-bold text-[#D8B4FE]">
                          {swapConfidence.latentAlignmentScore}/100
                        </span>
                      </div>
                    </div>

                    {/* Live Latent Space Probe Telemetry */}
                    <div className="grid grid-cols-4 gap-1 font-mono text-[9px] tabular-nums">
                      <div className="p-1.5 rounded bg-[#101521] border border-border-subtle">
                        <div className="text-text-muted">Latent Cos</div>
                        <div className="text-[11px] font-bold text-[#22D3EE] mt-0.5">
                          {swapConfidence.latentMetrics.latentCosine.toFixed(2)}
                        </div>
                      </div>
                      <div className="p-1.5 rounded bg-[#101521] border border-border-subtle">
                        <div className="text-text-muted">Subspace</div>
                        <div className="text-[11px] font-bold text-[#F8FAFC] mt-0.5">
                          {swapConfidence.latentMetrics.residualSubspaceRetentionPct}%
                        </div>
                      </div>
                      <div className="p-1.5 rounded bg-[#101521] border border-border-subtle">
                        <div className="text-text-muted">Sign Match</div>
                        <div className="text-[11px] font-bold text-[#CBD5E1] mt-0.5">
                          {swapConfidence.latentMetrics.signAgreementPct}%
                        </div>
                      </div>
                      <div className="p-1.5 rounded bg-[#101521] border border-border-subtle">
                        <div className="text-text-muted">RMS Ratio</div>
                        <div className="text-[11px] font-bold text-[#F59E0B] mt-0.5">
                          {swapConfidence.latentMetrics.latentNormRatio.toFixed(2)}×
                        </div>
                      </div>
                    </div>

                    {/* Latent Space Mismatch Flags */}
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-[#94A3B8]">
                        <span>Latent Mismatch Flags</span>
                        <span className="tabular-nums">
                          {swapConfidence.criticalFlagCount > 0 && (
                            <span className="text-[#FDA4AF] mr-2">
                              {swapConfidence.criticalFlagCount} critical
                            </span>
                          )}
                          {swapConfidence.warningFlagCount > 0 && (
                            <span className="text-[#FDE68A]">
                              {swapConfidence.warningFlagCount} warn
                            </span>
                          )}
                          {swapConfidence.criticalFlagCount === 0 &&
                            swapConfidence.warningFlagCount === 0 && (
                              <span className="text-[#34D399]">0 risks</span>
                            )}
                        </span>
                      </div>

                      {swapConfidence.mismatchFlags.map((flag) => {
                        const isCrit = flag.severity === 'critical';
                        const isWarn = flag.severity === 'warning';
                        return (
                          <div
                            key={flag.id}
                            className={`p-2 rounded border space-y-1 ${
                              isCrit
                                ?'border-[#F43F5E]/50 bg-[#1B1016]'
                                : isWarn
                                  ? 'border-[#F59E0B]/40 bg-[#181510]'
                                  : 'border-[#10B981]/35 bg-[#0D1A18]'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-1.5 font-mono text-[10px]">
                              <span
                                className={`font-semibold flex items-center gap-1 ${
                                  isCrit
                                    ?'text-[#FDA4AF]'
                                    : isWarn
                                      ? 'text-[#FDE68A]'
                                      : 'text-[#6EE7B7]'
                                }`}
                              >
                                {isCrit ? (
                                  <ShieldAlert className="w-3 h-3 shrink-0" />
                                ) : isWarn ? (
                                  <AlertTriangle className="w-3 h-3 shrink-0" />
                                ) : (
                                  <Info className="w-3 h-3 shrink-0" />
                                )}
                                <span>{flag.title}</span>
                              </span>
                              <span
                                className={`text-[8px] uppercase px-1 py-0.5 rounded border shrink-0 ${
                                  isCrit
                                    ?'text-[#FDA4AF] border-[#F43F5E]/50'
                                    : isWarn
                                      ? 'text-[#FDE68A] border-[#F59E0B]/45'
                                      : 'text-[#6EE7B7] border-[#10B981]/45'
                                }`}
                              >
                                {flag.severity}
                              </span>
                            </div>
                            <div className="text-[10px] text-[#CBD5E1] leading-snug">
                              {flag.detail}
                            </div>
                            <div className="text-[9px] font-mono text-[#94A3B8] leading-snug">
                              Mitigation: {flag.mitigation}
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {/* Depth Anchor Confidence Strip */}
                    {swapConfidence.anchorLayers.length > 0 && (
                      <div className="space-y-1">
                        <div className="text-[9px] font-mono uppercase tracking-wider text-text-muted">
                          Anchor Depth Confidence (click layer to test)
                        </div>
                        <div className="grid grid-cols-4 gap-1 font-mono text-[9px] tabular-nums">
                          {swapConfidence.anchorLayers.slice(0, 4).map((anc) => (
                            <button
                              key={`${anc.targetLayerIndex}:${anc.compareLayerIndex}`}
                              type="button"
                              onClick={() => {
                                setCustomCompareLayer(anc.compareLayerIndex);
                                onSelectExpert(anc.targetLayerIndex, selectedExpert);
                              }}
                              className={`p-1.5 rounded border text-center cursor-pointer transition-colors ${
                                anc.targetLayerIndex === selectedLayer
                                  ? 'border-[#06B6D4] bg-[#141B29]'
                                  : 'border-control-border bg-[#101521] hover:border-control-border-hover'
                              }`}
                            >
                              <div className="text-[#94A3B8]">L{anc.targetLayerIndex}</div>
                              <div
                                className={`text-[11px] font-bold ${
                                  anc.riskLevel ==='low'
                                    ? 'text-[#34D399]'
                                    : anc.riskLevel === 'moderate'
                                      ? 'text-[#FDE68A]'
                                      : 'text-[#FDA4AF]'
                                }`}
                              >
                                {anc.confidenceScore}
                              </div>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })()}

              {/* 6-Factor Architecture Score Breakdown */}
              <div className="p-3 rounded border border-border-subtle bg-[#0B0F17] space-y-2">
                <div className="text-[10px] font-mono uppercase tracking-wider text-[#94A3B8]">
                  6-Factor Compatibility Breakdown
                </div>
                <div className="space-y-1.5 font-mono text-[10px]">
                  {[
                    {
                      label: 'Topology & SwiGLU',
                      val: activePairResult?.breakdown.topologyScore ?? compatReport.averageBreakdown.topologyScore,
                      max: 25,
                    },
                    {
                      label: 'Hidden Width (d_model)',
                      val: activePairResult?.breakdown.hiddenDimScore ?? compatReport.averageBreakdown.hiddenDimScore,
                      max: 25,
                    },
                    {
                      label: 'FFN / Expert Ratio',
                      val: activePairResult?.breakdown.ffnDimScore ?? compatReport.averageBreakdown.ffnDimScore,
                      max: 15,
                    },
                    {
                      label: 'Attention GQA & QK-Norm',
                      val: activePairResult?.breakdown.attentionScore ?? compatReport.averageBreakdown.attentionScore,
                      max: 15,
                    },
                    {
                      label: 'Quant / Dtype Parity',
                      val: activePairResult?.breakdown.precisionScore ?? compatReport.averageBreakdown.precisionScore,
                      max: 10,
                    },
                    {
                      label: 'Relative Depth Alignment',
                      val: activePairResult?.breakdown.depthAlignScore ?? compatReport.averageBreakdown.depthAlignScore,
                      max: 10,
                    },
                  ].map((item) => {
                    const pct = Math.max(0, Math.min(100, (item.val / item.max) * 100));
                    return (
                      <div key={item.label} className="space-y-0.5">
                        <div className="flex items-center justify-between text-[#CBD5E1]">
                          <span>{item.label}</span>
                          <span className="tabular-nums text-[#94A3B8]">
                            {item.val} / {item.max}
                          </span>
                        </div>
                        <div className="h-1.5 rounded-xs bg-[#1E293B] overflow-hidden">
                          <div
                            className={`h-full ${
                              pct >= 80
                                ?'bg-[#10B981]'
                                : pct >= 55
                                  ? 'bg-[#06B6D4]'
                                  : pct >= 35
                                    ? 'bg-[#F59E0B]'
                                    : 'bg-[#F43F5E]'
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Interactive Layer-Pair Inspector & Component Guide */}
              {activePairResult && (
                <div className="p-3 rounded border border-border-subtle bg-[#101521] space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-mono uppercase tracking-wider text-[#22D3EE]">
                      Layer Pair Safety Guide
                    </span>
                    <span className="text-xs font-mono font-bold tabular-nums text-[#F8FAFC]">
                      Score {activePairResult.architectureScore}/100
                    </span>
                  </div>

                  {/* Custom Pair Selector */}
                  <div className="grid grid-cols-2 gap-2 font-mono text-[10px]">
                    <label className="control-shell flex items-center justify-between bg-[#0B0F17] border rounded px-2 py-1">
                      <span className="text-text-muted">Active L</span>
                      <input
                        type="number"
                        min={0}
                        max={Math.max(0, compatReport.activeModel.layerCount - 1)}
                        value={activePairResult.targetLayerIndex}
                        onChange={(e) => {
                          const v = Number.parseInt(e.target.value, 10);
                          if (Number.isFinite(v)) {
                            const clamped = Math.max(
                              0,
                              Math.min(compatReport.activeModel.layerCount - 1, v),
                            );
                            onSelectExpert(clamped, selectedExpert);
                          }
                        }}
                        className="w-12 bg-transparent text-right text-[#F8FAFC] tabular-nums"
                      />
                    </label>
                    <label className="control-shell flex items-center justify-between bg-[#0B0F17] border rounded px-2 py-1">
                      <span className="text-text-muted">Compare L</span>
                      <input
                        type="number"
                        min={0}
                        max={Math.max(0, compatReport.compareModel.layerCount - 1)}
                        value={activePairResult.compareLayerIndex}
                        onChange={(e) => {
                          const v = Number.parseInt(e.target.value, 10);
                          if (Number.isFinite(v)) {
                            const clamped = Math.max(
                              0,
                              Math.min(compatReport.compareModel.layerCount - 1, v),
                            );
                            setCustomCompareLayer(clamped);
                          }
                        }}
                        className="w-12 bg-transparent text-right text-[#D8B4FE] tabular-nums"
                      />
                    </label>
                  </div>

                  {/* Component-by-Component Verdict */}
                  <div className="space-y-1.5">
                    {activePairResult.components.map((c) => {
                      const cs = verdictStyle(c.verdict);
                      return (
                        <div
                          key={c.component}
                          className="p-2 rounded bg-[#0B0F17] border border-border-subtle space-y-0.5"
                        >
                          <div className="flex items-center justify-between font-mono text-[10px]">
                            <span className="font-semibold text-[#E2E8F0]">{c.component}</span>
                            <span className={`uppercase px-1.5 py-0.5 rounded border text-[9px] ${cs.text} ${cs.border} ${cs.bg}`}>
                              {cs.shortLabel}
                            </span>
                          </div>
                          <div className="text-[10px] text-[#94A3B8] leading-snug">{c.note}</div>
                        </div>
                      );
                    })}
                  </div>

                  {!isReadOnly && activePairResult.verdict !== 'incompatible' && (
                    <button
                      type="button"
                      onClick={() =>
                        onJumpToMixer({
                          donorDemoId: compareDemoId,
                          donorLayerIndex: activePairResult.compareLayerIndex,
                          targetLayerIndex: activePairResult.targetLayerIndex,
                          targetExpertIndex: selectedExpert,
                          alignmentMethod:
                            activePairResult.recommendedBridge === 'coupled_svd_procrustes' ||
                            activePairResult.recommendedBridge === 'ties_sign_consensus' ||
                            activePairResult.recommendedBridge === 'salience_subspace_fold'
                              ? activePairResult.recommendedBridge
                              : 'coupled_svd_procrustes',
                          alpha: activePairResult.recommendedAlpha || 0.55,
                        })
                      }
                      className="w-full py-2 px-2.5 rounded bg-[#A855F7]/20 hover:bg-[#A855F7]/30 border border-[#A855F7]/50 text-[#E9D5FF] text-[11px] font-mono font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <GitMerge className="w-3.5 h-3.5" />
                      <span>
                        Open blk.{activePairResult.compareLayerIndex} → blk.{activePairResult.targetLayerIndex} in Mixer
                        {swapConfidence ? ` (Conf ${swapConfidence.swapConfidenceScore}/100)` : ''}
                      </span>
                    </button>
                  )}
                </div>
              )}

              {/* All-Layers Swap & Interpolation Guide */}
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-1 flex-wrap">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-[#94A3B8]">
                    Layer Swap Guide ({compatReport.layers.length}L)
                  </span>
                  <ToggleGroup ariaLabel="Filter layer compatibility verdicts" className="flex items-center gap-1 text-[9px] font-mono">
                    {(
                      [
                        { id: 'all', label: 'All' },
                        { id: 'direct_swap', label: `Swap (${compatReport.directSwapLayers})` },
                        { id: 'subspace_bridge', label: `Bridge (${compatReport.subspaceBridgeLayers})` },
                        { id: 'incompatible', label: `Unsafe (${compatReport.incompatibleLayers})` },
                      ] as const
                    ).map((f) => (
                      <ToggleChip
                        key={f.id}
                        pressed={compatFilter === f.id}
                        onClick={() => setCompatFilter(f.id)}
                        className={`px-1.5 py-0.5 rounded border cursor-pointer ${
                          compatFilter === f.id
                            ? 'bg-[#141B29] border-[#A855F7]/50 text-[#F8FAFC]'
                            : 'bg-[#0B0F17] border-control-border hover:border-control-border-hover text-[#94A3B8]'
                        }`}
                      >
                        {f.label}
                      </ToggleChip>
                    ))}
                  </ToggleGroup>
                </div>

                <div className="max-h-[220px] overflow-y-auto space-y-1 pr-0.5">
                  {filteredCompatLayers.map((layer) => {
                    const ls = verdictStyle(layer.verdict);
                    const isCurrent = layer.targetLayerIndex === selectedLayer;
                    return (
                      <button
                        key={layer.targetLayerIndex}
                        type="button"
                        onClick={() => {
                          setCustomCompareLayer(null);
                          onSelectExpert(layer.targetLayerIndex, selectedExpert);
                        }}
                        className={`w-full text-left px-2.5 py-1.5 rounded border font-mono text-[10px] flex items-center justify-between gap-2 cursor-pointer transition-colors ${
                          isCurrent
                            ? 'bg-[#141B29] border-[#06B6D4]/55'
                            : 'bg-[#0B0F17] border-control-border hover:border-control-border-hover'
                        }`}
                      >
                        <div className="flex items-center gap-1.5 tabular-nums">
                          {layer.verdict === 'direct_swap' ? (
                            <CheckCircle2 className="w-3 h-3 text-[#10B981] shrink-0" />
                          ) : layer.verdict === 'incompatible' ? (
                            <AlertTriangle className="w-3 h-3 text-[#F43F5E] shrink-0" />
                          ) : (
                            <GitCompareArrows className="w-3 h-3 text-[#A855F7] shrink-0" />
                          )}
                          <span className="text-[#F8FAFC] font-semibold">
                            blk.{layer.targetLayerIndex}
                          </span>
                          <span className="text-text-muted">↔</span>
                          <span className="text-[#D8B4FE]">blk.{layer.compareLayerIndex}</span>
                        </div>
                        <div className="flex items-center gap-2 tabular-nums">
                          <span className="text-[#CBD5E1] font-semibold">{layer.architectureScore}</span>
                          <span className={`text-[9px] uppercase px-1.5 py-0.5 rounded border ${ls.text} ${ls.border} ${ls.bg}`}>
                            {ls.shortLabel}
                          </span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </div>
      )}
      </TabPanel>
    </div>
  );
}
