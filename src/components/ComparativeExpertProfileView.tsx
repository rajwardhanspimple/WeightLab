import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  GitMerge,
  Link2,
  Link2Off,
  RefreshCw,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { StrategyDonorId } from '../core/expertStrategy';
import {
  ActivationOverlayChannel,
  ComparativeExpertProfileReport,
  ComparativeProfileVerdict,
} from '../core/expertProfile';
import { CrossArchAlignmentMethod, MoEArchitectureInfo } from '../core/moeEngine';
import { InlineAlert } from './InlineAlert';
import { useAnnounce } from './LiveAnnouncer';
import { ToggleChip, ToggleGroup } from './ui/ToggleChip';
import { AccessibleChartFrame } from './a11y/AccessibleChartFrame';
import { useChartKeyboardNav } from './a11y/useChartKeyboardNav';

interface ComparativeExpertProfileViewProps {
  moeArchitecture: MoEArchitectureInfo;
  selectedLayer: number;
  selectedExpert: number;
  donorDemoId: StrategyDonorId;
  onDonorDemoIdChange: (id: StrategyDonorId) => void;
  hasCustomDonor?: boolean;
  customDonorLabel?: string;
  editRevision: number;
  isReadOnly: boolean;
  compareMoeExpertProfiles: (options: {
    activeLayerIndex: number;
    activeExpertIndex: number;
    donorDemoId: StrategyDonorId;
    donorLayerIndex: number;
    donorSlotIndex: number;
  }) => Promise<ComparativeExpertProfileReport | null>;
  findBestProfileDonorSlot: (options: {
    activeLayerIndex: number;
    activeExpertIndex: number;
    donorDemoId: StrategyDonorId;
    donorLayerIndex: number;
  }) => Promise<{ bestSlotIndex: number; profileCosine: number; latentGapPercent: number } | null>;
  onSendToStrategy: (params: {
    donorDemoId: StrategyDonorId;
    donorLayerIndex: number;
    donorSlotIndex: number;
    targetLayerIndex: number;
    targetExpertIndex: number;
    gateRatio: number;
    upRatio: number;
    downRatio: number;
    rmsEnergyMatch: boolean;
    alignmentMethod: CrossArchAlignmentMethod;
  }) => void;
  onJumpToMixer: (params: {
    donorDemoId: StrategyDonorId;
    donorLayerIndex: number;
    donorSlotIndex: number;
    targetLayerIndex: number;
    targetExpertIndex: number;
    alignmentMethod: CrossArchAlignmentMethod;
    alpha: number;
  }) => void;
}

const PROFILE_DONOR_OPTIONS: { id: StrategyDonorId; label: string; tag: string }[] = [
  {
    id: 'inkling_26b_nvfp4',
    label: 'Inkling-2-Mini 26B · NVFP4',
    tag: 'Dense 32 Clusters · 5120d',
  },
  {
    id: 'bigllm_26b_stream',
    label: 'Inkling-2-Mini 26B · Q4_K_M',
    tag: 'Dense 32 Clusters · 5120d',
  },
  {
    id: 'deepseek_v4_1_flash_nvfp4',
    label: 'DeepSeek-V4.1-Flash · NVFP4 [Live HF]',
    tag: '40L MoE 384E+Sh · h=5120',
  },
  {
    id: 'kimi_k3_1_pro_nvfp4',
    label: 'Kimi-K3.1-Pro · NVFP4 [Live HF]',
    tag: '93L MoE 896E+Sh · h=7168',
  },
  {
    id: 'glm_5_3_nvfp4',
    label: 'GLM-5.3 · NVFP4 [Live HF]',
    tag: '78L MoE 256E+Sh · h=6144',
  },
  {
    id: 'qwen4_nvfp4',
    label: 'Qwen4-35B-A3B · NVFP4 [Live HF]',
    tag: '40L MoE 256E · h=2048',
  },
  {
    id: 'ergo_1_nvfp4',
    label: 'Amazon Ergo-1.0 · NVFP4 [Live HF]',
    tag: '64L MoE 256E · h=8192',
  },
  {
    id: 'qwen4_35b_a3b_coder_nvfp4',
    label: 'Qwen4-35B-A3B-Coder · NVFP4',
    tag: 'MoE 128E · 2048d',
  },
  {
    id: 'qwen4_35b_a3b_nvfp4',
    label: 'Qwen4-35B-A3B · NVFP4',
    tag: 'MoE 128E · Self Baseline',
  },
];

function verdictMeta(verdict: ComparativeProfileVerdict): {
  label: string;
  glyph: string;
  textClass: string;
  borderClass: string;
  bgClass: string;
} {
  if (verdict === 'aligned') {
    return {
      label: 'Aligned Activation Space',
      glyph: '●',
      textClass: 'text-status-nominal-bright',
      borderClass: 'border-status-nominal/45',
      bgClass: 'bg-status-nominal/10',
    };
  }
  if (verdict === 'gap_detected') {
    return {
      label: 'Latent Space Gaps Flagged',
      glyph: '▲',
      textClass: 'text-accent-amber',
      borderClass: 'border-accent-amber/45',
      bgClass: 'bg-accent-amber/10',
    };
  }
  if (verdict === 'threshold_mismatch') {
    return {
      label: 'Activation Threshold Mismatch',
      glyph: '▲',
      textClass: 'text-accent-amber',
      borderClass: 'border-accent-amber/50',
      bgClass: 'bg-accent-amber/12',
    };
  }
  return {
    label: 'Critical Latent & Threshold Divergence',
    glyph: '✖',
    textClass: 'text-status-hazard-soft',
    borderClass: 'border-status-hazard/55',
    bgClass: 'bg-status-hazard/12',
  };
}

export function ComparativeExpertProfileView({
  moeArchitecture,
  selectedLayer,
  selectedExpert,
  donorDemoId,
  onDonorDemoIdChange,
  hasCustomDonor = false,
  customDonorLabel,
  editRevision,
  isReadOnly,
  compareMoeExpertProfiles,
  findBestProfileDonorSlot,
  onSendToStrategy,
  onJumpToMixer,
}: ComparativeExpertProfileViewProps) {
  const announce = useAnnounce();
  const [syncLayer, setSyncLayer] = useState<boolean>(true);
  const [donorLayerInput, setDonorLayerInput] = useState<number>(selectedLayer);
  const [donorSlotIndex, setDonorSlotIndex] = useState<number>(0);
  const [channelMode, setChannelMode] = useState<ActivationOverlayChannel>('swiglu');
  const [showGapBands, setShowGapBands] = useState<boolean>(true);
  const [showThresholdLines, setShowThresholdLines] = useState<boolean>(true);
  const [hoveredProbeIdx, setHoveredProbeIdx] = useState<number | null>(null);
  const [focusedProbeIdx, setFocusedProbeIdx] = useState<number | null>(null);
  const [probeAnnouncement, setProbeAnnouncement] = useState('');

  const [report, setReport] = useState<ComparativeExpertProfileReport | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [matchingSlot, setMatchingSlot] = useState<boolean>(false);

  const probeCount = report?.probes.length ?? 48;
  const activeRovingProbeIdx = focusedProbeIdx ?? hoveredProbeIdx ?? 0;

  const announceProbeByIdx = useCallback(
    (idx: number) => {
      const p = report?.probes[idx];
      if (!p) return;
      const aVal =
        channelMode === 'swiglu'
          ? p.activeSwiGLU
          : channelMode === 'gate'
            ? p.activeGate
            : p.activeUp;
      const bVal =
        channelMode === 'swiglu'
          ? p.donorSwiGLU
          : channelMode === 'gate'
            ? p.donorGate
            : p.donorUp;
      const delta = bVal - aVal;
      setProbeAnnouncement(
        `Probe #${p.probeIndex}, ${p.regime}, Expert A ${aVal.toFixed(3)}, Expert B ${bVal.toFixed(3)}, delta ${delta >= 0 ? '+' : ''}${delta.toFixed(3)}${p.isLatentGap ? ', latent gap' : ''}`,
      );
    },
    [channelMode, report],
  );

  const { setItemRef: setProbeRef, handleKeyDown: handleProbeKeyDown } = useChartKeyboardNav({
    count: probeCount,
    activeIndex: activeRovingProbeIdx,
    orientation: 'horizontal',
    pageStep: 6,
    onIndexChange: (nextIdx) => {
      setFocusedProbeIdx(nextIdx);
      setHoveredProbeIdx(nextIdx);
      announceProbeByIdx(nextIdx);
    },
    onActivate: (idx) => {
      setHoveredProbeIdx(idx);
      announceProbeByIdx(idx);
    },
  });

  const effectiveDonorLayer = syncLayer ? selectedLayer : donorLayerInput;

  // Keep donor layer synced when syncLayer is enabled
  useEffect(() => {
    if (syncLayer) setDonorLayerInput(selectedLayer);
  }, [syncLayer, selectedLayer]);

  // Compute live comparative activation profile whenever expert pair or edits change
  useEffect(() => {
    let alive = true;
    setLoading(true);
    compareMoeExpertProfiles({
      activeLayerIndex: selectedLayer,
      activeExpertIndex: selectedExpert,
      donorDemoId,
      donorLayerIndex: effectiveDonorLayer,
      donorSlotIndex,
    })
      .then((res) => {
        if (!alive) return;
        setReport(res);
        if (res && donorSlotIndex >= res.donorSlotCount) {
          setDonorSlotIndex(Math.max(0, res.donorSlotCount - 1));
        }
        if (res) {
          announce(
            `Expert profile ready: ${verdictMeta(res.overallVerdict).label}, pattern cosine ${res.profileCosine.toFixed(3)}.`,
            { politeness: 'polite', throttleKey: 'comparative-profile', throttleMs: 600 },
          );
        }
      })
      .catch(() => {
        if (alive) setReport(null);
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [
    selectedLayer,
    selectedExpert,
    donorDemoId,
    effectiveDonorLayer,
    donorSlotIndex,
    editRevision,
    compareMoeExpertProfiles,
  ]);

  const handleFindBestSlot = async () => {
    setMatchingSlot(true);
    announce('Scanning donor slots for closest activation profile.', 'polite');
    try {
      const res = await findBestProfileDonorSlot({
        activeLayerIndex: selectedLayer,
        activeExpertIndex: selectedExpert,
        donorDemoId,
        donorLayerIndex: effectiveDonorLayer,
      });
      if (res) {
        setDonorSlotIndex(res.bestSlotIndex);
        announce(
          `Matched best donor slot ${res.bestSlotIndex} with cosine ${res.profileCosine.toFixed(3)}.`,
          'polite',
        );
      }
    } finally {
      setMatchingSlot(false);
    }
  };

  // Derive active chart series based on selected channelMode
  const chartData = useMemo(() => {
    if (!report) return null;
    const pts = report.probes.map((p) => {
      const a =
        channelMode === 'swiglu'
          ? p.activeSwiGLU
          : channelMode === 'gate'
            ? p.activeGate
            : p.activeUp;
      const b =
        channelMode === 'swiglu'
          ? p.donorSwiGLU
          : channelMode === 'gate'
            ? p.donorGate
            : p.donorUp;
      return { ...p, aVal: a, bVal: b, delta: a - b };
    });

    let yMax = 0.05;
    for (const p of pts) {
      if (p.aVal > yMax) yMax = p.aVal;
      if (p.bVal > yMax) yMax = p.bVal;
    }
    if (channelMode === 'swiglu') {
      yMax = Math.max(
        yMax,
        report.thresholdDiagnostic.activeThresholdTau * 1.15,
        report.thresholdDiagnostic.donorThresholdTau * 1.15,
      );
    } else if (channelMode === 'gate') {
      yMax = Math.max(
        yMax,
        report.thresholdDiagnostic.activeGateKnee * 1.15,
        report.thresholdDiagnostic.donorGateKnee * 1.15,
      );
    }
    yMax *= 1.08;

    return { pts, yMax };
  }, [report, channelMode]);

  const channelSummary = useMemo(() => {
    if (!report) return { aligned: 0, activeOnly: 0, donorOnly: 0, dormant: 0 };
    let aligned = 0;
    let activeOnly = 0;
    let donorOnly = 0;
    let dormant = 0;
    for (const c of report.channels) {
      if (c.state === 'aligned') aligned++;
      else if (c.state === 'active_only') activeOnly++;
      else if (c.state === 'donor_only') donorOnly++;
      else dormant++;
    }
    return { aligned, activeOnly, donorOnly, dormant };
  }, [report]);

  const activeHoverProbe =
    chartData && hoveredProbeIdx !== null ? chartData.pts[hoveredProbeIdx] ?? null : null;

  // SVG 1 geometry (Overlaid Activation Profile)
  const W = 420;
  const H = 176;
  const PAD_L = 34;
  const PAD_R = 14;
  const PAD_T = 14;
  const PAD_B = 24;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;

  const xForProbe = (idx: number) => PAD_L + (idx / 47) * plotW;
  const yForVal = (val: number, yMax: number) =>
    PAD_T + plotH - Math.max(0, Math.min(1, val / Math.max(1e-6, yMax))) * plotH;

  // SVG 2 geometry (Threshold Survival Curve)
  const TW = 420;
  const TH = 118;
  const TPAD_L = 34;
  const TPAD_R = 14;
  const TPAD_T = 12;
  const TPAD_B = 22;
  const tPlotW = TW - TPAD_L - TPAD_R;
  const tPlotH = TH - TPAD_T - TPAD_B;

  const maxLayer =
    moeArchitecture.layers[moeArchitecture.layers.length - 1]?.layerIndex ??
    Math.max(0, moeArchitecture.layerCount - 1);
  const donorMaxSlot = Math.max(0, (report?.donorSlotCount ?? 32) - 1);

  const donorOptions = useMemo(() => {
    if (!hasCustomDonor) return PROFILE_DONOR_OPTIONS;
    return [
      {
        id: 'custom_donor' as StrategyDonorId,
        label: `Loaded Local Donor · ${customDonorLabel ?? 'Compare Checkpoint'}`,
        tag: 'Local Disk / Custom',
      },
      ...PROFILE_DONOR_OPTIONS,
    ];
  }, [hasCustomDonor, customDonorLabel]);

  const verdict = report ? verdictMeta(report.overallVerdict) : null;

  return (
    <div className="space-y-3" data-testid="comparative-expert-profile">
      {/* Dual Expert Selector Card */}
      <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-text-bright">
            <Activity className="w-3.5 h-3.5 text-accent-cyan-bright" aria-hidden="true" />
            <span>Comparative Expert Profile</span>
          </span>
          <span className="text-[11px] font-mono text-text-muted tabular-nums">
            {loading ? 'Probing…' : '48 Probes · 64 Ch'}
          </span>
        </div>

        {/* Expert A (Active Qwen) Summary Row */}
        <div className="px-2.5 py-1.5 rounded border border-accent-cyan/30 bg-surface-deep flex items-center justify-between text-[11px] font-mono">
          <div className="flex items-center gap-1.5 min-w-0">
            <span className="w-2 h-2 rounded-xs bg-accent-cyan-bright shrink-0" aria-hidden="true" />
            <span className="text-accent-cyan-bright font-semibold shrink-0">Expert A</span>
            <span className="text-text-primary truncate">
              {report?.activeArch ?? 'qwen4moe'} · blk.{selectedLayer} · E{selectedExpert}
            </span>
          </div>
          <span className="text-[10px] text-text-muted shrink-0 tabular-nums">
            {report ? `${report.activeHiddenDim}d · ${report.activeDtype}` : 'Active'}
            {report?.activeModified ? ' · Edited' : ''}
          </span>
        </div>

        {/* Expert B (Comparison Donor Model) Controls */}
        <div className="space-y-2">
          <label className="block space-y-1">
            <span className="flex items-center gap-1.5 text-[11px] font-mono text-accent-violet-soft">
              <span className="w-2 h-2 rounded-xs bg-accent-violet-soft shrink-0" aria-hidden="true" />
              <span>Expert B (Comparison Model)</span>
            </span>
            <select
              aria-label="Comparison donor model for expert profile"
              value={donorDemoId}
              onChange={(e) => onDonorDemoIdChange(e.target.value as StrategyDonorId)}
              className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2.5 py-1.5 text-xs font-mono text-text-bright focus:border-accent-violet"
            >
              {donorOptions.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label} ({opt.tag})
                </option>
              ))}
            </select>
          </label>

          <div className="grid grid-cols-12 gap-1.5 items-end">
            <label className="col-span-4 space-y-1">
              <span className="text-[10px] font-mono text-text-muted">Donor Blk</span>
              <input
                type="number"
                aria-label="Donor block index"
                min={0}
                max={maxLayer}
                disabled={syncLayer}
                value={effectiveDonorLayer}
                onChange={(e) => {
                  const v = Number.parseInt(e.target.value, 10);
                  if (Number.isFinite(v)) setDonorLayerInput(Math.max(0, Math.min(maxLayer, v)));
                }}
                className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright disabled:opacity-55 tabular-nums"
              />
            </label>

            <label className="col-span-4 space-y-1">
              <span className="text-[10px] font-mono text-text-muted">
                {report?.donorIsDenseCluster ? `Cluster (0–${donorMaxSlot})` : `Expert (0–${donorMaxSlot})`}
              </span>
              <input
                type="number"
                aria-label="Donor cluster or expert index"
                min={0}
                max={donorMaxSlot}
                value={donorSlotIndex}
                onChange={(e) => {
                  const v = Number.parseInt(e.target.value, 10);
                  if (Number.isFinite(v)) setDonorSlotIndex(Math.max(0, Math.min(donorMaxSlot, v)));
                }}
                className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright tabular-nums"
              />
            </label>

            <div className="col-span-4 flex items-center gap-1">
              <ToggleChip
                pressed={syncLayer}
                onClick={() => setSyncLayer((s) => !s)}
                title={syncLayer ? 'Donor block locked to active layer' : 'Donor block unlocked'}
                className={`px-2 py-1 rounded border text-[11px] font-mono flex items-center justify-center gap-1 cursor-pointer transition-colors ${
                  syncLayer
                    ? 'bg-accent-cyan/15 border-accent-cyan/45 text-accent-cyan-bright'
                    : 'bg-surface-elevated border-control-border hover:border-control-border-hover text-text-muted hover:text-text-bright'
                }`}
              >
                {syncLayer ? <Link2 className="w-3 h-3" aria-hidden="true" /> : <Link2Off className="w-3 h-3" aria-hidden="true" />}
                <span>Sync</span>
              </ToggleChip>
              <button
                type="button"
                disabled={matchingSlot || loading}
                onClick={() => void handleFindBestSlot()}
                title="Scan donor clusters/experts to snap to closest activation envelope"
                className="flex-1 px-2 py-1 rounded border border-accent-violet/45 bg-accent-violet/15 hover:bg-accent-violet/25 text-[11px] font-mono text-accent-violet-soft disabled:opacity-45 cursor-pointer whitespace-nowrap"
              >
                {matchingSlot ? '…' : 'Best'}
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Empty / Loading State */}
      {!report && (
        <InlineAlert
          severity="info"
          announceMode="none"
          className="p-4 border-border-subtle bg-surface-deep text-xs font-mono text-text-muted flex items-center justify-center gap-2"
        >
          <RefreshCw className="w-3.5 h-3.5 animate-spin text-accent-cyan-bright" aria-hidden="true" />
          <span>Decoding NVFP4 SwiGLU projections & running 48-probe sweep…</span>
        </InlineAlert>
      )}

      {report && chartData && verdict && (
        <>
          {/* Verdict Banner + 4-Column Telemetry Strip */}
          <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2.5">
            <div className={`px-2.5 py-1.5 rounded border flex items-center justify-between text-[11px] font-mono ${verdict.borderClass} ${verdict.bgClass}`}>
              <span className={`font-semibold ${verdict.textClass}`}>
                {verdict.glyph} {verdict.label}
              </span>
              <span className="text-text-on-tint tabular-nums">
                blk.{report.activeLayerIndex}·E{report.activeExpertIndex} ↔ blk.{report.donorLayerIndex}·
                {report.donorIsDenseCluster ? `C${report.donorSlotIndex}` : `E${report.donorSlotIndex}`}
              </span>
            </div>

            <div className="grid grid-cols-4 gap-2 text-center font-mono">
              <div className="p-1.5 rounded border border-border-subtle bg-surface">
                <div className="text-[10px] text-text-muted">Pattern Cos</div>
                <div className="text-xs font-semibold text-text-bright tabular-nums mt-0.5">
                  {report.profileCosine.toFixed(3)}
                </div>
              </div>
              <div className="p-1.5 rounded border border-border-subtle bg-surface">
                <div className="text-[10px] text-text-muted">Latent Gaps</div>
                <div
                  className={`text-xs font-semibold tabular-nums mt-0.5 ${
                    report.latentGapPercent >= 25
                      ?'text-status-hazard-soft'
                      : report.latentGapPercent >= 12
                        ? 'text-accent-amber'
                        : 'text-status-nominal-bright'
                  }`}
                >
                  {report.latentGapPercent.toFixed(0)}%
                </div>
              </div>
              <div className="p-1.5 rounded border border-border-subtle bg-surface">
                <div className="text-[10px] text-text-muted">Thresh Ratio</div>
                <div
                  className={`text-xs font-semibold tabular-nums mt-0.5 ${
                    report.thresholdDiagnostic.status ==='severe_mismatch'
                      ? 'text-status-hazard-soft'
                      : report.thresholdDiagnostic.status === 'moderate_drift'
                        ? 'text-accent-amber'
                        : 'text-status-nominal-bright'
                  }`}
                >
                  {report.thresholdDiagnostic.thresholdRatio.toFixed(2)}×
                </div>
              </div>
              <div className="p-1.5 rounded border border-border-subtle bg-surface">
                <div className="text-[10px] text-text-muted">Peak Ratio</div>
                <div className="text-xs font-semibold text-text-primary tabular-nums mt-0.5">
                  {report.thresholdDiagnostic.peakEnergyRatio.toFixed(2)}×
                </div>
              </div>
            </div>
          </div>

          {/* CHART 1: Overlaid Activation Pattern SVG (with Latent Gap Bands & Thresholds) */}
          <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <ToggleGroup
                ariaLabel="Activation overlay channel"
                className="flex items-center gap-1 bg-surface-elevated p-0.5 rounded border border-border-subtle"
              >
                {(
                  [
                    { id: 'swiglu', label: 'SwiGLU' },
                    { id: 'gate', label: 'SiLU Gate' },
                    { id: 'up', label: 'Up Proj' },
                  ] as const
                ).map((ch) => (
                  <ToggleChip
                    key={ch.id}
                    pressed={channelMode === ch.id}
                    onClick={() => setChannelMode(ch.id)}
                    className={`px-2 py-0.5 rounded border text-[10px] font-mono cursor-pointer ${
                      channelMode === ch.id
                        ? 'bg-accent-cyan/20 border-transparent text-accent-cyan-bright font-semibold'
                        : 'bg-transparent border-transparent text-text-muted hover:text-text-bright'
                    }`}
                  >
                    {ch.label}
                  </ToggleChip>
                ))}
              </ToggleGroup>

              <ToggleGroup ariaLabel="Chart overlay indicators" className="flex items-center gap-1.5 text-[10px] font-mono">
                <ToggleChip
                  pressed={showGapBands}
                  onClick={() => setShowGapBands((v) => !v)}
                  className={`px-1.5 py-0.5 rounded border cursor-pointer ${
                    showGapBands
                      ? 'border-accent-amber/50 bg-accent-amber/15 text-accent-amber-soft'
                      : 'border-control-border hover:border-control-border-hover bg-surface-elevated text-text-muted'
                  }`}
                >
                  Gaps
                </ToggleChip>
                <ToggleChip
                  pressed={showThresholdLines}
                  onClick={() => setShowThresholdLines((v) => !v)}
                  className={`px-1.5 py-0.5 rounded border cursor-pointer ${
                    showThresholdLines
                      ? 'border-accent-cyan/50 bg-accent-cyan/15 text-accent-cyan-soft'
                      : 'border-control-border hover:border-control-border-hover bg-surface-elevated text-text-muted'
                  }`}
                >
                  τ Lines
                </ToggleChip>
              </ToggleGroup>
            </div>

            <div
              data-testid="profile-methodology-note"
              className="px-2 py-1.5 rounded border border-accent-cyan/30 bg-surface-cyan text-[10px] text-accent-cyan-soft leading-snug"
            >
              <strong className="font-mono uppercase tracking-wider text-accent-cyan-bright">Synthetic Harmonic Norm Sweep (48 Probes · 64×48 Submatrix):</strong>{' '}
              Probes #0–#47 are deterministic sinusoidal vectors sweeping input RMS norm ∥x∥ from 0.45 to 2.35 to test SiLU gate knee response—not tokenized NLP task regimes.
            </div>

            <div className="rounded border border-border-subtle bg-obsidian p-1">
              <AccessibleChartFrame announcement={probeAnnouncement}>
              <svg
                viewBox={`0 0 ${W} ${H}`}
                className="w-full h-auto block cursor-crosshair"
                role="group"
                aria-label="Overlaid dual-expert SwiGLU activation profile with latent space gap bands and activation thresholds. Use Left and Right arrow keys to inspect probes."
                onMouseLeave={() => {
                  if (focusedProbeIdx === null) setHoveredProbeIdx(null);
                }}
              >
                {/* Horizontal gridlines & Y ticks */}
                {[0, 0.33, 0.66, 1].map((frac, idx) => {
                  const y = PAD_T + plotH * (1 - frac);
                  const val = chartData.yMax * frac;
                  return (
                    <g key={`gy_${idx}`}>
                      <line
                        x1={PAD_L}
                        y1={y}
                        x2={W - PAD_R}
                        y2={y}
                        stroke="#1E293B"
                        strokeWidth="0.75"
                        strokeDasharray={idx === 0 ? undefined : '2 3'}
                      />
                      <text
                        x={PAD_L - 4}
                        y={y + 3}
                        fill="var(--color-text-muted)"
                        fontSize="7"
                        fontFamily="monospace"
                        textAnchor="end"
                      >
                        {val.toFixed(2)}
                      </text>
                    </g>
                  );
                })}

                {/* Shaded Latent Space Gap Bands */}
                {showGapBands &&
                  report.gapRegions.map((reg) => {
                    const x1 = xForProbe(reg.startIdx) - 3;
                    const x2 = xForProbe(reg.endIdx) + 3;
                    return (
                      <rect
                        key={reg.id}
                        x={Math.max(PAD_L, x1)}
                        y={PAD_T}
                        width={Math.max(5, Math.min(W - PAD_R, x2) - Math.max(PAD_L, x1))}
                        height={plotH}
                        fill={reg.severity === 'high' ? '#F43F5E' : '#F59E0B'}
                        fillOpacity={reg.severity === 'high' ? 0.14 : 0.11}
                      />
                    );
                  })}

                {/* Area Fills under Active (Cyan) & Donor (Violet) Curves */}
                <path
                  d={`M ${xForProbe(0)} ${PAD_T + plotH} ${chartData.pts
                    .map((p, i) => `L ${xForProbe(i).toFixed(1)} ${yForVal(p.aVal, chartData.yMax).toFixed(1)}`)
                    .join(' ')} L ${xForProbe(47)} ${PAD_T + plotH} Z`}
                  fill="#22D3EE"
                  fillOpacity="0.11"
                />
                <path
                  d={`M ${xForProbe(0)} ${PAD_T + plotH} ${chartData.pts
                    .map((p, i) => `L ${xForProbe(i).toFixed(1)} ${yForVal(p.bVal, chartData.yMax).toFixed(1)}`)
                    .join(' ')} L ${xForProbe(47)} ${PAD_T + plotH} Z`}
                  fill="#C084FC"
                  fillOpacity="0.11"
                />

                {/* Overlaid Polylines: Active Qwen (Cyan) vs Donor Inkling (Violet) */}
                <polyline
                  fill="none"
                  stroke="#22D3EE"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                  points={chartData.pts
                    .map((p, i) => `${xForProbe(i).toFixed(1)},${yForVal(p.aVal, chartData.yMax).toFixed(1)}`)
                    .join(' ')}
                />
                <polyline
                  fill="none"
                  stroke="#C084FC"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                  points={chartData.pts
                    .map((p, i) => `${xForProbe(i).toFixed(1)},${yForVal(p.bVal, chartData.yMax).toFixed(1)}`)
                    .join(' ')}
                />

                {/* Activation Threshold Dashed Reference Lines (τA & τB) */}
                {showThresholdLines && channelMode !== 'up' && (
                  <>
                    {(() => {
                      const tauA =
                        channelMode === 'swiglu'
                          ? report.thresholdDiagnostic.activeThresholdTau
                          : report.thresholdDiagnostic.activeGateKnee;
                      const tauB =
                        channelMode === 'swiglu'
                          ? report.thresholdDiagnostic.donorThresholdTau
                          : report.thresholdDiagnostic.donorGateKnee;
                      const yA = yForVal(tauA, chartData.yMax);
                      const yB = yForVal(tauB, chartData.yMax);
                      return (
                        <g>
                          <line
                            x1={PAD_L}
                            y1={yA}
                            x2={W - PAD_R}
                            y2={yA}
                            stroke="#22D3EE"
                            strokeWidth="1"
                            strokeDasharray="4 3"
                            strokeOpacity="0.85"
                          />
                          <text
                            x={PAD_L + 4}
                            y={Math.max(PAD_T + 9, yA - 3)}
                            fill="#22D3EE"
                            fontSize="7"
                            fontFamily="monospace"
                            textAnchor="start"
                          >
                            τA {tauA.toFixed(2)}
                          </text>

                          <line
                            x1={PAD_L}
                            y1={yB}
                            x2={W - PAD_R}
                            y2={yB}
                            stroke="#C084FC"
                            strokeWidth="1"
                            strokeDasharray="4 3"
                            strokeOpacity="0.85"
                          />
                          <text
                            x={W - PAD_R - 2}
                            y={Math.max(PAD_T + 9, yB - 3)}
                            fill="#D8B4FE"
                            fontSize="7"
                            fontFamily="monospace"
                            textAnchor="end"
                          >
                            τB {tauB.toFixed(2)}
                          </text>
                        </g>
                      );
                    })()}
                  </>
                )}

                {/* Harmonic Stimulus Norm Labels along X Axis */}
                {[
                  { idx: 3, label: '∥x∥=0.59' },
                  { idx: 11, label: '∥x∥=0.91' },
                  { idx: 19, label: '∥x∥=1.24' },
                  { idx: 27, label: '∥x∥=1.56' },
                  { idx: 35, label: '∥x∥=1.88' },
                  { idx: 44, label: '∥x∥=2.21' },
                ].map((r) => (
                  <text
                    key={r.label}
                    x={xForProbe(r.idx)}
                    y={H - 6}
                    fill="var(--color-text-muted)"
                    fontSize="7"
                    fontFamily="monospace"
                    textAnchor="middle"
                  >
                    {r.label}
                  </text>
                ))}

                {/* Interactive Hover Crosshair */}
                {activeHoverProbe && (
                  <g>
                    <line
                      x1={xForProbe(activeHoverProbe.probeIndex)}
                      y1={PAD_T}
                      x2={xForProbe(activeHoverProbe.probeIndex)}
                      y2={PAD_T + plotH}
                      stroke="#E2E8F0"
                      strokeWidth="0.9"
                      strokeDasharray="2 2"
                    />
                    <circle
                      cx={xForProbe(activeHoverProbe.probeIndex)}
                      cy={yForVal(activeHoverProbe.aVal, chartData.yMax)}
                      r="3"
                      fill="#22D3EE"
                      stroke="#070A11"
                      strokeWidth="1"
                    />
                    <circle
                      cx={xForProbe(activeHoverProbe.probeIndex)}
                      cy={yForVal(activeHoverProbe.bVal, chartData.yMax)}
                      r="3"
                      fill="#C084FC"
                      stroke="#070A11"
                      strokeWidth="1"
                    />
                  </g>
                )}

                {/* Interactive Probe Hit Columns for All 48 Probes */}
                {chartData.pts.map((p, idx) => {
                  const isFocused = focusedProbeIdx === idx;
                  const isSelected = hoveredProbeIdx === idx;
                  return (
                    <rect
                      key={`hit_${idx}`}
                      ref={setProbeRef(idx)}
                      role="button"
                      tabIndex={idx === activeRovingProbeIdx ? 0 : -1}
                      aria-label={`Probe #${p.probeIndex}, ${p.regime}, Expert A ${p.aVal.toFixed(3)}, Expert B ${p.bVal.toFixed(3)}, delta ${p.delta >= 0 ? '+' : ''}${p.delta.toFixed(3)}${p.isLatentGap ? ', latent gap' : ''}`}
                      aria-pressed={isSelected}
                      x={xForProbe(idx) - plotW / 96}
                      y={PAD_T}
                      width={plotW / 48 + 1}
                      height={plotH}
                      fill={isFocused ? 'rgba(34, 211, 238, 0.14)' : 'transparent'}
                      stroke={isFocused ? '#F8FAFC' : 'none'}
                      strokeWidth={isFocused ? 1.1 : 0}
                      className="cursor-pointer focus:outline-none"
                      onFocus={() => {
                        setFocusedProbeIdx(idx);
                        setHoveredProbeIdx(idx);
                        announceProbeByIdx(idx);
                      }}
                      onBlur={() => setFocusedProbeIdx((cur) => (cur === idx ? null : cur))}
                      onKeyDown={(e) => handleProbeKeyDown(e, idx, true)}
                      onMouseEnter={() => setHoveredProbeIdx(idx)}
                      onClick={() => {
                        setHoveredProbeIdx(idx);
                        announceProbeByIdx(idx);
                        announce(
                          `Probe ${p.probeIndex}, ${p.regime}: Expert A ${p.aVal.toFixed(3)}, Expert B ${p.bVal.toFixed(3)}, delta ${p.delta >= 0 ? '+' : ''}${p.delta.toFixed(3)}.`,
                          { politeness: 'polite', throttleKey: 'probe-telemetry', throttleMs: 400 },
                        );
                      }}
                    />
                  );
                })}
              </svg>
              </AccessibleChartFrame>
            </div>

            {/* Compact Live Crosshair / Legend Telemetry Line */}
            <div className="flex items-center justify-between gap-2 text-[10px] font-mono tabular-nums text-text-muted">
              {activeHoverProbe ? (
                <>
                  <span className="truncate text-text-primary">
                    P#{activeHoverProbe.probeIndex} · {activeHoverProbe.regime}
                  </span>
                  <span className="shrink-0">
                    <span className="text-accent-cyan-bright">A {activeHoverProbe.aVal.toFixed(3)}</span>
                    <span className="mx-1 text-text-muted" aria-hidden="true">·</span>
                    <span className="text-accent-violet-soft">B {activeHoverProbe.bVal.toFixed(3)}</span>
                    <span className="mx-1 text-text-muted" aria-hidden="true">·</span>
                    <span className={activeHoverProbe.isLatentGap ? 'text-accent-amber' : 'text-status-nominal-bright'}>
                      Δ {activeHoverProbe.delta >= 0 ? '+' : ''}
                      {activeHoverProbe.delta.toFixed(3)}
                    </span>
                  </span>
                </>
              ) : (
                <>
                  <span>
                    <span className="text-accent-cyan-bright">━ Expert A (Active)</span>
                    <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
                    <span className="text-accent-violet-soft">━ Expert B (Donor)</span>
                  </span>
                  <span className="text-accent-amber">■ Shaded = Latent Gap</span>
                </>
              )}
            </div>
          </div>

          {/* CHART 2: Activation Threshold Survival Curve (Firing Knee Mismatch) */}
          <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-text-primary font-semibold">Activation Threshold & Sparsity Profile</span>
              <span className="text-[10px] text-text-muted tabular-nums">
                Sparsity A {report.thresholdDiagnostic.activeSparsityPct.toFixed(0)}% · B{' '}
                {report.thresholdDiagnostic.donorSparsityPct.toFixed(0)}%
              </span>
            </div>

            <div className="rounded border border-border-subtle bg-obsidian p-1">
              <svg
                viewBox={`0 0 ${TW} ${TH}`}
                className="w-full h-auto block"
                role="img"
                aria-label="Activation threshold survival curves comparing active and donor expert firing knees"
              >
                {[0, 50, 100].map((pct) => {
                  const y = TPAD_T + tPlotH * (1 - pct / 100);
                  return (
                    <g key={`ty_${pct}`}>
                      <line
                        x1={TPAD_L}
                        y1={y}
                        x2={TW - TPAD_R}
                        y2={y}
                        stroke="#1E293B"
                        strokeWidth="0.75"
                        strokeDasharray={pct === 0 ? undefined : '2 3'}
                      />
                      <text
                        x={TPAD_L - 4}
                        y={y + 3}
                        fill="var(--color-text-muted)"
                        fontSize="7"
                        fontFamily="monospace"
                        textAnchor="end"
                      >
                        {pct}%
                      </text>
                    </g>
                  );
                })}

                {(() => {
                  const maxTau = Math.max(
                    0.05,
                    report.thresholdCurve[report.thresholdCurve.length - 1]?.threshold ?? 0.5,
                  );
                  const xTau = (t: number) =>
                    TPAD_L + Math.max(0, Math.min(1, t / maxTau)) * tPlotW;
                  const yPct = (pct: number) =>
                    TPAD_T + tPlotH * (1 - Math.max(0, Math.min(100, pct)) / 100);

                  const xA = xTau(report.thresholdDiagnostic.activeThresholdTau);
                  const xB = xTau(report.thresholdDiagnostic.donorThresholdTau);

                  return (
                    <>
                      {/* Shaded Horizontal Threshold Drift Band between τA and τB */}
                      {Math.abs(xB - xA) > 2 && (
                        <rect
                          x={Math.min(xA, xB)}
                          y={TPAD_T}
                          width={Math.abs(xB - xA)}
                          height={tPlotH}
                          fill={
                            report.thresholdDiagnostic.status === 'severe_mismatch'
                              ? '#F43F5E'
                              : '#F59E0B'
                          }
                          fillOpacity="0.16"
                        />
                      )}

                      {/* Active Qwen Survival Curve */}
                      <polyline
                        fill="none"
                        stroke="#22D3EE"
                        strokeWidth="1.7"
                        points={report.thresholdCurve
                          .map((pt) => `${xTau(pt.threshold).toFixed(1)},${yPct(pt.activeSurvivalPct).toFixed(1)}`)
                          .join(' ')}
                      />

                      {/* Donor Inkling Survival Curve */}
                      <polyline
                        fill="none"
                        stroke="#C084FC"
                        strokeWidth="1.7"
                        points={report.thresholdCurve
                          .map((pt) => `${xTau(pt.threshold).toFixed(1)},${yPct(pt.donorSurvivalPct).toFixed(1)}`)
                          .join(' ')}
                      />

                      {/* Vertical Firing-Knee Markers */}
                      <line
                        x1={xA}
                        y1={TPAD_T}
                        x2={xA}
                        y2={TPAD_T + tPlotH}
                        stroke="#22D3EE"
                        strokeWidth="1"
                        strokeDasharray="3 2"
                      />
                      <line
                        x1={xB}
                        y1={TPAD_T}
                        x2={xB}
                        y2={TPAD_T + tPlotH}
                        stroke="#C084FC"
                        strokeWidth="1"
                        strokeDasharray="3 2"
                      />

                      <text x={TPAD_L} y={TH - 5} fill="var(--color-text-muted)" fontSize="7" fontFamily="monospace">
                        τ = 0.00
                      </text>
                      <text
                        x={TPAD_L + tPlotW * 0.5}
                        y={TH - 5}
                        fill="#94A3B8"
                        fontSize="7"
                        fontFamily="monospace"
                        textAnchor="middle"
                      >
                        Δτ = {report.thresholdDiagnostic.thresholdDelta.toFixed(3)} ({report.thresholdDiagnostic.thresholdRatio.toFixed(2)}×)
                      </text>
                      <text
                        x={TW - TPAD_R}
                        y={TH - 5}
                        fill="var(--color-text-muted)"
                        fontSize="7"
                        fontFamily="monospace"
                        textAnchor="end"
                      >
                        {maxTau.toFixed(2)}
                      </text>
                    </>
                  );
                })()}
              </svg>
            </div>

            <p className="text-[11px] text-text-on-tint leading-relaxed">
              {report.thresholdDiagnostic.explanation}
            </p>
          </div>

          {/* 64 Coupled SwiGLU Channel Blind-Spot Strip */}
          <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-text-primary font-semibold">64-Channel Latent Blind-Spot Map</span>
              <span className="text-[10px] text-text-muted tabular-nums">
                Ch Cos {report.channelCosine.toFixed(3)}
              </span>
            </div>

            <div className="space-y-1">
              {/* Top Row: Expert A channels */}
              <div className="flex items-center gap-1.5">
                <span className="w-8 text-[9px] font-mono text-accent-cyan-bright shrink-0">Exp A</span>
                <div className="flex-1 grid grid-cols-[repeat(32,minmax(0,1fr))] gap-[1.5px]">
                  {report.channels.slice(0, 64).map((ch) => {
                    const norm = Math.min(1, ch.activeRms / Math.max(0.01, report.maxActivation * 1.4));
                    return (
                      <div
                        key={`cha_${ch.channelIndex}`}
                        title={`Ch #${ch.channelIndex} · A RMS ${ch.activeRms.toFixed(3)} vs B RMS ${ch.donorRms.toFixed(3)} (${ch.state})`}
                        className="h-2.5 rounded-[1px]"
                        style={{
                          backgroundColor:
                            ch.state === 'active_only'
                              ? '#22D3EE'
                              : ch.state === 'aligned'
                                ? '#10B981'
                                : '#1E293B',
                          opacity: Math.max(0.25, norm),
                        }}
                      />
                    );
                  })}
                </div>
              </div>

              {/* Bottom Row: Expert B channels */}
              <div className="flex items-center gap-1.5">
                <span className="w-8 text-[9px] font-mono text-accent-violet-soft shrink-0">Exp B</span>
                <div className="flex-1 grid grid-cols-[repeat(32,minmax(0,1fr))] gap-[1.5px]">
                  {report.channels.slice(0, 64).map((ch) => {
                    const norm = Math.min(1, ch.donorRms / Math.max(0.01, report.maxActivation * 1.4));
                    return (
                      <div
                        key={`chb_${ch.channelIndex}`}
                        title={`Ch #${ch.channelIndex} · B RMS ${ch.donorRms.toFixed(3)} vs A RMS ${ch.activeRms.toFixed(3)} (${ch.state})`}
                        className="h-2.5 rounded-[1px]"
                        style={{
                          backgroundColor:
                            ch.state === 'donor_only'
                              ? '#C084FC'
                              : ch.state === 'aligned'
                                ? '#10B981'
                                : '#1E293B',
                          opacity: Math.max(0.25, norm),
                        }}
                      />
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between text-[10px] font-mono text-text-muted tabular-nums pt-0.5">
              <span className="text-status-nominal-bright">{channelSummary.aligned} aligned</span>
              <span className="text-accent-cyan-bright">{channelSummary.activeOnly} A-only</span>
              <span className="text-accent-violet-soft">{channelSummary.donorOnly} B-only</span>
              <span className="text-text-muted">{channelSummary.dormant} dormant</span>
            </div>
          </div>

          {/* Detected Latent Space Gap Regions + Direct Remediation CTA */}
          <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2.5">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-text-primary font-semibold">
                Detected Latent Gaps ({report.gapRegions.length})
              </span>
              <span className="text-[10px] text-text-muted tabular-nums">
                Suggested G/U/D: {Math.round(report.recommendedRatios.gate * 100)}/
                {Math.round(report.recommendedRatios.up * 100)}/
                {Math.round(report.recommendedRatios.down * 100)}%
              </span>
            </div>

            {report.gapRegions.length === 0 ? (
              <div className="px-2.5 py-2 rounded border border-status-nominal/35 bg-status-nominal/10 flex items-center gap-2 text-[11px] text-status-nominal-soft">
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>No significant latent space blind spots detected across the 48 probe manifold.</span>
              </div>
            ) : (
              <div className="space-y-1.5 max-h-36 overflow-y-auto pr-0.5">
                {report.gapRegions.slice(0, 5).map((reg) => (
                  <div
                    key={reg.id}
                    className={`px-2.5 py-1.5 rounded border text-[11px] space-y-0.5 ${
                      reg.severity ==='high'
                        ? 'border-status-hazard/40 bg-status-hazard/8 text-status-hazard-soft'
                        : 'border-accent-amber/35 bg-accent-amber/8 text-accent-amber-soft'
                    }`}
                  >
                    <div className="flex items-center justify-between font-mono text-[10px]">
                      <span className="inline-flex items-center gap-1 font-semibold">
                        {reg.severity === 'high' ? (
                          <ShieldAlert className="w-3 h-3 text-status-hazard" aria-hidden="true" />
                        ) : (
                          <AlertTriangle className="w-3 h-3 text-accent-amber" aria-hidden="true" />
                        )}
                        <span>
                          {reg.regimeLabel} (P#{reg.startIdx}–{reg.endIdx})
                        </span>
                      </span>
                      <span className="tabular-nums">
                        Δ {reg.peakDelta >= 0 ? '+' : ''}
                        {reg.peakDelta.toFixed(3)}
                      </span>
                    </div>
                    <p className="text-[10.5px] text-text-on-tint leading-snug">{reg.summary}</p>
                  </div>
                ))}
              </div>
            )}

            {/* Actionable Remediation CTAs */}
            <div className="grid grid-cols-1 gap-1.5 pt-1">
              <button
                type="button"
                disabled={isReadOnly}
                onClick={() =>
                  onSendToStrategy({
                    donorDemoId,
                    donorLayerIndex: report.donorLayerIndex,
                    donorSlotIndex: report.donorSlotIndex,
                    targetLayerIndex: report.activeLayerIndex,
                    targetExpertIndex: report.activeExpertIndex,
                    gateRatio: report.recommendedRatios.gate,
                    upRatio: report.recommendedRatios.up,
                    downRatio: report.recommendedRatios.down,
                    rmsEnergyMatch: report.recommendedRatios.rmsEnergyMatch,
                    alignmentMethod: report.recommendedRatios.alignmentMethod,
                  })
                }
                className="w-full py-2 px-3 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-40 cursor-pointer transition-colors"
              >
                <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Send Calibrated Ratios to Strategy Builder</span>
                <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
              </button>

              <button
                type="button"
                disabled={isReadOnly}
                onClick={() =>
                  onJumpToMixer({
                    donorDemoId,
                    donorLayerIndex: report.donorLayerIndex,
                    donorSlotIndex: report.donorSlotIndex,
                    targetLayerIndex: report.activeLayerIndex,
                    targetExpertIndex: report.activeExpertIndex,
                    alignmentMethod: report.recommendedRatios.alignmentMethod,
                    alpha: Number(
                      (
                        (report.recommendedRatios.gate +
                          report.recommendedRatios.up +
                          report.recommendedRatios.down) /
                        3
                      ).toFixed(2),
                    ),
                  })
                }
                className="w-full py-1.5 px-3 rounded border border-control-border hover:border-control-border-hover bg-surface-elevated hover:bg-surface-hover text-text-primary text-[11px] font-medium flex items-center justify-center gap-1.5 disabled:opacity-40 cursor-pointer transition-colors"
              >
                <GitMerge className="w-3 h-3 text-accent-violet-soft" aria-hidden="true" />
                <span>Open Pair in Cross-Arch Mixer</span>
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
