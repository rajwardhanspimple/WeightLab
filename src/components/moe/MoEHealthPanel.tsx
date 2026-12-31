import {assertLayer, readProfile, protectedHope, reviewAimer, reviewGeometry, type Profile} from '../../engines/neural/routeAdvice';
import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ClipboardCopy,
  Download,
  GitMerge,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  ZapOff,
} from 'lucide-react';
import { ExpertStrategyRule } from '../../engines/experts/expertStrategy';
import {
  CrossArchAlignmentMethod,
  MoEArchitectureInfo,
  MoEExpertStatus,
  MoEHealthReport,
  makeExpertIdKey,
} from '../../engines/moe/moeEngine';
import {
  buildHealthAuditJsonReport,
  buildModelHealthOverview,
  ExpertSpectralScan,
  filterHealthMetrics,
  LayerDeepScanReport,
  MOE_HEALTH_RESEARCH_PAPERS,
  RouterHealthRegime,
  SpectralHealthZone,
} from '../../engines/moe/moeHealthEngine';
import { computeExpertAimerScores, type AimerLayerReport } from '../../engines/experts/aimerScorer';
import { ToggleChip, ToggleGroup } from '../ui/ToggleChip';
import { analyzeRouterGeometry, type RouterGeometryReport } from '../../engines/moe/routerGeometry';
import {
  byotHopeMatrixForLayer,
  byotReapForLayer,
  parseByotTelemetry,
  type ByotTelemetry,
} from '../../engines/experts/byotTelemetry';
import { solveHopePruning, type HopeSolveResult } from '../../engines/experts/hopeSolver';
import { AccessibleChartFrame } from '../a11y/AccessibleChartFrame';
import { useChartKeyboardNav } from '../a11y/useChartKeyboardNav';
import { InlineAlert } from '../ui/InlineAlert';
import { useLiveAnnouncerControls } from '../a11y/LiveAnnouncer';
import { ProgressBar } from '../ui/ProgressBar';

function byotDefaultPruneCount(arch: MoEArchitectureInfo, layerIndex: number): number {
  const experts =
    arch.layers.find((l) => l.layerIndex === layerIndex)?.expertCount ?? arch.expertsPerLayer;
  return Math.max(1, Math.floor(experts / 4));
}

interface MoEHealthPanelProps {
  moeArchitecture: MoEArchitectureInfo;
  moeHealthReport: MoEHealthReport;
  selectedLayer: number;
  selectedExpert: number;
  modifiedExperts: Map<string, MoEExpertStatus>;
  editRevision: number;
  busyLabel: string | null;
  isReadOnly: boolean;
  onSelectExpert: (layerIdx: number, expertIdx: number) => void;
  onInspectDeepHealth: (layerIdx: number, expertIdx: number) => Promise<ExpertSpectralScan | null>;
  onScanLayerDeepHealth: (
    layerIdx: number,
    onProgress?: (completed: number, total: number) => void,
  ) => Promise<LayerDeepScanReport | null>;
  onCopyExpert: (layerIdx: number, expertIdx: number) => Promise<void>;
  onAblateExpert: (layerIdx: number, expertIdx: number) => Promise<void>;
  onRevertExpert: (layerIdx: number, expertIdx: number) => void;
  onRepairWithDonor: (layerIdx: number, expertIdx: number) => Promise<void>;
  onSendRemediationToStrategy: (rule: ExpertStrategyRule) => void;
  onJumpToMixer: (params: {
    donorDemoId: import('../../engines/experts/expertStrategy').StrategyDonorId;
    donorLayerIndex: number;
    targetLayerIndex: number;
    targetExpertIndex: number;
    alignmentMethod: CrossArchAlignmentMethod;
    alpha: number;
  }) => void;
}

function regimeLabel(regime: RouterHealthRegime): { text: string; color: string } {
  if (regime === 'collapsed') return { text: 'Collapsed', color: 'text-status-hazard-soft' };
  if (regime === 'over_dispersed') return { text: 'Over-Dispersed', color: 'text-accent-amber-soft' };
  if (regime === 'n-a') return { text: 'Prior Only (n-a)', color: 'text-text-muted' };
  return { text: 'Specialized', color: 'text-status-nominal-bright' };
}

function spectralZoneInfo(zone: SpectralHealthZone): { label: string; color: string } {
  switch (zone) {
    case 'optimal_heavy_tail':
      return { label: 'Optimal HT-SR (2–4)', color: 'text-status-nominal-bright' };
    case 'over_correlated':
      return { label: 'Over-Correlated (<2)', color: 'text-accent-amber-soft' };
    case 'under_trained':
      return { label: 'Under-Trained (>5)', color: 'text-accent-amber-soft' };
    case 'rank_collapsed':
      return { label: 'Rank Collapsed', color: 'text-status-hazard-soft' };
    case 'dead_zero':
      return { label: 'Dead / Zeroed', color: 'text-status-hazard-soft' };
  }
}

export const MoEHealthPanel: React.FC<MoEHealthPanelProps> = ({
  moeArchitecture,
  moeHealthReport,
  selectedLayer,
  selectedExpert,
  modifiedExperts,
  editRevision,
  busyLabel,
  isReadOnly,
  onSelectExpert,
  onInspectDeepHealth,
  onScanLayerDeepHealth,
  onCopyExpert,
  onAblateExpert,
  onRevertExpert,
  onRepairWithDonor,
  onSendRemediationToStrategy,
  onJumpToMixer,
}) => {
  const { announce, resetThrottle } = useLiveAnnouncerControls();
  const [triageScope, setTriageScope] = useState<'layer' | 'global'>('layer');
  const [triageCategory, setTriageCategory] = useState<'degrading' | 'redundant' | 'best' | 'all'>('degrading');
  const [scan, setScan] = useState<ExpertSpectralScan | null>(null);
  const [scanLoading, setScanLoading] = useState(false);
  const [aimerReport, setAimerReport] = useState<AimerLayerReport | null>(null);
  const [aimerBusy, setAimerBusy] = useState(false);
  const [routerReport, setRouterReport] = useState<RouterGeometryReport | null>(null);
  const [routerBusy, setRouterBusy] = useState(false);
  // Phase-3 BYOT telemetry: panel-local import + HOPE solve. The store also exposes
  // loadByotTelemetryBytes/clearByotTelemetry/solveHopeForLayer for programmatic use;
  // prop-drilling those store actions through MoEWorkspace is a lead follow-up.
  const [byotTelemetry, setByotTelemetry] = useState<ByotTelemetry | null>(null);
  const [byotFileName, setByotFileName] = useState<string | null>(null);
  const [byotError, setByotError] = useState<string | null>(null);
  const [byotPruneCount, setByotPruneCount] = useState<number>(() =>
    byotDefaultPruneCount(moeArchitecture, selectedLayer),
  );
  const [profile,setProfile] = useState<Profile|null>(null);
  const [applyProfile,setApplyProfile] = useState(false);
  const [profileError,setProfileError] = useState('');
  const [hopeResult, setHopeResult] = useState<HopeSolveResult | null>(null);
  const [layerDeepScan, setLayerDeepScan] = useState<LayerDeepScanReport | null>(null);
  const [layerScanProgress, setLayerScanProgress] = useState<{ done: number; total: number } | null>(null);
  const [showMethodology, setShowMethodology] = useState(false);

  const overview = useMemo(
    () => buildModelHealthOverview(moeArchitecture, moeHealthReport),
    [moeArchitecture, moeHealthReport],
  );

  const activeLayerHealth = useMemo(
    () =>
      overview.layerSummaries.find((s) => s.layerIndex === selectedLayer) ??
      overview.layerSummaries[0] ??
      null,
    [overview, selectedLayer],
  );

  const activeExpertStatus = modifiedExperts.get(makeExpertIdKey(selectedLayer, selectedExpert));
  const [focusedBarIdx, setFocusedBarIdx] = useState<number | null>(null);
  const [barAnnouncement, setBarAnnouncement] = useState('');

  const selectedBarIdx = useMemo(() => {
    const idx = overview.layerSummaries.findIndex((ls) => ls.layerIndex === selectedLayer);
    return idx >= 0 ? idx : 0;
  }, [overview.layerSummaries, selectedLayer]);

  const activeRovingBarIdx = focusedBarIdx ?? selectedBarIdx;

  const formatLayerBarLabel = useCallback((ls: (typeof overview.layerSummaries)[number]) => {
    return `Layer blk.${ls.layerIndex}, average quality ${ls.meanQuality !== null ? `${ls.meanQuality} of 100` : 'not available'}, entropy ${ls.normalizedEntropy !== null ? ls.normalizedEntropy.toFixed(3) : 'not available'}, Gini ${ls.giniImbalance !== null ? ls.giniImbalance.toFixed(3) : 'not available'}, ${ls.degradingCount} degrading`;
  }, []);

  const { setItemRef: setLayerBarRef, handleKeyDown: handleLayerBarKeyDown } = useChartKeyboardNav({
    count: overview.layerSummaries.length,
    activeIndex: activeRovingBarIdx,
    orientation: 'horizontal',
    onIndexChange: (nextIdx) => {
      setFocusedBarIdx(nextIdx);
      const ls = overview.layerSummaries[nextIdx];
      if (ls) setBarAnnouncement(formatLayerBarLabel(ls));
    },
    onActivate: (idx) => {
      const ls = overview.layerSummaries[idx];
      if (ls) {
        onSelectExpert(ls.layerIndex, selectedExpert);
        setBarAnnouncement(`Selected ${formatLayerBarLabel(ls)}`);
      }
    },
  });

  const runDeepScan = useCallback(async () => {
    setScanLoading(true);
    try {
      const res = await onInspectDeepHealth(selectedLayer, selectedExpert);
      setScan(res);
    } finally {
      setScanLoading(false);
    }
  }, [onInspectDeepHealth, selectedLayer, selectedExpert]);

  const runLayerBatchScan = useCallback(async () => {
    resetThrottle('moe-layer-scan');
    setLayerScanProgress({ done: 0, total: 12 });
    announce(`Scanning layer ${selectedLayer} experts.`, {
      politeness: 'polite',
      throttleKey: 'moe-layer-scan',
      progressPercent: 0,
      milestoneStep: 25,
    });
    try {
      const res = await onScanLayerDeepHealth(selectedLayer, (done, total) => {
        setLayerScanProgress({ done, total });
        const pct = Math.round((done / Math.max(1, total)) * 100);
        announce(`Layer ${selectedLayer} scan: ${done} of ${total} experts (${pct}%).`, {
          politeness: 'polite',
          throttleKey: 'moe-layer-scan',
          progressPercent: pct,
          milestoneStep: 25,
        });
      });
      setLayerDeepScan(res);
      if (res) {
        announce(`Layer ${selectedLayer} scan complete. ${res.summaryText}`, 'polite');
      }
    } finally {
      setLayerScanProgress(null);
      resetThrottle('moe-layer-scan');
    }
  }, [onScanLayerDeepHealth, selectedLayer, announce, resetThrottle]);

  useEffect(() => {
    setLayerDeepScan((prev) => (prev && prev.layerIndex === selectedLayer ? prev : null));
  }, [selectedLayer, moeArchitecture.modelFileName]);

  const profileRequest=React.useRef(0);
  useEffect(()=>{
    profileRequest.current++;
    setProfile(null); setProfileError(''); setApplyProfile(false);
    setHopeResult(null); setRouterReport(null); setAimerReport(null);
  },[moeArchitecture.modelId,moeArchitecture.modelFileName,selectedLayer,editRevision]);
  const useProfile=applyProfile && profile?.report.layer===selectedLayer ? profile : null;

  // BYOT telemetry is calibrated against one checkpoint — drop it on model switch,
  // mirroring the store's activateModel clearing.
  useEffect(() => {
    setByotTelemetry(null);
    setByotFileName(null);
    setByotError(null);
    setHopeResult(null);
  }, [moeArchitecture.modelId,moeArchitecture.modelFileName]);

  const byotLayersPresent = useMemo(() => {
    if (!byotTelemetry) return { hopeLayers: [] as number[], reapLayers: [] as number[] };
    const indices = moeArchitecture.layers.map((l) => l.layerIndex);
    return {
      hopeLayers: indices.filter((n) => byotHopeMatrixForLayer(byotTelemetry, n) !== null),
      reapLayers: indices.filter((n) => byotReapForLayer(byotTelemetry, n) !== null),
    };
  }, [byotTelemetry, moeArchitecture]);

  const handleByotFile = useCallback(
    async (file: File) => {
      try {
        const bytes = new Uint8Array(await file.arrayBuffer());
        const parsed = parseByotTelemetry(JSON.parse(new TextDecoder().decode(bytes)));
        setByotTelemetry(parsed);
        setByotFileName(file.name);
        setByotError(null);
        setHopeResult(null);
        setByotPruneCount(byotDefaultPruneCount(moeArchitecture, selectedLayer));
        announce(`Loaded BYOT telemetry from ${file.name}.`, 'polite');
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        const errorText = `Failed to load BYOT telemetry: ${msg}`;
        setByotTelemetry(null);
        setByotFileName(null);
        setHopeResult(null);
        setByotError(errorText);
        announce(errorText, 'assertive');
      }
    },
    [moeArchitecture, selectedLayer, announce],
  );

  const handleSolveHope = useCallback(() => {
    if (!byotTelemetry) {
      const errorText = 'Import BYOT telemetry first.';
      setByotError(errorText);
      announce(errorText, 'assertive');
      return;
    }
    const F = byotHopeMatrixForLayer(byotTelemetry, selectedLayer);
    if (!F) {
      const errorText = `No HOPE F matrix for blk.${selectedLayer} in imported telemetry.`;
      setHopeResult(null);
      setByotError(errorText);
      announce(errorText, 'assertive');
      return;
    }
    const E = Math.round(Math.sqrt(F.length));
    if (E * E !== F.length) {
      const errorText = `HOPE F for blk.${selectedLayer} is not a square E×E matrix (${F.length} entries).`;
      setHopeResult(null);
      setByotError(errorText);
      announce(errorText, 'assertive');
      return;
    }
    try {
      const pruneCount = Math.max(0, Math.min(E, Math.floor(byotPruneCount) || 0));
      const res = useProfile ? protectedHope(useProfile,F,pruneCount) : solveHopePruning(F, E, pruneCount);
      setHopeResult(res);
      setByotError(null);
      announce(
        `HOPE solve complete for layer ${selectedLayer}: objective ${res.objective.toFixed(4)}, ${res.prunedIndices.length} experts selected to prune.`,
        'polite',
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const errorText = `HOPE solve failed for blk.${selectedLayer}: ${msg}`;
      setHopeResult(null);
      setByotError(errorText);
      announce(errorText, 'assertive');
    }
  }, [byotTelemetry, selectedLayer, byotPruneCount, announce, useProfile]);

  useEffect(() => {
    let cancelled = false;
    setScanLoading(true);
    void onInspectDeepHealth(selectedLayer, selectedExpert)
      .then((res) => {
        if (!cancelled) setScan(res);
      })
      .catch(() => {
        if (!cancelled) setScan(null);
      })
      .finally(() => {
        if (!cancelled) setScanLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [onInspectDeepHealth, selectedLayer, selectedExpert, editRevision]);

  const triageList = useMemo(
    () =>
      filterHealthMetrics(moeHealthReport, {
        scope: triageScope,
        layerIndex: selectedLayer,
        category: triageCategory,
        limit: 16,
      }),
    [moeHealthReport, triageScope, selectedLayer, triageCategory],
  );

  const aimerOrder=aimerReport?.layerIndex===selectedLayer ?
    (useProfile && aimerReport.scores.length===useProfile.report.width ?
      reviewAimer(useProfile,aimerReport) : aimerReport.rankedPruneOrder) : [];
  const handleExportAuditJson = () => {
    const json = buildHealthAuditJsonReport({
      arch: moeArchitecture,
      healthReport: moeHealthReport,
      overview,
      activeScan: scan,
      layerDeepScan,
    });
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const base = moeArchitecture.modelFileName.replace(/\.[^.]+$/, '');
    a.href = url;
    a.download = `${base}.moe-health-audit.json`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
  };

  const handleQueueLayerRemediation = () => {
    const layerRec = moeArchitecture.layers.find((l) => l.layerIndex === selectedLayer);
    const topKSet = new Set(layerRec?.topKIndices ?? []);
    const superProtectedSet = new Set(layerDeepScan?.superExpertIndices ?? []);
    // Protect Top-K specialists & Super-Expert candidates (MESA/HOPE/Super-Weight safe)
    const candidates = filterHealthMetrics(moeHealthReport, {
      scope: 'layer',
      layerIndex: selectedLayer,
      category: 'degrading',
      limit: 12,
    })
      .concat(
        filterHealthMetrics(moeHealthReport, {
          scope: 'layer',
          layerIndex: selectedLayer,
          category: 'redundant',
          limit: 12,
        }),
      )
      .filter((m) => !topKSet.has(m.expertIndex) && !superProtectedSet.has(m.expertIndex));

    const uniqueTargets: number[] = [];
    for (const c of candidates) {
      if (!uniqueTargets.includes(c.expertIndex)) uniqueTargets.push(c.expertIndex);
      if (uniqueTargets.length >= 6) break;
    }
    if (uniqueTargets.length === 0) uniqueTargets.push(selectedExpert);

    onSendRemediationToStrategy({
      id: `rule_health_rescue_${Date.now()}_L${selectedLayer}`,
      label: `Health Rescue blk.${selectedLayer} (${uniqueTargets.length} weak experts)`,
      enabled: true,
      donorDemoId: 'custom_donor',
      targetLayerStart: selectedLayer,
      targetLayerEnd: selectedLayer,
      targetExperts: uniqueTargets,
      donorLayerMapping: 'depth_proportional',
      fixedDonorLayer: Math.max(0, selectedLayer),
      donorSlotMapping: 'matched_stride',
      donorSlotStart: 0,
      alignmentMethod: 'coupled_svd_procrustes',
      gateRatio: 0.65,
      upRatio: 0.6,
      downRatio: 0.4,
      rmsEnergyMatch: true,
      tiesTrimPercent: 25,
    });
  };

  const verdictStyle =
    overview.overallVerdict === 'critical'
      ? { label: 'Critical Risk', icon: ShieldAlert, text: 'text-status-hazard-soft', border: 'border-status-hazard/45', bg: 'bg-surface-hazard' }
      : overview.overallVerdict === 'attention_needed'
        ? { label: 'Attention Needed', icon: AlertTriangle, text: 'text-accent-amber-soft', border: 'border-accent-amber/45', bg: 'bg-surface-amber' }
        : { label: 'Nominal', icon: ShieldCheck, text: 'text-status-nominal-bright', border: 'border-status-nominal/40', bg: 'bg-surface-nominal' };
  const VerdictIcon = verdictStyle.icon;

  return (
    <div className="space-y-4" data-testid="moe-health-panel">
      {/* 0. Metrics Provenance Disclosure Banner */}
      {moeArchitecture.metricsSource === 'unavailable' ? (
        <div
          data-testid="moe-health-source-disclosure"
          className="p-2.5 rounded border border-accent-amber/50 bg-surface-amber text-[10.5px] text-accent-amber-soft leading-snug"
        >
          <div className="font-mono font-bold uppercase tracking-wider text-accent-amber mb-0.5">
            Router measurements unavailable
          </div>
          WeightLab leaves missing routing scores and expert rankings blank. Inspect the tensor bytes directly or load measured router data.
        </div>
      ) : (
        <div
          data-testid="moe-health-source-disclosure"
          className="p-2.5 rounded border border-accent-cyan/40 bg-surface-cyan text-[10.5px] text-accent-cyan-soft leading-snug"
        >
          <div className="font-mono font-bold uppercase tracking-wider text-accent-cyan-bright mb-0.5">
            Static Gate-Norm / Bias Priors (Token-Free)
          </div>
          Prior Entropy H, Prior Gini, and N_eff measure dispersion of unstretched static router gate norms or biases. Actual token routing frequency depends on runtime input tokens.
        </div>
      )}

      {/* 1. Model-Wide Health & Router Regime Verdict */}
      <div className={`p-3 rounded border ${verdictStyle.border} ${verdictStyle.bg} space-y-2.5`}>
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <VerdictIcon className={`w-4 h-4 shrink-0 ${verdictStyle.text}`} aria-hidden="true" />
            <span className={`text-xs font-semibold ${verdictStyle.text}`}>
              {moeArchitecture.metricsSource === 'unavailable' ? 'Unmeasured: ' : 'Static Prior Health: '}
              {verdictStyle.label}
            </span>
          </div>
          <button
            type="button"
            onClick={handleExportAuditJson}
            className="px-2 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[10px] font-mono text-text-on-tint inline-flex items-center gap-1 cursor-pointer shrink-0 whitespace-nowrap"
            title="Download full MoE health & spectral audit as JSON"
          >
            <Download className="w-3 h-3 text-accent-cyan-bright" aria-hidden="true" />
            <span>Export JSON</span>
          </button>
        </div>

        <p className="text-[11px] text-text-on-tint leading-snug">{overview.summaryText}</p>

        {/* 4 Calibrated Model-Wide Metrics */}
        <div className="grid grid-cols-4 gap-1.5 font-mono tabular-nums pt-1 border-t border-border-subtle/80">
          <div>
            <div className="text-[9px] text-text-muted">
              {moeArchitecture.metricsSource === 'unavailable' ? 'Unavailable' : 'Prior Quality'}
            </div>
            <div className="text-xs font-bold text-text-bright">
              {moeHealthReport.avgQuality !== null ? `${moeHealthReport.avgQuality}/100` : 'n-a'}
            </div>
          </div>
          <div>
            <div className="text-[9px] text-text-muted">Entropy H</div>
            <div className="text-xs font-bold text-accent-cyan-bright" title="Requires measured token-routing sidecar">
              {overview.avgNormalizedEntropy !== null ? overview.avgNormalizedEntropy.toFixed(3) : 'n-a (prior)'}
            </div>
          </div>
          <div>
            <div className="text-[9px] text-text-muted">Routing Gini</div>
            <div className="text-xs font-bold text-text-primary" title="Requires measured token-routing sidecar">
              {overview.avgGiniImbalance !== null ? overview.avgGiniImbalance.toFixed(3) : 'n-a (prior)'}
            </div>
          </div>
          <div>
            <div className="text-[9px] text-text-muted">Best / Flagged</div>
            <div className="text-xs font-bold">
              <span className="text-status-nominal-bright">{moeHealthReport.bestCount}</span>
              <span className="text-text-muted"> / </span>
              <span className="text-status-hazard-soft">{moeHealthReport.degradingCount}</span>
            </div>
          </div>
        </div>
      </div>

      {/* MESA Over-Dispersion Warning (arXiv:2609.04453) */}
      {(overview.globalMesaWarning || activeLayerHealth?.mesaPruningWarning) && (
        <div className="p-2.5 rounded border border-accent-amber/45 bg-surface-amber text-[11px] space-y-1">
          <div className="flex items-center gap-1.5 font-semibold text-accent-amber-soft">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>MESA Over-Dispersed Routing Advisory</span>
          </div>
          <p className="text-text-on-tint leading-snug">
            Router load is near-uniform here. Frequency-only pruning can degrade reasoning — verify WeightWatcher α, Super-Expert down_proj spikes, and HOPE uniqueness below before pruning.
          </p>
        </div>
      )}

      {/* 2. Interactive Layer-by-Layer Health & Router Entropy Strip */}
      <div className="space-y-2">
        <div className="flex items-center justify-between text-[11px]">
          <span className="font-medium text-text-primary">Layer Health &amp; Router Entropy</span>
          <span className="font-mono text-[10px] text-text-muted tabular-nums">
            {overview.layerSummaries.length} blocks · click to jump
          </span>
        </div>

        <div className="p-2 rounded bg-surface-deep border border-border-subtle space-y-2">
          <AccessibleChartFrame announcement={barAnnouncement}>
          <svg
            viewBox={`0 0 ${Math.max(1, overview.layerSummaries.length) * 6} 44`}
            preserveAspectRatio="none"
            className="w-full h-12 block"
            role="group"
            aria-label="Per-layer MoE health and router regime bar chart. Use Left and Right arrow keys to step across layers and Enter or Space to select."
          >
            {overview.layerSummaries.map((ls, i) => {
              const barH = ls.meanQuality !== null ? Math.max(4, (ls.meanQuality / 100) * 34) : 4;
              const isSel = ls.layerIndex === selectedLayer;
              const isFocused = focusedBarIdx === i;
              const fill =
                ls.meanQuality === null
                  ? '#475569'
                  : ls.regime === 'collapsed' || ls.degradingCount > ls.expertCount * 0.12
                    ? '#F43F5E'
                    : ls.regime === 'over_dispersed'
                      ? '#F59E0B'
                      : '#10B981';
              return (
                <g
                  key={ls.layerIndex}
                  ref={setLayerBarRef(i)}
                  role="button"
                  tabIndex={i === activeRovingBarIdx ? 0 : -1}
                  aria-label={formatLayerBarLabel(ls)}
                  aria-pressed={isSel}
                  onFocus={() => {
                    setFocusedBarIdx(i);
                    setBarAnnouncement(formatLayerBarLabel(ls));
                  }}
                  onBlur={() => setFocusedBarIdx((cur) => (cur === i ? null : cur))}
                  onKeyDown={(e) => handleLayerBarKeyDown(e, i, true)}
                  onClick={() => {
                    onSelectExpert(ls.layerIndex, selectedExpert);
                    setBarAnnouncement(`Selected ${formatLayerBarLabel(ls)}`);
                  }}
                  className="cursor-pointer focus:outline-none"
                >
                  <title>
                    {`blk.${ls.layerIndex} · Avg Q ${ls.meanQuality !== null ? `${ls.meanQuality}/100` : 'n-a'} · H=${ls.normalizedEntropy !== null ? ls.normalizedEntropy.toFixed(3) : 'n-a'} · Gini=${ls.giniImbalance !== null ? ls.giniImbalance.toFixed(3) : 'n-a'} · ${ls.degradingCount} degrading`}
                  </title>
                  <rect
                    x={i * 6 + 0.6}
                    y={40 - barH}
                    width={4.6}
                    height={barH}
                    rx={0.8}
                    fill={fill}
                    opacity={isSel || isFocused ? 1 : 0.62}
                  />
                  {(isSel || isFocused) && (
                    <rect
                      x={i * 6 + 0.2}
                      y={1}
                      width={5.4}
                      height={42}
                      fill="none"
                      stroke={isFocused ? '#F8FAFC' : '#22D3EE'}
                      strokeWidth={isFocused ? 1.3 : 0.9}
                    />
                  )}
                </g>
              );
            })}
          </svg>
          </AccessibleChartFrame>

          {activeLayerHealth && (
            <div className="pt-1.5 border-t border-border-subtle space-y-1 text-[10.5px] font-mono tabular-nums">
              <div className="flex items-center justify-between gap-2">
                <span className="text-text-bright font-semibold">
                  blk.{activeLayerHealth.layerIndex}
                </span>
                <span className={regimeLabel(activeLayerHealth.regime).color}>
                  {regimeLabel(activeLayerHealth.regime).text}
                </span>
              </div>
              {activeLayerHealth.normalizedEntropy !== null &&
              activeLayerHealth.effectiveExperts !== null &&
              activeLayerHealth.giniImbalance !== null &&
              activeLayerHealth.topKMassShare !== null ? (
                <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px] text-text-muted">
                  <span>H {activeLayerHealth.normalizedEntropy.toFixed(3)}</span>
                  <span aria-hidden="true">·</span>
                  <span>N_eff {activeLayerHealth.effectiveExperts.toFixed(1)}/{activeLayerHealth.expertCount}</span>
                  <span aria-hidden="true">·</span>
                  <span>Gini {activeLayerHealth.giniImbalance.toFixed(3)}</span>
                  <span aria-hidden="true">·</span>
                  <span>Top-{activeLayerHealth.expertsUsed} {(activeLayerHealth.topKMassShare * 100).toFixed(1)}%</span>
                </div>
              ) : (
                <div className="text-[10px] text-text-muted">
                  Avg Q: {activeLayerHealth.meanQuality !== null ? `${activeLayerHealth.meanQuality}/100` : 'n-a'} · Entropy H / Gini / N_eff: n-a (requires measured routing sidecar)
                </div>
              )}
              <p className="text-[10.5px] font-sans text-text-muted leading-snug">
                {activeLayerHealth.diagnosis}
              </p>
            </div>
          )}
        </div>
      </div>

      {/* 3. Live Deep Weight & Spectral Audit for Active Expert */}
      <div className="p-3 rounded bg-surface-deep border border-border-subtle space-y-3" data-testid="expert-spectral-audit">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <Activity className="w-3.5 h-3.5 text-accent-cyan-bright shrink-0" aria-hidden="true" />
            <span className="text-xs font-semibold text-text-bright truncate">
              Deep Spectral Scan · L{selectedLayer}·E{selectedExpert}
            </span>
          </div>
          <button
            type="button"
            disabled={scanLoading}
            onClick={() => void runDeepScan()}
            aria-label="Re-run deep spectral scan on active expert"
            className="px-2 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[10px] font-mono text-text-on-tint inline-flex items-center gap-1 cursor-pointer disabled:opacity-40 shrink-0 whitespace-nowrap"
          >
            <RefreshCw className={`w-3 h-3 ${scanLoading ?'animate-spin text-accent-cyan-bright' : ''}`} aria-hidden="true" />
            <span>{scanLoading ? 'Scanning' : 'Rescan'}</span>
          </button>
        </div>

        {scan ? (
          <>
            {/* Super-Expert Protection Banner (Unveiling Super Experts in MoE LLMs) */}
            {scan.isSuperExpertCandidate && scan.spectralZone !== 'dead_zero' && (
              <div className="p-2 rounded border border-accent-amber/50 bg-surface-amber text-[10.5px] space-y-0.5">
                <div className="flex items-center justify-between gap-2 font-semibold text-accent-amber-soft">
                  <span>Super-Expert Candidate (Protect down_proj)</span>
                  <span className="font-mono text-[10px] tabular-nums">
                    Crest {scan.downProjCrestFactor.toFixed(2)}×
                  </span>
                </div>
                <p className="text-text-on-tint leading-snug">
                  Elevated down_proj outlier dominance ({scan.downProjDominanceRatio.toFixed(2)}× Gate/Up). Pruning or coarse 4-bit clipping can destabilize attention sinks.
                </p>
              </div>
            )}

            {/* 3x3 Calibrated Spectral, Super-Weight & Quantization Telemetry Grid */}
            <div className="grid grid-cols-3 gap-2 font-mono tabular-nums text-[10px]">
              <div className="p-2 rounded bg-surface border border-border-subtle">
                <div className="text-[9px] text-text-muted">WeightWatcher α</div>
                <div className={`text-xs font-bold mt-0.5 ${spectralZoneInfo(scan.spectralZone).color}`}>
                  {scan.spectralZone === 'dead_zero' ? '0.00' : scan.weightWatcherAlpha.toFixed(2)}
                </div>
                <div className="text-[9px] text-text-muted truncate">
                  {scan.alphaReliable
                    ? spectralZoneInfo(scan.spectralZone).label
                    : `tail n=${scan.alphaTailCount} · α unreliable`}
                </div>
              </div>

              <div className="p-2 rounded bg-surface border border-border-subtle">
                <div className="text-[9px] text-text-muted">Effective Rank</div>
                <div
                  className={`text-xs font-bold mt-0.5 ${
                    scan.effectiveRankRatio < 0.36 ?'text-status-hazard-soft' : 'text-accent-cyan-bright'
                  }`}
                >
                  {(scan.effectiveRankRatio * 100).toFixed(0)}%
                </div>
                <div className="text-[9px] text-text-muted">
                  σ₁/σ₂ {scan.spectralSpikeRatio.toFixed(2)}× · stable-rank{' '}
                  {scan.stableRank === null ? 'n/a' : scan.stableRank.toFixed(1)}
                </div>
              </div>

              <div className="p-2 rounded bg-surface border border-border-subtle">
                <div className="text-[9px] text-text-muted">NVFP4 Risk</div>
                <div
                  className={`text-xs font-bold mt-0.5 ${
                    scan.quantRiskTier ==='high'
                      ? 'text-status-hazard-soft'
                      : scan.quantRiskTier === 'moderate'
                        ? 'text-accent-amber-soft'
                        : 'text-status-nominal-bright'
                  }`}
                >
                  {scan.quantRiskScore}/100
                </div>
                <div className="text-[9px] text-text-muted">
                  {scan.dynamicRangeDb.toFixed(1)} dB · {scan.quantRiskTier}
                </div>
              </div>

              <div className="p-2 rounded bg-surface border border-border-subtle">
                <div className="text-[9px] text-text-muted">down_proj Crest</div>
                <div
                  className={`text-xs font-bold mt-0.5 ${
                    scan.isSuperExpertCandidate ?'text-accent-amber-soft' : 'text-text-bright'
                  }`}
                >
                  {scan.downProjCrestFactor.toFixed(2)}×
                </div>
                <div className="text-[9px] text-text-muted">
                  {scan.isSuperExpertCandidate ? 'Super anchor' : `${scan.downProjDominanceRatio.toFixed(2)}× vs G/U`}
                </div>
              </div>

              <div className="p-2 rounded bg-surface border border-border-subtle">
                <div className="text-[9px] text-text-muted">Kurtosis κ</div>
                <div
                  className={`text-xs font-bold mt-0.5 ${
                    scan.excessKurtosis > 6.5 ?'text-accent-amber-soft' : 'text-text-bright'
                  }`}
                >
                  {scan.excessKurtosis.toFixed(2)}
                </div>
                <div className="text-[9px] text-text-muted">
                  {scan.outlier4SigmaPct.toFixed(2)}% &gt;4σ
                </div>
              </div>

              <div className="p-2 rounded bg-surface border border-border-subtle">
                <div className="text-[9px] text-text-muted">SwiGLU Dead</div>
                <div
                  className={`text-xs font-bold mt-0.5 ${
                    scan.swigluDeadNeuronPct > 35 ?'text-status-hazard-soft' : 'text-status-nominal-bright'
                  }`}
                >
                  {scan.swigluDeadNeuronPct.toFixed(0)}%
                </div>
                <div className="text-[9px] text-text-muted">
                  G↔U {Math.abs(scan.gateUpAlignmentCos).toFixed(2)}
                </div>
              </div>

              <button
                type="button"
                onClick={() => onSelectExpert(selectedLayer, scan.nearestTwinExpert)}
                title={`Jump to closest sibling twin E${scan.nearestTwinExpert}`}
                className="p-2 rounded bg-surface hover:bg-surface-elevated border border-control-border hover:border-control-border-hover text-left cursor-pointer"
              >
                <div className="text-[9px] text-text-muted">HOPE Twin</div>
                <div
                  className={`text-xs font-bold mt-0.5 ${
                    Math.abs(scan.nearestTwinCosine) > 0.72 ?'text-accent-amber-soft' : 'text-status-nominal-bright'
                  }`}
                >
                  E{scan.nearestTwinExpert}
                </div>
                <div className="text-[9px] text-text-muted">
                  |cos| {Math.abs(scan.nearestTwinCosine).toFixed(2)}
                </div>
              </button>

              <div className="p-2 rounded bg-surface border border-border-subtle">
                <div className="text-[9px] text-text-muted">Harmony</div>
                <div
                  className={`text-xs font-bold mt-0.5 ${
                    scan.swigluEnergyHarmony < 0.35 ?'text-status-hazard-soft' : 'text-accent-cyan-bright'
                  }`}
                >
                  {(scan.swigluEnergyHarmony * 100).toFixed(0)}%
                </div>
                <div className="text-[9px] text-text-muted">
                  Cond {scan.conditionNumberProxy.toFixed(1)}
                </div>
              </div>

              <div className="p-2 rounded bg-surface border border-border-subtle">
                <div className="text-[9px] text-text-muted">Gate/Up/Dn RMS</div>
                <div className="text-[10.5px] font-bold text-text-primary mt-0.5 truncate">
                  {scan.gateRms.toFixed(2)}/{scan.upRms.toFixed(2)}/{scan.downRms.toFixed(2)}
                </div>
                <div className="text-[9px] text-text-muted">
                  {scan.nonFiniteCount > 0 ? `${scan.nonFiniteCount} NaN/Inf` : '0 NaN/Inf'}
                </div>
              </div>
            </div>

            {/* Mini Singular Value Decay Spectrum */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[10px] font-mono text-text-muted">
                <span>Singular Value Decay (σ₁ … σ₁₂)</span>
                <span className="tabular-nums">HOPE Uniqueness {(scan.realHopeUniqueness * 100).toFixed(0)}%</span>
              </div>
              <div className="flex items-end gap-1 h-9 px-1.5 py-1 rounded bg-obsidian border border-border-subtle">
                {scan.singularValuesNorm.map((v, idx) => (
                  <div key={idx} className="flex-1 h-full flex items-end">
                    <div
                      className={`w-full rounded-t-[1px] ${
                        scan.spectralZone ==='rank_collapsed' || scan.spectralZone === 'dead_zero'
                          ? 'bg-status-hazard'
                          : idx === 0
                            ? 'bg-accent-cyan-bright'
                            : 'bg-accent-cyan/75'
                      }`}
                      style={{ height: `${Math.max(4, Math.round(v * 100))}%` }}
                      title={`σ${idx + 1} / σ₁ = ${v.toFixed(3)}`}
                    />
                  </div>
                ))}
              </div>
            </div>

            <details className="text-xs space-y-2">
              <summary className="cursor-pointer text-teal-300">Protect sensitive slots</summary>
              <label className="block">Import the expert map for this checkpoint
                <input className="block w-full" type="file" accept=".json" onChange={async e=>{
                  const file=e.target.files?.[0]; e.target.value='';
                  if(!file) return;
                  const request=++profileRequest.current;
                  setProfile(null); setApplyProfile(false); setHopeResult(null); setProfileError('');
                  try {
                    if(file.size>1048576) throw Error('Report exceeds 1 MiB.');
                    const next=readProfile(JSON.parse(await file.text()));
                    const layer=moeArchitecture.layers.find(l=>l.layerIndex===selectedLayer);
                    if(!layer) throw Error('Select a routed layer.');
                    assertLayer(next.report,selectedLayer,layer.expertCount,layer.expertsUsed);
                    if(request===profileRequest.current) setProfile(next);
                  } catch(error) {
                    if(request===profileRequest.current) setProfileError(error instanceof Error?error.message:'Invalid report.');
                  }
                }}/>
              </label>
              {profileError&&<p role="alert">{profileError}</p>}
              {profile&&<>
                <p style={{overflowWrap:'anywhere'}}>{profile.report.model} · {profile.report.revision}</p>
                <p>Check this revision against your file. Only dimensions are verified.
                  {profile.supported?' Neural ranking beat traffic in the masking test.':' Using supported label associations only.'}</p>
                <label><input type="checkbox" checked={!!useProfile} onChange={e=>{
                  setApplyProfile(e.target.checked); setHopeResult(null);
                }}/> I confirm the source. Exclude {profile.protectedSlots.size} slots from AIMER and HOPE suggestions.</label>
                {useProfile&&routerReport?.layerIndex===selectedLayer&&routerReport.expertCount===profile.report.width&&
                  <p>{reviewGeometry(profile,routerReport).sensitivePairs.length} similar router pairs include a protected slot.</p>}
              </>}
            </details>

            {/* Phase 2 AIMER weight-only prune ranking (base checkpoint bytes) */}
            <div className="space-y-1.5 pt-1 border-t border-border-subtle">
              <div className="flex items-center justify-between gap-2">
                <p className="text-[11px] font-medium text-text-primary">
                  AIMER prune candidates{' '}
                  <span className="text-text-muted font-normal">(weight-only · highest = prune first)</span>
                </p>
                <button
                  type="button"
                  disabled={aimerBusy}
                  onClick={async () => {
                    setAimerBusy(true);
                    announce(`Computing AIMER prune scores for layer ${selectedLayer}.`, 'polite');
                    try {
                      const layerArch = {
                        ...moeArchitecture,
                        layers: moeArchitecture.layers.filter((l) => l.layerIndex === selectedLayer),
                      };
                      const reports = await computeExpertAimerScores(layerArch, {
                        maxElementsPerExpert: 65536,
                      });
                      const first = reports[0] ?? null;
                      setAimerReport(first);
                      if (first) {
                        announce(
                          `AIMER scoring complete for layer ${selectedLayer}: ${first.rankedPruneOrder.length} experts ranked.`,
                          'polite',
                        );
                      }
                    } catch {
                      setAimerReport(null);
                      announce(`AIMER scoring failed for layer ${selectedLayer}.`, 'assertive');
                    } finally {
                      setAimerBusy(false);
                    }
                  }}
                  className="px-2 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[10px] font-medium text-text-primary cursor-pointer disabled:opacity-50"
                >
                  {aimerBusy ? 'Scoring…' : 'Compute AIMER'}
                </button>
                <button
                  type="button"
                  disabled={routerBusy}
                  onClick={async () => {
                    const layer = moeArchitecture.layers.find((l) => l.layerIndex === selectedLayer);
                    if (!layer) return;
                    setRouterBusy(true);
                    announce(`Analyzing router geometry for layer ${selectedLayer}.`, 'polite');
                    try {
                      const rep = await analyzeRouterGeometry(layer);
                      setRouterReport(rep);
                      announce(
                        `Router geometry complete for layer ${selectedLayer}: ${rep.orientation}, ${rep.deadExperts.length} dead experts.`,
                        'polite',
                      );
                    } catch {
                      setRouterReport(null);
                      announce(`Router geometry analysis failed for layer ${selectedLayer}.`, 'assertive');
                    } finally {
                      setRouterBusy(false);
                    }
                  }}
                  className="px-2 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[10px] font-medium text-text-primary cursor-pointer disabled:opacity-50"
                >
                  {routerBusy ? 'Analyzing…' : 'Router geometry'}
                </button>
              </div>
              {routerReport && (
                <div className="font-mono tabular-nums text-[10px] leading-relaxed text-text-muted">
                  <div>
                    router: <span className="text-accent-cyan-bright">{routerReport.orientation}</span> · evidence:{' '}
                    <span className="text-accent-amber-soft">{routerReport.evidence}</span>
                    {routerReport.deadExperts.length > 0 && ` · dead: ${routerReport.deadExperts.slice(0, 6).join(',')}`}
                    {routerReport.redundantPairs.length > 0 &&
                      ` · redundant: ${routerReport.redundantPairs
                        .slice(0, 3)
                        .map((p) => `E${p.a}≈E${p.b} (${p.cosine.toFixed(2)})`)
                        .join(', ')}`}
                    {routerReport.zLossProxy !== null && ` · z-loss≈${routerReport.zLossProxy.toFixed(2)} (synthetic)`}
                  </div>
                </div>
              )}
              {aimerReport?.layerIndex===selectedLayer && (
                <div className="font-mono tabular-nums text-[10px] leading-relaxed text-text-muted">
                  <div>
                    evidence: <span className="text-accent-amber-soft">{aimerReport.evidence}</span>
                    {aimerReport.evidence === 'approximate' && ' (capped scan; base bytes, live overlays not applied)'}
                  </div>
                  <div className="truncate">
                    {aimerOrder.slice(0, 8).map((e) => {
                      const s = aimerReport.scores.find((x) => x.expertIndex === e);
                      return `E${e}:${s?.aimer === null || s?.aimer === undefined ? 'n/a' : s.aimer.toFixed(3)}`;
                    }).join('  ')}
                    {aimerOrder.length > 8 ? ' …' : ''}
                  </div>
                </div>
              )}
            </div>

            {/* Plain-Language Findings */}
            <div className="space-y-1.5 pt-1 border-t border-border-subtle">
              <p className="text-[11px] text-text-primary leading-snug">{scan.headlineDiagnosis}</p>
              <div className="space-y-1">
                {scan.findings.map((f, i) => (
                  <div key={i} className="flex items-start gap-1.5 text-[10.5px] leading-snug">
                    {f.severity === 'critical' ? (
                      <ShieldAlert className="w-3.5 h-3.5 text-status-hazard shrink-0 mt-0.5" aria-hidden="true" />
                    ) : f.severity === 'warn' ? (
                      <AlertTriangle className="w-3.5 h-3.5 text-accent-amber shrink-0 mt-0.5" aria-hidden="true" />
                    ) : (
                      <CheckCircle2 className="w-3.5 h-3.5 text-status-nominal shrink-0 mt-0.5" aria-hidden="true" />
                    )}
                    <div className="text-text-muted">
                      <span className="text-text-primary font-medium">{f.label}: </span>
                      {f.detail}
                      <span
                        title={`Evidence: ${f.evidence}`}
                        className={`ml-1.5 inline-block rounded px-1 py-px font-mono text-[9px] uppercase tracking-wide ${
                          f.evidence ==='exact'
                            ? 'bg-status-nominal/15 text-status-nominal-soft border border-status-nominal/30'
                            : f.evidence === 'approximate'
                              ? 'bg-accent-amber/15 text-accent-amber-soft border border-accent-amber/30'
                              : f.evidence === 'synthetic'
                                ? 'bg-accent-violet/15 text-accent-violet-soft border border-accent-violet/30'
                                : 'bg-status-hazard/15 text-status-hazard-soft border border-status-hazard/30'
                        }`}
                      >
                        {f.evidence}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Active Expert Direct Remediation Controls */}
            {!isReadOnly && (
              <div className="grid grid-cols-2 gap-1.5 pt-1">
                {activeExpertStatus ? (
                  <button
                    type="button"
                    onClick={() => onRevertExpert(selectedLayer, selectedExpert)}
                    className="py-1.5 px-2 rounded bg-surface-elevated hover:bg-surface-hover border border-accent-amber/45 text-[11px] font-medium text-accent-amber-soft inline-flex items-center justify-center gap-1 cursor-pointer whitespace-nowrap"
                  >
                    <RotateCcw className="w-3 h-3" aria-hidden="true" />
                    <span>Revert Expert</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={Boolean(busyLabel)}
                    onClick={() => void onAblateExpert(selectedLayer, selectedExpert)}
                    className="py-1.5 px-2 rounded bg-status-hazard/12 hover:bg-status-hazard/22 border border-status-hazard/40 text-[11px] font-medium text-status-hazard-soft inline-flex items-center justify-center gap-1 disabled:opacity-40 cursor-pointer whitespace-nowrap"
                  >
                    <ZapOff className="w-3 h-3" aria-hidden="true" />
                    <span>Zero-Ablate</span>
                  </button>
                )}
                <button
                  type="button"
                  disabled={Boolean(busyLabel)}
                  onClick={() =>
                    onJumpToMixer({
                      donorDemoId: 'custom_donor',
                      donorLayerIndex: Math.max(0, selectedLayer),
                      targetLayerIndex: selectedLayer,
                      targetExpertIndex: selectedExpert,
                      alignmentMethod: 'coupled_svd_procrustes',
                      alpha: 0.65,
                    })
                  }
                  className="py-1.5 px-2 rounded bg-surface-elevated hover:bg-surface-hover border border-accent-cyan/45 text-[11px] font-medium text-accent-cyan-bright inline-flex items-center justify-center gap-1 disabled:opacity-40 cursor-pointer whitespace-nowrap"
                >
                  <GitMerge className="w-3 h-3" aria-hidden="true" />
                  <span>Repair in Mixer</span>
                </button>
              </div>
            )}
          </>
        ) : (
          <div className="py-4 text-center text-[11px] font-mono text-text-muted">
            {scanLoading
              ? 'Decoding Gate/Up/Down weight slices for spectral scan…'
              : 'Select an expert to compute real WeightWatcher α and SwiGLU spectral metrics.'}
          </div>
        )}
      </div>

      {/* 3a. Phase-3 BYOT Telemetry Import & HOPE Pruning Solve (offline calibration) */}
      <div className="p-3 rounded bg-surface-deep border border-border-subtle space-y-2.5" data-testid="byot-telemetry-panel">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold text-text-bright">BYOT Telemetry</span>
          <span
            title="F imported — computed offline (BYOT calibration sidecar); not measured from this checkpoint"
            className="inline-block rounded px-1.5 py-px font-mono text-[9px] uppercase tracking-wide bg-accent-violet/15 text-accent-violet-soft border border-accent-violet/30"
          >
            calibration-required
          </span>
        </div>
        <p className="text-[10.5px] text-text-muted leading-snug">
          Import an offline BYOT calibration sidecar (JSON) carrying HOPE F matrices and routed REAP
          scores, then solve HOPE pruning for blk.{selectedLayer}. F imported — computed offline.
        </p>
        <input
          type="file"
          accept=".json,application/json"
          aria-label="Import BYOT telemetry JSON"
          data-testid="byot-telemetry-input"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (file) void handleByotFile(file);
          }}
          className="block w-full text-[11px] font-mono text-text-on-tint file:mr-2 file:px-2 file:py-1 file:rounded file:bg-surface-elevated file:hover:bg-surface-hover file:border file:border-control-border file:hover:border-control-border-hover file:text-[10px] file:text-text-primary file:cursor-pointer cursor-pointer"
        />
        {byotError && (
          <InlineAlert severity="error" announceMode="none" className="px-2.5 py-1.5 text-[10.5px] font-mono leading-snug">
            {byotError}
          </InlineAlert>
        )}
        {byotTelemetry && (
          <div className="font-mono tabular-nums text-[10px] leading-relaxed text-text-muted space-y-1">
            <div>
              source: <span className="text-accent-cyan-bright">{byotFileName ?? 'imported file'}</span>
            </div>
            <div>
              HOPE F layers:{' '}
              <span className="text-text-primary">
                {byotLayersPresent.hopeLayers.length > 0
                  ? byotLayersPresent.hopeLayers.map((n) => `blk.${n}`).join(', ')
                  : 'none'}
              </span>
            </div>
            <div>
              REAP layers:{' '}
              <span className="text-text-primary">
                {byotLayersPresent.reapLayers.length > 0
                  ? byotLayersPresent.reapLayers.map((n) => `blk.${n}`).join(', ')
                  : 'none'}
              </span>
            </div>
            <div className="flex items-center gap-1.5 pt-0.5">
              <label htmlFor="byot-prune-count" className="text-text-muted">
                Prune count
              </label>
              <input
                id="byot-prune-count"
                type="number"
                min={0}
                step={1}
                value={byotPruneCount}
                onChange={(e) => {
                  const v = e.target.valueAsNumber;
                  setByotPruneCount(Number.isFinite(v) ? v : 0);
                }}
                className="w-16 px-1.5 py-1 rounded bg-surface-elevated border border-control-border hover:border-control-border-hover text-[11px] font-mono text-text-primary"
              />
              <button
                type="button"
                onClick={handleSolveHope}
                className="px-2 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[10px] font-medium text-text-primary cursor-pointer"
              >
                Solve HOPE
              </button>
            </div>
            {hopeResult && (
              <div className="leading-relaxed">
                <div>
                  objective <span className="text-accent-cyan-bright">{hopeResult.objective.toFixed(4)}</span> ·
                  greedy <span className="text-text-primary">{hopeResult.greedyObjective.toFixed(4)}</span> ·
                  {hopeResult.swaps} single swaps · {hopeResult.swapStable ? 'no improving single swap' : 'swap budget reached'} ·
                  converged{' '}
                  <span className={hopeResult.converged ? 'text-status-nominal-bright' : 'text-accent-amber-soft'}>
                    {hopeResult.converged ? 'yes' : 'no'}
                  </span>
                </div>
                <div className="truncate">
                  {useProfile?'Protected HOPE · ':''}prune:{' '}
                  {hopeResult.prunedIndices.slice(0, 12).map((n) => `E${n}`).join('  ')}
                  {hopeResult.prunedIndices.length > 12 ? ' …' : ''}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* 3b. Real Multi-Expert Layer Deep Batch Sweep */}
      <div className="p-3 rounded bg-surface-deep border border-border-subtle space-y-2.5" data-testid="layer-deep-batch-scan">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-xs font-semibold text-text-bright truncate">
              Layer Weight Sweep · blk.{selectedLayer}
            </div>
            <div className="text-[10px] text-text-muted">
              Decodes real Gate/Up/Down slices across Top-K, weak &amp; strided experts
            </div>
          </div>
          <button
            type="button"
            disabled={layerScanProgress !== null}
            onClick={() => void runLayerBatchScan()}
            className="px-2.5 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-accent-cyan/45 text-[10.5px] font-mono text-accent-cyan-bright inline-flex items-center gap-1 cursor-pointer disabled:opacity-45 shrink-0 whitespace-nowrap"
          >
            <RefreshCw className={`w-3 h-3 ${layerScanProgress ?'animate-spin' : ''}`} aria-hidden="true" />
            <span>
              {layerScanProgress
                ? `${layerScanProgress.done}/${layerScanProgress.total}`
                : layerDeepScan
                  ? 'Rescan Layer'
                  : 'Scan Layer Experts'}
            </span>
          </button>
        </div>

        {layerScanProgress && (
          <ProgressBar
            label={`Layer ${selectedLayer} expert scan`}
            value={Math.round((layerScanProgress.done / Math.max(1, layerScanProgress.total)) * 100)}
            valueText={`${layerScanProgress.done} of ${layerScanProgress.total} experts scanned`}
            data-testid="moe-layer-scan-progressbar"
          />
        )}

        {layerDeepScan && (
          <div className="space-y-2 pt-1 border-t border-border-subtle">
            <p className="text-[10.5px] text-text-on-tint leading-snug">{layerDeepScan.summaryText}</p>
            <div className="grid grid-cols-4 gap-1.5 font-mono tabular-nums text-[10px]">
              <div>
                <div className="text-[9px] text-text-muted">Mean α</div>
                <div className="font-bold text-text-bright">{layerDeepScan.meanAlpha.toFixed(2)}</div>
              </div>
              <div>
                <div className="text-[9px] text-text-muted">Mean Rank</div>
                <div className="font-bold text-accent-cyan-bright">
                  {(layerDeepScan.meanEffectiveRankRatio * 100).toFixed(0)}%
                </div>
              </div>
              <div>
                <div className="text-[9px] text-text-muted">Super-Exp</div>
                <div className={`font-bold ${layerDeepScan.superExpertIndices.length > 0 ?'text-accent-amber-soft' : 'text-text-muted'}`}>
                  {layerDeepScan.superExpertIndices.length}
                </div>
              </div>
              <div>
                <div className="text-[9px] text-text-muted">Quant Risk</div>
                <div className={`font-bold ${layerDeepScan.meanQuantRiskScore >= 60 ?'text-status-hazard-soft' : 'text-status-nominal-bright'}`}>
                  {layerDeepScan.meanQuantRiskScore}/100
                </div>
              </div>
            </div>

            <div className="divide-y divide-border-subtle border border-border-subtle rounded bg-obsidian max-h-[168px] overflow-y-auto font-mono tabular-nums text-[10px]">
              {layerDeepScan.rows.map((r) => {
                const isSel = r.expertIndex === selectedExpert;
                const tag =
                  r.spectralZone === 'dead_zero' || r.spectralZone === 'rank_collapsed'
                    ? { text: 'Collapsed', cls: 'text-status-hazard-soft' }
                    : r.isSuperExpertCandidate
                      ? { text: 'Super-Exp', cls: 'text-accent-amber-soft' }
                      : r.quantRiskTier === 'high'
                        ? { text: 'High Q-Risk', cls: 'text-accent-amber-soft' }
                        : r.isTopK
                          ? { text: 'Top-K', cls: 'text-status-nominal-bright' }
                          : { text: 'Nominal', cls: 'text-text-muted' };
                return (
                  <ToggleChip
                    key={r.expertIndex}
                    pressed={isSel}
                    onClick={() => onSelectExpert(selectedLayer, r.expertIndex)}
                    className={`w-full px-2 py-1.5 flex items-center justify-between gap-2 text-left cursor-pointer ${
                      isSel ?'bg-accent-cyan/15' : 'hover:bg-surface-elevated'
                    }`}
                  >
                    <span className="text-text-bright font-semibold shrink-0">E{r.expertIndex}</span>
                    <span className="text-text-muted truncate">
                      α {r.weightWatcherAlpha.toFixed(2)} · R {(r.effectiveRankRatio * 100).toFixed(0)}% · Q-Risk {r.quantRiskScore}
                    </span>
                    <span className={`shrink-0 ${tag.cls}`}>{tag.text}</span>
                  </ToggleChip>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* 4. Layer-Safe Remediation Strategy CTA */}
      {!isReadOnly && (
        <button
          type="button"
          onClick={handleQueueLayerRemediation}
          className="w-full py-2 px-3 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold inline-flex items-center justify-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap"
        >
          <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
          <span className="truncate">Queue MESA-Safe Rescue for blk.{selectedLayer} in Strategy</span>
        </button>
      )}

      {/* 5. Expert Health Triage Roster (Layer vs Global × Category) */}
      <div className="space-y-2 pt-2 border-t border-border-subtle">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold text-text-primary">Expert Triage</span>
          <ToggleGroup
            ariaLabel="Triage scope"
            className="flex items-center gap-1 bg-surface-deep border border-border-subtle rounded p-0.5 text-[10px] font-mono"
          >
            <ToggleChip
              pressed={triageScope === 'layer'}
              onClick={() => setTriageScope('layer')}
              className={`px-2 py-0.5 rounded border cursor-pointer whitespace-nowrap ${
                triageScope === 'layer'
                  ? 'bg-surface-elevated border-transparent text-accent-cyan-bright'
                  : 'bg-transparent border-transparent text-text-muted hover:text-text-primary'
              }`}
            >
              blk.{selectedLayer}
            </ToggleChip>
            <ToggleChip
              pressed={triageScope === 'global'}
              onClick={() => setTriageScope('global')}
              className={`px-2 py-0.5 rounded border cursor-pointer whitespace-nowrap ${
                triageScope === 'global'
                  ? 'bg-surface-elevated border-transparent text-accent-cyan-bright'
                  : 'bg-transparent border-transparent text-text-muted hover:text-text-primary'
              }`}
            >
              All {moeArchitecture.layerCount}L
            </ToggleChip>
          </ToggleGroup>
        </div>

        {/* Category Filter Tabs */}
        <ToggleGroup ariaLabel="Filter triage experts by category" className="grid grid-cols-4 gap-1 text-[10px] font-mono">
          {(
            [
              { id: 'degrading', label: `Bad (${moeHealthReport.degradingCount})` },
              { id: 'redundant', label: `Prune (${moeHealthReport.redundantCount})` },
              { id: 'best', label: `Best (${moeHealthReport.bestCount})` },
              { id: 'all', label: 'All' },
            ] as const
          ).map((cat) => (
            <ToggleChip
              key={cat.id}
              pressed={triageCategory === cat.id}
              onClick={() => setTriageCategory(cat.id)}
              className={`py-1 px-1 rounded border cursor-pointer whitespace-nowrap truncate ${
                triageCategory === cat.id
                  ? 'bg-surface-elevated border-accent-cyan/55 text-text-bright'
                  : 'bg-surface-deep border-control-border hover:border-control-border-hover text-text-muted hover:text-text-primary'
              }`}
            >
              {cat.label}
            </ToggleChip>
          ))}
        </ToggleGroup>

        <div className="divide-y divide-border-subtle border border-border-subtle rounded bg-surface-deep max-h-[260px] overflow-y-auto">
          {triageList.length === 0 ? (
            <div className="p-4 text-center text-[11px] font-mono text-text-muted">
              No {triageCategory} experts in {triageScope === 'layer' ? `blk.${selectedLayer}` : 'this model'}.
            </div>
          ) : (
            triageList.map((m) => {
              const isSel = m.layerIndex === selectedLayer && m.expertIndex === selectedExpert;
              const qColor =
                m.grade === 'best'
                  ? 'text-status-nominal-bright'
                  : m.grade === 'degrading'
                    ? 'text-status-hazard-soft'
                    : m.grade === 'redundant'
                      ? 'text-accent-amber-soft'
                      : 'text-accent-cyan-soft';
              return (
                <div
                  key={`${m.layerIndex}:${m.expertIndex}`}
                  className={`px-2.5 py-2 space-y-1 transition-colors ${
                    isSel ?'bg-accent-cyan/12' : 'hover:bg-surface-elevated'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                    <button
                      type="button"
                      onClick={() => onSelectExpert(m.layerIndex, m.expertIndex)}
                      className="text-left text-text-bright font-semibold tabular-nums hover:text-accent-cyan-bright cursor-pointer"
                    >
                      L{m.layerIndex} · E{m.expertIndex}
                    </button>
                    <div className="flex items-center gap-2 shrink-0">
                      <span className={`font-bold tabular-nums ${qColor}`}>
                        {m.qualityScore !== null ? `Q ${m.qualityScore}` : 'n-a'}
                      </span>
                      {m.grade === 'best' ? (
                        <button
                          type="button"
                          onClick={() => void onCopyExpert(m.layerIndex, m.expertIndex)}
                          className="px-1.5 py-0.5 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[10px] text-accent-cyan-bright inline-flex items-center gap-1 cursor-pointer"
                        >
                          <ClipboardCopy className="w-2.5 h-2.5" aria-hidden="true" />
                          <span>Copy</span>
                        </button>
                      ) : !isReadOnly ? (
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            disabled={Boolean(busyLabel)}
                            onClick={() => {
                              onSelectExpert(m.layerIndex, m.expertIndex);
                              void onAblateExpert(m.layerIndex, m.expertIndex);
                            }}
                            className="px-1.5 py-0.5 rounded bg-status-hazard/15 hover:bg-status-hazard/25 border border-status-hazard/40 text-[10px] text-status-hazard-soft cursor-pointer"
                          >
                            Ablate
                          </button>
                          <button
                            type="button"
                            disabled={Boolean(busyLabel)}
                            onClick={() => {
                              onSelectExpert(m.layerIndex, m.expertIndex);
                              void onRepairWithDonor(m.layerIndex, m.expertIndex);
                            }}
                            className="px-1.5 py-0.5 rounded bg-surface-elevated hover:bg-surface-hover border border-accent-cyan/40 text-[10px] text-accent-cyan-bright cursor-pointer"
                          >
                            Repair
                          </button>
                        </div>
                      ) : null}
                    </div>
                  </div>
                  <div className="text-[10px] font-mono text-text-muted tabular-nums">
                    REAP {m.reapScore.toFixed(2)} · HOPE {m.hopeUniqueness.toFixed(2)} · SwiGLU{' '}
                    {m.swigluBalance.toFixed(2)} · κ-Risk {(m.kurtosisRisk * 100).toFixed(0)}%
                  </div>
                  <div className="text-[10.5px] text-text-muted leading-snug">{m.reason}</div>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* 6. Collapsible Research Citations & Metric Guide */}
      <div className="border-t border-border-subtle pt-2">
        <button
          type="button"
          aria-expanded={showMethodology}
          onClick={() => setShowMethodology((v) => !v)}
          className="w-full flex items-center justify-between py-1 text-xs font-medium text-text-muted hover:text-text-bright cursor-pointer"
        >
          <span className="inline-flex items-center gap-1.5">
            <BookOpen className="w-3.5 h-3.5 text-accent-cyan" aria-hidden="true" />
            <span>Diagnostic Methodology &amp; Research Basis ({MOE_HEALTH_RESEARCH_PAPERS.length})</span>
          </span>
          {showMethodology ? (
            <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
          )}
        </button>

        {showMethodology && (
          <div className="mt-2 space-y-2">
            {MOE_HEALTH_RESEARCH_PAPERS.map((paper) => (
              <div key={paper.id} className="p-2.5 rounded bg-surface-deep border border-border-subtle space-y-0.5">
                <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5 text-[11px]">
                  <span className="font-semibold text-text-bright">{paper.shortName}</span>
                  <span className="font-mono text-[9.5px] text-text-muted">{paper.citation}</span>
                </div>
                <div className="text-[10.5px] text-text-muted leading-snug">{paper.metricRole}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
