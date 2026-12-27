import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  CheckSquare,
  GitBranch,
  Layers,
  Lock,
  Plus,
  RefreshCw,
  Square,
  Unlock,
} from 'lucide-react';
import {
  AlignedExpertCandidate,
  ExpertStrategyRule,
  ExpertSwapSuitability,
  ModelLayerAlignmentMap,
  StrategyDonorId,
} from '../core/expertStrategy';
import { MoEArchitectureInfo } from '../core/moeEngine';
import { AccessibleChartFrame } from './a11y/AccessibleChartFrame';
import { useChartKeyboardNav } from './a11y/useChartKeyboardNav';
import {
  getNamespacedPatternId,
  VISUAL_ENCODING_TOKENS,
  VisualEncodingKey,
} from '../core/visualEncoding';
import { EncodingLegend, EncodingSvgPatternDefs } from './EncodingLegend';

interface LayerAlignmentMapViewProps {
  moeArchitecture: MoEArchitectureInfo;
  selectedLayer: number;
  selectedExpert: number;
  editRevision: number;
  donorDemoId: StrategyDonorId;
  onDonorDemoIdChange: (id: StrategyDonorId) => void;
  hasCustomDonor?: boolean;
  customDonorLabel?: string;
  queuedLayers: Set<number>;
  buildMoeLayerAlignmentMap: (donorDemoId: StrategyDonorId) => Promise<ModelLayerAlignmentMap | null>;
  evaluateMoeAlignedLayerExperts: (
    donorDemoId: StrategyDonorId,
    activeLayerIndex: number,
    donorLayerIndex: number,
  ) => Promise<AlignedExpertCandidate[]>;
  onSelectExpert: (layerIndex: number, expertIndex: number) => void;
  onAddSelectionToStrategy: (rule: Omit<ExpertStrategyRule, 'id'>) => void;
}

const ALIGNMENT_DONOR_OPTIONS: { id: StrategyDonorId; label: string; tag: string }[] = [
  { id: 'inkling_26b_nvfp4', label: 'Inkling-2-Mini 26B · NVFP4', tag: '48L Dense 40Q/8KV · 32 Clusters' },
  { id: 'bigllm_26b_stream', label: 'Inkling-2-Mini 26B · Q4_K_M', tag: '48L Dense 40Q/8KV · Q4_K' },
  { id: 'deepseek_v4_1_flash_nvfp4', label: 'DeepSeek-V4.1-Flash · NVFP4 [Live HF]', tag: '40L CED · 384E+Shared' },
  { id: 'kimi_k3_1_pro_nvfp4', label: 'Kimi-K3.1-Pro · NVFP4 [Live HF]', tag: '93L KDA/DSA · 896E+Shared' },
  { id: 'glm_5_3_nvfp4', label: 'GLM-5.3 · NVFP4 [Live HF]', tag: '78L DSA · 256E+Shared' },
  { id: 'qwen4_nvfp4', label: 'Qwen4-35B-A3B · NVFP4 [Live HF]', tag: '40L Hybrid · 256E' },
  { id: 'ergo_1_nvfp4', label: 'Amazon Ergo-1.0 · NVFP4 [Live HF]', tag: '64L Ergo · 256E' },
  { id: 'qwen4_35b_a3b_coder_nvfp4', label: 'Qwen4-35B-A3B-Coder · NVFP4', tag: '48L MoE 32Q/4KV · 128E' },
  { id: 'bigllm_2b_stream', label: 'Inkling-2-Mini 2B · Q4_K_M', tag: '24L Dense 16Q/4KV' },
  { id: 'qwen4_35b_a3b_nvfp4', label: 'Qwen4-35B-A3B · NVFP4', tag: '48L MoE 32Q/4KV · 128E' },
];

type SuitabilityFilter = 'all' | 'prime_swap' | 'compatible' | 'selected';

function suitabilityMeta(s: ExpertSwapSuitability): { label: string; text: string; bar: string } {
  if (s === 'prime_swap') return { label: 'Prime Swap', text: 'text-status-nominal-bright', bar: 'bg-status-nominal' };
  if (s === 'compatible') return { label: 'Compatible', text: 'text-accent-sky', bar: 'bg-accent-sky' };
  if (s === 'caution') return { label: 'Caution', text: 'text-accent-amber-soft', bar: 'bg-accent-amber' };
  return { label: 'Protected', text: 'text-status-hazard-soft', bar: 'bg-status-hazard' };
}

export function LayerAlignmentMapView({
  moeArchitecture,
  selectedLayer,
  selectedExpert,
  editRevision,
  donorDemoId,
  onDonorDemoIdChange,
  hasCustomDonor = false,
  customDonorLabel,
  queuedLayers,
  buildMoeLayerAlignmentMap,
  evaluateMoeAlignedLayerExperts,
  onSelectExpert,
  onAddSelectionToStrategy,
}: LayerAlignmentMapViewProps) {
  const [alignMap, setAlignMap] = useState<ModelLayerAlignmentMap | null>(null);
  const [mapLoading, setMapLoading] = useState<boolean>(false);
  const [autoSyncDepth, setAutoSyncDepth] = useState<boolean>(true);
  const [manualDonorLayer, setManualDonorLayer] = useState<number>(selectedLayer);
  const [candidates, setCandidates] = useState<AlignedExpertCandidate[]>([]);
  const [candidatesLoading, setCandidatesLoading] = useState<boolean>(false);
  const [filterMode, setFilterMode] = useState<SuitabilityFilter>('all');
  const [pickedExperts, setPickedExperts] = useState<Set<number>>(new Set());
  const [hoveredKvGroup, setHoveredKvGroup] = useState<number | null>(null);
  const patternNamespace = useId();

  // Build structural Layer Alignment Map whenever active model or donor model changes
  useEffect(() => {
    let alive = true;
    setMapLoading(true);
    buildMoeLayerAlignmentMap(donorDemoId)
      .then((res) => {
        if (!alive) return;
        setAlignMap(res);
        setMapLoading(false);
      })
      .catch(() => {
        if (alive) setMapLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [donorDemoId, moeArchitecture.modelId, buildMoeLayerAlignmentMap]);

  const activeLayerEntry = useMemo(() => {
    if (!alignMap) return null;
    return alignMap.layers.find((l) => l.activeLayerIndex === selectedLayer) ?? alignMap.layers[0] ?? null;
  }, [alignMap, selectedLayer]);

  const effectiveDonorLayer = useMemo(() => {
    if (!alignMap) return 0;
    const maxD = Math.max(0, alignMap.donorLayerCount - 1);
    if (autoSyncDepth && activeLayerEntry) {
      return Math.min(maxD, activeLayerEntry.donorLayerIndex);
    }
    return Math.max(0, Math.min(maxD, manualDonorLayer));
  }, [alignMap, autoSyncDepth, activeLayerEntry, manualDonorLayer]);

  // Keep manual donor layer aligned when auto-sync is enabled
  useEffect(() => {
    if (autoSyncDepth && activeLayerEntry) {
      setManualDonorLayer(activeLayerEntry.donorLayerIndex);
    }
  }, [autoSyncDepth, activeLayerEntry]);

  // Clear picked experts when changing active layer or donor model
  useEffect(() => {
    setPickedExperts(new Set());
  }, [selectedLayer, donorDemoId, moeArchitecture.modelId]);

  const [focusedKvIdx, setFocusedKvIdx] = useState<number | null>(null);
  const [focusedExpertIdx, setFocusedExpertIdx] = useState<number | null>(null);
  const [alignmentAnnouncement, setAlignmentAnnouncement] = useState('');
  const expertRectRefs = useRef<Map<number, SVGRectElement>>(new Map());

  const kvGroupCount = Math.min(8, alignMap?.attentionGroups.length ?? 0);
  const activeRovingKvIdx = focusedKvIdx ?? hoveredKvGroup ?? 0;

  const { setItemRef: setKvGroupRef, handleKeyDown: handleKvKeyDown } = useChartKeyboardNav({
    count: kvGroupCount,
    activeIndex: activeRovingKvIdx,
    orientation: 'both',
    onIndexChange: (nextIdx) => {
      setFocusedKvIdx(nextIdx);
      setHoveredKvGroup(nextIdx);
      const g = alignMap?.attentionGroups[nextIdx];
      if (g) {
        setAlignmentAnnouncement(
          `Active KV head group ${g.activeKvIndex}, queries ${g.activeQRange[0]} to ${g.activeQRange[1]}, aligned with donor KV ${g.donorKvRange[0]} to ${g.donorKvRange[1]}`,
        );
      }
    },
    onActivate: (idx) => {
      setHoveredKvGroup((cur) => (cur === idx ? null : idx));
    },
  });

  const focusExpertCell = useCallback((idx: number) => {
    const el = expertRectRefs.current.get(idx);
    if (el) el.focus();
  }, []);

  // Probe cross-compatible experts for the aligned (activeLayer, donorLayer) pair
  useEffect(() => {
    if (!alignMap) return;
    let alive = true;
    setCandidatesLoading(true);
    evaluateMoeAlignedLayerExperts(donorDemoId, selectedLayer, effectiveDonorLayer)
      .then((list) => {
        if (!alive) return;
        setCandidates(list);
        setCandidatesLoading(false);
      })
      .catch(() => {
        if (alive) setCandidatesLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [alignMap, donorDemoId, selectedLayer, effectiveDonorLayer, editRevision, evaluateMoeAlignedLayerExperts]);

  const sortedCandidates = useMemo(() => {
    const list = candidates.filter((c) => {
      if (filterMode === 'prime_swap') return c.suitability === 'prime_swap';
      if (filterMode === 'compatible') return c.suitability === 'prime_swap' || c.suitability === 'compatible';
      if (filterMode === 'selected') return pickedExperts.has(c.expertIndex);
      return true;
    });
    return [...list].sort((a, b) => {
      const aSel = pickedExperts.has(a.expertIndex) ? 1 : 0;
      const bSel = pickedExperts.has(b.expertIndex) ? 1 : 0;
      if (aSel !== bSel) return bSel - aSel;
      return b.compatScore - a.compatScore;
    });
  }, [candidates, filterMode, pickedExperts]);

  const counts = useMemo(() => {
    let prime = 0;
    let compat = 0;
    for (const c of candidates) {
      if (c.suitability === 'prime_swap') prime++;
      if (c.suitability === 'prime_swap' || c.suitability === 'compatible') compat++;
    }
    return { prime, compat };
  }, [candidates]);

  const focusedCandidate = useMemo(
    () => candidates.find((c) => c.expertIndex === selectedExpert) ?? sortedCandidates[0] ?? null,
    [candidates, selectedExpert, sortedCandidates],
  );

  const toggleExpertSelection = (expertIdx: number) => {
    setPickedExperts((prev) => {
      const next = new Set(prev);
      if (next.has(expertIdx)) next.delete(expertIdx);
      else next.add(expertIdx);
      return next;
    });
    onSelectExpert(selectedLayer, expertIdx);
  };

  const selectTopPrime = (limit: number) => {
    const top = [...candidates]
      .filter((c) => c.suitability === 'prime_swap' || c.suitability === 'compatible')
      .sort((a, b) => b.compatScore - a.compatScore)
      .slice(0, limit);
    setPickedExperts(new Set(top.map((t) => t.expertIndex)));
    if (top[0]) onSelectExpert(selectedLayer, top[0].expertIndex);
  };

  const handleSendToStrategy = () => {
    const pickedArr = Array.from(pickedExperts).sort((a, b) => a - b);
    if (pickedArr.length === 0 || !alignMap) return;
    const pickedObjs = pickedArr
      .map((idx) => candidates.find((c) => c.expertIndex === idx))
      .filter((c): c is AlignedExpertCandidate => Boolean(c));

    // Average recommended per-projection ratios across manually picked experts
    const n = Math.max(1, pickedObjs.length);
    const avgGate = Number((pickedObjs.reduce((s, c) => s + c.suggestedRatios.gate, 0) / n).toFixed(2));
    const avgUp = Number((pickedObjs.reduce((s, c) => s + c.suggestedRatios.up, 0) / n).toFixed(2));
    const avgDown = Number((pickedObjs.reduce((s, c) => s + c.suggestedRatios.down, 0) / n).toFixed(2));
    const firstSlot = pickedObjs[0]?.recommendedDonorSlot ?? 0;

    const donorShort = donorDemoId.includes('inkling')
      ? 'Inkling'
      : donorDemoId.includes('coder')
        ? 'Qwen-Coder'
        : 'Donor';

    onAddSelectionToStrategy({
      label: `Aligned ${donorShort} blk.${effectiveDonorLayer} → blk.${selectedLayer} (${pickedArr.length}E)`,
      enabled: true,
      donorDemoId,
      targetLayerStart: selectedLayer,
      targetLayerEnd: selectedLayer,
      targetExperts: pickedArr,
      donorLayerMapping: autoSyncDepth ? 'depth_proportional' : 'fixed_layer',
      fixedDonorLayer: effectiveDonorLayer,
      donorSlotMapping: pickedArr.length === 1 ? 'fixed_cluster' : 'matched_stride',
      donorSlotStart: firstSlot,
      alignmentMethod: 'coupled_svd_procrustes',
      gateRatio: avgGate,
      upRatio: avgUp,
      downRatio: avgDown,
      rmsEnergyMatch: true,
      tiesTrimPercent: 25,
    });
  };

  const minLayer = moeArchitecture.layers[0]?.layerIndex ?? 0;
  const maxLayer =
    moeArchitecture.layers[moeArchitecture.layers.length - 1]?.layerIndex ??
    Math.max(0, moeArchitecture.layerCount - 1);

  const donorOptions = useMemo(() => {
    if (!hasCustomDonor) return ALIGNMENT_DONOR_OPTIONS;
    return [
      {
        id: 'custom_donor' as StrategyDonorId,
        label: `Loaded Local Donor · ${customDonorLabel ?? 'Compare Checkpoint'}`,
        tag: 'Local Disk / Custom',
      },
      ...ALIGNMENT_DONOR_OPTIONS,
    ];
  }, [hasCustomDonor, customDonorLabel]);

  return (
    <div className="space-y-3" data-testid="layer-alignment-map-view">
      {/* Architecture Pair & Block Alignment Controls */}
      <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-text-bright">
            <GitBranch className="w-3.5 h-3.5 text-accent-cyan-bright" aria-hidden="true" />
            <span>Layer Alignment Map</span>
          </span>
          <span className="text-[11px] font-mono text-text-muted tabular-nums">
            {mapLoading ? 'Mapping…' : `blk.${selectedLayer} ↔ blk.${effectiveDonorLayer}`}
          </span>
        </div>

        <label className="block space-y-1">
          <span className="text-[11px] font-mono text-text-muted">Donor Architecture to Align</span>
          <select
            aria-label="Alignment map donor architecture"
            value={donorDemoId}
            onChange={(e) => onDonorDemoIdChange(e.target.value as StrategyDonorId)}
            className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2.5 py-1.5 text-xs font-mono text-text-bright focus:border-accent-cyan"
          >
            {donorOptions.map((opt) => (
              <option key={opt.id} value={opt.id}>
                {opt.label} ({opt.tag})
              </option>
            ))}
          </select>
        </label>

        <div className="grid grid-cols-3 gap-2 items-end text-[11px] font-mono">
          <label className="space-y-1">
            <span className="text-[10px] text-text-muted">Active Block</span>
            <input
              type="number"
              aria-label="Alignment active block"
              min={minLayer}
              max={maxLayer}
              value={selectedLayer}
              onChange={(e) => {
                const v = Number.parseInt(e.target.value, 10);
                if (Number.isFinite(v)) {
                  onSelectExpert(Math.max(minLayer, Math.min(maxLayer, v)), selectedExpert);
                }
              }}
              className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-text-bright tabular-nums"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[10px] text-text-muted">Donor Block</span>
            <input
              type="number"
              aria-label="Alignment donor block"
              min={0}
              max={Math.max(0, (alignMap?.donorLayerCount ?? 48) - 1)}
              value={effectiveDonorLayer}
              disabled={autoSyncDepth}
              onChange={(e) => {
                const v = Number.parseInt(e.target.value, 10);
                if (Number.isFinite(v)) {
                  setManualDonorLayer(Math.max(0, Math.min((alignMap?.donorLayerCount ?? 48) - 1, v)));
                }
              }}
              className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-text-bright disabled:opacity-50 tabular-nums"
            />
          </label>
          <button
            type="button"
            onClick={() => setAutoSyncDepth((v) => !v)}
            className={`py-1 px-2 rounded border text-[10px] font-mono whitespace-nowrap cursor-pointer transition-colors ${
              autoSyncDepth
                ? 'bg-accent-cyan/15 border-accent-cyan/50 text-accent-cyan-bright'
                : 'bg-surface-elevated border-control-border hover:border-control-border-hover text-text-muted'
            }`}
          >
            {autoSyncDepth ? 'Depth Sync: On' : 'Manual Block'}
          </button>
        </div>
      </div>

      {/* Precision SVG Visual Schematic: Attention Heads & FFN Block Alignment */}
      {alignMap && (
        <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2.5">
          <div className="flex items-center justify-between text-[11px] font-mono">
            <span className="text-accent-cyan-bright font-semibold truncate">
              {alignMap.activeArch} · blk.{selectedLayer}
            </span>
            <span className="text-text-muted">vs</span>
            <span className="text-accent-violet-soft font-semibold truncate">
              {alignMap.donorArch} · blk.{effectiveDonorLayer}
            </span>
          </div>

          <div className="rounded border border-border-subtle bg-obsidian p-1.5">
            <AccessibleChartFrame announcement={alignmentAnnouncement}>
            <svg
              viewBox="0 0 420 226"
              className="w-full h-auto block"
              role="group"
              aria-label={`Interactive alignment diagram of ${alignMap.activeArch} attention heads and MoE experts against ${alignMap.donorArch} attention heads and feed-forward clusters`}
            >
              <defs>
                <EncodingSvgPatternDefs
                  namespace={patternNamespace}
                  tokenKeys={[
                    'suitability_prime_swap',
                    'suitability_compatible',
                    'suitability_caution',
                    'suitability_protected',
                  ]}
                />
              </defs>
              {/* Subtle column headers */}
              <text x="10" y="13" fill="#22D3EE" fontSize="8.5" fontFamily="monospace" fontWeight="700">
                ACTIVE ({alignMap.activeAttention.hiddenDim}d)
              </text>
              <text x="210" y="13" fill="#94A3B8" fontSize="8" fontFamily="monospace" textAnchor="middle">
                BLOCK BRIDGE
              </text>
              <text x="410" y="13" fill="#D8B4FE" fontSize="8.5" fontFamily="monospace" fontWeight="700" textAnchor="end">
                DONOR ({alignMap.donorAttention.hiddenDim}d)
              </text>

              {/* ================= SECTION A: ATTENTION HEADS ================= */}
              {/* Left Active Attention Box */}
              <rect x="8" y="21" width="136" height="86" rx="4" fill="#0E1422" stroke="#1E293B" strokeWidth="1" />
              <text x="15" y="34" fill="#E2E8F0" fontSize="8.5" fontFamily="monospace" fontWeight="700">
                Attention · GQA {alignMap.activeAttention.gqaGroupSize}:1
              </text>
              <text x="15" y="45" fill="#94A3B8" fontSize="7.5" fontFamily="monospace">
                {alignMap.activeAttention.qHeads}Q / {alignMap.activeAttention.kvHeads}KV · d={alignMap.activeAttention.headDim}
                {alignMap.activeAttention.hasQKNorm ? ' · QKN' : ''}
              </text>

              {/* Active KV head groups */}
              {alignMap.attentionGroups.slice(0, 8).map((g, idx, arr) => {
                const slotH = 50 / Math.max(1, arr.length);
                const y = 51 + idx * slotH;
                const isHov = hoveredKvGroup === idx;
                const isFocused = focusedKvIdx === idx;
                return (
                  <g
                    key={`akv_${idx}`}
                    ref={setKvGroupRef(idx)}
                    role="button"
                    tabIndex={idx === activeRovingKvIdx ? 0 : -1}
                    aria-label={`Active KV head group ${g.activeKvIndex}, queries ${g.activeQRange[0]} to ${g.activeQRange[1]}, maps to donor KV ${g.donorKvRange[0]} to ${g.donorKvRange[1]}`}
                    aria-pressed={isHov}
                    onFocus={() => {
                      setFocusedKvIdx(idx);
                      setHoveredKvGroup(idx);
                      setAlignmentAnnouncement(
                        `Active KV head group ${g.activeKvIndex}, queries ${g.activeQRange[0]} to ${g.activeQRange[1]}, aligned with donor KV ${g.donorKvRange[0]} to ${g.donorKvRange[1]}`,
                      );
                    }}
                    onBlur={() => {
                      setFocusedKvIdx((cur) => (cur === idx ? null : cur));
                      setHoveredKvGroup((cur) => (cur === idx ? null : cur));
                    }}
                    onKeyDown={(e) => handleKvKeyDown(e, idx, true)}
                    onClick={() => setHoveredKvGroup((cur) => (cur === idx ? null : idx))}
                    onMouseEnter={() => setHoveredKvGroup(idx)}
                    onMouseLeave={() => {
                      if (focusedKvIdx === null) setHoveredKvGroup(null);
                    }}
                    className="cursor-pointer focus:outline-none"
                  >
                    <rect
                      x="15"
                      y={y + 1}
                      width="122"
                      height={Math.max(4, slotH - 2.5)}
                      rx="2"
                      fill={isHov ? '#164E63' : '#132238'}
                      stroke={isFocused ? '#F8FAFC' : isHov ? '#22D3EE' : '#1E3A5F'}
                      strokeWidth={isFocused ? '1.6' : '0.9'}
                    />
                    <text
                      x="20"
                      y={y + slotH * 0.68}
                      fill={isHov ? '#F8FAFC' : '#7DD3FC'}
                      fontSize="7"
                      fontFamily="monospace"
                    >
                      KV{g.activeKvIndex} → Q{g.activeQRange[0]}–{g.activeQRange[1]}
                    </text>
                  </g>
                );
              })}

              {/* Right Donor Attention Box */}
              <rect x="276" y="21" width="136" height="86" rx="4" fill="#131020" stroke="#2B2142" strokeWidth="1" />
              <text x="283" y="34" fill="#E2E8F0" fontSize="8.5" fontFamily="monospace" fontWeight="700">
                Attention · GQA {alignMap.donorAttention.gqaGroupSize}:1
              </text>
              <text x="283" y="45" fill="#94A3B8" fontSize="7.5" fontFamily="monospace">
                {alignMap.donorAttention.qHeads}Q / {alignMap.donorAttention.kvHeads}KV · d={alignMap.donorAttention.headDim}
                {alignMap.donorAttention.hasQKNorm ? ' · QKN' : ''}
              </text>

              {/* Donor KV head groups (clean 2-col × 4-row grid when >4 KV heads to prevent vertical crowding) */}
              {Array.from({ length: Math.min(8, alignMap.donorAttention.kvHeads) }, (_, dKv) => {
                const count = Math.min(8, alignMap.donorAttention.kvHeads);
                const useTwoCols = count > 4;
                const rows = useTwoCols ? Math.ceil(count / 2) : count;
                const col = useTwoCols ? Math.floor(dKv / rows) : 0;
                const row = useTwoCols ? dKv % rows : dKv;
                const slotH = 50 / Math.max(1, rows);
                const x = useTwoCols ? 283 + col * 62 : 283;
                const w = useTwoCols ? 60 : 122;
                const y = 51 + row * slotH;
                const dGroup = Math.max(1, Math.round(alignMap.donorAttention.qHeads / Math.max(1, alignMap.donorAttention.kvHeads)));
                const highlighted =
                  hoveredKvGroup !== null &&
                  alignMap.attentionGroups[hoveredKvGroup] &&
                  dKv >= alignMap.attentionGroups[hoveredKvGroup].donorKvRange[0] &&
                  dKv <= alignMap.attentionGroups[hoveredKvGroup].donorKvRange[1];
                const qStart = dKv * dGroup;
                const qEnd = Math.min(alignMap.donorAttention.qHeads - 1, (dKv + 1) * dGroup - 1);
                return (
                  <g key={`dkv_${dKv}`}>
                    <rect
                      x={x}
                      y={y + 1}
                      width={w}
                      height={Math.max(4, slotH - 2.5)}
                      rx="2"
                      fill={highlighted ? '#3B1F5E' : '#1B1630'}
                      stroke={highlighted ? '#C084FC' : '#31254D'}
                      strokeWidth="0.85"
                    />
                    <text
                      x={x + 4}
                      y={y + slotH * 0.68}
                      fill={highlighted ? '#F8FAFC' : '#C4B5FD'}
                      fontSize={useTwoCols ? '6.4' : '7'}
                      fontFamily="monospace"
                    >
                      {useTwoCols ? `KV${dKv} Q${qStart}-${qEnd}` : `KV${dKv} → Q${qStart}–${qEnd}`}
                    </text>
                  </g>
                );
              })}

              {/* Center Attention Conduits */}
              {alignMap.attentionGroups.slice(0, 8).map((_g, idx, arr) => {
                const aSlotH = 50 / Math.max(1, arr.length);
                const y1 = 51 + idx * aSlotH + aSlotH * 0.5;
                const dCount = Math.min(8, alignMap.donorAttention.kvHeads);
                const dRows = dCount > 4 ? Math.ceil(dCount / 2) : dCount;
                const dSlotH = 50 / Math.max(1, dRows);
                const y2 = 51 + (idx % dRows) * dSlotH + dSlotH * 0.5;
                const isHov = hoveredKvGroup === idx;
                const stroke = alignMap.attentionLocked
                  ? isHov
                    ? '#F59E0B'
                    : '#F43F5E'
                  : isHov
                    ? '#34D399'
                    : '#10B981';
                return (
                  <path
                    key={`acon_${idx}`}
                    d={`M 144 ${y1} C 185 ${y1}, 235 ${y2}, 276 ${y2}`}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={isHov ? 1.8 : 1.1}
                    strokeOpacity={isHov ? 0.95 : 0.55}
                    strokeDasharray={alignMap.attentionLocked ? '3 3' : undefined}
                  />
                );
              })}

              {/* Center Attention Status Tag */}
              <rect
                x="166"
                y="54"
                width="88"
                height="20"
                rx="3"
                fill="#0B0F17"
                stroke={alignMap.attentionLocked ? '#F43F5E' : '#10B981'}
                strokeWidth="1"
              />
              <text
                x="210"
                y="67"
                fill={alignMap.attentionLocked ? '#FDA4AF' : '#34D399'}
                fontSize="7.5"
                fontFamily="monospace"
                fontWeight="700"
                textAnchor="middle"
              >
                {alignMap.attentionLocked ? 'ATTN LOCKED' : 'ATTN 1:1 OK'}
              </text>

              {/* ================= SECTION B: FEED-FORWARD / EXPERTS ================= */}
              {/* Left Active MoE FFN Box */}
              <rect x="8" y="117" width="136" height="101" rx="4" fill="#0E1422" stroke="#06B6D4" strokeOpacity="0.45" strokeWidth="1" />
              <text x="15" y="130" fill="#22D3EE" fontSize="8.5" fontFamily="monospace" fontWeight="700">
                FFN · {alignMap.activeFfn.slotCount} MoE Experts
              </text>
              <text x="15" y="141" fill="#94A3B8" fontSize="7.5" fontFamily="monospace">
                SwiGLU {alignMap.activeFfn.slotWidth}×{alignMap.activeFfn.hiddenDim} · {alignMap.activeFfn.dtype}
              </text>

              {/* Active full-count expert mini matrix (dynamically scaled for 8..1024+ experts) */}
              {(() => {
                const totalSlots = Math.max(1, alignMap.activeFfn.slotCount);
                const gridCols = Math.ceil(Math.sqrt(totalSlots * 1.9));
                const gridRows = Math.ceil(totalSlots / gridCols);
                const cellW = 120 / Math.max(1, gridCols);
                const cellH = 62 / Math.max(1, gridRows);
                const padX = Math.min(1.4, cellW * 0.2);
                const padY = Math.min(1.4, cellH * 0.2);
                const activeRovingExpert =
                  focusedExpertIdx !== null && focusedExpertIdx < totalSlots
                    ? focusedExpertIdx
                    : selectedExpert < totalSlots
                      ? selectedExpert
                      : 0;
                return Array.from({ length: totalSlots }, (_, eIdx) => {
                  const col = eIdx % gridCols;
                  const row = Math.floor(eIdx / gridCols);
                  const cx = 16 + col * cellW;
                  const cy = 148 + row * cellH;
                  const isPicked = pickedExperts.has(eIdx);
                  const isSel = eIdx === selectedExpert;
                  const isFocused = focusedExpertIdx === eIdx;
                  const cand = candidates[eIdx];
                  const suitKey: VisualEncodingKey | null =
                    cand?.suitability === 'prime_swap'
                      ? 'suitability_prime_swap'
                      : cand?.suitability === 'compatible'
                        ? 'suitability_compatible'
                        : cand?.suitability === 'caution'
                          ? 'suitability_caution'
                          : cand?.suitability === 'protected'
                            ? 'suitability_protected'
                            : null;
                  const usePattern = cellW >= 3.2 && cellH >= 3.2 && suitKey !== null && !isSel && !isPicked;
                  const fill = isSel
                    ? '#F8FAFC'
                    : isPicked
                      ? '#22D3EE'
                      : usePattern && suitKey
                        ? `url(#${getNamespacedPatternId(patternNamespace, suitKey)})`
                        : suitKey
                          ? VISUAL_ENCODING_TOKENS[suitKey].color
                          : '#334155';
                  const stroke = isSel
                    ? '#F8FAFC'
                    : isPicked
                      ? '#E0F2FE'
                      : suitKey
                        ? VISUAL_ENCODING_TOKENS[suitKey].color
                        : undefined;
                  const cellLabel = `Expert E${eIdx}${cand ? `, ${cand.suitability.replace('_', ' ')}, compatibility ${cand.compatScore} of 100, recommended donor slot ${cand.recommendedDonorSlot}` : ''}${isPicked ? ', selected for strategy' : ''}`;
                  return (
                    <rect
                      key={`ae_${eIdx}`}
                      ref={(el) => {
                        if (el) expertRectRefs.current.set(eIdx, el);
                        else expertRectRefs.current.delete(eIdx);
                      }}
                      role="button"
                      tabIndex={eIdx === activeRovingExpert ? 0 : -1}
                      aria-label={cellLabel}
                      aria-pressed={isPicked}
                      x={cx}
                      y={cy}
                      width={Math.max(1.2, cellW - padX)}
                      height={Math.max(1.2, cellH - padY)}
                      rx={cellW >= 5 ? 1 : 0.3}
                      fill={fill}
                      fillOpacity={isSel || isPicked || isFocused || usePattern ? 1 : 0.82}
                      stroke={isFocused ? '#F8FAFC' : stroke}
                      strokeWidth={isFocused ? 1.4 : isSel || isPicked ? 0.8 : cellW >= 3.2 ? 0.45 : 0}
                      className="cursor-pointer focus:outline-none"
                      onFocus={() => {
                        setFocusedExpertIdx(eIdx);
                        setAlignmentAnnouncement(cellLabel);
                      }}
                      onBlur={() => setFocusedExpertIdx((cur) => (cur === eIdx ? null : cur))}
                      onKeyDown={(e) => {
                        let next: number | null = null;
                        if (e.key === 'ArrowRight') next = Math.min(totalSlots - 1, eIdx + 1);
                        else if (e.key === 'ArrowLeft') next = Math.max(0, eIdx - 1);
                        else if (e.key === 'ArrowDown') next = Math.min(totalSlots - 1, eIdx + gridCols);
                        else if (e.key === 'ArrowUp') next = Math.max(0, eIdx - gridCols);
                        else if (e.key === 'Home') next = 0;
                        else if (e.key === 'End') next = totalSlots - 1;
                        else if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          toggleExpertSelection(eIdx);
                          setAlignmentAnnouncement(
                            `Expert E${eIdx} ${isPicked ? 'removed from' : 'added to'} strategy selection`,
                          );
                          return;
                        }
                        if (next !== null) {
                          e.preventDefault();
                          setFocusedExpertIdx(next);
                          focusExpertCell(next);
                        }
                      }}
                      onClick={() => {
                        toggleExpertSelection(eIdx);
                        setAlignmentAnnouncement(
                          `Expert E${eIdx} ${isPicked ? 'removed from' : 'added to'} strategy selection`,
                        );
                      }}
                    >
                      <title>
                        {`E${eIdx} · ${cand ? `${cand.suitability.replace('_', ' ')} (${cand.compatScore}/100) → Donor #${cand.recommendedDonorSlot}` : 'Click to toggle'}`}
                      </title>
                    </rect>
                  );
                });
              })()}

              {/* Right Donor FFN Box */}
              <rect x="276" y="117" width="136" height="101" rx="4" fill="#131020" stroke="#A855F7" strokeOpacity="0.55" strokeWidth="1" />
              <text x="283" y="130" fill="#D8B4FE" fontSize="8.5" fontFamily="monospace" fontWeight="700">
                {alignMap.donorFfn.isMoE
                  ? `FFN · ${alignMap.donorFfn.slotCount} MoE Experts`
                  : `Dense → ${alignMap.donorFfn.slotCount} Clusters`}
              </text>
              <text x="283" y="141" fill="#94A3B8" fontSize="7.5" fontFamily="monospace">
                SwiGLU {alignMap.donorFfn.slotWidth}×{alignMap.donorFfn.hiddenDim} · {alignMap.donorFfn.dtype}
              </text>

              {/* Donor full-count cluster / expert visual cells (dynamically scaled) */}
              {(() => {
                const totalDonorSlots = Math.max(1, alignMap.donorFfn.slotCount);
                const cols = totalDonorSlots <= 32 ? 8 : Math.ceil(Math.sqrt(totalDonorSlots * 1.9));
                const rows = Math.ceil(totalDonorSlots / cols);
                const cellW = 120 / Math.max(1, cols);
                const cellH = 62 / Math.max(1, rows);
                const padX = Math.min(2, cellW * 0.18);
                const padY = Math.min(2, cellH * 0.18);
                const showNumbers = totalDonorSlots <= 32;
                return Array.from({ length: totalDonorSlots }, (_, cIdx) => {
                  const col = cIdx % cols;
                  const row = Math.floor(cIdx / cols);
                  const cx = 284 + col * cellW;
                  const cy = 148 + row * cellH;
                  const isMatched = focusedCandidate?.recommendedDonorSlot === cIdx;
                  const w = Math.max(1.2, cellW - padX);
                  const h = Math.max(1.2, cellH - padY);
                  return (
                    <g key={`dc_${cIdx}`}>
                      <rect
                        x={cx}
                        y={cy}
                        width={w}
                        height={h}
                        rx={showNumbers ? 1.5 : 0.4}
                        fill={isMatched ? '#A855F7' : '#241B3B'}
                        stroke={isMatched ? '#F5D0FE' : '#3B2D5C'}
                        strokeWidth={isMatched ? '1.1' : showNumbers ? '0.7' : '0.35'}
                      >
                        <title>{`Donor Slot #${cIdx}`}</title>
                      </rect>
                      {showNumbers && (
                        <text
                          x={cx + w / 2}
                          y={cy + h * 0.68}
                          fill={isMatched ? '#FFFFFF' : '#A78BFA'}
                          fontSize="5.8"
                          fontFamily="monospace"
                          textAnchor="middle"
                        >
                          {cIdx}
                        </text>
                      )}
                    </g>
                  );
                });
              })()}

              {/* Center SwiGLU FFN Compatibility Ribbons */}
              {[0, 1, 2, 3, 4].map((band) => {
                const y1 = 152 + band * 13.5;
                const y2 = 154 + band * 13.0;
                const isDirect = alignMap.ffnVerdict === 'direct_swap';
                return (
                  <path
                    key={`ffn_rib_${band}`}
                    d={`M 144 ${y1} C 185 ${y1}, 235 ${y2}, 276 ${y2}`}
                    fill="none"
                    stroke={isDirect ? '#34D399' : '#A855F7'}
                    strokeWidth={band === 2 ? 2.1 : 1.25}
                    strokeOpacity={band === 2 ? 0.9 : 0.45}
                  />
                );
              })}

              {/* Center FFN Bridge Badge */}
              <rect
                x="156"
                y="157"
                width="108"
                height="30"
                rx="3"
                fill="#0B0F17"
                stroke={alignMap.ffnVerdict === 'direct_swap' ? '#10B981' : '#A855F7'}
                strokeWidth="1.1"
              />
              <text
                x="210"
                y="170"
                fill={alignMap.ffnVerdict === 'direct_swap' ? '#34D399' : '#E9D5FF'}
                fontSize="7.5"
                fontFamily="monospace"
                fontWeight="700"
                textAnchor="middle"
              >
                {alignMap.ffnVerdict === 'direct_swap' ? 'SWIGLU 1:1 SWAP' : 'SWIGLU BRIDGE'}
              </text>
              <text x="210" y="181" fill="#94A3B8" fontSize="6.6" fontFamily="monospace" textAnchor="middle">
                {alignMap.donorFfn.hiddenDim}d → {alignMap.activeFfn.hiddenDim}d
              </text>
            </svg>
            </AccessibleChartFrame>
            <div className="mt-1.5 pt-1.5 border-t border-border-subtle">
              <EncodingLegend
                compact
                ariaLabel="Expert suitability pattern legend"
                items={[
                  'suitability_prime_swap',
                  'suitability_compatible',
                  'suitability_caution',
                  'suitability_protected',
                ]}
              />
            </div>
          </div>

          {/* Concise Attention vs FFN Alignment Guidance */}
          <div className="space-y-1.5 text-[11px] leading-snug">
            <div className="flex items-start gap-2 text-text-on-tint">
              {alignMap.attentionLocked ? (
                <Lock className="w-3.5 h-3.5 text-status-hazard shrink-0 mt-0.5" aria-hidden="true" />
              ) : (
                <Unlock className="w-3.5 h-3.5 text-status-nominal-bright shrink-0 mt-0.5" aria-hidden="true" />
              )}
              <span>{alignMap.attentionDiagnosis}</span>
            </div>
            <div className="flex items-start gap-2 text-text-on-tint">
              <Layers className="w-3.5 h-3.5 text-accent-violet-soft shrink-0 mt-0.5" aria-hidden="true" />
              <span>{alignMap.ffnBridgeSummary}</span>
            </div>
          </div>

          {/* Dynamic Depth Alignment Strip */}
          <div className="pt-2 border-t border-border-subtle space-y-1.5">
            <div className="flex items-center justify-between text-[10px] font-mono text-text-muted">
              <span>Depth Alignment Strip (click block to inspect)</span>
              <span className="tabular-nums">
                FFN {activeLayerEntry?.ffnAlignScore ?? 0}/100 · Arch {activeLayerEntry?.architectureScore ?? 0}/100
              </span>
            </div>
            <div className="grid grid-cols-16 gap-0.5">
              {alignMap.layers.map((l) => {
                const isSel = l.activeLayerIndex === selectedLayer;
                const hasRule = queuedLayers.has(l.activeLayerIndex);
                const verdictKey: VisualEncodingKey =
                  l.ffnVerdict === 'direct_swap'
                    ? 'verdict_direct_swap'
                    : l.ffnVerdict === 'safe_interpolate'
                      ? 'verdict_safe_interpolate'
                      : l.ffnVerdict === 'subspace_bridge'
                        ? 'verdict_subspace_bridge'
                        : 'verdict_incompatible';
                const verdictToken = VISUAL_ENCODING_TOKENS[verdictKey];
                const bg =
                  l.ffnVerdict === 'direct_swap'
                    ? 'bg-status-nominal/65 border-status-nominal'
                    : l.ffnVerdict === 'safe_interpolate'
                      ? 'bg-accent-sky/65 border-accent-sky'
                      : l.ffnVerdict === 'subspace_bridge'
                        ? 'bg-accent-violet/65 border-accent-violet border-dashed'
                        : 'bg-status-hazard/50 border-status-hazard border-dotted';
                const ariaText = `Active block ${l.activeLayerIndex} aligned to donor block ${l.donorLayerIndex}, ${verdictToken.label}, FFN score ${l.ffnAlignScore} of 100${hasRule ? ', queued in strategy' : ''}`;
                return (
                  <button
                    key={l.activeLayerIndex}
                    type="button"
                    aria-label={ariaText}
                    aria-pressed={isSel}
                    title={`Active blk.${l.activeLayerIndex} ↔ Donor blk.${l.donorLayerIndex} · ${verdictToken.label} (${verdictToken.shortCode}) · FFN ${l.ffnAlignScore}/100${hasRule ? ' · In Strategy' : ''}`}
                    onClick={() => onSelectExpert(l.activeLayerIndex, selectedExpert)}
                    className={`h-7 rounded-[2px] border font-mono leading-none flex flex-col items-center justify-center gap-0.5 cursor-pointer transition-opacity focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-cyan-bright focus-visible:ring-offset-1 focus-visible:ring-offset-surface-deep ${bg} ${
                      isSel
                        ?'ring-1 ring-text-bright text-white font-bold opacity-100'
                        : hasRule
                          ? 'ring-1 ring-accent-amber text-accent-amber-soft opacity-95'
                          : 'text-white/90 opacity-85 hover:opacity-100'
                    }`}
                  >
                    <span className="text-[8px]">{l.activeLayerIndex}</span>
                    <span className="text-[6.5px] tracking-tighter opacity-90">{verdictToken.shortCode}</span>
                  </button>
                );
              })}
            </div>
            <EncodingLegend
              compact
              ariaLabel="Depth alignment verdict legend"
              items={[
                { tokenKey: 'verdict_direct_swap', label: `${VISUAL_ENCODING_TOKENS.verdict_direct_swap.shortCode} Direct swap` },
                { tokenKey: 'verdict_safe_interpolate', label: `${VISUAL_ENCODING_TOKENS.verdict_safe_interpolate.shortCode} Safe interpolate` },
                { tokenKey: 'verdict_subspace_bridge', label: `${VISUAL_ENCODING_TOKENS.verdict_subspace_bridge.shortCode} Subspace bridge` },
                { tokenKey: 'verdict_incompatible', label: `${VISUAL_ENCODING_TOKENS.verdict_incompatible.shortCode} Incompatible` },
              ]}
            />
          </div>
        </div>
      )}

      {/* Manual Cross-Compatible Expert Selector */}
      <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-xs font-semibold text-text-bright">
              Manual Expert Compatibility Picker · blk.{selectedLayer}
            </div>
            <div className="text-[11px] font-mono text-text-muted tabular-nums">
              {counts.prime} prime · {counts.compat} compatible · {pickedExperts.size} selected
            </div>
          </div>
          {candidatesLoading && <RefreshCw className="w-3.5 h-3.5 text-accent-cyan-bright animate-spin shrink-0" />}
        </div>

        {/* Filter Bar + Quick Pickers */}
        <div className="flex items-center justify-between gap-1.5 flex-wrap">
          <div className="flex items-center gap-1 text-[10px] font-mono">
            {(
              [
                { id: 'all', label: `All (${candidates.length})` },
                { id: 'prime_swap', label: `Prime (${counts.prime})` },
                { id: 'compatible', label: 'Compat' },
                { id: 'selected', label: `Picked (${pickedExperts.size})` },
              ] as const
            ).map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setFilterMode(f.id)}
                className={`px-2 py-1 rounded border cursor-pointer whitespace-nowrap transition-colors ${
                  filterMode === f.id
                    ? 'bg-surface-elevated border-accent-cyan/55 text-text-bright'
                    : 'bg-surface border-control-border hover:border-control-border-hover text-text-muted hover:text-text-primary'
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 text-[10px] font-mono">
            <button
              type="button"
              onClick={() => selectTopPrime(4)}
              className="px-2 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-status-nominal-bright cursor-pointer whitespace-nowrap"
            >
              Pick Top 4
            </button>
            {pickedExperts.size > 0 && (
              <button
                type="button"
                onClick={() => setPickedExperts(new Set())}
                className="px-2 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-text-muted hover:text-text-bright cursor-pointer whitespace-nowrap"
              >
                Clear
              </button>
            )}
          </div>
        </div>

        {/* Focused Expert Detail Note */}
        {focusedCandidate && (
          <div className="px-2.5 py-2 rounded border border-border-subtle bg-surface text-[11px] space-y-1">
            <div className="flex items-center justify-between font-mono text-[11px] tabular-nums">
              <span className="text-text-bright font-semibold">
                E{focusedCandidate.expertIndex} ↔ Donor #{focusedCandidate.recommendedDonorSlot}
              </span>
              <span className={suitabilityMeta(focusedCandidate.suitability).text}>
                {suitabilityMeta(focusedCandidate.suitability).label} · {focusedCandidate.compatScore}/100
              </span>
            </div>
            <div className="text-text-muted text-[11px] leading-snug">{focusedCandidate.rationale}</div>
            <div className="text-[10px] font-mono text-text-on-tint tabular-nums">
              Suggested Ratios: Gate {Math.round(focusedCandidate.suggestedRatios.gate * 100)}% · Up{' '}
              {Math.round(focusedCandidate.suggestedRatios.up * 100)}% · Down{' '}
              {Math.round(focusedCandidate.suggestedRatios.down * 100)}%
            </div>
          </div>
        )}

        {/* Scrollable Expert Compatibility Rows */}
        <div className="max-h-[240px] overflow-y-auto divide-y divide-border-subtle border border-border-subtle rounded bg-obsidian">
          {sortedCandidates.length === 0 ? (
            <div className="p-3 text-center text-xs font-mono text-text-muted">
              {candidatesLoading ? 'Probing cross-compatible experts…' : 'No experts match current filter.'}
            </div>
          ) : (
            sortedCandidates.map((c) => {
              const isPicked = pickedExperts.has(c.expertIndex);
              const isSel = c.expertIndex === selectedExpert;
              const meta = suitabilityMeta(c.suitability);
              return (
                <button
                  key={c.expertIndex}
                  type="button"
                  onClick={() => toggleExpertSelection(c.expertIndex)}
                  aria-pressed={isPicked}
                  className={`w-full text-left px-2.5 py-1.5 flex items-center justify-between gap-2 font-mono text-[11px] cursor-pointer transition-colors ${
                    isPicked
                      ?'bg-accent-cyan/15 text-text-bright'
                      : isSel
                        ? 'bg-surface-elevated text-text-bright'
                        : 'hover:bg-surface text-text-on-tint'
                  }`}
                >
                  <div className="flex items-center gap-2 min-w-0">
                    {isPicked ? (
                      <CheckSquare className="w-3.5 h-3.5 text-accent-cyan-bright shrink-0" aria-hidden="true" />
                    ) : (
                      <Square className="w-3.5 h-3.5 text-text-muted shrink-0" aria-hidden="true" />
                    )}
                    <span className="font-bold tabular-nums w-9">E{c.expertIndex}</span>
                    <span className="text-[10px] text-accent-violet-soft tabular-nums">
                      ↔ #{c.recommendedDonorSlot}
                    </span>
                    <span className="text-[10px] text-text-muted tabular-nums hidden sm:inline">
                      RMS {c.rmsRatio.toFixed(2)}×
                    </span>
                  </div>

                  <div className="flex items-center gap-2 shrink-0 tabular-nums">
                    <div className="w-12 h-1.5 rounded-xs bg-surface-hover overflow-hidden">
                      <div className={`h-full ${meta.bar}`} style={{ width: `${c.compatScore}%` }} />
                    </div>
                    <span className={`text-[10px] w-16 text-right ${meta.text}`}>{meta.label}</span>
                    <span className="text-[10px] text-text-muted w-6 text-right">{c.compatScore}</span>
                  </div>
                </button>
              );
            })
          )}
        </div>

        {/* Send Manual Selection to Strategy Builder */}
        <button
          type="button"
          disabled={pickedExperts.size === 0}
          onClick={handleSendToStrategy}
          className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold disabled:opacity-40 transition-colors cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5" aria-hidden="true" />
          <span>
            {pickedExperts.size > 0
              ? `Add ${pickedExperts.size} Selected Expert${pickedExperts.size === 1 ? '' : 's'} to Strategy Builder`
              : 'Select Compatible Experts Above to Queue'}
          </span>
          {pickedExperts.size > 0 && <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />}
        </button>
      </div>
    </div>
  );
}
