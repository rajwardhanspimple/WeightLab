import { ChangeEvent, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ClipboardCopy,
  FolderOpen,
  GitBranch,
  Link2,
  Play,
  Plus,
  SlidersHorizontal,
  Trash2,
  Unlink2,
  X,
} from 'lucide-react';
import { formatBytes } from '../core/colormaps';
import { DEMO_FIXTURES } from '../core/demoModels';
import {
  AlignedExpertCandidate,
  CompiledExpertStrategyPlan,
  compileExpertStrategyPlan,
  createPresetStrategyRules,
  DonorLayerMappingMode,
  DonorSlotMappingMode,
  ExpertStrategyRule,
  formatExpertIndexList,
  ModelLayerAlignmentMap,
  parseExpertIndexList,
  StrategyDonorId,
} from '../core/expertStrategy';
import {
  CrossArchAlignmentMethod,
  MoEArchitectureInfo,
  MoEHealthReport,
} from '../core/moeEngine';
import type { ParsedNativeBasisAlignment } from '../core/nativeAlignmentArtifact';
import { InlineAlert } from './InlineAlert';
import { LayerAlignmentMapView } from './LayerAlignmentMapView';
import { useAnnounce } from './LiveAnnouncer';
import { ActionButton } from './ui';
import { FormField } from './ui/FormField';
import { TabList, TabPanel, useTabGroup } from './ui/TabList';
import { ToggleChip } from './ui/ToggleChip';

type StrategySubTab = 'builder' | 'alignment';

interface MoEStrategyPanelProps {
  moeArchitecture: MoEArchitectureInfo;
  moeHealthReport: MoEHealthReport | null;
  selectedLayer: number;
  selectedExpert: number;
  editRevision: number;
  isReadOnly: boolean;
  busyLabel: string | null;
  hasCustomDonor?: boolean;
  customDonorLabel?: string;
  nativeAlignmentArtifact?: { fileName: string; parsed: ParsedNativeBasisAlignment } | null;
  onImportNativeAlignmentArtifact?: (file: File) => Promise<ParsedNativeBasisAlignment | null>;
  onClearNativeAlignmentArtifact?: () => void;
  onSelectExpert: (layerIndex: number, expertIndex: number) => void;
  buildMoeLayerAlignmentMap: (donorDemoId: StrategyDonorId) => Promise<ModelLayerAlignmentMap | null>;
  evaluateMoeAlignedLayerExperts: (
    donorDemoId: StrategyDonorId,
    activeLayerIndex: number,
    donorLayerIndex: number,
  ) => Promise<AlignedExpertCandidate[]>;
  onExecuteStrategy: (plan: CompiledExpertStrategyPlan) => Promise<void>;
  queuedExternalRule?: ExpertStrategyRule | null;
  onConsumeQueuedRule?: () => void;
}

const STRATEGY_DONOR_OPTIONS: { id: StrategyDonorId; label: string }[] = [
  { id: 'inkling_26b_nvfp4', label: 'Inkling-2-Mini 26B · NVFP4 (Dense 32 Clusters)' },
  { id: 'bigllm_26b_stream', label: 'Inkling-2-Mini 26B · Q4_K_M (Dense 32 Clusters)' },
  { id: 'deepseek_v4_1_flash_nvfp4', label: 'DeepSeek-V4.1-Flash · NVFP4 [Live HF] (40L 384E)' },
  { id: 'kimi_k3_1_pro_nvfp4', label: 'Kimi-K3.1-Pro · NVFP4 [Live HF] (93L 896E)' },
  { id: 'glm_5_3_nvfp4', label: 'GLM-5.3 · NVFP4 [Live HF] (78L 256E)' },
  { id: 'qwen4_nvfp4', label: 'Qwen4-35B-A3B · NVFP4 [Live HF] (40L 256E)' },
  { id: 'ergo_1_nvfp4', label: 'Amazon Ergo-1.0 · NVFP4 [Live HF] (64L 256E)' },
  { id: 'qwen4_35b_a3b_coder_nvfp4', label: 'Qwen4-35B-A3B-Coder · NVFP4 (MoE 128E)' },
  { id: 'bigllm_2b_stream', label: 'Inkling-2-Mini 2B · Q4_K_M (24L Dense)' },
  { id: 'qwen4_35b_a3b_nvfp4', label: 'Qwen4-35B-A3B · NVFP4 (MoE 128E)' },
];

const BRIDGE_OPTIONS: { id: CrossArchAlignmentMethod; label: string }[] = [
  { id: 'native_basis_alignment', label: 'Native Basis Alignment (weightlab.basis-alignment/1)' },
  { id: 'coupled_svd_procrustes', label: 'Coupled SwiGLU + Tap-Fold Sign Align (Unaligned Stride Fold)' },
  { id: 'ties_sign_consensus', label: 'TIES Sign-Consensus Trim' },
  { id: 'salience_subspace_fold', label: 'Salience Subspace Fold' },
];

export function MoEStrategyPanel({
  moeArchitecture,
  moeHealthReport,
  selectedLayer,
  selectedExpert,
  editRevision,
  isReadOnly,
  busyLabel,
  hasCustomDonor = false,
  customDonorLabel,
  nativeAlignmentArtifact = null,
  onImportNativeAlignmentArtifact,
  onClearNativeAlignmentArtifact,
  onSelectExpert,
  buildMoeLayerAlignmentMap,
  evaluateMoeAlignedLayerExperts,
  onExecuteStrategy,
  queuedExternalRule,
  onConsumeQueuedRule,
}: MoEStrategyPanelProps) {
  const announce = useAnnounce();
  const prevWarningsRef = useRef<string>('');
  const [subTab, setSubTab] = useState<StrategySubTab>('builder');
  const strategyTabs = useTabGroup();
  const [alignmentDonorId, setAlignmentDonorId] = useState<StrategyDonorId>('inkling_26b_nvfp4');

  const donorOptions = useMemo(() => {
    if (!hasCustomDonor) return STRATEGY_DONOR_OPTIONS;
    return [
      {
        id: 'custom_donor' as StrategyDonorId,
        label: `Loaded Local Donor · ${customDonorLabel ?? 'Compare Checkpoint'}`,
      },
      ...STRATEGY_DONOR_OPTIONS,
    ];
  }, [hasCustomDonor, customDonorLabel]);

  const initialPreset = useMemo(
    () => createPresetStrategyRules('mid_reasoning_graft', moeArchitecture, moeHealthReport),
    // Initialize once per loaded MoE model
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [moeArchitecture.modelId],
  );

  const [strategyName, setStrategyName] = useState<string>(initialPreset.name);
  const [rules, setRules] = useState<ExpertStrategyRule[]>(initialPreset.rules);
  const [expertInputDrafts, setExpertInputDrafts] = useState<Record<string, string>>({});
  const [linkedRatioRules, setLinkedRatioRules] = useState<Record<string, boolean>>({});
  const [copiedJson, setCopiedJson] = useState<boolean>(false);
  const nativeArtifactInputRef = useRef<HTMLInputElement | null>(null);
  const usesNativeBasisAlignment = useMemo(
    () => rules.some((r) => r.enabled && r.alignmentMethod === 'native_basis_alignment'),
    [rules],
  );

  // UB-016: Sync strategy name & preset rules whenever the loaded MoE model changes
  useEffect(() => {
    setStrategyName(initialPreset.name);
    setRules(initialPreset.rules);
    setExpertInputDrafts({});
    setLinkedRatioRules({});
  }, [initialPreset]);

  // Consume rules sent from Comparative Expert Profile
  useEffect(() => {
    if (!queuedExternalRule) return;
    setRules((prev) => [...prev, queuedExternalRule]);
    setSubTab('builder');
    onConsumeQueuedRule?.();
  }, [queuedExternalRule, onConsumeQueuedRule]);

  const minLayer = moeArchitecture.layers[0]?.layerIndex ?? 0;
  const maxLayer =
    moeArchitecture.layers[moeArchitecture.layers.length - 1]?.layerIndex ??
    Math.max(0, moeArchitecture.layerCount - 1);
  const maxExpert = Math.max(0, moeArchitecture.expertsPerLayer - 1);

  const compiledPlan = useMemo(
    () =>
      compileExpertStrategyPlan({
        strategyName: strategyName.trim() || 'Custom Qwen × Inkling Strategy',
        moeArch: moeArchitecture,
        rules,
      }),
    [strategyName, moeArchitecture, rules],
  );

  const queuedLayers = useMemo(
    () => new Set<number>(compiledPlan.uniqueLayersTouched),
    [compiledPlan.uniqueLayersTouched],
  );

  const updateRule = (id: string, patch: Partial<ExpertStrategyRule>) => {
    setRules((prev) => prev.map((r) => (r.id === id ? { ...r, ...patch } : r)));
  };

  const removeRule = (id: string) => {
    setRules((prev) => prev.filter((r) => r.id !== id));
    setExpertInputDrafts((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
  };

  const addBlankRule = () => {
    const id = `rule_${Date.now()}_${rules.length + 1}`;
    const nextRule: ExpertStrategyRule = {
      id,
      label: `Custom blk.${selectedLayer} · E${selectedExpert}`,
      enabled: true,
      donorDemoId: alignmentDonorId,
      targetLayerStart: selectedLayer,
      targetLayerEnd: selectedLayer,
      targetExperts: [selectedExpert],
      donorLayerMapping: 'depth_proportional',
      fixedDonorLayer: selectedLayer,
      donorSlotMapping: 'matched_stride',
      donorSlotStart: selectedExpert % 32,
      alignmentMethod: 'coupled_svd_procrustes',
      gateRatio: 0.65,
      upRatio: 0.55,
      downRatio: 0.35,
      rmsEnergyMatch: true,
      tiesTrimPercent: 30,
    };
    setRules((prev) => [...prev, nextRule]);
  };

  const applyPreset = (presetId: 'mid_reasoning_graft' | 'degrading_rescue' | 'gate_heavy_ties') => {
    const p = createPresetStrategyRules(presetId, moeArchitecture, moeHealthReport);
    setStrategyName(p.name);
    setRules(p.rules);
    setExpertInputDrafts({});
  };

  const handleAddFromAlignmentMap = (ruleBody: Omit<ExpertStrategyRule, 'id'>) => {
    const id = `rule_align_${Date.now()}_${rules.length + 1}`;
    setRules((prev) => [...prev, { ...ruleBody, id }]);
    setSubTab('builder');
  };

  const handleCopyStrategyJson = () => {
    const payload = {
      engine: 'native-swiglu-subspace-strategy-v1',
      mergekitBypassed: true,
      strategyName: compiledPlan.strategyName,
      activeModel: compiledPlan.activeModelFileName,
      summary: {
        uniqueExperts: compiledPlan.uniqueExpertsCount,
        layersTouched: compiledPlan.uniqueLayersTouched,
        avgRatios: {
          gate: compiledPlan.avgGateRatio,
          up: compiledPlan.avgUpRatio,
          down: compiledPlan.avgDownRatio,
        },
      },
      rules,
      resolvedOperations: compiledPlan.operations,
    };
    void navigator.clipboard?.writeText(JSON.stringify(payload, null, 2));
    setCopiedJson(true);
    announce('Copied strategy JSON to clipboard.', 'polite');
    window.setTimeout(() => setCopiedJson(false), 1800);
  };

  useEffect(() => {
    const joined = compiledPlan.warnings.join(' | ');
    if (joined && joined !== prevWarningsRef.current) {
      announce(
        compiledPlan.warnings.length === 1
          ? `Strategy warning: ${compiledPlan.warnings[0]}`
          : `${compiledPlan.warnings.length} strategy warnings: ${compiledPlan.warnings[0]}`,
        { politeness: 'polite', throttleKey: 'moe-strategy-warnings', throttleMs: 600 },
      );
    }
    prevWarningsRef.current = joined;
  }, [compiledPlan.warnings, announce]);

  return (
    <div className="space-y-3" data-testid="moe-strategy-panel">
      {/* Segmented Sub-Tab Bar: Strategy Builder vs Layer Alignment Map */}
      <TabList
        idPrefix={strategyTabs.idPrefix}
        ariaLabel="Strategy panel views"
        activeId={subTab}
        onChange={setSubTab}
        className="grid grid-cols-2 gap-1.5 bg-[#0B0F17] p-1 rounded border border-border-subtle"
        tabClassName="py-1.5 px-2 rounded text-[11px] font-mono font-semibold flex items-center justify-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap"
        items={[
          {
            id: 'builder',
            activeClassName: 'bg-[#141B29] text-[#22D3EE] border border-[#06B6D4]/45',
            inactiveClassName: 'text-[#94A3B8] hover:text-[#E2E8F0] border border-transparent',
            label: (
              <>
                <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>Strategy Builder ({rules.filter((r) => r.enabled).length})</span>
              </>
            ),
          },
          {
            id: 'alignment',
            activeClassName: 'bg-[#141B29] text-[#D8B4FE] border border-[#A855F7]/45',
            inactiveClassName: 'text-[#94A3B8] hover:text-[#E2E8F0] border border-transparent',
            label: (
              <>
                <GitBranch className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>Alignment Map</span>
              </>
            ),
          },
        ]}
      />

      <TabPanel idPrefix={strategyTabs.idPrefix} tabId={subTab}>
      {/* ================================================================ */}
      {/* SUB-TAB 1: EXPERT STRATEGY BUILDER                               */}
      {/* ================================================================ */}
      {subTab === 'builder' && (
        <div className="space-y-3" data-testid="expert-strategy-builder">
          {/* Strategy Header + Preset Templates */}
          <div className="p-3 rounded border border-border-subtle bg-[#0B0F17] space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[#F8FAFC]">Expert Strategy Builder</span>
              <div className="flex items-center gap-2 text-[10px] font-mono">
                <span className="text-[#94A3B8]">Native · Bypasses MergeKit</span>
                <ActionButton
                  onClick={handleCopyStrategyJson}
                  className="gap-1 text-[10px] font-mono"
                >
                  {copiedJson ? <Check className="w-3 h-3 text-[#34D399]" aria-hidden="true" /> : <ClipboardCopy className="w-3 h-3" aria-hidden="true" />}
                  <span>{copiedJson ? 'Copied' : 'JSON'}</span>
                </ActionButton>
              </div>
            </div>

            <label className="block space-y-1">
              <span className="text-[10px] font-mono text-[#94A3B8]">Strategy Recipe Name</span>
              <input
                type="text"
                aria-label="Strategy recipe name"
                value={strategyName}
                onChange={(e) => setStrategyName(e.target.value)}
                className="w-full bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2.5 py-1.5 text-xs font-mono text-[#F8FAFC] focus:border-[#06B6D4]"
              />
            </label>

            <div className="space-y-1">
              <div className="text-[10px] font-mono text-text-muted">Load Native Strategy Preset</div>
              <div className="grid grid-cols-3 gap-1.5 text-[10px] font-mono">
                <button
                  type="button"
                  onClick={() => applyPreset('mid_reasoning_graft')}
                  className="py-1.5 px-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] cursor-pointer truncate"
                >
                  Mid Reasoning
                </button>
                <button
                  type="button"
                  onClick={() => applyPreset('degrading_rescue')}
                  className="py-1.5 px-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#34D399] cursor-pointer truncate"
                >
                  Rescue Bad
                </button>
                <button
                  type="button"
                  onClick={() => applyPreset('gate_heavy_ties')}
                  className="py-1.5 px-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#D8B4FE] cursor-pointer truncate"
                >
                  Gate TIES
                </button>
              </div>
            </div>
          </div>

          {/* Rule List */}
          <div className="space-y-2.5">
            {rules.length === 0 ? (
              <div className="p-4 rounded border border-dashed border-border-subtle bg-[#0B0F17] text-center space-y-2">
                <div className="text-xs font-mono text-[#94A3B8]">
                  No custom expert merge rules yet. Add a rule or pick compatible experts in the Alignment Map.
                </div>
                <div className="flex items-center justify-center gap-2">
                  <button
                    type="button"
                    onClick={addBlankRule}
                    className="px-3 py-1.5 rounded bg-[#06B6D4] text-[#07090E] text-xs font-semibold cursor-pointer"
                  >
                    Add First Rule
                  </button>
                  <button
                    type="button"
                    onClick={() => setSubTab('alignment')}
                    className="px-3 py-1.5 rounded bg-[#141B29] border border-control-border hover:border-control-border-hover text-[#D8B4FE] text-xs font-mono cursor-pointer"
                  >
                    Open Alignment Map
                  </button>
                </div>
              </div>
            ) : (
              rules.map((rule, rIdx) => {
                const isLinked = Boolean(linkedRatioRules[rule.id]);
                const draftText =
                  expertInputDrafts[rule.id] ?? rule.targetExperts.join(', ');
                const maxDonorSlots =
                  DEMO_FIXTURES.find((f) => f.id === rule.donorDemoId)?.moeExpertCount ?? 32;

                const setProjRatio = (proj: 'gateRatio' | 'upRatio' | 'downRatio', value: number) => {
                  if (isLinked) {
                    updateRule(rule.id, { gateRatio: value, upRatio: value, downRatio: value });
                  } else {
                    updateRule(rule.id, { [proj]: value });
                  }
                };

                return (
                  <div
                    key={rule.id}
                    className={`p-3 rounded border space-y-2.5 transition-colors ${
                      rule.enabled
                        ? 'border-border-subtle bg-[#0B0F17]'
                        : 'border-border-subtle/60 bg-[#090C12] opacity-65'
                    }`}
                  >
                    {/* Rule Header */}
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0 flex-1">
                        <input
                          type="checkbox"
                          aria-label={`Enable rule ${rIdx + 1}`}
                          checked={rule.enabled}
                          onChange={(e) => updateRule(rule.id, { enabled: e.target.checked })}
                          className="accent-[#06B6D4] shrink-0"
                        />
                        <input
                          type="text"
                          aria-label={`Rule ${rIdx + 1} label`}
                          value={rule.label}
                          onChange={(e) => updateRule(rule.id, { label: e.target.value })}
                          className="w-full min-w-0 bg-transparent border-b border-transparent focus:border-[#06B6D4] text-xs font-mono font-semibold text-[#F8FAFC] truncate"
                        />
                      </div>
                      <button
                        type="button"
                        aria-label={`Remove rule ${rule.label}`}
                        onClick={() => removeRule(rule.id)}
                        className="p-1 rounded hover:bg-[#1E293B] text-text-muted hover:text-[#FDA4AF] cursor-pointer shrink-0"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>

                    {/* Donor Model Selector */}
                    <label className="block space-y-1">
                      <span className="text-[10px] font-mono text-[#94A3B8]">Donor Model</span>
                      <select
                        aria-label={`Rule ${rIdx + 1} donor model`}
                        value={rule.donorDemoId}
                        onChange={(e) => updateRule(rule.id, { donorDemoId: e.target.value as StrategyDonorId })}
                        className="w-full bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-[11px] font-mono text-[#F8FAFC] focus:border-[#06B6D4]"
                      >
                        {donorOptions.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </label>

                    {/* Target Layer Range + Target Expert Indices */}
                    <div className="grid grid-cols-12 gap-1.5 font-mono text-[11px]">
                      <label className="col-span-3 space-y-0.5">
                        <span className="text-[10px] text-[#94A3B8]">Layer From</span>
                        <input
                          type="number"
                          aria-label={`Rule ${rIdx + 1} start layer`}
                          min={minLayer}
                          max={maxLayer}
                          value={rule.targetLayerStart}
                          onChange={(e) => {
                            const v = Number.parseInt(e.target.value, 10);
                            if (Number.isFinite(v)) {
                              const clamped = Math.max(minLayer, Math.min(maxLayer, v));
                              updateRule(rule.id, {
                                targetLayerStart: clamped,
                                targetLayerEnd: Math.max(clamped, rule.targetLayerEnd),
                              });
                            }
                          }}
                          className="w-full bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-1 text-[#F8FAFC] tabular-nums"
                        />
                      </label>
                      <label className="col-span-3 space-y-0.5">
                        <span className="text-[10px] text-[#94A3B8]">Layer To</span>
                        <input
                          type="number"
                          aria-label={`Rule ${rIdx + 1} end layer`}
                          min={rule.targetLayerStart}
                          max={maxLayer}
                          value={rule.targetLayerEnd}
                          onChange={(e) => {
                            const v = Number.parseInt(e.target.value, 10);
                            if (Number.isFinite(v)) {
                              updateRule(rule.id, {
                                targetLayerEnd: Math.max(rule.targetLayerStart, Math.min(maxLayer, v)),
                              });
                            }
                          }}
                          className="w-full bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-1 text-[#F8FAFC] tabular-nums"
                        />
                      </label>
                      <FormField
                        label="Target Experts"
                        className="col-span-6 space-y-0.5"
                        labelHeaderClassName="flex items-center justify-between text-[10px]"
                        labelClassName="text-[#94A3B8]"
                        labelAction={
                          <button
                            type="button"
                            onClick={() => {
                              const merged = Array.from(new Set([...rule.targetExperts, selectedExpert])).sort(
                                (a, b) => a - b,
                              );
                              updateRule(rule.id, { targetExperts: merged });
                              setExpertInputDrafts((prev) => ({ ...prev, [rule.id]: merged.join(', ') }));
                            }}
                            className="text-[#22D3EE] hover:underline cursor-pointer"
                          >
                            +E{selectedExpert}
                          </button>
                        }
                      >
                        {(id) => (
                          <input
                            id={id}
                            type="text"
                            aria-label={`Rule ${rIdx + 1} target experts`}
                            value={draftText}
                            onChange={(e) => {
                              const raw = e.target.value;
                              setExpertInputDrafts((prev) => ({ ...prev, [rule.id]: raw }));
                              updateRule(rule.id, { targetExperts: parseExpertIndexList(raw, maxExpert) });
                            }}
                            placeholder="e.g. 3, 11, 24-26"
                            className="w-full bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-[#F8FAFC] tabular-nums"
                          />
                        )}
                      </FormField>
                    </div>

                    {/* Donor Layer & Cluster Mapping + Alignment Bridge */}
                    <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
                      <label className="space-y-0.5">
                        <span className="text-[10px] text-[#94A3B8]">Donor Layer Map</span>
                        <select
                          aria-label={`Rule ${rIdx + 1} donor layer mapping`}
                          value={rule.donorLayerMapping}
                          onChange={(e) =>
                            updateRule(rule.id, { donorLayerMapping: e.target.value as DonorLayerMappingMode })
                          }
                          className="w-full bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-[#E2E8F0]"
                        >
                          <option value="depth_proportional">Depth Proportional</option>
                          <option value="exact_index">Exact Layer Index</option>
                          <option value="fixed_layer">Fixed Donor Layer</option>
                        </select>
                      </label>

                      <fieldset className="space-y-0.5 min-w-0 border-0 p-0 m-0">
                        <legend className="text-[10px] text-[#94A3B8] mb-0.5">
                          Donor Cluster Start (0–{maxDonorSlots - 1})
                        </legend>
                        <div className="flex items-center gap-1">
                          <FormField label={`Rule ${rIdx + 1} donor cluster start`} srOnlyLabel>
                            {(id) => (
                              <input
                                id={id}
                                type="number"
                                aria-label={`Rule ${rIdx + 1} donor cluster start`}
                                min={0}
                                max={maxDonorSlots - 1}
                                value={rule.donorSlotStart}
                                onChange={(e) => {
                                  const v = Number.parseInt(e.target.value, 10);
                                  if (Number.isFinite(v)) {
                                    updateRule(rule.id, {
                                      donorSlotStart: Math.max(0, Math.min(maxDonorSlots - 1, v)),
                                    });
                                  }
                                }}
                                className="w-16 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-1 text-[#F8FAFC] tabular-nums"
                              />
                            )}
                          </FormField>
                          <FormField
                            label={`Rule ${rIdx + 1} donor slot stride`}
                            srOnlyLabel
                            className="flex-1 min-w-0 flex"
                          >
                            {(id) => (
                              <select
                                id={id}
                                aria-label={`Rule ${rIdx + 1} donor slot stride`}
                                value={rule.donorSlotMapping}
                                onChange={(e) =>
                                  updateRule(rule.id, { donorSlotMapping: e.target.value as DonorSlotMappingMode })
                                }
                                className="flex-1 min-w-0 bg-[#141B29] border border-border-subtle rounded px-1.5 py-1 text-[10px] text-[#CBD5E1]"
                              >
                                <option value="matched_stride">Stride +1</option>
                                <option value="fixed_cluster">Fixed #</option>
                              </select>
                            )}
                          </FormField>
                        </div>
                      </fieldset>
                    </div>

                    {rule.donorLayerMapping === 'fixed_layer' && (
                      <label className="flex items-center justify-between gap-2 text-[11px] font-mono bg-[#101521] border border-border-subtle rounded px-2 py-1">
                        <span className="text-[#94A3B8]">Fixed Donor Block Index</span>
                        <input
                          type="number"
                          min={0}
                          max={Math.max(maxLayer, 127)}
                          value={rule.fixedDonorLayer}
                          onChange={(e) => {
                            const v = Number.parseInt(e.target.value, 10);
                            if (Number.isFinite(v)) {
                              updateRule(rule.id, {
                                fixedDonorLayer: Math.max(0, Math.min(Math.max(maxLayer, 127), v)),
                              });
                            }
                          }}
                          className="w-16 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-right text-[#F8FAFC] tabular-nums"
                        />
                      </label>
                    )}

                    {/* Alignment Method & RMS Match */}
                    <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                      <select
                        aria-label={`Rule ${rIdx + 1} alignment bridge`}
                        value={rule.alignmentMethod}
                        onChange={(e) =>
                          updateRule(rule.id, { alignmentMethod: e.target.value as CrossArchAlignmentMethod })
                        }
                        className="flex-1 min-w-0 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-[#E2E8F0]"
                      >
                        {BRIDGE_OPTIONS.map((b) => (
                          <option key={b.id} value={b.id}>
                            {b.label}
                          </option>
                        ))}
                      </select>

                      <label className="inline-flex items-center gap-1.5 text-[10px] text-[#CBD5E1] shrink-0 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={rule.rmsEnergyMatch}
                          onChange={(e) => updateRule(rule.id, { rmsEnergyMatch: e.target.checked })}
                          className="accent-[#06B6D4]"
                        />
                        <span>RMS Match</span>
                      </label>
                    </div>

                    {rule.alignmentMethod === 'native_basis_alignment' && (
                      <div className="rounded border border-[#06B6D4]/35 bg-[#0B0F17] p-2 space-y-1 text-[10px] font-mono">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[#22D3EE]">
                            {nativeAlignmentArtifact
                              ? `${nativeAlignmentArtifact.fileName} · outRank=${nativeAlignmentArtifact.parsed.outputRank}, inRank=${nativeAlignmentArtifact.parsed.inputRank}`
                              : 'Native alignment artifact required'}
                          </span>
                          <div className="flex items-center gap-1.5 shrink-0">
                            {onImportNativeAlignmentArtifact && (
                              <label className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#06B6D4]/50 text-[#F8FAFC] cursor-pointer">
                                <FolderOpen className="w-3 h-3 text-[#22D3EE]" aria-hidden="true" />
                                <span>{nativeAlignmentArtifact ? 'Replace' : 'Upload JSON'}</span>
                                <input
                                  type="file"
                                  accept=".json,application/json"
                                  aria-label={`Rule ${rIdx + 1} native basis alignment artifact JSON`}
                                  className="sr-only"
                                  onChange={(e: ChangeEvent<HTMLInputElement>) => {
                                    const f = e.target.files?.[0];
                                    if (f) void onImportNativeAlignmentArtifact(f);
                                    e.target.value = '';
                                  }}
                                />
                              </label>
                            )}
                            {nativeAlignmentArtifact && onClearNativeAlignmentArtifact && (
                              <button
                                type="button"
                                onClick={onClearNativeAlignmentArtifact}
                                className="text-[#94A3B8] hover:text-[#F87171] cursor-pointer"
                                aria-label="Clear native alignment artifact"
                              >
                                <X className="w-3 h-3" aria-hidden="true" />
                              </button>
                            )}
                          </div>
                        </div>
                        {nativeAlignmentArtifact && (
                          <div className="text-[#94A3B8]">
                            {nativeAlignmentArtifact.parsed.artifact.basisCorrespondence} ({nativeAlignmentArtifact.parsed.representation})
                          </div>
                        )}
                      </div>
                    )}

                    {/* Custom Per-Projection Weighting Ratios (Qwen vs Donor) */}
                    <div className="pt-2 border-t border-border-subtle space-y-2">
                      <div className="flex items-center justify-between text-[10px] font-mono">
                        <span className="text-[#CBD5E1] font-semibold">
                          Custom SwiGLU Weighting Ratios (Qwen : Donor)
                        </span>
                        <ToggleChip
                          pressed={isLinked}
                          onClick={() =>
                            setLinkedRatioRules((prev) => ({ ...prev, [rule.id]: !prev[rule.id] }))
                          }
                          className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border cursor-pointer ${
                            isLinked
                              ? 'bg-[#06B6D4]/15 border-[#06B6D4]/50 text-[#22D3EE]'
                              : 'bg-[#141B29] border-control-border hover:border-control-border-hover text-[#94A3B8]'
                          }`}
                        >
                          {isLinked ? <Link2 className="w-3 h-3" aria-hidden="true" /> : <Unlink2 className="w-3 h-3" aria-hidden="true" />}
                          <span>{isLinked ? 'Linked' : 'Per-Proj'}</span>
                        </ToggleChip>
                      </div>

                      {(
                        [
                          { key: 'gateRatio', label: 'Gate', accent: 'accent-[#06B6D4]', bar: 'bg-[#06B6D4]' },
                          { key: 'upRatio', label: 'Up', accent: 'accent-[#A855F7]', bar: 'bg-[#A855F7]' },
                          { key: 'downRatio', label: 'Down', accent: 'accent-[#F59E0B]', bar: 'bg-[#F59E0B]' },
                        ] as const
                      ).map((p) => {
                        const donorPct = Math.round(rule[p.key] * 100);
                        const qwenPct = 100 - donorPct;
                        return (
                          <div key={p.key} className="space-y-0.5">
                            <div className="flex items-center justify-between text-[10px] font-mono tabular-nums">
                              <span className="text-[#CBD5E1] w-10">{p.label}</span>
                              <span className="text-[#94A3B8]">
                                Qwen {qwenPct}% · <strong className="text-[#F8FAFC]">Donor {donorPct}%</strong>
                              </span>
                            </div>
                            <div className="flex items-center gap-2">
                              <input
                                type="range"
                                aria-label={`Rule ${rIdx + 1} ${p.label} donor ratio`}
                                min={0}
                                max={1}
                                step={0.05}
                                value={rule[p.key]}
                                onChange={(e) => setProjRatio(p.key, Number.parseFloat(e.target.value))}
                                className={`flex-1 ${p.accent}`}
                              />
                              <div className="w-12 h-1.5 rounded-xs bg-[#1E293B] overflow-hidden shrink-0">
                                <div className={`h-full ${p.bar}`} style={{ width: `${donorPct}%` }} />
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {/* Rule Footer Summary */}
                    <div className="flex items-center justify-between text-[10px] font-mono text-text-muted pt-1 border-t border-border-subtle/70 tabular-nums">
                      <span className="truncate">
                        blk.{rule.targetLayerStart}
                        {rule.targetLayerEnd > rule.targetLayerStart ? `–${rule.targetLayerEnd}` : ''} ·{' '}
                        {formatExpertIndexList(rule.targetExperts)}
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          onSelectExpert(rule.targetLayerStart, rule.targetExperts[0] ?? selectedExpert);
                          setAlignmentDonorId(rule.donorDemoId);
                          setSubTab('alignment');
                        }}
                        className="text-[#D8B4FE] hover:underline shrink-0 ml-2 cursor-pointer"
                      >
                        Align Map →
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>

          {/* Add Rule Button */}
          <button
            type="button"
            onClick={addBlankRule}
            className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-mono text-[#CBD5E1] cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5 text-[#22D3EE]" aria-hidden="true" />
            <span>Add Custom Expert Layer Rule</span>
          </button>

          {usesNativeBasisAlignment && (
            <div
              className="p-3 rounded border border-[#06B6D4]/40 bg-[#0B0F17] space-y-2 text-[11px] font-mono"
              data-testid="strategy-native-alignment-picker"
            >
              <input
                ref={nativeArtifactInputRef}
                type="file"
                accept=".json,application/json"
                aria-label="Upload native basis alignment JSON artifact for strategy"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = '';
                  if (file && onImportNativeAlignmentArtifact) {
                    void onImportNativeAlignmentArtifact(file);
                  }
                }}
                className="hidden"
              />
              <div className="flex items-center justify-between gap-2">
                <span className="text-[#E2E8F0] font-semibold">
                  Native Basis Alignment Artifact
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => nativeArtifactInputRef.current?.click()}
                    disabled={!onImportNativeAlignmentArtifact}
                    className="px-2 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#06B6D4]/50 text-[#22D3EE] text-[10px] cursor-pointer disabled:opacity-40"
                  >
                    {nativeAlignmentArtifact ? 'Replace JSON' : 'Upload JSON'}
                  </button>
                  {nativeAlignmentArtifact && onClearNativeAlignmentArtifact && (
                    <button
                      type="button"
                      onClick={onClearNativeAlignmentArtifact}
                      className="px-1.5 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-border-subtle text-[#94A3B8] text-[10px] cursor-pointer"
                    >
                      Clear
                    </button>
                  )}
                </div>
              </div>
              {nativeAlignmentArtifact ? (
                <div className="space-y-1 text-[10px] text-[#CBD5E1]" data-testid="strategy-native-alignment-summary">
                  <div className="truncate text-[#E2E8F0]">{nativeAlignmentArtifact.fileName}</div>
                  <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-[#94A3B8]">
                    <span>mode: {nativeAlignmentArtifact.parsed.artifact.mode}</span>
                    <span>repr: {nativeAlignmentArtifact.parsed.representation}</span>
                    <span>
                      hidden: {nativeAlignmentArtifact.parsed.srcHidden}→{nativeAlignmentArtifact.parsed.tgtHidden}
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-[#22D3EE]">
                    <span>outputRank = {nativeAlignmentArtifact.parsed.outputRank}</span>
                    <span>inputRank = {nativeAlignmentArtifact.parsed.inputRank}</span>
                    <span>rank = {nativeAlignmentArtifact.parsed.rank}</span>
                  </div>
                </div>
              ) : (
                <div className="text-[10px] text-[#F59E0B] font-sans">
                  Upload a <code>weightlab.basis-alignment/1</code> JSON artifact to execute Native Basis Alignment rules.
                </div>
              )}
            </div>
          )}

          {/* Compiled Execution Plan & Warnings */}
          <div className="p-3 rounded border border-border-subtle bg-[#101521] space-y-2.5">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-[#F8FAFC] font-semibold">Compiled Strategy Plan</span>
              <span className="text-[#22D3EE] tabular-nums">
                {compiledPlan.uniqueExpertsCount} op{compiledPlan.uniqueExpertsCount === 1 ? '' : 's'}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-1.5 font-mono text-[10px] tabular-nums">
              <div className="p-1.5 rounded bg-[#0B0F17] border border-border-subtle">
                <div className="text-text-muted">Layers</div>
                <div className="text-[#F8FAFC] font-bold">{compiledPlan.uniqueLayersTouched.length}L</div>
              </div>
              <div className="p-1.5 rounded bg-[#0B0F17] border border-border-subtle">
                <div className="text-text-muted">Avg G / U / D</div>
                <div className="text-[#F8FAFC] font-bold">
                  {Math.round(compiledPlan.avgGateRatio * 100)}/{Math.round(compiledPlan.avgUpRatio * 100)}/
                  {Math.round(compiledPlan.avgDownRatio * 100)}
                </div>
              </div>
              <div className="p-1.5 rounded bg-[#0B0F17] border border-border-subtle">
                <div className="text-text-muted">Patched</div>
                <div className="text-[#F8FAFC] font-bold">
                  {formatBytes(compiledPlan.estimatedPatchedBytes)}
                </div>
              </div>
            </div>

            {compiledPlan.warnings.length > 0 && (
              <div className="space-y-1">
                {compiledPlan.warnings.map((w, i) => (
                  <InlineAlert
                    key={i}
                    severity="warning"
                    announceMode="none"
                    className="flex items-start gap-1.5 px-2 py-1.5 bg-[#1B160F] text-[10px] leading-snug"
                  >
                    <AlertTriangle className="w-3.5 h-3.5 text-[#F59E0B] shrink-0 mt-0.5" aria-hidden="true" />
                    <span>{w}</span>
                  </InlineAlert>
                ))}
              </div>
            )}

            <button
              type="button"
              disabled={
                isReadOnly ||
                compiledPlan.operations.length === 0 ||
                Boolean(busyLabel) ||
                (usesNativeBasisAlignment && !nativeAlignmentArtifact)
              }
              onClick={() => void onExecuteStrategy(compiledPlan)}
              className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold disabled:opacity-40 transition-colors cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              <span>
                Execute Strategy ({compiledPlan.uniqueExpertsCount} Expert
                {compiledPlan.uniqueExpertsCount === 1 ? '' : 's'})
              </span>
            </button>
          </div>
        </div>
      )}

      {/* ================================================================ */}
      {/* SUB-TAB 2: VISUAL LAYER ALIGNMENT MAP (QWEN VS INKLING)          */}
      {/* ================================================================ */}
      {subTab === 'alignment' && (
        <LayerAlignmentMapView
          moeArchitecture={moeArchitecture}
          selectedLayer={selectedLayer}
          selectedExpert={selectedExpert}
          editRevision={editRevision}
          donorDemoId={alignmentDonorId}
          onDonorDemoIdChange={setAlignmentDonorId}
          hasCustomDonor={hasCustomDonor}
          customDonorLabel={customDonorLabel}
          queuedLayers={queuedLayers}
          buildMoeLayerAlignmentMap={buildMoeLayerAlignmentMap}
          evaluateMoeAlignedLayerExperts={evaluateMoeAlignedLayerExperts}
          onSelectExpert={onSelectExpert}
          onAddSelectionToStrategy={handleAddFromAlignmentMap}
        />
      )}
      </TabPanel>
    </div>
  );
}
