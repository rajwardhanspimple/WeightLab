import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Archive,
  BookOpen,
  Check,
  CheckCircle2,
  Copy,
  Download,
  ExternalLink,
  FileCheck2,
  FileCode2,
  Layers,
  Lock,
  ShieldAlert,
  ShieldCheck,
  Upload,
} from 'lucide-react';
import { parseExpertIndexList } from '../../engines/experts/expertStrategy';
import { ActionButton } from '../ui';
import { MoEArchitectureInfo } from '../../engines/moe/moeEngine';
import {
  CANONICAL_MOE_LAYOUT_STANDARDS,
  checkMoexInjectionCompatibility,
  detectModelMoEFamily,
  detectSourceTensorLayoutStandard,
  getMoEFamilySpec,
  MOE_FAMILY_TAXONOMY,
  MOEX_ALIGNMENT,
  MOEX_EXPX_JSON_SCHEMA,
  MOEX_EXPX_SCHEMA_PROFILE,
  MoEFamilyId,
  MoEXExtractionOptions,
  MoEXExtractionResult,
  MoEXFamilyRoutingConfig,
  ParsedMoEXArchive,
} from '../../core/formats/moexCodec';
import { UnifiedModel } from '../../core/types';
import { InlineAlert } from '../ui/InlineAlert';
import { useAnnounce } from '../a11y/LiveAnnouncer';
import { FormField } from '../ui/FormField';
import { TabList, TabPanel, useTabGroup } from '../ui/TabList';
import { ToggleChip, ToggleGroup } from '../ui/ToggleChip';

export interface MoEXVaultEntry {
  id: string;
  fileName: string;
  bytes: Uint8Array;
  archive: ParsedMoEXArchive;
}

interface MoEXExtractorPanelProps {
  model: UnifiedModel;
  moeArchitecture: MoEArchitectureInfo | null;
  selectedLayer: number;
  selectedExpert: number;
  vaultEntries: MoEXVaultEntry[];
  onExtractMoex: (
    options: MoEXExtractionOptions,
  ) => Promise<{ result: MoEXExtractionResult; archive: ParsedMoEXArchive } | null>;
  onImportMoexFile: (file: File) => Promise<ParsedMoEXArchive | null>;
  onInjectMoexExpert: (
    archive: ParsedMoEXArchive,
    expertRecord: ParsedMoEXArchive['manifest']['experts'][number],
    targetLayer: number,
    targetExpert: number,
  ) => Promise<boolean>;
  onOpenArchiveInStudio: (archive: ParsedMoEXArchive) => void;
}

function formatByteSize(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 ** 2).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function triggerBinaryDownload(bytes: Uint8Array, fileName: string) {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export const MoEXExtractorPanel: React.FC<MoEXExtractorPanelProps> = ({
  model,
  moeArchitecture,
  selectedLayer,
  selectedExpert,
  vaultEntries,
  onExtractMoex,
  onImportMoexFile,
  onInjectMoexExpert,
  onOpenArchiveInStudio,
}) => {
  const announce = useAnnounce();
  const lastAnnouncedVaultIdRef = useRef<string | null>(null);
  const detected = useMemo(
    () => detectModelMoEFamily(model, moeArchitecture),
    [model, moeArchitecture],
  );
  const detectedLayout = useMemo(
    () => detectSourceTensorLayoutStandard(model, moeArchitecture),
    [model, moeArchitecture],
  );

  const [subTab, setSubTab] = useState<'extract' | 'vault' | 'taxonomy' | 'spec'>('extract');
  const moexTabs = useTabGroup();
  const [schemaCopied, setSchemaCopied] = useState(false);
  const [selectedFamily, setSelectedFamily] = useState<MoEFamilyId>(detected.family);
  useEffect(() => {
    setSelectedFamily(detected.family);
  }, [model.id, detected.family]);
  const [scope, setScope] = useState<'single' | 'range' | 'layer'>('single');
  const [rangeText, setRangeText] = useState('0, 1, 2-3');
  const [includeRouterRow, setIncludeRouterRow] = useState(true);
  const [includeSharedSidecar, setIncludeSharedSidecar] = useState(true);
  const [extracting, setExtracting] = useState(false);

  // Family-specific optional parameters
  const [capacityFactor, setCapacityFactor] = useState(1.25);
  const [slotsPerExpert, setSlotsPerExpert] = useState(4);
  const [sharedExpertCount, setSharedExpertCount] = useState(2);
  const [depthCapacityRatio, setDepthCapacityRatio] = useState(0.5);
  const [loraRank, setLoraRank] = useState(16);
  const [modalityTag, setModalityTag] = useState<'text' | 'vision' | 'audio' | 'cross_modal'>('cross_modal');

  // Vault / import inspector state
  const [activeVaultId, setActiveVaultId] = useState<string | null>(null);
  const [selectedArchiveExpertIdx, setSelectedArchiveExpertIdx] = useState(0);
  const [injecting, setInjecting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const familySpec = useMemo(() => getMoEFamilySpec(selectedFamily), [selectedFamily]);
  const maxExperts = moeArchitecture?.expertsPerLayer ?? 32;

  const targetIndices = useMemo(() => {
    if (scope === 'single') return [Math.min(Math.max(0, selectedExpert), maxExperts - 1)];
    if (scope === 'layer') {
      return Array.from({ length: maxExperts }, (_, i) => i);
    }
    const parsed = parseExpertIndexList(rangeText, maxExperts);
    return parsed.length > 0 ? parsed : [selectedExpert];
  }, [scope, selectedExpert, rangeText, maxExperts]);

  const activeVaultEntry = useMemo(() => {
    if (vaultEntries.length === 0) return null;
    if (activeVaultId) {
      const found = vaultEntries.find((v) => v.id === activeVaultId);
      if (found) return found;
    }
    return vaultEntries[0];
  }, [vaultEntries, activeVaultId]);

  const activeArchiveExpert = useMemo(() => {
    if (!activeVaultEntry) return null;
    const list = activeVaultEntry.archive.manifest.experts;
    return list[Math.min(selectedArchiveExpertIdx, Math.max(0, list.length - 1))] ?? null;
  }, [activeVaultEntry, selectedArchiveExpertIdx]);

  const injectionCompat = useMemo(() => {
    if (!activeVaultEntry || !activeArchiveExpert) return null;
    return checkMoexInjectionCompatibility(
      activeVaultEntry.archive,
      activeArchiveExpert,
      moeArchitecture,
      selectedLayer,
    );
  }, [activeVaultEntry, activeArchiveExpert, moeArchitecture, selectedLayer]);

  useEffect(() => {
    if (!activeVaultEntry) {
      lastAnnouncedVaultIdRef.current = null;
      return;
    }
    if (lastAnnouncedVaultIdRef.current === activeVaultEntry.id) return;
    lastAnnouncedVaultIdRef.current = activeVaultEntry.id;
    const { bitExactVerified, checkedTensors } = activeVaultEntry.archive.verification;
    if (bitExactVerified) {
      announce(
        `${activeVaultEntry.fileName}: bit-exact verified across ${checkedTensors} tensors.`,
        'polite',
      );
    } else {
      announce(`${activeVaultEntry.fileName}: integrity check failed.`, 'assertive');
    }
  }, [activeVaultEntry, announce]);

  const handleExtract = async (downloadImmediately: boolean) => {
    setExtracting(true);
    try {
      const overrides: Partial<MoEXFamilyRoutingConfig> = {
        routingMechanism: familySpec.defaultRouting,
        capacityFactor,
        slotsPerExpert,
        sharedExpertCount,
        depthCapacityRatio,
        loraRank,
        modalityTag,
      };
      const out = await onExtractMoex({
        layerIndex: selectedLayer,
        expertIndices: targetIndices,
        moeFamily: selectedFamily,
        familyConfigOverrides: overrides,
        includeRouterRow,
        includeSharedSidecar,
        isDenseClusterFallback: !moeArchitecture,
      });
      if (out) {
        if (downloadImmediately) {
          triggerBinaryDownload(out.result.bytes, out.result.fileName);
        }
        setSelectedArchiveExpertIdx(0);
        setSubTab('vault');
      }
    } finally {
      setExtracting(false);
    }
  };

  const handleUploadMoex = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.target.value = '';
    const archive = await onImportMoexFile(file);
    if (archive) {
      setActiveVaultId(null);
      setSelectedArchiveExpertIdx(0);
      setSubTab('vault');
    }
  };

  const handleInject = async () => {
    if (!activeVaultEntry || !activeArchiveExpert) return;
    setInjecting(true);
    try {
      await onInjectMoexExpert(
        activeVaultEntry.archive,
        activeArchiveExpert,
        selectedLayer,
        selectedExpert,
      );
    } finally {
      setInjecting(false);
    }
  };

  return (
    <div className="space-y-3" data-testid="moex-extractor-panel">
      {/* Compact Sub-View Switcher */}
      <TabList
        idPrefix={moexTabs.idPrefix}
        ariaLabel="MOEX extractor views"
        activeId={subTab}
        onChange={setSubTab}
        className="grid grid-cols-4 gap-1 p-1 rounded bg-obsidian border border-border-subtle"
        tabClassName="px-1.5 py-1.5 rounded text-[10.5px] font-mono flex items-center justify-center gap-1 transition-colors cursor-pointer whitespace-nowrap"
        items={[
          {
            id: 'extract',
            testId: 'moex-subtab-extract',
            activeClassName: 'bg-accent-cyan/20 text-accent-cyan-bright border border-accent-cyan/45',
            inactiveClassName: 'text-text-muted hover:text-text-bright border border-transparent',
            label: (
              <>
                <Archive className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>Extract</span>
              </>
            ),
          },
          {
            id: 'vault',
            testId: 'moex-subtab-vault',
            activeClassName: 'bg-status-nominal/20 text-status-nominal-bright border border-status-nominal/45',
            inactiveClassName: 'text-text-muted hover:text-text-bright border border-transparent',
            label: (
              <>
                <FileCheck2 className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>Vault ({vaultEntries.length})</span>
              </>
            ),
          },
          {
            id: 'taxonomy',
            testId: 'moex-subtab-taxonomy',
            activeClassName: 'bg-accent-violet/20 text-accent-violet-soft border border-accent-violet/45',
            inactiveClassName: 'text-text-muted hover:text-text-bright border border-transparent',
            label: (
              <>
                <BookOpen className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>8 Families</span>
              </>
            ),
          },
          {
            id: 'spec',
            testId: 'moex-subtab-spec',
            activeClassName: 'bg-accent-amber/20 text-accent-amber-soft border border-accent-amber/45',
            inactiveClassName: 'text-text-muted hover:text-text-bright border border-transparent',
            label: (
              <>
                <FileCode2 className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>Spec</span>
              </>
            ),
          },
        ]}
      />

      <TabPanel idPrefix={moexTabs.idPrefix} tabId={subTab}>
      {/* SUB-TAB 1: LOSSLESS .MOEX EXTRACTOR */}
      {subTab === 'extract' && (
        <div className="space-y-3">
          {/* Lossless Guarantee Banner */}
          <div className="p-2.5 rounded border border-status-nominal/35 bg-status-nominal/8 space-y-1">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="inline-flex items-center gap-1.5 font-semibold text-status-nominal-bright">
                <Lock className="w-3.5 h-3.5" />
                <span>MOEX v1 Lossless Container (.moex)</span>
              </span>
              <span className="text-[10px] text-status-nominal-soft tabular-nums">0 Bits Lost · 64B Aligned</span>
            </div>
            <p className="text-[11px] text-text-on-tint leading-snug">
              Copies untouched native binary blocks ({moeArchitecture?.dtype ?? 'NVFP4/GGUF'}) plus exact F32 router
              gate rows with zero dequantization and per-tensor SHA-256 verification.
            </p>
          </div>

          {/* Auto-Detected + Universal 8-Family MoE Selector */}
          <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2.5">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-text-primary font-semibold">MoE Architecture Family</span>
              <span className="text-[10px] text-accent-cyan-bright">
                Auto: {getMoEFamilySpec(detected.family).shortLabel}
              </span>
            </div>

            <select
              aria-label="Target MoE family taxonomy for .moex archive"
              value={selectedFamily}
              onChange={(e) => setSelectedFamily(e.target.value as MoEFamilyId)}
              className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2.5 py-1.5 text-xs font-mono text-text-bright focus:border-accent-cyan"
            >
              {MOE_FAMILY_TAXONOMY.map((fam) => (
                <option key={fam.id} value={fam.id}>
                  {fam.name}
                </option>
              ))}
            </select>

            <p className="text-[11px] text-text-muted leading-snug">{familySpec.definingCombination}</p>

            {/* Family-Specific Routing Parameter Controls */}
            <div className="grid grid-cols-2 gap-2 pt-1 border-t border-border-subtle/80">
              {(selectedFamily === 'topk_token_choice' || selectedFamily === 'expert_choice') && (
                <label className="space-y-1">
                  <span className="text-[10px] font-mono text-text-muted">Capacity Factor</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.5"
                    max="4.0"
                    value={capacityFactor}
                    onChange={(e) => setCapacityFactor(Number(e.target.value) || 1.25)}
                    className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright tabular-nums"
                  />
                </label>
              )}

              {selectedFamily === 'soft_differentiable' && (
                <label className="space-y-1">
                  <span className="text-[10px] font-mono text-text-muted">Slots / Expert (OT)</span>
                  <input
                    type="number"
                    min="1"
                    max="32"
                    value={slotsPerExpert}
                    onChange={(e) => setSlotsPerExpert(Number(e.target.value) || 4)}
                    className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright tabular-nums"
                  />
                </label>
              )}

              {selectedFamily === 'fine_grained_shared' && (
                <label className="space-y-1">
                  <span className="text-[10px] font-mono text-text-muted">Shared Experts (Ks)</span>
                  <input
                    type="number"
                    min="1"
                    max="8"
                    value={sharedExpertCount}
                    onChange={(e) => setSharedExpertCount(Number(e.target.value) || 2)}
                    className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright tabular-nums"
                  />
                </label>
              )}

              {selectedFamily === 'mixture_of_depths' && (
                <label className="space-y-1">
                  <span className="text-[10px] font-mono text-text-muted">MoD Depth Ratio</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.1"
                    max="1.0"
                    value={depthCapacityRatio}
                    onChange={(e) => setDepthCapacityRatio(Number(e.target.value) || 0.5)}
                    className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright tabular-nums"
                  />
                </label>
              )}

              {selectedFamily === 'hierarchical_multilevel' && (
                <label className="space-y-1">
                  <span className="text-[10px] font-mono text-text-muted">HMoRA LoRA Rank</span>
                  <input
                    type="number"
                    min="4"
                    max="128"
                    step="4"
                    value={loraRank}
                    onChange={(e) => setLoraRank(Number(e.target.value) || 16)}
                    className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright tabular-nums"
                  />
                </label>
              )}

              {selectedFamily === 'multimodal_structured' && (
                <label className="space-y-1">
                  <span className="text-[10px] font-mono text-text-muted">Modality Tag</span>
                  <select
                    value={modalityTag}
                    onChange={(e) => setModalityTag(e.target.value as 'text' | 'vision' | 'audio' | 'cross_modal')}
                    className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright"
                  >
                    <option value="cross_modal">Cross-Modal</option>
                    <option value="vision">Vision</option>
                    <option value="text">Text</option>
                    <option value="audio">Audio</option>
                  </select>
                </label>
              )}

              <div className="space-y-1">
                <span className="text-[10px] font-mono text-text-muted">Routing Mode</span>
                <div className="px-2 py-1 rounded bg-surface-elevated/70 border border-border-subtle text-[11px] font-mono text-text-on-tint truncate">
                  {familySpec.defaultRouting}
                </div>
              </div>
            </div>
          </div>

          {/* Extraction Scope & Payload Options */}
          <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2.5">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-text-primary font-semibold">Extraction Scope · blk.{selectedLayer}</span>
              <span className="text-[10px] text-text-muted tabular-nums">
                {targetIndices.length} expert{targetIndices.length === 1 ? '' : 's'}
              </span>
            </div>

            <ToggleGroup ariaLabel="Extraction scope" className="grid grid-cols-3 gap-1.5">
              {(
                [
                  ['single', `Selected E${selectedExpert}`],
                  ['range', 'Custom Range'],
                  ['layer', `All Layer (${maxExperts}E)`],
                ] as const
              ).map(([id, label]) => (
                <ToggleChip
                  key={id}
                  pressed={scope === id}
                  onClick={() => setScope(id)}
                  className={`px-2 py-1.5 rounded text-[11px] font-mono border cursor-pointer transition-colors ${
                    scope === id
                      ? 'bg-accent-cyan/20 border-accent-cyan/50 text-accent-cyan-bright'
                      : 'bg-surface-elevated border-control-border hover:border-control-border-hover text-text-muted hover:text-text-bright'
                  }`}
                >
                  {label}
                </ToggleChip>
              ))}
            </ToggleGroup>

            {scope === 'range' && (
              <label className="block space-y-1">
                <span className="text-[10px] font-mono text-text-muted">
                  Expert indices (e.g. 0, 4, 12-15 · max {maxExperts - 1})
                </span>
                <input
                  type="text"
                  value={rangeText}
                  onChange={(e) => setRangeText(e.target.value)}
                  className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2.5 py-1 text-xs font-mono text-text-bright"
                />
              </label>
            )}

            <div className="space-y-1.5 pt-1 text-[11px] font-mono text-text-on-tint">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeRouterRow}
                  onChange={(e) => setIncludeRouterRow(e.target.checked)}
                  className="accent-accent-cyan"
                />
                <span>Include exact F32 Router Row (ffn_gate_inp[E])</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeSharedSidecar}
                  onChange={(e) => setIncludeSharedSidecar(e.target.checked)}
                  className="accent-accent-cyan"
                />
                <span>Attach Shared / Family Sidecar Tensors (if present)</span>
              </label>
            </div>

            <div className="grid grid-cols-2 gap-2 pt-1">
              <button
                type="button"
                disabled={extracting}
                onClick={() => void handleExtract(true)}
                data-testid="btn-extract-download-moex"
                className="px-3 py-2 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <Download className="w-3.5 h-3.5" />
                <span>{extracting ? 'Packing…' : 'Extract & Save .moex'}</span>
              </button>
              <button
                type="button"
                disabled={extracting}
                onClick={() => void handleExtract(false)}
                data-testid="btn-extract-vault-moex"
                className="px-3 py-2 rounded bg-surface-elevated hover:bg-surface-hover border border-accent-cyan/45 text-accent-cyan-bright text-xs font-mono flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <Archive className="w-3.5 h-3.5" />
                <span>Extract to Vault</span>
              </button>
            </div>
          </div>

          {/* Binary Wire Structure Summary */}
          <div className="p-2.5 rounded border border-border-subtle bg-surface-deep text-[10px] font-mono text-text-muted space-y-1">
            <div className="text-text-on-tint font-semibold">MOEX v1 Binary Wire Layout</div>
            <div className="grid grid-cols-3 gap-1 text-center">
              <div className="p-1.5 rounded bg-surface-elevated border border-border-subtle">
                <div className="text-accent-cyan-bright">64B Header</div>
                <div className="text-[9px]">Magic + SHA-256</div>
              </div>
              <div className="p-1.5 rounded bg-surface-elevated border border-border-subtle">
                <div className="text-accent-violet-soft">JSON Manifest</div>
                <div className="text-[9px]">8-Family Routing</div>
              </div>
              <div className="p-1.5 rounded bg-surface-elevated border border-border-subtle">
                <div className="text-status-nominal-bright">64B Raw Payload</div>
                <div className="text-[9px]">0-Bit-Loss Bytes</div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 2: .MOEX SESSION VAULT, CRYPTOGRAPHIC VERIFIER & LOSSLESS INJECTOR */}
      {subTab === 'vault' && (
        <div className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-text-bright font-mono">
              Extracted & Imported .moex Vault
            </span>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="px-2.5 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[11px] font-mono text-accent-cyan-bright flex items-center gap-1 cursor-pointer"
            >
              <Upload className="w-3 h-3" />
              <span>Open .moex File</span>
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".moex"
              onChange={(e) => void handleUploadMoex(e)}
              className="hidden"
            />
          </div>

          {vaultEntries.length === 0 ? (
            <div className="p-4 rounded border border-dashed border-border-subtle bg-surface-deep text-center space-y-2">
              <div className="text-xs font-mono text-text-muted">
                No .moex expert archives in vault yet.
              </div>
              <button
                type="button"
                onClick={() => setSubTab('extract')}
                className="px-3 py-1.5 rounded bg-accent-cyan/20 border border-accent-cyan/45 text-[11px] font-mono text-accent-cyan-bright cursor-pointer"
              >
                Extract blk.{selectedLayer}·E{selectedExpert} to .moex
              </button>
            </div>
          ) : (
            <>
              {/* Vault Archive Selector */}
              <ToggleGroup ariaLabel="Vault archives" className="space-y-1 max-h-28 overflow-y-auto">
                {vaultEntries.map((entry) => {
                  const isSel = activeVaultEntry?.id === entry.id;
                  const fam = getMoEFamilySpec(entry.archive.manifest.moeFamily);
                  return (
                    <ToggleChip
                      key={entry.id}
                      pressed={isSel}
                      onClick={() => {
                        setActiveVaultId(entry.id);
                        setSelectedArchiveExpertIdx(0);
                      }}
                      className={`w-full text-left px-2.5 py-1.5 rounded border text-[11px] font-mono flex items-center justify-between gap-2 cursor-pointer ${
                        isSel
                          ? 'bg-surface-elevated border-status-nominal/55 text-text-bright'
                          : 'bg-surface-deep border-control-border hover:border-control-border-hover text-text-muted hover:text-text-primary'
                      }`}
                    >
                      <span className="truncate">{entry.fileName}</span>
                      <span className="shrink-0 text-[10px] text-status-nominal-bright tabular-nums">
                        {fam.shortLabel} · {formatByteSize(entry.bytes.byteLength)}
                      </span>
                    </ToggleChip>
                  );
                })}
              </ToggleGroup>

              {/* Active .moex Cryptographic Verification & Details */}
              {activeVaultEntry && activeArchiveExpert && (
                <div className="p-3 rounded border border-border-subtle bg-surface-deep space-y-2.5">
                  <InlineAlert
                    severity={activeVaultEntry.archive.verification.bitExactVerified ? 'success' : 'error'}
                    announceMode="none"
                    className="px-2.5 py-1.5 flex items-center justify-between text-[11px] font-mono"
                  >
                    <span className="inline-flex items-center gap-1.5 font-semibold">
                      {activeVaultEntry.archive.verification.bitExactVerified ? (
                        <ShieldCheck className="w-3.5 h-3.5" aria-hidden="true" />
                      ) : (
                        <ShieldAlert className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>
                        {activeVaultEntry.archive.verification.bitExactVerified
                          ? 'BIT-EXACT VERIFIED (0 BITS LOST)'
                          : 'INTEGRITY CHECK FAILED'}
                      </span>
                    </span>
                    <span className="text-[10px] tabular-nums">
                      {activeVaultEntry.archive.verification.checkedTensors} tensors
                    </span>
                  </InlineAlert>

                  {/* Metadata Summary */}
                  <div className="grid grid-cols-2 gap-1.5 text-[10px] font-mono">
                    <div className="p-1.5 rounded bg-surface border border-border-subtle">
                      <div className="text-text-muted">MoE Family</div>
                      <div className="text-text-primary truncate">
                        {getMoEFamilySpec(activeVaultEntry.archive.manifest.moeFamily).name}
                      </div>
                    </div>
                    <div className="p-1.5 rounded bg-surface border border-border-subtle">
                      <div className="text-text-muted">Payload SHA-256</div>
                      <div className="text-accent-cyan-bright tabular-nums truncate">
                        {activeVaultEntry.archive.manifest.integrity.payloadSha256.slice(0, 16)}…
                      </div>
                    </div>
                    <div className="p-1.5 rounded bg-surface border border-border-subtle">
                      <div className="text-text-muted">Source Layout</div>
                      <div className="text-accent-amber-soft truncate">
                        {activeVaultEntry.archive.manifest.sourceModel.sourceLayoutStandard}
                      </div>
                    </div>
                    <div className="p-1.5 rounded bg-surface border border-border-subtle">
                      <div className="text-text-muted">EXPX→MOEX Schema</div>
                      <div
                        className={
                          activeVaultEntry.archive.verification.schemaValid
                            ? 'text-status-nominal-bright font-semibold truncate'
                            : 'text-status-hazard-soft font-semibold truncate'
                        }
                      >
                        {activeVaultEntry.archive.verification.schemaValid
                          ? 'VALID (.moex only)'
                          : 'SCHEMA ERROR'}
                      </div>
                    </div>
                  </div>

                  {/* Expert selector inside multi-expert archive */}
                  {activeVaultEntry.archive.manifest.experts.length > 1 && (
                    <FormField label="Select expert inside .moex archive" srOnlyLabel>
                      {(id) => (
                        <select
                          id={id}
                          value={selectedArchiveExpertIdx}
                          onChange={(e) => setSelectedArchiveExpertIdx(Number(e.target.value))}
                          className="w-full bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright"
                        >
                          {activeVaultEntry.archive.manifest.experts.map((ex, idx) => (
                            <option key={`${ex.layerIndex}_${ex.expertIndex}_${idx}`} value={idx}>
                              {ex.label} ({ex.sourceDtype} · {ex.tensors.length} tensors)
                            </option>
                          ))}
                        </select>
                      )}
                    </FormField>
                  )}

                  {/* Tensor Payload Table */}
                  <div className="space-y-1">
                    {activeArchiveExpert.tensors.map((t) => (
                      <div
                        key={t.id}
                        className="px-2 py-1 rounded bg-surface border border-border-subtle/80 flex items-center justify-between text-[10px] font-mono"
                      >
                        <div className="min-w-0">
                          <span className="text-accent-cyan-bright">{t.role}</span>
                          <span className="text-text-muted ml-1.5">
                            [{t.logicalShape.join('×')}] · {t.dtype}
                          </span>
                        </div>
                        <div className="shrink-0 text-text-muted tabular-nums">
                          {formatByteSize(t.byteLength)} · #{t.sha256.slice(0, 6)}
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Transfer Preflight Verdict & Direct Lossless Staging */}
                  {injectionCompat && (
                    <InlineAlert
                      severity={
                        injectionCompat.bitExactPossible && injectionCompat.preflight.verified
                          ? 'info'
                          : injectionCompat.mode === 'read_only_native' || injectionCompat.mode === 'incompatible'
                            ? 'error'
                            : 'warning'
                      }
                      announceMode="none"
                      data-testid="moex-preflight-verdict"
                      className="p-2 text-[10px] font-mono space-y-1.5"
                    >
                      <div data-preflight-mode={injectionCompat.mode} className="space-y-1.5">
                        <div className="flex items-center justify-between gap-2 font-semibold">
                          <span className="flex items-center gap-1">
                            {injectionCompat.bitExactPossible && injectionCompat.preflight.verified ? (
                              <ShieldCheck className="w-3.5 h-3.5 text-accent-cyan-bright shrink-0" aria-hidden="true" />
                            ) : injectionCompat.mode === 'read_only_native' ? (
                              <Lock className="w-3.5 h-3.5 text-status-hazard-soft shrink-0" aria-hidden="true" />
                            ) : (
                              <ShieldAlert className="w-3.5 h-3.5 text-accent-amber shrink-0" aria-hidden="true" />
                            )}
                            <span>
                              {injectionCompat.mode === 'lossless_direct_splice'
                                ? 'Transfer Preflight Verified'
                                : injectionCompat.mode === 'layout_match_unverified'
                                  ? 'Preflight Unverified — Staging Blocked'
                                  : injectionCompat.mode === 'read_only_native'
                                    ? 'Native MOEX Read-Only — Staging Blocked'
                                    : injectionCompat.mode === 'cross_arch_subspace_required'
                                      ? 'Layout Mismatch — Raw Staging Blocked'
                                      : 'Incompatible Archive'}
                            </span>
                          </span>
                          <span className="text-[9px] opacity-80 shrink-0">
                            {injectionCompat.preflight.checks.filter((c) => c.passed).length}/
                            {injectionCompat.preflight.checks.length} checks
                          </span>
                        </div>
                        <div className="leading-relaxed">{injectionCompat.reason}</div>
                        {injectionCompat.preflight.checks.length > 0 && (
                          <div className="space-y-0.5 pt-1 border-t border-white/10" data-testid="moex-preflight-checklist">
                            {injectionCompat.preflight.checks.map((chk) => (
                              <div key={chk.id} className="flex items-start gap-1.5 text-[9.5px]">
                                <span className={chk.passed ? 'text-status-nominal-bright shrink-0' : 'text-status-hazard-soft shrink-0'}>
                                  {chk.passed ? '✓' : '✗'}
                                </span>
                                <span className="min-w-0">
                                  <span className="font-semibold">{chk.label}:</span>{' '}
                                  <span className="opacity-90">{chk.detail}</span>
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </InlineAlert>
                  )}

                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      disabled={
                        injecting ||
                        Boolean(model.isReadOnly) ||
                        !injectionCompat?.bitExactPossible ||
                        !injectionCompat?.preflight.verified
                      }
                      onClick={() => void handleInject()}
                      data-testid="btn-inject-moex"
                      className="col-span-2 px-3 py-1.5 rounded bg-status-nominal hover:bg-status-nominal-bright text-text-inverse text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-40"
                    >
                      <Layers className="w-3.5 h-3.5" />
                      <span>
                        {injecting
                          ? 'Splicing…'
                          : model.isReadOnly
                            ? 'Active Model Read-Only'
                            : injectionCompat?.mode === 'read_only_native'
                              ? 'Native MOEX Read-Only (Staging Disabled)'
                              : injectionCompat?.mode === 'layout_match_unverified'
                                ? 'Preflight Unverified — Staging Blocked'
                                : injectionCompat?.bitExactPossible && injectionCompat?.preflight.verified
                                  ? `Stage Verified Expert into blk.${selectedLayer} · E${selectedExpert}`
                                  : 'Staging Unavailable'}
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => triggerBinaryDownload(activeVaultEntry.bytes, activeVaultEntry.fileName)}
                      className="px-2.5 py-1.5 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[11px] font-mono text-text-primary flex items-center justify-center gap-1 cursor-pointer"
                    >
                      <Download className="w-3 h-3" />
                      <span>Download .moex</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onOpenArchiveInStudio(activeVaultEntry.archive)}
                      className="px-2.5 py-1.5 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[11px] font-mono text-accent-cyan-bright flex items-center justify-center gap-1 cursor-pointer"
                    >
                      <ExternalLink className="w-3 h-3" />
                      <span>Inspect in Studio</span>
                    </button>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* SUB-TAB 3: 8-FAMILY UNIVERSAL MOE TAXONOMY & RESEARCH SOURCES */}
      {subTab === 'taxonomy' && (
        <div className="space-y-2" data-testid="moex-taxonomy-list">
          <div className="px-2.5 py-2 rounded border border-border-subtle bg-surface-deep text-[11px] text-text-on-tint">
            <span className="font-semibold text-accent-violet-soft">Universal 8-Family MoE Support</span> —{' '}
            <span className="font-mono text-status-nominal-soft">.moex</span> v1 preserves {MOEX_ALIGNMENT}-byte aligned raw
            quantized blocks and family-specific routing descriptors across all eight MoE architectures.
          </div>

          <div className="space-y-2 max-h-[500px] overflow-y-auto pr-0.5">
            {MOE_FAMILY_TAXONOMY.map((fam) => {
              const isSelected = fam.id === selectedFamily;
              return (
                <div
                  key={fam.id}
                  className={`p-2.5 rounded border space-y-1.5 ${
                    isSelected
                      ? 'border-accent-cyan/55 bg-surface-deep'
                      : 'border-border-subtle bg-surface-deep'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-text-bright">{fam.name}</span>
                    <ActionButton
                      onClick={() => {
                        setSelectedFamily(fam.id);
                        setSubTab('extract');
                      }}
                      className="text-[10px] font-mono text-accent-cyan-bright hover:text-accent-cyan-soft shrink-0"
                    >
                      Use Family
                    </ActionButton>
                  </div>
                  <p className="text-[11px] text-text-on-tint leading-snug">{fam.definingCombination}</p>
                  <div className="text-[10px] font-mono text-text-muted">
                    Examples: <span className="text-text-primary">{fam.representativeExamples.join(' · ')}</span>
                  </div>
                  <div className="text-[10px] font-mono text-status-nominal-soft flex items-center gap-1">
                    <CheckCircle2 className="w-3 h-3 shrink-0" />
                    <span>{fam.losslessNotes}</span>
                  </div>
                  <div className="pt-1 border-t border-border-subtle/70 space-y-0.5">
                    {fam.citations.map((c) => (
                      <div key={c.title} className="text-[10px] text-text-muted">
                        <span className="text-accent-violet-soft font-mono">[{c.venue}]</span> {c.title} — {c.authors} (
                        <span className="font-mono text-text-on-tint">{c.reference}</span>)
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* SUB-TAB 4: GGUF / SAFETENSORS LAYOUT STANDARDIZATION & EXPX->MOEX JSON SCHEMA */}
      {subTab === 'spec' && (
        <div className="space-y-2.5" data-testid="moex-spec-panel">
          {/* Policy Banner */}
          <div className="p-2.5 rounded border border-accent-amber/40 bg-accent-amber/10 space-y-1">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="font-semibold text-accent-amber-soft">EXPX Schema → .moex Output Only</span>
              <span className="text-[10px] text-status-nominal-bright">{MOEX_EXPX_SCHEMA_PROFILE}</span>
            </div>
            <p className="text-[11px] text-text-primary leading-snug">
              The Expert Exchange (<span className="font-mono text-accent-amber-soft">.expx</span>) Draft 2020-12 JSON Schema
              validates every manifest header, GGUF/SafeTensors tensor layout map, and SHA-256 checksum inside{' '}
              <span className="font-mono text-status-nominal-soft">.moex</span>—the sole standalone binary file format emitted.
            </p>
          </div>

          {/* GGUF vs SafeTensors Layout Standardization Map */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-text-on-tint font-semibold">GGUF &amp; SafeTensors Gate/Expert Indexing</span>
              <span className="text-[10px] text-accent-cyan-bright">Active: {detectedLayout.standard}</span>
            </div>
            <div className="space-y-1.5 max-h-[240px] overflow-y-auto pr-0.5">
              {CANONICAL_MOE_LAYOUT_STANDARDS.map((std) => {
                const isActive = std.id === detectedLayout.standard;
                return (
                  <div
                    key={std.id}
                    className={`p-2 rounded border space-y-1 text-[10px] font-mono ${
                      isActive
                        ? 'border-accent-cyan/55 bg-surface-deep'
                        : 'border-border-subtle bg-surface-deep'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-text-bright font-semibold">{std.ecosystem}</span>
                      <span className="text-accent-violet-soft truncate">{std.architectures.slice(0, 2).join(' · ')}</span>
                    </div>
                    <div className="text-text-muted">
                      Gate: <span className="text-accent-cyan-bright">{std.gateTensorPattern}</span>
                    </div>
                    <div className="text-text-muted">
                      Experts: <span className="text-status-nominal-soft">{std.routedExpertPattern}</span>
                    </div>
                    <div className="text-text-muted">
                      Bias/Shared: <span className="text-accent-amber-soft">{std.routerBiasPattern}</span>
                    </div>
                    <div className="text-text-on-tint font-sans text-[10.5px] leading-snug">{std.indexingRule}</div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Formal EXPX -> MOEX JSON Schema Viewer */}
          <div className="p-2.5 rounded border border-border-subtle bg-surface-deep space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-mono font-semibold text-text-primary">
                schemas/moex.schema.json (Draft 2020-12)
              </span>
              <button
                type="button"
                data-testid="btn-copy-moex-schema"
                onClick={() => {
                  void navigator.clipboard?.writeText(JSON.stringify(MOEX_EXPX_JSON_SCHEMA, null, 2));
                  setSchemaCopied(true);
                  announce('Copied MOEX JSON schema to clipboard.', 'polite');
                  setTimeout(() => setSchemaCopied(false), 1800);
                }}
                className="px-2 py-0.5 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[10px] font-mono text-accent-cyan-bright inline-flex items-center gap-1 cursor-pointer"
              >
                {schemaCopied ? <Check className="w-3 h-3 text-status-nominal-bright" /> : <Copy className="w-3 h-3" />}
                <span>{schemaCopied ? 'Copied' : 'Copy JSON'}</span>
              </button>
            </div>
            <pre className="p-2 rounded bg-obsidian border border-border-subtle text-[9.5px] font-mono text-text-muted max-h-[195px] overflow-auto leading-relaxed">
              {JSON.stringify(MOEX_EXPX_JSON_SCHEMA, null, 2)}
            </pre>
          </div>
        </div>
      )}
      </TabPanel>
    </div>
  );
};
