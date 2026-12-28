import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight, FolderOpen, Globe, Search } from 'lucide-react';
import { formatBytes, formatParams } from '../core/colormaps';
import { formatShortcutLabel } from '../core/shortcuts';
import { DEMO_FIXTURES, DemoModelId } from '../core/demoModels';
import { ByteMapSegment } from '../core/types';
import { PhysicalLayerGrid } from './PhysicalLayerGrid';
import {byteMapPresentation,byteMapSegmentLabel,byteMapOverviewLabel} from './byteMapPresentation';
import { storedAtlasIdentities } from '../core/storageTopology';
import { WeightLabStore } from '../state/useWeightLabStore';
import { InlineAlert } from './InlineAlert';
import { useAnnounce } from './LiveAnnouncer';
import { AccessibleListbox } from './ui/AccessibleListbox';
import { ActionButton, IconButton } from './ui';
import { ToggleChip, ToggleGroup } from './ui/ToggleChip';
import { resolveGlossaryTerm } from '../core/glossary';
import { TermPopover } from './TermPopover';

interface LeftExplorerProps {
  store: WeightLabStore;
  onPick: () => void;
  searchInputRef?: React.RefObject<HTMLInputElement | null>;
}

function segmentColor(seg: ByteMapSegment, isSelected: boolean, isModified: boolean): string {
  if (isSelected) return '#06B6D4';
  if (isModified) return '#F59E0B';
  if (seg.kind === 'header') return '#64748B';
  if (seg.kind === 'metadata') return '#475569';
  if (seg.kind === 'tensor_table') return '#334155';
  if (seg.kind === 'padding') return '#1E293B';
  const dt = seg.dtype?.toUpperCase() ?? '';
  if (dt.includes('NVFP4') || dt.includes('MXFP4')) return '#059669';
  if (dt.includes('Q4_K')) return '#0E7490';
  if (dt.includes('Q4')) return '#1D4ED8';
  if (dt.includes('Q8')) return '#0F766E';
  if (dt.includes('F16') || dt.includes('BF16')) return '#4338CA';
  return '#334155';
}

const COMPACT_FIXTURES = DEMO_FIXTURES.filter((f) => f.group === 'compact');
const LARGE_OFFLINE_FIXTURES = DEMO_FIXTURES.filter((f) => f.group === 'large');
const LIVE_HF_FIXTURES = DEMO_FIXTURES.filter((f) => f.group === 'live_hf');

export function LeftExplorer({ store, onPick, searchInputRef }: LeftExplorerProps) {
  const {
    model,
    activeDemoId,
    hfEnabled,
    selectedTensorName,
    selectTensor,
    modifiedTensorNames,
    promotedDtypes,
    switchDemo,
    loadHuggingFaceRepo,
    loadLocalFiles,
    hydratingTensorName,
    getResolvedDtype,
  } = store;

  const syntheticFixture=!!model&&DEMO_FIXTURES.some(f=>f.id===activeDemoId&&!f.isLiveHf)&&model.formatVersion!=='SafeTensors · Live HF';
  const [query, setQuery] = useState('');
  const [hfRepoInput, setHfRepoInput] = useState('');
  const [dtypeFilter, setDtypeFilter] = useState<string>('ALL');
  const [roleCategory, setRoleCategory] = useState<'all' | 'attn' | 'ffn' | 'norm'>('all');
  const [modifiedOnly, setModifiedOnly] = useState(false);
  const [showByteMap, setShowByteMap] = useState(false);
  const [activeSegIndex, setActiveSegIndex] = useState(0);
  const byteMapScope=model?byteMapPresentation(model.format,model.formatVersion,model.sourceFiles?.length??0,syntheticFixture):null;
  const byteMapSegments = model?.byteMapSegments ?? [];
  const safeSegIndex = byteMapSegments.length > 0 ? Math.max(0, Math.min(activeSegIndex, byteMapSegments.length - 1)) : 0;
  const activeSeg = byteMapSegments[safeSegIndex] ?? null;
  const announce = useAnnounce();
  const prevEmptyFilterRef = useRef(false);
  const [isDragging, setIsDragging] = useState(false);


  // UB-032: Reset dtype filter whenever the active checkpoint changes
  useEffect(() => {
    setDtypeFilter('ALL');
  }, [model?.id]);

  // Sync byte-map scrubber to the selected tensor when model or selection changes
  useEffect(() => {
    if (!model || model.byteMapSegments.length === 0) {
      setActiveSegIndex(0);
      return;
    }
    const idx = model.byteMapSegments.findIndex((seg) => seg.tensorName === selectedTensorName);
    setActiveSegIndex(idx >= 0 ? idx : 0);
  }, [model?.id, selectedTensorName]);

  const dtypes = useMemo(() => {
    if (!model) return [];
    const s = new Set<string>();
    for (const t of model.tensors) s.add(getResolvedDtype(t.name));
    return Array.from(s).sort();
  }, [model, getResolvedDtype]);

  const physicalIdentities=useMemo(()=>new Map(storedAtlasIdentities(model?.tensors??[]).map(t=>[t.name,t])),[model]);
  const filteredTensors = useMemo(() => {
    if (!model) return [];
    const q = query.trim().toLowerCase();
    return model.tensors.filter((t) => {
      if (modifiedOnly && !modifiedTensorNames.has(t.name)) return false;
      if (dtypeFilter !== 'ALL' && getResolvedDtype(t.name) !== dtypeFilter) return false;
      const id=physicalIdentities.get(t.name);
      if(roleCategory==='attn'&&id?.role!=='Attention')return false;
      if(roleCategory==='ffn'&&(!id||!['Feedforward','Expert','Router','Shared expert projection','Shared gate'].includes(id.role)))return false;
      if(roleCategory==='norm'&&(!id||!['Norm','Embedding','Output'].includes(id.role)))return false;
      if(q&&!t.name.toLowerCase().includes(q)&&!t.role.toLowerCase().includes(q)&&!id?.role.toLowerCase().includes(q)&&!id?.groupLabel.toLowerCase().includes(q))return false;
      return true;
    });
  }, [model, query, dtypeFilter, roleCategory, modifiedOnly, modifiedTensorNames, getResolvedDtype,physicalIdentities]);

  const isEmptyFilter = Boolean(model) && filteredTensors.length === 0;
  useEffect(() => {
    if (isEmptyFilter && !prevEmptyFilterRef.current) {
      announce('No tensors match the active filter.', {
        politeness: 'polite',
        throttleKey: 'explorer-empty-filter',
        throttleMs: 500,
      });
    }
    prevEmptyFilterRef.current = isEmptyFilter;
  }, [isEmptyFilter, announce]);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      loadLocalFiles(e.dataTransfer.files);
    }
  };

  return (
    <aside
      aria-label="Model Explorer"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      className={`wl-explorer w-full max-w-[292px] shrink-0 bg-[#0E131D] border-r border-border-subtle flex flex-col min-h-0 select-none ${
        isDragging ? 'ring-1 ring-inset ring-[#06B6D4]' : ''
      }`}
    >
      {/* Model Selector & File Loader */}
      <h2 className="sr-only">Model Explorer</h2>
      <div className="p-3.5 border-b border-border-subtle space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-medium text-[#94A3B8]">
            <label htmlFor="demo-model-select" className="text-xs font-medium text-[#94A3B8]">
              Active Checkpoint
            </label>
          </h3>
          <span className="text-xs text-text-muted">{model?.tensors.length.toLocaleString()} tensors</span>
        </div>

        <select
          id="demo-model-select"
          value={activeDemoId}
          onChange={(e) => {
            const val = e.target.value;
            if (val !== 'custom') switchDemo(val as DemoModelId);
          }}
          className="w-full bg-[#07090E] border border-control-border hover:border-control-border-hover rounded px-2.5 py-1.5 text-xs font-mono text-[#E2E8F0] focus:border-[#06B6D4]"
        >
          {(
            [
              ['Compact Offline', COMPACT_FIXTURES],
              ['Large Virtual & MoE (Offline)', LARGE_OFFLINE_FIXTURES],
              ...(hfEnabled ? ([['Live Hugging Face', LIVE_HF_FIXTURES]] as const) : []),
            ] as const
          ).map(([label, list]) => (
            <optgroup key={label} label={label}>
              {list.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.label}
                </option>
              ))}
            </optgroup>
          ))}
          {activeDemoId === 'custom' && model && (
            <option value="custom">{model.fileName}</option>
          )}
        </select>

        <details className="wl-stream"><summary>Stream from Hugging Face</summary>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (hfEnabled && hfRepoInput.trim()) {
              void loadHuggingFaceRepo(hfRepoInput.trim());
            }
          }}
          className="flex items-center gap-1.5"
        >
          <div className="relative flex-1 min-w-0">
            <Globe
              className={`w-3 h-3 absolute left-2 top-1/2 -translate-y-1/2 pointer-events-none ${hfEnabled ? 'text-[#34D399]' : 'text-text-muted'}`}
              aria-hidden="true"
            />
            <input
              type="text"
              value={hfRepoInput}
              onChange={(e) => setHfRepoInput(e.target.value)}
              disabled={!hfEnabled}
              placeholder={hfEnabled ? 'HF repo: owner/model' : 'Set WEIGHTLAB_ENABLE_HF=1'}
              aria-label="Stream Hugging Face SafeTensors repository (explicit server opt-in)"
              title="Remote reads require WEIGHTLAB_ENABLE_HF=1 on the local server. The native Studio remains offline."
              className="w-full bg-[#07090E] border border-control-border hover:border-control-border-hover rounded pl-6 pr-2 py-1 text-[11px] font-mono text-[#E2E8F0] placeholder:text-text-muted focus:border-[#06B6D4] disabled:opacity-50"
            />
          </div>
          <ActionButton
            type="submit"
            disabled={!hfEnabled || !hfRepoInput.trim()}
            className="text-[11px] font-mono text-[#34D399] hover:text-[#34D399] shrink-0"
          >
            Stream
          </ActionButton>
        </form>
        {!hfEnabled && (
          <p data-testid="hf-disabled-hint" className="mt-1.5 text-[11px] text-[#94A3B8]">
            Opt-in required: set <code className="font-mono text-[#E2E8F0]">WEIGHTLAB_ENABLE_HF=1</code> on server.
          </p>
        )}</details>

        {model && (() => {
          const formatTerm = resolveGlossaryTerm(model.formatVersion);
          const activeDtypeTerm =
            resolveGlossaryTerm(dtypeFilter !== 'ALL' ? dtypeFilter : undefined) ??
            resolveGlossaryTerm(selectedTensorName ? getResolvedDtype(selectedTensorName) : undefined) ??
            dtypes.map((d) => resolveGlossaryTerm(d)).find((e) => e !== null) ??
            null;
          return (
            <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[11px] font-mono tabular-nums text-[#94A3B8]">
              <span className={`inline-flex items-center gap-1 ${model.formatVersion === 'SafeTensors · Live HF' ? 'text-[#34D399]' : 'text-[#E2E8F0]'}`}>
                <span>{model.formatVersion}</span>
                {formatTerm && <TermPopover term={formatTerm.id} />}
              </span>
              <span aria-hidden="true">·</span>
              <span>{formatParams(model.totalParams)} params</span>
              <span aria-hidden="true">·</span>
              <span>{formatBytes(model.byteSize)}{syntheticFixture?" virtual":""}</span>
              {activeDtypeTerm && activeDtypeTerm.id !== formatTerm?.id && (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="inline-flex items-center gap-1 text-[#CBD5E1]">
                    <span>{activeDtypeTerm.shortLabel}</span>
                    <TermPopover term={activeDtypeTerm.id} />
                  </span>
                </>
              )}
              {syntheticFixture&&<span className="basis-full text-[#FBBF24] font-semibold" data-testid="synthetic-source-badge">Synthetic offline fixture · no downloaded weights</span>}
              {model.isDiskBacked && (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="inline-flex items-center gap-1 text-[#22D3EE]">
                    <span>{model.formatVersion === 'SafeTensors · Live HF' ? 'HTTP Range' : syntheticFixture ? 'Virtual Stream' : 'Disk Stream'}</span>
                    {syntheticFixture && model.formatVersion !== 'SafeTensors · Live HF' && (
                      <TermPopover term="Virtual Stream" />
                    )}
                  </span>
                </>
              )}
              {hydratingTensorName && (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="text-[#F59E0B]">Reading slice…</span>
                </>
              )}
              {model.isReadOnly && (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="text-[#F59E0B]">Read-Only Snapshot</span>
                </>
              )}
            </div>
          );
        })()}
      </div>

      {/* Read-only stored segment map */}
      {model && byteMapScope && model.byteMapSegments.length > 0 && (
        <div className="border-b border-border-subtle">
          <h3 className="m-0">
            <button
              type="button"
              onClick={() => setShowByteMap((v) => !v)}
              aria-expanded={showByteMap}
              className="w-full px-3.5 py-2 flex items-center justify-between text-xs font-medium text-[#CBD5E1] hover:bg-[#141B29] cursor-pointer"
            >
              <span>{byteMapScope.heading}</span>
              {showByteMap ? <ChevronDown className="w-3.5 h-3.5 text-text-muted" /> : <ChevronRight className="w-3.5 h-3.5 text-text-muted" />}
            </button>
          </h3>
          {showByteMap && activeSeg && (
            <div className="px-3.5 pb-3 space-y-2">
              <div className="text-[10px] text-[#94A3B8]" data-testid="byte-map-scope">Schematic widths, not to scale. {byteMapScope.detail}</div>
              {/* Non-interactive visual schematic bar (out of Tab order; pointer click jumps slider) */}
              <div
                aria-hidden="true"
                data-testid="byte-map-schematic-bar"
                className="h-5 w-full bg-[#07090E] border border-border-subtle rounded-sm flex overflow-hidden cursor-pointer"
              >
                {byteMapSegments.map((seg, idx) => {
                  const pct = Math.max(0.6, (seg.byteLength / Math.max(1, model.byteSize)) * 100);
                  const isSel = seg.tensorName === selectedTensorName;
                  const isMod = seg.tensorName ? modifiedTensorNames.has(seg.tensorName) : false;
                  const isActive = idx === safeSegIndex;
                  return (
                    <div
                      key={seg.id}
                      onClick={() => setActiveSegIndex(idx)}
                      style={{
                        width: `${pct}%`,
                        backgroundColor: segmentColor(seg, isSel, isMod),
                      }}
                      className={`h-full border-r border-[#07090E]/50 transition-all ${
                        isActive ? 'ring-1 ring-inset ring-[#F8FAFC] brightness-125' : 'hover:brightness-125'
                      }`}
                    />
                  );
                })}
              </div>

              {/* Accessible slider scrubber + Previous/Next steppers (<= 4 Tab stops total) */}
              <div className="flex items-center gap-1.5">
                <IconButton
                  aria-label="Previous segment"
                  title="Previous segment"
                  disabled={safeSegIndex <= 0}
                  onClick={() => setActiveSegIndex((i) => Math.max(0, i - 1))}
                  className="bg-[#141B29] border border-[#1E293B] text-[#CBD5E1]"
                >
                  <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
                </IconButton>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, byteMapSegments.length - 1)}
                  step={1}
                  value={safeSegIndex}
                  onChange={(e) => setActiveSegIndex(Number(e.target.value))}
                  aria-label={byteMapScope.heading}
                  aria-valuetext={byteMapSegmentLabel(byteMapScope, activeSeg)}
                  data-testid="byte-map-scrubber"
                  className="flex-1 min-w-0 min-h-6 accent-[#06B6D4]"
                />
                <IconButton
                  aria-label="Next segment"
                  title="Next segment"
                  disabled={safeSegIndex >= byteMapSegments.length - 1}
                  onClick={() => setActiveSegIndex((i) => Math.min(byteMapSegments.length - 1, i + 1))}
                  className="bg-[#141B29] border border-[#1E293B] text-[#CBD5E1]"
                >
                  <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
                </IconButton>
              </div>

              <div
                aria-live="polite"
                className="min-h-4 text-[11px] font-mono tabular-nums text-[#94A3B8] break-words"
                data-testid="byte-map-coordinate-detail"
              >
                {byteMapSegmentLabel(byteMapScope, activeSeg)}
              </div>

              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-mono tabular-nums text-text-muted truncate" title={byteMapOverviewLabel(byteMapScope, byteMapSegments.length, model.byteSize)}>
                  {safeSegIndex + 1} / {byteMapSegments.length} · {byteMapOverviewLabel(byteMapScope, byteMapSegments.length, model.byteSize)}
                </span>
                <ActionButton
                  variant={activeSeg.tensorName ? 'primary' : 'default'}
                  disabled={!activeSeg.tensorName}
                  onClick={() => {
                    if (activeSeg.tensorName) selectTensor(activeSeg.tensorName);
                  }}
                  aria-label={activeSeg.tensorName ? `Select tensor ${activeSeg.tensorName}` : 'No tensor mapped to this segment'}
                  data-testid="byte-map-select-tensor"
                  className="text-[10px] font-mono px-2 shrink-0"
                >
                  Select Tensor
                </ActionButton>
              </div>
            </div>
          )}
        </div>
      )}

      {model&&<PhysicalLayerGrid modelId={model.id} tensors={model.tensors} selectedTensorName={selectedTensorName} selectTensor={selectTensor} modifiedTensorNames={modifiedTensorNames}/>}

      {/* Tensor Search & Filter Controls */}
      <div className="p-3 border-b border-border-subtle space-y-2">
        <div className="wl-subhead">Tensors <span>{filteredTensors.length.toLocaleString()}</span></div>
        <div className="relative">
          <Search className="w-3.5 h-3.5 text-text-muted absolute left-2.5 top-1/2 -translate-y-1/2" aria-hidden="true" />
          <input
            ref={searchInputRef}
            type="text"
            data-testid="tensor-search-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter tensors by name or role..."
            aria-label="Filter tensors"
            title={`Filter tensors (${formatShortcutLabel('focus-tensor-search')})`}
            className="w-full bg-[#07090E] border border-control-border hover:border-control-border-hover rounded pl-8 pr-2.5 py-1.5 text-xs text-[#E2E8F0] placeholder:text-text-muted focus:border-[#06B6D4]"
          />
        </div>
        <div className="flex items-center gap-2">
          <select
            aria-label="Filter by data type"
            value={dtypeFilter}
            onChange={(e) => setDtypeFilter(e.target.value)}
            className="flex-1 bg-[#07090E] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-[11px] font-mono text-[#CBD5E1] focus:border-[#06B6D4]"
          >
            <option value="ALL">All Types ({model?.tensors.length ?? 0})</option>
            {dtypes.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
          <ToggleChip
            pressed={modifiedOnly}
            onClick={() => setModifiedOnly((v) => !v)}
            className={`px-2 py-1 rounded border text-[11px] font-sans font-medium cursor-pointer transition-colors ${
              modifiedOnly
                ? 'bg-[#F59E0B]/15 border-[#F59E0B] text-[#F59E0B]'
                : 'bg-[#07090E] border-control-border hover:border-control-border-hover text-[#94A3B8] hover:text-[#E2E8F0]'
            }`}
          >
            Edited ({modifiedTensorNames.size})
          </ToggleChip>
        </div>
        <ToggleGroup
          ariaLabel="Filter tensors by layer role"
          className="grid grid-cols-4 gap-1 text-[10px] font-mono"
        >
          {(
            [
              { id: 'all', label: 'All' },
              { id: 'attn', label: 'Attn' },
              { id: 'ffn', label: 'FFN/MoE' },
              { id: 'norm', label: 'Norm/IO' },
            ] as const
          ).map((cat) => (
            <ToggleChip
              key={cat.id}
              pressed={roleCategory === cat.id}
              data-testid={`explorer-role-${cat.id}`}
              onClick={() => setRoleCategory(cat.id)}
              className={`px-1 py-1 rounded border cursor-pointer transition-colors ${
                roleCategory === cat.id
                  ? 'bg-[#06B6D4]/15 border-[#06B6D4]/55 text-[#22D3EE]'
                  : 'bg-[#07090E] border-control-border hover:border-control-border-hover text-[#94A3B8] hover:text-[#E2E8F0]'
              }`}
            >
              {cat.label}
            </ToggleChip>
          ))}
        </ToggleGroup>
      </div>

      {/* Tensor List */}
      <AccessibleListbox
        items={filteredTensors}
        getItemId={(t) => t.name}
        selectedId={selectedTensorName}
        onSelect={(t) => { selectTensor(t.name); onPick(); }}
        ariaLabel="Model tensors"
        className="flex-1 overflow-y-auto divide-y divide-[#1E293B]/60"
        emptyState={
          <InlineAlert
            severity="info"
            announceMode="none"
            className="m-3 p-4 text-center space-y-2 border-border-subtle bg-[#0B0F17]"
          >
            <FolderOpen className="w-5 h-5 text-text-muted mx-auto" aria-hidden="true" />
            <p className="text-xs text-[#94A3B8]">No tensors match the active filter.</p>
          </InlineAlert>
        }
        getOptionProps={(t) => ({
          'data-testid': 'tensor-row',
          'data-tensor-name': t.name,
        })}
        getOptionClassName={(_t, { selected }) =>
          `w-full text-left px-3.5 py-2 transition-colors cursor-pointer ${
            selected ? 'bg-[#141B29]' : 'hover:bg-[#141B29]/60'
          }`
        }
        renderOption={(t, { selected: isSel }) => {
          const isMod = modifiedTensorNames.has(t.name);
          const effDtype = getResolvedDtype(t.name);
          const isPromoted = promotedDtypes.has(t.name);
          return (
            <>
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`text-xs font-mono truncate ${
                    isSel ? 'text-[#06B6D4] font-semibold' : 'text-[#E2E8F0]'
                  }`}
                >
                  {t.name}
                </span>
                {isMod && (
                  <span className="text-[10px] font-mono text-[#F59E0B] shrink-0">
                    {isPromoted ? 'Promoted' : 'Modified'}
                  </span>
                )}
              </div>
              <div className="mt-0.5 flex items-center gap-1.5 text-[11px] font-mono tabular-nums text-text-muted">
                <span className={isPromoted ? 'text-[#10B981]' : 'text-[#94A3B8]'}>{effDtype}</span>
                <span aria-hidden="true">·</span>
                <span>[{t.logicalShape.join('×')}]</span>
                <span aria-hidden="true">·</span>
                <span>{formatParams(t.elementCount)}</span>
              </div>
            </>
          );
        }}
      />
    </aside>
  );
}
