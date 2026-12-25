import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, FolderOpen, Globe, Search, Upload } from 'lucide-react';
import { formatBytes, formatParams } from '../core/colormaps';
import { DEMO_FIXTURES, DemoModelId } from '../core/demoModels';
import { ByteMapSegment } from '../core/types';
import { PhysicalLayerGrid } from './PhysicalLayerGrid';
import {byteMapPresentation,byteMapSegmentLabel,byteMapOverviewLabel} from './byteMapPresentation';
import { storedAtlasIdentities } from '../core/storageTopology';
import { WeightLabStore } from '../state/useWeightLabStore';
import { InlineAlert } from './InlineAlert';
import { useAnnounce } from './LiveAnnouncer';

interface LeftExplorerProps {
  store: WeightLabStore;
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

export function LeftExplorer({ store }: LeftExplorerProps) {
  const {
    model,
    activeDemoId,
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
  const [showByteMap, setShowByteMap] = useState(true);
  const [hoveredSeg, setHoveredSeg] = useState<ByteMapSegment | null>(null);
  const byteMapScope=model?byteMapPresentation(model.format,model.formatVersion,model.sourceFiles?.length??0,syntheticFixture):null;
  const currentHoveredSeg=hoveredSeg&&model?.byteMapSegments.includes(hoveredSeg)?hoveredSeg:null;
  const announce = useAnnounce();
  const prevEmptyFilterRef = useRef(false);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // UB-032: Reset dtype filter whenever the active checkpoint changes
  useEffect(() => {
    setDtypeFilter('ALL');
  }, [model?.id]);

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
      className={`w-[292px] shrink-0 bg-[#0E131D] border-r border-border-subtle flex flex-col min-h-0 select-none ${
        isDragging ? 'ring-1 ring-inset ring-[#06B6D4]' : ''
      }`}
    >
      {/* Model Selector & File Loader */}
      <div className="p-3.5 border-b border-border-subtle space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <label htmlFor="demo-model-select" className="text-xs font-medium text-[#94A3B8]">
            Active Checkpoint
          </label>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            title="Open single .gguf/.safetensors/.onnx/.npy/.wmap or select multiple SafeTensors shards + .index.json"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-[#06B6D4] hover:text-[#22D3EE] cursor-pointer whitespace-nowrap"
          >
            <Upload className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Open File(s)</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".gguf,.safetensors,.json,.onnx,.npy,.wmap,.moex"
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                loadLocalFiles(e.target.files);
              }
              e.currentTarget.value = '';
            }}
          />
        </div>

        <select
          id="demo-model-select"
          value={activeDemoId}
          onChange={(e) => {
            const val = e.target.value;
            if (val !== 'custom') switchDemo(val as DemoModelId);
          }}
          className="w-full bg-[#07090E] border border-border-subtle rounded px-2.5 py-1.5 text-xs font-mono text-[#E2E8F0] focus:border-[#06B6D4] focus:outline-none"
        >
          {DEMO_FIXTURES.map((f) => (
            <option key={f.id} value={f.id}>
              {f.label}
            </option>
          ))}
          {activeDemoId === 'custom' && model && (
            <option value="custom">{model.fileName}</option>
          )}
        </select>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (hfRepoInput.trim()) {
              void loadHuggingFaceRepo(hfRepoInput.trim());
            }
          }}
          className="flex items-center gap-1.5"
        >
          <div className="relative flex-1 min-w-0">
            <Globe
              className="w-3 h-3 text-[#34D399] absolute left-2 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="text"
              value={hfRepoInput}
              onChange={(e) => setHfRepoInput(e.target.value)}
              placeholder="HF repo: owner/model"
              aria-label="Stream Hugging Face SafeTensors repository (explicit server opt-in)"
              title="Remote reads require WEIGHTLAB_ENABLE_HF=1 on the local server. The native Studio remains offline."
              className="w-full bg-[#07090E] border border-border-subtle rounded pl-6 pr-2 py-1 text-[11px] font-mono text-[#E2E8F0] placeholder:text-text-muted focus:border-[#06B6D4] focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={!hfRepoInput.trim()}
            className="px-2 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-border-subtle text-[11px] font-mono text-[#34D399] disabled:opacity-40 cursor-pointer shrink-0"
          >
            Stream
          </button>
        </form>

        {model && (
          <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[11px] font-mono tabular-nums text-[#94A3B8]">
            <span className={model.formatVersion === 'SafeTensors · Live HF' ? 'text-[#34D399]' : 'text-[#E2E8F0]'}>
              {model.formatVersion}
            </span>
            <span aria-hidden="true">·</span>
            <span>{formatParams(model.totalParams)} params</span>
            <span aria-hidden="true">·</span>
            <span>{formatBytes(model.byteSize)}{syntheticFixture?" virtual":""}</span>
            {syntheticFixture&&<span className="basis-full text-[#FBBF24] font-semibold" data-testid="synthetic-source-badge">Synthetic offline fixture · no downloaded weights</span>}
            {model.isDiskBacked && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-[#22D3EE]">
                  {model.formatVersion === 'SafeTensors · Live HF' ? 'HTTP Range' : syntheticFixture ? 'Virtual Stream' : 'Disk Stream'}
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
        )}
      </div>

      {/* Read-only stored segment map */}
      {model && byteMapScope && model.byteMapSegments.length > 0 && (
        <div className="border-b border-border-subtle">
          <button
            type="button"
            onClick={() => setShowByteMap((v) => !v)}
            aria-expanded={showByteMap}
            className="w-full px-3.5 py-2 flex items-center justify-between text-xs font-medium text-[#CBD5E1] hover:bg-[#141B29] cursor-pointer"
          >
            <span>{byteMapScope.heading}</span>
            {showByteMap ? <ChevronDown className="w-3.5 h-3.5 text-text-muted" /> : <ChevronRight className="w-3.5 h-3.5 text-text-muted" />}
          </button>
          {showByteMap && (
            <div className="px-3.5 pb-3 space-y-1.5">
              <div className="text-[10px] text-[#94A3B8]" data-testid="byte-map-scope">Schematic widths, not to scale. {byteMapScope.detail}</div>
              <div
                className="h-5 w-full bg-[#07090E] border border-border-subtle rounded-sm flex overflow-hidden"
                role="group"
                aria-label={`${byteMapScope.heading}; schematic widths, not to scale`}
              >
                {model.byteMapSegments.map((seg) => {
                  const pct = Math.max(0.6, (seg.byteLength / Math.max(1, model.byteSize)) * 100);
                  const isSel = seg.tensorName === selectedTensorName;
                  const isMod = seg.tensorName ? modifiedTensorNames.has(seg.tensorName) : false;
                  const segmentDetail=byteMapSegmentLabel(byteMapScope,seg);
                  return (
                    <button
                      key={seg.id}
                      type="button"
                      title={segmentDetail}
                      aria-label={seg.tensorName?`Select tensor ${seg.tensorName}. ${segmentDetail}`:`${segmentDetail}. No tensor selection.`}
                      onMouseEnter={() => setHoveredSeg(seg)}
                      onMouseLeave={() => setHoveredSeg(null)}
                      onClick={() => {
                        if (seg.tensorName) selectTensor(seg.tensorName);
                      }}
                      style={{
                        width: `${pct}%`,
                        backgroundColor: segmentColor(seg, isSel, isMod),
                      }}
                      className="h-full border-r border-[#07090E]/50 hover:brightness-125 transition-all cursor-pointer"
                    />
                  );
                })}
              </div>
              <div className="min-h-4 text-[11px] font-mono tabular-nums text-[#94A3B8] break-words" data-testid="byte-map-coordinate-detail">
                {currentHoveredSeg
                  ? byteMapSegmentLabel(byteMapScope,currentHoveredSeg)
                  : byteMapOverviewLabel(byteMapScope,model.byteMapSegments.length,model.byteSize)}
              </div>
            </div>
          )}
        </div>
      )}

      {model&&<PhysicalLayerGrid modelId={model.id} tensors={model.tensors} selectedTensorName={selectedTensorName} selectTensor={selectTensor} modifiedTensorNames={modifiedTensorNames}/>}

      {/* Tensor Search & Filter Controls */}
      <div className="p-3 border-b border-border-subtle space-y-2">
        <div className="relative">
          <Search className="w-3.5 h-3.5 text-text-muted absolute left-2.5 top-1/2 -translate-y-1/2" aria-hidden="true" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter tensors by name or role..."
            aria-label="Filter tensors"
            className="w-full bg-[#07090E] border border-border-subtle rounded pl-8 pr-2.5 py-1.5 text-xs text-[#E2E8F0] placeholder:text-text-muted focus:border-[#06B6D4] focus:outline-none"
          />
        </div>
        <div className="flex items-center gap-2">
          <select
            aria-label="Filter by data type"
            value={dtypeFilter}
            onChange={(e) => setDtypeFilter(e.target.value)}
            className="flex-1 bg-[#07090E] border border-border-subtle rounded px-2 py-1 text-[11px] font-mono text-[#CBD5E1] focus:border-[#06B6D4] focus:outline-none"
          >
            <option value="ALL">All Types ({model?.tensors.length ?? 0})</option>
            {dtypes.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => setModifiedOnly((v) => !v)}
            className={`px-2 py-1 text-[11px] font-medium rounded border transition-colors whitespace-nowrap cursor-pointer ${
              modifiedOnly
                ? 'bg-[#F59E0B]/15 border-[#F59E0B] text-[#F59E0B]'
                : 'bg-[#07090E] border-border-subtle text-[#94A3B8] hover:text-[#E2E8F0]'
            }`}
          >
            Edited ({modifiedTensorNames.size})
          </button>
        </div>
        <div className="grid grid-cols-4 gap-1 text-[10px] font-mono" role="group" aria-label="Filter tensors by layer role">
          {(
            [
              { id: 'all', label: 'All' },
              { id: 'attn', label: 'Attn' },
              { id: 'ffn', label: 'FFN/MoE' },
              { id: 'norm', label: 'Norm/IO' },
            ] as const
          ).map((cat) => (
            <button
              key={cat.id}
              type="button"
              data-testid={`explorer-role-${cat.id}`}
              onClick={() => setRoleCategory(cat.id)}
              className={`py-1 rounded border transition-colors cursor-pointer ${
                roleCategory === cat.id
                  ? 'bg-[#06B6D4]/15 border-[#06B6D4]/55 text-[#22D3EE]'
                  : 'bg-[#07090E] border-border-subtle text-[#94A3B8] hover:text-[#E2E8F0]'
              }`}
            >
              {cat.label}
            </button>
          ))}
        </div>
      </div>

      {/* Tensor List */}
      <div className="flex-1 overflow-y-auto divide-y divide-[#1E293B]/60" role="listbox" aria-label="Model tensors">
        {filteredTensors.length === 0 ? (
          <InlineAlert
            severity="info"
            announceMode="none"
            className="m-3 p-4 text-center space-y-2 border-border-subtle bg-[#0B0F17]"
          >
            <FolderOpen className="w-5 h-5 text-text-muted mx-auto" aria-hidden="true" />
            <p className="text-xs text-[#94A3B8]">No tensors match the active filter.</p>
          </InlineAlert>
        ) : (
          filteredTensors.map((t) => {
            const isSel = t.name === selectedTensorName;
            const isMod = modifiedTensorNames.has(t.name);
            const effDtype = getResolvedDtype(t.name);
            const isPromoted = promotedDtypes.has(t.name);
            return (
              <button
                key={t.name}
                type="button"
                role="option"
                data-testid="tensor-row"
                data-tensor-name={t.name}
                aria-selected={isSel}
                onClick={() => selectTensor(t.name)}
                className={`w-full text-left px-3.5 py-2 transition-colors cursor-pointer ${
                  isSel ? 'bg-[#141B29]' : 'hover:bg-[#141B29]/60'
                }`}
              >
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
              </button>
            );
          })
        )}
      </div>
    </aside>
  );
}
