import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, FolderOpen, Globe, Search, Upload } from 'lucide-react';
import { formatBytes, formatParams } from '../core/colormaps';
import { DEMO_FIXTURES, DemoModelId } from '../core/demoModels';
import { ByteMapSegment, TensorRecord } from '../core/types';
import { WeightLabStore } from '../state/useWeightLabStore';

interface LeftExplorerProps {
  store: WeightLabStore;
}

const ROLE_ORDER = [
  'attn_norm',
  'attn_q_norm',
  'attn_k_norm',
  'attn_q',
  'attn_k',
  'attn_v',
  'attn_output',
  'ffn_norm',
  'ffn_router',
  'ffn_gate',
  'ffn_up',
  'ffn_down',
];

function shortRoleHeader(role: string, compact = false): string {
  if (compact) {
    if (role === 'attn_norm') return 'an';
    if (role === 'attn_q_norm') return 'qn';
    if (role === 'attn_k_norm') return 'kn';
    if (role === 'attn_q') return 'q';
    if (role === 'attn_k') return 'k';
    if (role === 'attn_v') return 'v';
    if (role === 'attn_output') return 'o';
    if (role === 'ffn_norm') return 'fn';
    if (role === 'ffn_router') return 'rt';
    if (role === 'ffn_gate') return 'fg';
    if (role === 'ffn_up') return 'fu';
    if (role === 'ffn_down') return 'fd';
    return role.slice(0, 2);
  }
  if (role === 'attn_q_norm') return 'q_nm';
  if (role === 'attn_k_norm') return 'k_nm';
  if (role === 'ffn_router') return 'rtr';
  return role.replace('attn_', 'a_').replace('ffn_', 'f_').slice(0, 4);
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
  const [showLayerGrid, setShowLayerGrid] = useState(true);
  const [hoveredSeg, setHoveredSeg] = useState<ByteMapSegment | null>(null);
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

  const filteredTensors = useMemo(() => {
    if (!model) return [];
    const q = query.trim().toLowerCase();
    return model.tensors.filter((t) => {
      if (modifiedOnly && !modifiedTensorNames.has(t.name)) return false;
      if (dtypeFilter !== 'ALL' && getResolvedDtype(t.name) !== dtypeFilter) return false;
      if (roleCategory === 'attn' && !/attn|q_proj|k_proj|v_proj|o_proj/i.test(t.role + t.name)) return false;
      if (
        roleCategory === 'ffn' &&
        !/ffn|mlp|moe|expert|router|gate_proj|up_proj|down_proj/i.test(t.role + t.name)
      ) {
        return false;
      }
      if (roleCategory === 'norm' && !/norm|layernorm|embedding|output/i.test(t.role + t.name)) return false;
      if (q && !t.name.toLowerCase().includes(q) && !t.role.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [model, query, dtypeFilter, roleCategory, modifiedOnly, modifiedTensorNames, getResolvedDtype]);

  // Build blk.N x role matrix for LayerGrid
  const layerGrid = useMemo(() => {
    if (!model) return { layers: [] as number[], roles: [] as string[], map: new Map<string, TensorRecord>() };
    const layerSet = new Set<number>();
    const roleSet = new Set<string>();
    const map = new Map<string, TensorRecord>();
    for (const t of model.tensors) {
      if (t.layerIndex !== null && t.layerIndex >= 0 && t.layerIndex < 9000) {
        layerSet.add(t.layerIndex);
        roleSet.add(t.role);
        map.set(`${t.layerIndex}:${t.role}`, t);
      }
    }
    const layers = Array.from(layerSet).sort((a, b) => a - b);
    const roles = Array.from(roleSet).sort((a, b) => {
      const ia = ROLE_ORDER.indexOf(a);
      const ib = ROLE_ORDER.indexOf(b);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a.localeCompare(b);
    });
    return { layers, roles, map };
  }, [model]);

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
      className={`w-[292px] shrink-0 bg-[#0E131D] border-r border-[#1E293B] flex flex-col min-h-0 select-none ${
        isDragging ? 'ring-1 ring-inset ring-[#06B6D4]' : ''
      }`}
    >
      {/* Model Selector & File Loader */}
      <div className="p-3.5 border-b border-[#1E293B] space-y-2.5">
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
          className="w-full bg-[#07090E] border border-[#1E293B] rounded px-2.5 py-1.5 text-xs font-mono text-[#E2E8F0] focus:border-[#06B6D4] focus:outline-none"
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
              className="w-full bg-[#07090E] border border-[#1E293B] rounded pl-6 pr-2 py-1 text-[11px] font-mono text-[#E2E8F0] placeholder:text-[#475569] focus:border-[#06B6D4] focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={!hfRepoInput.trim()}
            className="px-2 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[11px] font-mono text-[#34D399] disabled:opacity-40 cursor-pointer shrink-0"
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

      {/* Whole-File ByteMap */}
      {model && model.byteMapSegments.length > 0 && (
        <div className="border-b border-[#1E293B]">
          <button
            type="button"
            onClick={() => setShowByteMap((v) => !v)}
            className="w-full px-3.5 py-2 flex items-center justify-between text-xs font-medium text-[#CBD5E1] hover:bg-[#141B29] cursor-pointer"
          >
            <span>Whole-File ByteMap</span>
            {showByteMap ? <ChevronDown className="w-3.5 h-3.5 text-[#64748B]" /> : <ChevronRight className="w-3.5 h-3.5 text-[#64748B]" />}
          </button>
          {showByteMap && (
            <div className="px-3.5 pb-3 space-y-1.5">
              <div
                className="h-5 w-full bg-[#07090E] border border-[#1E293B] rounded-sm flex overflow-hidden"
                role="group"
                aria-label="Binary file byte layout"
              >
                {model.byteMapSegments.map((seg) => {
                  const pct = Math.max(0.6, (seg.byteLength / Math.max(1, model.byteSize)) * 100);
                  const isSel = seg.tensorName === selectedTensorName;
                  const isMod = seg.tensorName ? modifiedTensorNames.has(seg.tensorName) : false;
                  return (
                    <button
                      key={seg.id}
                      type="button"
                      title={`${seg.label} (${formatBytes(seg.byteLength)} @ 0x${seg.byteOffset.toString(16)})`}
                      aria-label={`Jump to ${seg.label}`}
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
              <div className="h-4 text-[11px] font-mono tabular-nums text-[#94A3B8] truncate">
                {hoveredSeg
                  ? `${hoveredSeg.label} · 0x${hoveredSeg.byteOffset.toString(16).toUpperCase()} (${formatBytes(hoveredSeg.byteLength)})`
                  : `0x0000 → 0x${model.byteSize.toString(16).toUpperCase()} (${model.byteMapSegments.length} segments)`}
              </div>
            </div>
          )}
        </div>
      )}

      {/* blk.N x Role LayerGrid */}
      {layerGrid.layers.length > 0 && (
        <div className="border-b border-[#1E293B]">
          <button
            type="button"
            onClick={() => setShowLayerGrid((v) => !v)}
            className="w-full px-3.5 py-2 flex items-center justify-between text-xs font-medium text-[#CBD5E1] hover:bg-[#141B29] cursor-pointer"
          >
            <span>LayerGrid (blk.N × role)</span>
            {showLayerGrid ? <ChevronDown className="w-3.5 h-3.5 text-[#64748B]" /> : <ChevronRight className="w-3.5 h-3.5 text-[#64748B]" />}
          </button>
          {showLayerGrid && (
            <div className="px-3.5 pb-3 max-h-[192px] overflow-y-auto overflow-x-auto">
              <div className="inline-block min-w-full">
                <div
                  className="grid gap-[2px]"
                  style={{
                    gridTemplateColumns: `${layerGrid.roles.length > 9 ? 26 : 36}px repeat(${layerGrid.roles.length}, minmax(${layerGrid.roles.length > 9 ? 14 : 20}px, 1fr))`,
                  }}
                >
                  <div className="text-[10px] font-mono text-[#64748B]">blk</div>
                  {layerGrid.roles.map((r) => (
                    <div key={r} title={r} className="text-[9px] font-mono text-[#64748B] text-center truncate">
                      {shortRoleHeader(r, layerGrid.roles.length > 9)}
                    </div>
                  ))}
                  {layerGrid.layers.map((layerIdx) => (
                    <React.Fragment key={layerIdx}>
                      <div className="text-[10px] font-mono tabular-nums text-[#94A3B8] flex items-center">
                        L{layerIdx}
                      </div>
                      {layerGrid.roles.map((role) => {
                        const t = layerGrid.map.get(`${layerIdx}:${role}`);
                        if (!t) {
                          return <div key={role} className="h-4 bg-[#07090E] rounded-[2px]" />;
                        }
                        const isSel = t.name === selectedTensorName;
                        const isMod = modifiedTensorNames.has(t.name);
                        const dt = getResolvedDtype(t.name);
                        return (
                          <button
                            key={role}
                            type="button"
                            onClick={() => selectTensor(t.name)}
                            title={`${t.name} · ${dt} · [${t.logicalShape.join('×')}]`}
                            aria-label={`Select ${t.name}`}
                            className={`h-4 rounded-[2px] transition-transform cursor-pointer ${
                              isSel
                                ? 'bg-[#06B6D4] ring-1 ring-[#F8FAFC]'
                                : isMod
                                  ? 'bg-[#F59E0B]'
                                  : dt.includes('NVFP4') || dt.includes('MXFP4')
                                    ? 'bg-[#059669]/85 hover:bg-[#10B981]'
                                    : dt.includes('Q4_K')
                                      ? 'bg-[#0E7490]/80 hover:bg-[#06B6D4]/70'
                                      : dt.includes('Q4')
                                        ? 'bg-[#1D4ED8]/80 hover:bg-[#3B82F6]/80'
                                        : dt.includes('Q8')
                                          ? 'bg-[#0F766E]/80 hover:bg-[#14B8A6]/80'
                                          : 'bg-[#334155] hover:bg-[#475569]'
                            }`}
                          />
                        );
                      })}
                    </React.Fragment>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Tensor Search & Filter Controls */}
      <div className="p-3 border-b border-[#1E293B] space-y-2">
        <div className="relative">
          <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-2.5 top-1/2 -translate-y-1/2" aria-hidden="true" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter tensors by name or role..."
            aria-label="Filter tensors"
            className="w-full bg-[#07090E] border border-[#1E293B] rounded pl-8 pr-2.5 py-1.5 text-xs text-[#E2E8F0] placeholder:text-[#64748B] focus:border-[#06B6D4] focus:outline-none"
          />
        </div>
        <div className="flex items-center gap-2">
          <select
            aria-label="Filter by data type"
            value={dtypeFilter}
            onChange={(e) => setDtypeFilter(e.target.value)}
            className="flex-1 bg-[#07090E] border border-[#1E293B] rounded px-2 py-1 text-[11px] font-mono text-[#CBD5E1] focus:border-[#06B6D4] focus:outline-none"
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
                : 'bg-[#07090E] border-[#1E293B] text-[#94A3B8] hover:text-[#E2E8F0]'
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
                  : 'bg-[#07090E] border-[#1E293B] text-[#94A3B8] hover:text-[#E2E8F0]'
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
          <div className="p-6 text-center space-y-2">
            <FolderOpen className="w-5 h-5 text-[#475569] mx-auto" aria-hidden="true" />
            <p className="text-xs text-[#94A3B8]">No tensors match the active filter.</p>
          </div>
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
                <div className="mt-0.5 flex items-center gap-1.5 text-[11px] font-mono tabular-nums text-[#64748B]">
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
