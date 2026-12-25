import React, { useEffect, useMemo, useState } from 'react';
import { RotateCcw, Scissors } from 'lucide-react';
import { formatNumber } from '../core/colormaps';
import { getMatrixDims, TensorRecord, UnifiedModel } from '../core/types';
import { ToggleChip, ToggleGroup } from './ui/ToggleChip';

interface AblationWorkspaceProps {
  model: UnifiedModel;
  modifiedTensorNames: Set<string>;
  getResolvedFloats: (name: string) => Float32Array;
  onRunAblation: (
    tensorName: string,
    headCount: number,
    headIndices: number[],
    retentionFactor: number,
    axis: 'rows' | 'cols',
  ) => void;
  onRevertTensor: (tensorName: string) => void;
}

export const AblationWorkspace: React.FC<AblationWorkspaceProps> = ({
  model,
  modifiedTensorNames,
  getResolvedFloats,
  onRunAblation,
  onRevertTensor,
}) => {
  const inferredHeads = useMemo(() => {
    const kv = model.metadata.find((m) => m.key.endsWith('attention.head_count'));
    const val = Number(kv?.value);
    return Number.isFinite(val) && val > 0 && val <= 64 ? val : 4;
  }, [model]);

  const [headCount, setHeadCount] = useState(inferredHeads);
  const [axis, setAxis] = useState<'rows' | 'cols'>('rows');
  const [retentionPct, setRetentionPct] = useState(0);
  const [selectedHeads, setSelectedHeads] = useState<number[]>([0]);

  const layerGroups = useMemo(() => {
    const map = new Map<number, TensorRecord[]>();
    for (const t of model.tensors) {
      if (t.logicalShape.length < 2) continue;
      const layer = t.layerIndex ?? -1;
      const list = map.get(layer) ?? [];
      list.push(t);
      map.set(layer, list);
    }
    return Array.from(map.entries()).sort((a, b) => a[0] - b[0]);
  }, [model]);

  const [activeTensorName, setActiveTensorName] = useState<string>(
    () => model.tensors.find((t) => t.role === 'attn_q')?.name ?? model.tensors.find((t) => t.logicalShape.length >= 2)?.name ?? '',
  );

  // UB-015: Reset active tensor, head count, and head selection when switching models
  useEffect(() => {
    const defaultTensor =
      model.tensors.find((t) => t.role === 'attn_q')?.name ??
      model.tensors.find((t) => t.logicalShape.length >= 2)?.name ??
      '';
    setActiveTensorName(defaultTensor);
    setHeadCount(inferredHeads);
    setSelectedHeads([0]);
  }, [model.id, inferredHeads]);

  const headCountOptions = useMemo(() => {
    const set = new Set<number>([2, 4, 8, 12, 16, 24, 32, 40, 48, 64, inferredHeads]);
    return Array.from(set).filter((n) => n >= 1).sort((a, b) => a - b);
  }, [inferredHeads]);

  const activeTensor = model.tensors.find((t) => t.name === activeTensorName) ?? null;

  // Compute per-head L2 energy profile, energy share %, and health class for active tensor & axis
  const headEnergies = useMemo(() => {
    if (!activeTensor) return [];
    const vals = getResolvedFloats(activeTensor.name);
    const { rows, cols } = getMatrixDims(activeTensor.logicalShape);
    const axisDim = axis === 'rows' ? rows : cols;
    const safeHeads = Math.max(1, Math.min(headCount, axisDim));
    const headDim = Math.max(1, Math.floor(axisDim / safeHeads));
    const raw: { head: number; l2: number; sq: number; zeroRatio: number }[] = [];
    let totalSq = 0;

    for (let h = 0; h < safeHeads; h++) {
      const start = h * headDim;
      const end = h === safeHeads - 1 ? axisDim : (h + 1) * headDim;
      let sq = 0;
      let zeros = 0;
      let cnt = 0;
      if (axis === 'rows') {
        for (let r = start; r < end; r++) {
          for (let c = 0; c < cols; c++) {
            const v = vals[r * cols + c] ?? 0;
            sq += v * v;
            if (Math.abs(v) < 1e-8) zeros++;
            cnt++;
          }
        }
      } else {
        for (let r = 0; r < rows; r++) {
          for (let c = start; c < end; c++) {
            const v = vals[r * cols + c] ?? 0;
            sq += v * v;
            if (Math.abs(v) < 1e-8) zeros++;
            cnt++;
          }
        }
      }
      totalSq += sq;
      raw.push({ head: h, l2: Math.sqrt(sq), sq, zeroRatio: cnt > 0 ? zeros / cnt : 0 });
    }

    const avgShare = safeHeads > 0 ? 100 / safeHeads : 100;
    return raw.map((item) => {
      const sharePct = totalSq > 1e-12 ? (item.sq / totalSq) * 100 : 0;
      const health: 'ablated' | 'low' | 'dominant' | 'nominal' =
        item.zeroRatio > 0.98
          ? 'ablated'
          : sharePct < avgShare * 0.72
            ? 'low'
            : sharePct > avgShare * 1.28
              ? 'dominant'
              : 'nominal';
      return { ...item, sharePct, health };
    });
  }, [activeTensor, headCount, axis, getResolvedFloats]);

  const maxHeadL2 = Math.max(1e-5, ...headEnergies.map((h) => h.l2));

  const toggleHead = (idx: number) => {
    setSelectedHeads((prev) => (prev.includes(idx) ? prev.filter((x) => x !== idx) : [...prev, idx].sort((a, b) => a - b)));
  };

  return (
    <div className="flex-1 h-full overflow-y-auto bg-[#07090E] p-5" data-testid="ablation-workspace">
      <div className="max-w-6xl mx-auto space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-border-subtle">
          <div>
            <h2 className="text-base font-semibold text-[#F8FAFC] font-display flex items-center gap-2">
              <Scissors className="w-4 h-4 text-[#06B6D4]" />
              Layer & Attention-Head Surgical Ablation
            </h2>
            <p className="text-xs text-[#94A3B8] mt-0.5">
              Zero-ablate or softly attenuate individual attention heads or MLP channels with instant L2-norm feedback and reversible undo.
            </p>
          </div>
          <div className="flex items-center gap-2.5 text-xs font-mono">
            <ToggleGroup ariaLabel="Ablation slice axis" className="flex items-center rounded border border-border-subtle bg-[#141B29] p-0.5">
              <ToggleChip
                pressed={axis === 'rows'}
                data-testid="ablation-axis-rows"
                onClick={() => setAxis('rows')}
                className={`px-2 py-1 rounded text-[11px] cursor-pointer ${
                  axis === 'rows' ? 'bg-[#06B6D4]/20 text-[#22D3EE]' : 'text-[#94A3B8] hover:text-[#F8FAFC]'
                }`}
              >
                Rows (Out)
              </ToggleChip>
              <ToggleChip
                pressed={axis === 'cols'}
                data-testid="ablation-axis-cols"
                onClick={() => setAxis('cols')}
                className={`px-2 py-1 rounded text-[11px] cursor-pointer ${
                  axis === 'cols' ? 'bg-[#06B6D4]/20 text-[#22D3EE]' : 'text-[#94A3B8] hover:text-[#F8FAFC]'
                }`}
              >
                Cols (In)
              </ToggleChip>
            </ToggleGroup>
            <label className="flex items-center gap-1.5 text-[#94A3B8]">
              Slices
              <select
                value={headCount}
                onChange={(e) => {
                  const next = Number(e.target.value);
                  setHeadCount(next);
                  setSelectedHeads([0]);
                }}
                className="bg-[#141B29] border border-border-subtle rounded px-2 py-1 text-[#F8FAFC]"
              >
                {headCountOptions.map((n) => (
                  <option key={n} value={n}>
                    {n} heads
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {/* Layer × Tensor Selector Matrix */}
          <div className="lg:col-span-2 bg-[#0E131D] border border-border-subtle rounded-md p-4 space-y-3">
            <div className="text-xs font-mono text-[#94A3B8]">Select Target Layer Projection</div>
            <div className="space-y-2.5 max-h-[460px] overflow-y-auto pr-1">
              {layerGroups.map(([layerIdx, tensors]) => (
                <div key={layerIdx} className="bg-[#141B29] border border-border-subtle rounded p-2.5 space-y-2">
                  <div className="text-[11px] font-mono text-[#94A3B8] font-semibold">
                    {layerIdx < 0 ? 'Global / Non-Block Matrices' : `Block blk.${layerIdx}`}
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                    {tensors.map((t) => {
                      const active = t.name === activeTensorName;
                      const modified = modifiedTensorNames.has(t.name);
                      const short = t.name.replace(/^blk\.\d+\./, '').replace(/\.weight$/, '');
                      return (
                        <ToggleChip
                          key={t.name}
                          pressed={active}
                          onClick={() => setActiveTensorName(t.name)}
                          className={`px-2 py-1.5 rounded text-left font-mono text-[11px] border transition-colors ${
                            active
                              ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#F8FAFC]'
                              : modified
                                ? 'bg-[#F59E0B]/10 border-[#F59E0B]/50 text-[#FDE68A]'
                                : 'bg-[#0E131D] border-border-subtle text-[#CBD5E1] hover:border-[#334155]'
                          }`}
                        >
                          <div className="truncate font-medium">{short}</div>
                          <div
                            className={`text-[10px] tabular-nums ${
                              active || modified ? 'text-text-on-tint' : 'text-text-muted'
                            }`}
                          >
                            [{t.logicalShape.join('×')}]
                          </div>
                        </ToggleChip>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Head Energy & Ablation Controls */}
          <div className="bg-[#0E131D] border border-border-subtle rounded-md p-4 space-y-4">
            {activeTensor ? (
              <>
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-xs font-mono font-semibold text-[#F8FAFC] truncate">{activeTensor.name}</div>
                    <div className="text-[11px] font-mono text-[#94A3B8] mt-0.5 tabular-nums">
                      {activeTensor.dtype} · [{activeTensor.logicalShape.join('×')}]
                    </div>
                  </div>
                  {modifiedTensorNames.has(activeTensor.name) && (
                    <button
                      type="button"
                      onClick={() => onRevertTensor(activeTensor.name)}
                      className="px-2 py-1 rounded bg-[#141B29] border border-[#F59E0B]/40 text-[#F59E0B] text-[10px] font-mono flex items-center gap-1"
                    >
                      <RotateCcw className="w-3 h-3" />
                      Revert
                    </button>
                  )}
                </div>

                {/* Head Cards */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                    <span className="text-[#94A3B8]">
                      {axis === 'rows' ? 'Output Heads' : 'Input Channels'} ({selectedHeads.length} sel)
                    </span>
                    <div className="flex items-center gap-1 text-[10px]">
                      <button
                        type="button"
                        onClick={() => {
                          const low = headEnergies.filter((h) => h.health === 'low').map((h) => h.head);
                          if (low.length > 0) setSelectedHeads(low);
                          else if (headEnergies.length > 0) {
                            const lowest = [...headEnergies].sort((a, b) => a.l2 - b.l2)[0];
                            setSelectedHeads([lowest.head]);
                          }
                        }}
                        className="px-1.5 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-border-subtle text-[#FDE68A] cursor-pointer"
                      >
                        Lowest
                      </button>
                      <button
                        type="button"
                        onClick={() => setSelectedHeads(headEnergies.map((h) => h.head))}
                        className="px-1.5 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-border-subtle text-[#CBD5E1] cursor-pointer"
                      >
                        All
                      </button>
                      <button
                        type="button"
                        onClick={() => setSelectedHeads([])}
                        className="px-1.5 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-border-subtle text-[#94A3B8] cursor-pointer"
                      >
                        Clear
                      </button>
                    </div>
                  </div>
                  <ToggleGroup
                    ariaLabel={axis === 'rows' ? 'Output heads' : 'Input channels'}
                    className="grid grid-cols-2 gap-1.5"
                  >
                    {headEnergies.map((h) => {
                      const sel = selectedHeads.includes(h.head);
                      const isZeroed = h.health === 'ablated';
                      const healthColor =
                        h.health === 'ablated'
                          ? 'text-[#FDA4AF]'
                          : h.health === 'low'
                            ? 'text-[#FDE68A]'
                            : h.health === 'dominant'
                              ? 'text-[#22D3EE]'
                              : 'text-[#34D399]';
                      return (
                        <ToggleChip
                          key={h.head}
                          pressed={sel}
                          onClick={() => toggleHead(h.head)}
                          className={`p-2 rounded border text-left font-mono transition-colors cursor-pointer ${
                            sel
                              ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#F8FAFC]'
                              : isZeroed
                                ? 'bg-[#F59E0B]/10 border-[#F59E0B]/40 text-[#FDE68A]'
                                : 'bg-[#141B29] border-border-subtle text-[#CBD5E1] hover:border-[#334155]'
                          }`}
                        >
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-semibold">H{h.head}</span>
                            <span className={`text-[10px] ${healthColor}`}>{h.sharePct.toFixed(1)}%</span>
                          </div>
                          <div className="flex items-center justify-between text-[9.5px] text-[#94A3B8] tabular-nums mt-0.5">
                            <span>‖W‖₂ {formatNumber(h.l2, 2)}</span>
                            <span className={healthColor}>
                              {h.health === 'ablated'
                                ? 'Ablated'
                                : h.health === 'low'
                                  ? 'Low Energy'
                                  : h.health === 'dominant'
                                    ? 'Dominant'
                                    : 'Nominal'}
                            </span>
                          </div>
                          <div className="mt-1.5 h-1.5 bg-[#07090E] rounded overflow-hidden">
                            <div
                              className={`h-full ${
                                isZeroed ? 'bg-[#F43F5E]' : h.health === 'low' ? 'bg-[#F59E0B]' : 'bg-[#06B6D4]'
                              }`}
                              style={{ width: `${Math.min(100, (h.l2 / maxHeadL2) * 100)}%` }}
                            />
                          </div>
                        </ToggleChip>
                      );
                    })}
                  </ToggleGroup>
                </div>

                {/* Retention Slider */}
                <div className="space-y-1.5 pt-2 border-t border-border-subtle">
                  <div className="flex justify-between text-[11px] font-mono">
                    <span className="text-[#94A3B8]">Retention Factor</span>
                    <span className="text-[#22D3EE] tabular-nums">
                      {retentionPct === 0 ? '0% (Zero Ablate)' : `${retentionPct}%`}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={retentionPct}
                    onChange={(e) => setRetentionPct(Number(e.target.value))}
                    className="w-full accent-[#06B6D4]"
                    aria-label="Head ablation retention percentage"
                  />
                </div>

                <div className="space-y-2">
                  <button
                    type="button"
                    disabled={selectedHeads.length === 0 || model.isReadOnly}
                    onClick={() =>
                      onRunAblation(
                        activeTensor.name,
                        headCount,
                        selectedHeads,
                        retentionPct / 100,
                        axis,
                      )
                    }
                    className="w-full py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold disabled:opacity-40 cursor-pointer"
                  >
                    {retentionPct === 0
                      ? `Zero-Ablate Selected (${axis === 'rows' ? 'Rows' : 'Cols'})`
                      : `Attenuate Selected to ${retentionPct}% (${axis === 'rows' ? 'Rows' : 'Cols'})`}
                  </button>
                  <button
                    type="button"
                    disabled={model.isReadOnly}
                    onClick={() =>
                      onRunAblation(
                        activeTensor.name,
                        headCount,
                        Array.from({ length: headCount }, (_, i) => i),
                        0,
                        axis,
                      )
                    }
                    className="w-full py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#F59E0B]/40 text-[#F59E0B] text-xs font-medium disabled:opacity-40 cursor-pointer"
                  >
                    Zero Entire Tensor Matrix
                  </button>
                </div>
              </>
            ) : (
              <div className="text-xs text-text-muted font-mono">No 2D tensors available for head ablation.</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
