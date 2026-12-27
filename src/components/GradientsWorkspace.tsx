import React, { useMemo, useRef, useState } from 'react';
import { Activity, AlertTriangle, ArrowDownToLine, CheckCircle2, Mountain, Play, Search, Upload, ZapOff } from 'lucide-react';
import { formatNumber } from '../core/colormaps';
import { UnifiedModel } from '../core/types';
import { capturePair, gradientReviewCells, sameGradientShape, type ReviewCell } from '../core/gradientReview';
import { GradientOpSpec } from '../core/weightMath';
import { WorkspaceHeader } from './WorkspaceHeader';
import { SelectableRowTrigger, SelectableTableRow } from './a11y/SelectableTableRow';

interface GradientsWorkspaceProps {
  model: UnifiedModel;
  gradModel: UnifiedModel | null;
  gradOverlays: Map<string, Float32Array>;
  getResolvedFloats: (name: string) => Float32Array;
  getGradientFloats: (name: string) => Float32Array | null;
  onAttachDemoGradients: () => void;
  onAttachLocalGradientFile: (file: File) => void;
  onEditGradientTensor: (tensorName: string, op: GradientOpSpec) => void;
  onCommitOfflineStep: (tensorNames: string[], learningRate: number) => void;
  onExportPatchedGradients: () => { bytes: Uint8Array; fileName: string } | null;
  onReviewWeight: (name: string, cell: ReviewCell) => void;
  onInspectIn3D: (tensorName: string, source: 'gradients' | 'delta', learningRate?: number) => void;
}

function vectorNorms(arr: Float32Array) {
  let sq = 0;
  let maxAbs = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) continue;
    sq += v * v;
    const av = Math.abs(v);
    if (av > maxAbs) maxAbs = av;
  }
  return { l2: Math.sqrt(sq), rms: arr.length > 0 ? Math.sqrt(sq / arr.length) : 0, maxAbs };
}

export const GradientsWorkspace: React.FC<GradientsWorkspaceProps> = ({
  model,
  gradModel,
  gradOverlays,
  getResolvedFloats,
  getGradientFloats,
  onAttachDemoGradients,
  onAttachLocalGradientFile,
  onEditGradientTensor,
  onCommitOfflineStep,
  onExportPatchedGradients,
  onInspectIn3D,
  onReviewWeight,
}) => {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [selectedName, setSelectedName] = useState<string>('');
  const [search, setSearch] = useState<string>('');
  const [sortBy, setSortBy] = useState<'l2_desc' | 'max_desc' | 'name'>('l2_desc');
  const [lr, setLr] = useState('0.05');
  const [clipLimit, setClipLimit] = useState('0.2');
  const [maskThresh, setMaskThresh] = useState('0.02');
  const [scaleFactor, setScaleFactor] = useState('0.5');

  const pairing = gradModel ? capturePair(model.metadata, gradModel.metadata) : 'untagged';
  const matchedRows = useMemo(() => {
    if (!gradModel) return [];
    return gradModel.tensors.map((gt) => {
      const weightMatch = pairing === 'mismatch' ? undefined : model.tensors.find((wt) => wt.name === gt.name && wt.elementCount === gt.elementCount &&
        sameGradientShape(wt.logicalShape, gt.logicalShape));
      const gFloats = getGradientFloats(gt.name) ?? new Float32Array(0);
      const wFloats = weightMatch ? getResolvedFloats(weightMatch.name) : null;
      const gStats = vectorNorms(gFloats);
      const wStats = wFloats ? vectorNorms(wFloats) : null;
      return {
        name: gt.name,
        shape: gt.logicalShape,
        matched: Boolean(weightMatch),
        canReview: weightMatch && model.format === 'safetensors' && gradModel.format === 'safetensors'
          && model.formatVersion !== 'SafeTensors · Live HF'
          && ['F16', 'BF16', 'F32'].includes(gt.dtype) && ['F16', 'BF16', 'F32'].includes(weightMatch.dtype),
        edited: gradOverlays.has(gt.name),
        gL2: gStats.l2,
        gMax: gStats.maxAbs,
        wL2: wStats?.l2 ?? 0,
        wRms: wStats?.rms ?? 0,
      };
    });
  }, [model, gradModel, gradOverlays, getGradientFloats, getResolvedFloats, pairing]);

  const gradHealth = useMemo(() => {
    const eta = Math.abs(Number(lr) || 0.05);
    let globalGSq = 0;
    let globalWSq = 0;
    let explodingCount = 0;
    let vanishingCount = 0;
    for (const r of matchedRows) {
      globalGSq += r.gL2 * r.gL2;
      if (r.matched) globalWSq += r.wL2 * r.wL2;
      if (r.gMax > 1.0) explodingCount++;
      else if (r.gL2 < 1e-4) vanishingCount++;
    }
    const globalGL2 = Math.sqrt(globalGSq);
    const globalWL2 = Math.sqrt(globalWSq);
    const updateRatioPct = globalWL2 > 1e-9 ? ((eta * globalGL2) / globalWL2) * 100 : 0;
    return { globalGL2, updateRatioPct, explodingCount, vanishingCount };
  }, [matchedRows, lr]);

  const visibleRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = q ? matchedRows.filter((r) => r.name.toLowerCase().includes(q)) : [...matchedRows];
    if (sortBy === 'l2_desc') list.sort((a, b) => b.gL2 - a.gL2);
    else if (sortBy === 'max_desc') list.sort((a, b) => b.gMax - a.gMax);
    else list.sort((a, b) => a.name.localeCompare(b.name));
    return list;
  }, [matchedRows, search, sortBy]);

  const activeRow = visibleRows.find(r => r.name === selectedName) ?? visibleRows[0];
  const activeName = activeRow?.name;
  const reviewCells = useMemo(() => {
    if (!activeRow?.canReview) return [];
    const gradient = getGradientFloats(activeRow.name);
    return gradient ? gradientReviewCells(activeRow.shape, gradient) : [];
  }, [activeRow, getGradientFloats]);

  const triggerDownloadGrads = () => {
    const res = onExportPatchedGradients();
    if (!res) return;
    const copy = new Uint8Array(res.bytes.byteLength);
    copy.set(res.bytes);
    const blob = new Blob([copy.buffer], { type: 'application/octet-stream' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = res.fileName;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
  };

  return (
    <div className="flex-1 h-full overflow-y-auto bg-obsidian p-5" data-testid="gradients-workspace">
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Header Bar */}
        <WorkspaceHeader
          title="Offline Gradient & Optimizer-State Workbench"
          icon={<Activity className="w-4 h-4 text-accent-cyan" aria-hidden="true" />}
          subtitle={
            <>
              Inspect, clip, mask, and apply pre-computed saved gradients offline (
              <span className="font-mono text-text-primary">W&apos; = W - η·G</span>). Zero live training or autograd.
            </>
          }
          actions={
            <>
              <input
                ref={fileRef}
                type="file"
                accept=".safetensors,.npy,.gguf,.onnx"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onAttachLocalGradientFile(f);
                  e.target.value = '';
                }}
              />
              <button
                type="button"
                onClick={onAttachDemoGradients}
                className="px-3 py-1.5 rounded bg-accent-cyan/20 hover:bg-accent-cyan/30 border border-accent-cyan/50 text-accent-cyan-bright text-xs font-medium"
              >
                Load Matching Demo Gradients
              </button>
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="px-3 py-1.5 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-text-primary text-xs font-medium flex items-center gap-1.5"
              >
                <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                Attach .safetensors / .npy
              </button>
              {gradModel && (
                <button
                  type="button"
                  onClick={triggerDownloadGrads}
                  className="px-3 py-1.5 rounded bg-surface-elevated hover:bg-surface-hover border border-border-subtle text-text-primary text-xs font-medium flex items-center gap-1.5"
                >
                  <ArrowDownToLine className="w-3.5 h-3.5" aria-hidden="true" />
                  Save Patched Grads
                </button>
              )}
            </>
          }
        />

        {!gradModel ? (
          <div className="bg-surface border border-border-subtle rounded-md p-8 text-center space-y-3">
            <h2 className="text-sm font-medium text-text-bright">No Saved Gradient Archive Attached</h2>
            <p className="text-xs text-text-muted max-w-lg mx-auto">
              Attach a saved PyTorch / SafeTensors gradient dump or NumPy <span className="font-mono">.npy</span> tensor to inspect per-layer gradient norms, clip outliers, visualize <span className="font-mono">-η·G</span> in 3D, and commit an offline step directly to your copy-on-write weight overlay.
            </p>
            <button
              type="button"
              onClick={onAttachDemoGradients}
              className="px-4 py-2 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold"
            >
              Attach MicroLlama-4L.grad.safetensors
            </button>
          </div>
        ) : (
          <div className="space-y-4">
            {pairing === 'mismatch' && (
              <p role="alert" className="text-sm text-status-hazard-soft">
                Capture mismatch. Open state.safetensors and attach gradients.safetensors from the same run.
              </p>
            )}
            {/* Gradient Health Diagnostics Bar */}
            <div
              data-testid="gradient-health-bar"
              className="grid grid-cols-2 md:grid-cols-4 gap-2.5 bg-surface border border-border-subtle rounded-md p-3 font-mono"
            >
              <div>
                <div className="text-[10px] text-text-muted uppercase">Global ‖G‖₂</div>
                <div className="text-sm font-semibold text-accent-cyan-bright tabular-nums mt-0.5">
                  {formatNumber(gradHealth.globalGL2, 4)}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-text-muted">
                  <span className="uppercase">Step Ratio</span> η‖G‖/‖W‖
                </div>
                <div
                  className={`text-sm font-semibold tabular-nums mt-0.5 flex items-center gap-1 ${
                    gradHealth.updateRatioPct > 25
                      ?'text-status-hazard-soft'
                      : gradHealth.updateRatioPct > 10
                        ? 'text-accent-amber-soft'
                        : 'text-status-nominal-bright'
                  }`}
                >
                  {gradHealth.updateRatioPct > 10 ? (
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  ) : (
                    <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  )}
                  <span>{gradHealth.updateRatioPct.toFixed(2)}%</span>
                </div>
              </div>
              <div>
                <div className="text-[10px] text-text-muted uppercase">Exploding (&gt;1.0)</div>
                <div
                  className={`text-sm font-semibold tabular-nums mt-0.5 ${
                    gradHealth.explodingCount > 0 ?'text-status-hazard-soft' : 'text-text-primary'
                  }`}
                >
                  {gradHealth.explodingCount} layers
                </div>
              </div>
              <div>
                <div className="text-[10px] text-text-muted uppercase">Vanishing (&lt;1e-4)</div>
                <div
                  className={`text-sm font-semibold tabular-nums mt-0.5 ${
                    gradHealth.vanishingCount > 0 ?'text-accent-amber-soft' : 'text-text-primary'
                  }`}
                >
                  {gradHealth.vanishingCount} layers
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* Matched Gradient Tensors Table */}
            <div className="lg:col-span-2 bg-surface border border-border-subtle rounded-md overflow-hidden">
              <div className="px-3.5 py-2.5 border-b border-border-subtle flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
                <div className="flex items-center gap-2 min-w-0">
                  <h2 className="text-text-bright font-medium font-mono truncate">{gradModel.fileName}</h2>
                  <span className="text-text-muted shrink-0">
                    ({matchedRows.filter((r) => r.matched).length}/{matchedRows.length} matched)
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <div className="relative">
                    <Search className="w-3 h-3 text-text-muted absolute left-2 top-1/2 -translate-y-1/2" aria-hidden="true" />
                    <input
                      type="text"
                      value={search}
                      onChange={(e) => setSearch(e.target.value)}
                      placeholder="Filter tensor..."
                      aria-label="Filter gradient tensors"
                      className="w-36 bg-obsidian border border-control-border hover:border-control-border-hover rounded pl-6 pr-2 py-1 text-[11px] text-text-bright placeholder:text-text-muted focus:border-accent-cyan"
                    />
                  </div>
                  <select
                    aria-label="Sort gradient tensors"
                    value={sortBy}
                    onChange={(e) => setSortBy(e.target.value as 'l2_desc' | 'max_desc' | 'name')}
                    className="bg-obsidian border border-control-border hover:border-control-border-hover rounded px-1.5 py-1 text-[11px] text-text-on-tint"
                  >
                    <option value="l2_desc">‖G‖₂ ↓</option>
                    <option value="max_desc">Max |G| ↓</option>
                    <option value="name">Name</option>
                  </select>
                </div>
              </div>
              <div className="max-h-[460px] overflow-y-auto">
                <table className="w-full text-left text-[11px] font-mono tabular-nums">
                  <thead className="bg-surface-elevated text-text-muted sticky top-0">
                    <tr>
                      <th className="px-3 py-2 font-medium">Tensor</th>
                      <th className="px-3 py-2 font-medium">Shape</th>
                      <th className="px-3 py-2 font-medium">‖G‖₂</th>
                      <th className="px-3 py-2 font-medium">Max |G|</th>
                      <th className="px-3 py-2 font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-subtle">
                    {visibleRows.map((row) => {
                      const isSelected = row.name === activeName;
                      return (
                        <SelectableTableRow
                          key={row.name}
                          selected={isSelected}
                          onSelect={() => setSelectedName(row.name)}
                          className={`cursor-pointer ${
                            isSelected
                              ? 'bg-accent-cyan/15 text-text-bright'
                              : 'hover:bg-surface-elevated text-text-on-tint'
                          }`}
                        >
                          <td className="px-3 py-2 max-w-[210px]">
                            <SelectableRowTrigger
                              selected={isSelected}
                              onSelect={() => setSelectedName(row.name)}
                              className="truncate block"
                              aria-label={`Select gradient tensor ${row.name}`}
                            >
                              {row.name}
                            </SelectableRowTrigger>
                          </td>
                          <td className="px-3 py-2 text-text-muted">[{row.shape.join('×')}]</td>
                          <td className="px-3 py-2 text-accent-cyan-bright">{formatNumber(row.gL2, 4)}</td>
                          <td className={`px-3 py-2 ${row.gMax > 1.0 ? 'text-status-hazard-soft' : ''}`}>
                            {formatNumber(row.gMax, 4)}
                          </td>
                          <td className="px-3 py-2">
                            {row.edited ? (
                              <span className="text-accent-amber">Patched</span>
                            ) : row.matched ? (
                              <span className="text-status-nominal">Matched</span>
                            ) : (
                              <span className="text-text-muted">Unmatched</span>
                            )}
                          </td>
                        </SelectableTableRow>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Surgical Gradient Controls & Offline Step Commit */}
            <div className="space-y-4">
              {activeRow && (
                <div className="bg-surface border border-border-subtle rounded-md p-3.5 space-y-3">
                  <div>
                    <h2 className="text-xs font-mono font-semibold text-text-bright truncate">{activeRow.name}</h2>
                    <div className="text-[11px] font-mono text-text-muted mt-0.5 tabular-nums">
                      ‖G‖₂ {formatNumber(activeRow.gL2, 4)} · Weight RMS {formatNumber(activeRow.wRms, 4)}
                    </div>
                  </div>

                  {activeRow.matched && (
                    <div className="grid grid-cols-2 gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          const parsedLr = Number(lr);
                          onInspectIn3D(activeRow.name, 'gradients', Number.isFinite(parsedLr) ? Math.abs(parsedLr) : 0.05);
                        }}
                        className="py-1.5 px-2 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[11px] font-mono text-accent-cyan-bright flex items-center justify-center gap-1"
                      >
                        <Mountain className="w-3.5 h-3.5" />
                        3D Gradients
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          const parsedLr = Number(lr);
                          onInspectIn3D(activeRow.name, 'delta', Number.isFinite(parsedLr) ? Math.abs(parsedLr) : 0.05);
                        }}
                        className="py-1.5 px-2 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-[11px] font-mono text-accent-amber flex items-center justify-center gap-1"
                      >
                        <Mountain className="w-3.5 h-3.5" />
                        3D Step Δ
                      </button>
                    </div>
                  )}

                  {activeRow.canReview && (
                    <div className="space-y-2 border-t border-border-subtle pt-3" data-testid="weight-review">
                      <h3 className="text-xs font-semibold text-text-bright">Weights to inspect</h3>
                      <p className="text-xs text-text-on-tint">
                        Largest absolute {activeRow.edited ? 'edited' : 'saved'} gradients in this tensor.
                        {' '}{pairing === 'paired' ? 'Capture IDs match.' : 'Check that both files came from the same run.'}
                        {' '}Opening a cell changes no weights.
                      </p>
                      {reviewCells.length === 0 && (
                        <p className="text-xs text-text-on-tint">Requires a complete, finite gradient with a nonzero value.</p>
                      )}
                      {reviewCells.map(cell => (
                        <button
                          key={cell.outerIndex + '/' + cell.row + '/' + cell.col}
                          type="button"
                          className="flex w-full flex-wrap justify-between gap-1 rounded border border-slate-600 bg-surface-elevated px-2 py-2 text-left font-mono text-xs text-text-primary hover:border-cyan-400 focus-visible:outline-2 focus-visible:outline-white"
                          onClick={() => onReviewWeight(activeRow.name, cell)}
                        >
                          <span>Outer {cell.outerIndex} · Row {cell.row} · Col {cell.col}</span>
                          <span className="text-accent-cyan-soft">G {cell.gradient.toPrecision(4)} → Grid</span>
                        </button>
                      ))}
                    </div>
                  )}

                  {/* Gradient Surgical Ops */}
                  <div className="space-y-2 pt-2 border-t border-border-subtle">
                    <h3 className="text-[11px] font-mono text-text-muted">Edit Saved Gradient</h3>
                    <div className="flex gap-1.5">
                      <input
                        type="number"
                        step="0.05"
                        value={clipLimit}
                        onChange={(e) => setClipLimit(e.target.value)}
                        aria-label="Gradient clip limit"
                        className="w-20 bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright"
                      />
                      <button
                        type="button"
                        onClick={() => onEditGradientTensor(activeRow.name, { kind: 'clip', limit: Number(clipLimit) || 0.2 })}
                        className="flex-1 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-xs font-mono text-text-primary"
                      >
                        Clip ±Limit
                      </button>
                    </div>
                    <div className="flex gap-1.5">
                      <input
                        type="number"
                        step="0.01"
                        value={maskThresh}
                        onChange={(e) => setMaskThresh(e.target.value)}
                        aria-label="Gradient mask threshold"
                        className="w-20 bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          onEditGradientTensor(activeRow.name, { kind: 'mask_below', threshold: Number(maskThresh) || 0.02 })
                        }
                        className="flex-1 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-xs font-mono text-text-primary"
                      >
                        Zero |G| &lt; τ
                      </button>
                    </div>
                    <div className="flex gap-1.5">
                      <input
                        type="number"
                        step="0.1"
                        value={scaleFactor}
                        onChange={(e) => setScaleFactor(e.target.value)}
                        aria-label="Gradient scale factor"
                        className="w-20 bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright"
                      />
                      <button
                        type="button"
                        onClick={() => onEditGradientTensor(activeRow.name, { kind: 'scale', factor: Number(scaleFactor) || 1 })}
                        className="flex-1 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-xs font-mono text-text-primary"
                      >
                        Scale G
                      </button>
                    </div>
                    <button
                      type="button"
                      onClick={() => onEditGradientTensor(activeRow.name, { kind: 'zero' })}
                      className="w-full py-1.5 rounded bg-status-hazard/12 hover:bg-status-hazard/22 border border-status-hazard/40 text-xs font-mono text-status-hazard-soft flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <ZapOff className="w-3.5 h-3.5" aria-hidden="true" />
                      Zero Out Gradient Tensor (G → 0)
                    </button>
                  </div>
                </div>
              )}

              {/* Offline Gradient Step Card */}
              <div className="bg-surface border border-border-subtle rounded-md p-3.5 space-y-3">
                <h2 className="text-xs font-semibold text-text-bright">Offline Step Preview & Commit</h2>
                <label className="block text-[11px] font-mono space-y-1">
                  <span className="text-text-muted">Step Size / Learning Rate (η)</span>
                  <input
                    type="number"
                    step="0.01"
                    value={lr}
                    onChange={(e) => setLr(e.target.value)}
                    className="w-full bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2.5 py-1.5 text-xs text-text-bright"
                  />
                </label>

                <div className="space-y-1.5">
                  <button
                    type="button"
                    disabled={!activeRow?.matched || model.isReadOnly}
                    onClick={() => activeRow && onCommitOfflineStep([activeRow.name], Number(lr) || 0.05)}
                    className="w-full py-2 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-40"
                  >
                    <Play className="w-3.5 h-3.5" />
                    Apply W&apos; = W - η·G (Active Tensor)
                  </button>
                  <button
                    type="button"
                    disabled={matchedRows.filter((r) => r.matched).length === 0 || model.isReadOnly}
                    onClick={() =>
                      onCommitOfflineStep(
                        matchedRows.filter((r) => r.matched).map((r) => r.name),
                        Number(lr) || 0.05,
                      )
                    }
                    className="w-full py-1.5 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-text-primary text-xs font-medium disabled:opacity-40"
                  >
                    Commit Step Across All Matched ({matchedRows.filter((r) => r.matched).length})
                  </button>
                </div>
              </div>
            </div>
          </div>
          </div>
        )}
      </div>
    </div>
  );
};
