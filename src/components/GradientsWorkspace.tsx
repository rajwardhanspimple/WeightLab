import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Activity, AlertTriangle, ArrowDownToLine, CheckCircle2, Mountain, Play, RotateCcw, Search, Upload, ZapOff } from 'lucide-react';
import { isMicroLlamaDemoCompatible } from '../core/batchJournal';
import { formatNumber } from '../core/colormaps';
import { UnifiedModel } from '../core/types';
import { capturePair, gradientReviewCells, sameGradientShape, type ReviewCell } from '../core/gradientReview';
import { GradientOpSpec } from '../core/weightMath';
import { UnsavedSwitchConfirmBanner, WorkspaceHeader, ZeroMatchDemoBanner } from './WorkspaceHeader';
import { SelectableRowTrigger, SelectableTableRow } from './a11y/SelectableTableRow';

interface GradientsWorkspaceProps {
  model: UnifiedModel;
  gradModel: UnifiedModel | null;
  gradOverlays: Map<string, Float32Array>;
  journalCount: number;
  redoCount: number;
  getResolvedFloats: (name: string) => Float32Array;
  getGradientFloats: (name: string) => Float32Array | null;
  onAttachDemoGradients: () => void;
  onLoadPairedDemo: () => void;
  onAttachLocalGradientFile: (file: File) => void;
  onEditGradientTensor: (tensorName: string, op: GradientOpSpec) => void;
  onRevertGradientTensor: (tensorName: string) => void;
  onCommitOfflineStep: (tensorNames: string[], learningRate: number) => void;
  onExportPatchedGradients: () => { bytes: Uint8Array; fileName: string } | null;
  onReviewWeight: (name: string, cell: ReviewCell) => void;
  onInspectIn3D: (tensorName: string, source: 'gradients' | 'delta', learningRate?: number) => void;
  onUndo: () => void;
  onRedo: () => void;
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
  journalCount,
  redoCount,
  getResolvedFloats,
  getGradientFloats,
  onAttachDemoGradients,
  onLoadPairedDemo,
  onAttachLocalGradientFile,
  onEditGradientTensor,
  onRevertGradientTensor,
  onCommitOfflineStep,
  onExportPatchedGradients,
  onInspectIn3D,
  onReviewWeight,
  onUndo,
  onRedo,
}) => {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [selectedName, setSelectedName] = useState<string>('');
  const [search, setSearch] = useState<string>('');
  const [sortBy, setSortBy] = useState<'l2_desc' | 'max_desc' | 'name'>('l2_desc');
  const [lr, setLr] = useState('0.05');
  const [clipLimit, setClipLimit] = useState('0.2');
  const [maskThresh, setMaskThresh] = useState('0.02');
  const [scaleFactor, setScaleFactor] = useState('0.5');
  const [confirmPairedSwitch, setConfirmPairedSwitch] = useState(false);

  const isMicroLlamaCompatible = useMemo(() => isMicroLlamaDemoCompatible(model), [model]);

  useEffect(() => {
    setConfirmPairedSwitch(false);
  }, [model.id, journalCount]);

  const requestPairedDemoSwitch = () => {
    if (journalCount > 0) {
      setConfirmPairedSwitch(true);
    } else {
      onLoadPairedDemo();
    }
  };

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

  const matchedCount = useMemo(() => matchedRows.filter((r) => r.matched).length, [matchedRows]);

  const activeRow = visibleRows.find(r => r.name === selectedName) ?? visibleRows[0];
  const activeName = activeRow?.name;
  const reviewCells = useMemo(() => {
    if (!activeRow?.canReview) return [];
    const gradient = getGradientFloats(activeRow.name);
    return gradient ? gradientReviewCells(activeRow.shape, gradient) : [];
  }, [activeRow, getGradientFloats]);

  const handleEditActiveGradient = (op: GradientOpSpec) => {
    if (!activeRow) return;
    setSelectedName(activeRow.name);
    onEditGradientTensor(activeRow.name, op);
  };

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
    <div className="flex-1 h-full overflow-y-auto bg-[#07090E] p-5" data-testid="gradients-workspace">
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Header Bar */}
        <WorkspaceHeader
          title="Offline Gradient & Optimizer-State Workbench"
          icon={<Activity className="w-4 h-4 text-[#06B6D4]" aria-hidden="true" />}
          subtitle={
            <>
              Inspect, clip, mask, and apply pre-computed saved gradients offline (
              <span className="font-mono text-[#E2E8F0]">W&apos; = W - η·G</span>). Zero live training or autograd.
            </>
          }
          history={{
            journalCount,
            redoCount,
            onUndo,
            onRedo,
          }}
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
                data-testid="gradients-header-demo-btn"
                onClick={isMicroLlamaCompatible ? onAttachDemoGradients : requestPairedDemoSwitch}
                className="px-3 py-1.5 rounded bg-[#06B6D4]/20 hover:bg-[#06B6D4]/30 border border-[#06B6D4]/50 text-[#22D3EE] text-xs font-medium cursor-pointer"
              >
                {isMicroLlamaCompatible ? 'Load MicroLlama-4L Demo Gradients' : 'Load MicroLlama-4L Demo Pair'}
              </button>
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] text-xs font-medium flex items-center gap-1.5 cursor-pointer"
              >
                <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                Attach .safetensors / .npy
              </button>
              {gradModel && (
                <button
                  type="button"
                  onClick={triggerDownloadGrads}
                  className="px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-border-subtle text-[#E2E8F0] text-xs font-medium flex items-center gap-1.5 cursor-pointer"
                >
                  <ArrowDownToLine className="w-3.5 h-3.5" aria-hidden="true" />
                  Save Patched Grads
                </button>
              )}
            </>
          }
        />

        {confirmPairedSwitch && journalCount > 0 && (
          <UnsavedSwitchConfirmBanner
            activeFileName={model.fileName}
            journalCount={journalCount}
            testIdPrefix="gradients"
            onCancel={() => setConfirmPairedSwitch(false)}
            onConfirm={() => {
              setConfirmPairedSwitch(false);
              onLoadPairedDemo();
            }}
          />
        )}

        {!gradModel ? (
          <div className="bg-[#0E131D] border border-border-subtle rounded-md p-8 text-center space-y-3">
            <h2 className="text-sm font-medium text-[#F8FAFC]">No Saved Gradient Archive Attached</h2>
            <p className="text-xs text-[#94A3B8] max-w-lg mx-auto">
              {isMicroLlamaCompatible ? (
                <>
                  Attach a saved PyTorch / SafeTensors gradient dump or NumPy <span className="font-mono">.npy</span> tensor to inspect per-layer gradient norms, clip outliers, visualize <span className="font-mono">-η·G</span> in 3D, and commit an offline step directly to your copy-on-write weight overlay.
                </>
              ) : (
                <>
                  The built-in demo gradient archive (<span className="font-mono text-[#E2E8F0]">MicroLlama-4L.grad.safetensors</span>) pairs with{' '}
                  <span className="font-mono text-[#E2E8F0]">MicroLlama-4L.gguf</span> and does not match{' '}
                  <span className="font-mono text-[#E2E8F0]">{model.fileName}</span>. Switch to the paired demo or attach a local gradient dump for this checkpoint.
                </>
              )}
            </p>
            <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
              <button
                type="button"
                data-testid="gradients-empty-demo-btn"
                onClick={isMicroLlamaCompatible ? onAttachDemoGradients : requestPairedDemoSwitch}
                className="px-4 py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold cursor-pointer"
              >
                {isMicroLlamaCompatible
                  ? 'Attach MicroLlama-4L.grad.safetensors'
                  : 'Switch to MicroLlama-4L + Demo Gradients'}
              </button>
              {!isMicroLlamaCompatible && (
                <button
                  type="button"
                  onClick={() => fileRef.current?.click()}
                  className="px-3.5 py-2 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] text-xs font-medium flex items-center gap-1.5 cursor-pointer"
                >
                  <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                  Attach Local .safetensors / .npy
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            {pairing === 'mismatch' && (
              <p role="alert" className="text-sm text-[#FDA4AF]">
                Capture mismatch. Open state.safetensors and attach gradients.safetensors from the same run.
              </p>
            )}
            {matchedCount === 0 && (
              <ZeroMatchDemoBanner
                testIdPrefix="gradients"
                buttonLabel="Switch to MicroLlama-4L + Demo Gradients"
                onSwitch={requestPairedDemoSwitch}
                message={
                  <>
                    <strong className="text-[#F8FAFC]">0 of {matchedRows.length} gradient tensors</strong> in{' '}
                    <span className="font-mono text-[#F8FAFC]">{gradModel.fileName}</span> match{' '}
                    <span className="font-mono text-[#F8FAFC]">{model.fileName}</span>.
                  </>
                }
              />
            )}
            {/* Gradient Health Diagnostics Bar */}
            <div
              data-testid="gradient-health-bar"
              className="grid grid-cols-2 md:grid-cols-4 gap-2.5 bg-[#0E131D] border border-border-subtle rounded-md p-3 font-mono"
            >
              <div>
                <div className="text-[10px] text-text-muted uppercase">Global ‖G‖₂</div>
                <div className="text-sm font-semibold text-[#22D3EE] tabular-nums mt-0.5">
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
                      ?'text-[#FDA4AF]'
                      : gradHealth.updateRatioPct > 10
                        ? 'text-[#FDE68A]'
                        : 'text-[#34D399]'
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
                    gradHealth.explodingCount > 0 ?'text-[#FDA4AF]' : 'text-[#E2E8F0]'
                  }`}
                >
                  {gradHealth.explodingCount} layers
                </div>
              </div>
              <div>
                <div className="text-[10px] text-text-muted uppercase">Vanishing (&lt;1e-4)</div>
                <div
                  className={`text-sm font-semibold tabular-nums mt-0.5 ${
                    gradHealth.vanishingCount > 0 ?'text-[#FDE68A]' : 'text-[#E2E8F0]'
                  }`}
                >
                  {gradHealth.vanishingCount} layers
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* Matched Gradient Tensors Table */}
            <div className="lg:col-span-2 bg-[#0E131D] border border-border-subtle rounded-md overflow-hidden">
              <div className="px-3.5 py-2.5 border-b border-border-subtle flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
                <div className="flex items-center gap-2 min-w-0">
                  <h2 className="text-[#F8FAFC] font-medium font-mono truncate">{gradModel.fileName}</h2>
                  <span className="text-[#94A3B8] shrink-0">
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
                      className="w-36 bg-[#07090E] border border-control-border hover:border-control-border-hover rounded pl-6 pr-2 py-1 text-[11px] text-[#F8FAFC] placeholder:text-text-muted focus:border-[#06B6D4]"
                    />
                  </div>
                  <select
                    aria-label="Sort gradient tensors"
                    value={sortBy}
                    onChange={(e) => setSortBy(e.target.value as 'l2_desc' | 'max_desc' | 'name')}
                    className="bg-[#07090E] border border-control-border hover:border-control-border-hover rounded px-1.5 py-1 text-[11px] text-[#CBD5E1]"
                  >
                    <option value="l2_desc">‖G‖₂ ↓</option>
                    <option value="max_desc">Max |G| ↓</option>
                    <option value="name">Name</option>
                  </select>
                </div>
              </div>
              <div className="max-h-[460px] overflow-y-auto">
                <table className="w-full text-left text-[11px] font-mono tabular-nums">
                  <thead className="bg-[#141B29] text-[#94A3B8] sticky top-0">
                    <tr>
                      <th className="px-3 py-2 font-medium">Tensor</th>
                      <th className="px-3 py-2 font-medium">Shape</th>
                      <th className="px-3 py-2 font-medium">‖G‖₂</th>
                      <th className="px-3 py-2 font-medium">Max |G|</th>
                      <th className="px-3 py-2 font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1E293B]">
                    {visibleRows.map((row) => {
                      const isSelected = row.name === activeName;
                      return (
                        <SelectableTableRow
                          key={row.name}
                          selected={isSelected}
                          onSelect={() => setSelectedName(row.name)}
                          className={`cursor-pointer ${
                            isSelected
                              ? 'bg-[#06B6D4]/15 text-[#F8FAFC]'
                              : 'hover:bg-[#141B29] text-[#CBD5E1]'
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
                          <td className="px-3 py-2 text-[#94A3B8]">[{row.shape.join('×')}]</td>
                          <td className="px-3 py-2 text-[#22D3EE]">{formatNumber(row.gL2, 4)}</td>
                          <td className={`px-3 py-2 ${row.gMax > 1.0 ? 'text-[#FDA4AF]' : ''}`}>
                            {formatNumber(row.gMax, 4)}
                          </td>
                          <td className="px-3 py-2">
                            {row.edited ? (
                              <div className="flex items-center gap-2">
                                <span className="text-[#F59E0B]">Patched</span>
                                <button
                                  type="button"
                                  data-testid={`revert-gradient-${row.name}`}
                                  aria-label={`Revert gradient ${row.name}`}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    onRevertGradientTensor(row.name);
                                  }}
                                  className="px-1.5 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#F59E0B]/40 text-[10px] text-[#FDE68A] hover:text-[#FBBF24] flex items-center gap-1 cursor-pointer"
                                >
                                  <RotateCcw className="w-2.5 h-2.5" aria-hidden="true" />
                                  Revert Gradient
                                </button>
                              </div>
                            ) : row.matched ? (
                              <span className="text-[#10B981]">Matched</span>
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
                <div className="bg-[#0E131D] border border-border-subtle rounded-md p-3.5 space-y-3">
                  <div>
                    <h2 className="text-xs font-mono font-semibold text-[#F8FAFC] truncate">{activeRow.name}</h2>
                    <div className="text-[11px] font-mono text-[#94A3B8] mt-0.5 tabular-nums">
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
                        className="py-1.5 px-2 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[11px] font-mono text-[#22D3EE] flex items-center justify-center gap-1"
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
                        className="py-1.5 px-2 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[11px] font-mono text-[#F59E0B] flex items-center justify-center gap-1"
                      >
                        <Mountain className="w-3.5 h-3.5" />
                        3D Step Δ
                      </button>
                    </div>
                  )}

                  {activeRow.canReview && (
                    <div className="space-y-2 border-t border-border-subtle pt-3" data-testid="weight-review">
                      <h3 className="text-xs font-semibold text-[#F8FAFC]">Weights to inspect</h3>
                      <p className="text-xs text-[#CBD5E1]">
                        Largest absolute {activeRow.edited ? 'edited' : 'saved'} gradients in this tensor.
                        {' '}{pairing === 'paired' ? 'Capture IDs match.' : 'Check that both files came from the same run.'}
                        {' '}Opening a cell changes no weights.
                      </p>
                      {reviewCells.length === 0 && (
                        <p className="text-xs text-[#CBD5E1]">Requires a complete, finite gradient with a nonzero value.</p>
                      )}
                      {reviewCells.map(cell => (
                        <button
                          key={cell.outerIndex + '/' + cell.row + '/' + cell.col}
                          type="button"
                          className="flex w-full flex-wrap justify-between gap-1 rounded border border-slate-600 bg-[#141B29] px-2 py-2 text-left font-mono text-xs text-[#E2E8F0] hover:border-cyan-400 focus-visible:outline-2 focus-visible:outline-white"
                          onClick={() => onReviewWeight(activeRow.name, cell)}
                        >
                          <span>Outer {cell.outerIndex} · Row {cell.row} · Col {cell.col}</span>
                          <span className="text-[#67E8F9]">G {cell.gradient.toPrecision(4)} → Grid</span>
                        </button>
                      ))}
                    </div>
                  )}

                  {/* Gradient Surgical Ops */}
                  <div className="space-y-2 pt-2 border-t border-border-subtle">
                    <h3 className="text-[11px] font-mono text-[#94A3B8]">Edit Saved Gradient</h3>
                    <div className="flex gap-1.5">
                      <input
                        type="number"
                        step="0.05"
                        value={clipLimit}
                        onChange={(e) => setClipLimit(e.target.value)}
                        aria-label="Gradient clip limit"
                        className="w-20 bg-[#07090E] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-[#F8FAFC]"
                      />
                      <button
                        type="button"
                        onClick={() => handleEditActiveGradient({ kind: 'clip', limit: Number(clipLimit) || 0.2 })}
                        className="flex-1 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-mono text-[#E2E8F0]"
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
                        className="w-20 bg-[#07090E] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-[#F8FAFC]"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          handleEditActiveGradient({ kind: 'mask_below', threshold: Number(maskThresh) || 0.02 })
                        }
                        className="flex-1 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-mono text-[#E2E8F0]"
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
                        className="w-20 bg-[#07090E] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-[#F8FAFC]"
                      />
                      <button
                        type="button"
                        onClick={() => handleEditActiveGradient({ kind: 'scale', factor: Number(scaleFactor) || 1 })}
                        className="flex-1 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-mono text-[#E2E8F0]"
                      >
                        Scale G
                      </button>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleEditActiveGradient({ kind: 'zero' })}
                      className="w-full py-1.5 rounded bg-[#F43F5E]/12 hover:bg-[#F43F5E]/22 border border-[#F43F5E]/40 text-xs font-mono text-[#FDA4AF] flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <ZapOff className="w-3.5 h-3.5" aria-hidden="true" />
                      Zero Out Gradient Tensor (G → 0)
                    </button>
                    {activeRow.edited && (
                      <button
                        type="button"
                        data-testid="revert-active-gradient-btn"
                        onClick={() => onRevertGradientTensor(activeRow.name)}
                        className="w-full py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#F59E0B]/40 text-xs font-mono text-[#FDE68A] flex items-center justify-center gap-1.5 cursor-pointer"
                      >
                        <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                        Revert Gradient to Saved Archive
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Offline Gradient Step Card */}
              <div className="bg-[#0E131D] border border-border-subtle rounded-md p-3.5 space-y-3">
                <h2 className="text-xs font-semibold text-[#F8FAFC]">Offline Step Preview & Commit</h2>
                <label className="block text-[11px] font-mono space-y-1">
                  <span className="text-[#94A3B8]">Step Size / Learning Rate (η)</span>
                  <input
                    type="number"
                    step="0.01"
                    value={lr}
                    onChange={(e) => setLr(e.target.value)}
                    className="w-full bg-[#07090E] border border-control-border hover:border-control-border-hover rounded px-2.5 py-1.5 text-xs text-[#F8FAFC]"
                  />
                </label>

                <div className="space-y-1.5">
                  <button
                    type="button"
                    disabled={!activeRow?.matched || model.isReadOnly}
                    onClick={() => activeRow && onCommitOfflineStep([activeRow.name], Number(lr) || 0.05)}
                    className="w-full py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold flex items-center justify-center gap-1.5 disabled:opacity-40"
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
                    className="w-full py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] text-xs font-medium disabled:opacity-40"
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
