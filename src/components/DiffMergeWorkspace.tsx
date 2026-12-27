import React, { useEffect, useMemo, useRef, useState } from 'react';
import { GitCompareArrows, Layers, Search, Upload } from 'lucide-react';
import { ColormapName, formatNumber, sampleColormap, valueToNormalized } from '../core/colormaps';
import { getMatrixDims, UnifiedModel } from '../core/types';
import { computeModelDiffSummary, computePairwiseDiff, MergeMethod } from '../core/weightMath';
import { WorkspaceHeader } from './WorkspaceHeader';
import { SelectableRowTrigger, SelectableTableRow } from './a11y/SelectableTableRow';

interface DiffMergeWorkspaceProps {
  modelA: UnifiedModel;
  modelB: UnifiedModel | null;
  colormap: ColormapName;
  getFloatsA: (name: string) => Float32Array;
  getFloatsB: (name: string) => Float32Array;
  onLoadDemoB: () => void;
  onLoadLocalB: (file: File) => void;
  onApplyMerge: (tensorNames: string[], method: MergeMethod, alpha: number) => void;
}

export const DiffMergeWorkspace: React.FC<DiffMergeWorkspaceProps> = ({
  modelA,
  modelB,
  colormap,
  getFloatsA,
  getFloatsB,
  onLoadDemoB,
  onLoadLocalB,
  onApplyMerge,
}) => {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const diffCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [selectedName, setSelectedName] = useState<string>('');
  const [search, setSearch] = useState<string>('');
  const [sortBy, setSortBy] = useState<'cosine_asc' | 'max_desc' | 'name'>('cosine_asc');
  const [method, setMethod] = useState<MergeMethod>('slerp');
  const [alpha, setAlpha] = useState(0.5);

  const summary = useMemo(() => {
    if (!modelB) return [];
    return computeModelDiffSummary(modelA, modelB, getFloatsA, getFloatsB);
  }, [modelA, modelB, getFloatsA, getFloatsB]);

  const divergenceOverview = useMemo(() => {
    if (summary.length === 0) return null;
    let cosSum = 0;
    let mostDiverged = summary[0];
    let driftedCount = 0;
    for (const s of summary) {
      cosSum += s.cosineSimilarity;
      if (s.cosineSimilarity < mostDiverged.cosineSimilarity) mostDiverged = s;
      if (s.cosineSimilarity < 0.97) driftedCount++;
    }
    const meanCos = cosSum / summary.length;
    const verdict =
      meanCos < 0.92 ? 'High Divergence' : meanCos < 0.985 ? 'Moderate Drift' : 'Closely Aligned';
    return { meanCos, mostDiverged, driftedCount, verdict };
  }, [summary]);

  const visibleSummary = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = q ? summary.filter((s) => s.name.toLowerCase().includes(q)) : [...summary];
    if (sortBy === 'cosine_asc') list.sort((a, b) => a.cosineSimilarity - b.cosineSimilarity);
    else if (sortBy === 'max_desc') list.sort((a, b) => b.maxAbsDiff - a.maxAbsDiff);
    else list.sort((a, b) => a.name.localeCompare(b.name));
    return list;
  }, [summary, search, sortBy]);

  const matched = summary;
  const activeName = selectedName || visibleSummary[0]?.name || matched[0]?.name || '';
  const activeEntry = summary.find((s) => s.name === activeName) ?? null;

  const activeTensorA = modelA.tensors.find((t) => t.name === activeName) ?? null;

  // Render element-wise B - A difference heatmap onto canvas
  useEffect(() => {
    const canvas = diffCanvasRef.current;
    if (!canvas || !modelB || !activeTensorA || !activeEntry) return;

    const a = getFloatsA(activeTensorA.name);
    const b = getFloatsB(activeTensorA.name);
    const diff = computePairwiseDiff(a, b);
    const { rows, cols } = getMatrixDims(activeTensorA.logicalShape);

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const maxDim = 256;
    const drawW = Math.max(1, Math.min(cols, maxDim));
    const drawH = Math.max(1, Math.min(rows, maxDim));
    canvas.width = drawW;
    canvas.height = drawH;

    const img = ctx.createImageData(drawW, drawH);
    const maxAbs = Math.max(1e-6, diff.maxAbsDiff);
    for (let y = 0; y < drawH; y++) {
      const r = Math.min(rows - 1, Math.floor((y / drawH) * rows));
      for (let x = 0; x < drawW; x++) {
        const c = Math.min(cols - 1, Math.floor((x / drawW) * cols));
        const idx = r * cols + c;
        const d = diff.diffArray[idx] ?? 0;
        const norm = valueToNormalized(d, -maxAbs, maxAbs, true);
        const rgb = sampleColormap(norm, colormap);
        const p = (y * drawW + x) * 4;
        img.data[p] = rgb.r;
        img.data[p + 1] = rgb.g;
        img.data[p + 2] = rgb.b;
        img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [modelB, activeTensorA, activeEntry, getFloatsA, getFloatsB, colormap]);

  return (
    <div className="flex-1 h-full overflow-y-auto bg-obsidian p-5" data-testid="diff-merge-workspace">
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Header */}
        <WorkspaceHeader
          title="Two-Model Weight Diff & Merge Studio"
          icon={<GitCompareArrows className="w-4 h-4 text-accent-cyan" aria-hidden="true" />}
          subtitle={
            <>
              Compare Model A (<span className="font-mono text-text-primary">{modelA.fileName}</span>) against a fine-tuned or quantized Model B, inspect element-wise <span className="font-mono">B - A</span> deltas, and blend via LERP, SLERP, Task Arithmetic, or TIES-Sign.
            </>
          }
          actions={
            <>
              <input
                ref={fileRef}
                type="file"
                accept=".gguf,.safetensors,.onnx,.npy"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onLoadLocalB(f);
                  e.target.value = '';
                }}
              />
              <button
                type="button"
                onClick={onLoadDemoB}
                className="px-3 py-1.5 rounded bg-accent-cyan/20 hover:bg-accent-cyan/30 border border-accent-cyan/50 text-accent-cyan-bright text-xs font-medium"
              >
                Load MicroLlama-4L-Instruct (B)
              </button>
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="px-3 py-1.5 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-text-primary text-xs font-medium flex items-center gap-1.5"
              >
                <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                Open Model B
              </button>
            </>
          }
        />

        {!modelB ? (
          <div className="bg-surface border border-border-subtle rounded-md p-8 text-center space-y-3">
            <h2 className="text-sm font-medium text-text-bright">Load Model B to Compare & Merge</h2>
            <p className="text-xs text-text-muted max-w-lg mx-auto">
              Pair the active model with a fine-tuned variant or a local checkpoint file to compute per-tensor cosine similarity, L2 divergence, and interactive SLERP / LERP weight merges.
            </p>
            <button
              type="button"
              onClick={onLoadDemoB}
              className="px-4 py-2 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold"
            >
              Load MicroLlama-4L-Instruct.gguf
            </button>
          </div>
        ) : (
          <div className="space-y-4">
            {/* Model Divergence Summary Strip */}
            {divergenceOverview && (
              <div
                data-testid="diff-divergence-summary"
                className="grid grid-cols-2 md:grid-cols-4 gap-2.5 bg-surface border border-border-subtle rounded-md p-3 font-mono"
              >
                <div>
                  <div className="text-[10px] text-text-muted uppercase">Mean Cosine Sim</div>
                  <div
                    className={`text-sm font-semibold tabular-nums mt-0.5 ${
                      divergenceOverview.meanCos < 0.92
                        ?'text-status-hazard-soft'
                        : divergenceOverview.meanCos < 0.985
                          ? 'text-accent-amber-soft'
                          : 'text-status-nominal-bright'
                    }`}
                  >
                    {divergenceOverview.meanCos.toFixed(5)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-text-muted uppercase">Alignment Verdict</div>
                  <div className="text-sm font-semibold text-text-bright mt-0.5">{divergenceOverview.verdict}</div>
                </div>
                <div>
                  <div className="text-[10px] text-text-muted uppercase">Drifted (&lt;0.97)</div>
                  <div className="text-sm font-semibold text-accent-amber tabular-nums mt-0.5">
                    {divergenceOverview.driftedCount} / {summary.length}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="text-[10px] text-text-muted uppercase">Most Diverged</div>
                  <button
                    type="button"
                    onClick={() => setSelectedName(divergenceOverview.mostDiverged.name)}
                    className="text-xs font-semibold text-accent-cyan-bright hover:underline truncate block max-w-full mt-0.5 cursor-pointer"
                    title={`Jump to ${divergenceOverview.mostDiverged.name}`}
                  >
                    {divergenceOverview.mostDiverged.name}
                  </button>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* Per-tensor Cosine / L2 Diff Table */}
            <div className="lg:col-span-2 bg-surface border border-border-subtle rounded-md overflow-hidden">
              <div className="px-3.5 py-2.5 border-b border-border-subtle flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
                <div className="flex items-center gap-2 min-w-0">
                  <h2 className="text-text-bright font-medium font-mono truncate">
                    Model B: {modelB.fileName}
                  </h2>
                  <span className="text-text-muted shrink-0">({matched.length} matched)</span>
                </div>
                <div className="flex items-center gap-1.5">
                  <div className="relative">
                    <Search className="w-3 h-3 text-text-muted absolute left-2 top-1/2 -translate-y-1/2" aria-hidden="true" />
                    <input
                      type="text"
                      value={search}
                      onChange={(e) => setSearch(e.target.value)}
                      placeholder="Filter tensor..."
                      aria-label="Filter diff tensors"
                      className="w-36 bg-obsidian border border-control-border hover:border-control-border-hover rounded pl-6 pr-2 py-1 text-[11px] text-text-bright placeholder:text-text-muted focus:border-accent-cyan"
                    />
                  </div>
                  <select
                    aria-label="Sort diff tensors"
                    value={sortBy}
                    onChange={(e) => setSortBy(e.target.value as 'cosine_asc' | 'max_desc' | 'name')}
                    className="bg-obsidian border border-control-border hover:border-control-border-hover rounded px-1.5 py-1 text-[11px] text-text-on-tint"
                  >
                    <option value="cosine_asc">Lowest Cos</option>
                    <option value="max_desc">Max |Δ| ↓</option>
                    <option value="name">Name</option>
                  </select>
                </div>
              </div>
              <div className="max-h-[460px] overflow-y-auto">
                <table className="w-full text-left text-[11px] font-mono tabular-nums">
                  <thead className="bg-surface-elevated text-text-muted sticky top-0">
                    <tr>
                      <th className="px-3 py-2 font-medium">Tensor</th>
                      <th className="px-3 py-2 font-medium">Cosine Sim</th>
                      <th className="px-3 py-2 font-medium">‖B - A‖₂</th>
                      <th className="px-3 py-2 font-medium">Max |Δ|</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-subtle">
                    {visibleSummary.map((row) => {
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
                          <td className="px-3 py-2 max-w-[230px]">
                            <SelectableRowTrigger
                              selected={isSelected}
                              onSelect={() => setSelectedName(row.name)}
                              className="truncate block"
                              aria-label={`Select diff tensor ${row.name}`}
                            >
                              {row.name}
                            </SelectableRowTrigger>
                          </td>
                          <td
                            className={`px-3 py-2 ${
                              row.cosineSimilarity < 0.97 ? 'text-accent-amber' : 'text-status-nominal'
                            }`}
                          >
                            {row.cosineSimilarity.toFixed(5)}
                          </td>
                          <td className="px-3 py-2 text-accent-cyan-bright">
                            {formatNumber(row.l2Delta, 4)}
                          </td>
                          <td className="px-3 py-2">
                            {formatNumber(row.maxAbsDiff, 4)}
                          </td>
                        </SelectableTableRow>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Difference Heatmap & Merge Panel */}
            <div className="space-y-4">
              {activeEntry && (
                <div className="bg-surface border border-border-subtle rounded-md p-3.5 space-y-2.5">
                  <div className="flex items-center justify-between text-xs font-mono">
                    <h2 className="text-text-bright font-medium font-mono truncate">{activeEntry.name}</h2>
                    <span className="text-text-muted text-[10px]">B - A Delta</span>
                  </div>
                  <div className="bg-obsidian border border-border-subtle rounded p-2 flex items-center justify-center">
                    <canvas
                      ref={diffCanvasRef}
                      role="img"
                      aria-label={`Difference heatmap for ${activeEntry.name} (Model B minus Model A): cosine similarity ${activeEntry.cosineSimilarity.toFixed(5)}, L2 delta ${formatNumber(activeEntry.l2Delta, 4)}, max absolute delta ${formatNumber(activeEntry.maxAbsDiff, 4)}`}
                      className="w-full h-40 object-contain"
                      style={{ imageRendering: 'pixelated' }}
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[11px] font-mono tabular-nums text-text-muted">
                    <div>Cosine: <span className="text-text-bright">{activeEntry.cosineSimilarity.toFixed(5)}</span></div>
                    <div>Max |Δ|: <span className="text-accent-amber">{formatNumber(activeEntry.maxAbsDiff, 4)}</span></div>
                  </div>
                </div>
              )}

              <div className="bg-surface border border-border-subtle rounded-md p-3.5 space-y-3">
                <h2 className="flex items-center gap-1.5 text-xs font-semibold text-text-bright">
                  <Layers className="w-3.5 h-3.5 text-accent-cyan" aria-hidden="true" />
                  Merge Configuration
                </h2>

                <label className="block text-[11px] font-mono space-y-1">
                  <span className="text-text-muted">Interpolation Method</span>
                  <select
                    value={method}
                    onChange={(e) => setMethod(e.target.value as MergeMethod)}
                    className="w-full bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2 py-1.5 text-xs text-text-bright"
                  >
                    <option value="slerp">SLERP (Spherical Linear)</option>
                    <option value="lerp">LERP ((1-α)A + αB)</option>
                    <option value="task_arithmetic">Task Arithmetic (A + α(B - A))</option>
                    <option value="ties">TIES-Sign Consensus (Trim 20% + Sign Elect)</option>
                  </select>
                </label>

                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] font-mono">
                    <span className="text-text-muted">Blend Ratio (α)</span>
                    <span className="text-accent-cyan-bright tabular-nums">{alpha.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={alpha}
                    onChange={(e) => setAlpha(Number(e.target.value))}
                    className="w-full accent-accent-cyan"
                    aria-label="Merge blend ratio alpha"
                  />
                </div>

                <div className="space-y-1.5 pt-1">
                  <button
                    type="button"
                    disabled={!activeEntry || modelA.isReadOnly}
                    onClick={() => activeEntry && onApplyMerge([activeEntry.name], method, alpha)}
                    className="w-full py-2 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold disabled:opacity-40"
                  >
                    Merge Active Tensor
                  </button>
                  <button
                    type="button"
                    disabled={matched.length === 0 || modelA.isReadOnly}
                    onClick={() => onApplyMerge(matched.map((m) => m.name), method, alpha)}
                    className="w-full py-1.5 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-text-primary text-xs font-medium disabled:opacity-40"
                  >
                    Merge All Matched ({matched.length})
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
