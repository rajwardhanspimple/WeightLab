import React, { useEffect, useMemo, useRef, useState } from 'react';
import { GitCompareArrows, Layers, Upload } from 'lucide-react';
import { ColormapName, formatNumber, sampleColormap, valueToNormalized } from '../core/colormaps';
import { getMatrixDims, UnifiedModel } from '../core/types';
import { computeModelDiffSummary, computePairwiseDiff, MergeMethod } from '../core/weightMath';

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
  const [method, setMethod] = useState<MergeMethod>('slerp');
  const [alpha, setAlpha] = useState(0.5);

  const summary = useMemo(() => {
    if (!modelB) return [];
    return computeModelDiffSummary(modelA, modelB, getFloatsA, getFloatsB);
  }, [modelA, modelB, getFloatsA, getFloatsB]);

  const matched = summary;
  const activeName = selectedName || matched[0]?.name || '';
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
    canvas.width = Math.max(1, cols);
    canvas.height = Math.max(1, rows);

    const img = ctx.createImageData(cols, rows);
    const maxAbs = Math.max(1e-6, diff.maxAbsDiff);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const d = diff.diffArray[idx] ?? 0;
        const norm = valueToNormalized(d, -maxAbs, maxAbs, true);
        const rgb = sampleColormap(norm, colormap);
        const p = idx * 4;
        img.data[p] = rgb.r;
        img.data[p + 1] = rgb.g;
        img.data[p + 2] = rgb.b;
        img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [modelB, activeTensorA, activeEntry, getFloatsA, getFloatsB, colormap]);

  return (
    <div className="flex-1 h-full overflow-y-auto bg-[#07090E] p-5" data-testid="diff-merge-workspace">
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-[#1E293B]">
          <div>
            <h2 className="text-base font-semibold text-[#F8FAFC] font-display flex items-center gap-2">
              <GitCompareArrows className="w-4 h-4 text-[#06B6D4]" />
              Two-Model Weight Diff & Merge Studio
            </h2>
            <p className="text-xs text-[#94A3B8] mt-0.5">
              Compare Model A (<span className="font-mono text-[#E2E8F0]">{modelA.fileName}</span>) against a fine-tuned or quantized Model B, inspect element-wise <span className="font-mono">B - A</span> deltas, and blend via LERP, SLERP, or Task Arithmetic.
            </p>
          </div>

          <div className="flex items-center gap-2">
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
              className="px-3 py-1.5 rounded bg-[#06B6D4]/20 hover:bg-[#06B6D4]/30 border border-[#06B6D4]/50 text-[#22D3EE] text-xs font-medium"
            >
              Load MicroLlama-4L-Instruct (B)
            </button>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[#E2E8F0] text-xs font-medium flex items-center gap-1.5"
            >
              <Upload className="w-3.5 h-3.5" />
              Open Model B
            </button>
          </div>
        </div>

        {!modelB ? (
          <div className="bg-[#0E131D] border border-[#1E293B] rounded-md p-8 text-center space-y-3">
            <div className="text-sm font-medium text-[#F8FAFC]">Load Model B to Compare & Merge</div>
            <p className="text-xs text-[#94A3B8] max-w-lg mx-auto">
              Pair the active model with a fine-tuned variant or a local checkpoint file to compute per-tensor cosine similarity, L2 divergence, and interactive SLERP / LERP weight merges.
            </p>
            <button
              type="button"
              onClick={onLoadDemoB}
              className="px-4 py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold"
            >
              Load MicroLlama-4L-Instruct.gguf
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* Per-tensor Cosine / L2 Diff Table */}
            <div className="lg:col-span-2 bg-[#0E131D] border border-[#1E293B] rounded-md overflow-hidden">
              <div className="px-3.5 py-2.5 border-b border-[#1E293B] flex items-center justify-between text-xs font-mono">
                <span className="text-[#F8FAFC] font-medium">
                  Model B: {modelB.fileName}
                </span>
                <span className="text-[#94A3B8]">
                  {matched.length} shape-matched tensors
                </span>
              </div>
              <div className="max-h-[460px] overflow-y-auto">
                <table className="w-full text-left text-[11px] font-mono tabular-nums">
                  <thead className="bg-[#141B29] text-[#94A3B8] sticky top-0">
                    <tr>
                      <th className="px-3 py-2 font-medium">Tensor</th>
                      <th className="px-3 py-2 font-medium">Cosine Sim</th>
                      <th className="px-3 py-2 font-medium">‖B - A‖₂</th>
                      <th className="px-3 py-2 font-medium">Max |Δ|</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1E293B]">
                    {summary.map((row) => (
                      <tr
                        key={row.name}
                        onClick={() => setSelectedName(row.name)}
                        className={`cursor-pointer ${
                          row.name === activeName
                            ? 'bg-[#06B6D4]/15 text-[#F8FAFC]'
                            : 'hover:bg-[#141B29] text-[#CBD5E1]'
                        }`}
                      >
                        <td className="px-3 py-2 truncate max-w-[230px]">{row.name}</td>
                        <td
                          className={`px-3 py-2 ${
                            row.cosineSimilarity < 0.97 ? 'text-[#F59E0B]' : 'text-[#10B981]'
                          }`}
                        >
                          {row.cosineSimilarity.toFixed(5)}
                        </td>
                        <td className="px-3 py-2 text-[#22D3EE]">
                          {formatNumber(row.l2Delta, 4)}
                        </td>
                        <td className="px-3 py-2">
                          {formatNumber(row.maxAbsDiff, 4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Difference Heatmap & Merge Panel */}
            <div className="space-y-4">
              {activeEntry && (
                <div className="bg-[#0E131D] border border-[#1E293B] rounded-md p-3.5 space-y-2.5">
                  <div className="flex items-center justify-between text-xs font-mono">
                    <span className="text-[#F8FAFC] font-medium truncate">{activeEntry.name}</span>
                    <span className="text-[#94A3B8] text-[10px]">B - A Delta</span>
                  </div>
                  <div className="bg-[#07090E] border border-[#1E293B] rounded p-2 flex items-center justify-center">
                    <canvas
                      ref={diffCanvasRef}
                      className="w-full h-40 object-contain"
                      style={{ imageRendering: 'pixelated' }}
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[11px] font-mono tabular-nums text-[#94A3B8]">
                    <div>Cosine: <span className="text-[#F8FAFC]">{activeEntry.cosineSimilarity.toFixed(5)}</span></div>
                    <div>Max |Δ|: <span className="text-[#F59E0B]">{formatNumber(activeEntry.maxAbsDiff, 4)}</span></div>
                  </div>
                </div>
              )}

              <div className="bg-[#0E131D] border border-[#1E293B] rounded-md p-3.5 space-y-3">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-[#F8FAFC]">
                  <Layers className="w-3.5 h-3.5 text-[#06B6D4]" />
                  Merge Configuration
                </div>

                <label className="block text-[11px] font-mono space-y-1">
                  <span className="text-[#94A3B8]">Interpolation Method</span>
                  <select
                    value={method}
                    onChange={(e) => setMethod(e.target.value as MergeMethod)}
                    className="w-full bg-[#07090E] border border-[#1E293B] rounded px-2 py-1.5 text-xs text-[#F8FAFC]"
                  >
                    <option value="slerp">SLERP (Spherical Linear)</option>
                    <option value="lerp">LERP ((1-α)A + αB)</option>
                    <option value="task_arithmetic">Task Arithmetic (A + α(B - A))</option>
                  </select>
                </label>

                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] font-mono">
                    <span className="text-[#94A3B8]">Blend Ratio (α)</span>
                    <span className="text-[#22D3EE] tabular-nums">{alpha.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={alpha}
                    onChange={(e) => setAlpha(Number(e.target.value))}
                    className="w-full accent-[#06B6D4]"
                    aria-label="Merge blend ratio alpha"
                  />
                </div>

                <div className="space-y-1.5 pt-1">
                  <button
                    type="button"
                    disabled={!activeEntry || modelA.isReadOnly}
                    onClick={() => activeEntry && onApplyMerge([activeEntry.name], method, alpha)}
                    className="w-full py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold disabled:opacity-40"
                  >
                    Merge Active Tensor
                  </button>
                  <button
                    type="button"
                    disabled={matched.length === 0 || modelA.isReadOnly}
                    onClick={() => onApplyMerge(matched.map((m) => m.name), method, alpha)}
                    className="w-full py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[#E2E8F0] text-xs font-medium disabled:opacity-40"
                  >
                    Merge All Matched ({matched.length})
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
