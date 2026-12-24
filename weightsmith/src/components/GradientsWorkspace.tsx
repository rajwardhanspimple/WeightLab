import React, { useMemo, useRef, useState } from 'react';
import { ArrowDownToLine, Activity, Mountain, Play, Upload } from 'lucide-react';
import { formatNumber } from '../core/colormaps';
import { UnifiedModel } from '../core/types';
import { GradientOpSpec } from '../core/weightMath';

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
  onInspectIn3D: (tensorName: string, source: 'gradients' | 'delta') => void;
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
}) => {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [selectedName, setSelectedName] = useState<string>('');
  const [lr, setLr] = useState('0.05');
  const [clipLimit, setClipLimit] = useState('0.2');
  const [maskThresh, setMaskThresh] = useState('0.02');
  const [scaleFactor, setScaleFactor] = useState('0.5');

  const matchedRows = useMemo(() => {
    if (!gradModel) return [];
    return gradModel.tensors.map((gt) => {
      const weightMatch = model.tensors.find((wt) => wt.name === gt.name && wt.elementCount === gt.elementCount);
      const gFloats = getGradientFloats(gt.name) ?? new Float32Array(0);
      const wFloats = weightMatch ? getResolvedFloats(weightMatch.name) : null;
      const gStats = vectorNorms(gFloats);
      const wStats = wFloats ? vectorNorms(wFloats) : null;
      return {
        name: gt.name,
        shape: gt.logicalShape,
        matched: Boolean(weightMatch),
        edited: gradOverlays.has(gt.name),
        gL2: gStats.l2,
        gMax: gStats.maxAbs,
        wRms: wStats?.rms ?? 0,
      };
    });
  }, [model, gradModel, gradOverlays, getGradientFloats, getResolvedFloats]);

  const activeName = selectedName || matchedRows[0]?.name || '';
  const activeRow = matchedRows.find((r) => r.name === activeName) ?? null;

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
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex-1 h-full overflow-y-auto bg-[#07090E] p-5" data-testid="gradients-workspace">
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Header Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-[#1E293B]">
          <div>
            <h2 className="text-base font-semibold text-[#F8FAFC] font-display flex items-center gap-2">
              <Activity className="w-4 h-4 text-[#06B6D4]" />
              Offline Gradient & Optimizer-State Workbench
            </h2>
            <p className="text-xs text-[#94A3B8] mt-0.5">
              Inspect, clip, mask, and apply pre-computed saved gradients offline (<span className="font-mono text-[#E2E8F0]">W&apos; = W - η·G</span>). Zero live training or autograd.
            </p>
          </div>
          <div className="flex items-center gap-2">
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
              className="px-3 py-1.5 rounded bg-[#06B6D4]/20 hover:bg-[#06B6D4]/30 border border-[#06B6D4]/50 text-[#22D3EE] text-xs font-medium"
            >
              Load Matching Demo Gradients
            </button>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[#E2E8F0] text-xs font-medium flex items-center gap-1.5"
            >
              <Upload className="w-3.5 h-3.5" />
              Attach .safetensors / .npy
            </button>
            {gradModel && (
              <button
                type="button"
                onClick={triggerDownloadGrads}
                className="px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[#E2E8F0] text-xs font-medium flex items-center gap-1.5"
              >
                <ArrowDownToLine className="w-3.5 h-3.5" />
                Save Patched Grads
              </button>
            )}
          </div>
        </div>

        {!gradModel ? (
          <div className="bg-[#0E131D] border border-[#1E293B] rounded-md p-8 text-center space-y-3">
            <div className="text-sm font-medium text-[#F8FAFC]">No Saved Gradient Archive Attached</div>
            <p className="text-xs text-[#94A3B8] max-w-lg mx-auto">
              Attach a saved PyTorch / SafeTensors gradient dump or NumPy <span className="font-mono">.npy</span> tensor to inspect per-layer gradient norms, clip outliers, visualize <span className="font-mono">-η·G</span> in 3D, and commit an offline step directly to your copy-on-write weight overlay.
            </p>
            <button
              type="button"
              onClick={onAttachDemoGradients}
              className="px-4 py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold"
            >
              Attach MicroLlama-4L.grad.safetensors
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* Matched Gradient Tensors Table */}
            <div className="lg:col-span-2 bg-[#0E131D] border border-[#1E293B] rounded-md overflow-hidden">
              <div className="px-3.5 py-2.5 border-b border-[#1E293B] flex items-center justify-between text-xs font-mono">
                <span className="text-[#F8FAFC] font-medium">{gradModel.fileName}</span>
                <span className="text-[#94A3B8]">
                  {matchedRows.filter((r) => r.matched).length} / {matchedRows.length} matched to model
                </span>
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
                    {matchedRows.map((row) => (
                      <tr
                        key={row.name}
                        onClick={() => setSelectedName(row.name)}
                        className={`cursor-pointer ${
                          row.name === activeName
                            ? 'bg-[#06B6D4]/15 text-[#F8FAFC]'
                            : 'hover:bg-[#141B29] text-[#CBD5E1]'
                        }`}
                      >
                        <td className="px-3 py-2 truncate max-w-[210px]">{row.name}</td>
                        <td className="px-3 py-2 text-[#94A3B8]">[{row.shape.join('×')}]</td>
                        <td className="px-3 py-2 text-[#22D3EE]">{formatNumber(row.gL2, 4)}</td>
                        <td className="px-3 py-2">{formatNumber(row.gMax, 4)}</td>
                        <td className="px-3 py-2">
                          {row.edited ? (
                            <span className="text-[#F59E0B]">Patched</span>
                          ) : row.matched ? (
                            <span className="text-[#10B981]">Matched</span>
                          ) : (
                            <span className="text-[#64748B]">Unmatched</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Surgical Gradient Controls & Offline Step Commit */}
            <div className="space-y-4">
              {activeRow && (
                <div className="bg-[#0E131D] border border-[#1E293B] rounded-md p-3.5 space-y-3">
                  <div>
                    <div className="text-xs font-mono font-semibold text-[#F8FAFC] truncate">{activeRow.name}</div>
                    <div className="text-[11px] font-mono text-[#94A3B8] mt-0.5 tabular-nums">
                      ‖G‖₂ {formatNumber(activeRow.gL2, 4)} · Weight RMS {formatNumber(activeRow.wRms, 4)}
                    </div>
                  </div>

                  {activeRow.matched && (
                    <div className="grid grid-cols-2 gap-1.5">
                      <button
                        type="button"
                        onClick={() => onInspectIn3D(activeRow.name, 'gradients')}
                        className="py-1.5 px-2 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[11px] font-mono text-[#22D3EE] flex items-center justify-center gap-1"
                      >
                        <Mountain className="w-3.5 h-3.5" />
                        3D Gradients
                      </button>
                      <button
                        type="button"
                        onClick={() => onInspectIn3D(activeRow.name, 'delta')}
                        className="py-1.5 px-2 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[11px] font-mono text-[#F59E0B] flex items-center justify-center gap-1"
                      >
                        <Mountain className="w-3.5 h-3.5" />
                        3D Step Δ
                      </button>
                    </div>
                  )}

                  {/* Gradient Surgical Ops */}
                  <div className="space-y-2 pt-2 border-t border-[#1E293B]">
                    <div className="text-[11px] font-mono text-[#94A3B8]">Edit Saved Gradient</div>
                    <div className="flex gap-1.5">
                      <input
                        type="number"
                        step="0.05"
                        value={clipLimit}
                        onChange={(e) => setClipLimit(e.target.value)}
                        aria-label="Gradient clip limit"
                        className="w-20 bg-[#07090E] border border-[#1E293B] rounded px-2 py-1 text-xs font-mono text-[#F8FAFC]"
                      />
                      <button
                        type="button"
                        onClick={() => onEditGradientTensor(activeRow.name, { kind: 'clip', limit: Number(clipLimit) || 0.2 })}
                        className="flex-1 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-xs font-mono text-[#E2E8F0]"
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
                        className="w-20 bg-[#07090E] border border-[#1E293B] rounded px-2 py-1 text-xs font-mono text-[#F8FAFC]"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          onEditGradientTensor(activeRow.name, { kind: 'mask_below', threshold: Number(maskThresh) || 0.02 })
                        }
                        className="flex-1 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-xs font-mono text-[#E2E8F0]"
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
                        className="w-20 bg-[#07090E] border border-[#1E293B] rounded px-2 py-1 text-xs font-mono text-[#F8FAFC]"
                      />
                      <button
                        type="button"
                        onClick={() => onEditGradientTensor(activeRow.name, { kind: 'scale', factor: Number(scaleFactor) || 1 })}
                        className="flex-1 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-xs font-mono text-[#E2E8F0]"
                      >
                        Scale G
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* Offline Gradient Step Card */}
              <div className="bg-[#0E131D] border border-[#1E293B] rounded-md p-3.5 space-y-3">
                <div className="text-xs font-semibold text-[#F8FAFC]">Offline Step Preview & Commit</div>
                <label className="block text-[11px] font-mono space-y-1">
                  <span className="text-[#94A3B8]">Step Size / Learning Rate (η)</span>
                  <input
                    type="number"
                    step="0.01"
                    value={lr}
                    onChange={(e) => setLr(e.target.value)}
                    className="w-full bg-[#07090E] border border-[#1E293B] rounded px-2.5 py-1.5 text-xs text-[#F8FAFC]"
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
                    className="w-full py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[#E2E8F0] text-xs font-medium disabled:opacity-40"
                  >
                    Commit Step Across All Matched ({matchedRows.filter((r) => r.matched).length})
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
