import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { GitCompareArrows, Layers, Search, Upload, X } from 'lucide-react';
import { ColormapName, formatNumber, sampleColormap, valueToNormalized } from '../core/colormaps';
import {
  computeModelDiffSummaryAsync,
  getMatchedDiffTensors,
  isAbortError,
  ModelMergeProgress,
  RunAsyncModelMergeResult,
  samplePairwiseDiffHeatmap,
} from '../core/streamingDiff';
import type { TensorIO } from '../core/tensorIO';
import { DiffTensorSummary, UnifiedModel } from '../core/types';
import { computeVirtualRowWindow } from '../core/virtualTable';
import { MergeMethod } from '../core/weightMath';
import { WorkspaceHeader } from './WorkspaceHeader';
import { SelectableRowTrigger, SelectableTableRow } from './a11y/SelectableTableRow';

const DIFF_TABLE_ROW_HEIGHT = 33;
const DIFF_TABLE_VIEWPORT_HEIGHT = 460;
const DIFF_TABLE_OVERSCAN = 6;

interface DiffMergeWorkspaceProps {
  modelA: UnifiedModel;
  modelB: UnifiedModel | null;
  colormap: ColormapName;
  tensorIOA?: TensorIO | null;
  tensorIOB?: TensorIO | null;
  onLoadDemoB: () => void;
  onLoadLocalB: (file: File) => void;
  onApplyMerge: (
    tensorNames: string[],
    method: MergeMethod,
    alpha: number,
    options?: {
      signal?: AbortSignal;
      onProgress?: (progress: ModelMergeProgress) => void;
    },
  ) => Promise<RunAsyncModelMergeResult> | void;
}

export const DiffMergeWorkspace: React.FC<DiffMergeWorkspaceProps> = ({
  modelA,
  modelB,
  colormap,
  tensorIOA,
  tensorIOB,
  onLoadDemoB,
  onLoadLocalB,
  onApplyMerge,
}) => {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const diffCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const tableScrollRef = useRef<HTMLDivElement | null>(null);
  const mergeAbortRef = useRef<AbortController | null>(null);

  const [selectedName, setSelectedName] = useState<string>('');
  const [search, setSearch] = useState<string>('');
  const [sortBy, setSortBy] = useState<'cosine_asc' | 'max_desc' | 'name'>('cosine_asc');
  const [method, setMethod] = useState<MergeMethod>('slerp');
  const [alpha, setAlpha] = useState(0.5);

  const [summary, setSummary] = useState<DiffTensorSummary[]>([]);
  const [diffProgress, setDiffProgress] = useState<{
    running: boolean;
    completed: number;
    total: number;
    currentTensorName: string | null;
  }>({
    running: false,
    completed: 0,
    total: 0,
    currentTensorName: null,
  });
  const [mergeProgress, setMergeProgress] = useState<ModelMergeProgress | null>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewportHeight, setViewportHeight] = useState(DIFF_TABLE_VIEWPORT_HEIGHT);

  const ioA = tensorIOA ?? null;
  const ioB = modelB ? (tensorIOB ?? null) : null;

  const matchedPairs = useMemo(
    () => (modelB && ioB ? getMatchedDiffTensors(modelA, modelB, ioB.getTensorMap()) : []),
    [modelA, modelB, ioB],
  );

  // Stream chunked model diff summaries asynchronously outside React render with AbortSignal
  useEffect(() => {
    if (!modelB || !ioA || !ioB) {
      setSummary([]);
      setDiffProgress({ running: false, completed: 0, total: 0, currentTensorName: null });
      return;
    }

    const controller = new AbortController();
    const total = matchedPairs.length;
    setSummary([]);
    setDiffProgress({
      running: total > 0,
      completed: 0,
      total,
      currentTensorName: matchedPairs[0]?.tensorA.name ?? null,
    });

    void computeModelDiffSummaryAsync(ioA, ioB, {
      signal: controller.signal,
      onProgress: (progress) => {
        if (controller.signal.aborted) return;
        setSummary(progress.summaries);
        setDiffProgress({
          running: progress.completed < progress.total,
          completed: progress.completed,
          total: progress.total,
          currentTensorName: progress.currentTensorName,
        });
      },
    })
      .then((finalSummaries) => {
        if (controller.signal.aborted) return;
        setSummary(finalSummaries);
        setDiffProgress({
          running: false,
          completed: finalSummaries.length,
          total,
          currentTensorName: null,
        });
      })
      .catch((err) => {
        if (isAbortError(err) || controller.signal.aborted) return;
        setDiffProgress((prev) => ({ ...prev, running: false, currentTensorName: null }));
      });

    return () => {
      controller.abort();
    };
  }, [modelA, modelB, ioA, ioB, matchedPairs]);

  // Cancel any in-flight merge when switching models or unmounting
  useEffect(() => {
    return () => {
      mergeAbortRef.current?.abort();
      mergeAbortRef.current = null;
    };
  }, [modelA, modelB]);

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

  const summaryByName = useMemo(() => new Map(summary.map((s) => [s.name, s])), [summary]);
  const modelATensorMap = useMemo(
    () => ioA?.getTensorMap() ?? new Map(modelA.tensors.map((t) => [t.name, t])),
    [ioA, modelA.tensors],
  );

  const activeName = selectedName || visibleSummary[0]?.name || summary[0]?.name || '';
  const activeEntry = summaryByName.get(activeName) ?? null;
  const activeTensorA = modelATensorMap.get(activeName) ?? null;

  // Reset scroll position when search or sort changes
  useEffect(() => {
    setScrollTop(0);
    if (tableScrollRef.current) {
      tableScrollRef.current.scrollTop = 0;
    }
  }, [search, sortBy, modelB]);

  const rowWindow = useMemo(
    () =>
      computeVirtualRowWindow({
        totalRows: visibleSummary.length,
        scrollTop,
        viewportHeight,
        rowHeight: DIFF_TABLE_ROW_HEIGHT,
        overscan: DIFF_TABLE_OVERSCAN,
      }),
    [visibleSummary.length, scrollTop, viewportHeight],
  );

  const windowedRows = useMemo(
    () => visibleSummary.slice(rowWindow.startIndex, rowWindow.endIndex),
    [visibleSummary, rowWindow.startIndex, rowWindow.endIndex],
  );

  const handleTableScroll = useCallback((e: React.UIEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    setScrollTop(el.scrollTop);
    if (el.clientHeight > 0 && el.clientHeight !== viewportHeight) {
      setViewportHeight(el.clientHeight);
    }
  }, [viewportHeight]);

  const jumpToTensor = useCallback(
    (tensorName: string) => {
      setSelectedName(tensorName);
      const idx = visibleSummary.findIndex((r) => r.name === tensorName);
      if (idx >= 0 && tableScrollRef.current) {
        const targetTop = Math.max(0, idx * DIFF_TABLE_ROW_HEIGHT - DIFF_TABLE_ROW_HEIGHT * 2);
        tableScrollRef.current.scrollTop = targetTop;
        setScrollTop(targetTop);
      }
    },
    [visibleSummary],
  );

  const startMerge = useCallback(
    async (tensorNames: string[]) => {
      if (tensorNames.length === 0 || modelA.isReadOnly) return;
      mergeAbortRef.current?.abort();
      const controller = new AbortController();
      mergeAbortRef.current = controller;
      setMergeProgress({
        active: true,
        completed: 0,
        total: tensorNames.length,
        mergedCount: 0,
        currentTensorName: tensorNames[0] ?? null,
        cancelled: false,
      });
      try {
        await onApplyMerge(tensorNames, method, alpha, {
          signal: controller.signal,
          onProgress: (progress) => {
            if (mergeAbortRef.current === controller) {
              setMergeProgress(progress);
            }
          },
        });
      } finally {
        if (mergeAbortRef.current === controller) {
          mergeAbortRef.current = null;
          setMergeProgress(null);
        }
      }
    },
    [modelA.isReadOnly, onApplyMerge, method, alpha],
  );

  const cancelMerge = useCallback(() => {
    mergeAbortRef.current?.abort();
  }, []);

  // Render element-wise B - A difference heatmap directly from sampled streaming reads
  useEffect(() => {
    const canvas = diffCanvasRef.current;
    if (!canvas || !modelB || !ioA || !ioB || !activeTensorA || !activeEntry) return;

    const controller = new AbortController();

    void samplePairwiseDiffHeatmap(ioA, ioB, activeTensorA.name, activeTensorA.logicalShape, {
      maxDim: 256,
      maxAbsHint: activeEntry.maxAbsDiff,
      signal: controller.signal,
    })
      .then((sample) => {
        if (controller.signal.aborted) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        canvas.width = sample.width;
        canvas.height = sample.height;
        const img = ctx.createImageData(sample.width, sample.height);
        const maxAbs = Math.max(1e-6, sample.maxAbsDiff);
        const pixelCount = sample.width * sample.height;

        for (let i = 0; i < pixelCount; i++) {
          const norm = valueToNormalized(sample.deltas[i], -maxAbs, maxAbs, true);
          const rgb = sampleColormap(norm, colormap);
          const p = i * 4;
          img.data[p] = rgb.r;
          img.data[p + 1] = rgb.g;
          img.data[p + 2] = rgb.b;
          img.data[p + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
      })
      .catch((err) => {
        if (isAbortError(err) || controller.signal.aborted) return;
      });

    return () => {
      controller.abort();
    };
  }, [modelB, ioA, ioB, activeTensorA, activeEntry, colormap]);

  const diffPercent =
    diffProgress.total > 0 ? Math.min(100, Math.round((diffProgress.completed / diffProgress.total) * 100)) : 100;
  const mergePercent =
    mergeProgress && mergeProgress.total > 0
      ? Math.min(100, Math.round((mergeProgress.completed / mergeProgress.total) * 100))
      : 0;
  const isMerging = Boolean(mergeProgress?.active);

  return (
    <div className="flex-1 h-full overflow-y-auto bg-[#07090E] p-5" data-testid="diff-merge-workspace">
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Header */}
        <WorkspaceHeader
          title="Two-Model Weight Diff & Merge Studio"
          icon={<GitCompareArrows className="w-4 h-4 text-[#06B6D4]" aria-hidden="true" />}
          subtitle={
            <>
              Compare Model A (<span className="font-mono text-[#E2E8F0]">{modelA.fileName}</span>) against a fine-tuned or quantized Model B, inspect element-wise <span className="font-mono">B - A</span> deltas, and blend via LERP, SLERP, Task Arithmetic, or TIES-Sign.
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
                className="px-3 py-1.5 rounded bg-[#06B6D4]/20 hover:bg-[#06B6D4]/30 border border-[#06B6D4]/50 text-[#22D3EE] text-xs font-medium"
              >
                Load MicroLlama-4L-Instruct (B)
              </button>
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] text-xs font-medium flex items-center gap-1.5"
              >
                <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                Open Model B
              </button>
            </>
          }
        />

        {!modelB ? (
          <div className="bg-[#0E131D] border border-border-subtle rounded-md p-8 text-center space-y-3">
            <h2 className="text-sm font-medium text-[#F8FAFC]">Load Model B to Compare & Merge</h2>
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
          <div className="space-y-4">
            {/* Streaming Diff Progress Banner */}
            {diffProgress.running && (
              <div
                data-testid="diff-streaming-progress"
                className="bg-[#0E131D] border border-[#06B6D4]/40 rounded-md px-3.5 py-2.5 space-y-1.5 font-mono text-[11px]"
              >
                <div className="flex items-center justify-between gap-2 text-[#CBD5E1]">
                  <span className="truncate">
                    Streaming chunked diff: {diffProgress.completed} / {diffProgress.total} tensors
                    {diffProgress.currentTensorName ? ` (${diffProgress.currentTensorName})` : ''}
                  </span>
                  <span className="text-[#22D3EE] tabular-nums shrink-0">{diffPercent}%</span>
                </div>
                <div className="w-full h-1.5 bg-[#141B29] rounded overflow-hidden">
                  <div
                    className="h-full bg-[#06B6D4] transition-[width] duration-150"
                    style={{ width: `${diffPercent}%` }}
                  />
                </div>
              </div>
            )}

            {/* Model Divergence Summary Strip */}
            {divergenceOverview && (
              <div
                data-testid="diff-divergence-summary"
                className="grid grid-cols-2 md:grid-cols-4 gap-2.5 bg-[#0E131D] border border-border-subtle rounded-md p-3 font-mono"
              >
                <div>
                  <div className="text-[10px] text-text-muted uppercase">Mean Cosine Sim</div>
                  <div
                    className={`text-sm font-semibold tabular-nums mt-0.5 ${
                      divergenceOverview.meanCos < 0.92
                        ? 'text-[#FDA4AF]'
                        : divergenceOverview.meanCos < 0.985
                          ? 'text-[#FDE68A]'
                          : 'text-[#34D399]'
                    }`}
                  >
                    {divergenceOverview.meanCos.toFixed(5)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-text-muted uppercase">Alignment Verdict</div>
                  <div className="text-sm font-semibold text-[#F8FAFC] mt-0.5">{divergenceOverview.verdict}</div>
                </div>
                <div>
                  <div className="text-[10px] text-text-muted uppercase">Drifted (&lt;0.97)</div>
                  <div className="text-sm font-semibold text-[#F59E0B] tabular-nums mt-0.5">
                    {divergenceOverview.driftedCount} / {summary.length}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="text-[10px] text-text-muted uppercase">Most Diverged</div>
                  <button
                    type="button"
                    onClick={() => jumpToTensor(divergenceOverview.mostDiverged.name)}
                    className="text-xs font-semibold text-[#22D3EE] hover:underline truncate block max-w-full mt-0.5 cursor-pointer"
                    title={`Jump to ${divergenceOverview.mostDiverged.name}`}
                  >
                    {divergenceOverview.mostDiverged.name}
                  </button>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              {/* Per-tensor Cosine / L2 Diff Table (Virtualized) */}
              <div className="lg:col-span-2 bg-[#0E131D] border border-border-subtle rounded-md overflow-hidden">
                <div className="px-3.5 py-2.5 border-b border-border-subtle flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
                  <div className="flex items-center gap-2 min-w-0">
                    <h2 className="text-[#F8FAFC] font-medium font-mono truncate">
                      Model B: {modelB.fileName}
                    </h2>
                    <span className="text-[#94A3B8] shrink-0">
                      ({diffProgress.running ? `${summary.length}/${matchedPairs.length}` : matchedPairs.length} matched)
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
                        aria-label="Filter diff tensors"
                        className="w-36 bg-[#07090E] border border-control-border hover:border-control-border-hover rounded pl-6 pr-2 py-1 text-[11px] text-[#F8FAFC] placeholder:text-text-muted focus:border-[#06B6D4]"
                      />
                    </div>
                    <select
                      aria-label="Sort diff tensors"
                      value={sortBy}
                      onChange={(e) => setSortBy(e.target.value as 'cosine_asc' | 'max_desc' | 'name')}
                      className="bg-[#07090E] border border-control-border hover:border-control-border-hover rounded px-1.5 py-1 text-[11px] text-[#CBD5E1]"
                    >
                      <option value="cosine_asc">Lowest Cos</option>
                      <option value="max_desc">Max |Δ| ↓</option>
                      <option value="name">Name</option>
                    </select>
                  </div>
                </div>
                <div
                  ref={tableScrollRef}
                  onScroll={handleTableScroll}
                  className="max-h-[460px] overflow-y-auto"
                  data-testid="diff-table-scroll-container"
                >
                  <table
                    aria-rowcount={visibleSummary.length + 1}
                    className="w-full text-left text-[11px] font-mono tabular-nums"
                  >
                    <thead className="bg-[#141B29] text-[#94A3B8] sticky top-0 z-10">
                      <tr aria-rowindex={1}>
                        <th className="px-3 py-2 font-medium">Tensor</th>
                        <th className="px-3 py-2 font-medium">Cosine Sim</th>
                        <th className="px-3 py-2 font-medium">‖B - A‖₂</th>
                        <th className="px-3 py-2 font-medium">Max |Δ|</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1E293B]" data-testid="diff-table-body">
                      {rowWindow.topSpacerHeight > 0 && (
                        <tr aria-hidden="true" data-testid="diff-table-top-spacer">
                          <td colSpan={4} style={{ height: rowWindow.topSpacerHeight, padding: 0, border: 0 }} />
                        </tr>
                      )}
                      {windowedRows.map((row, offset) => {
                        const rowIndex = rowWindow.startIndex + offset;
                        const isSelected = row.name === activeName;
                        return (
                          <SelectableTableRow
                            key={row.name}
                            aria-rowindex={rowIndex + 2}
                            selected={isSelected}
                            onSelect={() => setSelectedName(row.name)}
                            style={{ height: DIFF_TABLE_ROW_HEIGHT }}
                            className={`cursor-pointer ${
                              isSelected
                                ? 'bg-[#06B6D4]/15 text-[#F8FAFC]'
                                : 'hover:bg-[#141B29] text-[#CBD5E1]'
                            }`}
                          >
                            <td className="px-3 py-1.5 max-w-[230px]">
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
                              className={`px-3 py-1.5 ${
                                row.cosineSimilarity < 0.97 ? 'text-[#F59E0B]' : 'text-[#10B981]'
                              }`}
                            >
                              {row.cosineSimilarity.toFixed(5)}
                            </td>
                            <td className="px-3 py-1.5 text-[#22D3EE]">
                              {formatNumber(row.l2Delta, 4)}
                            </td>
                            <td className="px-3 py-1.5">
                              {formatNumber(row.maxAbsDiff, 4)}
                            </td>
                          </SelectableTableRow>
                        );
                      })}
                      {rowWindow.bottomSpacerHeight > 0 && (
                        <tr aria-hidden="true" data-testid="diff-table-bottom-spacer">
                          <td colSpan={4} style={{ height: rowWindow.bottomSpacerHeight, padding: 0, border: 0 }} />
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Difference Heatmap & Merge Panel */}
              <div className="space-y-4">
                {activeEntry && (
                  <div className="bg-[#0E131D] border border-border-subtle rounded-md p-3.5 space-y-2.5">
                    <div className="flex items-center justify-between text-xs font-mono">
                      <h2 className="text-[#F8FAFC] font-medium font-mono truncate">{activeEntry.name}</h2>
                      <span className="text-[#94A3B8] text-[10px]">B - A Delta</span>
                    </div>
                    <div className="bg-[#07090E] border border-border-subtle rounded p-2 flex items-center justify-center">
                      <canvas
                        ref={diffCanvasRef}
                        role="img"
                        aria-label={`Difference heatmap for ${activeEntry.name} (Model B minus Model A): cosine similarity ${activeEntry.cosineSimilarity.toFixed(5)}, L2 delta ${formatNumber(activeEntry.l2Delta, 4)}, max absolute delta ${formatNumber(activeEntry.maxAbsDiff, 4)}`}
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

                <div className="bg-[#0E131D] border border-border-subtle rounded-md p-3.5 space-y-3">
                  <h2 className="flex items-center gap-1.5 text-xs font-semibold text-[#F8FAFC]">
                    <Layers className="w-3.5 h-3.5 text-[#06B6D4]" aria-hidden="true" />
                    Merge Configuration
                  </h2>

                  <label className="block text-[11px] font-mono space-y-1">
                    <span className="text-[#94A3B8]">Interpolation Method</span>
                    <select
                      value={method}
                      onChange={(e) => setMethod(e.target.value as MergeMethod)}
                      disabled={isMerging}
                      className="w-full bg-[#07090E] border border-control-border hover:border-control-border-hover rounded px-2 py-1.5 text-xs text-[#F8FAFC] disabled:opacity-50"
                    >
                      <option value="slerp">SLERP (Spherical Linear)</option>
                      <option value="lerp">LERP ((1-α)A + αB)</option>
                      <option value="task_arithmetic">Task Arithmetic (A + α(B - A))</option>
                      <option value="ties">TIES-Sign Consensus (Trim 20% + Sign Elect)</option>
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
                      disabled={isMerging}
                      onChange={(e) => setAlpha(Number(e.target.value))}
                      className="w-full accent-[#06B6D4] disabled:opacity-50"
                      aria-label="Merge blend ratio alpha"
                    />
                  </div>

                  {isMerging && mergeProgress && (
                    <div
                      data-testid="diff-merge-progress"
                      className="bg-[#07090E] border border-[#06B6D4]/40 rounded p-2.5 space-y-2 font-mono text-[11px]"
                    >
                      <div className="flex items-center justify-between gap-2 text-[#CBD5E1]">
                        <span className="truncate">
                          Merging {mergeProgress.completed} / {mergeProgress.total}
                          {mergeProgress.currentTensorName ? ` (${mergeProgress.currentTensorName})` : ''}
                        </span>
                        <span className="text-[#22D3EE] tabular-nums shrink-0">{mergePercent}%</span>
                      </div>
                      <div className="w-full h-1.5 bg-[#141B29] rounded overflow-hidden">
                        <div
                          className="h-full bg-[#06B6D4] transition-[width] duration-150"
                          style={{ width: `${mergePercent}%` }}
                        />
                      </div>
                      <button
                        type="button"
                        onClick={cancelMerge}
                        className="w-full py-1.5 rounded bg-[#F43F5E]/10 hover:bg-[#F43F5E]/20 border border-[#EF4444]/50 text-[#FCA5A5] text-xs font-medium flex items-center justify-center gap-1.5"
                      >
                        <X className="w-3.5 h-3.5" aria-hidden="true" />
                        Cancel Merge
                      </button>
                    </div>
                  )}

                  <div className="space-y-1.5 pt-1">
                    <button
                      type="button"
                      disabled={!activeEntry || modelA.isReadOnly || isMerging}
                      onClick={() => activeEntry && void startMerge([activeEntry.name])}
                      className="w-full py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold disabled:opacity-40"
                    >
                      Merge Active Tensor
                    </button>
                    <button
                      type="button"
                      disabled={matchedPairs.length === 0 || modelA.isReadOnly || isMerging}
                      onClick={() => void startMerge(matchedPairs.map((m) => m.tensorA.name))}
                      className="w-full py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] text-xs font-medium disabled:opacity-40"
                    >
                      Merge All Matched ({matchedPairs.length})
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
