import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Maximize2, MousePointerClick, SquareDashedMousePointer, ZoomIn, ZoomOut } from 'lucide-react';
import { ColormapName, formatNumber, sampleColormap, valueToNormalized } from '../core/colormaps';
import { SliceRegion, TensorRecord } from '../core/types';
import {matrixEvidence,matrixEvidenceText,patternScopeLabel,valueAt} from '../core/matrixEvidence';
import { createCachedCanvasPattern, VISUAL_ENCODING_TOKENS } from '../core/visualEncoding';
import { EncodingLegend } from './EncodingLegend';

interface HeatmapCanvasProps {
  tensor: TensorRecord;
  values: Float32Array;
  baseValues: Float32Array;
  colormap: ColormapName;
  selectedCell: { row: number; col: number };
  selectedRegion: SliceRegion;
  blastRadiusCoords: [number, number][];
  onSelectCell: (row: number, col: number) => void;
  onSelectRegion: (region: SliceRegion) => void;
}

export const HeatmapCanvas: React.FC<HeatmapCanvasProps> = ({
  tensor,
  values,
  baseValues,
  colormap,
  selectedCell,
  selectedRegion,
  blastRadiusCoords,
  onSelectCell,
  onSelectRegion,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [tool, setTool] = useState<'inspect' | 'slice'>('inspect');
  const [hover, setHover] = useState<{ row: number; col: number; val: number|undefined; baseVal: number|undefined } | null>(null);
  const dragStartRef = useRef<{ row: number; col: number } | null>(null);

  const evidence=useMemo(()=>matrixEvidence(tensor,values,baseValues,selectedRegion.outerIndex),[tensor,values,baseValues,selectedRegion.outerIndex]);const {rows,cols,outerCount:outerSize,data,baseline,offset,derived,available,declared}=evidence;

  const { minVal, maxVal } = useMemo(() => {
    const baseOff=offset;
    const len=available;
    let mn = Infinity;
    let mx = -Infinity;
    for (let i = 0; i < len; i++) {
      const v = data[baseOff+i];
      if (!Number.isFinite(v)) continue;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    if (!Number.isFinite(mn)) mn = -1;
    if (!Number.isFinite(mx)) mx = 1;
    return { minVal: mn, maxVal: mx };
  }, [data,offset,available]);

  // Pre-build offscreen ImageData bitmap + horizontal diagnostic runs for instant zoom/pattern redraws
  const rasterData = useMemo(() => {
    const off = document.createElement('canvas');
    const rasterCols = Math.max(1, Math.min(cols, 2048));
    const rasterRows = Math.max(1, Math.min(rows, 2048));
    off.width = rasterCols;
    off.height = rasterRows;
    const unavailableRuns: [number, number, number][] = [];
    const nonfiniteRuns: [number, number, number][] = [];
    const ctx = off.getContext('2d');
    if (!ctx) return { off, rasterCols, rasterRows, unavailableRuns, nonfiniteRuns };
    const img = ctx.createImageData(rasterCols, rasterRows);
    const pixels = img.data;
    const baseOff = offset;
    const diverging = colormap !== 'viridis';
    const [unR, unG, unB] = VISUAL_ENCODING_TOKENS.unavailable.rgb;
    const [nfR, nfG, nfB] = VISUAL_ENCODING_TOKENS.nonfinite.rgb;

    for (let y = 0; y < rasterRows; y++) {
      const r = Math.floor(((y + 0.5) * rows) / rasterRows);
      const rowStart = baseOff + r * cols;
      let runType: 0 | 1 | 2 = 0; // 0=normal, 1=unavailable, 2=nonfinite
      let runStart = 0;
      const flushRun = (endX: number) => {
        if (runType === 1) unavailableRuns.push([y, runStart, endX]);
        else if (runType === 2) nonfiniteRuns.push([y, runStart, endX]);
      };

      for (let x = 0; x < rasterCols; x++) {
        const c = Math.floor(((x + 0.5) * cols) / rasterCols);
        const v = valueAt(data, rowStart + c);
        const p = (y * rasterCols + x) * 4;
        let nextType: 0 | 1 | 2 = 0;
        if (v === undefined) {
          pixels[p] = unR;
          pixels[p + 1] = unG;
          pixels[p + 2] = unB;
          pixels[p + 3] = 255;
          nextType = 1;
        } else if (!Number.isFinite(v)) {
          pixels[p] = nfR;
          pixels[p + 1] = nfG;
          pixels[p + 2] = nfB;
          pixels[p + 3] = 255;
          nextType = 2;
        } else {
          const t = valueToNormalized(v, minVal, maxVal, diverging);
          const rgb = sampleColormap(t, colormap);
          pixels[p] = rgb.r;
          pixels[p + 1] = rgb.g;
          pixels[p + 2] = rgb.b;
          pixels[p + 3] = 255;
        }
        if (nextType !== runType) {
          flushRun(x);
          runType = nextType;
          runStart = x;
        }
      }
      flushRun(rasterCols);
    }
    ctx.putImageData(img, 0, 0);
    return { off, rasterCols, rasterRows, unavailableRuns, nonfiniteRuns };
  }, [data, rows, cols, minVal, maxVal, colormap, offset]);

  // Compute rendered image rect inside viewport
  const getDrawRect = (cw: number, ch: number) => {
    const pad = 28;
    const availW = Math.max(40, cw - pad * 2);
    const availH = Math.max(40, ch - pad * 2);
    const aspect = cols / Math.max(1, rows);
    let drawW = availW;
    let drawH = drawW / aspect;
    if (drawH > availH) {
      drawH = availH;
      drawW = drawH * aspect;
    }
    drawW *= zoom;
    drawH *= zoom;
    const x0 = Math.floor((cw - drawW) / 2);
    const y0 = Math.floor((ch - drawH) / 2);
    return { x0, y0, drawW, drawH };
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const render = () => {
      const cw = Math.max(1, container.clientWidth);
      const ch = Math.max(1, container.clientHeight);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(cw * dpr);
      canvas.height = Math.floor(ch * dpr);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = '#07090E';
      ctx.fillRect(0, 0, cw, ch);

      const { x0, y0, drawW, drawH } = getDrawRect(cw, ch);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(rasterData.off, x0, y0, drawW, drawH);

      const rxScale = drawW / Math.max(1, rasterData.rasterCols);
      const ryScale = drawH / Math.max(1, rasterData.rasterRows);
      const patSize = Math.max(6, Math.min(12, Math.round(8 * Math.sqrt(zoom))));

      // Redundant non-color pattern overlay for unavailable cells (diagonal hatch)
      if (rasterData.unavailableRuns.length > 0) {
        const unPat = createCachedCanvasPattern(ctx, 'unavailable', patSize);
        if (unPat) {
          ctx.save();
          ctx.fillStyle = unPat;
          for (const [ry, xStart, xEnd] of rasterData.unavailableRuns) {
            const rw = (xEnd - xStart) * rxScale;
            const rh = Math.max(1, ryScale);
            if (rw >= 2 || rh >= 2) {
              ctx.fillRect(x0 + xStart * rxScale, y0 + ry * ryScale, rw, rh);
            }
          }
          ctx.restore();
        }
      }

      // Redundant non-color pattern overlay for non-finite cells (crosshatch + outline fallback)
      if (rasterData.nonfiniteRuns.length > 0) {
        const nfPat = createCachedCanvasPattern(ctx, 'nonfinite', patSize);
        ctx.save();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1;
        for (const [ry, xStart, xEnd] of rasterData.nonfiniteRuns) {
          const rx = x0 + xStart * rxScale;
          const py = y0 + ry * ryScale;
          const rw = Math.max(2, (xEnd - xStart) * rxScale);
          const rh = Math.max(2, ryScale);
          if (nfPat && rw >= 4 && rh >= 4) {
            ctx.fillStyle = nfPat;
            ctx.fillRect(rx, py, rw, rh);
          } else {
            ctx.strokeRect(rx + 0.5, py + 0.5, rw - 1, rh - 1);
          }
        }
        ctx.restore();
      }

      // Subtle border around matrix
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 1;
      ctx.strokeRect(x0 - 0.5, y0 - 0.5, drawW + 1, drawH + 1);

      const cellW = drawW / Math.max(1, cols);
      const cellH = drawH / Math.max(1, rows);

      // Blast-radius highlight with dotted border brackets (scales cleanly with zoom)
      if (blastRadiusCoords.length > 0) {
        const blastPat = createCachedCanvasPattern(ctx, 'blast_radius', patSize);
        const showDetailedBrackets = cellW >= 6 && cellH >= 6;
        ctx.save();
        for (const [br, bc] of blastRadiusCoords) {
          const rx = x0 + bc * cellW;
          const ry = y0 + br * cellH;
          const rw = Math.max(2, cellW);
          const rh = Math.max(2, cellH);
          ctx.fillStyle = 'rgba(245, 158, 11, 0.28)';
          ctx.fillRect(rx, ry, rw, rh);
          if (blastPat && showDetailedBrackets) {
            ctx.fillStyle = blastPat;
            ctx.fillRect(rx, ry, rw, rh);
          }
          ctx.setLineDash([...VISUAL_ENCODING_TOKENS.blast_radius.dashArray]);
          ctx.strokeStyle = '#FEF3C7';
          ctx.lineWidth = 1.1;
          ctx.strokeRect(rx + 0.5, ry + 0.5, Math.max(1, rw - 1), Math.max(1, rh - 1));
          if (showDetailedBrackets) {
            ctx.setLineDash([]);
            const bLen = Math.min(4, rw * 0.35, rh * 0.35);
            ctx.strokeStyle = VISUAL_ENCODING_TOKENS.blast_radius.color;
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.moveTo(rx + 1, ry + bLen);
            ctx.lineTo(rx + 1, ry + 1);
            ctx.lineTo(rx + bLen, ry + 1);
            ctx.moveTo(rx + rw - bLen, ry + rh - 1);
            ctx.lineTo(rx + rw - 1, ry + rh - 1);
            ctx.lineTo(rx + rw - 1, ry + rh - bLen);
            ctx.stroke();
          }
        }
        ctx.restore();
      }

      // Slice selection rectangle (when partial)
      const isPartialRegion =
        selectedRegion.rowStart > 0 ||
        selectedRegion.rowEnd < rows - 1 ||
        selectedRegion.colStart > 0 ||
        selectedRegion.colEnd < cols - 1;
      if (isPartialRegion) {
        const sx = x0 + selectedRegion.colStart * cellW;
        const sy = y0 + selectedRegion.rowStart * cellH;
        const sw = (selectedRegion.colEnd - selectedRegion.colStart + 1) * cellW;
        const sh = (selectedRegion.rowEnd - selectedRegion.rowStart + 1) * cellH;
        ctx.fillStyle = 'rgba(6, 182, 212, 0.14)';
        ctx.fillRect(sx, sy, sw, sh);
        ctx.strokeStyle = '#22D3EE';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(sx, sy, sw, sh);
      }

      // Selected cell reticle
      const cx = x0 + selectedCell.col * cellW;
      const cy = y0 + selectedCell.row * cellH;
      ctx.strokeStyle = '#F8FAFC';
      ctx.lineWidth = 1.8;
      ctx.strokeRect(cx - 1, cy - 1, Math.max(4, cellW + 2), Math.max(4, cellH + 2));

      // Hover crosshair
      if (hover) {
        const hx = x0 + (hover.col + 0.5) * cellW;
        const hy = y0 + (hover.row + 0.5) * cellH;
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.45)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x0, hy);
        ctx.lineTo(x0 + drawW, hy);
        ctx.moveTo(hx, y0);
        ctx.lineTo(hx, y0 + drawH);
        ctx.stroke();
      }
    };

    render();
    const ro = new ResizeObserver(render);
    ro.observe(container);
    return () => ro.disconnect();
  }, [rasterData, zoom, rows, cols, selectedCell, selectedRegion, blastRadiusCoords, hover]);

  const coordsFromEvent = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const { x0, y0, drawW, drawH } = getDrawRect(container.clientWidth, container.clientHeight);
    if (mx < x0 || mx > x0 + drawW || my < y0 || my > y0 + drawH) return null;
    const col = Math.min(cols - 1, Math.max(0, Math.floor(((mx - x0) / drawW) * cols)));
    const row = Math.min(rows - 1, Math.max(0, Math.floor(((my - y0) / drawH) * rows)));
    return { row, col };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pos = coordsFromEvent(e);
    if (!pos) {
      setHover(null);
      return;
    }
    const idx=offset+pos.row*cols+pos.col;
    setHover({
      row: pos.row,
      col: pos.col,
      val:valueAt(data,idx),
      baseVal:valueAt(baseline,idx),
    });
    if (!derived&&dragStartRef.current && (tool === 'slice' || e.shiftKey)) {
      const start = dragStartRef.current;
      onSelectRegion({
        rowStart: Math.min(start.row, pos.row),
        rowEnd: Math.max(start.row, pos.row),
        colStart: Math.min(start.col, pos.col),
        colEnd: Math.max(start.col, pos.col),
        outerIndex: selectedRegion.outerIndex,
      });
    }
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pos = coordsFromEvent(e);
    if (!pos) return;
    if (!derived&&(tool === 'slice' || e.shiftKey)) {
      dragStartRef.current = pos;
      onSelectRegion({
        rowStart: pos.row,
        rowEnd: pos.row,
        colStart: pos.col,
        colEnd: pos.col,
        outerIndex: selectedRegion.outerIndex,
      });
    } else {
      onSelectCell(pos.row, pos.col);
    }
  };

  const handleMouseUp = () => {
    dragStartRef.current = null;
  };

  const legendGradient = useMemo(() => {
    const stops: string[] = [];
    for (let i = 0; i <= 8; i++) {
      const rgb = sampleColormap(i / 8, colormap);
      stops.push(`rgb(${rgb.r},${rgb.g},${rgb.b})`);
    }
    return `linear-gradient(90deg, ${stops.join(', ')})`;
  }, [colormap]);

  return (
    <div className="w-full h-full flex flex-col bg-[#07090E]" data-testid="heatmap-canvas">
      {/* Compact toolbar */}
      <div className="flex items-center justify-between px-3 py-2 border-b border-border-subtle bg-[#0E131D] text-[11px] font-mono">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setTool('inspect')}
            className={`px-2 py-1 rounded flex items-center gap-1 border ${
              tool === 'inspect'
                ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#22D3EE]'
                : 'bg-[#141B29] border-border-subtle text-[#94A3B8]'
            }`}
          >
            <MousePointerClick className="w-3.5 h-3.5" />
            Pick Cell
          </button>
          <button
            type="button"
            disabled={derived}
            onClick={() => setTool('slice')}
            className={`px-2 py-1 rounded flex items-center gap-1 border ${
              tool === 'slice'
                ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#22D3EE]'
                : 'bg-[#141B29] border-border-subtle text-[#94A3B8]'
            }`}
          >
            <SquareDashedMousePointer className="w-3.5 h-3.5" />
            Drag Slice
          </button>
          {outerSize > 1 && (
            <label className="flex items-center gap-1.5 text-[#94A3B8] ml-2">
              Outer
              <input
                type="number"
                min={0}
                max={outerSize - 1}
                value={selectedRegion.outerIndex}
                onChange={(e) =>
                  onSelectRegion({
                    ...selectedRegion,
                    outerIndex: Math.max(0, Math.min(outerSize - 1, Number(e.target.value) || 0)),
                  })
                }
                className="w-14 bg-[#141B29] border border-border-subtle rounded px-1.5 py-0.5 text-[#F8FAFC]"
              />
            </label>
          )}
        </div>

        <div className="flex items-center gap-3">
          <div className="hidden sm:flex items-center gap-1.5 text-[10px] text-[#94A3B8] tabular-nums">
            <span>{formatNumber(minVal, 3)}</span>
            <div className="w-24 h-2.5 rounded-sm border border-border-subtle" style={{ background: legendGradient }} />
            <span>{formatNumber(maxVal, 3)}</span>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, z - 0.25))}
              className="p-1 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0]"
              aria-label="Zoom out heatmap"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="px-1 text-[#94A3B8] tabular-nums">{Math.round(zoom * 100)}%</span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(4, z + 0.25))}
              className="p-1 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0]"
              aria-label="Zoom in heatmap"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              className="p-1 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0]"
              aria-label="Reset heatmap zoom"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Canvas Container */}
      <div ref={containerRef} className="relative flex-1 overflow-hidden">
        <canvas
          ref={canvasRef}
          className="w-full h-full block cursor-crosshair"
          onMouseMove={handleMouseMove}
          onMouseDown={handleMouseDown}
          onMouseUp={handleMouseUp}
          onMouseLeave={() => {
            setHover(null);
            dragStartRef.current = null;
          }}
        />

        {/* Probe HUD */}
        <div className="pointer-events-none absolute bottom-3 left-3 bg-[#0E131D] border border-border-subtle rounded px-2.5 py-1.5 text-[11px] font-mono tabular-nums space-y-1">
          <div className="text-[10px] text-[#94A3B8]" data-testid="matrix-evidence-coverage">
            {derived
              ? patternScopeLabel(tensor.wmapTile!)
              : `${available.toLocaleString()} / ${declared.toLocaleString()} own matrix positions`}
            {rows > 2048 || cols > 2048 ? ' · sampled raster, exact pointer index' : ''}
          </div>
          {!derived && (
            <EncodingLegend
              compact
              ariaLabel="Heatmap diagnostic pattern legend"
              items={[
                { tokenKey: 'unavailable', label: 'Hatch: unavailable' },
                { tokenKey: 'nonfinite', label: 'Crosshatch: non-finite' },
                { tokenKey: 'blast_radius', label: 'Dotted brackets: blast radius' },
              ]}
            />
          )}
          {hover ? (
            <div className="flex items-center gap-3">
              <span className="text-[#22D3EE]">
                [{hover.row}, {hover.col}]
              </span>
              <span className="text-[#F8FAFC]">{matrixEvidenceText(hover.val,formatNumber)}{derived?" · pooled mean":""}</span>
              {hover.val!==undefined&&hover.baseVal!==undefined&&Number.isFinite(hover.val)&&Number.isFinite(hover.baseVal)&&Math.abs(hover.val-hover.baseVal)>1e-7&&(
                <span className="text-[#F59E0B]">
                  Δ {formatNumber(hover.val - hover.baseVal)}
                </span>
              )}
            </div>
          ) : (
            <span className="text-[#94A3B8]">
              {derived?"Derived tile":"Matrix"} {rows}×{cols} · Selected [{selectedCell.row}, {selectedCell.col}] {!derived?" · Shift-drag to select slice":""}
            </span>
          )}
        </div>
      </div>
    </div>
  );
};
