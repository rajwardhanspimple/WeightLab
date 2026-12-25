import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Maximize2, MousePointerClick, SquareDashedMousePointer, ZoomIn, ZoomOut } from 'lucide-react';
import { ColormapName, formatNumber, sampleColormap, valueToNormalized } from '../core/colormaps';
import { SliceRegion, TensorRecord } from '../core/types';
import {matrixEvidence,matrixEvidenceText,patternScopeLabel,valueAt} from '../core/matrixEvidence';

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

  // Pre-build offscreen ImageData bitmap for instant zoom/overlay redraws
  const offscreenCanvas = useMemo(() => {
    const off = document.createElement('canvas');
    const rasterCols=Math.max(1,Math.min(cols,2048)),rasterRows=Math.max(1,Math.min(rows,2048));
    off.width=rasterCols;off.height=rasterRows;
    const ctx = off.getContext('2d');
    if (!ctx) return off;
    const img=ctx.createImageData(rasterCols,rasterRows);
    const pixels=img.data;
    const baseOff=offset;
    const diverging = colormap !== 'viridis';

    for(let y=0;y<rasterRows;y++){
      const r=Math.floor((y+.5)*rows/rasterRows),rowStart=baseOff+r*cols;
      for(let x=0;x<rasterCols;x++){
        const c=Math.floor((x+.5)*cols/rasterCols),v=valueAt(data,rowStart+c),p=(y*rasterCols+x)*4;
        if(v===undefined){pixels[p]=47;pixels[p+1]=57;pixels[p+2]=73;pixels[p+3]=255;}
        else if (!Number.isFinite(v)) {
          pixels[p] = 244;
          pixels[p + 1] = 63;
          pixels[p + 2] = 94;
          pixels[p + 3] = 255;
        } else {
          const t = valueToNormalized(v, minVal, maxVal, diverging);
          const rgb = sampleColormap(t, colormap);
          pixels[p] = rgb.r;
          pixels[p + 1] = rgb.g;
          pixels[p + 2] = rgb.b;
          pixels[p + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
    return off;
  }, [data, rows,cols,minVal,maxVal,colormap,offset]);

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
      ctx.drawImage(offscreenCanvas, x0, y0, drawW, drawH);

      // Subtle border around matrix
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 1;
      ctx.strokeRect(x0 - 0.5, y0 - 0.5, drawW + 1, drawH + 1);

      const cellW = drawW / Math.max(1, cols);
      const cellH = drawH / Math.max(1, rows);

      // Blast-radius amber highlight
      if (blastRadiusCoords.length > 0) {
        ctx.fillStyle = 'rgba(245, 158, 11, 0.34)';
        ctx.strokeStyle = '#F59E0B';
        ctx.lineWidth = 1;
        for (const [br, bc] of blastRadiusCoords) {
          const rx = x0 + bc * cellW;
          const ry = y0 + br * cellH;
          ctx.fillRect(rx, ry, Math.max(1.5, cellW), Math.max(1.5, cellH));
        }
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
  }, [offscreenCanvas, zoom, rows, cols, selectedCell, selectedRegion, blastRadiusCoords, hover]);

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
              tool ==='inspect'
                ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#22D3EE]'
                : 'bg-[#141B29] border-control-border hover:border-control-border-hover text-[#94A3B8]'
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
              tool ==='slice'
                ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#22D3EE]'
                : 'bg-[#141B29] border-control-border hover:border-control-border-hover text-[#94A3B8]'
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
                className="w-14 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[#F8FAFC]"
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
        <div className="pointer-events-none absolute bottom-3 left-3 bg-[#0E131D] border border-border-subtle rounded px-2.5 py-1.5 text-[11px] font-mono tabular-nums">
          <div className="text-[10px] text-[#94A3B8]" data-testid="matrix-evidence-coverage">{derived?patternScopeLabel(tensor.wmapTile!):`${available.toLocaleString()} / ${declared.toLocaleString()} own matrix positions · grey unavailable · pink nonfinite`}{rows>2048||cols>2048?" · sampled raster, exact pointer index":""}</div>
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
