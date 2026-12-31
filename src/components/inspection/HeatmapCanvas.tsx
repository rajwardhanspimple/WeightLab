import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { Maximize2, MousePointerClick, SlidersHorizontal, SquareDashedMousePointer, ZoomIn, ZoomOut } from 'lucide-react';
import { ColormapName, formatNumber, sampleColormap, valueToNormalized } from '../../core/visualization/colormaps';
import { SliceRegion, TensorRecord } from '../../core/types';
import {matrixEvidence,matrixEvidenceText,patternScopeLabel,valueAt} from '../../core/storage/matrixEvidence';
import { AccessibleChartFrame } from '../a11y/AccessibleChartFrame';
import { useGridChartKeyboardNav } from '../a11y/useChartKeyboardNav';
import { createCachedCanvasPattern, VISUAL_ENCODING_TOKENS } from '../../core/visualization/visualEncoding';
import { EncodingLegend } from '../a11y/EncodingLegend';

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
  const [sliceCornerA, setSliceCornerA] = useState<{ row: number; col: number } | null>(null);
  const [showSliceBounds, setShowSliceBounds] = useState(false);
  const [announcement, setAnnouncement] = useState('');
  const dragStartRef = useRef<{ row: number; col: number } | null>(null);
  const dragMovedRef = useRef(false);
  const kbSliceAnchorRef = useRef<{ row: number; col: number } | null>(null);
  const instructionsId = useId();

  const evidence=useMemo(()=>matrixEvidence(tensor,values,baseValues,selectedRegion.outerIndex),[tensor,values,baseValues,selectedRegion.outerIndex]);const {rows,cols,outerCount:outerSize,data,baseline,offset,derived,available,declared}=evidence;

  useEffect(() => {
    setSliceCornerA(null);
    kbSliceAnchorRef.current = null;
  }, [tensor.name, rows, cols, selectedRegion.outerIndex]);

  useEffect(() => {
    if (derived) {
      setTool('inspect');
      setShowSliceBounds(false);
      setSliceCornerA(null);
    }
  }, [derived]);

  const formatCellAnnouncement = useCallback(
    (row: number, col: number, extra?: string) => {
      const idx = offset + row * cols + col;
      const val = valueAt(data, idx);
      const baseVal = valueAt(baseline, idx);
      const valText = matrixEvidenceText(val, formatNumber);
      const deltaText =
        val !== undefined &&
        baseVal !== undefined &&
        Number.isFinite(val) &&
        Number.isFinite(baseVal) &&
        Math.abs(val - baseVal) > 1e-7
          ? `, delta ${formatNumber(val - baseVal)}`
          : '';
      return `Row ${row}, column ${col}, value ${valText}${deltaText}${extra ? `. ${extra}` : ''}`;
    },
    [baseline, cols, data, offset],
  );

  const isPartialRegion =
    selectedRegion.rowStart > 0 ||
    selectedRegion.rowEnd < rows - 1 ||
    selectedRegion.colStart > 0 ||
    selectedRegion.colEnd < cols - 1;

  const selectedCellValueText = useMemo(() => {
    const idx = offset + selectedCell.row * cols + selectedCell.col;
    return matrixEvidenceText(valueAt(data, idx), formatNumber);
  }, [cols, data, offset, selectedCell.col, selectedCell.row]);

  const canvasAriaLabel = useMemo(() => {
    const sliceSummary = isPartialRegion
      ? `, slice rows ${selectedRegion.rowStart} to ${selectedRegion.rowEnd}, columns ${selectedRegion.colStart} to ${selectedRegion.colEnd}`
      : '';
    return `${tensor.name} ${rows} by ${cols} heatmap. Selected cell row ${selectedCell.row}, column ${selectedCell.col}, value ${selectedCellValueText}${sliceSummary}.`;
  }, [isPartialRegion, rows, cols, selectedCell.col, selectedCell.row, selectedCellValueText, selectedRegion.colEnd, selectedRegion.colStart, selectedRegion.rowEnd, selectedRegion.rowStart, tensor.name]);

  const handleGridCellChange = useCallback(
    (nextRow: number, nextCol: number, shiftKey: boolean) => {
      onSelectCell(nextRow, nextCol);
      if (shiftKey && !derived) {
        const anchor = kbSliceAnchorRef.current ?? { row: selectedCell.row, col: selectedCell.col };
        kbSliceAnchorRef.current = anchor;
        const r0 = Math.min(anchor.row, nextRow);
        const r1 = Math.max(anchor.row, nextRow);
        const c0 = Math.min(anchor.col, nextCol);
        const c1 = Math.max(anchor.col, nextCol);
        onSelectRegion({
          rowStart: r0,
          rowEnd: r1,
          colStart: c0,
          colEnd: c1,
          outerIndex: selectedRegion.outerIndex,
        });
        setAnnouncement(
          formatCellAnnouncement(nextRow, nextCol, `Slice rows ${r0} to ${r1}, columns ${c0} to ${c1}`),
        );
      } else {
        kbSliceAnchorRef.current = null;
        setAnnouncement(formatCellAnnouncement(nextRow, nextCol));
      }
    },
    [derived, formatCellAnnouncement, onSelectCell, onSelectRegion, selectedCell.col, selectedCell.row, selectedRegion.outerIndex],
  );

  const handleGridActivate = useCallback(
    (row: number, col: number) => {
      if (!derived && tool === 'slice') {
        if (!sliceCornerA) {
          setSliceCornerA({ row, col });
          onSelectRegion({
            rowStart: row,
            rowEnd: row,
            colStart: col,
            colEnd: col,
            outerIndex: selectedRegion.outerIndex,
          });
          setAnnouncement(`Slice start corner set at row ${row}, column ${col}. Move to another cell and press Enter or click to finish slice.`);
        } else {
          const r0 = Math.min(sliceCornerA.row, row);
          const r1 = Math.max(sliceCornerA.row, row);
          const c0 = Math.min(sliceCornerA.col, col);
          const c1 = Math.max(sliceCornerA.col, col);
          onSelectRegion({
            rowStart: r0,
            rowEnd: r1,
            colStart: c0,
            colEnd: c1,
            outerIndex: selectedRegion.outerIndex,
          });
          setSliceCornerA(null);
          setAnnouncement(`Slice selected: rows ${r0} to ${r1}, columns ${c0} to ${c1}.`);
        }
      } else {
        onSelectCell(row, col);
        setAnnouncement(formatCellAnnouncement(row, col));
      }
    },
    [derived, formatCellAnnouncement, onSelectCell, onSelectRegion, selectedRegion.outerIndex, sliceCornerA, tool],
  );

  const { handleKeyDown: handleCanvasKeyDown } = useGridChartKeyboardNav({
    rows,
    cols,
    activeRow: selectedCell.row,
    activeCol: selectedCell.col,
    onCellChange: handleGridCellChange,
    onActivate: handleGridActivate,
    pageStep: Math.max(1, Math.min(16, Math.floor(rows / 8) || 1)),
  });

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
      if (start.row !== pos.row || start.col !== pos.col) {
        dragMovedRef.current = true;
      }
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
      // Single-pointer two-click slice completion if corner A was already anchored
      if (tool === 'slice' && !e.shiftKey && sliceCornerA) {
        const r0 = Math.min(sliceCornerA.row, pos.row);
        const r1 = Math.max(sliceCornerA.row, pos.row);
        const c0 = Math.min(sliceCornerA.col, pos.col);
        const c1 = Math.max(sliceCornerA.col, pos.col);
        onSelectCell(pos.row, pos.col);
        onSelectRegion({
          rowStart: r0,
          rowEnd: r1,
          colStart: c0,
          colEnd: c1,
          outerIndex: selectedRegion.outerIndex,
        });
        setSliceCornerA(null);
        dragStartRef.current = null;
        dragMovedRef.current = false;
        setAnnouncement(`Slice selected: rows ${r0} to ${r1}, columns ${c0} to ${c1}.`);
        return;
      }
      dragStartRef.current = pos;
      dragMovedRef.current = false;
      onSelectCell(pos.row, pos.col);
      onSelectRegion({
        rowStart: pos.row,
        rowEnd: pos.row,
        colStart: pos.col,
        colEnd: pos.col,
        outerIndex: selectedRegion.outerIndex,
      });
    } else {
      setSliceCornerA(null);
      onSelectCell(pos.row, pos.col);
      setAnnouncement(formatCellAnnouncement(pos.row, pos.col));
    }
  };

  const handleMouseUp = () => {
    if (!derived && tool === 'slice' && dragStartRef.current) {
      if (!dragMovedRef.current) {
        const anchor = dragStartRef.current;
        setSliceCornerA(anchor);
        setAnnouncement(`Slice start corner set at row ${anchor.row}, column ${anchor.col}. Click a second cell to complete slice.`);
      } else {
        setSliceCornerA(null);
        setAnnouncement(
          `Slice selected: rows ${selectedRegion.rowStart} to ${selectedRegion.rowEnd}, columns ${selectedRegion.colStart} to ${selectedRegion.colEnd}.`,
        );
      }
    }
    dragStartRef.current = null;
    dragMovedRef.current = false;
  };

  const updateNumericBound = (
    field: 'rowStart' | 'rowEnd' | 'colStart' | 'colEnd',
    rawValue: string,
  ) => {
    const parsed = Number.parseInt(rawValue, 10);
    if (Number.isNaN(parsed)) return;
    const isRow = field === 'rowStart' || field === 'rowEnd';
    const maxValIdx = Math.max(0, (isRow ? rows : cols) - 1);
    const clamped = Math.max(0, Math.min(maxValIdx, parsed));
    const next = { ...selectedRegion, [field]: clamped };
    if (next.rowStart > next.rowEnd) {
      if (field === 'rowStart') next.rowEnd = next.rowStart;
      else next.rowStart = next.rowEnd;
    }
    if (next.colStart > next.colEnd) {
      if (field === 'colStart') next.colEnd = next.colStart;
      else next.colStart = next.colEnd;
    }
    setSliceCornerA(null);
    onSelectRegion(next);
    setAnnouncement(
      `Slice updated: rows ${next.rowStart} to ${next.rowEnd}, columns ${next.colStart} to ${next.colEnd}.`,
    );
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
    <div className="w-full h-full flex flex-col bg-obsidian" data-testid="heatmap-canvas">
      {/* Compact toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b border-border-subtle bg-surface text-[11px] font-mono">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            aria-pressed={tool === 'inspect'}
            onClick={() => {
              setTool('inspect');
              setSliceCornerA(null);
            }}
            className={`px-2 py-1 rounded flex items-center gap-1 border cursor-pointer ${
              tool === 'inspect'
                ? 'bg-accent-cyan/20 border-accent-cyan text-accent-cyan-bright'
                : 'bg-surface-elevated border-control-border hover:border-control-border-hover text-text-muted'
            }`}
          >
            <MousePointerClick className="w-3.5 h-3.5" aria-hidden="true" />
            Pick Cell
          </button>
          <button
            type="button"
            disabled={derived}
            aria-pressed={tool === 'slice'}
            onClick={() => {
              setTool('slice');
              setSliceCornerA(null);
            }}
            className={`px-2 py-1 rounded flex items-center gap-1 border cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
              tool === 'slice'
                ? 'bg-accent-cyan/20 border-accent-cyan text-accent-cyan-bright'
                : 'bg-surface-elevated border-control-border hover:border-control-border-hover text-text-muted'
            }`}
          >
            <SquareDashedMousePointer className="w-3.5 h-3.5" aria-hidden="true" />
            Drag Slice
          </button>
          {!derived && (
            <button
              type="button"
              aria-pressed={showSliceBounds}
              onClick={() => setShowSliceBounds((v) => !v)}
              className={`px-2 py-1 rounded flex items-center gap-1 border cursor-pointer ${
                showSliceBounds
                  ? 'bg-accent-cyan/20 border-accent-cyan text-accent-cyan-bright'
                  : 'bg-surface-elevated border-border-subtle text-text-muted'
              }`}
              aria-label="Toggle numeric slice bounds controls"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" aria-hidden="true" />
              Bounds
            </button>
          )}
          {outerSize > 1 && (
            <label className="flex items-center gap-1.5 text-text-muted ml-2">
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
                className="w-14 bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-text-bright"
              />
            </label>
          )}
        </div>

        <div className="flex items-center gap-3">
          <div className="hidden sm:flex items-center gap-1.5 text-[10px] text-text-muted tabular-nums">
            <span>{formatNumber(minVal, 3)}</span>
            <div className="w-24 h-2.5 rounded-sm border border-border-subtle" style={{ background: legendGradient }} />
            <span>{formatNumber(maxVal, 3)}</span>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, z - 0.25))}
              className="p-1 rounded bg-surface-elevated hover:bg-surface-hover text-text-primary"
              aria-label="Zoom out heatmap"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="px-1 text-text-muted tabular-nums">{Math.round(zoom * 100)}%</span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(4, z + 0.25))}
              className="p-1 rounded bg-surface-elevated hover:bg-surface-hover text-text-primary"
              aria-label="Zoom in heatmap"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              className="p-1 rounded bg-surface-elevated hover:bg-surface-hover text-text-primary"
              aria-label="Reset heatmap zoom"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Single-pointer / keyboard numeric slice bounds bar (WCAG 2.2 SC 2.5.7 G219) */}
      {!derived && (showSliceBounds || tool === 'slice') && (
        <div
          role="group"
          aria-label="Slice region numeric bounds"
          className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 border-b border-border-subtle bg-surface-deep text-[10.5px] font-mono text-text-muted"
        >
          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-1">
              <span>R0</span>
              <input
                type="number"
                aria-label="Slice row start"
                min={0}
                max={Math.max(0, rows - 1)}
                value={selectedRegion.rowStart}
                onChange={(e) => updateNumericBound('rowStart', e.target.value)}
                className="w-14 bg-surface-elevated border border-border-subtle rounded px-1.5 py-0.5 text-text-bright tabular-nums"
              />
            </label>
            <label className="flex items-center gap-1">
              <span>R1</span>
              <input
                type="number"
                aria-label="Slice row end"
                min={0}
                max={Math.max(0, rows - 1)}
                value={selectedRegion.rowEnd}
                onChange={(e) => updateNumericBound('rowEnd', e.target.value)}
                className="w-14 bg-surface-elevated border border-border-subtle rounded px-1.5 py-0.5 text-text-bright tabular-nums"
              />
            </label>
            <label className="flex items-center gap-1">
              <span>C0</span>
              <input
                type="number"
                aria-label="Slice column start"
                min={0}
                max={Math.max(0, cols - 1)}
                value={selectedRegion.colStart}
                onChange={(e) => updateNumericBound('colStart', e.target.value)}
                className="w-14 bg-surface-elevated border border-border-subtle rounded px-1.5 py-0.5 text-text-bright tabular-nums"
              />
            </label>
            <label className="flex items-center gap-1">
              <span>C1</span>
              <input
                type="number"
                aria-label="Slice column end"
                min={0}
                max={Math.max(0, cols - 1)}
                value={selectedRegion.colEnd}
                onChange={(e) => updateNumericBound('colEnd', e.target.value)}
                className="w-14 bg-surface-elevated border border-border-subtle rounded px-1.5 py-0.5 text-text-bright tabular-nums"
              />
            </label>
            <button
              type="button"
              onClick={() => {
                setSliceCornerA(null);
                onSelectRegion({
                  rowStart: 0,
                  rowEnd: Math.max(0, rows - 1),
                  colStart: 0,
                  colEnd: Math.max(0, cols - 1),
                  outerIndex: selectedRegion.outerIndex,
                });
                setAnnouncement(`Slice reset to full matrix 0 to ${rows - 1} by 0 to ${cols - 1}.`);
              }}
              className="px-2 py-0.5 rounded bg-surface-elevated hover:bg-surface-hover border border-border-subtle text-text-primary cursor-pointer"
            >
              Reset Slice
            </button>
          </div>
          {sliceCornerA && (
            <span className="text-accent-cyan-bright">
              Corner 1: [{sliceCornerA.row}, {sliceCornerA.col}] · click or press Enter on Corner 2
            </span>
          )}
        </div>
      )}

      {/* Canvas Container */}
      <AccessibleChartFrame
        announcement={announcement}
        descriptionId={instructionsId}
        instructions={
          derived
            ? 'Use arrow keys to step across cells, Home and End for row edges, PageUp and PageDown to jump rows.'
            : 'Use arrow keys to step across cells, Shift plus arrow keys to expand a slice, or activate Slice mode to click two corners or enter numeric bounds.'
        }
        className="relative flex-1 overflow-hidden flex flex-col"
      >
      <div ref={containerRef} className="relative flex-1 overflow-hidden">
        <canvas
          ref={canvasRef}
          tabIndex={0}
          role="application"
          aria-roledescription="interactive matrix heatmap"
          aria-label={canvasAriaLabel}
          aria-describedby={instructionsId}
          className="w-full h-full block cursor-crosshair focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-cyan-bright focus-visible:ring-inset"
          onKeyDown={handleCanvasKeyDown}
          onMouseMove={handleMouseMove}
          onMouseDown={handleMouseDown}
          onMouseUp={handleMouseUp}
          onMouseLeave={() => {
            setHover(null);
            dragStartRef.current = null;
            dragMovedRef.current = false;
          }}
        />

        {/* Probe HUD */}
        <div className="pointer-events-none absolute bottom-3 left-3 bg-surface border border-border-subtle rounded px-2.5 py-1.5 text-[11px] font-mono tabular-nums space-y-1">
          <div className="text-[10px] text-text-muted" data-testid="matrix-evidence-coverage">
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
              <span className="text-accent-cyan-bright">
                [{hover.row}, {hover.col}]
              </span>
              <span className="text-text-bright">{matrixEvidenceText(hover.val,formatNumber)}{derived?" · pooled mean":""}</span>
              {hover.val!==undefined&&hover.baseVal!==undefined&&Number.isFinite(hover.val)&&Number.isFinite(hover.baseVal)&&Math.abs(hover.val-hover.baseVal)>1e-7&&(
                <span className="text-accent-amber">
                  Δ {formatNumber(hover.val - hover.baseVal)}
                </span>
              )}
            </div>
          ) : (
            <span className="text-text-muted">
              {derived?"Derived tile":"Matrix"} {rows}×{cols} · Selected [{selectedCell.row}, {selectedCell.col}] {!derived?" · Arrows to step · Shift+Arrows or Slice mode for bounds":""}
            </span>
          )}
        </div>
      </div>
      </AccessibleChartFrame>
    </div>
  );
};
