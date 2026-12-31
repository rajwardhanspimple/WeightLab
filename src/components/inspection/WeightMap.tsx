import { useLayoutEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight, ChevronUp } from 'lucide-react';
import { formatNumber } from '../../core/visualization/colormaps';
import type { wideWeights } from '../../core/storage/tensorValues';

type Cell = { row: number; col: number };
type Props = {
  values: Float32Array;
  base: Float32Array;
  wide?: ReturnType<typeof wideWeights>;
  offset: number;
  rows: number;
  cols: number;
  scale: number;
  numbers: boolean;
  cell: Cell;
  select: (cell: Cell) => void;
};

// A diverging scale with a brighter ramp around zero, where most weights lie.
export function weightColor(value: number, scale: number) {
  if (!Number.isFinite(value)) return '#ffb453';
  const t = Math.min(1, Math.abs(value) / scale) ** 0.39;
  const [r, g, b] = value < 0 ? [196, 123, 255] : [22, 255, 219];
  return `rgb(${28 + (r - 28) * t} ${34 + (g - 34) * t} ${56 + (b - 56) * t})`;
}

export function WeightMap({
  values,
  base,
  wide,
  offset,
  rows,
  cols,
  scale,
  numbers,
  cell,
  select,
}: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [hover, setHover] = useState<Cell | null>(null);
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize({ width, height });
    });
    observer.observe(canvas.current!);
    return () => observer.disconnect();
  }, []);

  // Bound draw work independently of the model size. Pages follow the selection.
  const { width, height } = size;
  const across = Math.min(cols, Math.max(1, Math.floor(width / (numbers ? (wide ? 184 : 83) : 4))));
  const down = Math.min(rows, Math.max(1, Math.floor(height / (numbers ? 34 : 4))));
  const left = cell.col - (cell.col % across);
  const top = cell.row - (cell.row % down);
  const nx = Math.min(across, cols - left);
  const ny = Math.min(down, rows - top);
  const dx = width / nx;
  const dy = height / ny;
  const clamp = (n: number, end: number) => Math.min(end - 1, Math.max(0, n));
  const move = (y: number, x: number) => {
    setHover(null);
    select({ row: clamp(cell.row + y, rows), col: clamp(cell.col + x, cols) });
  };

  useLayoutEffect(() => {
    const el = canvas.current!;
    const ctx = el.getContext('2d');
    if (!ctx || width < 1 || height < 1) return;
    const ratio = window.devicePixelRatio || 1;
    el.width = Math.round(width * ratio);
    el.height = Math.round(height * ratio);
    ctx.scale(ratio, ratio);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = '12px monospace';
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const index = offset + (top + y) * cols + left + x;
        const value = values[index];
        ctx.fillStyle = weightColor(value, scale);
        ctx.beginPath();
        ctx.roundRect(x * dx + 0.5, y * dy + 0.5, dx - 1, dy - 1, Math.min(2, dx / 6, dy / 6));
        ctx.fill();
        if (wide ? wide.changed(index) : index < base.length && !Object.is(base[index], value)) {
          const mark = Math.min(6, dx / 2, dy / 2);
          ctx.fillStyle = '#ffbc69';
          ctx.fillRect((x + 1) * dx - mark, y * dy, mark, mark);
        }
        if (numbers) {
          ctx.fillStyle =
            value / scale > 0.13 || Math.abs(value / scale) > 0.49 || !Number.isFinite(value)
              ? '#080b19'
              : '#ffffff';
          ctx.fillText(
            wide?.label(index) ?? formatNumber(value, 4),
            (x + 0.5) * dx,
            (y + 0.5) * dy,
            dx - 6,
          );
        }
      }
    }
  }, [width, height, dx, dy, nx, ny, left, top, numbers, scale, values, base, wide, offset, cols]);

  function point(event: React.MouseEvent<HTMLCanvasElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    return {
      col: left + clamp(Math.floor((event.clientX - box.left) / dx), nx),
      row: top + clamp(Math.floor((event.clientY - box.top) / dy), ny),
    };
  }
  const ticks = (count: number, step: number) =>
    Array.from({ length: Math.ceil(count / step) }, (_, index) => index * step);
  const stride = (space: number, step: number) =>
    2 ** Math.max(0, Math.ceil(Math.log2(space / (step || 1))));
  const preview =
    hover && hover.row >= top && hover.row < top + ny && hover.col >= left && hover.col < left + nx
      ? hover
      : cell;
  const previewIndex = offset + preview.row * cols + preview.col;
  const tooltip = wide?.label(previewIndex) ?? formatNumber(values[previewIndex], 6);
  const margin = Math.min(width / 2, 14 + tooltip.length * 4);
  const cx = (preview.col - left + 0.5) * dx;
  const cy = (preview.row - top + 0.5) * dy;

  return (
    <>
      <div className="wm-frame">
        <div className="wm-plot">
          {ticks(nx, stride(42, dx)).map((i) => (
            <span key={i} style={{ left: (i + 0.5) * dx, top: -16 }}>
              {left + i}
            </span>
          ))}
          {ticks(ny, stride(26, dy)).map((i) => (
            <span key={i} className="wm-row" style={{ right: '100%', top: (i + 0.5) * dy }}>
              {top + i}
            </span>
          ))}
          <canvas
            ref={canvas}
            tabIndex={0}
            role="application"
            aria-label="Weight matrix. Use the arrow keys to select a weight."
            aria-describedby="weight-reading"
            onMouseMove={(event) => {
              const next = point(event);
              if (next.row !== hover?.row || next.col !== hover.col) setHover(next);
            }}
            onMouseLeave={() => setHover(null)}
            onClick={(event) => {
              setHover(null);
              select(point(event));
            }}
            onKeyDown={(event) => {
              if (event.metaKey || event.ctrlKey || event.altKey) return;
              const arrows: Record<string, [number, number]> = {
                ArrowLeft: [0, -1],
                ArrowRight: [0, 1],
                ArrowUp: [-1, 0],
                ArrowDown: [1, 0],
              };
              if (!Object.hasOwn(arrows, event.key)) return;
              event.preventDefault();
              move(...arrows[event.key]);
            }}
          />
          <i
            className="wm-mark"
            style={{
              left: (cell.col - left + 0.5) * dx,
              top: (cell.row - top + 0.5) * dy,
              width: Math.max(dx, 9),
              height: Math.max(dy, 9),
            }}
          />
          {!numbers && width > 0 && (
            <output
              aria-hidden="true"
              className="wm-tip"
              style={{
                left: Math.min(width - margin, Math.max(cx, margin)),
                top: cy < 44 ? cy + 12 : cy - 41,
              }}
            >
              {tooltip}
            </output>
          )}
        </div>
      </div>
      {(down < rows || across < cols) && (
        <div className="wm-pages">
          {down < rows && (
            <>
              <button aria-label="Previous rows" disabled={!top} onClick={() => move(-down, 0)}>
                <ChevronUp />
              </button>
              Rows {top}–{top + ny - 1}
              <button
                aria-label="Next rows"
                disabled={top + ny === rows}
                onClick={() => move(down, 0)}
              >
                <ChevronDown />
              </button>
            </>
          )}
          {across < cols && (
            <>
              <button
                aria-label="Previous columns"
                disabled={!left}
                onClick={() => move(0, -across)}
              >
                <ChevronLeft />
              </button>
              Cols {left}–{left + nx - 1}
              <button
                aria-label="Next columns"
                disabled={left + nx === cols}
                onClick={() => move(0, across)}
              >
                <ChevronRight />
              </button>
            </>
          )}
        </div>
      )}
    </>
  );
}
