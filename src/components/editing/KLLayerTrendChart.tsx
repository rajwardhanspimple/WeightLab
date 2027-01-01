import { MouseEvent, useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { getCssColorToken } from '../../core/interface/contrastMode';
import { CrossLayerKLTrendPoint, CrossLayerKLTrendReport } from '../../engines/experts/expertEvaluator';
import { VISUAL_ENCODING_TOKENS } from '../../core/visualization/visualEncoding';
import { useContrastRevision } from '../../state/useContrastMode';
import { AccessibleChartFrame } from '../a11y/AccessibleChartFrame';
import { useChartKeyboardNav } from '../a11y/useChartKeyboardNav';
import { EncodingLegend } from '../a11y/EncodingLegend';

interface KLLayerTrendChartProps {
  report: CrossLayerKLTrendReport;
  selectedLayer: number;
  onSelectLayer: (layerIndex: number) => void;
}

const CHART_HEIGHT = 136;
const PAD_LEFT = 34;
const PAD_RIGHT = 10;
const PAD_TOP = 14;
const PAD_BOTTOM = 22;

export function KLLayerTrendChart({
  report,
  selectedLayer,
  onSelectLayer,
}: KLLayerTrendChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [canvasWidth, setCanvasWidth] = useState<number>(360);
  const [hoverLayer, setHoverLayer] = useState<number | null>(null);
  const [focusedIdx, setFocusedIdx] = useState<number | null>(null);
  const [announcement, setAnnouncement] = useState('');
  const instructionsId = useId();
  const contrastRevision = useContrastRevision();

  const selectedIdx = useMemo(() => {
    const idx = report.points.findIndex((p) => p.layerIndex === selectedLayer);
    return idx >= 0 ? idx : 0;
  }, [report.points, selectedLayer]);

  const activeKeyboardIdx = focusedIdx ?? selectedIdx;
  const focusedPoint: CrossLayerKLTrendPoint | undefined =
    focusedIdx !== null ? report.points[focusedIdx] : undefined;

  const formatLayerSummary = useCallback((pt: CrossLayerKLTrendPoint, selected = false) => {
    return `${selected ? 'Selected ' : ''}Layer blk.${pt.layerIndex}, ${pt.depthZone} depth, mean KL ${pt.meanKL.toFixed(3)}, peak KL ${pt.maxKL.toFixed(3)}, ${pt.degradingCount} of ${pt.sampledExperts} degrading${pt.modifiedCount > 0 ? `, ${pt.modifiedCount} modified` : ''}`;
  }, []);

  const { handleKeyDown: handleTrendKeyDown } = useChartKeyboardNav({
    count: report.points.length,
    activeIndex: activeKeyboardIdx,
    orientation: 'horizontal',
    onIndexChange: (nextIdx) => {
      setFocusedIdx(nextIdx);
      const pt = report.points[nextIdx];
      if (pt) {
        setHoverLayer(pt.layerIndex);
        setAnnouncement(formatLayerSummary(pt));
      }
    },
    onActivate: (idx) => {
      const pt = report.points[idx];
      if (pt) {
        onSelectLayer(pt.layerIndex);
        setAnnouncement(formatLayerSummary(pt, true));
      }
    },
  });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      const w = Math.max(240, Math.floor(el.clientWidth));
      setCanvasWidth(w);
    };
    update();
    if (typeof ResizeObserver !== 'undefined') {
      const obs = new ResizeObserver(update);
      obs.observe(el);
      return () => obs.disconnect();
    }
    return undefined;
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || report.points.length === 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(canvasWidth * dpr);
    canvas.height = Math.round(CHART_HEIGHT * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Clear dark surface
    ctx.fillStyle = '#090D15';
    ctx.fillRect(0, 0, canvasWidth, CHART_HEIGHT);

    const plotW = Math.max(40, canvasWidth - PAD_LEFT - PAD_RIGHT);
    const plotH = Math.max(30, CHART_HEIGHT - PAD_TOP - PAD_BOTTOM);
    const pts = report.points;
    const n = pts.length;

    const maxY = Math.max(
      0.35,
      report.degradingThreshold * 1.35,
      ...pts.map((p) => Math.max(p.meanKL * 1.15, p.maxKL * 0.72)),
    );

    const xOf = (idx: number) =>
      n <= 1 ? PAD_LEFT + plotW * 0.5 : PAD_LEFT + (idx / (n - 1)) * plotW;
    const yOf = (val: number) =>
      PAD_TOP + plotH - Math.max(0, Math.min(1, val / maxY)) * plotH;

    // 1. Subtle tint over worst degrading depth zone (only when non-zero KL)
    if (report.overallMaxKL > 1e-4) {
      const worstZone = report.depthZones.find((z) => z.zone === report.worstDepthZone);
      if (worstZone) {
        const startI = pts.findIndex((p) => p.layerIndex === worstZone.layerStart);
        const endI = pts.findIndex((p) => p.layerIndex === worstZone.layerEnd);
        if (startI >= 0 && endI >= startI) {
          const zx0 = xOf(startI);
          const zx1 = xOf(endI);
          ctx.fillStyle = 'rgba(244, 63, 94, 0.07)';
          ctx.fillRect(zx0, PAD_TOP, Math.max(4, zx1 - zx0), plotH);
        }
      }
    }

    // 2. Horizontal gridlines & Y labels
    const mutedLabelColor = getCssColorToken('--color-text-muted', '#94A3B8');
    const subtleBorderColor = getCssColorToken('--color-border-subtle', '#1E293B');
    ctx.strokeStyle = subtleBorderColor;
    ctx.lineWidth = 1;
    ctx.fillStyle = mutedLabelColor;
    ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    const yTicks = [0, maxY * 0.5, maxY];
    for (const tv of yTicks) {
      const y = Math.round(yOf(tv)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(PAD_LEFT, y);
      ctx.lineTo(PAD_LEFT + plotW, y);
      ctx.stroke();
      ctx.fillText(tv.toFixed(tv >= 2 ? 1 : 2), PAD_LEFT - 5, y);
    }

    // 3. Degrading threshold dotted horizontal reference line
    if (report.degradingThreshold <= maxY) {
      const ty = Math.round(yOf(report.degradingThreshold)) + 0.5;
      ctx.save();
      ctx.setLineDash([...VISUAL_ENCODING_TOKENS.kl_threshold.dashArray]);
      ctx.strokeStyle = VISUAL_ENCODING_TOKENS.kl_threshold.color;
      ctx.globalAlpha = 0.72;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(PAD_LEFT, ty);
      ctx.lineTo(PAD_LEFT + plotW, ty);
      ctx.stroke();
      ctx.restore();
    }

    // 4. Max-KL peak envelope (dashed line from shared visual encoding token)
    ctx.save();
    ctx.setLineDash([...VISUAL_ENCODING_TOKENS.kl_max.dashArray]);
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = xOf(i);
      const y = yOf(Math.min(maxY, pts[i].maxKL));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = VISUAL_ENCODING_TOKENS.kl_max.color;
    ctx.globalAlpha = 0.78;
    ctx.lineWidth = 1.35;
    ctx.stroke();
    ctx.restore();

    // 5. Mean-KL gradient area fill + crisp solid trend line
    const grad = ctx.createLinearGradient(0, PAD_TOP, 0, PAD_TOP + plotH);
    grad.addColorStop(0, 'rgba(6, 182, 212, 0.28)');
    grad.addColorStop(1, 'rgba(6, 182, 212, 0.02)');
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = xOf(i);
      const y = yOf(pts[i].meanKL);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.lineTo(xOf(n - 1), PAD_TOP + plotH);
    ctx.lineTo(xOf(0), PAD_TOP + plotH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.save();
    ctx.setLineDash([...VISUAL_ENCODING_TOKENS.kl_mean.dashArray]);
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = xOf(i);
      const y = yOf(pts[i].meanKL);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = VISUAL_ENCODING_TOKENS.kl_mean.color;
    ctx.lineWidth = 1.85;
    ctx.stroke();
    ctx.restore();

    // 6. Selected layer vertical cursor + Hover cursor
    const drawCursor = (layerIdx: number, color: string, dashed: boolean) => {
      const pos = pts.findIndex((p) => p.layerIndex === layerIdx);
      if (pos < 0) return;
      const cx = xOf(pos);
      ctx.save();
      if (dashed) ctx.setLineDash([2, 2]);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, PAD_TOP);
      ctx.lineTo(cx, PAD_TOP + plotH);
      ctx.stroke();
      ctx.restore();
    };
    drawCursor(selectedLayer, 'rgba(34, 211, 238, 0.85)', false);
    if (hoverLayer !== null && hoverLayer !== selectedLayer) {
      drawCursor(hoverLayer, 'rgba(148, 163, 184, 0.6)', true);
    }

    // 7. Distinct point shapes: Swapped (square), Modified (diamond), Hotspot (triangle)
    for (let i = 0; i < n; i++) {
      const p = pts[i];
      const x = xOf(i);
      const y = yOf(p.meanKL);
      if (p.modifiedCount > 0 && p.swappedCount > 0) {
        const half = 3.6;
        ctx.fillStyle = VISUAL_ENCODING_TOKENS.kl_swapped.color;
        ctx.strokeStyle = '#F8FAFC';
        ctx.lineWidth = 0.9;
        ctx.fillRect(x - half, y - half, half * 2, half * 2);
        ctx.strokeRect(x - half, y - half, half * 2, half * 2);
      } else if (p.modifiedCount > 0) {
        ctx.fillStyle = VISUAL_ENCODING_TOKENS.kl_modified.color;
        ctx.strokeStyle = '#F8FAFC';
        ctx.lineWidth = 0.9;
        ctx.beginPath();
        ctx.moveTo(x, y - 4.6);
        ctx.lineTo(x + 4.6, y);
        ctx.lineTo(x, y + 4.6);
        ctx.lineTo(x - 4.6, y);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else if (p.isHotspot) {
        ctx.fillStyle = VISUAL_ENCODING_TOKENS.kl_hotspot.color;
        ctx.strokeStyle = '#F8FAFC';
        ctx.lineWidth = 0.9;
        ctx.beginPath();
        ctx.moveTo(x, y - 4.2);
        ctx.lineTo(x + 4.1, y + 3.4);
        ctx.lineTo(x - 4.1, y + 3.4);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
      if (p.layerIndex === selectedLayer) {
        ctx.strokeStyle = '#F8FAFC';
        ctx.fillStyle = '#06B6D4';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x, y, 3.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    // 8. X-axis block ticks (Early / Mid / Deep)
    ctx.fillStyle = mutedLabelColor;
    ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const xTickIndices =
      n <= 4
        ? pts.map((_, i) => i)
        : [0, Math.floor((n - 1) * 0.33), Math.floor((n - 1) * 0.66), n - 1];
    for (const ti of xTickIndices) {
      const p = pts[ti];
      if (!p) continue;
      ctx.fillText(`L${p.layerIndex}`, xOf(ti), PAD_TOP + plotH + 6);
    }

    ctx.restore();
  }, [report, canvasWidth, selectedLayer, hoverLayer, contrastRevision]);

  const resolveLayerFromEvent = (e: MouseEvent<HTMLCanvasElement>): number | null => {
    if (report.points.length === 0) return null;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const plotW = Math.max(40, canvasWidth - PAD_LEFT - PAD_RIGHT);
    const norm = Math.max(0, Math.min(1, (x - PAD_LEFT) / plotW));
    const idx = Math.round(norm * (report.points.length - 1));
    return report.points[idx]?.layerIndex ?? null;
  };

  const activePoint: CrossLayerKLTrendPoint | undefined =
    focusedPoint ??
    report.points.find((p) => p.layerIndex === (hoverLayer ?? selectedLayer)) ??
    report.points[0];

  const minLayer = report.points[0]?.layerIndex ?? 0;
  const maxLayer = report.points[report.points.length - 1]?.layerIndex ?? 0;
  const currentLayerVal = activePoint?.layerIndex ?? selectedLayer;

  return (
    <AccessibleChartFrame
      announcement={announcement}
      descriptionId={instructionsId}
      instructions="Use Left and Right arrow keys, Home, or End to step through layers. Press Enter or Space to select the focused layer."
    >
    <div ref={containerRef} className="space-y-1.5">
      <div className="relative rounded border border-border-subtle overflow-hidden bg-obsidian">
        <canvas
          ref={canvasRef}
          tabIndex={0}
          role="slider"
          aria-label="Cross-layer KL-divergence trend chart"
          aria-describedby={instructionsId}
          aria-valuemin={minLayer}
          aria-valuemax={maxLayer}
          aria-valuenow={currentLayerVal}
          aria-valuetext={activePoint ? formatLayerSummary(activePoint) : undefined}
          style={{ width: `${canvasWidth}px`, height: `${CHART_HEIGHT}px` }}
          className="block cursor-crosshair focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-cyan-bright focus-visible:ring-inset"
          onFocus={() => {
            setFocusedIdx(selectedIdx);
            const pt = report.points[selectedIdx];
            if (pt) setAnnouncement(formatLayerSummary(pt));
          }}
          onBlur={() => {
            setFocusedIdx(null);
            setHoverLayer(null);
          }}
          onKeyDown={(e) => handleTrendKeyDown(e, activeKeyboardIdx)}
          onMouseMove={(e) => setHoverLayer(resolveLayerFromEvent(e))}
          onMouseLeave={() => {
            if (focusedIdx === null) setHoverLayer(null);
          }}
          onClick={(e) => {
            const layerIdx = resolveLayerFromEvent(e);
            if (layerIdx !== null) {
              onSelectLayer(layerIdx);
              const pt = report.points.find((p) => p.layerIndex === layerIdx);
              if (pt) setAnnouncement(formatLayerSummary(pt, true));
            }
          }}
        />
      </div>

      {/* Shared non-color encoding legend below chart */}
      <EncodingLegend
        compact
        ariaLabel="KL trend chart legend"
        items={['kl_mean', 'kl_max', 'kl_threshold', 'kl_hotspot', 'kl_modified', 'kl_swapped']}
      />

      {/* Live readout for hovered or selected layer */}
      {activePoint && (
        <div className="flex items-center justify-between text-[10px] font-mono text-text-muted tabular-nums">
          <span>
            <strong className="text-accent-cyan-bright">blk.{activePoint.layerIndex}</strong> ({activePoint.depthZone}) ·
            Mean <span className="text-text-bright">{activePoint.meanKL.toFixed(3)}</span> ·
            Peak <span className="text-accent-amber">{activePoint.maxKL.toFixed(3)}</span>
          </span>
          <span className="flex items-center gap-1.5">
            {activePoint.modifiedCount > 0 && (
              <span className="text-accent-violet-soft">
                {activePoint.modifiedCount} mod
              </span>
            )}
            <span className={activePoint.isHotspot ? 'text-status-hazard-soft' : 'text-text-muted'}>
              {activePoint.degradingCount}/{activePoint.sampledExperts} deg
            </span>
          </span>
        </div>
      )}
    </div>
    </AccessibleChartFrame>
  );
}
