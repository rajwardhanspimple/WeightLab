import React, { useState } from 'react';
import { formatNumber } from '../core/colormaps';
import { TensorRecord, TensorStats } from '../core/types';

interface DistributionViewProps {
  tensor: TensorRecord;
  stats: TensorStats;
  onJumpToCell: (row: number, col: number) => void;
}

export const DistributionView: React.FC<DistributionViewProps> = ({ tensor, stats, onJumpToCell }) => {
  const [logScale, setLogScale] = useState(false);

  const bins = stats.histBins;
  const baseBins = stats.baselineBins;
  const nBins = Math.max(1, bins.length);
  const rawMax = Math.max(
    1,
    ...bins,
    ...(baseBins ? baseBins : [0]),
  );

  const heightFor = (count: number) => {
    if (count <= 0) return 0;
    if (logScale) {
      return Math.log10(count + 1) / Math.log10(rawMax + 1);
    }
    return count / rawMax;
  };

  const span = Math.max(1e-7, stats.histMax - stats.histMin);
  const xForValue = (v: number) => {
    const t = Math.max(0, Math.min(1, (v - stats.histMin) / span));
    return 44 + t * 536;
  };

  const quantileList: { label: string; val: number; color: string }[] = [
    { label: 'P1', val: stats.quantiles.p1, color: '#64748B' },
    { label: 'P5', val: stats.quantiles.p5, color: '#94A3B8' },
    { label: 'P50', val: stats.quantiles.p50, color: '#22D3EE' },
    { label: 'P95', val: stats.quantiles.p95, color: '#94A3B8' },
    { label: 'P99', val: stats.quantiles.p99, color: '#F59E0B' },
  ];

  const statRows: { label: string; value: string; accent?: string }[] = [
    { label: 'Min', value: formatNumber(stats.min) },
    { label: 'Max', value: formatNumber(stats.max) },
    { label: 'Mean', value: formatNumber(stats.mean) },
    { label: 'Std Dev', value: formatNumber(stats.std) },
    { label: 'RMS', value: formatNumber(stats.rms) },
    { label: 'L2 Norm', value: formatNumber(stats.l2Norm, 4) },
    { label: 'Sparsity', value: `${(stats.sparsity * 100).toFixed(2)}%` },
    { label: 'NaN / Inf', value: `${stats.nanCount} / ${stats.infCount}`, accent: stats.nanCount + stats.infCount > 0 ? 'text-[#F43F5E]' : undefined },
  ];

  return (
    <div className="w-full h-full overflow-y-auto bg-[#07090E] p-4 space-y-4" data-testid="distribution-view">
      {/* Histogram Card */}
      <div className="bg-[#0E131D] border border-[#1E293B] rounded-md p-4">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="text-sm font-semibold text-[#F8FAFC] font-display">Weight Value Distribution</h3>
            <p className="text-[11px] font-mono text-[#94A3B8] mt-0.5">
              {tensor.name} · {stats.count.toLocaleString()} finite samples
              {baseBins && <span className="text-[#F59E0B]"> · Ghosted baseline overlay active</span>}
            </p>
          </div>
          <div className="flex items-center gap-1 text-[11px] font-mono">
            <button
              type="button"
              onClick={() => setLogScale(false)}
              className={`px-2 py-1 rounded border ${
                !logScale
                  ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#22D3EE]'
                  : 'bg-[#141B29] border-[#1E293B] text-[#94A3B8]'
              }`}
            >
              Linear
            </button>
            <button
              type="button"
              onClick={() => setLogScale(true)}
              className={`px-2 py-1 rounded border ${
                logScale
                  ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#22D3EE]'
                  : 'bg-[#141B29] border-[#1E293B] text-[#94A3B8]'
              }`}
            >
              Log10
            </button>
          </div>
        </div>

        <svg viewBox="0 0 600 220" className="w-full h-56 block">
          {/* Horizontal gridlines */}
          {[0.25, 0.5, 0.75, 1].map((frac) => {
            const y = 188 - frac * 158;
            return (
              <line key={frac} x1={44} x2={580} y1={y} y2={y} stroke="#1E293B" strokeDasharray="3 3" strokeWidth={1} />
            );
          })}

          {/* Baseline ghosted bars (if modified) */}
          {baseBins &&
            baseBins.map((count, i) => {
              const barW = 536 / nBins;
              const h = heightFor(count) * 158;
              return (
                <rect
                  key={`b-${i}`}
                  x={44 + i * barW}
                  y={188 - h}
                  width={Math.max(1, barW - 1)}
                  height={h}
                  fill="#475569"
                  opacity={0.45}
                />
              );
            })}

          {/* Active histogram bars */}
          {bins.map((count, i) => {
            const barW = 536 / nBins;
            const h = heightFor(count) * 158;
            return (
              <rect
                key={`a-${i}`}
                x={44 + i * barW + 0.5}
                y={188 - h}
                width={Math.max(1, barW - 1.5)}
                height={h}
                fill={baseBins ? '#F59E0B' : '#06B6D4'}
                opacity={0.85}
              />
            );
          })}

          {/* Quantile reference lines */}
          {quantileList.map((q) => {
            const x = xForValue(q.val);
            return (
              <g key={q.label}>
                <line x1={x} x2={x} y1={24} y2={188} stroke={q.color} strokeWidth={1} strokeDasharray="2 2" />
                <text x={x} y={18} textAnchor="middle" fill={q.color} fontSize={9} fontFamily="JetBrains Mono, monospace">
                  {q.label}
                </text>
              </g>
            );
          })}

          {/* X-axis */}
          <line x1={44} x2={580} y1={188} y2={188} stroke="#334155" strokeWidth={1} />
          <text x={44} y={206} fill="#94A3B8" fontSize={10} fontFamily="JetBrains Mono, monospace">
            {formatNumber(stats.histMin, 3)}
          </text>
          <text x={312} y={206} textAnchor="middle" fill="#94A3B8" fontSize={10} fontFamily="JetBrains Mono, monospace">
            {formatNumber((stats.histMin + stats.histMax) / 2, 3)}
          </text>
          <text x={580} y={206} textAnchor="end" fill="#94A3B8" fontSize={10} fontFamily="JetBrains Mono, monospace">
            {formatNumber(stats.histMax, 3)}
          </text>
        </svg>
      </div>

      {/* Calibrated Statistics Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {statRows.map((s) => (
          <div key={s.label} className="bg-[#0E131D] border border-[#1E293B] rounded px-3 py-2">
            <div className="text-[10px] font-mono uppercase tracking-wider text-[#64748B]">{s.label}</div>
            <div className={`text-sm font-mono tabular-nums mt-0.5 font-medium ${s.accent ?? 'text-[#F8FAFC]'}`}>
              {s.value}
            </div>
          </div>
        ))}
      </div>

      {/* Top Outliers Table */}
      <div className="bg-[#0E131D] border border-[#1E293B] rounded-md overflow-hidden">
        <div className="px-3 py-2 border-b border-[#1E293B] flex items-center justify-between">
          <span className="text-xs font-semibold text-[#F8FAFC]">Top Magnitude Outliers</span>
          <span className="text-[10px] font-mono text-[#64748B]">Click row to inspect bit/block</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[11px] font-mono tabular-nums">
            <thead className="bg-[#141B29] text-[#94A3B8]">
              <tr>
                <th className="px-3 py-1.5 font-medium">Rank</th>
                <th className="px-3 py-1.5 font-medium">Coords [r, c]</th>
                <th className="px-3 py-1.5 font-medium">Value</th>
                <th className="px-3 py-1.5 font-medium">|Value| / Std</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1E293B]">
              {stats.topOutliers.slice(0, 10).map(([row, col, val], idx) => (
                <tr
                  key={`${row}-${col}-${idx}`}
                  onClick={() => onJumpToCell(row, col)}
                  className="hover:bg-[#141B29] cursor-pointer text-[#E2E8F0]"
                >
                  <td className="px-3 py-1.5 text-[#64748B]">#{idx + 1}</td>
                  <td className="px-3 py-1.5 text-[#22D3EE]">
                    [{row}, {col}]
                  </td>
                  <td className="px-3 py-1.5">{formatNumber(val)}</td>
                  <td className="px-3 py-1.5 text-[#F59E0B]">
                    {stats.std > 1e-8 ? `${(Math.abs(val) / stats.std).toFixed(2)}σ` : '—'}
                  </td>
                </tr>
              ))}
              {stats.topOutliers.length === 0 && (
                <tr>
                  <td colSpan={4} className="px-3 py-4 text-center text-[#64748B]">
                    No individual cell samples available in recorded .wmap LOD summary.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
