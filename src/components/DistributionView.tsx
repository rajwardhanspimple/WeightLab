import React, { useId, useState } from 'react';
import { AlertTriangle, CheckCircle2, ShieldAlert } from 'lucide-react';
import { formatNumber } from '../core/colormaps';
import { TensorRecord, TensorStats } from '../core/types';
import { SelectableRowTrigger, SelectableTableRow } from './a11y/SelectableTableRow';
import { getNamespacedPatternId, VISUAL_ENCODING_TOKENS } from '../core/visualEncoding';
import { EncodingLegend, EncodingSvgPatternDefs } from './EncodingLegend';

interface DistributionViewProps {
  tensor: TensorRecord;
  stats: TensorStats;
  onJumpToCell: (row: number, col: number) => void;
}

export const DistributionView: React.FC<DistributionViewProps> = ({ tensor, stats, onJumpToCell }) => {
  const [logScale, setLogScale] = useState(false);
  const histTitleId = useId();
  const histDescId = useId();
  const patternNamespace = useId();
  const baselinePatternId = getNamespacedPatternId(patternNamespace, 'dist_baseline');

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

  const kurtosis = stats.excessKurtosis ?? 0;
  const outlierPct = stats.outlier4SigmaPct ?? 0;
  const crestDb = stats.dynamicRangeDb ?? (stats.rms > 1e-12 ? 20 * Math.log10(Math.max(Math.abs(stats.min), Math.abs(stats.max)) / stats.rms) : 0);

  const healthVerdict: {
    status: 'critical' | 'warn' | 'nominal';
    label: string;
    detail: string;
  } =
    stats.nanCount + stats.infCount > 0
      ? {
          status: 'critical',
          label: 'Non-Finite Weight Alert',
          detail: `${stats.nanCount} NaN and ${stats.infCount} ±Inf values will destabilize activations and block verified export.`,
        }
      : kurtosis > 6 || outlierPct > 0.35
        ? {
            status: 'warn',
            label: 'Heavy-Tail Outlier Risk',
            detail: `Excess kurtosis κ = ${kurtosis.toFixed(2)} with ${outlierPct.toFixed(2)}% >4σ outliers (${crestDb.toFixed(1)} dB crest). High quantization clipping risk.`,
          }
        : stats.sparsity > 0.55
          ? {
              status: 'warn',
              label: 'High Zero Sparsity',
              detail: `${(stats.sparsity * 100).toFixed(1)}% exact zeros detected — verify whether pruning or zero-ablation was intentional.`,
            }
          : {
              status: 'nominal',
              label: 'Nominal Weight Distribution',
              detail: `Balanced tails (κ = ${kurtosis.toFixed(2)}, ${outlierPct.toFixed(2)}% >4σ) and ${crestDb.toFixed(1)} dB peak-to-RMS dynamic range.`,
            };

  const statRows: { label: string; value: string; accent?: string }[] = [
    { label: 'MIN', value: formatNumber(stats.min) },
    { label: 'MAX', value: formatNumber(stats.max) },
    { label: 'MEAN', value: formatNumber(stats.mean) },
    { label: 'STD DEV', value: formatNumber(stats.std) },
    { label: 'RMS', value: formatNumber(stats.rms) },
    { label: 'L2 NORM', value: formatNumber(stats.l2Norm, 4) },
    {
      label: 'KURTOSIS κ',
      value: kurtosis.toFixed(2),
      accent: kurtosis > 6 ? 'text-accent-amber' : 'text-status-nominal-bright',
    },
    {
      label: 'OUTLIERS >4σ',
      value: `${outlierPct.toFixed(2)}%`,
      accent: outlierPct > 0.35 ? 'text-accent-amber' : undefined,
    },
    { label: 'PEAK / RMS', value: `${crestDb.toFixed(1)} dB` },
    {
      label: 'SPARSITY',
      value: `${(stats.sparsity * 100).toFixed(2)}%`,
      accent: stats.sparsity > 0.55 ? 'text-accent-amber' : undefined,
    },
    { label: 'ZEROS', value: stats.zeroCount.toLocaleString() },
    {
      label: 'NAN / INF',
      value: `${stats.nanCount} / ${stats.infCount}`,
      accent: stats.nanCount + stats.infCount > 0 ? 'text-status-hazard' : 'text-status-nominal-bright',
    },
  ];

  return (
    <div className="w-full h-full overflow-y-auto bg-obsidian p-4 space-y-4" data-testid="distribution-view">
      {/* Tensor Weight Health Verdict Bar */}
      <div
        data-testid="tensor-health-verdict"
        className={`rounded-md border px-3.5 py-2.5 flex items-start justify-between gap-3 ${
          healthVerdict.status ==='critical'
            ? 'bg-surface-hazard border-status-hazard/50'
            : healthVerdict.status === 'warn'
              ? 'bg-surface-amber border-accent-amber/45'
              : 'bg-surface-nominal border-status-nominal/35'
        }`}
      >
        <div className="flex items-start gap-2.5 min-w-0">
          {healthVerdict.status === 'critical' ? (
            <ShieldAlert className="w-4 h-4 text-status-hazard shrink-0 mt-0.5" aria-hidden="true" />
          ) : healthVerdict.status === 'warn' ? (
            <AlertTriangle className="w-4 h-4 text-accent-amber shrink-0 mt-0.5" aria-hidden="true" />
          ) : (
            <CheckCircle2 className="w-4 h-4 text-status-nominal-bright shrink-0 mt-0.5" aria-hidden="true" />
          )}
          <div className="min-w-0">
            <div className="text-xs font-mono font-semibold text-text-bright">{healthVerdict.label}</div>
            <div className="text-[11px] text-text-on-tint leading-snug mt-0.5">{healthVerdict.detail}</div>
          </div>
        </div>
        <div className="shrink-0 text-right font-mono text-[10px] tabular-nums text-text-muted">
          <div>κ {kurtosis.toFixed(2)}</div>
          <div>{crestDb.toFixed(1)} dB</div>
        </div>
      </div>

      {/* Histogram Card */}
      <div className="bg-surface border border-border-subtle rounded-md p-4">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="text-sm font-semibold text-text-bright font-display">Weight Value Distribution</h3>
            <p className="text-[11px] font-mono text-text-muted mt-0.5">
              {tensor.name} · {stats.count.toLocaleString()} finite samples
              {baseBins && <span className="text-accent-amber"> · Ghosted baseline overlay active</span>}
            </p>
          </div>
          <div className="flex items-center gap-1 text-[11px] font-mono" role="group" aria-label="Histogram vertical scale">
            <button
              type="button"
              aria-pressed={!logScale}
              onClick={() => setLogScale(false)}
              className={`px-2 py-1 rounded border cursor-pointer ${
                !logScale
                  ? 'bg-accent-cyan/20 border-accent-cyan text-accent-cyan-bright'
                  : 'bg-surface-elevated border-control-border hover:border-control-border-hover text-text-muted'
              }`}
            >
              Linear
            </button>
            <button
              type="button"
              aria-pressed={logScale}
              onClick={() => setLogScale(true)}
              className={`px-2 py-1 rounded border cursor-pointer ${
                logScale
                  ? 'bg-accent-cyan/20 border-accent-cyan text-accent-cyan-bright'
                  : 'bg-surface-elevated border-control-border hover:border-control-border-hover text-text-muted'
              }`}
            >
              Log10
            </button>
          </div>
        </div>

        <svg
          viewBox="0 0 600 220"
          className="w-full h-56 block"
          role="img"
          aria-labelledby={histTitleId}
          aria-describedby={histDescId}
        >
          <title id={histTitleId}>
            {`Weight value histogram for ${tensor.name} (${logScale ? 'Log10' : 'Linear'} scale)`}
          </title>
          <desc id={histDescId}>
            {`${stats.count.toLocaleString()} finite samples across ${nBins} bins from ${formatNumber(stats.histMin, 3)} to ${formatNumber(stats.histMax, 3)}. Mean ${formatNumber(stats.mean)}, standard deviation ${formatNumber(stats.std)}, median P50 ${formatNumber(stats.quantiles.p50)}, P1 ${formatNumber(stats.quantiles.p1)}, P99 ${formatNumber(stats.quantiles.p99)}, excess kurtosis ${kurtosis.toFixed(2)}, ${outlierPct.toFixed(2)}% above 4 sigma.${baseBins ? ' Ghosted baseline overlay active.' : ''}`}
          </desc>
          <defs>
            <EncodingSvgPatternDefs namespace={patternNamespace} tokenKeys={['dist_baseline']} />
          </defs>
          {/* Horizontal gridlines */}
          {[0.25, 0.5, 0.75, 1].map((frac) => {
            const y = 188 - frac * 158;
            return (
              <line key={frac} x1={44} x2={580} y1={y} y2={y} stroke="#1E293B" strokeDasharray="3 3" strokeWidth={1} />
            );
          })}

          {/* Baseline ghosted bars (if modified) — shared SVG diagonal-stripe pattern */}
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
                  fill={`url(#${baselinePatternId})`}
                  stroke={VISUAL_ENCODING_TOKENS.dist_baseline.color}
                  strokeWidth={h > 0.5 ? 0.75 : 0}
                  opacity={0.9}
                />
              );
            })}

          {/* Active histogram bars — solid fill with crisp top stroke cap */}
          {bins.map((count, i) => {
            const barW = 536 / nBins;
            const h = heightFor(count) * 158;
            const x = 44 + i * barW + 0.5;
            const w = Math.max(1, barW - 1.5);
            const y = 188 - h;
            const activeToken = baseBins
              ? VISUAL_ENCODING_TOKENS.dist_active_modified
              : VISUAL_ENCODING_TOKENS.dist_active;
            return (
              <g key={`a-${i}`}>
                <rect
                  x={x}
                  y={y}
                  width={w}
                  height={h}
                  fill={activeToken.color}
                  opacity={0.85}
                />
                {h > 0.5 && (
                  <line
                    x1={x}
                    x2={x + w}
                    y1={y}
                    y2={y}
                    stroke="#F8FAFC"
                    strokeWidth={1.5}
                  />
                )}
              </g>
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
        <div className="mt-2 pt-2 border-t border-border-subtle">
          <EncodingLegend
            ariaLabel="Histogram series legend"
            items={baseBins ? ['dist_baseline', 'dist_active_modified'] : ['dist_active']}
          />
        </div>
      </div>

      {/* Calibrated Statistics Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {statRows.map((s) => (
          <div key={s.label} className="bg-surface border border-border-subtle rounded px-3 py-2">
            <div className="text-[10px] font-mono tracking-wider text-text-muted">{s.label}</div>
            <div className={`text-sm font-mono tabular-nums mt-0.5 font-medium ${s.accent ?? 'text-text-bright'}`}>
              {s.value}
            </div>
          </div>
        ))}
      </div>

      {/* Top Outliers Table */}
      <div className="bg-surface border border-border-subtle rounded-md overflow-hidden">
        <div className="px-3 py-2 border-b border-border-subtle flex items-center justify-between">
          <span className="text-xs font-semibold text-text-bright">Top Magnitude Outliers</span>
          <span className="text-[10px] font-mono text-text-muted">Click row to inspect bit/block</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[11px] font-mono tabular-nums">
            <thead className="bg-surface-elevated text-text-muted">
              <tr>
                <th className="px-3 py-1.5 font-medium">Rank</th>
                <th className="px-3 py-1.5 font-medium">Coords [r, c]</th>
                <th className="px-3 py-1.5 font-medium">Value</th>
                <th className="px-3 py-1.5 font-medium">|Value| / Std</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-subtle">
              {stats.topOutliers.slice(0, 10).map(([row, col, val], idx) => (
                <SelectableTableRow
                  key={`${row}-${col}-${idx}`}
                  onSelect={() => onJumpToCell(row, col)}
                  className="hover:bg-surface-elevated cursor-pointer text-text-primary"
                >
                  <td className="px-3 py-1.5 text-text-muted">#{idx + 1}</td>
                  <td className="px-3 py-1.5 text-accent-cyan-bright">
                    <SelectableRowTrigger
                      onSelect={() => onJumpToCell(row, col)}
                      aria-label={`Inspect outlier #${idx + 1} at row ${row}, column ${col}, value ${formatNumber(val)}`}
                    >
                      [{row}, {col}]
                    </SelectableRowTrigger>
                  </td>
                  <td className="px-3 py-1.5">{formatNumber(val)}</td>
                  <td className="px-3 py-1.5 text-accent-amber">
                    {stats.std > 1e-8 ? `${(Math.abs(val) / stats.std).toFixed(2)}σ` : '—'}
                  </td>
                </SelectableTableRow>
              ))}
              {stats.topOutliers.length === 0 && (
                <tr>
                  <td colSpan={4} className="px-3 py-4 text-center text-text-muted">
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
