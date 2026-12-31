import React from 'react';

export interface ProgressBarProps {
  label: string;
  /** Determinate value between min and max, or null/undefined for indeterminate progress. */
  value?: number | null;
  min?: number;
  max?: number;
  valueText?: string;
  className?: string;
  barClassName?: string;
  'data-testid'?: string;
}

export const ProgressBar: React.FC<ProgressBarProps> = ({
  label,
  value = null,
  min = 0,
  max = 100,
  valueText,
  className = '',
  barClassName = '',
  'data-testid': dataTestId,
}) => {
  const isDeterminate = typeof value === 'number' && Number.isFinite(value);
  const clampedValue = isDeterminate ? Math.max(min, Math.min(max, value)) : undefined;
  const span = Math.max(1e-9, max - min);
  const pct =
    clampedValue !== undefined ? Math.max(0, Math.min(100, ((clampedValue - min) / span) * 100)) : null;
  const visualWidthPct = pct !== null ? Math.max(4, Math.min(100, pct)) : 32;
  const resolvedValueText = valueText ?? (pct !== null ? `${Math.round(pct)}%` : 'In progress');

  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={clampedValue}
      aria-valuetext={resolvedValueText}
      data-testid={dataTestId}
      className={`w-full h-1.5 rounded bg-surface-elevated overflow-hidden ${className}`.trim()}
    >
      <div
        className={`h-full bg-accent-cyan transition-[width] duration-300 ease-out ${barClassName}`.trim()}
        style={{ width: `${visualWidthPct}%` }}
      />
    </div>
  );
};
