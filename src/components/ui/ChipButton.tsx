import React from 'react';

export interface ChipButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  active?: boolean;
}

/**
 * Shared filter/toggle/preset chip enforcing WCAG 2.2 SC 2.5.8 (Technique C42) 24x24 CSS px minimum target size.
 */
export function ChipButton({
  active = false,
  type = 'button',
  className = '',
  children,
  ...rest
}: ChipButtonProps) {
  const stateClasses = active
    ? 'bg-accent-cyan/15 border-accent-cyan/55 text-accent-cyan-bright'
    : 'bg-surface-elevated border-control-border hover:border-control-border-hover text-text-muted hover:text-text-bright hover:bg-surface-hover';

  return (
    <button
      type={type}
      className={`inline-flex items-center justify-center gap-1 rounded border px-2 py-1 text-[10px] font-mono transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed whitespace-nowrap ${stateClasses} ${className} min-h-6 min-w-6`}
      {...rest}
    >
      {children}
    </button>
  );
}
