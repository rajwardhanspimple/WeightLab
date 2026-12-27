import React from 'react';

export interface ActionButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'default' | 'primary' | 'ghost' | 'warning' | 'danger';
}

const VARIANT_CLASSES: Record<NonNullable<ActionButtonProps['variant']>, string> = {
  default: 'bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-text-on-tint hover:text-text-bright',
  primary: 'bg-accent-cyan hover:bg-accent-cyan-bright border border-transparent text-text-inverse font-semibold',
  ghost: 'bg-transparent hover:bg-surface-elevated border border-transparent text-accent-cyan hover:text-accent-cyan-bright',
  warning: 'bg-surface-elevated hover:bg-surface-hover border border-accent-amber/40 text-accent-amber',
  danger: 'bg-status-hazard/25 hover:bg-status-hazard/40 border border-status-hazard/50 text-text-bright',
};

/**
 * Shared action button enforcing WCAG 2.2 SC 2.5.8 (Technique C42) 24x24 CSS px minimum target size.
 */
export function ActionButton({
  variant = 'default',
  type = 'button',
  className = '',
  children,
  ...rest
}: ActionButtonProps) {
  return (
    <button
      type={type}
      className={`inline-flex items-center justify-center gap-1.5 rounded px-2 py-1 text-xs font-medium transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed whitespace-nowrap ${VARIANT_CLASSES[variant]} ${className} min-h-6 min-w-6`}
      {...rest}
    >
      {children}
    </button>
  );
}
