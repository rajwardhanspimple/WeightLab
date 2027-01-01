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

export interface IconButtonProps extends Omit<React.ButtonHTMLAttributes<HTMLButtonElement>, 'aria-label'> {
  'aria-label': string;
}

/**
 * Shared icon-only button enforcing WCAG 2.2 SC 2.5.8 (Technique C42) 24x24 CSS px minimum target size.
 */
export function IconButton({
  type = 'button',
  className = '',
  children,
  ...rest
}: IconButtonProps) {
  return (
    <button
      type={type}
      className={`inline-flex items-center justify-center rounded p-1 text-text-muted hover:text-text-bright hover:bg-surface-elevated transition-colors cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed shrink-0 ${className} min-h-6 min-w-6`}
      {...rest}
    >
      {children}
    </button>
  );
}
