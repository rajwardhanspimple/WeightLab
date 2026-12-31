import React from 'react';

export interface ActionButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'default' | 'primary' | 'ghost' | 'warning' | 'danger';
}

const VARIANT_CLASSES: Record<NonNullable<ActionButtonProps['variant']>, string> = {
  default: 'bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#CBD5E1] hover:text-[#F8FAFC]',
  primary: 'bg-[#06B6D4] hover:bg-[#22D3EE] border border-transparent text-[#07090E] font-semibold',
  ghost: 'bg-transparent hover:bg-[#141B29] border border-transparent text-[#06B6D4] hover:text-[#22D3EE]',
  warning: 'bg-[#141B29] hover:bg-[#1E293B] border border-[#F59E0B]/40 text-[#F59E0B]',
  danger: 'bg-[#F43F5E]/25 hover:bg-[#F43F5E]/40 border border-[#F43F5E]/50 text-[#F8FAFC]',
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
    ? 'bg-[#06B6D4]/15 border-[#06B6D4]/55 text-[#22D3EE]'
    : 'bg-[#141B29] border-control-border hover:border-control-border-hover text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-[#1E293B]';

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
      className={`inline-flex items-center justify-center rounded p-1 text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-[#141B29] transition-colors cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed shrink-0 ${className} min-h-6 min-w-6`}
      {...rest}
    >
      {children}
    </button>
  );
}
