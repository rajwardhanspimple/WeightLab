import React from 'react';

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
