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
