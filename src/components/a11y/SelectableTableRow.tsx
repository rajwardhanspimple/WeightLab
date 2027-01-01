import React from 'react';

const INTERACTIVE_SELECTOR =
  'button, a[href], input, select, textarea, summary, [role="button"], [role="link"], [tabindex]:not([tabindex="-1"])';

export interface SelectableTableRowProps
  extends Omit<React.HTMLAttributes<HTMLTableRowElement>, 'onSelect'> {
  selected?: boolean;
  onSelect: () => void;
  children: React.ReactNode;
}

/**
 * Semantic table row that preserves full-row pointer click ergonomics while
 * delegating keyboard and assistive-technology activation to a native
 * <button type="button"> (SelectableRowTrigger) in the primary cell.
 * Ignores pointer clicks originating inside nested interactive controls.
 */
export const SelectableTableRow: React.FC<SelectableTableRowProps> = ({
  selected,
  onSelect,
  onClick,
  className = '',
  children,
  ...rest
}) => {
  const handleClick = (e: React.MouseEvent<HTMLTableRowElement>) => {
    onClick?.(e);
    if (e.defaultPrevented) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest(INTERACTIVE_SELECTOR)) return;
    onSelect();
  };

  return (
    <tr
      {...rest}
      data-selected={selected ? 'true' : undefined}
      onClick={handleClick}
      className={className}
    >
      {children}
    </tr>
  );
};

export interface SelectableRowTriggerProps
  extends Omit<React.ButtonHTMLAttributes<HTMLButtonElement>, 'type' | 'onSelect'> {
  selected?: boolean;
  selectionMode?: 'pressed' | 'current';
  onSelect: () => void;
  children: React.ReactNode;
}

/**
 * Native <button type="button"> rendered inside the primary cell of a
 * SelectableTableRow to satisfy WCAG 2.2 SC 2.1.1 (G202) and SC 4.1.2 (G108)
 * while keeping native screen-reader table navigation intact.
 */
export const SelectableRowTrigger: React.FC<SelectableRowTriggerProps> = ({
  selected,
  selectionMode = 'pressed',
  onSelect,
  onClick,
  className = '',
  children,
  ...rest
}) => {
  const selectionProps =
    selected === undefined
      ? {}
      : selectionMode === 'current'
        ? { 'aria-current': selected ? ('true' as const) : undefined }
        : { 'aria-pressed': selected };

  return (
    <button
      {...rest}
      {...selectionProps}
      type="button"
      onClick={(e) => {
        onClick?.(e);
        if (!e.defaultPrevented) {
          onSelect();
        }
      }}
      className={`text-left w-full bg-transparent border-0 p-0 font-inherit text-inherit cursor-pointer rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-cyan-bright focus-visible:ring-offset-1 focus-visible:ring-offset-surface ${className}`}
    >
      {children}
    </button>
  );
};
