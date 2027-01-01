import React from 'react';

export interface SelectableRosterRowProps {
  selected: boolean;
  onSelect: () => void;
  selectAriaLabel: string;
  className?: string;
  selectButtonClassName?: string;
  children: React.ReactNode;
  actions?: React.ReactNode;
  ariaPosInSet?: number;
  ariaSetSize?: number;
  style?: React.CSSProperties;
}

/**
 * Semantic list row (role="listitem") that separates primary item selection
 * and trailing actions (e.g., Copy) into sibling <button type="button">
 * elements so there are never nested interactive controls.
 */
export const SelectableRosterRow: React.FC<SelectableRosterRowProps> = ({
  selected,
  onSelect,
  selectAriaLabel,
  className = '',
  selectButtonClassName = '',
  children,
  actions,
  ariaPosInSet,
  ariaSetSize,
  style,
}) => {
  return (
    <div
      role="listitem"
      aria-posinset={ariaPosInSet}
      aria-setsize={ariaSetSize}
      data-selected={selected ? 'true' : undefined}
      style={style}
      className={`flex items-center justify-between gap-1.5 transition-colors ${className}`}
    >
      <button
        type="button"
        aria-pressed={selected}
        aria-label={selectAriaLabel}
        onClick={onSelect}
        className={`flex-1 min-w-0 flex items-center justify-between gap-2 text-left bg-transparent border-0 cursor-pointer rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-cyan-bright focus-visible:ring-offset-1 focus-visible:ring-offset-surface-deep ${selectButtonClassName}`}
      >
        {children}
      </button>
      {actions && <div className="flex items-center gap-1 shrink-0">{actions}</div>}
    </div>
  );
};
