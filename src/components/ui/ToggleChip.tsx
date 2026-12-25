import React from 'react';

export interface ToggleChipProps
  extends Omit<React.ButtonHTMLAttributes<HTMLButtonElement>, 'type'> {
  pressed: boolean;
}

export const ToggleChip: React.FC<ToggleChipProps> = ({
  pressed,
  className = '',
  children,
  ...rest
}) => {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      className={`inline-flex items-center justify-center min-h-6 min-w-6 ${className}`.trim()}
      {...rest}
    >
      {children}
    </button>
  );
};

export interface ToggleGroupProps extends React.HTMLAttributes<HTMLDivElement> {
  ariaLabel: string;
}

export const ToggleGroup: React.FC<ToggleGroupProps> = ({
  ariaLabel,
  children,
  ...rest
}) => {
  return (
    <div role="group" aria-label={ariaLabel} {...rest}>
      {children}
    </div>
  );
};
