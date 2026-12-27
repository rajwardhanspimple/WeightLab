import React, { useId } from 'react';

export interface FormFieldProps {
  label: React.ReactNode;
  id?: string;
  srOnlyLabel?: boolean;
  className?: string;
  labelClassName?: string;
  labelHeaderClassName?: string;
  labelAction?: React.ReactNode;
  children: (fieldId: string) => React.ReactNode;
}

export const FormField: React.FC<FormFieldProps> = ({
  label,
  id,
  srOnlyLabel = false,
  className,
  labelClassName,
  labelHeaderClassName,
  labelAction,
  children,
}) => {
  const generatedId = useId();
  const fieldId = id ?? generatedId;

  return (
    <div className={className}>
      {srOnlyLabel ? (
        <label htmlFor={fieldId} className="sr-only">
          {label}
        </label>
      ) : labelAction ? (
        <div className={labelHeaderClassName}>
          <label htmlFor={fieldId} className={labelClassName}>
            {label}
          </label>
          {labelAction}
        </div>
      ) : (
        <label htmlFor={fieldId} className={labelClassName}>
          {label}
        </label>
      )}
      {children(fieldId)}
    </div>
  );
};
