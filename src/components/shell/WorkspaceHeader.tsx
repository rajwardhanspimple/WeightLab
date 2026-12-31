import React from 'react';

interface WorkspaceHeaderProps {
  title: string;
  subtitle?: React.ReactNode;
  icon?: React.ReactNode;
  actions?: React.ReactNode;
  visuallyHidden?: boolean;
  className?: string;
}

export const WorkspaceHeader: React.FC<WorkspaceHeaderProps> = ({
  title,
  subtitle,
  icon,
  actions,
  visuallyHidden = false,
  className,
}) => {
  if (visuallyHidden) {
    return <h1 className="sr-only">{title}</h1>;
  }

  return (
    <div
      className={`flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-border-subtle ${className ?? ''}`}
    >
      <div className="min-w-0">
        <h1
          className="text-base font-semibold text-text-bright font-display flex items-center gap-2"
          style={{ fontFamily: 'var(--font-display)' }}
        >
          {icon}
          <span>{title}</span>
        </h1>
        {subtitle && <p className="text-xs text-text-muted mt-0.5 leading-relaxed">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2 shrink-0">{actions}</div>}
    </div>
  );
};
