import React from 'react';
import { AlertTriangle, Redo2, Undo2 } from 'lucide-react';

export interface WorkspaceHistoryControls {
  journalCount: number;
  redoCount: number;
  onUndo: () => void;
  onRedo: () => void;
}

export const ZeroMatchBanner: React.FC<{
  message: React.ReactNode;
  buttonLabel: string;
  testIdPrefix: string;
  onAction: () => void;
}> = ({ message, buttonLabel, testIdPrefix, onAction }) => (
  <div
    role="alert"
    data-testid={`${testIdPrefix}-zero-match-banner`}
    className="bg-[#1F0E14] border border-[#F43F5E]/50 rounded-md p-3.5 flex flex-wrap items-center justify-between gap-3 text-xs"
  >
    <div className="flex items-start gap-2 text-[#FDA4AF]">
      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-[#F43F5E]" aria-hidden="true" />
      <span>{message}</span>
    </div>
    <button
      type="button"
      data-testid={`${testIdPrefix}-zero-match-action-btn`}
      onClick={onAction}
      className="px-3 py-1.5 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold shrink-0 cursor-pointer"
    >
      {buttonLabel}
    </button>
  </div>
);

const HIST_BTN =
  'px-2.5 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-mono text-[#E2E8F0] disabled:opacity-35 disabled:cursor-not-allowed flex items-center gap-1 cursor-pointer';

interface WorkspaceHeaderProps {
  title: string;
  subtitle?: React.ReactNode;
  icon?: React.ReactNode;
  actions?: React.ReactNode;
  history?: WorkspaceHistoryControls;
  visuallyHidden?: boolean;
  className?: string;
}

export const WorkspaceHeader: React.FC<WorkspaceHeaderProps> = ({
  title,
  subtitle,
  icon,
  actions,
  history,
  visuallyHidden = false,
  className,
}) => {
  if (visuallyHidden) {
    return <h1 className="sr-only">{title}</h1>;
  }

  const hasRightControls = Boolean(history || actions);

  return (
    <div
      className={`flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-border-subtle ${className ?? ''}`}
    >
      <div className="min-w-0">
        <h1
          className="text-base font-semibold text-[#F8FAFC] font-display flex items-center gap-2"
          style={{ fontFamily: 'var(--font-display)' }}
        >
          {icon}
          <span>{title}</span>
        </h1>
        {subtitle && <p className="text-xs text-[#94A3B8] mt-0.5 leading-relaxed">{subtitle}</p>}
      </div>
      {hasRightControls && (
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {history && (
            <div className="flex items-center gap-1.5" role="group" aria-label="Edit history">
              <button
                type="button"
                data-testid="workspace-undo-btn"
                disabled={history.journalCount === 0}
                onClick={history.onUndo}
                title="Undo last edit (Ctrl+Z)"
                className={HIST_BTN}
              >
                <Undo2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Undo</span>
                {history.journalCount > 0 && (
                  <span className="text-[10px] text-[#22D3EE] tabular-nums">({history.journalCount})</span>
                )}
              </button>
              <button
                type="button"
                data-testid="workspace-redo-btn"
                disabled={history.redoCount === 0}
                onClick={history.onRedo}
                title="Redo edit (Ctrl+Y / Ctrl+Shift+Z)"
                className={HIST_BTN}
              >
                <Redo2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Redo</span>
                {history.redoCount > 0 && (
                  <span className="text-[10px] text-[#22D3EE] tabular-nums">({history.redoCount})</span>
                )}
              </button>
            </div>
          )}
          {actions}
        </div>
      )}
    </div>
  );
};
