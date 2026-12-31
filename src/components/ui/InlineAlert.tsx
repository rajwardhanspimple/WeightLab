import React, { useEffect } from 'react';
import { useAnnounce } from '../a11y/LiveAnnouncer';

export type InlineAlertSeverity = 'error' | 'warning' | 'info' | 'success';
export type InlineAlertAnnounceMode = 'none' | 'live' | 'announcer';

export interface InlineAlertProps {
  severity: InlineAlertSeverity;
  children: React.ReactNode;
  id?: string;
  className?: string;
  /**
   * Controls assistive technology announcement behavior:
   * - 'none': Visual banner only; prevents double-speaking when caller uses `useAnnounce` directly.
   * - 'live': Exposes `role="alert"` (error) or `role="status"` (warning/info/success) on the banner.
   * - 'announcer': Dispatches `announceMessage` (or string children) to `<LiveAnnouncer>` without
   *   setting an inline live role.
   */
  announceMode?: InlineAlertAnnounceMode;
  announceMessage?: string;
  'data-testid'?: string;
}

const SEVERITY_CLASSES: Record<InlineAlertSeverity, string> = {
  error: 'bg-status-hazard/15 border-status-hazard/50 text-status-hazard-soft',
  warning: 'bg-accent-amber/10 border-accent-amber/40 text-accent-amber-soft',
  info: 'bg-accent-cyan/10 border-accent-cyan/40 text-accent-cyan-soft',
  success: 'bg-status-nominal/10 border-status-nominal/50 text-status-nominal-soft',
};

export const InlineAlert: React.FC<InlineAlertProps> = ({
  severity,
  children,
  id,
  className = '',
  announceMode = 'none',
  announceMessage,
  'data-testid': dataTestId,
}) => {
  const announce = useAnnounce();
  const resolvedMessage =
    announceMessage ?? (typeof children === 'string' ? children : undefined);

  useEffect(() => {
    if (announceMode !== 'announcer' || !resolvedMessage) return;
    announce(resolvedMessage, severity === 'error' ? 'assertive' : 'polite');
  }, [announce, announceMode, resolvedMessage, severity]);

  const liveAttrs =
    announceMode === 'live'
      ? {
          role: severity === 'error' ? ('alert' as const) : ('status' as const),
          'aria-live': severity === 'error' ? ('assertive' as const) : ('polite' as const),
          'aria-atomic': true,
        }
      : {};

  return (
    <div
      id={id}
      data-testid={dataTestId}
      data-severity={severity}
      {...liveAttrs}
      className={`rounded border ${SEVERITY_CLASSES[severity]} ${className}`.trim()}
    >
      {children}
    </div>
  );
};
