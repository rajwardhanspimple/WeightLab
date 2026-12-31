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
  error: 'bg-[#F43F5E]/15 border-[#F43F5E]/50 text-[#FDA4AF]',
  warning: 'bg-[#F59E0B]/10 border-[#F59E0B]/40 text-[#FDE68A]',
  info: 'bg-[#06B6D4]/10 border-[#06B6D4]/40 text-[#A5F3FC]',
  success: 'bg-[#10B981]/10 border-[#10B981]/50 text-[#6EE7B7]',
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
