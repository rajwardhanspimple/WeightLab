import React, { useEffect, useState } from 'react';

export interface AccessibleChartFrameProps {
  /** Polite live announcement text; debounced to avoid speech queues during rapid arrow stepping. */
  announcement?: string;
  /** Debounce interval in milliseconds for live-region updates (default: 120ms). */
  debounceMs?: number;
  /** Optional visually hidden instructions associated with the chart via descriptionId. */
  instructions?: string;
  descriptionId?: string;
  className?: string;
  children: React.ReactNode;
}

/**
 * Shared frame for interactive <canvas> and <svg> charts that provides
 * a debounced polite ARIA live region (ARIA6 / ARIA10 / G90) without
 * altering visual layout.
 */
export const AccessibleChartFrame: React.FC<AccessibleChartFrameProps> = ({
  announcement = '',
  debounceMs = 120,
  instructions,
  descriptionId,
  className = '',
  children,
}) => {
  const [liveText, setLiveText] = useState(announcement);

  useEffect(() => {
    if (!announcement) {
      setLiveText('');
      return;
    }
    const timer = window.setTimeout(() => {
      setLiveText(announcement);
    }, debounceMs);
    return () => window.clearTimeout(timer);
  }, [announcement, debounceMs]);

  return (
    <div className={className}>
      {instructions && (
        <p id={descriptionId} className="sr-only">
          {instructions}
        </p>
      )}
      {children}
      <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {liveText}
      </div>
    </div>
  );
};
