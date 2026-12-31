import React, { createContext, useCallback, useContext, useMemo, useRef, useState } from 'react';
import {
  AnnounceOptions,
  AnnouncePoliteness,
  createInitialAnnouncerState,
  createThrottleTracker,
  normalizeAnnounceOptions,
  pushAnnouncement,
  resetThrottleKey,
  shouldEmitAnnouncement,
} from '../../core/interface/liveAnnouncerLogic';

export type { AnnounceOptions, AnnouncePoliteness };

export type AnnounceFn = (message: string, options?: AnnouncePoliteness | AnnounceOptions) => void;

export interface LiveAnnouncerContextValue {
  announce: AnnounceFn;
  resetThrottle: (throttleKey: string) => void;
}

const NOOP_CONTEXT: LiveAnnouncerContextValue = {
  announce: () => {},
  resetThrottle: () => {},
};

const LiveAnnouncerContext = createContext<LiveAnnouncerContextValue>(NOOP_CONTEXT);

export interface LiveAnnouncerProps {
  children: React.ReactNode;
}

/**
 * Centralized WCAG 2.2 SC 4.1.3 live-region provider.
 * Renders persistent visually hidden (`sr-only`) polite and assertive live regions at startup,
 * alternating twin slots per politeness level so repeated identical messages (e.g. "Copied")
 * trigger screen reader speech reliably without setTimeout DOM clearing.
 */
export const LiveAnnouncer: React.FC<LiveAnnouncerProps> = ({ children }) => {
  const [state, setState] = useState(createInitialAnnouncerState);
  const trackerRef = useRef(createThrottleTracker());

  const announce = useCallback<AnnounceFn>((message, options) => {
    const normalized = normalizeAnnounceOptions(options);
    if (!shouldEmitAnnouncement(trackerRef.current, message, normalized, Date.now())) {
      return;
    }
    setState((prev) => pushAnnouncement(prev, normalized.politeness, message));
  }, []);

  const resetThrottle = useCallback((throttleKey: string) => {
    resetThrottleKey(trackerRef.current, throttleKey);
  }, []);

  const contextValue = useMemo<LiveAnnouncerContextValue>(
    () => ({ announce, resetThrottle }),
    [announce, resetThrottle],
  );

  return (
    <LiveAnnouncerContext.Provider value={contextValue}>
      {children}
      <div data-testid="live-announcer" className="sr-only">
        <div
          aria-live="polite"
          aria-atomic="true"
          data-testid="live-announcer-polite-0"
        >
          {state.polite.slots[0]}
        </div>
        <div
          aria-live="polite"
          aria-atomic="true"
          data-testid="live-announcer-polite-1"
        >
          {state.polite.slots[1]}
        </div>
        <div
          aria-live="assertive"
          aria-atomic="true"
          data-testid="live-announcer-assertive-0"
        >
          {state.assertive.slots[0]}
        </div>
        <div
          aria-live="assertive"
          aria-atomic="true"
          data-testid="live-announcer-assertive-1"
        >
          {state.assertive.slots[1]}
        </div>
      </div>
    </LiveAnnouncerContext.Provider>
  );
};

/**
 * Returns the centralized `announce` dispatcher (safe no-op fallback outside `<LiveAnnouncer>`).
 */
export function useAnnounce(): AnnounceFn {
  return useContext(LiveAnnouncerContext).announce;
}

/**
 * Returns both `announce` and `resetThrottle` for components managing milestone progress keys.
 */
export function useLiveAnnouncerControls(): LiveAnnouncerContextValue {
  return useContext(LiveAnnouncerContext);
}
