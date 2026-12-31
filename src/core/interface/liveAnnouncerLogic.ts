export type AnnouncePoliteness = 'polite' | 'assertive';

export interface AnnounceOptions {
  politeness?: AnnouncePoliteness;
  /** Key used to group throttled announcements (e.g. 'model-load', 'layer-scan'). */
  throttleKey?: string;
  /** Minimum interval in milliseconds between announcements for the same throttleKey. */
  throttleMs?: number;
  /** Determinate progress percentage (0..100) for milestone-stepped announcements. */
  progressPercent?: number;
  /** Milestone bucket size in percentage points (default: 25 -> 0, 25, 50, 75, 100). */
  milestoneStep?: number;
}

export interface TwinSlotState {
  slots: [string, string];
  activeIndex: 0 | 1;
}

export interface AnnouncerState {
  polite: TwinSlotState;
  assertive: TwinSlotState;
}

export interface ThrottleTracker {
  lastMilestoneByKey: Map<string, number>;
  lastTimestampByKey: Map<string, number>;
}

export function createInitialAnnouncerState(): AnnouncerState {
  return {
    polite: { slots: ['', ''], activeIndex: 0 },
    assertive: { slots: ['', ''], activeIndex: 0 },
  };
}

export function createThrottleTracker(): ThrottleTracker {
  return {
    lastMilestoneByKey: new Map<string, number>(),
    lastTimestampByKey: new Map<string, number>(),
  };
}

export function normalizeAnnounceOptions(
  options?: AnnouncePoliteness | AnnounceOptions,
): Required<Pick<AnnounceOptions, 'politeness'>> & Omit<AnnounceOptions, 'politeness'> {
  if (!options) {
    return { politeness: 'polite' };
  }
  if (typeof options === 'string') {
    return { politeness: options };
  }
  return {
    ...options,
    politeness: options.politeness ?? 'polite',
  };
}

/**
 * Computes the milestone bucket for a percentage in [0, 100].
 * With default step 25: 0..24 -> 0, 25..49 -> 25, 50..74 -> 50, 75..99 -> 75, 100 -> 100.
 */
export function computeProgressMilestone(percent: number, step = 25): number {
  const safeStep = Number.isFinite(step) && step > 0 ? Math.min(100, Math.round(step)) : 25;
  const clamped = Math.max(0, Math.min(100, Math.round(percent)));
  if (clamped >= 100) return 100;
  return Math.floor(clamped / safeStep) * safeStep;
}

/**
 * Evaluates whether an announcement should be emitted given optional milestone
 * and time-based throttling constraints. Updates tracker state when allowed.
 */
export function shouldEmitAnnouncement(
  tracker: ThrottleTracker,
  message: string,
  options: Omit<AnnounceOptions, 'politeness'>,
  nowMs: number,
): boolean {
  const trimmed = message.trim();
  if (!trimmed) return false;

  const key = options.throttleKey;
  if (!key) return true;

  if (typeof options.progressPercent === 'number' && Number.isFinite(options.progressPercent)) {
    const milestone = computeProgressMilestone(options.progressPercent, options.milestoneStep);
    const prevMilestone = tracker.lastMilestoneByKey.get(key);
    if (prevMilestone !== undefined) {
      if (milestone === prevMilestone) {
        return false;
      }
      // If progress jumped backward (e.g. a new load started at 0%), allow and reset.
      if (milestone < prevMilestone) {
        tracker.lastMilestoneByKey.set(key, milestone);
        tracker.lastTimestampByKey.set(key, nowMs);
        return true;
      }
    }
    tracker.lastMilestoneByKey.set(key, milestone);
    tracker.lastTimestampByKey.set(key, nowMs);
    return true;
  }

  if (typeof options.throttleMs === 'number' && options.throttleMs > 0) {
    const prevTime = tracker.lastTimestampByKey.get(key);
    if (prevTime !== undefined && nowMs - prevTime < options.throttleMs) {
      return false;
    }
    tracker.lastTimestampByKey.set(key, nowMs);
  }

  return true;
}

export function resetThrottleKey(tracker: ThrottleTracker, throttleKey: string): void {
  tracker.lastMilestoneByKey.delete(throttleKey);
  tracker.lastTimestampByKey.delete(throttleKey);
}

/**
 * Alternates between twin live-region slots for the target politeness level so
 * repeated identical messages (e.g. "Copied") still trigger assistive technology
 * speech without needing setTimeout DOM clearing.
 */
export function pushAnnouncement(
  state: AnnouncerState,
  politeness: AnnouncePoliteness,
  message: string,
): AnnouncerState {
  const trimmed = message.trim();
  if (!trimmed) return state;

  const current = state[politeness];
  const nextIndex: 0 | 1 = current.activeIndex === 0 ? 1 : 0;
  const nextSlots: [string, string] = nextIndex === 0 ? [trimmed, ''] : ['', trimmed];

  return {
    ...state,
    [politeness]: {
      slots: nextSlots,
      activeIndex: nextIndex,
    },
  };
}
