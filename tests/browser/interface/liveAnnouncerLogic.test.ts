import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeProgressMilestone,
  createInitialAnnouncerState,
  createThrottleTracker,
  normalizeAnnounceOptions,
  pushAnnouncement,
  resetThrottleKey,
  shouldEmitAnnouncement,
} from '../../../src/core/interface/liveAnnouncerLogic';

test('LiveAnnouncer twin-slot alternation allows repeated identical messages without clearing timers', () => {
  let state = createInitialAnnouncerState();
  assert.deepEqual(state.polite.slots, ['', '']);
  assert.deepEqual(state.assertive.slots, ['', '']);

  // First "Copied" goes into slot 1, slot 0 stays empty
  state = pushAnnouncement(state, 'polite', 'Copied');
  assert.deepEqual(state.polite.slots, ['', 'Copied']);
  assert.equal(state.polite.activeIndex, 1);

  // Repeated identical "Copied" alternates into slot 0 and clears slot 1
  state = pushAnnouncement(state, 'polite', 'Copied');
  assert.deepEqual(state.polite.slots, ['Copied', '']);
  assert.equal(state.polite.activeIndex, 0);

  // Assertive channel remains independent
  state = pushAnnouncement(state, 'assertive', 'Invalid alignment');
  assert.deepEqual(state.assertive.slots, ['', 'Invalid alignment']);
  assert.deepEqual(state.polite.slots, ['Copied', '']);
});

test('LiveAnnouncer ignores empty or whitespace-only messages', () => {
  const initial = createInitialAnnouncerState();
  const tracker = createThrottleTracker();

  assert.equal(shouldEmitAnnouncement(tracker, '   ', {}, 1000), false);
  const next = pushAnnouncement(initial, 'polite', '   ');
  assert.strictEqual(next, initial);
});

test('LiveAnnouncer progress milestone throttling emits at 0, 25, 50, 75, 100 and resets on new run', () => {
  assert.equal(computeProgressMilestone(0), 0);
  assert.equal(computeProgressMilestone(12), 0);
  assert.equal(computeProgressMilestone(25), 25);
  assert.equal(computeProgressMilestone(49), 25);
  assert.equal(computeProgressMilestone(50), 50);
  assert.equal(computeProgressMilestone(75), 75);
  assert.equal(computeProgressMilestone(99), 75);
  assert.equal(computeProgressMilestone(100), 100);

  const tracker = createThrottleTracker();
  const emitted: number[] = [];
  for (const pct of [0, 5, 10, 24, 25, 30, 48, 50, 62, 75, 90, 99, 100]) {
    if (
      shouldEmitAnnouncement(
        tracker,
        `Loading ${pct}%`,
        { throttleKey: 'model-load', progressPercent: pct, milestoneStep: 25 },
        1000 + pct,
      )
    ) {
      emitted.push(pct);
    }
  }
  assert.deepEqual(emitted, [0, 25, 50, 75, 100]);

  // Starting a new load at 0% resets automatically
  assert.equal(
    shouldEmitAnnouncement(
      tracker,
      'Loading 0%',
      { throttleKey: 'model-load', progressPercent: 0, milestoneStep: 25 },
      2000,
    ),
    true,
  );

  // Explicit reset allows re-emitting the same milestone
  resetThrottleKey(tracker, 'model-load');
  assert.equal(
    shouldEmitAnnouncement(
      tracker,
      'Loading 0%',
      { throttleKey: 'model-load', progressPercent: 0, milestoneStep: 25 },
      2001,
    ),
    true,
  );
});

test('LiveAnnouncer time-based throttling suppresses rapid updates for the same key', () => {
  const tracker = createThrottleTracker();

  assert.equal(
    shouldEmitAnnouncement(tracker, 'Hydrating A', { throttleKey: 'hydrate', throttleMs: 500 }, 1000),
    true,
  );
  assert.equal(
    shouldEmitAnnouncement(tracker, 'Hydrating B', { throttleKey: 'hydrate', throttleMs: 500 }, 1200),
    false,
  );
  assert.equal(
    shouldEmitAnnouncement(tracker, 'Hydrating C', { throttleKey: 'hydrate', throttleMs: 500 }, 1500),
    true,
  );
});

test('normalizeAnnounceOptions handles shorthand politeness and object options', () => {
  assert.deepEqual(normalizeAnnounceOptions(), { politeness: 'polite' });
  assert.deepEqual(normalizeAnnounceOptions('assertive'), { politeness: 'assertive' });
  assert.deepEqual(normalizeAnnounceOptions({ throttleKey: 'scan', progressPercent: 50 }), {
    politeness: 'polite',
    throttleKey: 'scan',
    progressPercent: 50,
  });
});
