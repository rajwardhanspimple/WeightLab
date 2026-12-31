export type Vec3Tuple = [number, number, number];

export const DEFAULT_CAMERA_TRANSITION_MS = 320;
export const MIN_CAMERA_TRANSITION_MS = 250;
export const MAX_CAMERA_TRANSITION_MS = 400;

export function easeOutCubic(t: number): number {
  const clamped = Math.max(0, Math.min(1, t));
  const inv = 1 - clamped;
  return 1 - inv * inv * inv;
}

export function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  try {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
}

export interface CameraTransitionState {
  startPos: Vec3Tuple;
  endPos: Vec3Tuple;
  startTarget: Vec3Tuple;
  endTarget: Vec3Tuple;
  startTimeMs: number;
  durationMs: number;
}

export interface CameraTransitionStep {
  pos: Vec3Tuple;
  target: Vec3Tuple;
  done: boolean;
  progress: number;
}

export function createCameraTransition(
  startPos: Vec3Tuple,
  endPos: Vec3Tuple,
  startTarget: Vec3Tuple,
  endTarget: Vec3Tuple,
  nowMs: number,
  options?: { durationMs?: number; immediate?: boolean; reducedMotion?: boolean },
): CameraTransitionState {
  const reduced = options?.reducedMotion ?? prefersReducedMotion();
  const immediate = Boolean(options?.immediate) || reduced;
  const rawDuration = options?.durationMs ?? DEFAULT_CAMERA_TRANSITION_MS;
  const durationMs = immediate
    ? 0
    : Math.max(MIN_CAMERA_TRANSITION_MS, Math.min(MAX_CAMERA_TRANSITION_MS, rawDuration));

  return {
    startPos: [...startPos],
    endPos: [...endPos],
    startTarget: [...startTarget],
    endTarget: [...endTarget],
    startTimeMs: nowMs,
    durationMs,
  };
}

export function stepCameraTransition(
  state: CameraTransitionState,
  nowMs: number,
): CameraTransitionStep {
  if (state.durationMs <= 0) {
    return {
      pos: [...state.endPos],
      target: [...state.endTarget],
      done: true,
      progress: 1,
    };
  }
  const rawT = (nowMs - state.startTimeMs) / state.durationMs;
  if (rawT >= 1) {
    return {
      pos: [...state.endPos],
      target: [...state.endTarget],
      done: true,
      progress: 1,
    };
  }
  const eased = easeOutCubic(Math.max(0, rawT));
  const lerp = (a: number, b: number) => a + (b - a) * eased;
  return {
    pos: [
      lerp(state.startPos[0], state.endPos[0]),
      lerp(state.startPos[1], state.endPos[1]),
      lerp(state.startPos[2], state.endPos[2]),
    ],
    target: [
      lerp(state.startTarget[0], state.endTarget[0]),
      lerp(state.startTarget[1], state.endTarget[1]),
      lerp(state.startTarget[2], state.endTarget[2]),
    ],
    done: false,
    progress: eased,
  };
}

/**
 * Preserves the user's current camera orientation (spherical direction from target to camera)
 * while smoothly reframing onto a new scene target and viewing distance.
 */
export function computeOrientationPreservingCamera(
  currentPos: Vec3Tuple,
  currentTarget: Vec3Tuple,
  newTarget: Vec3Tuple,
  fallbackPos: Vec3Tuple,
): { pos: Vec3Tuple; target: Vec3Tuple } {
  const dx = currentPos[0] - currentTarget[0];
  const dy = currentPos[1] - currentTarget[1];
  const dz = currentPos[2] - currentTarget[2];
  const currentDist = Math.hypot(dx, dy, dz);

  const fdx = fallbackPos[0] - newTarget[0];
  const fdy = fallbackPos[1] - newTarget[1];
  const fdz = fallbackPos[2] - newTarget[2];
  const desiredDist = Math.max(1.5, Math.hypot(fdx, fdy, fdz));

  if (currentDist < 1e-4) {
    return { pos: [...fallbackPos], target: [...newTarget] };
  }

  const inv = 1 / currentDist;
  const nx = dx * inv;
  const ny = dy * inv;
  const nz = dz * inv;

  return {
    pos: [
      newTarget[0] + nx * desiredDist,
      newTarget[1] + ny * desiredDist,
      newTarget[2] + nz * desiredDist,
    ],
    target: [...newTarget],
  };
}
