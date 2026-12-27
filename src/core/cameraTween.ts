import * as THREE from 'three';

export type Vec3Tuple = readonly [number, number, number];

export interface CameraTweenTarget {
  position: THREE.Vector3;
  lookAt?: (target: THREE.Vector3) => void;
}

export interface CameraTweenControls {
  target: THREE.Vector3;
  update: () => unknown;
  addEventListener?: (type: 'start', listener: () => void) => void;
  removeEventListener?: (type: 'start', listener: () => void) => void;
}

export interface CameraTweenOptions {
  camera: CameraTweenTarget;
  controls: CameraTweenControls;
  requestRender: () => void;
  domElement?: EventTarget | null;
  isSoftwareGl?: boolean;
  defaultDurationMs?: number;
  now?: () => number;
  shouldReduceMotion?: () => boolean;
}

export interface CameraTweenController {
  animateTo(
    pos: Vec3Tuple,
    target: Vec3Tuple,
    options?: { durationMs?: number; immediate?: boolean },
  ): void;
  step(timestamp?: number): boolean;
  isActive(): boolean;
  cancel(): void;
  dispose(): void;
}

export function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

export function easeOutCubic(t: number): number {
  const clamped = Math.max(0, Math.min(1, t));
  const inv = 1 - clamped;
  return 1 - inv * inv * inv;
}

const EPSILON_SQ = 1e-8;

const SOFTWARE_GL_RE = /swiftshader|llvmpipe|softpipe|software|microsoft basic|mesa offscreen/;

export function detectSoftwareWebGL(renderer: THREE.WebGLRenderer): boolean {
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (!ext) return false;
    const info = `${gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? ''} ${gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? ''}`.toLowerCase();
    return SOFTWARE_GL_RE.test(info);
  } catch {
    return false;
  }
}

export function probeSoftwareWebGL(): boolean {
  try {
    const probe = document.createElement('canvas');
    const gl = probe.getContext('webgl2') || probe.getContext('webgl');
    if (!gl) return false;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const isSw = ext
      ? SOFTWARE_GL_RE.test(
          `${gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? ''} ${gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? ''}`.toLowerCase(),
        )
      : false;
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return isSw;
  } catch {
    return false;
  }
}

export function createDemandRenderLoop(options: {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.Camera;
  controls: CameraTweenControls;
  isSoftwareGl: boolean;
  timeoutMs?: number;
  pollMs?: number;
}) {
  const { renderer, scene, camera, controls, isSoftwareGl, timeoutMs = 450, pollMs = 12 } = options;
  let pendingRaf = 0;
  let needsRender = false;
  let drawing = false;
  let disposed = false;

  const afterDraw = createSoftwareAfterDraw(renderer, isSoftwareGl, () => disposed, timeoutMs, pollMs);

  const doRender = () => {
    pendingRaf = 0;
    if (disposed) return;
    if (drawing) {
      needsRender = true;
      return;
    }
    drawing = true;
    needsRender = false;
    const tweenActive = cameraTween.step();
    controls.update();
    renderer.render(scene, camera);
    afterDraw(() => {
      drawing = false;
      if ((needsRender || tweenActive) && !disposed) requestRender();
    });
  };

  const requestRender = () => {
    if (disposed) return;
    if (drawing) {
      needsRender = true;
      return;
    }
    if (!pendingRaf) pendingRaf = requestAnimationFrame(doRender);
  };

  const cameraTween = createCameraTween({
    camera,
    controls,
    requestRender,
    domElement: renderer.domElement,
    isSoftwareGl,
  });

  return {
    requestRender,
    cameraTween,
    dispose: () => {
      disposed = true;
      cameraTween.dispose();
      if (pendingRaf) cancelAnimationFrame(pendingRaf);
    },
  };
}

export function createSoftwareAfterDraw(
  renderer: THREE.WebGLRenderer,
  isSoftwareGl: boolean,
  isDisposed: () => boolean,
  timeoutMs = 450,
  pollMs = 12,
): (done: () => void) => void {
  return (done: () => void) => {
    if (!isSoftwareGl) {
      done();
      return;
    }
    const gl = renderer.getContext() as WebGL2RenderingContext;
    if (typeof gl.fenceSync !== 'function') {
      setTimeout(done, 16);
      return;
    }
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!sync) {
      done();
      return;
    }
    gl.flush();
    const startTs = performance.now();
    const poll = () => {
      if (isDisposed()) {
        gl.deleteSync(sync);
        return;
      }
      const status = gl.clientWaitSync(sync, 0, 0);
      if (
        status === gl.ALREADY_SIGNALED ||
        status === gl.CONDITION_SATISFIED ||
        status === gl.WAIT_FAILED ||
        performance.now() - startTs > timeoutMs
      ) {
        gl.deleteSync(sync);
        done();
      } else {
        setTimeout(poll, pollMs);
      }
    };
    setTimeout(poll, pollMs);
  };
}

export function createCameraTween(options: CameraTweenOptions): CameraTweenController {
  const {
    camera,
    controls,
    requestRender,
    domElement = null,
    isSoftwareGl = false,
    defaultDurationMs = 360,
    now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now()),
    shouldReduceMotion = prefersReducedMotion,
  } = options;

  const fromPos = new THREE.Vector3();
  const toPos = new THREE.Vector3();
  const fromTarget = new THREE.Vector3();
  const toTarget = new THREE.Vector3();

  let active = false;
  let startTime = 0;
  let durationMs = defaultDurationMs;
  let disposed = false;

  const cancel = () => {
    active = false;
  };

  controls.addEventListener?.('start', cancel);
  domElement?.addEventListener('wheel', cancel, { passive: true });
  domElement?.addEventListener('pointerdown', cancel, { passive: true });

  const animateTo = (
    pos: Vec3Tuple,
    target: Vec3Tuple,
    animOptions?: { durationMs?: number; immediate?: boolean },
  ) => {
    if (disposed) return;
    active = false;
    toPos.set(pos[0], pos[1], pos[2]);
    toTarget.set(target[0], target[1], target[2]);

    const dur = animOptions?.durationMs ?? defaultDurationMs;
    const alreadyThere =
      camera.position.distanceToSquared(toPos) <= EPSILON_SQ &&
      controls.target.distanceToSquared(toTarget) <= EPSILON_SQ;

    if (animOptions?.immediate || isSoftwareGl || shouldReduceMotion() || dur <= 0 || alreadyThere) {
      camera.position.copy(toPos);
      controls.target.copy(toTarget);
      camera.lookAt?.(controls.target);
      controls.update();
      requestRender();
      return;
    }

    fromPos.copy(camera.position);
    fromTarget.copy(controls.target);
    startTime = now();
    durationMs = dur;
    active = true;
    requestRender();
  };

  const step = (timestamp?: number): boolean => {
    if (!active || disposed) return false;
    const elapsed = (timestamp ?? now()) - startTime;
    const progress = durationMs > 0 ? Math.max(0, Math.min(1, elapsed / durationMs)) : 1;
    const eased = easeOutCubic(progress);

    camera.position.lerpVectors(fromPos, toPos, eased);
    controls.target.lerpVectors(fromTarget, toTarget, eased);

    if (progress >= 1) {
      camera.position.copy(toPos);
      controls.target.copy(toTarget);
      active = false;
    }
    return active;
  };

  const dispose = () => {
    disposed = true;
    active = false;
    controls.removeEventListener?.('start', cancel);
    domElement?.removeEventListener('wheel', cancel);
    domElement?.removeEventListener('pointerdown', cancel);
  };

  return {
    animateTo,
    step,
    isActive: () => active,
    cancel,
    dispose,
  };
}
