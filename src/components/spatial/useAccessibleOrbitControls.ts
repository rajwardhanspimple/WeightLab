import { useCallback, useEffect, useId, useRef, useState } from 'react';
import * as THREE from 'three';
import type { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export interface AccessibleOrbitController {
  camera: THREE.PerspectiveCamera;
  controls: Pick<
    OrbitControls,
    'target' | 'minDistance' | 'maxDistance' | 'minPolarAngle' | 'maxPolarAngle' | 'update'
  >;
  requestRender: () => void;
}

export interface UseAccessibleOrbitControlsOptions {
  canvasElement: HTMLCanvasElement | null;
  getController: () => AccessibleOrbitController | null;
  label: string;
  onResetView: () => void;
  onStepItem?: (delta: -1 | 1) => string | void;
  onActivateItem?: () => string | void;
  orbitStepRad?: number;
  panFactor?: number;
  zoomFactor?: number;
  liveAnnouncement?: string;
  announceDebounceMs?: number;
}

export interface AccessibleOrbitActions {
  descriptionId: string;
  liveMessage: string;
  toolbarFocusRef: React.RefObject<HTMLButtonElement | null>;
  announce: (message: string) => void;
  orbitLeft: () => void;
  orbitRight: () => void;
  orbitUp: () => void;
  orbitDown: () => void;
  panLeft: () => void;
  panRight: () => void;
  panUp: () => void;
  panDown: () => void;
  zoomIn: () => void;
  zoomOut: () => void;
  resetView: () => void;
  stepPrev: () => void;
  stepNext: () => void;
  activateItem: () => void;
}

const DEFAULT_ORBIT_STEP_RAD = Math.PI / 18; // 10 degrees per step
const DEFAULT_PAN_FACTOR = 0.08;
const DEFAULT_ZOOM_FACTOR = 0.85;
const MIN_ANNOUNCE_DEBOUNCE_MS = 250;

/**
 * Orbits the camera around controls.target using spherical coordinates,
 * clamping polar angle phi to prevent gimbal lock and calling requestRender().
 */
export function applyOrbitStep(
  controller: AccessibleOrbitController,
  deltaAzimuthRad: number,
  deltaPolarRad: number,
): boolean {
  const { camera, controls, requestRender } = controller;
  const offset = new THREE.Vector3().subVectors(camera.position, controls.target);
  if (offset.lengthSq() === 0) return false;

  const spherical = new THREE.Spherical().setFromVector3(offset);
  spherical.theta += deltaAzimuthRad;
  spherical.phi += deltaPolarRad;

  const minPhi = Math.max(0.05, Number.isFinite(controls.minPolarAngle) ? controls.minPolarAngle : 0.05);
  const maxPhi = Math.min(
    Math.PI - 0.05,
    Number.isFinite(controls.maxPolarAngle) ? controls.maxPolarAngle : Math.PI - 0.05,
  );
  spherical.phi = Math.max(minPhi, Math.min(maxPhi, spherical.phi));
  spherical.makeSafe();

  offset.setFromSpherical(spherical);
  camera.position.copy(controls.target).add(offset);
  camera.lookAt(controls.target);
  controls.update();
  requestRender();
  return true;
}

/**
 * Pans camera.position and controls.target together along the camera's local right/up axes,
 * scaled proportionally to the current camera distance from target.
 */
export function applyPanStep(
  controller: AccessibleOrbitController,
  deltaRight: number,
  deltaUp: number,
  panFactor = DEFAULT_PAN_FACTOR,
): boolean {
  const { camera, controls, requestRender } = controller;
  const distance = Math.max(0.5, camera.position.distanceTo(controls.target));
  const step = distance * panFactor;

  camera.updateMatrixWorld();
  const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0).normalize();
  const up = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1).normalize();

  const panOffset = new THREE.Vector3()
    .addScaledVector(right, deltaRight * step)
    .addScaledVector(up, deltaUp * step);

  camera.position.add(panOffset);
  controls.target.add(panOffset);
  controls.update();
  requestRender();
  return true;
}

/**
 * Zooms the camera toward or away from controls.target, clamped strictly to
 * [controls.minDistance, controls.maxDistance], and invokes requestRender().
 */
export function applyZoomStep(
  controller: AccessibleOrbitController,
  direction: 'in' | 'out',
  zoomFactor = DEFAULT_ZOOM_FACTOR,
): { distance: number; clamped: boolean } | null {
  const { camera, controls, requestRender } = controller;
  const offset = new THREE.Vector3().subVectors(camera.position, controls.target);
  const currentDist = offset.length();
  const minDist =
    Number.isFinite(controls.minDistance) && controls.minDistance > 0 ? controls.minDistance : 0.5;
  const maxDist =
    Number.isFinite(controls.maxDistance) && controls.maxDistance > minDist ? controls.maxDistance : 500;

  const scale = direction === 'in' ? zoomFactor : 1 / zoomFactor;
  const rawNext = (currentDist > 0 ? currentDist : minDist) * scale;
  const nextDist = Math.max(minDist, Math.min(maxDist, rawNext));
  const clamped = Math.abs(nextDist - rawNext) > 1e-6;

  if (currentDist > 0) {
    offset.setLength(nextDist);
  } else {
    offset.set(0, 0, nextDist);
  }

  camera.position.copy(controls.target).add(offset);
  controls.update();
  requestRender();
  return { distance: nextDist, clamped };
}

export function useAccessibleOrbitControls({
  canvasElement,
  getController,
  label,
  onResetView,
  onStepItem,
  onActivateItem,
  orbitStepRad = DEFAULT_ORBIT_STEP_RAD,
  panFactor = DEFAULT_PAN_FACTOR,
  zoomFactor = DEFAULT_ZOOM_FACTOR,
  liveAnnouncement,
  announceDebounceMs = 260,
}: UseAccessibleOrbitControlsOptions): AccessibleOrbitActions {
  const descriptionId = useId();
  const toolbarFocusRef = useRef<HTMLButtonElement | null>(null);
  const [liveMessage, setLiveMessage] = useState<string>('');
  const announceTimerRef = useRef<number | null>(null);
  const prevExternalAnnouncementRef = useRef<string | undefined>(liveAnnouncement);

  const getControllerRef = useRef(getController);
  getControllerRef.current = getController;
  const onResetViewRef = useRef(onResetView);
  onResetViewRef.current = onResetView;
  const onStepItemRef = useRef(onStepItem);
  onStepItemRef.current = onStepItem;
  const onActivateItemRef = useRef(onActivateItem);
  onActivateItemRef.current = onActivateItem;

  const debounceDelay = Math.max(MIN_ANNOUNCE_DEBOUNCE_MS, announceDebounceMs);

  const announce = useCallback(
    (message: string) => {
      if (!message) return;
      if (announceTimerRef.current !== null) {
        window.clearTimeout(announceTimerRef.current);
      }
      announceTimerRef.current = window.setTimeout(() => {
        announceTimerRef.current = null;
        setLiveMessage(message);
      }, debounceDelay);
    },
    [debounceDelay],
  );

  // Cleanup pending announcement timer on unmount
  useEffect(() => {
    return () => {
      if (announceTimerRef.current !== null) {
        window.clearTimeout(announceTimerRef.current);
        announceTimerRef.current = null;
      }
    };
  }, []);

  // Debounce external state announcements (e.g., mode/filter/selection changes)
  useEffect(() => {
    if (liveAnnouncement && liveAnnouncement !== prevExternalAnnouncementRef.current) {
      announce(liveAnnouncement);
    }
    prevExternalAnnouncementRef.current = liveAnnouncement;
  }, [liveAnnouncement, announce]);

  const orbitLeft = useCallback(() => {
    const ctrl = getControllerRef.current();
    if (ctrl && applyOrbitStep(ctrl, orbitStepRad, 0)) {
      announce('Orbited camera left');
    }
  }, [orbitStepRad, announce]);

  const orbitRight = useCallback(() => {
    const ctrl = getControllerRef.current();
    if (ctrl && applyOrbitStep(ctrl, -orbitStepRad, 0)) {
      announce('Orbited camera right');
    }
  }, [orbitStepRad, announce]);

  const orbitUp = useCallback(() => {
    const ctrl = getControllerRef.current();
    if (ctrl && applyOrbitStep(ctrl, 0, -orbitStepRad)) {
      announce('Orbited camera up');
    }
  }, [orbitStepRad, announce]);

  const orbitDown = useCallback(() => {
    const ctrl = getControllerRef.current();
    if (ctrl && applyOrbitStep(ctrl, 0, orbitStepRad)) {
      announce('Orbited camera down');
    }
  }, [orbitStepRad, announce]);

  const panLeft = useCallback(() => {
    const ctrl = getControllerRef.current();
    if (ctrl && applyPanStep(ctrl, -1, 0, panFactor)) {
      announce('Panned camera left');
    }
  }, [panFactor, announce]);

  const panRight = useCallback(() => {
    const ctrl = getControllerRef.current();
    if (ctrl && applyPanStep(ctrl, 1, 0, panFactor)) {
      announce('Panned camera right');
    }
  }, [panFactor, announce]);

  const panUp = useCallback(() => {
    const ctrl = getControllerRef.current();
    if (ctrl && applyPanStep(ctrl, 0, 1, panFactor)) {
      announce('Panned camera up');
    }
  }, [panFactor, announce]);

  const panDown = useCallback(() => {
    const ctrl = getControllerRef.current();
    if (ctrl && applyPanStep(ctrl, 0, -1, panFactor)) {
      announce('Panned camera down');
    }
  }, [panFactor, announce]);

  const zoomIn = useCallback(() => {
    const ctrl = getControllerRef.current();
    if (!ctrl) return;
    const res = applyZoomStep(ctrl, 'in', zoomFactor);
    if (res) {
      announce(res.clamped ? 'Zoomed in to minimum distance' : 'Zoomed in');
    }
  }, [zoomFactor, announce]);

  const zoomOut = useCallback(() => {
    const ctrl = getControllerRef.current();
    if (!ctrl) return;
    const res = applyZoomStep(ctrl, 'out', zoomFactor);
    if (res) {
      announce(res.clamped ? 'Zoomed out to maximum distance' : 'Zoomed out');
    }
  }, [zoomFactor, announce]);

  const resetView = useCallback(() => {
    onResetViewRef.current();
    announce('Camera view reset');
  }, [announce]);

  const stepPrev = useCallback(() => {
    const msg = onStepItemRef.current?.(-1);
    if (typeof msg === 'string' && msg) {
      announce(msg);
    }
  }, [announce]);

  const stepNext = useCallback(() => {
    const msg = onStepItemRef.current?.(1);
    if (typeof msg === 'string' && msg) {
      announce(msg);
    }
  }, [announce]);

  const activateItem = useCallback(() => {
    const msg = onActivateItemRef.current?.();
    if (typeof msg === 'string' && msg) {
      announce(msg);
    }
  }, [announce]);

  // Apply WCAG ARIA attributes & keyboard bindings directly to the WebGL canvas element
  useEffect(() => {
    if (!canvasElement) return;

    canvasElement.tabIndex = 0;
    canvasElement.setAttribute('role', 'application');
    canvasElement.setAttribute('aria-roledescription', '3D viewport');
    canvasElement.setAttribute('aria-label', label);
    canvasElement.setAttribute('aria-describedby', descriptionId);
  }, [canvasElement, label, descriptionId]);

  useEffect(() => {
    if (!canvasElement) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      switch (e.key) {
        case 'ArrowLeft':
          e.preventDefault();
          if (e.shiftKey) panLeft();
          else orbitLeft();
          break;
        case 'ArrowRight':
          e.preventDefault();
          if (e.shiftKey) panRight();
          else orbitRight();
          break;
        case 'ArrowUp':
          e.preventDefault();
          if (e.shiftKey) panUp();
          else orbitUp();
          break;
        case 'ArrowDown':
          e.preventDefault();
          if (e.shiftKey) panDown();
          else orbitDown();
          break;
        case '+':
        case '=':
          e.preventDefault();
          zoomIn();
          break;
        case '-':
        case '_':
          e.preventDefault();
          zoomOut();
          break;
        case 'Home':
        case '0':
          e.preventDefault();
          resetView();
          break;
        case '[':
          e.preventDefault();
          stepPrev();
          break;
        case ']':
          e.preventDefault();
          stepNext();
          break;
        case 'Enter':
        case ' ':
          e.preventDefault();
          activateItem();
          break;
        case 'Escape':
          e.preventDefault();
          toolbarFocusRef.current?.focus();
          announce('Moved focus to 3D camera controls');
          break;
        default:
          break;
      }
    };

    canvasElement.addEventListener('keydown', handleKeyDown);
    return () => {
      canvasElement.removeEventListener('keydown', handleKeyDown);
    };
  }, [
    canvasElement,
    orbitLeft,
    orbitRight,
    orbitUp,
    orbitDown,
    panLeft,
    panRight,
    panUp,
    panDown,
    zoomIn,
    zoomOut,
    resetView,
    stepPrev,
    stepNext,
    activateItem,
    announce,
  ]);

  return {
    descriptionId,
    liveMessage,
    toolbarFocusRef,
    announce,
    orbitLeft,
    orbitRight,
    orbitUp,
    orbitDown,
    panLeft,
    panRight,
    panUp,
    panDown,
    zoomIn,
    zoomOut,
    resetView,
    stepPrev,
    stepNext,
    activateItem,
  };
}
