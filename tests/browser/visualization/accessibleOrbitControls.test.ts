import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import {
  applyOrbitStep,
  applyPanStep,
  applyZoomStep,
  type AccessibleOrbitController,
} from '../../../src/components/spatial/useAccessibleOrbitControls';

function createMockController(
  position: [number, number, number],
  target: [number, number, number] = [0, 0, 0],
  options?: { minDistance?: number; maxDistance?: number; minPolarAngle?: number; maxPolarAngle?: number },
) {
  const camera = new THREE.PerspectiveCamera(45, 1.5, 0.1, 200);
  camera.position.set(...position);
  camera.lookAt(...target);
  camera.updateMatrixWorld();

  let updateCount = 0;
  let renderCount = 0;

  const controller: AccessibleOrbitController = {
    camera,
    controls: {
      target: new THREE.Vector3(...target),
      minDistance: options?.minDistance ?? 2,
      maxDistance: options?.maxDistance ?? 50,
      minPolarAngle: options?.minPolarAngle ?? 0,
      maxPolarAngle: options?.maxPolarAngle ?? Math.PI,
      update: () => {
        updateCount++;
        return true;
      },
    },
    requestRender: () => {
      renderCount++;
    },
  };

  return {
    controller,
    getUpdateCount: () => updateCount,
    getRenderCount: () => renderCount,
  };
}

test('applyOrbitStep rotates camera around target at constant radius and requests render', () => {
  const { controller, getUpdateCount, getRenderCount } = createMockController([0, 0, 10], [0, 0, 0]);
  const initialDist = controller.camera.position.distanceTo(controller.controls.target);

  const ok = applyOrbitStep(controller, Math.PI / 4, 0);
  assert.equal(ok, true);
  assert.equal(getUpdateCount(), 1);
  assert.equal(getRenderCount(), 1);

  const nextDist = controller.camera.position.distanceTo(controller.controls.target);
  assert.ok(Math.abs(nextDist - initialDist) < 1e-5, 'orbit should preserve distance to target');
  assert.ok(controller.camera.position.x > 6.5, 'azimuth rotation should move camera along +X');
});

test('applyOrbitStep clamps polar angle away from poles to prevent gimbal lock', () => {
  const { controller } = createMockController([0, 5, 5], [0, 0, 0]);
  // Push hard upward past pole
  applyOrbitStep(controller, 0, -Math.PI);
  const offset = new THREE.Vector3().subVectors(controller.camera.position, controller.controls.target);
  const spherical = new THREE.Spherical().setFromVector3(offset);
  assert.ok(spherical.phi >= 0.049, `phi should stay >= 0.05, got ${spherical.phi}`);
});

test('applyPanStep shifts both camera and target by the same vector', () => {
  const { controller, getRenderCount } = createMockController([0, 0, 10], [0, 0, 0]);
  const initialOffset = new THREE.Vector3().subVectors(controller.camera.position, controller.controls.target);

  const ok = applyPanStep(controller, 1, 0, 0.1);
  assert.equal(ok, true);
  assert.equal(getRenderCount(), 1);

  const nextOffset = new THREE.Vector3().subVectors(controller.camera.position, controller.controls.target);
  assert.ok(nextOffset.distanceTo(initialOffset) < 1e-5, 'pan should keep camera-to-target offset invariant');
  assert.ok(controller.controls.target.x > 0.9, 'panning right should translate target along +X');
});

test('applyZoomStep zooms in/out and clamps strictly to minDistance and maxDistance', () => {
  const { controller, getRenderCount } = createMockController([0, 0, 10], [0, 0, 0], {
    minDistance: 4,
    maxDistance: 12,
  });

  const zoomInRes = applyZoomStep(controller, 'in', 0.8);
  assert.ok(zoomInRes);
  assert.ok(Math.abs(zoomInRes.distance - 8) < 1e-5);
  assert.equal(zoomInRes.clamped, false);

  // Zoom in far past minDistance
  const clampedIn = applyZoomStep(controller, 'in', 0.1);
  assert.ok(clampedIn);
  assert.ok(Math.abs(clampedIn.distance - 4) < 1e-5);
  assert.equal(clampedIn.clamped, true);

  // Zoom out far past maxDistance
  const clampedOut = applyZoomStep(controller, 'out', 0.1);
  assert.ok(clampedOut);
  assert.ok(Math.abs(clampedOut.distance - 12) < 1e-5);
  assert.equal(clampedOut.clamped, true);
  assert.equal(getRenderCount(), 3);
});
