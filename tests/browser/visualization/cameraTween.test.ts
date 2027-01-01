import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { createCameraTween, easeOutCubic } from '../../../src/core/visualization/cameraTween';

function createHarness(opts?: { isSoftwareGl?: boolean; reduceMotion?: boolean }) {
  let clock = 1000;
  let renderCalls = 0;
  let updateCalls = 0;
  const listeners = new Map<string, Set<() => void>>();

  const camera = new THREE.PerspectiveCamera(45, 1.5, 0.1, 200);
  camera.position.set(0, 0, 10);

  const controls = {
    target: new THREE.Vector3(0, 0, 0),
    update: () => {
      updateCalls++;
      return true;
    },
    addEventListener: (type: string, fn: () => void) => {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type)!.add(fn);
    },
    removeEventListener: (type: string, fn: () => void) => {
      listeners.get(type)?.delete(fn);
    },
  };

  const domElement = new EventTarget();

  const tween = createCameraTween({
    camera,
    controls,
    domElement,
    isSoftwareGl: opts?.isSoftwareGl ?? false,
    shouldReduceMotion: () => opts?.reduceMotion ?? false,
    now: () => clock,
    requestRender: () => {
      renderCalls++;
    },
  });

  return {
    camera,
    controls,
    domElement,
    tween,
    advance: (ms: number) => {
      clock += ms;
    },
    fireControlEvent: (type: string) => {
      listeners.get(type)?.forEach((fn) => fn());
    },
    getRenderCalls: () => renderCalls,
    getUpdateCalls: () => updateCalls,
  };
}

test('easeOutCubic starts at 0, ends at 1, and decelerates monotonically', () => {
  assert.equal(easeOutCubic(0), 0);
  assert.equal(easeOutCubic(1), 1);
  assert.equal(easeOutCubic(-0.5), 0);
  assert.equal(easeOutCubic(1.5), 1);
  const mid = easeOutCubic(0.5);
  assert.ok(mid > 0.8 && mid < 0.9, `expected easeOutCubic(0.5) = 0.875, got ${mid}`);
});

test('createCameraTween interpolates camera.position and controls.target over 360ms and settles idle', () => {
  const h = createHarness();
  h.tween.animateTo([10, 20, 30], [1, 2, 3]);

  assert.equal(h.tween.isActive(), true);
  assert.equal(h.getRenderCalls(), 1);

  h.advance(180);
  const stillRunning = h.tween.step();
  assert.equal(stillRunning, true);
  assert.equal(h.tween.isActive(), true);
  assert.ok(Math.abs(h.camera.position.x - 10 * easeOutCubic(0.5)) < 1e-4);
  assert.ok(Math.abs(h.controls.target.y - 2 * easeOutCubic(0.5)) < 1e-4);

  h.advance(180);
  const afterEnd = h.tween.step();
  assert.equal(afterEnd, false);
  assert.equal(h.tween.isActive(), false);
  assert.deepEqual(h.camera.position.toArray(), [10, 20, 30]);
  assert.deepEqual(h.controls.target.toArray(), [1, 2, 3]);

  // Further step calls remain idle
  assert.equal(h.tween.step(), false);
});

test('createCameraTween snaps immediately on immediate option, reduced motion, or software WebGL', () => {
  for (const mode of ['immediate', 'reduced', 'software'] as const) {
    const h = createHarness({
      reduceMotion: mode === 'reduced',
      isSoftwareGl: mode === 'software',
    });
    h.tween.animateTo([5, 6, 7], [1, 2, 3], mode === 'immediate' ? { immediate: true } : undefined);
    assert.equal(h.tween.isActive(), false, `mode=${mode} should not stay active`);
    assert.deepEqual(h.camera.position.toArray(), [5, 6, 7]);
    assert.deepEqual(h.controls.target.toArray(), [1, 2, 3]);
    assert.equal(h.getUpdateCalls(), 1);
    assert.equal(h.getRenderCalls(), 1);
  }
});

test('createCameraTween cancels immediately on OrbitControls start, wheel, pointerdown, and dispose', () => {
  const h = createHarness();

  // Cancel on OrbitControls start
  h.tween.animateTo([10, 0, 10], [0, 0, 0]);
  h.advance(100);
  h.tween.step();
  const posAtCancel = h.camera.position.clone();
  h.fireControlEvent('start');
  assert.equal(h.tween.isActive(), false);
  h.advance(500);
  assert.equal(h.tween.step(), false);
  assert.deepEqual(h.camera.position.toArray(), posAtCancel.toArray());

  // Cancel on wheel
  h.tween.animateTo([20, 0, 20], [0, 0, 0]);
  assert.equal(h.tween.isActive(), true);
  h.domElement.dispatchEvent(new Event('wheel'));
  assert.equal(h.tween.isActive(), false);

  // Cancel on pointerdown
  h.tween.animateTo([30, 0, 30], [0, 0, 0]);
  assert.equal(h.tween.isActive(), true);
  h.domElement.dispatchEvent(new Event('pointerdown'));
  assert.equal(h.tween.isActive(), false);

  // Cancel and ignore future calls on dispose
  h.tween.animateTo([40, 0, 40], [0, 0, 0]);
  assert.equal(h.tween.isActive(), true);
  h.tween.dispose();
  assert.equal(h.tween.isActive(), false);
  h.tween.animateTo([50, 0, 50], [0, 0, 0]);
  assert.equal(h.tween.isActive(), false);
});

test('new animateTo request supersedes an in-flight transition from current pose', () => {
  const h = createHarness();
  h.tween.animateTo([10, 0, 10], [0, 0, 0]);
  h.advance(180);
  h.tween.step();
  const midX = h.camera.position.x;
  assert.ok(midX > 5);

  h.tween.animateTo([0, 10, 10], [0, 1, 0]);
  assert.equal(h.tween.isActive(), true);
  h.advance(360);
  assert.equal(h.tween.step(), false);
  assert.deepEqual(h.camera.position.toArray(), [0, 10, 10]);
  assert.deepEqual(h.controls.target.toArray(), [0, 1, 0]);
});
