import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  computeOrientationPreservingCamera,
  createCameraTransition,
  DEFAULT_CAMERA_TRANSITION_MS,
  easeOutCubic,
  stepCameraTransition,
} from '../../../src/core/visualization/cameraTransition';
import {
  buildSpatialBreadcrumbs,
  resolveActiveSpatialLevel,
  SPATIAL_LEVEL_ORDER,
} from '../../../src/core/visualization/spatialNavigation';
import { DEMO_FIXTURES, loadDemoModel } from '../../../src/data/demoModels';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');

test('cameraTransition clamps durations into 250-400 ms smooth range', () => {
  assert.ok(DEFAULT_CAMERA_TRANSITION_MS >= 250 && DEFAULT_CAMERA_TRANSITION_MS <= 400);

  const short = createCameraTransition(
    [0, 0, 10],
    [10, 0, 10],
    [0, 0, 0],
    [2, 0, 0],
    100,
    { durationMs: 50, reducedMotion: false },
  );
  assert.equal(short.durationMs, 250);

  const long = createCameraTransition(
    [0, 0, 10],
    [10, 0, 10],
    [0, 0, 0],
    [2, 0, 0],
    100,
    { durationMs: 900, reducedMotion: false },
  );
  assert.equal(long.durationMs, 400);
});

test('cameraTransition interpolates smoothly with cubic ease-out and finishes at target', () => {
  const tr = createCameraTransition(
    [0, 0, 20],
    [10, 4, 10],
    [0, 0, 0],
    [2, -2, 4],
    1000,
    { durationMs: 320, reducedMotion: false },
  );

  const mid = stepCameraTransition(tr, 1160);
  assert.equal(mid.done, false);
  const easedMid = easeOutCubic(0.5);
  assert.ok(Math.abs(mid.pos[0] - 10 * easedMid) < 1e-5);
  assert.ok(Math.abs(mid.pos[1] - 4 * easedMid) < 1e-5);
  assert.ok(Math.abs(mid.pos[2] - (20 + (10 - 20) * easedMid)) < 1e-5);
  assert.ok(Math.abs(mid.target[0] - 2 * easedMid) < 1e-5);

  const end = stepCameraTransition(tr, 1320);
  assert.equal(end.done, true);
  assert.deepEqual(end.pos, [10, 4, 10]);
  assert.deepEqual(end.target, [2, -2, 4]);
});

test('cameraTransition snaps immediately when prefers-reduced-motion or immediate is true', () => {
  const reduced = createCameraTransition(
    [0, 0, 20],
    [8, 6, 4],
    [0, 0, 0],
    [1, 2, 3],
    500,
    { reducedMotion: true },
  );
  assert.equal(reduced.durationMs, 0);
  const frame = stepCameraTransition(reduced, 500);
  assert.equal(frame.done, true);
  assert.deepEqual(frame.pos, [8, 6, 4]);
  assert.deepEqual(frame.target, [1, 2, 3]);

  const immediate = createCameraTransition(
    [0, 0, 20],
    [8, 6, 4],
    [0, 0, 0],
    [1, 2, 3],
    500,
    { reducedMotion: false, immediate: true },
  );
  assert.equal(immediate.durationMs, 0);
  assert.equal(stepCameraTransition(immediate, 500).done, true);
});

test('computeOrientationPreservingCamera preserves spherical direction while reframing target & distance', () => {
  const currentPos: [number, number, number] = [-10, 5, 10];
  const currentTarget: [number, number, number] = [0, 5, 0];
  const newTarget: [number, number, number] = [2, -3, 1];
  const fallbackPos: [number, number, number] = [20, 20, 20];

  const result = computeOrientationPreservingCamera(
    currentPos,
    currentTarget,
    newTarget,
    fallbackPos,
  );

  assert.deepEqual(result.target, newTarget);

  const ox = result.pos[0] - result.target[0];
  const oy = result.pos[1] - result.target[1];
  const oz = result.pos[2] - result.target[2];
  const len = Math.hypot(ox, oy, oz);
  assert.ok(Math.abs(ox / len - -Math.SQRT1_2) < 1e-5);
  assert.ok(Math.abs(oy / len) < 1e-5);
  assert.ok(Math.abs(oz / len - Math.SQRT1_2) < 1e-5);

  const desiredDist = Math.hypot(
    fallbackPos[0] - newTarget[0],
    fallbackPos[1] - newTarget[1],
    fallbackPos[2] - newTarget[2],
  );
  assert.ok(Math.abs(len - desiredDist) < 1e-5);
});

test('spatialNavigation defines all 8 hierarchy levels and builds interactive breadcrumbs', async () => {
  assert.deepEqual(SPATIAL_LEVEL_ORDER, [
    'model',
    'layer',
    'component',
    'tensor',
    'region',
    'weight',
    'byte',
    'bit',
  ]);

  const model = await loadDemoModel(DEMO_FIXTURES[0].id);
  const tensor = model.tensors.find((t) => t.name.includes('layers.0')) ?? model.tensors[0];

  assert.equal(resolveActiveSpatialLevel('3d-model', null, null), 'model');
  assert.equal(resolveActiveSpatialLevel('3d-model', null, 'tensor'), 'tensor');
  assert.equal(resolveActiveSpatialLevel('3d-heightmap', null, null), 'weight');
  assert.equal(resolveActiveSpatialLevel('3d-model', tensor.name, 'byte'), 'byte');
  assert.equal(resolveActiveSpatialLevel('3d-model', tensor.name, null), 'bit');

  const crumbs = buildSpatialBreadcrumbs({
    model,
    activeTensor: tensor,
    selectedCell: { row: 3, col: 7 },
    selectedRegion: { rowStart: 0, rowEnd: 16, colStart: 0, colEnd: 16, outerIndex: 0 },
    selectedByteOffset: 42,
    selectedBitIndex: 5,
    activeLevel: 'bit',
  });

  assert.equal(crumbs.length, 8);
  assert.deepEqual(
    crumbs.map((c) => c.level),
    [...SPATIAL_LEVEL_ORDER],
  );
  assert.ok(crumbs.find((c) => c.level === 'model')?.fullTitle.includes(model.fileName));
  assert.ok(crumbs.find((c) => c.level === 'tensor')?.fullTitle.includes(tensor.name));
  assert.equal(crumbs.find((c) => c.level === 'weight')?.valueLabel, '[3, 7]');
  assert.equal(crumbs.find((c) => c.level === 'byte')?.valueLabel, '+42');
  assert.equal(crumbs.find((c) => c.level === 'bit')?.valueLabel, 'b2');
  assert.equal(crumbs.find((c) => c.level === 'bit')?.active, true);
  assert.equal(
    crumbs.every((c) => c.available),
    true,
  );
});

test('persistent WebGL stage owns the sole WebGLRenderer and unified accessibility across 3D scenes', () => {
  const componentsDir = path.join(ROOT_DIR, 'src', 'components', 'spatial');
  const stageSource = fs.readFileSync(
    path.join(componentsDir, 'PersistentWebGLStage.tsx'),
    'utf8',
  );
  assert.ok(stageSource.includes('new THREE.WebGLRenderer'));
  assert.ok(stageSource.includes('ACESFilmicToneMapping'));
  assert.ok(stageSource.includes('RoomEnvironment'));
  assert.ok(stageSource.includes('Accessible3DViewport'));
  assert.ok(stageSource.includes('useAccessibleOrbitControls'));

  const sceneFiles = [
    'Scene3DModel.tsx',
    'Scene3DNeurons.tsx',
    'Scene3DHeightmap.tsx',
    'Scene3DTensorEditor.tsx',
  ];

  for (const file of sceneFiles) {
    const src = fs.readFileSync(path.join(componentsDir, file), 'utf8');
    assert.ok(
      !src.includes('new THREE.WebGLRenderer'),
      `${file} must not instantiate its own WebGLRenderer`,
    );
    assert.ok(
      !src.includes('new OrbitControls'),
      `${file} must not instantiate its own OrbitControls`,
    );
    assert.ok(
      src.includes('useWebGLStage'),
      `${file} must attach to the persistent stage via useWebGLStage`,
    );
    assert.ok(
      src.includes('setAccessibilityConfig'),
      `${file} must register accessibility metadata with the persistent stage`,
    );
  }
});

test('BinaryStack preserves controlled jumpOffset and 3D stage return link', () => {
  const binarySource = fs.readFileSync(
    path.join(ROOT_DIR, 'src', 'components', 'inspection', 'BinaryStack.tsx'),
    'utf8',
  );
  assert.ok(binarySource.includes('jumpOffset'));
  assert.ok(binarySource.includes('setJumpOffset'));
  assert.ok(binarySource.includes('selectedByteOffset'));
  assert.ok(binarySource.includes('binary-open-3d-stage'));
});
