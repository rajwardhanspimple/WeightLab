import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import {
  createBoxEdgesGeometry,
  createInstancedPlaneGeometry,
  disposeGroupChildren,
  disposeObject3D,
  probeSoftwareWebGL,
} from '../../../src/core/visualization/threeDispose';

function trackDispose<T extends { dispose: () => void }>(obj: T): { count: () => number } {
  let calls = 0;
  const orig = obj.dispose.bind(obj);
  obj.dispose = () => {
    calls += 1;
    orig();
  };
  return { count: () => calls };
}

test('disposeObject3D disposes nested groups and deduplicates shared geometries, materials, and textures', () => {
  const root = new THREE.Group();
  const childGroup = new THREE.Group();
  root.add(childGroup);

  const sharedGeo = new THREE.BoxGeometry(1, 1, 1);
  const sharedTex = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  const sharedMat = new THREE.MeshStandardMaterial({ map: sharedTex });

  const geoCalls = trackDispose(sharedGeo);
  const matCalls = trackDispose(sharedMat);
  const texCalls = trackDispose(sharedTex);

  const uniqueGeo = new THREE.PlaneGeometry(2, 2);
  const uniqueMat = new THREE.LineBasicMaterial({ color: 0x22d3ee });
  const uniqueGeoCalls = trackDispose(uniqueGeo);
  const uniqueMatCalls = trackDispose(uniqueMat);

  childGroup.add(new THREE.Mesh(sharedGeo, sharedMat));
  childGroup.add(new THREE.Mesh(sharedGeo, sharedMat));
  root.add(new THREE.LineSegments(uniqueGeo, uniqueMat));

  disposeObject3D(root);

  assert.equal(geoCalls.count(), 1);
  assert.equal(matCalls.count(), 1);
  assert.equal(texCalls.count(), 1);
  assert.equal(uniqueGeoCalls.count(), 1);
  assert.equal(uniqueMatCalls.count(), 1);
});

test('disposeObject3D disposes Sprite SpriteMaterial and CanvasTexture-like maps', () => {
  const fakeCanvas = { width: 768, height: 108 } as HTMLCanvasElement;
  const canvasTex = new THREE.CanvasTexture(fakeCanvas);
  const spriteMat = new THREE.SpriteMaterial({ map: canvasTex, transparent: true });
  const sprite = new THREE.Sprite(spriteMat);

  const texCalls = trackDispose(canvasTex);
  const matCalls = trackDispose(spriteMat);
  const geoCalls = trackDispose(sprite.geometry);

  disposeObject3D(sprite);

  assert.equal(texCalls.count(), 1);
  assert.equal(matCalls.count(), 1);
  assert.equal(geoCalls.count(), 1);
});

test('disposeObject3D disposes material arrays and their owned textures', () => {
  const geo = new THREE.BoxGeometry(1, 1, 1);
  const texA = new THREE.DataTexture(new Uint8Array([255, 0, 0, 255]), 1, 1);
  const texB = new THREE.DataTexture(new Uint8Array([0, 255, 0, 255]), 1, 1);
  const matA = new THREE.MeshBasicMaterial({ map: texA });
  const matB = new THREE.MeshStandardMaterial({ map: texB, alphaMap: texA });

  const geoCalls = trackDispose(geo);
  const matACalls = trackDispose(matA);
  const matBCalls = trackDispose(matB);
  const texACalls = trackDispose(texA);
  const texBCalls = trackDispose(texB);

  const mesh = new THREE.Mesh(geo, [matA, matB]);
  disposeObject3D(mesh);

  assert.equal(geoCalls.count(), 1);
  assert.equal(matACalls.count(), 1);
  assert.equal(matBCalls.count(), 1);
  assert.equal(texACalls.count(), 1);
  assert.equal(texBCalls.count(), 1);
});

test('disposeObject3D disposes GridHelper geometry and material', () => {
  const grid = new THREE.GridHelper(32, 32, 0x162033, 0x0c1320);
  const geoCalls = trackDispose(grid.geometry);
  const mats = Array.isArray(grid.material) ? grid.material : [grid.material];
  const matTrackers = mats.map((m) => trackDispose(m));

  disposeObject3D(grid);

  assert.equal(geoCalls.count(), 1);
  for (const tracker of matTrackers) {
    assert.equal(tracker.count(), 1);
  }
});

test('disposeObject3D respects skipTextures for both material properties and ShaderMaterial uniforms', () => {
  const sharedAtlas = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  const ownedTex = new THREE.DataTexture(new Uint8Array([0, 0, 255, 255]), 1, 1);

  const atlasCalls = trackDispose(sharedAtlas);
  const ownedCalls = trackDispose(ownedTex);

  const shaderMat = new THREE.ShaderMaterial({
    uniforms: {
      uAtlas: { value: sharedAtlas },
      uOwned: { value: ownedTex },
    },
  });
  const basicMat = new THREE.MeshBasicMaterial({ map: sharedAtlas });
  const shaderMatCalls = trackDispose(shaderMat);
  const basicMatCalls = trackDispose(basicMat);

  const group = new THREE.Group();
  group.add(new THREE.Mesh(new THREE.PlaneGeometry(1, 1), shaderMat));
  group.add(new THREE.Mesh(new THREE.PlaneGeometry(1, 1), basicMat));

  disposeObject3D(group, { skipTextures: new Set([sharedAtlas]) });

  assert.equal(atlasCalls.count(), 0);
  assert.equal(ownedCalls.count(), 1);
  assert.equal(shaderMatCalls.count(), 1);
  assert.equal(basicMatCalls.count(), 1);
});

test('disposeGroupChildren detaches all children and disposes their resources', () => {
  const group = new THREE.Group();
  const geo1 = new THREE.BoxGeometry(1, 1, 1);
  const mat1 = new THREE.MeshBasicMaterial();
  const geo2 = new THREE.PlaneGeometry(1, 1);
  const mat2 = new THREE.MeshBasicMaterial();

  const geo1Calls = trackDispose(geo1);
  const mat1Calls = trackDispose(mat1);
  const geo2Calls = trackDispose(geo2);
  const mat2Calls = trackDispose(mat2);

  group.add(new THREE.Mesh(geo1, mat1));
  group.add(new THREE.Mesh(geo2, mat2));
  assert.equal(group.children.length, 2);

  disposeGroupChildren(group);

  assert.equal(group.children.length, 0);
  assert.equal(geo1Calls.count(), 1);
  assert.equal(mat1Calls.count(), 1);
  assert.equal(geo2Calls.count(), 1);
  assert.equal(mat2Calls.count(), 1);
});

test('createInstancedPlaneGeometry clones PlaneGeometry attributes and disposes the temporary plane', () => {
  const instGeo = createInstancedPlaneGeometry();
  assert.equal(instGeo.getAttribute('position').count, 4);
  assert.equal(instGeo.getAttribute('uv').count, 4);
  assert.equal(instGeo.index?.count, 6);
  instGeo.dispose();
});

test('createBoxEdgesGeometry returns valid edge positions and disposes the temporary box', () => {
  const edges = createBoxEdgesGeometry(2, 3, 4);
  assert.ok(edges.getAttribute('position').count > 0);
  edges.dispose();
});

test('probeSoftwareWebGL calls WEBGL_lose_context.loseContext() and guards missing extension', () => {
  const originalDocument = globalThis.document;
  try {
    let loseContextCalls = 0;
    const mockGl = {
      getExtension(name: string) {
        if (name === 'WEBGL_debug_renderer_info') {
          return { UNMASKED_VENDOR_WEBGL: 1, UNMASKED_RENDERER_WEBGL: 2 };
        }
        if (name === 'WEBGL_lose_context') {
          return {
            loseContext: () => {
              loseContextCalls += 1;
            },
          };
        }
        return null;
      },
      getParameter(param: number) {
        return param === 1 ? 'Google Inc.' : 'ANGLE (Google SwiftShader)';
      },
    };
    (globalThis as unknown as { document: unknown }).document = {
      createElement: () => ({
        getContext: () => mockGl,
      }),
    };

    assert.equal(probeSoftwareWebGL(), true);
    assert.equal(loseContextCalls, 1);

    // Missing WEBGL_lose_context should not throw
    (globalThis as unknown as { document: unknown }).document = {
      createElement: () => ({
        getContext: () => ({
          getExtension: () => null,
          getParameter: () => '',
        }),
      }),
    };
    assert.equal(probeSoftwareWebGL(), false);
  } finally {
    (globalThis as unknown as { document: unknown }).document = originalDocument;
  }
});
