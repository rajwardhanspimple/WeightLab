import * as THREE from 'three';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { ColormapName, sampleColormap, valueToNormalized } from './colormaps';
import { TensorRecord, UnifiedModel } from '../types';
import { computeLodChannels } from '../weightMath';

export function buildTensorTerrainGeometry(
  values: Float32Array,
  logicalShape: number[],
  cmap: ColormapName,
  maxRes = 64,
  heightScale = 2.4,
): THREE.BufferGeometry {
  const tile = computeLodChannels(values, logicalShape, maxRes, maxRes);
  const { rows, cols, absMax, signedMean, minVal, maxVal } = tile;
  const maxMag = Math.max(Math.abs(minVal), Math.abs(maxVal), 1e-5);

  const width = 10;
  const depth = (rows / Math.max(1, cols)) * 10;
  const segX = Math.max(1, cols - 1);
  const segZ = Math.max(1, rows - 1);

  const geo = new THREE.PlaneGeometry(width, depth, segX, segZ);
  geo.rotateX(-Math.PI / 2);

  const pos = geo.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(pos.count * 3);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      if (idx >= pos.count) continue;
      const val = signedMean[idx];
      const h=Number.isFinite(val)&&Number.isFinite(absMax[idx])?(absMax[idx]/maxMag)*heightScale*(val<0?-.45:1):0;
      pos.setY(idx, h);

      const t = valueToNormalized(val, minVal, maxVal, cmap !== 'viridis');
      const rgb=Number.isFinite(val)?sampleColormap(t,cmap):{r:71,g:85,b:105};
      colors[idx * 3] = rgb.r / 255;
      colors[idx * 3 + 1] = rgb.g / 255;
      colors[idx * 3 + 2] = rgb.b / 255;
    }
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return geo;
}

export function buildFullModel3DGroup(
  model: UnifiedModel,
  getFloats: (name: string) => Float32Array,
  cmap: ColormapName,
): THREE.Group {
  const group = new THREE.Group();
  group.name = model.fileName;

  const layerBuckets = new Map<number, TensorRecord[]>();
  for (const t of model.tensors) {
    const key = t.layerIndex ?? 0;
    const list = layerBuckets.get(key) ?? [];
    list.push(t);
    layerBuckets.set(key, list);
  }
  const sortedKeys = Array.from(layerBuckets.keys()).sort((a, b) => a - b);

  sortedKeys.forEach((layerKey, yIdx) => {
    const list = layerBuckets.get(layerKey) ?? [];
    list.forEach((t, xIdx) => {
      const vals = t.wmapTile ? t.wmapTile.signedMean : getFloats(t.name);
      const geo = buildTensorTerrainGeometry(
        vals,
        t.wmapTile ? [t.wmapTile.rows, t.wmapTile.cols] : t.logicalShape,
        cmap,
        24,
        0.55,
      );
      geo.scale(0.18, 0.6, 0.18);
      const mat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.45,
        metalness: 0.15,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = t.name;
      mesh.position.set((xIdx - (list.length - 1) / 2) * 2.3, yIdx * 1.4, 0);
      group.add(mesh);
    });
  });

  return group;
}

export async function buildFullModel3DGroupAsync(
  model: UnifiedModel,
  getFloatsSync: (name: string) => Float32Array,
  cmap: ColormapName,
  io?: { readFloatsRange(name: string, start: number, count: number): Promise<Float32Array>; hasByteSource(name: string): boolean },
): Promise<{ group: THREE.Group; hydratedCount: number; skippedUnhydratedCount: number }> {
  const group = new THREE.Group();
  group.name = model.fileName;

  const layerBuckets = new Map<number, TensorRecord[]>();
  for (const t of model.tensors) {
    const key = t.layerIndex ?? 0;
    const list = layerBuckets.get(key) ?? [];
    list.push(t);
    layerBuckets.set(key, list);
  }
  const sortedKeys = Array.from(layerBuckets.keys()).sort((a, b) => a - b);

  let hydratedCount = 0;
  let skippedUnhydratedCount = 0;

  for (let yIdx = 0; yIdx < sortedKeys.length; yIdx++) {
    const layerKey = sortedKeys[yIdx];
    const list = layerBuckets.get(layerKey) ?? [];
    for (let xIdx = 0; xIdx < list.length; xIdx++) {
      const t = list[xIdx];
      let vals: Float32Array;
      let shape = t.logicalShape;
      if (t.wmapTile) {
        vals = t.wmapTile.signedMean;
        shape = [t.wmapTile.rows, t.wmapTile.cols];
      } else {
        vals = getFloatsSync(t.name);
        if (vals.length === 0 && io && io.hasByteSource(t.name)) {
          const sampleCount = Math.min(t.elementCount, 65_536);
          vals = await io.readFloatsRange(t.name, 0, sampleCount);
          if (vals.length < t.elementCount) {
            const side = Math.max(1, Math.floor(Math.sqrt(vals.length)));
            shape = [Math.ceil(vals.length / side), side];
          }
        }
      }

      if (vals.length === 0) {
        skippedUnhydratedCount++;
        continue;
      }

      hydratedCount++;
      const geo = buildTensorTerrainGeometry(vals, shape, cmap, 24, 0.55);
      geo.scale(0.18, 0.6, 0.18);
      const mat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.45,
        metalness: 0.15,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = t.name;
      mesh.position.set((xIdx - (list.length - 1) / 2) * 2.3, yIdx * 1.4, 0);
      group.add(mesh);
    }
  }

  return { group, hydratedCount, skippedUnhydratedCount };
}

export async function exportSceneToGLB(object3D: THREE.Object3D): Promise<Uint8Array> {
  const exporter = new GLTFExporter();
  return new Promise<Uint8Array>((resolve, reject) => {
    exporter.parse(
      object3D,
      (result) => {
        if (result instanceof ArrayBuffer) {
          resolve(new Uint8Array(result));
        } else {
          const json = new TextEncoder().encode(JSON.stringify(result));
          resolve(json);
        }
      },
      (error) => reject(error),
      { binary: true },
    );
  });
}

export function exportGeometryToPLY(geo: THREE.BufferGeometry): Uint8Array {
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const col = geo.attributes.color as THREE.BufferAttribute | undefined;
  const index = geo.getIndex();
  const faceCount = index ? Math.floor(index.count / 3) : Math.floor(pos.count / 3);

  const lines: string[] = [
    'ply',
    'format ascii 1.0',
    'comment Generated by WeightLab 3D Weight Topography Exporter',
    `element vertex ${pos.count}`,
    'property float x',
    'property float y',
    'property float z',
    'property uchar red',
    'property uchar green',
    'property uchar blue',
    `element face ${faceCount}`,
    'property list uchar int vertex_indices',
    'end_header',
  ];

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i).toFixed(4);
    const y = pos.getY(i).toFixed(4);
    const z = pos.getZ(i).toFixed(4);
    const r = col ? Math.round(col.getX(i) * 255) : 148;
    const g = col ? Math.round(col.getY(i) * 255) : 163;
    const b = col ? Math.round(col.getZ(i) * 255) : 184;
    lines.push(`${x} ${y} ${z} ${r} ${g} ${b}`);
  }

  if (index) {
    for (let i = 0; i + 2 < index.count; i += 3) {
      lines.push(`3 ${index.getX(i)} ${index.getX(i + 1)} ${index.getX(i + 2)}`);
    }
  } else {
    for (let i = 0; i + 2 < pos.count; i += 3) {
      lines.push(`3 ${i} ${i + 1} ${i + 2}`);
    }
  }

  return new TextEncoder().encode(lines.join('\n') + '\n');
}

export function exportGroupToPLY(root: THREE.Object3D): Uint8Array {
  root.updateMatrixWorld(true);
  const vertexLines: string[] = [];
  const faceLines: string[] = [];
  let vertexOffset = 0;
  const v = new THREE.Vector3();

  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh) || !obj.geometry) return;
    const geo = obj.geometry as THREE.BufferGeometry;
    const pos = geo.attributes.position as THREE.BufferAttribute | undefined;
    if (!pos || pos.count === 0) return;
    const col = geo.attributes.color as THREE.BufferAttribute | undefined;
    const matWorld = obj.matrixWorld;

    for (let i = 0; i < pos.count; i++) {
      v.set(pos.getX(i), pos.getY(i), pos.getZ(i)).applyMatrix4(matWorld);
      const r = col ? Math.max(0, Math.min(255, Math.round(col.getX(i) * 255))) : 148;
      const g = col ? Math.max(0, Math.min(255, Math.round(col.getY(i) * 255))) : 163;
      const b = col ? Math.max(0, Math.min(255, Math.round(col.getZ(i) * 255))) : 184;
      vertexLines.push(`${v.x.toFixed(4)} ${v.y.toFixed(4)} ${v.z.toFixed(4)} ${r} ${g} ${b}`);
    }

    const index = geo.getIndex();
    if (index) {
      for (let i = 0; i + 2 < index.count; i += 3) {
        faceLines.push(
          `3 ${vertexOffset + index.getX(i)} ${vertexOffset + index.getX(i + 1)} ${vertexOffset + index.getX(i + 2)}`,
        );
      }
    } else {
      for (let i = 0; i + 2 < pos.count; i += 3) {
        faceLines.push(`3 ${vertexOffset + i} ${vertexOffset + i + 1} ${vertexOffset + i + 2}`);
      }
    }

    vertexOffset += pos.count;
  });

  const header = [
    'ply',
    'format ascii 1.0',
    'comment Generated by WeightLab Full-Model 3D PLY Exporter',
    `element vertex ${vertexLines.length}`,
    'property float x',
    'property float y',
    'property float z',
    'property uchar red',
    'property uchar green',
    'property uchar blue',
    `element face ${faceLines.length}`,
    'property list uchar int vertex_indices',
    'end_header',
  ];

  return new TextEncoder().encode([...header, ...vertexLines, ...faceLines].join('\n') + '\n');
}
