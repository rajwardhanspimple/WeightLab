import * as THREE from 'three';

export interface LabelAtlasItem {
  title: string;
  subtitle: string;
  position: [number, number, number];
  worldWidth: number;
  worldHeight: number;
  isHighlight: boolean;
  centered?: boolean;
}

export interface LabelAtlasTheme {
  titleColor: string;
  subtitleColor: string;
  highlightTitleColor: string;
  highlightSubtitleColor: string;
}

export const LABEL_ATLAS_WIDTH = 1024;
export const LABEL_ATLAS_HEIGHT = 1024;
/** 1024 * 1024 * 4 = 4,194,304 bytes raw RGBA (~5.59 MB with mipmaps), strictly under 8 MB. */
export const LABEL_ATLAS_MAX_GPU_BYTES = Math.ceil(LABEL_ATLAS_WIDTH * LABEL_ATLAS_HEIGHT * 4 * 1.34);

interface GridSpec {
  cols: number;
  rows: number;
  cellW: number;
  cellH: number;
  capacity: number;
}

function chooseGridSpec(count: number): GridSpec {
  if (count <= 32) {
    return { cols: 2, rows: 16, cellW: 512, cellH: 64, capacity: 32 };
  }
  if (count <= 66) {
    return { cols: 3, rows: 22, cellW: 341, cellH: 46, capacity: 66 };
  }
  return { cols: 4, rows: 25, cellW: 256, cellH: 40, capacity: 100 };
}

const LABEL_ATLAS_VERT = /* glsl */ `
  attribute vec3 aWorldPos;
  attribute vec2 aSize;
  attribute vec4 aUvRect;

  varying vec2 vUv;

  void main() {
    vUv = aUvRect.xy + uv * aUvRect.zw;
    vec4 mvCenter = modelViewMatrix * vec4(aWorldPos, 1.0);
    mvCenter.xy += position.xy * aSize;
    gl_Position = projectionMatrix * mvCenter;
  }
`;

const LABEL_ATLAS_FRAG = /* glsl */ `
  uniform sampler2D uAtlas;
  varying vec2 vUv;

  void main() {
    vec4 tex = texture2D(uAtlas, vUv);
    if (tex.a < 0.02) discard;
    gl_FragColor = tex;
  }
`;

/**
 * Shared dynamic WebGL texture atlas + single instanced billboard mesh for all 3D margin
 * and section labels. Allocates exactly ONE 1024x1024 CanvasTexture (< 6 MB with mipmaps)
 * and renders all labels in ONE WebGL draw call, supporting in-place highlight and contrast
 * theme updates with zero per-label texture allocations.
 */
export class SharedLabelAtlas {
  readonly mesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  readonly texture: THREE.CanvasTexture;

  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly geometry: THREE.InstancedBufferGeometry;
  private readonly material: THREE.ShaderMaterial;
  private readonly basePlane: THREE.PlaneGeometry;

  private items: LabelAtlasItem[] = [];
  private grid: GridSpec = chooseGridSpec(0);
  private theme: LabelAtlasTheme = {
    titleColor: '#94A3B8',
    subtitleColor: '#94A3B8',
    highlightTitleColor: '#22D3EE',
    highlightSubtitleColor: '#CBD5E1',
  };

  private posAttr: THREE.InstancedBufferAttribute | null = null;
  private sizeAttr: THREE.InstancedBufferAttribute | null = null;
  private uvAttr: THREE.InstancedBufferAttribute | null = null;
  private allocatedCapacity = 0;

  constructor(maxAnisotropy: number) {
    this.canvas = document.createElement('canvas');
    this.canvas.width = LABEL_ATLAS_WIDTH;
    this.canvas.height = LABEL_ATLAS_HEIGHT;
    this.ctx = this.canvas.getContext('2d');

    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.minFilter = THREE.LinearMipmapLinearFilter;
    this.texture.magFilter = THREE.LinearFilter;
    this.texture.generateMipmaps = true;
    this.texture.anisotropy = Math.min(8, Math.max(1, maxAnisotropy));

    this.basePlane = new THREE.PlaneGeometry(1, 1);
    this.geometry = new THREE.InstancedBufferGeometry();
    this.geometry.index = this.basePlane.index;
    this.geometry.setAttribute('position', this.basePlane.attributes.position);
    this.geometry.setAttribute('uv', this.basePlane.attributes.uv);
    this.geometry.instanceCount = 0;

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uAtlas: { value: this.texture },
      },
      vertexShader: LABEL_ATLAS_VERT,
      fragmentShader: LABEL_ATLAS_FRAG,
      transparent: true,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.visible = false;
    this.mesh.frustumCulled = true;
    this.mesh.renderOrder = 2;
  }

  private ensureBuffers(count: number): void {
    if (count <= this.allocatedCapacity && this.posAttr && this.sizeAttr && this.uvAttr) {
      return;
    }
    const nextCap = Math.max(16, count);
    this.allocatedCapacity = nextCap;
    this.posAttr = new THREE.InstancedBufferAttribute(new Float32Array(nextCap * 3), 3);
    this.sizeAttr = new THREE.InstancedBufferAttribute(new Float32Array(nextCap * 2), 2);
    this.uvAttr = new THREE.InstancedBufferAttribute(new Float32Array(nextCap * 4), 4);
    this.geometry.setAttribute('aWorldPos', this.posAttr);
    this.geometry.setAttribute('aSize', this.sizeAttr);
    this.geometry.setAttribute('aUvRect', this.uvAttr);
  }

  private drawSlot(slotIndex: number, item: LabelAtlasItem): void {
    const ctx = this.ctx;
    if (!ctx) return;

    const { cols, cellW, cellH } = this.grid;
    const col = slotIndex % cols;
    const row = Math.floor(slotIndex / cols);
    const x0 = col * cellW;
    const y0 = row * cellH;

    ctx.clearRect(x0, y0, cellW, cellH);

    const padX = Math.max(6, Math.round(cellW * 0.024));
    const maxTextW = Math.max(32, cellW - padX * 2);
    const centered = Boolean(item.centered);
    const textX = centered ? x0 + cellW * 0.5 : x0 + padX;

    ctx.save();
    ctx.beginPath();
    ctx.rect(x0 + 1, y0 + 1, cellW - 2, cellH - 2);
    ctx.clip();

    ctx.textAlign = centered ? 'center' : 'left';
    ctx.textBaseline = 'middle';

    const titleScale = item.title.length > 34 ? 0.27 : 0.33;
    const titlePx = Math.max(12, Math.round(cellH * titleScale));
    const subPx = Math.max(10, Math.round(cellH * 0.23));

    ctx.font = `700 ${titlePx}px ui-monospace, "JetBrains Mono", Consolas, monospace`;
    ctx.fillStyle = item.isHighlight ? this.theme.highlightTitleColor : this.theme.titleColor;
    ctx.fillText(item.title, textX, y0 + cellH * 0.34, maxTextW);

    if (item.subtitle) {
      ctx.font = `500 ${subPx}px ui-monospace, "JetBrains Mono", Consolas, monospace`;
      ctx.fillStyle = item.isHighlight ? this.theme.highlightSubtitleColor : this.theme.subtitleColor;
      ctx.fillText(item.subtitle, textX, y0 + cellH * 0.72, maxTextW);
    }

    ctx.restore();
  }

  setLabels(items: LabelAtlasItem[], theme: LabelAtlasTheme): void {
    this.theme = theme;
    this.grid = chooseGridSpec(items.length);
    const count = Math.min(items.length, this.grid.capacity);
    this.items = items.slice(0, count).map((it) => ({ ...it }));

    if (count === 0) {
      this.geometry.instanceCount = 0;
      this.mesh.visible = false;
      return;
    }

    this.ensureBuffers(count);

    if (this.ctx) {
      this.ctx.clearRect(0, 0, LABEL_ATLAS_WIDTH, LABEL_ATLAS_HEIGHT);
    }

    const posArr = this.posAttr!.array as Float32Array;
    const sizeArr = this.sizeAttr!.array as Float32Array;
    const uvArr = this.uvAttr!.array as Float32Array;

    const { cols, cellW, cellH } = this.grid;
    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;

    for (let i = 0; i < count; i++) {
      const item = this.items[i];
      this.drawSlot(i, item);

      const p3 = i * 3;
      const px = item.position[0];
      const py = item.position[1];
      const pz = item.position[2];
      posArr[p3] = px;
      posArr[p3 + 1] = py;
      posArr[p3 + 2] = pz;

      const s2 = i * 2;
      sizeArr[s2] = item.worldWidth;
      sizeArr[s2 + 1] = item.worldHeight;

      const hw = item.worldWidth * 0.55;
      const hh = item.worldHeight * 0.55;
      if (px - hw < minX) minX = px - hw;
      if (px + hw > maxX) maxX = px + hw;
      if (py - hh < minY) minY = py - hh;
      if (py + hh > maxY) maxY = py + hh;
      if (pz - hw < minZ) minZ = pz - hw;
      if (pz + hw > maxZ) maxZ = pz + hw;

      const col = i % cols;
      const row = Math.floor(i / cols);
      const x0 = col * cellW + 1;
      const y0 = row * cellH + 1;
      const cw = cellW - 2;
      const ch = cellH - 2;

      const u4 = i * 4;
      uvArr[u4] = x0 / LABEL_ATLAS_WIDTH;
      uvArr[u4 + 1] = 1 - (y0 + ch) / LABEL_ATLAS_HEIGHT;
      uvArr[u4 + 2] = cw / LABEL_ATLAS_WIDTH;
      uvArr[u4 + 3] = ch / LABEL_ATLAS_HEIGHT;
    }

    this.posAttr!.needsUpdate = true;
    this.sizeAttr!.needsUpdate = true;
    this.uvAttr!.needsUpdate = true;
    this.texture.needsUpdate = true;

    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const rad = Math.max(1, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5);
    this.geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(cx, cy, cz), rad);
    this.geometry.instanceCount = count;
    this.mesh.visible = true;
  }

  /**
   * Updates highlight state for one or more slots in-place without allocating any new textures.
   * Returns true if any slot was redrawn.
   */
  updateHighlights(predicate: (index: number) => boolean, theme?: LabelAtlasTheme): boolean {
    if (theme) {
      this.theme = theme;
    }
    let dirty = false;
    for (let i = 0; i < this.items.length; i++) {
      const next = predicate(i);
      if (this.items[i].isHighlight !== next) {
        this.items[i].isHighlight = next;
        this.drawSlot(i, this.items[i]);
        dirty = true;
      }
    }
    if (dirty) {
      this.texture.needsUpdate = true;
    }
    return dirty;
  }

  /**
   * Redraws all active slots for a contrast/theme change in-place without allocating any new textures.
   */
  updateTheme(theme: LabelAtlasTheme): void {
    this.theme = theme;
    if (this.items.length === 0) return;
    for (let i = 0; i < this.items.length; i++) {
      this.drawSlot(i, this.items[i]);
    }
    this.texture.needsUpdate = true;
  }

  getActiveCount(): number {
    return this.items.length;
  }

  dispose(): void {
    this.geometry.dispose();
    this.basePlane.dispose();
    this.material.dispose();
    this.texture.dispose();
    this.items = [];
  }
}

export interface BatchedPlateSpec {
  y: number;
  width: number;
  depth: number;
  fillHex: number;
  rimHex: number;
  rimScale: number;
  includePlate?: boolean;
  dividerZs?: number[];
}

export function writeRimColorSlice(
  colors: Float32Array,
  index: number,
  vertsPerPlate: number,
  hex: number,
  scale: number,
  tmp: THREE.Color,
): void {
  tmp.setHex(hex);
  const r = tmp.r * scale;
  const g = tmp.g * scale;
  const b = tmp.b * scale;
  let off = index * vertsPerPlate * 3;
  for (let v = 0; v < vertsPerPlate; v++) {
    colors[off++] = r;
    colors[off++] = g;
    colors[off++] = b;
  }
}

export function createBatchedPlatesAndRims(params: {
  specs: BatchedPlateSpec[];
  plateOpacity: number;
  rimOpacity: number;
  plateYOffset?: number;
  rimYOffset?: number;
  includeDividerZ?: number;
  maxDividers?: number;
  plateMaterial?: THREE.Material;
  polygonOffset?: boolean;
  renderOrder?: number;
}): {
  plateMesh: THREE.InstancedMesh | null;
  rimLines: THREE.LineSegments;
  rimColors: Float32Array;
  vertsPerPlate: number;
} {
  const {
    specs,
    plateOpacity,
    rimOpacity,
    plateYOffset = 0,
    rimYOffset = 0,
    includeDividerZ,
    maxDividers,
    plateMaterial,
    polygonOffset = false,
    renderOrder = 0,
  } = params;
  const dividerSlots = maxDividers ?? (includeDividerZ !== undefined ? 1 : 0);
  const vertsPerPlate = 8 + dividerSlots * 2;
  const rimPositions = new Float32Array(specs.length * vertsPerPlate * 3);
  const rimColors = new Float32Array(specs.length * vertsPerPlate * 3);
  const tmpColor = new THREE.Color();
  const visiblePlates: BatchedPlateSpec[] = [];

  for (let i = 0; i < specs.length; i++) {
    const s = specs[i];
    const hw = s.width * 0.5;
    const hd = s.depth * 0.5;
    const ry = s.y + rimYOffset;
    let pOff = i * vertsPerPlate * 3;
    rimPositions[pOff++] = -hw; rimPositions[pOff++] = ry; rimPositions[pOff++] = -hd;
    rimPositions[pOff++] = hw;  rimPositions[pOff++] = ry; rimPositions[pOff++] = -hd;
    rimPositions[pOff++] = hw;  rimPositions[pOff++] = ry; rimPositions[pOff++] = -hd;
    rimPositions[pOff++] = hw;  rimPositions[pOff++] = ry; rimPositions[pOff++] = hd;
    rimPositions[pOff++] = hw;  rimPositions[pOff++] = ry; rimPositions[pOff++] = hd;
    rimPositions[pOff++] = -hw; rimPositions[pOff++] = ry; rimPositions[pOff++] = hd;
    rimPositions[pOff++] = -hw; rimPositions[pOff++] = ry; rimPositions[pOff++] = hd;
    rimPositions[pOff++] = -hw; rimPositions[pOff++] = ry; rimPositions[pOff++] = -hd;
    const divs = s.dividerZs ?? (includeDividerZ !== undefined ? [includeDividerZ] : []);
    for (let dIdx = 0; dIdx < dividerSlots; dIdx++) {
      if (dIdx < divs.length) {
        const dz = divs[dIdx];
        rimPositions[pOff++] = -hw; rimPositions[pOff++] = ry; rimPositions[pOff++] = dz;
        rimPositions[pOff++] = hw;  rimPositions[pOff++] = ry; rimPositions[pOff++] = dz;
      } else {
        rimPositions[pOff++] = 0; rimPositions[pOff++] = ry; rimPositions[pOff++] = 0;
        rimPositions[pOff++] = 0; rimPositions[pOff++] = ry; rimPositions[pOff++] = 0;
      }
    }
    writeRimColorSlice(rimColors, i, vertsPerPlate, s.rimHex, s.rimScale, tmpColor);
    if (s.includePlate !== false) visiblePlates.push(s);
  }

  const rimGeo = new THREE.BufferGeometry();
  rimGeo.setAttribute('position', new THREE.BufferAttribute(rimPositions, 3));
  rimGeo.setAttribute('color', new THREE.BufferAttribute(rimColors, 3));
  rimGeo.computeBoundingSphere();
  const rimLines = new THREE.LineSegments(
    rimGeo,
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: rimOpacity, depthWrite: false }),
  );
  rimLines.frustumCulled = true;

  let plateMesh: THREE.InstancedMesh | null = null;
  if (visiblePlates.length > 0) {
    const plateGeo = new THREE.PlaneGeometry(1, 1);
    plateGeo.rotateX(-Math.PI / 2);
    const plateMat =
      plateMaterial ??
      new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: plateOpacity,
        depthWrite: false,
        side: THREE.DoubleSide,
        ...(polygonOffset ? { polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2 } : {}),
      });
    plateMesh = new THREE.InstancedMesh(plateGeo, plateMat, visiblePlates.length);
    plateMesh.renderOrder = renderOrder;
    const dummy = new THREE.Object3D();
    for (let i = 0; i < visiblePlates.length; i++) {
      const s = visiblePlates[i];
      dummy.position.set(0, s.y + plateYOffset, 0);
      dummy.scale.set(s.width, 1, s.depth);
      dummy.updateMatrix();
      plateMesh.setMatrixAt(i, dummy.matrix);
      tmpColor.setHex(s.fillHex);
      plateMesh.setColorAt(i, tmpColor);
    }
    plateMesh.instanceMatrix.needsUpdate = true;
    if (plateMesh.instanceColor) plateMesh.instanceColor.needsUpdate = true;
    plateMesh.computeBoundingSphere();
    plateMesh.frustumCulled = true;
  }

  return { plateMesh, rimLines, rimColors, vertsPerPlate };
}
