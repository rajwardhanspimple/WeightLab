import { createContext, useContext } from 'react';
import * as THREE from 'three';
import type { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { Vec3Tuple } from '../core/cameraTransition';

export interface StageAccessibilityConfig {
  label: string;
  summary: string;
  liveAnnouncement?: string;
  dataTestId?: string;
  controlsOffsetClassName?: string;
  canStepItems?: boolean;
  canActivateItem?: boolean;
  activateLabel?: string;
  itemNoun?: string;
  onResetView: () => void;
  onStepItem?: (delta: -1 | 1) => string | void;
  onActivateItem?: () => string | void;
}

export interface StagePointerHandlers {
  onPointerDown?: (e: PointerEvent) => void;
  onPointerUp?: (e: PointerEvent) => void;
  onPointerMove?: (e: PointerEvent) => void;
  onPointerLeave?: (e: PointerEvent) => void;
  onDoubleClick?: (e: MouseEvent) => void;
}

export interface StageCameraConfig {
  fov?: number;
  near?: number;
  far?: number;
  minDistance?: number;
  maxDistance?: number;
}

export interface WebGLStageController {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  canvasElement: HTMLCanvasElement;
  maxAnisotropy: number;
  isSoftwareWebGL: boolean;
  contextLost: boolean;
  requestRender: () => void;
  renderNow: () => void;
  afterDraw: (done: () => void) => void;
  transitionCamera: (
    pos: Vec3Tuple,
    target: Vec3Tuple,
    opts?: { durationMs?: number; immediate?: boolean },
  ) => void;
  cancelCameraTransition: () => void;
  setCameraConfig: (cfg: StageCameraConfig) => void;
  setSceneFog: (fog: THREE.Fog | THREE.FogExp2 | null) => void;
  setPointerHandlers: (handlers: StagePointerHandlers | null) => void;
  setResizeHandler: (handler: ((w: number, h: number, canvasHeight: number) => void) | null) => void;
  setAccessibilityConfig: (config: StageAccessibilityConfig | null) => void;
}

export function disposeObject3D(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const meshLike = obj as THREE.Mesh;
    if (meshLike.geometry && typeof meshLike.geometry.dispose === 'function') {
      meshLike.geometry.dispose();
    }
    const mat = meshLike.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) {
      for (const m of mat) {
        (m as THREE.SpriteMaterial).map?.dispose();
        m.dispose();
      }
    } else if (mat) {
      (mat as THREE.SpriteMaterial).map?.dispose();
      mat.dispose();
    }
  });
}

export function clearObject3D(parent: THREE.Object3D): void {
  while (parent.children.length > 0) {
    const child = parent.children.pop()!;
    disposeObject3D(child);
  }
}

export function removeAndDispose(parent: THREE.Object3D, child: THREE.Object3D | null): null {
  if (child) {
    parent.remove(child);
    disposeObject3D(child);
  }
  return null;
}

export function createGlyphAtlasTexture(
  chars: string,
  maxAnisotropy: number,
  shadowBlur = 5,
): THREE.CanvasTexture {
  const cellW = 102;
  const cellH = 128;
  const canvas = document.createElement('canvas');
  canvas.width = cellW * chars.length;
  canvas.height = cellH;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = '700 90px ui-monospace, "JetBrains Mono", "Fira Code", Consolas, monospace';
    ctx.fillStyle = '#FFFFFF';
    ctx.shadowColor = 'rgba(255, 255, 255, 0.48)';
    ctx.shadowBlur = shadowBlur;
    for (let i = 0; i < chars.length; i++) {
      if (chars[i] === ' ') continue;
      ctx.fillText(chars[i], i * cellW + cellW * 0.5, cellH * 0.52);
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = Math.min(8, Math.max(1, maxAnisotropy));
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

export function createStageLabelSprite(opts: {
  title: string;
  subtitle: string;
  isHighlight: boolean;
  maxAnisotropy: number;
  width?: number;
  height?: number;
  centered?: boolean;
  titleColor?: string;
  subtitleColor?: string;
  highlightSubColor?: string;
  titleSize?: number;
  subtitleSize?: number;
  scale?: [number, number];
}): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = opts.width ?? 768;
  canvas.height = opts.height ?? 112;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.textAlign = opts.centered ? 'center' : 'left';
    ctx.textBaseline = 'middle';
    const x = opts.centered ? canvas.width * 0.5 : 12;
    const tSize = opts.titleSize ?? (opts.title.length > 34 ? 26 : 32);
    ctx.font = `700 ${tSize}px ui-monospace, "JetBrains Mono", Consolas, monospace`;
    ctx.fillStyle = opts.isHighlight ? '#22D3EE' : (opts.titleColor ?? '#94A3B8');
    ctx.fillText(opts.title, x, canvas.height * 0.32, canvas.width - 24);
    ctx.font = `500 ${opts.subtitleSize ?? 22}px ui-monospace, "JetBrains Mono", Consolas, monospace`;
    ctx.fillStyle = opts.isHighlight
      ? (opts.highlightSubColor ?? '#CBD5E1')
      : (opts.subtitleColor ?? '#94A3B8');
    ctx.fillText(opts.subtitle, x, canvas.height * 0.68, canvas.width - 24);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = Math.min(8, Math.max(1, opts.maxAnisotropy));
  tex.needsUpdate = true;
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }),
  );
  const [sx, sy] = opts.scale ?? [5.8, 0.85];
  sprite.scale.set(sx, sy, 1);
  return sprite;
}

export const GLYPH_BILLBOARD_VERT = /* glsl */ `
attribute vec3 aPos;
attribute vec2 aScaleChar;
attribute vec3 aColor;
varying vec2 vUv;
varying vec3 vColor;
varying float vDepth;
uniform float uGlyphCount;
void main(){
  vUv=vec2((uv.x+aScaleChar.y)/uGlyphCount,uv.y);
  vColor=aColor;
  vec4 mvCenter=modelViewMatrix*vec4(aPos,1.0);
  float s=aScaleChar.x;
  mvCenter.xy+=position.xy*vec2(s,s*1.24);
  vDepth=-mvCenter.z;
  gl_Position=projectionMatrix*mvCenter;
}
`;

export const GLYPH_BILLBOARD_FRAG = /* glsl */ `
uniform sampler2D uAtlas;
uniform float uFogStart;
uniform float uFogRange;
uniform float uFogMax;
varying vec2 vUv;
varying vec3 vColor;
varying float vDepth;
void main(){
  vec4 tex=texture2D(uAtlas,vUv);
  if(tex.a<0.24)discard;
  float fogFactor=clamp((vDepth-uFogStart)/uFogRange,0.0,uFogMax);
  vec3 col=mix(vColor*tex.rgb,vec3(0.027,0.035,0.055),fogFactor);
  gl_FragColor=vec4(col,tex.a);
}
`;

export function setRaycasterFromPointer(
  raycaster: THREE.Raycaster,
  pointer: THREE.Vector2,
  canvas: HTMLCanvasElement,
  camera: THREE.Camera,
  clientX: number,
  clientY: number,
): boolean {
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return false;
  pointer.set(
    ((clientX - rect.left) / rect.width) * 2 - 1,
    -((clientY - rect.top) / rect.height) * 2 + 1,
  );
  raycaster.setFromCamera(pointer, camera);
  return true;
}

export function createInstancedGlyphMesh(opts: {
  glyphCount: number;
  positions: Float32Array;
  scaleChar: Float32Array;
  colorsU8: Uint8Array;
  atlasTex: THREE.Texture;
  atlasCount: number;
  fogStart: number;
  fogRange: number;
  fogMax: number;
}): THREE.Mesh {
  const basePlane = new THREE.PlaneGeometry(1, 1);
  const instGeo = new THREE.InstancedBufferGeometry();
  instGeo.index = basePlane.index;
  instGeo.setAttribute('position', basePlane.attributes.position);
  instGeo.setAttribute('uv', basePlane.attributes.uv);
  instGeo.instanceCount = opts.glyphCount;
  instGeo.setAttribute('aPos', new THREE.InstancedBufferAttribute(opts.positions, 3));
  instGeo.setAttribute('aScaleChar', new THREE.InstancedBufferAttribute(opts.scaleChar, 2));
  instGeo.setAttribute('aColor', new THREE.InstancedBufferAttribute(opts.colorsU8, 3, true));
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uAtlas: { value: opts.atlasTex },
      uGlyphCount: { value: opts.atlasCount },
      uFogStart: { value: opts.fogStart },
      uFogRange: { value: opts.fogRange },
      uFogMax: { value: opts.fogMax },
    },
    vertexShader: GLYPH_BILLBOARD_VERT,
    fragmentShader: GLYPH_BILLBOARD_FRAG,
    transparent: false,
    depthWrite: true,
    depthTest: true,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(instGeo, mat);
  mesh.frustumCulled = false;
  return mesh;
}

export const WebGLStageContext = createContext<WebGLStageController | null>(null);

export function useWebGLStage(): WebGLStageController | null {
  return useContext(WebGLStageContext);
}
