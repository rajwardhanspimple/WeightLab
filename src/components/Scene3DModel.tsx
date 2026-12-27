import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Binary, ChevronLeft, ChevronRight, Code2, Compass, Crosshair, Layers, RotateCcw } from 'lucide-react';
import {
  Binary3DGlyphSliceBackup,
  BinaryColorMode,
  BinaryGlyphMode,
  BinaryLayoutMode,
  BinaryLodScope,
  buildBinary3DSceneData,
  buildTensorMacroKeyMap,
  ExplodedPlateFrame,
  GLYPH_ATLAS_CHARS,
  GLYPH_ATLAS_COUNT,
  LayerLabelAnchor,
  patchBinary3DGlyphSelection,
  restoreBinary3DGlyphSelection,
  TensorVolumeBox,
} from '../core/binary3DLayout';
import { ColormapName, formatBytes, formatParams } from '../core/colormaps';
import { getCssColorToken } from '../core/contrastMode';
import { MODEL_3D_SHAPES, Model3DShape } from '../core/shape3D';
import { UnifiedModel } from '../core/types';
import { useContrastRevision } from '../state/useContrastMode';
import { Accessible3DViewport } from './Accessible3DViewport';
import { ResponsiveToolbar, ResponsiveToolbarItem } from './ResponsiveToolbar';
import { ActionButton, ChipButton, IconButton } from './ui';
import { useAccessibleOrbitControls } from './useAccessibleOrbitControls';

interface Scene3DModelProps {
  model: UnifiedModel;
  selectedTensorName: string;
  modifiedTensorNames: Set<string>;
  colormap: ColormapName;
  selectedCell: { row: number; col: number };
  blastRadiusCoords: [number, number][];
  editRevision: number;
  getResolvedRawBytes: (name: string) => Uint8Array;
  getResolvedFloats: (name: string) => Float32Array;
  getResolvedDtype?: (name:string)=>string;
  onSelectTensor: (name: string) => void;
  onOpenTensor3DEditor: (name: string) => void;
  onDrillToHeightmap: (name: string) => void;
}

function detectSoftwareWebGL(renderer: THREE.WebGLRenderer): boolean {
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (!ext) return false;
    const vendor = String(gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? '').toLowerCase();
    const rendererStr = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? '').toLowerCase();
    return /swiftshader|llvmpipe|software|microsoft basic|mesa offscreen/.test(`${vendor} ${rendererStr}`);
  } catch {
    return false;
  }
}

/**
 * Generates a high-DPI procedural monospace glyph atlas containing
 * GLYPH_ATLAS_CHARS ('0123456789ABCDEF.-+ ') on a transparent background.
 */
function createGlyphAtlasTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const cellW = 102;
  const cellH = 128;
  const canvas = document.createElement('canvas');
  canvas.width = cellW * GLYPH_ATLAS_COUNT;
  canvas.height = cellH;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = '700 90px ui-monospace, "JetBrains Mono", "Fira Code", Consolas, monospace';
    ctx.fillStyle = '#FFFFFF';
    ctx.shadowColor = 'rgba(255, 255, 255, 0.5)';
    ctx.shadowBlur = 5;
    for (let i = 0; i < GLYPH_ATLAS_COUNT; i++) {
      const ch = GLYPH_ATLAS_CHARS[i];
      if (ch === ' ') continue;
      ctx.fillText(ch, i * cellW + cellW * 0.5, cellH * 0.52);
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

/**
 * Generates a crisp transparent text-only Sprite (no solid card box) for layer/offset anchors.
 */
function createTextLabelSprite(
  title: string,
  subtitle: string,
  isHighlight: boolean,
  maxAnisotropy: number,
  centered = false,
  mutedColor = '#94A3B8',
  onTintColor = '#CBD5E1',
): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 768;
  canvas.height = 112;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.textAlign = centered ? 'center' : 'left';
    ctx.textBaseline = 'middle';
    const x = centered ? canvas.width * 0.5 : 14;
    const titleSize = title.length > 34 ? 26 : 32;
    ctx.font = `700 ${titleSize}px ui-monospace, "JetBrains Mono", Consolas, monospace`;
    ctx.fillStyle = isHighlight ? '#22D3EE' : mutedColor;
    ctx.fillText(title, x, 36, canvas.width - 28);

    ctx.font = '500 22px ui-monospace, "JetBrains Mono", Consolas, monospace';
    ctx.fillStyle = isHighlight ? onTintColor : mutedColor;
    ctx.fillText(subtitle, x, 76, canvas.width - 28);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = Math.min(8, Math.max(1, maxAnisotropy));
  tex.needsUpdate = true;

  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(5.8, 0.85, 1);
  return sprite;
}

function getCameraForMode(
  layoutMode: BinaryLayoutMode,
  preset: 'iso' | 'top' | 'side',
  spread = 1.0,
  bounds?: { minY: number; maxY: number; radius: number; layerCount: number },
  modelShape: Model3DShape = 'stack',
): { pos: [number, number, number]; target: [number, number, number] } {
  const s = Math.max(0.85, Math.min(1.65, spread));
  const spanY = bounds ? Math.max(12, bounds.maxY - bounds.minY) : 14;
  const centerY = bounds ? (bounds.minY + bounds.maxY) * 0.5 : 0;

  // Curved / radial 3D model shapes frame symmetrically around the origin with crisp margin
  if (modelShape !== 'stack' && layoutMode !== 'tensor-cube') {
    const rad = Math.max(10.5, bounds?.radius ?? 14);
    if (modelShape === 'sphere' || modelShape === 'torus') {
      const dist = rad * 2.58 * s;
      if (preset === 'top') return { pos: [0.01, centerY + dist * 1.15, 0.01], target: [0, centerY, 0] };
      if (preset === 'side') return { pos: [0, centerY + rad * 0.2, dist * 1.1], target: [0, centerY, 0] };
      return {
        pos: [dist * 0.68, centerY + dist * 0.44, dist * 0.84],
        target: [0, centerY, 0],
      };
    }
    // helix, cylinder, pyramid
    const dist = Math.max(rad * 2.2, spanY * 1.22) * s;
    if (preset === 'top') return { pos: [0.01, centerY + dist * 1.38, 0.01], target: [0, centerY, 0] };
    if (preset === 'side') return { pos: [0, centerY + 1.0, dist * 1.12], target: [0, centerY, 0] };
    return {
      pos: [dist * 0.72, centerY + dist * 0.34, dist * 0.94],
      target: [0, centerY, 0],
    };
  }

  // Scale camera gracefully for tall 24-93 layer models while keeping MicroLlama-4L (spanY <= 22) exact
  const tallScale =
    layoutMode === 'tensor-cube'
      ? 1.0
      : layoutMode === 'exploded'
        ? Math.max(1.0, spanY / 16.5)
        : Math.max(1.0, spanY / 13.0);

  if (layoutMode === 'tensor-cube') {
    if (preset === 'top') return { pos: [0.01, 18.5 * s, 0.01], target: [0, 0, 0] };
    if (preset === 'side') return { pos: [0, 0.6, 16.5 * s], target: [0, 0, 0] };
    return { pos: [9.4 * s, 5.6 * s, 15.6 * s], target: [0, 0.2, 0] };
  }
  if (layoutMode === 'exploded') {
    if (preset === 'top') return { pos: [0.01, 33 * s * tallScale, 0.01], target: [-0.6, centerY, 0] };
    if (preset === 'side') return { pos: [-0.6, centerY + 1.5, 30 * s * tallScale], target: [-0.6, centerY, 0] };
    return { pos: [15.8 * s * tallScale, centerY + 12.2 * s * tallScale, 21.8 * s * tallScale], target: [-0.7, centerY, 0] };
  }
  if (layoutMode === 'bytestream') {
    if (preset === 'top') return { pos: [0.01, 29 * s * tallScale, 0.01], target: [-1.2 * s, centerY, 0] };
    if (preset === 'side') return { pos: [-1.2 * s, centerY + 0.4, 28 * s * tallScale], target: [-1.2 * s, centerY, 0] };
    return { pos: [5.2 * s * tallScale, centerY + 4.8 * s * tallScale, 27.5 * s * tallScale], target: [-1.2 * s, centerY, 0] };
  }
  // architecture stack (exact 3D text weights, or scaled 24-80L streaming stack)
  if (preset === 'top') return { pos: [0.01, 29 * s * tallScale, 0.01], target: [-0.8 * s, centerY, 0] };
  if (preset === 'side') return { pos: [-0.8 * s, centerY + 1.0, 26.5 * s * tallScale], target: [-0.8 * s, centerY + 0.2, 0] };
  return { pos: [15.8 * s * tallScale, centerY + 8.6 * s * tallScale, 21.6 * s * tallScale], target: [-0.8 * s, centerY + 0.2, 0] };
}

// Zero-matrix-overhead GPU instanced billboard vertex shader:
// renders 275,000+ individual 3D text weights in ONE single WebGL draw call!
const GLYPH_VERTEX_SHADER = /* glsl */ `
  attribute vec3 aPos;
  attribute vec2 aScaleChar;
  attribute vec3 aColor;

  varying vec2 vUv;
  varying vec3 vColor;
  varying float vDepth;

  uniform float uGlyphCount;

  void main() {
    vUv = vec2((uv.x + aScaleChar.y) / uGlyphCount, uv.y);
    vColor = aColor;

    vec4 mvCenter = modelViewMatrix * vec4(aPos, 1.0);
    float s = aScaleChar.x;
    mvCenter.xy += position.xy * vec2(s, s * 1.24);
    vDepth = -mvCenter.z;
    gl_Position = projectionMatrix * mvCenter;
  }
`;

const GLYPH_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uAtlas;
  uniform float uFogStart;
  uniform float uFogRange;
  varying vec2 vUv;
  varying vec3 vColor;
  varying float vDepth;

  void main() {
    vec4 tex = texture2D(uAtlas, vUv);
    if (tex.a < 0.24) discard;

    // Gentle spatial depth cue toward obsidian #07090E so layered 3D volumes separate cleanly
    float fogFactor = clamp((vDepth - uFogStart) / uFogRange, 0.0, 0.34);
    vec3 bg = vec3(0.027, 0.035, 0.055);
    vec3 col = mix(vColor * tex.rgb, bg, fogFactor);
    gl_FragColor = vec4(col, tex.a);
  }
`;

// High-speed 1-vertex-per-glyph point-sprite shader for 350K-1M+ glyph models (Inkling-2-Mini 2B)
const GLYPH_POINTS_VERTEX_SHADER = /* glsl */ `
  attribute vec2 aScaleChar;
  attribute vec3 aColor;

  varying float vCharIdx;
  varying vec3 vColor;
  varying float vDepth;
  varying float vPointSize;

  uniform float uPointScale;

  void main() {
    vCharIdx = aScaleChar.y;
    vColor = aColor;

    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vDepth = -mvPos.z;
    float px = clamp(aScaleChar.x * 1.18 * uPointScale / max(1.0, vDepth), 1.5, 42.0);
    vPointSize = px;
    gl_PointSize = px;
    gl_Position = projectionMatrix * mvPos;
  }
`;

const GLYPH_POINTS_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uAtlas;
  uniform float uGlyphCount;
  uniform float uFogStart;
  uniform float uFogRange;

  varying float vCharIdx;
  varying vec3 vColor;
  varying float vDepth;
  varying float vPointSize;

  void main() {
    float fogFactor = clamp((vDepth - uFogStart) / uFogRange, 0.0, 0.34);
    vec3 bg = vec3(0.027, 0.035, 0.055);

    // At far macro overview (< 3.6 px per glyph), skip texture fetch for 8x faster software/GPU fill
    if (vPointSize < 3.6) {
      vec3 col = mix(vColor, bg, fogFactor);
      gl_FragColor = vec4(col, 1.0);
      return;
    }

    vec2 uv = vec2((gl_PointCoord.x + vCharIdx) / uGlyphCount, 1.0 - gl_PointCoord.y);
    vec4 tex = texture2D(uAtlas, uv);
    if (tex.a < 0.24) discard;
    vec3 col = mix(vColor * tex.rgb, bg, fogFactor);
    gl_FragColor = vec4(col, tex.a);
  }
`;

const EMPTY_BLAST_COORDS: [number, number][] = [];

export const Scene3DModel: React.FC<Scene3DModelProps> = ({
  model,
  selectedTensorName,
  modifiedTensorNames,
  colormap,
  selectedCell,
  blastRadiusCoords,
  editRevision,
  getResolvedRawBytes,
  getResolvedFloats,
  getResolvedDtype,
  onSelectTensor,
  onOpenTensor3DEditor,
  onDrillToHeightmap,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [glyphMode, setGlyphMode] = useState<BinaryGlyphMode>('bits');
  const [layoutMode, setLayoutMode] = useState<BinaryLayoutMode>('architecture');
  const [modelShape, setModelShape] = useState<Model3DShape>('stack');
  const [lodScope, setLodScope] = useState<BinaryLodScope>('all');
  const [exactPage, setExactPage] = useState<number>(0);
  const [colorMode, setColorMode] = useState<BinaryColorMode>('role');
  const [spread, setSpread] = useState<number>(1.0);
  const [hovered, setHovered] = useState<TensorVolumeBox | null>(null);
  const [dockExpanded, setDockExpanded] = useState(true);
  const [contextLost, setContextLost] = useState(false);
  const [canvasElement, setCanvasElement] = useState<HTMLCanvasElement | null>(null);

  const onSelectRef = useRef(onSelectTensor);
  const onEdit3DRef = useRef(onOpenTensor3DEditor);
  const onDrillRef = useRef(onDrillToHeightmap);
  onSelectRef.current = onSelectTensor;
  onEdit3DRef.current = onOpenTensor3DEditor;
  onDrillRef.current = onDrillToHeightmap;

  const macroKeyMap = useMemo(() => buildTensorMacroKeyMap(model), [model]);
  const activeMacroKey = lodScope === 'exact-layer' ? (macroKeyMap.get(selectedTensorName) ?? '') : '';
  const structuralLayerTensorName = useMemo(() => {
    if (lodScope !== 'exact-layer' || !activeMacroKey) return '';
    return model.tensors.find((t) => macroKeyMap.get(t.name) === activeMacroKey)?.name ?? '';
  }, [lodScope, activeMacroKey, model, macroKeyMap]);

  const effectiveSelectedTensorName =
    layoutMode === 'tensor-cube' || lodScope === 'exact-tensor'
      ? selectedTensorName
      : lodScope === 'exact-layer'
        ? structuralLayerTensorName
        : '';
  const effectiveSelectedCell = layoutMode === 'tensor-cube' ? selectedCell : undefined;
  const effectiveBlastRadiusCoords = layoutMode === 'tensor-cube' ? blastRadiusCoords : EMPTY_BLAST_COORDS;

  useEffect(() => {
    setExactPage(0);
  }, [model.id, effectiveSelectedTensorName, lodScope, layoutMode]);

  const sceneData = useMemo(
    () =>
      buildBinary3DSceneData({
        model,
        selectedTensorName: effectiveSelectedTensorName,
        modifiedTensorNames,
        glyphMode,
        layoutMode,
        modelShape,
        lodScope,
        exactPage,
        colorMode,
        colormap,
        spread,
        selectedCell: effectiveSelectedCell,
        blastRadiusCoords: effectiveBlastRadiusCoords,
        highlightSelection: layoutMode === 'tensor-cube',
        getResolvedRawBytes,
        getResolvedFloats,
        getResolvedDtype,
      }),
    [
      model,
      effectiveSelectedTensorName,
      modifiedTensorNames,
      glyphMode,
      layoutMode,
      modelShape,
      lodScope,
      exactPage,
      colorMode,
      colormap,
      spread,
      effectiveSelectedCell,
      effectiveBlastRadiusCoords,
      editRevision,
      getResolvedRawBytes,
      getResolvedFloats,
      getResolvedDtype,
    ],
  );

  const volumesRef = useRef<TensorVolumeBox[]>(sceneData.volumes);
  volumesRef.current = sceneData.volumes;
  const boundsRef = useRef(sceneData.sceneBounds);
  boundsRef.current = sceneData.sceneBounds;
  const layoutModeRef = useRef<BinaryLayoutMode>(layoutMode);
  layoutModeRef.current = layoutMode;
  const modelShapeRef = useRef<Model3DShape>(modelShape);
  modelShapeRef.current = modelShape;
  const spreadRef = useRef<number>(spread);
  spreadRef.current = spread;

  const sceneApiRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    atlasTex: THREE.CanvasTexture;
    glyphMesh: THREE.Mesh | THREE.Points | null;
    proxyMesh: THREE.InstancedMesh | null;
    wireHighlight: THREE.LineSegments | null;
    conduitGroup: THREE.Group;
    tickGroup: THREE.Group;
    plateGroup: THREE.Group;
    labelGroup: THREE.Group;
    grid: THREE.GridHelper;
    plateEntries: Array<{
      frame: ExplodedPlateFrame;
      plateMat: THREE.MeshBasicMaterial;
      rimMat: THREE.LineBasicMaterial;
      isHighlighted: boolean;
    }>;
    labelEntries: Array<{
      anchor: LayerLabelAnchor;
      sprite: THREE.Sprite;
      isCentered: boolean;
      isHighlighted: boolean;
    }>;
    volumeByName: Map<string, TensorVolumeBox>;
    appliedGlyphSlice: Binary3DGlyphSliceBackup | null;
    requestRender: () => void;
    setCameraPreset: (preset: 'iso' | 'top' | 'side', modeOverride?: BinaryLayoutMode) => void;
    focusVolume: (vol: TensorVolumeBox) => void;
    maxAnisotropy: number;
  } | null>(null);

  // Mount WebGLRenderer ONCE
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x07090e);

    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 260);
    const initCam = getCameraForMode('architecture', 'iso', 1.0);
    camera.position.set(...initCam.pos);

    const probeCanvas = document.createElement('canvas');
    let isSoftwareGl = false;
    try {
      const gl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
      if (gl) {
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        if (ext) {
          const info = `${gl.getParameter(ext.UNMASKED_VENDOR_WEBGL)} ${gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)}`.toLowerCase();
          isSoftwareGl = /swiftshader|llvmpipe|software|microsoft basic|mesa offscreen/.test(info);
        }
        gl.getExtension('WEBGL_lose_context')?.loseContext();
      }
    } catch {
      isSoftwareGl = false;
    }

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
      alpha: false,
      preserveDrawingBuffer: true,
    });
    if (!isSoftwareGl && detectSoftwareWebGL(renderer)) {
      isSoftwareGl = true;
    }

    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    container.appendChild(renderer.domElement);
    setCanvasElement(renderer.domElement);

    const maxAnisotropy = renderer.capabilities.getMaxAnisotropy();
    const atlasTex = createGlyphAtlasTexture(maxAnisotropy);

    // Subtle spatial calibration grid far beneath the floating binary text sculpture
    const grid = new THREE.GridHelper(34, 34, 0x162033, 0x0d1422);
    grid.position.y = -9.4;
    scene.add(grid);

    const conduitGroup = new THREE.Group();
    scene.add(conduitGroup);

    const tickGroup = new THREE.Group();
    scene.add(tickGroup);

    const plateGroup = new THREE.Group();
    scene.add(plateGroup);

    const labelGroup = new THREE.Group();
    scene.add(labelGroup);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.08;
    controls.maxDistance = 160;
    controls.minDistance = 0.55; // Allow flying right inside any dense 3D text tensor volume
    controls.target.set(...initCam.target);
    controls.update();

    let pendingRaf = 0;
    let needsRender = false;
    let drawing = false;
    let disposed = false;

    const afterDraw = (done: () => void) => {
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
        if (disposed) {
          gl.deleteSync(sync);
          return;
        }
        const status = gl.clientWaitSync(sync, 0, 0);
        if (
          status === gl.ALREADY_SIGNALED ||
          status === gl.CONDITION_SATISFIED ||
          status === gl.WAIT_FAILED ||
          performance.now() - startTs > 450
        ) {
          gl.deleteSync(sync);
          done();
        } else {
          setTimeout(poll, 12);
        }
      };
      setTimeout(poll, 12);
    };

    const doRender = () => {
      pendingRaf = 0;
      if (disposed) return;
      if (drawing) {
        needsRender = true;
        return;
      }
      drawing = true;
      needsRender = false;
      controls.update();
      renderer.render(scene, camera);
      afterDraw(() => {
        drawing = false;
        if (needsRender && !disposed) {
          requestRender();
        }
      });
    };

    const requestRender = () => {
      if (disposed) return;
      if (drawing) {
        needsRender = true;
        return;
      }
      if (!pendingRaf) {
        pendingRaf = requestAnimationFrame(doRender);
      }
    };

    controls.addEventListener('change', requestRender);

    const setCameraPreset = (preset: 'iso' | 'top' | 'side', modeOverride?: BinaryLayoutMode) => {
      const targetMode = modeOverride ?? layoutModeRef.current;
      const cfg = getCameraForMode(
        targetMode,
        preset,
        spreadRef.current,
        boundsRef.current,
        modelShapeRef.current,
      );
      camera.position.set(...cfg.pos);
      controls.target.set(...cfg.target);
      controls.update();
      requestRender();
    };

    // Fly directly up to the selected tensor so individual 0/1/hex glyphs fill the viewport
    const focusVolume = (vol: TensorVolumeBox) => {
      const [cx, cy, cz] = vol.center;
      const [w, h, d] = vol.size;
      const dist = Math.max(2.6, Math.max(w, h, d) * 1.45);
      camera.position.set(cx + dist * 0.55, cy + dist * 0.32, cz + dist * 0.88);
      controls.target.set(cx, cy, cz);
      controls.update();
      requestRender();
    };

    // High-performance raycasting against invisible proxy hitboxes
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };

    const pickVolume = (clientX: number, clientY: number): TensorVolumeBox | null => {
      const api = sceneApiRef.current;
      if (!api || !api.proxyMesh) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObject(api.proxyMesh, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) {
        return volumesRef.current[hits[0].instanceId] ?? null;
      }
      return null;
    };

    const onPointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      if (dist > 6) return;
      const hit = pickVolume(e.clientX, e.clientY);
      if (hit) {
        onSelectRef.current(hit.tensor.name);
      }
    };

    const onDoubleClick = (e: MouseEvent) => {
      const hit = pickVolume(e.clientX, e.clientY);
      if (hit) {
        onEdit3DRef.current(hit.tensor.name);
      }
    };

    let lastMoveTs = 0;
    const onPointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastMoveTs < 40) return;
      lastMoveTs = now;
      const hit = pickVolume(e.clientX, e.clientY);
      setHovered(hit);
      renderer.domElement.style.cursor = hit ? 'pointer' : 'grab';
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('dblclick', onDoubleClick);
    renderer.domElement.addEventListener('pointermove', onPointerMove);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onContextRestored = () => {
      setContextLost(false);
      requestRender();
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    let lastW = width;
    let lastH = height;
    const ro = new ResizeObserver(() => {
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      if (w === lastW && h === lastH) return;
      lastW = w;
      lastH = h;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      const gm = sceneApiRef.current?.glyphMesh;
      if (gm && gm instanceof THREE.Points) {
        const mat = gm.material as THREE.ShaderMaterial;
        if (mat.uniforms?.uPointScale) {
          mat.uniforms.uPointScale.value =
            renderer.domElement.height / (2.0 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)));
        }
      }
      requestRender();
    });
    ro.observe(container);

    sceneApiRef.current = {
      renderer,
      scene,
      camera,
      controls,
      atlasTex,
      glyphMesh: null,
      proxyMesh: null,
      wireHighlight: null,
      conduitGroup,
      tickGroup,
      plateGroup,
      labelGroup,
      grid,
      plateEntries: [],
      labelEntries: [],
      volumeByName: new Map(),
      appliedGlyphSlice: null,
      requestRender,
      setCameraPreset,
      focusVolume,
      maxAnisotropy,
    };

    return () => {
      disposed = true;
      if (pendingRaf) cancelAnimationFrame(pendingRaf);
      ro.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('dblclick', onDoubleClick);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      const curApi = sceneApiRef.current;
      if (curApi) {
        if (curApi.glyphMesh) {
          curApi.glyphMesh.geometry.dispose();
          (curApi.glyphMesh.material as THREE.Material).dispose();
        }
        if (curApi.proxyMesh) {
          curApi.proxyMesh.geometry.dispose();
          (curApi.proxyMesh.material as THREE.Material).dispose();
        }
        if (curApi.wireHighlight) {
          curApi.wireHighlight.geometry.dispose();
          (curApi.wireHighlight.material as THREE.Material).dispose();
        }
      }
      while (conduitGroup.children.length > 0) {
        const child = conduitGroup.children.pop() as THREE.LineSegments;
        child.geometry?.dispose();
        (child.material as THREE.Material)?.dispose();
      }
      while (tickGroup.children.length > 0) {
        const child = tickGroup.children.pop() as THREE.LineSegments;
        child.geometry?.dispose();
        (child.material as THREE.Material)?.dispose();
      }
      while (plateGroup.children.length > 0) {
        const child = plateGroup.children.pop() as THREE.Mesh | THREE.LineSegments;
        child.geometry?.dispose();
        (child.material as THREE.Material)?.dispose();
      }
      while (labelGroup.children.length > 0) {
        const child = labelGroup.children.pop() as THREE.Sprite;
        const mat = child.material as THREE.SpriteMaterial;
        mat.map?.dispose();
        mat.dispose();
      }
      controls.dispose();
      atlasTex.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      setCanvasElement(null);
      sceneApiRef.current = null;
    };
  }, []);

  const contrastRevision = useContrastRevision();

  // Reframe camera cleanly when switching layout mode, 3D shape, exact LOD scope, or checkpoint model
  useEffect(() => {
    sceneApiRef.current?.setCameraPreset('iso', layoutMode);
  }, [layoutMode, modelShape, lodScope, model.id]);

  // 1. Base WebGL scene sync: rebuilds heavy glyph/proxy/conduit/tick/plate/label meshes ONLY when sceneData changes
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { scene, atlasTex, conduitGroup, tickGroup, plateGroup, grid, requestRender } = api;

    if (api.glyphMesh) {
      scene.remove(api.glyphMesh);
      api.glyphMesh.geometry.dispose();
      (api.glyphMesh.material as THREE.Material).dispose();
      api.glyphMesh = null;
    }
    if (api.proxyMesh) {
      scene.remove(api.proxyMesh);
      api.proxyMesh.geometry.dispose();
      (api.proxyMesh.material as THREE.Material).dispose();
      api.proxyMesh = null;
    }
    if (api.wireHighlight) {
      scene.remove(api.wireHighlight);
      api.wireHighlight.geometry.dispose();
      (api.wireHighlight.material as THREE.Material).dispose();
      api.wireHighlight = null;
    }
    while (conduitGroup.children.length > 0) {
      const child = conduitGroup.children.pop() as THREE.LineSegments;
      child.geometry?.dispose();
      (child.material as THREE.Material)?.dispose();
    }
    while (tickGroup.children.length > 0) {
      const child = tickGroup.children.pop() as THREE.LineSegments;
      child.geometry?.dispose();
      (child.material as THREE.Material)?.dispose();
    }
    while (plateGroup.children.length > 0) {
      const child = plateGroup.children.pop() as THREE.Mesh | THREE.LineSegments;
      child.geometry?.dispose();
      (child.material as THREE.Material)?.dispose();
    }
    api.plateEntries = [];
    api.volumeByName = new Map();
    api.appliedGlyphSlice = null;

    const bnd = sceneData.sceneBounds;
    api.camera.far = Math.max(260, bnd.radius * 9);
    api.camera.updateProjectionMatrix();
    api.controls.maxDistance = Math.max(80, bnd.radius * 4.5);
    grid.position.y = Math.min(
      bnd.minY - 2.4,
      layoutMode === 'tensor-cube' ? -4.6 * spread : -9.4 * spread,
    );

    // Even with zero available glyphs, render and pick the declared hollow geometry below.
    // 1. Single draw call for ALL weights:
    //    - High-density 350K-1M+ glyph models (Inkling-2-Mini 2B) use 1-vertex THREE.Points point-sprite glyph atlas
    //    - <=350K glyph models use crisp billboarded InstancedBufferGeometry quads
    const fogStart = Math.max(24.0, bnd.radius * 1.4);
    const fogRange = Math.max(68.0, bnd.radius * 3.8);
    if (sceneData.glyphCount > 350_000) {
      const ptGeo = new THREE.BufferGeometry();
      ptGeo.setAttribute('position', new THREE.BufferAttribute(sceneData.positions, 3));
      ptGeo.setAttribute('aScaleChar', new THREE.BufferAttribute(sceneData.scaleChar, 2));
      ptGeo.setAttribute('aColor', new THREE.BufferAttribute(sceneData.colorsU8, 3, true));
      const pointScale =
        api.renderer.domElement.height /
        (2.0 * Math.tan(THREE.MathUtils.degToRad(api.camera.fov * 0.5)));
      const ptMat = new THREE.ShaderMaterial({
        uniforms: {
          uAtlas: { value: atlasTex },
          uGlyphCount: { value: GLYPH_ATLAS_COUNT },
          uFogStart: { value: fogStart },
          uFogRange: { value: fogRange },
          uPointScale: { value: pointScale },
        },
        vertexShader: GLYPH_POINTS_VERTEX_SHADER,
        fragmentShader: GLYPH_POINTS_FRAGMENT_SHADER,
        transparent: false,
        depthWrite: true,
        depthTest: true,
      });
      const glyphPoints = new THREE.Points(ptGeo, ptMat);
      glyphPoints.frustumCulled = false;
      scene.add(glyphPoints);
      api.glyphMesh = glyphPoints;
    } else if(sceneData.glyphCount>0) {
      const basePlane = new THREE.PlaneGeometry(1, 1);
      const instGeo = new THREE.InstancedBufferGeometry();
      instGeo.index = basePlane.index;
      instGeo.setAttribute('position', basePlane.attributes.position);
      instGeo.setAttribute('uv', basePlane.attributes.uv);
      instGeo.instanceCount = sceneData.glyphCount;
      instGeo.setAttribute('aPos', new THREE.InstancedBufferAttribute(sceneData.positions, 3));
      instGeo.setAttribute('aScaleChar', new THREE.InstancedBufferAttribute(sceneData.scaleChar, 2));
      instGeo.setAttribute('aColor', new THREE.InstancedBufferAttribute(sceneData.colorsU8, 3, true));

      const glyphMat = new THREE.ShaderMaterial({
        uniforms: {
          uAtlas: { value: atlasTex },
          uGlyphCount: { value: GLYPH_ATLAS_COUNT },
          uFogStart: { value: fogStart },
          uFogRange: { value: fogRange },
        },
        vertexShader: GLYPH_VERTEX_SHADER,
        fragmentShader: GLYPH_FRAGMENT_SHADER,
        transparent: false,
        depthWrite: true,
        depthTest: true,
        side: THREE.DoubleSide,
      });

      const glyphMesh = new THREE.Mesh(instGeo, glyphMat);
      glyphMesh.frustumCulled = false;
      scene.add(glyphMesh);
      api.glyphMesh = glyphMesh;
    }

    const missingPoints:number[]=[];
    for(const v of sceneData.volumes){if(v.glyphCount!==0)continue;const [x,y,z]=v.center,[w,h,d]=v.size;const corners:number[][]=[];for(const a of [-1,1])for(const b of [-1,1])for(const c of [-1,1])corners.push([x+a*w/2,y+b*h/2,z+c*d/2]);for(let i=0;i<8;i++)for(const j of [i^1,i^2,i^4])if(i<j){missingPoints.push(...corners[i],...corners[j]);}}
    if(missingPoints.length){const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(missingPoints,3));const material=new THREE.LineDashedMaterial({color:0x8798AC,dashSize:.12,gapSize:.10,transparent:true,opacity:.8});const lines=new THREE.LineSegments(geometry,material);lines.computeLineDistances();tickGroup.add(lines);}

    // 2. Invisible proxy hitboxes for instant click/hover selection
    const dummy = new THREE.Object3D();
    if (sceneData.volumes.length > 0) {
      const proxyGeo = new THREE.BoxGeometry(1, 1, 1);
      const proxyMat = new THREE.MeshBasicMaterial({
        colorWrite: false,
        depthWrite: false,
        transparent: true,
        opacity: 0,
      });
      const proxyMesh = new THREE.InstancedMesh(proxyGeo, proxyMat, sceneData.volumes.length);
      proxyMesh.frustumCulled = false;

      sceneData.volumes.forEach((vol, idx) => {
        dummy.position.set(vol.center[0], vol.center[1], vol.center[2]);
        dummy.scale.set(vol.size[0], vol.size[1], vol.size[2]);
        dummy.updateMatrix();
        proxyMesh.setMatrixAt(idx, dummy.matrix);
        api.volumeByName.set(vol.tensor.name, vol);
      });
      proxyMesh.instanceMatrix.needsUpdate = true;
      scene.add(proxyMesh);
      api.proxyMesh = proxyMesh;
    }

    // 3. Delicate 3D CAD corner ticks framing each volumetric tensor prism (zero opaque faces)
    if (sceneData.cornerTickPoints.length >= 2) {
      const pts = sceneData.cornerTickPoints.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
      const tickGeo = new THREE.BufferGeometry().setFromPoints(pts);
      const tickMat = new THREE.LineBasicMaterial({
        color: 0x2b3e58,
        transparent: true,
        opacity: 0.55,
      });
      tickGroup.add(new THREE.LineSegments(tickGeo, tickMat));
    }

    // 4. Reserved physical geometry guides (not computation or routing edges)
    if (sceneData.conduitPoints.length >= 2) {
      const pts = sceneData.conduitPoints.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
      const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
      const lineMat = new THREE.LineBasicMaterial({
        color: layoutMode === 'exploded' ? 0x253b56 : 0x1e334a,
        transparent: true,
        opacity: layoutMode === 'exploded' ? 0.65 : 0.75,
      });
      conduitGroup.add(new THREE.LineSegments(lineGeo, lineMat));
    }

    // 4B. Distinct vertically stacked horizontal architectural plates in 'exploded' mode
    if (sceneData.plateFrames.length > 0) {
      for (const pf of sceneData.plateFrames) {
        // Translucent dark-glass CAD plate deck rendered behind glyphs (zero washout)
        const plateGeo = new THREE.PlaneGeometry(pf.width, pf.depth);
        const plateMat = new THREE.MeshBasicMaterial({
          color: pf.isHighlight ? 0x0c2438 : 0x0b1220,
          transparent: true,
          opacity: pf.isHighlight ? 0.14 : 0.08,
          depthWrite: false,
          side: THREE.DoubleSide,
          polygonOffset: true,
          polygonOffsetFactor: 2,
          polygonOffsetUnits: 2,
        });
        const plateMesh = new THREE.Mesh(plateGeo, plateMat);
        plateMesh.renderOrder = -2;
        plateMesh.rotation.x = -Math.PI / 2;
        plateMesh.position.set(0, pf.y, 0);
        plateGroup.add(plateMesh);

        // Crisp glowing perimeter rim + subtle central spine crosshair on each horizontal plate
        const hw = pf.width * 0.5;
        const hd = pf.depth * 0.5;
        const rimPts = [
          new THREE.Vector3(-hw, pf.y + 0.01, -hd),
          new THREE.Vector3(hw, pf.y + 0.01, -hd),
          new THREE.Vector3(hw, pf.y + 0.01, -hd),
          new THREE.Vector3(hw, pf.y + 0.01, hd),
          new THREE.Vector3(hw, pf.y + 0.01, hd),
          new THREE.Vector3(-hw, pf.y + 0.01, hd),
          new THREE.Vector3(-hw, pf.y + 0.01, hd),
          new THREE.Vector3(-hw, pf.y + 0.01, -hd),
          // Internal horizontal section divider separating Attention front deck from FFN back deck
          new THREE.Vector3(-hw, pf.y + 0.01, 0.35),
          new THREE.Vector3(hw, pf.y + 0.01, 0.35),
        ];
        const rimGeo = new THREE.BufferGeometry().setFromPoints(rimPts);
        const rimMat = new THREE.LineBasicMaterial({
          color: pf.accentHex,
          transparent: true,
          opacity: pf.isHighlight ? 0.85 : 0.48,
        });
        plateGroup.add(new THREE.LineSegments(rimGeo, rimMat));
        api.plateEntries.push({
          frame: pf,
          plateMat,
          rimMat,
          isHighlighted: pf.isHighlight,
        });
      }
    }

    requestRender();
  }, [sceneData, layoutMode, spread]);

  // 2. Floating text-only margin & section headers (re-renders immediately on contrast mode change)
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { labelGroup, maxAnisotropy, requestRender } = api;

    while (labelGroup.children.length > 0) {
      const child = labelGroup.children.pop() as THREE.Sprite;
      const mat = child.material as THREE.SpriteMaterial;
      mat.map?.dispose();
      mat.dispose();
    }
    api.labelEntries = [];

    const mutedColor = getCssColorToken('--color-text-muted', '#94A3B8');
    const onTintColor = getCssColorToken('--color-text-on-tint', '#CBD5E1');

    for (const lbl of sceneData.labels) {
      const isCentered = layoutMode === 'tensor-cube' || Boolean(lbl.scale);
      const sprite = createTextLabelSprite(
        lbl.text,
        lbl.subtext,
        Boolean(lbl.isHighlight),
        maxAnisotropy,
        isCentered,
        mutedColor,
        onTintColor,
      );
      sprite.position.set(lbl.position[0], lbl.position[1], lbl.position[2]);
      if (layoutMode === 'tensor-cube') {
        sprite.scale.set(9.4, 1.38, 1);
      } else if (lbl.scale) {
        sprite.scale.set(5.6 * lbl.scale, 0.85 * lbl.scale, 1);
      }
      labelGroup.add(sprite);
      api.labelEntries.push({
        anchor: lbl,
        sprite,
        isCentered,
        isHighlighted: Boolean(lbl.isHighlight),
      });
    }

    requestRender();
  }, [sceneData.labels, layoutMode, contrastRevision]);

  // 3. Lightweight selection sync: patches only wireframe, changed plates, changed label sprites, and affected glyph slices
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { scene, labelGroup, requestRender, maxAnisotropy } = api;

    // A. Wireframe bounding outline on ONLY the selected tensor volume
    if (api.wireHighlight) {
      scene.remove(api.wireHighlight);
      api.wireHighlight.geometry.dispose();
      (api.wireHighlight.material as THREE.Material).dispose();
      api.wireHighlight = null;
    }

    const selectedVol = api.volumeByName.get(selectedTensorName) ?? null;
    if (selectedVol) {
      const boxGeo = new THREE.BoxGeometry(
        selectedVol.size[0] + 0.08,
        selectedVol.size[1] + 0.08,
        selectedVol.size[2] + 0.08,
      );
      const edges = new THREE.EdgesGeometry(boxGeo);
      boxGeo.dispose();
      const wire = new THREE.LineSegments(
        edges,
        new THREE.LineBasicMaterial({
          color: modifiedTensorNames.has(selectedVol.tensor.name) ? 0xf59e0b : 0x22d3ee,
          transparent: true,
          opacity: 0.72,
        }),
      );
      wire.position.set(selectedVol.center[0], selectedVol.center[1], selectedVol.center[2]);
      scene.add(wire);
      api.wireHighlight = wire;
    }

    if (layoutMode !== 'tensor-cube') {
      // B. In-place BufferAttribute slice patch for previous and newly selected tensors
      if (api.glyphMesh) {
        const aColorAttr = api.glyphMesh.geometry.getAttribute('aColor') as THREE.BufferAttribute | undefined;
        const aScaleCharAttr = api.glyphMesh.geometry.getAttribute('aScaleChar') as THREE.BufferAttribute | undefined;
        if (aColorAttr && aScaleCharAttr) {
          aColorAttr.clearUpdateRanges();
          aScaleCharAttr.clearUpdateRanges();
          let dirty = false;

          if (api.appliedGlyphSlice) {
            const restored = restoreBinary3DGlyphSelection(
              sceneData.colorsU8,
              sceneData.scaleChar,
              api.appliedGlyphSlice,
            );
            if (restored.count > 0) {
              aColorAttr.addUpdateRange(restored.start * 3, restored.count * 3);
              aScaleCharAttr.addUpdateRange(restored.start * 2, restored.count * 2);
              dirty = true;
            }
            api.appliedGlyphSlice = null;
          }

          if (selectedVol && selectedVol.glyphCount > 0) {
            const backup = patchBinary3DGlyphSelection({
              colorsU8: sceneData.colorsU8,
              scaleChar: sceneData.scaleChar,
              volume: selectedVol,
              layoutMode,
              glyphMode,
              isModified: modifiedTensorNames.has(selectedVol.tensor.name),
              blastRadiusCoords,
            });
            if (backup) {
              api.appliedGlyphSlice = backup;
              aColorAttr.addUpdateRange(backup.glyphStart * 3, backup.glyphCount * 3);
              aScaleCharAttr.addUpdateRange(backup.glyphStart * 2, backup.glyphCount * 2);
              dirty = true;
            }
          }

          if (dirty) {
            aColorAttr.needsUpdate = true;
            aScaleCharAttr.needsUpdate = true;
          }
        }
      }

      // C. Toggle material color & opacity on ONLY changed exploded plate meshes
      const selectedLayerTag = selectedVol?.layerTag ?? '';
      for (const entry of api.plateEntries) {
        const shouldHighlight = Boolean(selectedLayerTag) && entry.frame.layerTag === selectedLayerTag;
        if (entry.isHighlighted !== shouldHighlight) {
          entry.isHighlighted = shouldHighlight;
          entry.plateMat.color.setHex(shouldHighlight ? 0x0c2438 : 0x0b1220);
          entry.plateMat.opacity = shouldHighlight ? 0.14 : 0.08;
          entry.rimMat.color.setHex(shouldHighlight ? 0x22d3ee : entry.frame.baseAccentHex);
          entry.rimMat.opacity = shouldHighlight ? 0.85 : 0.48;
        }
      }

      // D. Swap ONLY changed margin label sprites (disposing replaced canvas textures cleanly)
      const mutedColor = getCssColorToken('--color-text-muted', '#94A3B8');
      const onTintColor = getCssColorToken('--color-text-on-tint', '#CBD5E1');
      for (const entry of api.labelEntries) {
        if (!entry.anchor.layerTag && !entry.anchor.tensorName) continue;
        const shouldHighlight = entry.anchor.tensorName
          ? entry.anchor.tensorName === selectedTensorName
          : Boolean(selectedLayerTag) && entry.anchor.layerTag === selectedLayerTag;
        if (entry.isHighlighted !== shouldHighlight) {
          labelGroup.remove(entry.sprite);
          const oldMat = entry.sprite.material as THREE.SpriteMaterial;
          oldMat.map?.dispose();
          oldMat.dispose();

          const nextSprite = createTextLabelSprite(
            entry.anchor.text,
            entry.anchor.subtext,
            shouldHighlight,
            maxAnisotropy,
            entry.isCentered,
            mutedColor,
            onTintColor,
          );
          nextSprite.position.set(
            entry.anchor.position[0],
            entry.anchor.position[1],
            entry.anchor.position[2],
          );
          if (entry.anchor.scale) {
            nextSprite.scale.set(5.6 * entry.anchor.scale, 0.85 * entry.anchor.scale, 1);
          }
          labelGroup.add(nextSprite);
          entry.sprite = nextSprite;
          entry.isHighlighted = shouldHighlight;
        }
      }
    }

    requestRender();
  }, [sceneData, selectedTensorName, modifiedTensorNames, layoutMode, glyphMode, blastRadiusCoords, contrastRevision]);

  const activeVolume = useMemo(
    () => sceneData.volumes.find((v) => v.tensor.name === selectedTensorName) ?? null,
    [sceneData.volumes, selectedTensorName],
  );

  const dockOuterRef = useRef<HTMLDivElement>(null);

  const glyphLabel =
    glyphMode === 'bits'
      ? '0/1 Binary Bits'
      : glyphMode === 'hex'
        ? 'Raw Hex Nibbles'
        : 'Weight Digits (0-9)';
  const layoutLabel =
    layoutMode === 'architecture'
      ? '3D Volumetric Stack'
      : layoutMode === 'exploded'
        ? 'Exploded Layer Plates'
        : layoutMode === 'bytestream'
          ? 'Exact File Byte Order'
          : 'Active Tensor Bit-Cube';
  const activeShapeLabel =
    MODEL_3D_SHAPES.find((s) => s.id === modelShape)?.label ?? 'Stack';
  const rawPct=sceneData.glyphCount/Math.max(1,sceneData.glyphDenominator)*100;
  const pctLabel=sceneData.isWmapDerived?'derived pattern':sceneData.isExact100Percent?'all positions shown':sceneData.totalExactPages>1?'page '+(sceneData.exactPage+1)+'/'+sceneData.totalExactPages+' · available only':rawPct<1&&sceneData.glyphCount>0?'<1% shown':rawPct.toFixed(rawPct<10?1:0)+'% shown';

  const accessibleSummary = useMemo(() => {
    const activeDesc = activeVolume
      ? `${activeVolume.tensor.name} (${activeVolume.tensor.dtype}, shape ${activeVolume.tensor.logicalShape.join(' by ')})`
      : selectedTensorName || 'none';
    return `3D Binary Model for ${model.fileName}. Layout: ${layoutLabel}, shape: ${activeShapeLabel}, glyphs: ${glyphLabel}. Showing ${sceneData.volumes.length} tensor volumes and ${sceneData.glyphCount.toLocaleString()} glyphs (${pctLabel}). Selected tensor: ${activeDesc}. Use Arrow keys to orbit, Shift plus Arrow keys to pan, Plus or Minus to zoom, Home or 0 to reset view, Left or Right Bracket to step tensors, Enter or Space to open 3D tensor editor, and Escape to move focus to the camera toolbar.`;
  }, [
    model.fileName,
    layoutLabel,
    activeShapeLabel,
    glyphLabel,
    sceneData.volumes.length,
    sceneData.glyphCount,
    pctLabel,
    activeVolume,
    selectedTensorName,
  ]);

  const liveSelectionAnnouncement = useMemo(() => {
    const activeName = activeVolume?.tensor.name ?? selectedTensorName ?? 'none';
    return `${layoutLabel}, ${activeShapeLabel}, ${glyphLabel}. Selected tensor ${activeName}.`;
  }, [layoutLabel, activeShapeLabel, glyphLabel, activeVolume, selectedTensorName]);

  const accessibleControls = useAccessibleOrbitControls({
    canvasElement,
    getController: () => {
      const api = sceneApiRef.current;
      return api ? { camera: api.camera, controls: api.controls, requestRender: api.requestRender } : null;
    },
    label: `3D Binary Model viewport for ${model.fileName}`,
    liveAnnouncement: liveSelectionAnnouncement,
    onResetView: () => sceneApiRef.current?.setCameraPreset('iso'),
    onStepItem: (delta) => {
      const vols = volumesRef.current;
      if (vols.length === 0) return 'No tensor volumes available';
      const curIdx = vols.findIndex((v) => v.tensor.name === selectedTensorName);
      const nextIdx =
        curIdx < 0
          ? delta > 0
            ? 0
            : vols.length - 1
          : (curIdx + delta + vols.length) % vols.length;
      const next = vols[nextIdx];
      onSelectRef.current(next.tensor.name);
      return `Selected tensor ${next.tensor.name} (${nextIdx + 1} of ${vols.length})`;
    },
    onActivateItem: () => {
      const targetName = selectedTensorName || volumesRef.current[0]?.tensor.name;
      if (!targetName) return 'No tensor selected to open';
      onEdit3DRef.current(targetName);
      return `Opened 3D tensor editor for ${targetName}`;
    },
  });

  const dockItems = useMemo<ResponsiveToolbarItem[]>(() => {
    const items: ResponsiveToolbarItem[] = [
      {
        id: 'layout-mode',
        label: 'Layout mode',
        pinned: true,
        measureKey: `layout:${layoutMode}`,
        renderInline: () => (
          <div
            className="flex items-center gap-0.5 bg-[#07090E] border border-border-subtle rounded p-0.5 shrink-0"
            role="group"
            aria-label="Binary 3D placement layout"
          >
            {(
              [
                { id: 'architecture', label: 'Stack' },
                { id: 'exploded', label: 'Explode' },
                { id: 'bytestream', label: 'Bytes' },
                { id: 'tensor-cube', label: 'Cube' },
              ] as { id: BinaryLayoutMode; label: string }[]
            ).map((item) => (
              <ChipButton
                key={item.id}
                active={layoutMode === item.id}
                onClick={() => setLayoutMode(item.id)}
                className={`px-1.5 gap-0.5 whitespace-nowrap ${
                  layoutMode === item.id
                    ? 'bg-[#06B6D4]/20 border-transparent text-[#22D3EE]'
                    : 'bg-transparent border-transparent text-[#94A3B8] hover:text-[#F8FAFC]'
                }`}
              >
                {item.id === 'exploded' && <Layers className="w-2.5 h-2.5" aria-hidden="true" />}
                {item.label}
              </ChipButton>
            ))}
          </div>
        ),
        renderOverflow: ({ closeMenu }) => (
          <div className="space-y-1 px-1 py-1" role="group" aria-label="Binary 3D placement layout">
            <div className="text-[10px] font-mono text-text-muted">Layout</div>
            <div className="flex flex-wrap gap-1">
              {(
                [
                  { id: 'architecture', label: 'Stack' },
                  { id: 'exploded', label: 'Explode' },
                  { id: 'bytestream', label: 'Bytes' },
                  { id: 'tensor-cube', label: 'Cube' },
                ] as { id: BinaryLayoutMode; label: string }[]
              ).map((item) => (
                <ChipButton
                  key={item.id}
                  active={layoutMode === item.id}
                  onClick={() => {
                    setLayoutMode(item.id);
                    closeMenu();
                  }}
                  className={`px-2 gap-1 ${
                    layoutMode === item.id
                      ? 'bg-[#06B6D4]/20 text-[#22D3EE] border-[#06B6D4]/50'
                      : 'bg-[#141B29] text-[#CBD5E1] hover:text-[#F8FAFC] border-[#1E293B]'
                  }`}
                >
                  {item.id === 'exploded' && <Layers className="w-2.5 h-2.5" aria-hidden="true" />}
                  {item.label}
                </ChipButton>
              ))}
            </div>
          </div>
        ),
      },
      {
        id: 'model-shape',
        label: '3D model shape',
        measureKey: `shape:${modelShape}`,
        renderInline: () => (
          <select
            aria-label="3D model shape"
            title="Choose 3D model geometry shape"
            value={modelShape}
            onChange={(e) => setModelShape(e.target.value as Model3DShape)}
            className="min-h-6 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[10px] font-mono text-[#22D3EE] focus:border-[#06B6D4] shrink-0 cursor-pointer"
          >
            {MODEL_3D_SHAPES.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
        ),
        renderOverflow: () => (
          <label className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-[#94A3B8]">
            <span>Shape</span>
            <select
              aria-label="3D model shape"
              title="Choose 3D model geometry shape"
              value={modelShape}
              onChange={(e) => setModelShape(e.target.value as Model3DShape)}
              className="min-h-6 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[10px] font-mono text-[#22D3EE] focus:border-[#06B6D4] shrink-0 cursor-pointer"
            >
              {MODEL_3D_SHAPES.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
        ),
      },
      {
        id: 'lod-scope',
        label: 'LOD scope',
        measureKey: `lod:${lodScope}`,
        renderInline: () => (
          <select
            aria-label="3D exact LOD scope"
            title="Exact LOD scope (zero averaging)"
            value={lodScope}
            onChange={(e) => setLodScope(e.target.value as BinaryLodScope)}
            className="min-h-6 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[10px] font-mono text-[#E2E8F0] focus:border-[#06B6D4] shrink-0 cursor-pointer"
          >
            <option value="all">Full</option>
            <option value="exact-layer">Physical group</option>
            <option value="exact-tensor">Exact Tensor</option>
          </select>
        ),
        renderOverflow: () => (
          <label className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-[#94A3B8]">
            <span>LOD</span>
            <select
              aria-label="3D exact LOD scope"
              title="Exact LOD scope (zero averaging)"
              value={lodScope}
              onChange={(e) => setLodScope(e.target.value as BinaryLodScope)}
              className="min-h-6 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[10px] font-mono text-[#E2E8F0] focus:border-[#06B6D4] shrink-0 cursor-pointer"
            >
              <option value="all">Full</option>
              <option value="exact-layer">Physical group</option>
              <option value="exact-tensor">Exact Tensor</option>
            </select>
          </label>
        ),
      },
    ];

    if (sceneData.totalExactPages > 1) {
      items.push({
        id: 'exact-pages',
        label: 'Exact page',
        measureKey: `page:${sceneData.exactPage + 1}/${sceneData.totalExactPages}`,
        renderInline: () => (
          <div className="flex items-center gap-0.5 bg-[#07090E] border border-border-subtle rounded px-0.5 py-0.5 shrink-0 font-mono text-[10px] tabular-nums">
            <IconButton
              aria-label="Previous exact page"
              disabled={exactPage <= 0}
              onClick={() => setExactPage((p) => Math.max(0, p - 1))}
              className="text-[#94A3B8] hover:text-[#F8FAFC]"
            >
              <ChevronLeft className="w-3 h-3" aria-hidden="true" />
            </IconButton>
            <span className="text-[#22D3EE] px-0.5">
              {sceneData.exactPage + 1}/{sceneData.totalExactPages}
            </span>
            <IconButton
              aria-label="Next exact page"
              disabled={exactPage >= sceneData.totalExactPages - 1}
              onClick={() => setExactPage((p) => Math.min(sceneData.totalExactPages - 1, p + 1))}
              className="text-[#94A3B8] hover:text-[#F8FAFC]"
            >
              <ChevronRight className="w-3 h-3" aria-hidden="true" />
            </IconButton>
          </div>
        ),
        renderOverflow: () => (
          <div className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 font-mono text-[10px] tabular-nums text-[#94A3B8]">
            <span>Page</span>
            <div className="flex items-center gap-1">
              <IconButton
                aria-label="Previous exact page"
                disabled={exactPage <= 0}
                onClick={() => setExactPage((p) => Math.max(0, p - 1))}
                className="bg-[#07090E] border border-border-subtle text-[#E2E8F0]"
              >
                <ChevronLeft className="w-3 h-3" aria-hidden="true" />
              </IconButton>
              <span className="text-[#22D3EE] px-1">
                {sceneData.exactPage + 1}/{sceneData.totalExactPages}
              </span>
              <IconButton
                aria-label="Next exact page"
                disabled={exactPage >= sceneData.totalExactPages - 1}
                onClick={() => setExactPage((p) => Math.min(sceneData.totalExactPages - 1, p + 1))}
                className="bg-[#07090E] border border-border-subtle text-[#E2E8F0]"
              >
                <ChevronRight className="w-3 h-3" aria-hidden="true" />
              </IconButton>
            </div>
          </div>
        ),
      });
    }

    items.push(
      {
        id: 'glyph-mode',
        label: 'Glyph mode',
        measureKey: `glyph:${glyphMode}`,
        renderInline: () => (
          <div
            className="flex items-center gap-0.5 bg-[#07090E] border border-border-subtle rounded p-0.5 shrink-0"
            role="group"
            aria-label="3D text weight representation"
          >
            {(
              [
                { id: 'bits', label: '0/1' },
                { id: 'hex', label: 'Hex' },
                { id: 'float', label: 'Flt' },
              ] as { id: BinaryGlyphMode; label: string }[]
            ).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setGlyphMode(item.id)}
                className={`px-1 py-0.5 rounded text-[10px] font-mono transition-colors cursor-pointer ${
                  glyphMode === item.id
                    ? 'bg-[#06B6D4]/20 text-[#22D3EE]'
                    : 'text-[#94A3B8] hover:text-[#F8FAFC]'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
        ),
        renderOverflow: () => (
          <div
            className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-[#94A3B8]"
            role="group"
            aria-label="3D text weight representation"
          >
            <span>Glyphs</span>
            <div className="flex items-center gap-1">
              {(
                [
                  { id: 'bits', label: '0/1' },
                  { id: 'hex', label: 'Hex' },
                  { id: 'float', label: 'Flt' },
                ] as { id: BinaryGlyphMode; label: string }[]
              ).map((item) => (
                <ChipButton
                  key={item.id}
                  active={glyphMode === item.id}
                  onClick={() => setGlyphMode(item.id)}
                  className={`px-1.5 ${
                    glyphMode === item.id
                      ? 'bg-[#06B6D4]/20 text-[#22D3EE] border-[#06B6D4]/40'
                      : 'bg-[#07090E] text-[#CBD5E1] hover:text-[#F8FAFC] border-[#1E293B]'
                  }`}
                >
                  {item.label}
                </ChipButton>
              ))}
            </div>
          </div>
        ),
      },
      {
        id: 'spread',
        label: '3D layer spread',
        renderInline: () => (
          <label className="flex items-center gap-0.5 text-[10px] font-mono text-[#94A3B8] shrink-0" title="3D layer spacing">
            <input
              type="range"
              min={0.75}
              max={1.75}
              step={0.05}
              value={spread}
              onChange={(e) => setSpread(Number(e.target.value))}
              className="w-12 min-h-6 accent-[#06B6D4]"
              aria-label="3D layer spread"
            />
          </label>
        ),
        renderOverflow: () => (
          <label className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-[#94A3B8]">
            <span>Spacing</span>
            <input
              type="range"
              min={0.75}
              max={1.75}
              step={0.05}
              value={spread}
              onChange={(e) => setSpread(Number(e.target.value))}
              className="w-24 accent-[#06B6D4]"
              aria-label="3D layer spread"
            />
          </label>
        ),
      },
      {
        id: 'cam-iso',
        label: 'Iso',
        renderInline: () => (
          <button
            type="button"
            onClick={() => sceneApiRef.current?.setCameraPreset('iso')}
            className="px-1 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0] flex items-center gap-0.5 shrink-0 cursor-pointer whitespace-nowrap"
            title="Reset isometric overview"
          >
            <RotateCcw className="w-2.5 h-2.5" />
            Iso
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              sceneApiRef.current?.setCameraPreset('iso');
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded text-[11px] font-mono text-[#E2E8F0] hover:bg-[#141B29] flex items-center gap-2 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3 text-[#94A3B8]" />
            <span>Reset Isometric View (Iso)</span>
          </button>
        ),
      },
    );

    if (activeVolume) {
      items.push({
        id: 'cam-focus',
        label: 'Focus tensor',
        renderInline: () => (
          <IconButton
            onClick={() => sceneApiRef.current?.focusVolume(activeVolume)}
            className="bg-[#141B29] hover:bg-[#1E293B] text-[#22D3EE]"
            title="Zoom close to selected tensor"
            aria-label="Zoom close to selected tensor"
          >
            <Crosshair className="w-3 h-3" aria-hidden="true" />
          </IconButton>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              sceneApiRef.current?.focusVolume(activeVolume);
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded text-[11px] font-mono text-[#22D3EE] hover:bg-[#141B29] flex items-center gap-2 cursor-pointer"
          >
            <Crosshair className="w-3 h-3" aria-hidden="true" />
            <span>Focus Selected Tensor</span>
          </button>
        ),
      });
    }

    items.push(
      {
        id: 'cam-top',
        label: 'Top',
        renderInline: () => (
          <button
            type="button"
            onClick={() => sceneApiRef.current?.setCameraPreset('top')}
            className="px-1 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0] shrink-0 cursor-pointer whitespace-nowrap"
          >
            Top
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              sceneApiRef.current?.setCameraPreset('top');
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded text-[11px] font-mono text-[#E2E8F0] hover:bg-[#141B29] flex items-center gap-2 cursor-pointer"
          >
            <span>Top-Down View (Top)</span>
          </button>
        ),
      },
      {
        id: 'color-mode',
        label: 'Color encoding',
        measureKey: `color:${colorMode}`,
        renderInline: () => (
          <select
            aria-label="3D text color encoding"
            value={colorMode}
            onChange={(e) => setColorMode(e.target.value as BinaryColorMode)}
            className="min-h-6 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[10px] font-mono text-[#E2E8F0] focus:border-[#06B6D4] shrink-0"
          >
            <option value="role">Role</option>
            <option value="magnitude">RMS</option>
            <option value="dtype">Dtype</option>
          </select>
        ),
        renderOverflow: () => (
          <label className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-[#94A3B8]">
            <span>Color</span>
            <select
              aria-label="3D text color encoding"
              value={colorMode}
              onChange={(e) => setColorMode(e.target.value as BinaryColorMode)}
              className="min-h-6 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[10px] font-mono text-[#E2E8F0] focus:border-[#06B6D4] shrink-0"
            >
              <option value="role">Role</option>
              <option value="magnitude">RMS</option>
              <option value="dtype">Dtype</option>
            </select>
          </label>
        ),
      },
    );

    if (selectedTensorName) {
      items.push({
        id: 'edit-3d',
        label: 'Edit 3D',
        measureKey: `edit3d:${selectedTensorName}`,
        renderInline: () => (
          <ActionButton
            onClick={() => onOpenTensor3DEditor(selectedTensorName)}
            className="px-2 gap-1 bg-[#F59E0B]/20 hover:bg-[#F59E0B]/30 border-[#F59E0B]/60 text-[#FBBF24] hover:text-[#FDE68A] text-[10px] font-mono font-semibold shrink-0 whitespace-nowrap"
            title="Open dedicated 3D Binary & Bytecode Editor for the selected tensor"
          >
            <Code2 className="w-3 h-3" aria-hidden="true" />
            Edit 3D
          </ActionButton>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              onOpenTensor3DEditor(selectedTensorName);
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded bg-[#F59E0B]/20 hover:bg-[#F59E0B]/30 border border-[#F59E0B]/60 text-[#FBBF24] flex items-center gap-2 text-[11px] font-mono font-semibold cursor-pointer"
            title="Open dedicated 3D Binary & Bytecode Editor for the selected tensor"
          >
            <Code2 className="w-3 h-3" aria-hidden="true" />
            <span>Edit 3D</span>
          </button>
        ),
      });
    }

    return items;
  }, [
    activeVolume,
    colorMode,
    exactPage,
    glyphMode,
    layoutMode,
    lodScope,
    modelShape,
    onOpenTensor3DEditor,
    sceneData.exactPage,
    sceneData.totalExactPages,
    selectedTensorName,
    spread,
  ]);

  return (
    <Accessible3DViewport
      summary={accessibleSummary}
      controlsApi={accessibleControls}
      dataTestId="scene-3d-model"
      canStepItems={sceneData.volumes.length > 0}
      canActivateItem={Boolean(selectedTensorName || sceneData.volumes.length > 0)}
      activateLabel="Edit 3D"
      itemNoun="tensor"
    >
      <div ref={containerRef} className="w-full h-full" />

      {/* Responsive HUD container: side-by-side on wide screens, stacked cleanly without overlap on narrow screens */}
      <div className="pointer-events-none absolute top-3 left-3 right-3 flex flex-wrap items-start justify-between gap-2">
        {/* Minimal top-left HUD readout (no blur over WebGL) */}
        <div
          data-testid="3d-source-coverage"
          className="max-w-full sm:max-w-[62%] bg-[#0E131D]/95 border border-border-subtle rounded px-2.5 py-1.5 text-[11px] font-mono text-text-muted"
        >
          <div className="text-[#F8FAFC] font-semibold flex flex-wrap items-center gap-1.5">
            <Binary className="w-3.5 h-3.5 text-[#06B6D4] shrink-0" />
            <span>3D Binary Model</span>
            <span className="text-text-muted" aria-hidden="true">·</span>
            <span className="text-[#22D3EE] tabular-nums">
              {sceneData.isWmapDerived?`${sceneData.glyphCount.toLocaleString()} derived glyphs`:`${sceneData.glyphCount.toLocaleString()} / ${sceneData.glyphDenominator.toLocaleString()} (${pctLabel})` }
            </span>
          </div>
          <div className="text-[10px] text-text-muted mt-0.5 tabular-nums">
            {layoutLabel} · {activeShapeLabel} · {glyphLabel} · {sceneData.isWmapDerived?'derived tiles':sceneData.glyphUnit}
            {sceneData.totalExactPages>1?` · positions [${sceneData.exactWindowStart.toLocaleString()}..${sceneData.exactWindowEnd.toLocaleString()})`:''}
          </div>
          <div className="text-[10px] text-[#CBD5E1] mt-0.5 tabular-nums">
            {sceneData.isWmapDerived?'Derived .wmap tiles · not original weight bytes':`Own loaded bytes ${formatBytes(sceneData.observedSourceBytes)} / ${formatBytes(sceneData.totalRepresentedBytes)} declared`}
          </div>
          <div className="text-[10px] text-[#94A3B8] mt-0.5">Physical storage only · no execution edges{sceneData.unavailableTensors||sceneData.partialTensors?` · ${sceneData.unavailableTensors} unavailable / ${sceneData.partialTensors} partial`:''}{sceneData.nonFiniteSampledOmitted?` · ${sceneData.nonFiniteSampledOmitted} nonfinite sampled values omitted`:''}</div>
        </div>

        {/* Hover / Active tensor volumetric readout */}
        {(hovered || activeVolume) && (
          <div
            data-testid="3d-active-tensor-card"
            className="max-w-full sm:max-w-[36%] bg-[#0E131D]/95 border border-border-subtle rounded px-2.5 py-1.5 text-[11px] font-mono"
          >
            {(() => {
              const target = hovered ?? activeVolume!;
              const t = target.tensor;
              return (
                <>
                  <div className="text-[#F8FAFC] font-medium truncate max-w-full">
                    {t.name}
                  </div>
                  <div className="text-[#94A3B8] text-[10px] mt-0.5 tabular-nums">
                    {t.dtype} · [{t.logicalShape.join('×')}] · 3D {target.gridDims.join('×')} · {formatParams(t.elementCount)}
                  </div>
                  <div data-testid="3d-volume-evidence" className="text-[10px] text-[#CBD5E1] mt-0.5">{target.layerTag} · {target.evidence==='derived-wmap'?'derived tile pattern':target.evidence==='unavailable'?'unavailable · hollow geometry':target.evidence==='own-prefix'?'own prefix only':'own bytes available'} · {formatBytes(target.byteLength)} / {formatBytes(target.declaredByteLength)}</div>
                </>
              );
            })()}
          </div>
        )}
      </div>

      {contextLost && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#07090E]/90 text-xs font-mono text-[#F59E0B]">
          WebGL context lost — awaiting browser restore...
        </div>
      )}

      {/* Unified collapsible compact bottom dock */}
      <div
        ref={dockOuterRef}
        className="absolute bottom-3 left-2 right-2 z-20 flex justify-center pointer-events-none"
      >
        <div className="pointer-events-auto max-w-full flex items-center gap-1 bg-[#0E131D] border border-border-subtle rounded px-1.5 py-1 text-[10px]">
          <IconButton
            onClick={() => setDockExpanded((v) => !v)}
            className="text-[#94A3B8] hover:text-[#F8FAFC]"
            aria-label="Toggle 3D controls"
            title="Toggle 3D controls"
          >
            <Compass className="w-3.5 h-3.5 text-[#06B6D4]" aria-hidden="true" />
          </IconButton>

          {dockExpanded && (
            <>
              <span className="w-px h-3.5 bg-[#1E293B] shrink-0" />
              <ResponsiveToolbar
                items={dockItems}
                gap={4}
                popoverPlacement="top"
                popoverAlign="right"
                moreLabel="More controls"
                moreTestId="scene3d-model-more"
                popoverTestId="scene3d-model-more-menu"
                measureContainerRef={dockOuterRef}
                reservedWidth={42}
                triggerClassName="px-1.5 py-0.5 text-[10px] font-mono"
              />
            </>
          )}
        </div>
      </div>
    </Accessible3DViewport>
  );
};
