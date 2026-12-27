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
  buildSpatialChunks,
  buildTensorMacroKeyMap,
  ExplodedPlateFrame,
  GLYPH_ATLAS_CHARS,
  GLYPH_ATLAS_COUNT,
  hydrateBinary3DChunkFloats,
  LayerLabelAnchor,
  patchBinary3DGlyphSelection,
  restoreBinary3DGlyphSelection,
  selectChunkLodTier,
  SpatialChunkLodTier,
  SpatialChunkRange,
  TensorVolumeBox,
} from '../core/binary3DLayout';
import { ColormapName, formatBytes, formatParams } from '../core/colormaps';
import { getCssColorToken } from '../core/contrastMode';
import { MODEL_3D_SHAPES, Model3DShape } from '../core/shape3D';
import { UnifiedModel } from '../core/types';
import { useContrastRevision } from '../state/useContrastMode';
import { Accessible3DViewport } from './Accessible3DViewport';
import { ResponsiveToolbar, ResponsiveToolbarItem } from './ResponsiveToolbar';
import {
  createBatchedPlatesAndRims,
  LabelAtlasItem,
  LabelAtlasTheme,
  SharedLabelAtlas,
  writeRimColorSlice,
} from './labelAtlas3D';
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

function getLabelAtlasTheme(): LabelAtlasTheme {
  const mutedColor = getCssColorToken('--color-text-muted', '#94A3B8');
  const onTintColor = getCssColorToken('--color-text-on-tint', '#CBD5E1');
  return {
    titleColor: mutedColor,
    subtitleColor: mutedColor,
    highlightTitleColor: '#22D3EE',
    highlightSubtitleColor: onTintColor,
  };
}

function getCoarseVolumeColorHex(vol: TensorVolumeBox, isModified: boolean): number {
  if (isModified) return 0xf59e0b;
  const role = vol.tensor.role ?? 'other';
  if (role === 'embedding') return 0x38bdf8;
  if (role.startsWith('attn_q') || role.startsWith('attn_k') || role.startsWith('attn_v')) return 0x06b6d4;
  if (role === 'attn_output') return 0x818cf8;
  if (role === 'ffn_router') return 0xfbbf24;
  if (role.startsWith('ffn_')) return 0x10b981;
  if (role === 'output') return 0xa78bfa;
  return 0x64748b;
}

const PLATE_RIM_VERTICES_PER_FRAME = 10;

interface SpatialChunkEntry {
  range: SpatialChunkRange;
  boundingSphere: THREE.Sphere;
  proxyMesh: THREE.InstancedMesh;
  coarseMesh: THREE.InstancedMesh;
  quadMesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial> | null;
  pointsMesh: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial> | null;
  activeTier: SpatialChunkLodTier | null;
  hydratedFloats: boolean;
  coarseBaseColors: number[];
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
  const sceneDataRef = useRef(sceneData);
  sceneDataRef.current = sceneData;
  const boundsRef = useRef(sceneData.sceneBounds);
  boundsRef.current = sceneData.sceneBounds;
  const layoutModeRef = useRef<BinaryLayoutMode>(layoutMode);
  layoutModeRef.current = layoutMode;
  const glyphModeRef = useRef<BinaryGlyphMode>(glyphMode);
  glyphModeRef.current = glyphMode;
  const colorModeRef = useRef<BinaryColorMode>(colorMode);
  colorModeRef.current = colorMode;
  const colormapRef = useRef<ColormapName>(colormap);
  colormapRef.current = colormap;
  const lodScopeRef = useRef<BinaryLodScope>(lodScope);
  lodScopeRef.current = lodScope;
  const modelShapeRef = useRef<Model3DShape>(modelShape);
  modelShapeRef.current = modelShape;
  const spreadRef = useRef<number>(spread);
  spreadRef.current = spread;
  const selectedTensorNameRef = useRef<string>(selectedTensorName);
  selectedTensorNameRef.current = selectedTensorName;
  const modifiedTensorNamesRef = useRef<Set<string>>(modifiedTensorNames);
  modifiedTensorNamesRef.current = modifiedTensorNames;
  const getResolvedRawBytesRef = useRef(getResolvedRawBytes);
  getResolvedRawBytesRef.current = getResolvedRawBytes;
  const getResolvedFloatsRef = useRef(getResolvedFloats);
  getResolvedFloatsRef.current = getResolvedFloats;

  const sceneApiRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    atlasTex: THREE.CanvasTexture;
    labelAtlas: SharedLabelAtlas;
    chunkGroup: THREE.Group;
    chunks: SpatialChunkEntry[];
    proxyMeshes: THREE.InstancedMesh[];
    sharedQuadBasePlane: THREE.PlaneGeometry | null;
    sharedQuadMat: THREE.ShaderMaterial | null;
    sharedPointsMat: THREE.ShaderMaterial | null;
    sharedProxyGeo: THREE.BoxGeometry | null;
    sharedProxyMat: THREE.MeshBasicMaterial | null;
    sharedCoarseMat: THREE.MeshBasicMaterial | null;
    wireHighlight: THREE.LineSegments | null;
    conduitGroup: THREE.Group;
    tickGroup: THREE.Group;
    plateGroup: THREE.Group;
    labelGroup: THREE.Group;
    grid: THREE.GridHelper;
    plateInstancedMesh: THREE.InstancedMesh | null;
    plateRimLines: THREE.LineSegments | null;
    plateRimColors: Float32Array | null;
    plateEntries: Array<{
      frame: ExplodedPlateFrame;
      index: number;
      isHighlighted: boolean;
    }>;
    labelAnchors: LayerLabelAnchor[];
    volumeByName: Map<string, TensorVolumeBox>;
    volumeIndexByName: Map<string, number>;
    appliedGlyphSlice: Binary3DGlyphSliceBackup | null;
    appliedCoarseHighlight: { chunkIdx: number; localVolIdx: number } | null;
    updateChunkLods: () => void;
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
    const labelAtlas = new SharedLabelAtlas(maxAnisotropy);

    // Subtle spatial calibration grid far beneath the floating binary text sculpture
    const grid = new THREE.GridHelper(34, 34, 0x162033, 0x0d1422);
    grid.position.y = -9.4;
    scene.add(grid);

    const chunkGroup = new THREE.Group();
    scene.add(chunkGroup);

    const conduitGroup = new THREE.Group();
    scene.add(conduitGroup);

    const tickGroup = new THREE.Group();
    scene.add(tickGroup);

    const plateGroup = new THREE.Group();
    scene.add(plateGroup);

    const labelGroup = new THREE.Group();
    labelGroup.add(labelAtlas.mesh);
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

    const ensureChunkQuadMesh = (api: NonNullable<typeof sceneApiRef.current>, entry: SpatialChunkEntry) => {
      if (entry.quadMesh || entry.range.glyphCount <= 0 || !api.sharedQuadMat || !api.sharedQuadBasePlane) return;
      const data = sceneDataRef.current;
      const start = entry.range.glyphStart;
      const count = entry.range.glyphCount;
      const instGeo = new THREE.InstancedBufferGeometry();
      instGeo.index = api.sharedQuadBasePlane.index;
      instGeo.setAttribute('position', api.sharedQuadBasePlane.attributes.position);
      instGeo.setAttribute('uv', api.sharedQuadBasePlane.attributes.uv);
      instGeo.instanceCount = count;
      instGeo.setAttribute(
        'aPos',
        new THREE.InstancedBufferAttribute(data.positions.subarray(start * 3, (start + count) * 3), 3),
      );
      instGeo.setAttribute(
        'aScaleChar',
        new THREE.InstancedBufferAttribute(data.scaleChar.subarray(start * 2, (start + count) * 2), 2),
      );
      instGeo.setAttribute(
        'aColor',
        new THREE.InstancedBufferAttribute(data.colorsU8.subarray(start * 3, (start + count) * 3), 3, true),
      );
      instGeo.boundingSphere = entry.boundingSphere.clone();
      const mesh = new THREE.Mesh(instGeo, api.sharedQuadMat);
      mesh.frustumCulled = true;
      mesh.visible = false;
      api.chunkGroup.add(mesh);
      entry.quadMesh = mesh;
    };

    const ensureChunkPointsMesh = (api: NonNullable<typeof sceneApiRef.current>, entry: SpatialChunkEntry) => {
      if (entry.pointsMesh || entry.range.glyphCount <= 0 || !api.sharedPointsMat) return;
      const data = sceneDataRef.current;
      const start = entry.range.glyphStart;
      const count = entry.range.glyphCount;
      const ptGeo = new THREE.BufferGeometry();
      ptGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(data.positions.subarray(start * 3, (start + count) * 3), 3),
      );
      ptGeo.setAttribute(
        'aScaleChar',
        new THREE.BufferAttribute(data.scaleChar.subarray(start * 2, (start + count) * 2), 2),
      );
      ptGeo.setAttribute(
        'aColor',
        new THREE.BufferAttribute(data.colorsU8.subarray(start * 3, (start + count) * 3), 3, true),
      );
      ptGeo.boundingSphere = entry.boundingSphere.clone();
      const pts = new THREE.Points(ptGeo, api.sharedPointsMat);
      pts.frustumCulled = true;
      pts.visible = false;
      api.chunkGroup.add(pts);
      entry.pointsMesh = pts;
    };

    const updateChunkLods = () => {
      const api = sceneApiRef.current;
      if (!api || api.chunks.length === 0) return;
      const camPos = api.camera.position;
      const data = sceneDataRef.current;
      const isSingleDetailScope =
        layoutModeRef.current === 'tensor-cube' ||
        lodScopeRef.current === 'exact-tensor' ||
        (api.chunks.length <= 2 && data.glyphCount <= 24_000);

      for (let i = 0; i < api.chunks.length; i++) {
        const entry = api.chunks[i];
        const dist = camPos.distanceTo(entry.boundingSphere.center);
        const nextTier = selectChunkLodTier({
          distanceToCenter: dist,
          chunkRadius: entry.boundingSphere.radius,
          chunkGlyphCount: entry.range.glyphCount,
          currentTier: entry.activeTier,
          forceDetailed: isSingleDetailScope,
        });

        if (nextTier === 'quads') {
          if (!entry.hydratedFloats && glyphModeRef.current !== 'float') {
            entry.hydratedFloats = true;
            const changed = hydrateBinary3DChunkFloats({
              chunk: entry.range,
              volumes: data.volumes,
              colorsU8: data.colorsU8,
              scaleChar: data.scaleChar,
              layoutMode: layoutModeRef.current,
              glyphMode: glyphModeRef.current,
              colorMode: colorModeRef.current,
              colormap: colormapRef.current,
              modifiedTensorNames: modifiedTensorNamesRef.current,
              selectedTensorName: selectedTensorNameRef.current,
              getResolvedRawBytes: getResolvedRawBytesRef.current,
              getResolvedFloats: getResolvedFloatsRef.current,
            });
            if (changed) {
              if (entry.quadMesh) {
                (entry.quadMesh.geometry.getAttribute('aColor') as THREE.BufferAttribute).needsUpdate = true;
                (entry.quadMesh.geometry.getAttribute('aScaleChar') as THREE.BufferAttribute).needsUpdate = true;
              }
              if (entry.pointsMesh) {
                (entry.pointsMesh.geometry.getAttribute('aColor') as THREE.BufferAttribute).needsUpdate = true;
                (entry.pointsMesh.geometry.getAttribute('aScaleChar') as THREE.BufferAttribute).needsUpdate = true;
              }
            }
          }
          ensureChunkQuadMesh(api, entry);
        } else if (nextTier === 'points') {
          ensureChunkPointsMesh(api, entry);
        }

        if (entry.activeTier !== nextTier) {
          entry.activeTier = nextTier;
          if (entry.quadMesh) entry.quadMesh.visible = nextTier === 'quads';
          if (entry.pointsMesh) entry.pointsMesh.visible = nextTier === 'points';
          entry.coarseMesh.visible = nextTier === 'proxy' && entry.range.glyphCount > 0;
        }
      }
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
      updateChunkLods();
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
      if (!api || api.proxyMeshes.length === 0) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(api.proxyMeshes, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) {
        const volStart = Number(hits[0].object.userData.volumeStart ?? 0);
        return volumesRef.current[volStart + hits[0].instanceId] ?? null;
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
      const ptMat = sceneApiRef.current?.sharedPointsMat;
      if (ptMat && ptMat.uniforms?.uPointScale) {
        ptMat.uniforms.uPointScale.value =
          renderer.domElement.height / (2.0 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)));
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
      labelAtlas,
      chunkGroup,
      chunks: [],
      proxyMeshes: [],
      sharedQuadBasePlane: null,
      sharedQuadMat: null,
      sharedPointsMat: null,
      sharedProxyGeo: null,
      sharedProxyMat: null,
      sharedCoarseMat: null,
      wireHighlight: null,
      conduitGroup,
      tickGroup,
      plateGroup,
      labelGroup,
      grid,
      plateInstancedMesh: null,
      plateRimLines: null,
      plateRimColors: null,
      plateEntries: [],
      labelAnchors: [],
      volumeByName: new Map(),
      volumeIndexByName: new Map(),
      appliedGlyphSlice: null,
      appliedCoarseHighlight: null,
      updateChunkLods,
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
        for (const chunk of curApi.chunks) {
          chunk.quadMesh?.geometry.dispose();
          chunk.pointsMesh?.geometry.dispose();
          chunk.proxyMesh.dispose();
          chunk.coarseMesh.dispose();
        }
        curApi.sharedQuadBasePlane?.dispose();
        curApi.sharedQuadMat?.dispose();
        curApi.sharedPointsMat?.dispose();
        curApi.sharedProxyGeo?.dispose();
        curApi.sharedProxyMat?.dispose();
        curApi.sharedCoarseMat?.dispose();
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
      labelAtlas.dispose();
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

  // 1. Base WebGL scene sync: rebuilds spatial chunks, ticks, and batched plates ONLY when sceneData changes
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { scene, atlasTex, chunkGroup, conduitGroup, tickGroup, plateGroup, grid, requestRender } = api;

    for (const chunk of api.chunks) {
      if (chunk.quadMesh) {
        chunkGroup.remove(chunk.quadMesh);
        chunk.quadMesh.geometry.dispose();
      }
      if (chunk.pointsMesh) {
        chunkGroup.remove(chunk.pointsMesh);
        chunk.pointsMesh.geometry.dispose();
      }
      chunkGroup.remove(chunk.proxyMesh);
      chunk.proxyMesh.dispose();
      chunkGroup.remove(chunk.coarseMesh);
      chunk.coarseMesh.dispose();
    }
    api.chunks = [];
    api.proxyMeshes = [];
    api.sharedQuadBasePlane?.dispose();
    api.sharedQuadBasePlane = null;
    api.sharedQuadMat?.dispose();
    api.sharedQuadMat = null;
    api.sharedPointsMat?.dispose();
    api.sharedPointsMat = null;
    api.sharedProxyGeo?.dispose();
    api.sharedProxyGeo = null;
    api.sharedProxyMat?.dispose();
    api.sharedProxyMat = null;
    api.sharedCoarseMat?.dispose();
    api.sharedCoarseMat = null;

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
    api.plateInstancedMesh = null;
    api.plateRimLines = null;
    api.plateRimColors = null;
    api.plateEntries = [];
    api.volumeByName = new Map();
    api.volumeIndexByName = new Map();
    api.appliedGlyphSlice = null;
    api.appliedCoarseHighlight = null;

    const bnd = sceneData.sceneBounds;
    api.camera.far = Math.max(260, bnd.radius * 9);
    api.camera.updateProjectionMatrix();
    api.controls.maxDistance = Math.max(80, bnd.radius * 4.5);
    grid.position.y = Math.min(
      bnd.minY - 2.4,
      layoutMode === 'tensor-cube' ? -4.6 * spread : -9.4 * spread,
    );

    // 1. Spatial layer chunks with computed bounding spheres, frustumCulled = true,
    //    and 3-tier camera-distance progressive LOD (coarse proxy bounds / point sprites / billboard quads).
    const fogStart = Math.max(24.0, bnd.radius * 1.4);
    const fogRange = Math.max(68.0, bnd.radius * 3.8);
    if (sceneData.glyphCount > 0) {
      const pointScale =
        api.renderer.domElement.height /
        (2.0 * Math.tan(THREE.MathUtils.degToRad(api.camera.fov * 0.5)));
      api.sharedQuadBasePlane = new THREE.PlaneGeometry(1, 1);
      api.sharedQuadMat = new THREE.ShaderMaterial({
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
      api.sharedPointsMat = new THREE.ShaderMaterial({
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
    }

    const missingPoints: number[] = [];
    for (const v of sceneData.volumes) {
      if (v.glyphCount !== 0) continue;
      const [x, y, z] = v.center;
      const [w, h, d] = v.size;
      const corners: number[][] = [];
      for (const a of [-1, 1]) for (const b of [-1, 1]) for (const c of [-1, 1]) corners.push([x + a * w / 2, y + b * h / 2, z + c * d / 2]);
      for (let i = 0; i < 8; i++) for (const j of [i ^ 1, i ^ 2, i ^ 4]) if (i < j) { missingPoints.push(...corners[i], ...corners[j]); }
    }
    if (missingPoints.length) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(missingPoints, 3));
      geometry.computeBoundingSphere();
      const material = new THREE.LineDashedMaterial({ color: 0x8798ac, dashSize: 0.12, gapSize: 0.1, transparent: true, opacity: 0.8 });
      const lines = new THREE.LineSegments(geometry, material);
      lines.computeLineDistances();
      lines.frustumCulled = true;
      tickGroup.add(lines);
    }

    const spatialChunks = buildSpatialChunks(sceneData.volumes, sceneData.positions, layoutMode, modelShape);
    const dummy = new THREE.Object3D();
    const tmpColor = new THREE.Color();

    if (spatialChunks.length > 0) {
      const proxyGeo = new THREE.BoxGeometry(1, 1, 1);
      const proxyMat = new THREE.MeshBasicMaterial({
        colorWrite: false,
        depthWrite: false,
        transparent: true,
        opacity: 0,
      });
      const coarseMat = new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
      });
      api.sharedProxyGeo = proxyGeo;
      api.sharedProxyMat = proxyMat;
      api.sharedCoarseMat = coarseMat;

      for (let cIdx = 0; cIdx < spatialChunks.length; cIdx++) {
        const range = spatialChunks[cIdx];
        const boundingSphere = new THREE.Sphere(
          new THREE.Vector3(range.center[0], range.center[1], range.center[2]),
          range.radius,
        );

        const proxyMesh = new THREE.InstancedMesh(proxyGeo, proxyMat, range.volumeCount);
        proxyMesh.userData.volumeStart = range.volumeStart;
        proxyMesh.frustumCulled = true;

        const coarseMesh = new THREE.InstancedMesh(proxyGeo, coarseMat, range.volumeCount);
        coarseMesh.frustumCulled = true;
        coarseMesh.visible = false;

        const coarseBaseColors: number[] = [];

        for (let localIdx = 0; localIdx < range.volumeCount; localIdx++) {
          const globalIdx = range.volumeStart + localIdx;
          const vol = sceneData.volumes[globalIdx];
          dummy.position.set(vol.center[0], vol.center[1], vol.center[2]);
          dummy.scale.set(vol.size[0], vol.size[1], vol.size[2]);
          dummy.updateMatrix();
          proxyMesh.setMatrixAt(localIdx, dummy.matrix);
          coarseMesh.setMatrixAt(localIdx, dummy.matrix);

          const baseHex = getCoarseVolumeColorHex(vol, modifiedTensorNamesRef.current.has(vol.tensor.name));
          coarseBaseColors.push(baseHex);
          tmpColor.setHex(baseHex);
          coarseMesh.setColorAt(localIdx, tmpColor);

          api.volumeByName.set(vol.tensor.name, vol);
          api.volumeIndexByName.set(vol.tensor.name, globalIdx);
        }

        proxyMesh.instanceMatrix.needsUpdate = true;
        proxyMesh.boundingSphere = boundingSphere.clone();
        coarseMesh.instanceMatrix.needsUpdate = true;
        if (coarseMesh.instanceColor) coarseMesh.instanceColor.needsUpdate = true;
        coarseMesh.boundingSphere = boundingSphere.clone();

        chunkGroup.add(proxyMesh);
        chunkGroup.add(coarseMesh);
        api.proxyMeshes.push(proxyMesh);
        api.chunks.push({
          range,
          boundingSphere,
          proxyMesh,
          coarseMesh,
          quadMesh: null,
          pointsMesh: null,
          activeTier: null,
          hydratedFloats: false,
          coarseBaseColors,
        });
      }
    }

    // 3. Delicate 3D CAD corner ticks uploaded directly from flat Float32Array (zero Vector3 allocations)
    if (sceneData.cornerTickPoints.length >= 6) {
      const tickGeo = new THREE.BufferGeometry();
      tickGeo.setAttribute('position', new THREE.BufferAttribute(sceneData.cornerTickPoints, 3));
      tickGeo.computeBoundingSphere();
      const tickMat = new THREE.LineBasicMaterial({
        color: 0x2b3e58,
        transparent: true,
        opacity: 0.55,
      });
      const tickLines = new THREE.LineSegments(tickGeo, tickMat);
      tickLines.frustumCulled = true;
      tickGroup.add(tickLines);
    }

    // 4. Reserved physical geometry guides (not computation or routing edges)
    if (sceneData.conduitPoints.length >= 2) {
      const flatConduit = new Float32Array(sceneData.conduitPoints.length * 3);
      for (let i = 0; i < sceneData.conduitPoints.length; i++) {
        const pt = sceneData.conduitPoints[i];
        flatConduit[i * 3] = pt[0];
        flatConduit[i * 3 + 1] = pt[1];
        flatConduit[i * 3 + 2] = pt[2];
      }
      const lineGeo = new THREE.BufferGeometry();
      lineGeo.setAttribute('position', new THREE.BufferAttribute(flatConduit, 3));
      lineGeo.computeBoundingSphere();
      const lineMat = new THREE.LineBasicMaterial({
        color: layoutMode === 'exploded' ? 0x253b56 : 0x1e334a,
        transparent: true,
        opacity: layoutMode === 'exploded' ? 0.65 : 0.75,
      });
      const conduitLines = new THREE.LineSegments(lineGeo, lineMat);
      conduitLines.frustumCulled = true;
      conduitGroup.add(conduitLines);
    }

    // 4B. Batched vertically stacked horizontal architectural plates in 'exploded' mode:
    //     1 InstancedMesh for all glass decks + 1 merged LineSegments for all perimeter rims (2 draw calls total).
    if (sceneData.plateFrames.length > 0) {
      const batched = createBatchedPlatesAndRims({
        specs: sceneData.plateFrames.map((pf) => ({
          y: pf.y,
          width: pf.width,
          depth: pf.depth,
          fillHex: pf.isHighlight ? 0x143a56 : 0x080f1c,
          rimHex: pf.isHighlight ? 0x22d3ee : pf.baseAccentHex,
          rimScale: pf.isHighlight ? 1.0 : 0.56,
        })),
        plateOpacity: 0.14,
        rimOpacity: 0.85,
        rimYOffset: 0.01,
        includeDividerZ: 0.35,
        polygonOffset: true,
        renderOrder: -2,
      });
      if (batched.plateMesh) {
        plateGroup.add(batched.plateMesh);
        api.plateInstancedMesh = batched.plateMesh;
      }
      plateGroup.add(batched.rimLines);
      api.plateRimLines = batched.rimLines;
      api.plateRimColors = batched.rimColors;
      api.plateEntries = sceneData.plateFrames.map((pf, index) => ({
        frame: pf,
        index,
        isHighlighted: pf.isHighlight,
      }));
    }

    api.updateChunkLods();
    requestRender();
  }, [sceneData, layoutMode, modelShape, spread]);

  // 2. Shared dynamic WebGL label atlas (1 draw call, 1 CanvasTexture, in-place contrast updates)
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { labelAtlas, requestRender } = api;

    const theme = getLabelAtlasTheme();
    const items: LabelAtlasItem[] = sceneData.labels.map((lbl) => {
      const isCentered = layoutMode === 'tensor-cube' || Boolean(lbl.scale);
      const worldWidth =
        layoutMode === 'tensor-cube' ? 9.4 : lbl.scale ? 5.6 * lbl.scale : 5.8;
      const worldHeight =
        layoutMode === 'tensor-cube' ? 1.38 : lbl.scale ? 0.85 * lbl.scale : 0.85;
      return {
        title: lbl.text,
        subtitle: lbl.subtext,
        position: lbl.position,
        worldWidth,
        worldHeight,
        isHighlight: Boolean(lbl.isHighlight),
        centered: isCentered,
      };
    });

    api.labelAnchors = sceneData.labels;
    labelAtlas.setLabels(items, theme);
    requestRender();
  }, [sceneData.labels, layoutMode, contrastRevision]);

  // 3. Lightweight selection sync: patches wireframe, batched plates, shared label atlas slots, and affected chunk glyph slices
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { scene, labelAtlas, requestRender } = api;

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
      // B. In-place BufferAttribute slice patch on ONLY the affected spatial chunk(s)
      const markChunkRangeDirty = (globalStart: number, count: number) => {
        if (count <= 0) return;
        const globalEnd = globalStart + count;
        for (const chunk of api.chunks) {
          const cStart = chunk.range.glyphStart;
          const cEnd = cStart + chunk.range.glyphCount;
          if (globalEnd <= cStart || globalStart >= cEnd) continue;
          const localStart = Math.max(0, globalStart - cStart);
          const localEnd = Math.min(chunk.range.glyphCount, globalEnd - cStart);
          const localCount = localEnd - localStart;
          if (localCount <= 0) continue;

          for (const obj of [chunk.quadMesh, chunk.pointsMesh]) {
            if (!obj) continue;
            const aColorAttr = obj.geometry.getAttribute('aColor') as THREE.BufferAttribute | undefined;
            const aScaleCharAttr = obj.geometry.getAttribute('aScaleChar') as THREE.BufferAttribute | undefined;
            if (aColorAttr && aScaleCharAttr) {
              aColorAttr.clearUpdateRanges();
              aScaleCharAttr.clearUpdateRanges();
              aColorAttr.addUpdateRange(localStart * 3, localCount * 3);
              aScaleCharAttr.addUpdateRange(localStart * 2, localCount * 2);
              aColorAttr.needsUpdate = true;
              aScaleCharAttr.needsUpdate = true;
            }
          }
        }
      };

      if (api.appliedGlyphSlice) {
        const restored = restoreBinary3DGlyphSelection(
          sceneData.colorsU8,
          sceneData.scaleChar,
          api.appliedGlyphSlice,
        );
        markChunkRangeDirty(restored.start, restored.count);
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
          markChunkRangeDirty(backup.glyphStart, backup.glyphCount);
        }
      }

      // B2. Update coarse proxy highlight for far-LOD chunks
      const coarseColor = new THREE.Color();
      if (api.appliedCoarseHighlight) {
        const prevChunk = api.chunks[api.appliedCoarseHighlight.chunkIdx];
        const prevLocal = api.appliedCoarseHighlight.localVolIdx;
        if (prevChunk && prevLocal < prevChunk.coarseBaseColors.length) {
          coarseColor.setHex(prevChunk.coarseBaseColors[prevLocal]);
          prevChunk.coarseMesh.setColorAt(prevLocal, coarseColor);
          if (prevChunk.coarseMesh.instanceColor) prevChunk.coarseMesh.instanceColor.needsUpdate = true;
        }
        api.appliedCoarseHighlight = null;
      }
      if (selectedVol) {
        const globalVolIdx = api.volumeIndexByName.get(selectedVol.tensor.name);
        if (globalVolIdx !== undefined) {
          for (let cIdx = 0; cIdx < api.chunks.length; cIdx++) {
            const chunk = api.chunks[cIdx];
            if (globalVolIdx >= chunk.range.volumeStart && globalVolIdx < chunk.range.volumeStart + chunk.range.volumeCount) {
              const localVolIdx = globalVolIdx - chunk.range.volumeStart;
              coarseColor.setHex(modifiedTensorNames.has(selectedVol.tensor.name) ? 0xf59e0b : 0x22d3ee);
              chunk.coarseMesh.setColorAt(localVolIdx, coarseColor);
              if (chunk.coarseMesh.instanceColor) chunk.coarseMesh.instanceColor.needsUpdate = true;
              api.appliedCoarseHighlight = { chunkIdx: cIdx, localVolIdx };
              break;
            }
          }
        }
      }

      // C. Patch ONLY changed exploded plate instance colors & merged rim vertex colors
      const selectedLayerTag = selectedVol?.layerTag ?? '';
      if (api.plateInstancedMesh && api.plateRimLines && api.plateRimColors) {
        let platesDirty = false;
        const pCol = new THREE.Color();
        const rCol = new THREE.Color();
        for (const entry of api.plateEntries) {
          const shouldHighlight = Boolean(selectedLayerTag) && entry.frame.layerTag === selectedLayerTag;
          if (entry.isHighlighted !== shouldHighlight) {
            entry.isHighlighted = shouldHighlight;
            pCol.setHex(shouldHighlight ? 0x143a56 : 0x080f1c);
            api.plateInstancedMesh.setColorAt(entry.index, pCol);

            writeRimColorSlice(
              api.plateRimColors,
              entry.index,
              PLATE_RIM_VERTICES_PER_FRAME,
              shouldHighlight ? 0x22d3ee : entry.frame.baseAccentHex,
              shouldHighlight ? 1.0 : 0.56,
              rCol,
            );
            platesDirty = true;
          }
        }
        if (platesDirty) {
          if (api.plateInstancedMesh.instanceColor) api.plateInstancedMesh.instanceColor.needsUpdate = true;
          const rimColorAttr = api.plateRimLines.geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
          if (rimColorAttr) rimColorAttr.needsUpdate = true;
        }
      }

      // D. Update ONLY changed slots in the shared label atlas (zero CanvasTexture allocations)
      const theme = getLabelAtlasTheme();
      const anchors = api.labelAnchors;
      labelAtlas.updateHighlights((idx) => {
        const anchor = anchors[idx];
        if (!anchor) return false;
        if (!anchor.layerTag && !anchor.tensorName) return Boolean(anchor.isHighlight);
        return anchor.tensorName
          ? anchor.tensorName === selectedTensorName
          : Boolean(selectedLayerTag) && anchor.layerTag === selectedLayerTag;
      }, theme);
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
