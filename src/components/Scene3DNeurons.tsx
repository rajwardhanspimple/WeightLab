import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  Binary,
  ChevronLeft,
  ChevronRight,
  Compass,
  Crosshair,
  GitBranch,
  Layers,
  RotateCcw,
  X,
} from 'lucide-react';
import { ColormapName } from '../core/colormaps';
import {
  buildNeuron3DSceneData,
  computeConnectedPath,
  EDGE_KIND_EXCITATORY,
  EDGE_KIND_INHIBITORY,
  EDGE_KIND_RESIDUAL,
  getNeuronMeta,
  NeuronConnectionFilter,
  NeuronLayoutMode,
  NeuronNode,
  NeuronSynapseScope,
  StoredAxisRef,
} from '../core/neuron3DLayout';
import { MODEL_3D_SHAPES, Model3DShape } from '../core/shape3D';
import { UnifiedModel,getMatrixDims } from '../core/types';
import { Accessible3DViewport } from './Accessible3DViewport';
import { EncodingLegend } from './EncodingLegend';
import { ResponsiveToolbar, ResponsiveToolbarItem } from './ResponsiveToolbar';
import { useAccessibleOrbitControls } from './useAccessibleOrbitControls';
import { VISUAL_ENCODING_TOKENS } from '../core/visualEncoding';

interface Scene3DNeuronsProps {
  model: UnifiedModel;
  selectedTensorName: string;
  modifiedTensorNames: Set<string>;
  colormap: ColormapName;
  editRevision: number;
  getResolvedFloats: (name: string) => Float32Array;
  getResolvedRawBytes:(name:string)=>Uint8Array;
  getResolvedDtype:(name:string)=>string;
  selectedOuterIndex:number;
  onSelectTensor: (name: string) => void;
  onSelectCell: (row: number, col: number, outerIndex:number) => void;
  onOpenTensor3DEditor: (name: string) => void;
}

const INSTANCED_SPHERE_THRESHOLD = 8_000;

// Analytical 3D lit-sphere GLSL shader: renders ALL 425,984+ exact neurons in ONE single draw call
// with crisp spherical shading, directional specular highlight, and zero truncation!
const EXACT_NEURON_POINT_VERT = /* glsl */ `
  attribute vec3 aColor;
  attribute float aRadius;
  uniform float uPixelRatio;
  uniform float uViewportHeight;
  varying vec3 vColor;
  varying float vDepth;

  void main() {
    vColor = aColor;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    float dist = max(1.2, -mvPos.z);
    vDepth = dist;
    // Perspective-correct pixel diameter for an analytical sphere of radius aRadius
    float pxSize = (aRadius * 2.0) * (uViewportHeight * 0.92 / dist) * uPixelRatio;
    gl_PointSize = clamp(pxSize, 1.75 * uPixelRatio, 24.0 * uPixelRatio);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const EXACT_NEURON_POINT_FRAG = /* glsl */ `
  uniform float uFogStart;
  uniform float uFogRange;
  varying vec3 vColor;
  varying float vDepth;

  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;

    // Analytical 3D hemisphere normal for realistic sphere lighting
    vec3 normal = vec3(p.x, -p.y, sqrt(max(0.0, 1.0 - r2)));
    vec3 keyDir = normalize(vec3(0.45, 0.65, 0.62));
    vec3 rimDir = normalize(vec3(-0.55, -0.25, 0.78));

    float diff = max(dot(normal, keyDir), 0.0);
    float spec = pow(max(dot(normal, normalize(keyDir + vec3(0.0, 0.0, 1.0))), 0.0), 18.0);
    float rim = pow(1.0 - max(normal.z, 0.0), 2.4) * max(dot(normal, rimDir), 0.0);

    vec3 lit = vColor * (0.38 + diff * 0.76) + vec3(0.85, 0.94, 1.0) * spec * 0.34 + vec3(0.22, 0.78, 0.96) * rim * 0.28;

    float fogFactor = clamp((vDepth - uFogStart) / uFogRange, 0.0, 0.42);
    vec3 bg = vec3(0.027, 0.035, 0.055);
    gl_FragColor = vec4(mix(lit, bg, fogFactor), 1.0);
  }
`;

function detectSoftwareWebGL(renderer: THREE.WebGLRenderer): boolean {
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (!ext) return false;
    const vendor = String(gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? '').toLowerCase();
    const rendererStr = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? '').toLowerCase();
    return /swiftshader|llvmpipe|softpipe|software|microsoft basic|mesa offscreen/.test(`${vendor} ${rendererStr}`);
  } catch {
    return false;
  }
}

function createTextLabelSprite(
  title: string,
  subtitle: string,
  isHighlight: boolean,
  maxAnisotropy: number,
  scaleFactor = 1.0,
): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 640;
  canvas.height = 112;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.font = '700 38px ui-monospace, "JetBrains Mono", Consolas, monospace';
    ctx.fillStyle = isHighlight ? '#22D3EE' : '#E2E8F0';
    ctx.fillText(title, 10, 36, canvas.width - 20);

    ctx.font = '600 24px ui-monospace, "JetBrains Mono", Consolas, monospace';
    ctx.fillStyle = isHighlight ? '#BAE6FD' : '#94A3B8';
    ctx.fillText(subtitle, 10, 78, canvas.width - 20);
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
  sprite.scale.set(5.8 * scaleFactor, 1.02 * scaleFactor, 1);
  return sprite;
}

function getCameraForNeurons(
  layoutMode: NeuronLayoutMode,
  preset: 'iso' | 'top' | 'side',
  bounds: { minY: number; maxY: number; radius: number; layerCount: number },
  modelShape: Model3DShape = 'stack',
): { pos: [number, number, number]; target: [number, number, number] } {
  const spanY = Math.max(12, bounds.maxY - bounds.minY);
  const centerY = (bounds.minY + bounds.maxY) * 0.5;

  if (modelShape !== 'stack') {
    const rad = Math.max(10.5, bounds.radius);
    if (modelShape === 'sphere' || modelShape === 'torus') {
      const dist = rad * 2.48;
      if (preset === 'top') return { pos: [0.01, centerY + dist * 1.15, 0.01], target: [0, centerY, 0] };
      if (preset === 'side') return { pos: [0, centerY + rad * 0.2, dist * 1.1], target: [0, centerY, 0] };
      return {
        pos: [dist * 0.68, centerY + dist * 0.45, dist * 0.84],
        target: [0, centerY, 0],
      };
    }
    const dist = Math.max(rad * 2.25, spanY * 1.24);
    if (preset === 'top') return { pos: [0.01, centerY + dist * 1.38, 0.01], target: [0, centerY, 0] };
    if (preset === 'side') return { pos: [0, centerY + 1.0, dist * 1.15], target: [0, centerY, 0] };
    return {
      pos: [dist * 0.72, centerY + dist * 0.34, dist * 0.94],
      target: [0, centerY, 0],
    };
  }

  const tallScale = layoutMode === 'exploded' ? Math.max(1.0, spanY / 21.0) : Math.max(1.0, spanY / 15.5);

  if (preset === 'top') {
    return { pos: [0.01, bounds.maxY + 22 * tallScale, 0.01], target: [-0.4, centerY, 0] };
  }
  if (preset === 'side') {
    return { pos: [-0.4, centerY + 1.2, 26.5 * tallScale], target: [-0.4, centerY, 0] };
  }
  if (layoutMode === 'exploded') {
    return {
      pos: [17.5 * tallScale, centerY + 11.2 * tallScale, 24.0 * tallScale],
      target: [-0.5, centerY, 0],
    };
  }
  return {
    pos: [16.2 * tallScale, centerY + 7.8 * tallScale, 22.0 * tallScale],
    target: [-0.5, centerY, 0],
  };
}

function getEdgeColorComponents(
  kindCode: number,
  normStrength: number,
  boost: number,
): [number, number, number] {
  if (kindCode === EDGE_KIND_RESIDUAL) {
    return [Math.min(1, 0.52 * boost), Math.min(1, 0.56 * boost), Math.min(1, 0.98 * boost)];
  }
  if (kindCode === EDGE_KIND_EXCITATORY) {
    return [
      Math.min(1, 0.12 * boost),
      Math.min(1, (0.76 + normStrength * 0.18) * boost),
      Math.min(1, (0.86 + normStrength * 0.12) * boost),
    ];
  }
  return [
    Math.min(1, (0.94 + normStrength * 0.06) * boost),
    Math.min(1, (0.56 - normStrength * 0.24) * boost),
    Math.min(1, (0.14 + normStrength * 0.24) * boost),
  ];
}

export const Scene3DNeurons: React.FC<Scene3DNeuronsProps> = ({
  model,
  selectedTensorName,
  modifiedTensorNames,
  colormap,
  editRevision,
  getResolvedFloats,
  getResolvedRawBytes,getResolvedDtype,selectedOuterIndex,
  onSelectTensor,
  onSelectCell,
  onOpenTensor3DEditor,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [layoutMode, setLayoutMode] = useState<NeuronLayoutMode>('stack');
  const [modelShape, setModelShape] = useState<Model3DShape>('stack');
  const [synapseScopeOverride, setSynapseScopeOverride] = useState<NeuronSynapseScope | undefined>(undefined);
  const [synapsePage, setSynapsePage] = useState<number>(0);
  const [connFilter, setConnFilter] = useState<NeuronConnectionFilter>('all');
  // Default 0% cutoff so ZERO exact synapses are hidden!
  const [weightCutoff, setWeightCutoff] = useState<number>(0);
  const [pulseActive, setPulseActive] = useState<boolean>(false);
  const [selectedAxis,setSelectedAxis]=useState<StoredAxisRef|null>(null);
  const [hoveredNeuron, setHoveredNeuron] = useState<NeuronNode | null>(null);
  const [dockExpanded, setDockExpanded] = useState<boolean>(true);
  const [contextLost, setContextLost] = useState<boolean>(false);
  const [canvasElement, setCanvasElement] = useState<HTMLCanvasElement | null>(null);

  const onSelectTensorRef = useRef(onSelectTensor);
  const onSelectCellRef = useRef(onSelectCell);
  onSelectTensorRef.current = onSelectTensor;
  onSelectCellRef.current = onSelectCell;

  // Reset per-model state when switching checkpoints
  useEffect(() => {
    setSelectedAxis(null);
    setHoveredNeuron(null);
    setSynapseScopeOverride(undefined);
    setSynapsePage(0);
  }, [model.id]);

  // Reset stored coefficient page when scope or focused neuron changes
  useEffect(() => {
    setSynapsePage(0);
  }, [synapseScopeOverride]);
  useEffect(()=>{if(synapseScopeOverride!=="exact-all")setSynapsePage(0);setSelectedAxis(prev=>prev&&(prev.tensorName!==selectedTensorName||prev.outerIndex!==selectedOuterIndex)?null:prev);},[selectedOuterIndex,selectedTensorName]);
  useEffect(()=>{if(synapseScopeOverride==="exact-neuron")setSynapsePage(0);},[selectedAxis,synapseScopeOverride]);

  // Build deterministic 100%-exact 3D neuron & zero-truncation synapse dataset
  const sceneData = useMemo(
    () =>
      buildNeuron3DSceneData({
        model,
        layoutMode,
        modelShape,
        synapseScope: synapseScopeOverride,
        synapsePage,
        focusedAxis:selectedAxis,selectedOuterIndex,
        getResolvedRawBytes,getResolvedDtype,
        selectedTensorName,
        modifiedTensorNames,
        colormap,
        getResolvedFloats,
      }),
    [
      model,
      layoutMode,
      modelShape,
      synapseScopeOverride,
      synapsePage,
      selectedAxis,selectedOuterIndex,getResolvedRawBytes,getResolvedDtype,
      selectedTensorName,
      modifiedTensorNames,
      colormap,
      editRevision,
      getResolvedFloats,
    ],
  );

  // Stable tensor/outer/axis identity, not a page-local numeric ID.
  const validSelectedId=useMemo(()=>{if(!selectedAxis)return null;for(const b of sceneData.banks){if(b.tensorName!==selectedAxis.tensorName||b.outerIndex!==selectedAxis.outerIndex||b.axis!==selectedAxis.axis)continue;const i=b.indices.indexOf(selectedAxis.index);if(i>=0)return b.startId+i;}return null;},[sceneData,selectedAxis]);

  // In 'exact-neuron' scope, automatically highlight the focused neuron even before first click
  const effectiveTraceId =
    validSelectedId ??
    (sceneData.effectiveSynapseScope === 'exact-neuron' ? sceneData.focusedNeuronId : null);

  const selectedNode = useMemo(
    () => (effectiveTraceId !== null ? getNeuronMeta(sceneData, effectiveTraceId) : null),
    [sceneData, effectiveTraceId],
  );

  const pathTrace = useMemo(
    () => computeConnectedPath(sceneData, effectiveTraceId),
    [sceneData, effectiveTraceId],
  );

  // Three.js persistent refs
  const threeRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    rootGroup: THREE.Group;
    neuronMesh: THREE.InstancedMesh | null;
    neuronPoints: THREE.Points | null;
    pulseMesh: THREE.InstancedMesh | null;
    pulseEdgeIndices: Int32Array;
    selectionRing: THREE.Mesh;
    maxAnisotropy: number;
    isSoftwareWebGL: boolean;
    requestRender: () => void;
    afterDraw?: (cb: () => void) => void;
  } | null>(null);

  const sceneDataRef = useRef(sceneData);
  sceneDataRef.current = sceneData;
  const layoutModeRef = useRef(layoutMode);
  layoutModeRef.current = layoutMode;
  const modelShapeRef = useRef(modelShape);
  modelShapeRef.current = modelShape;

  const selectNeuronAndSync=(id:number|null,coordinate?:{row:number;col:number;outer:number})=>{
    if(id===null){setSelectedAxis(null);return;}const n=getNeuronMeta(sceneDataRef.current,id);if(!n)return;setSelectedAxis({tensorName:n.tensorName,outerIndex:n.outerIndex,axis:n.axis,index:n.neuronIndex});onSelectTensorRef.current(n.tensorName);onSelectCellRef.current(coordinate?.row??n.rowIndex,coordinate?.col??n.colIndex,coordinate?.outer??n.outerIndex);
  };
  const clearSelection=()=>setSelectedAxis(null);

  // Pick a peak-activation neuron in the currently selected tensor (or middle block)
  const pickPeakNeuron = () => {
    const data = sceneDataRef.current;
    if (data.neuronCount === 0) return;
    const preferredBank =
      data.banks.find((b) => b.tensorName === selectedTensorName) ??
      data.banks[0];
    if (!preferredBank) return;

    let bestId = preferredBank.startId;
    let bestNorm = -1;
    const stride=1;
    for (let i = 0; i < preferredBank.count; i += stride) {
      const id = preferredBank.startId + i;
      if (data.neuronNorms[id] > bestNorm) {
        bestNorm = data.neuronNorms[id];
        bestId = id;
      }
    }
    selectNeuronAndSync(bestId);
  };

  // Mount WebGLRenderer once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    const isSoftware = detectSoftwareWebGL(renderer);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isSoftware ? 1 : 2));
    renderer.setSize(container.clientWidth || 800, container.clientHeight || 600);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.setClearColor(0x07090e, 1);

    const canvas = renderer.domElement;
    canvas.style.display = 'block';
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    container.innerHTML = '';
    container.appendChild(canvas);
    setCanvasElement(canvas);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x07090e);
    scene.fog = new THREE.FogExp2(0x07090e, 0.0085);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envTarget = pmrem.fromScene(roomEnv, 0.04);
    scene.environment = envTarget.texture;
    roomEnv.dispose();
    pmrem.dispose();

    const hemiLight = new THREE.HemisphereLight(0xcce4ff, 0x131b2b, 0.95);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff5e4, 1.35);
    keyLight.position.set(18, 28, 22);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.85);
    rimLight.position.set(-20, -10, -24);
    scene.add(rimLight);

    const camera = new THREE.PerspectiveCamera(
      40,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.1,
      620,
    );
    const initCam = getCameraForNeurons('stack', 'iso', sceneDataRef.current.sceneBounds, 'stack');
    camera.position.set(...initCam.pos);

    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = !isSoftware;
    controls.dampingFactor = 0.08;
    controls.minDistance = 1.6;
    controls.maxDistance = 320;
    controls.target.set(...initCam.target);
    controls.update();

    const rootGroup = new THREE.Group();
    scene.add(rootGroup);

    const ringGeo = new THREE.TorusGeometry(0.42, 0.045, 12, 32);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.96,
    });
    const selectionRing = new THREE.Mesh(ringGeo, ringMat);
    selectionRing.visible = false;
    scene.add(selectionRing);

    let renderPending = false;
    let rafId = 0;
    let timerId = 0;
    let disposed = false;

    const afterDraw = (cb: () => void) => {
      if (disposed) return;
      if (!isSoftware) {
        rafId = requestAnimationFrame(cb);
        return;
      }
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (typeof gl.fenceSync === 'function') {
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
        const poll = () => {
          if (disposed) {
            if (sync) gl.deleteSync(sync);
            return;
          }
          const status = sync ? gl.clientWaitSync(sync, 0, 0) : gl.ALREADY_SIGNALED;
          if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
            if (sync) gl.deleteSync(sync);
            timerId = window.setTimeout(cb, 16);
          } else {
            timerId = window.setTimeout(poll, 16);
          }
        };
        timerId = window.setTimeout(poll, 8);
      } else {
        timerId = window.setTimeout(cb, 32);
      }
    };

    const drawFrame = () => {
      renderPending = false;
      if (disposed) return;
      if (controls.enableDamping) controls.update();
      if (selectionRing.visible) {
        selectionRing.lookAt(camera.position);
      }
      renderer.render(scene, camera);
    };

    const requestRender = () => {
      if (disposed || renderPending) return;
      renderPending = true;
      rafId = requestAnimationFrame(drawFrame);
    };

    controls.addEventListener('change', requestRender);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onContextRestored = () => {
      setContextLost(false);
      requestRender();
    };
    canvas.addEventListener('webglcontextlost', onContextLost);
    canvas.addEventListener('webglcontextrestored', onContextRestored);

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos = { x: 0, y: 0 };
    let lastHoverTime = 0;

    // Supports BOTH InstancedMesh raycasting (<=8K neurons) AND fast exact ray-to-point picking (425K+ neurons!)
    const pickNeuron = (clientX: number, clientY: number, allowMassiveScan: boolean): number | null => {
      const state = threeRef.current;
      if (!state) return null;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);

      if (state.neuronMesh) {
        const hits = raycaster.intersectObject(state.neuronMesh, false);
        if (hits.length > 0 && hits[0].instanceId !== undefined) {
          return hits[0].instanceId;
        }
        return null;
      }

      if (!allowMassiveScan || !state.neuronPoints) return null;

      // Exact ray-distance scan over flat Float32Array (425K points in ~3ms on click!)
      const data = sceneDataRef.current;
      const pos = data.neuronPositions;
      const count = data.neuronCount;
      const ox = raycaster.ray.origin.x;
      const oy = raycaster.ray.origin.y;
      const oz = raycaster.ray.origin.z;
      const dx = raycaster.ray.direction.x;
      const dy = raycaster.ray.direction.y;
      const dz = raycaster.ray.direction.z;

      let bestId = -1;
      let bestMetric = Infinity;
      const tanTol = 0.016; // tight angular picking cone

      for (let i = 0; i < count; i++) {
        const p3 = i * 3;
        const vx = pos[p3] - ox;
        const vy = pos[p3 + 1] - oy;
        const vz = pos[p3 + 2] - oz;
        const t = vx * dx + vy * dy + vz * dz;
        if (t <= 0.5) continue;
        const px = vx - t * dx;
        const py = vy - t * dy;
        const pz = vz - t * dz;
        const perpSq = px * px + py * py + pz * pz;
        const maxR = t * tanTol;
        if (perpSq <= maxR * maxR) {
          const score = perpSq + t * 1e-4;
          if (score < bestMetric) {
            bestMetric = score;
            bestId = i;
          }
        }
      }
      return bestId >= 0 ? bestId : null;
    };

    const onPointerDown = (e: PointerEvent) => {
      downPos = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
      if (dist > 6) return;
      const hitId = pickNeuron(e.clientX, e.clientY, true);
      if (hitId !== null) {
        selectNeuronAndSync(hitId);
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastHoverTime < (isSoftware ? 95 : 42)) return;
      lastHoverTime = now;
      if (e.buttons !== 0) return;
      const hitId = pickNeuron(e.clientX, e.clientY, false);
      if (hitId !== null) {
        setHoveredNeuron(getNeuronMeta(sceneDataRef.current, hitId));
        canvas.style.cursor = 'pointer';
      } else {
        setHoveredNeuron(null);
        canvas.style.cursor = threeRef.current?.neuronPoints ? 'crosshair' : 'grab';
      }
    };

    const onPointerLeave = () => {
      setHoveredNeuron(null);
      canvas.style.cursor = 'grab';
    };

    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerleave', onPointerLeave);

    const resizeObserver = new ResizeObserver(() => {
      if (disposed) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w <= 0 || h <= 0) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      const pts = threeRef.current?.neuronPoints;
      if (pts) {
        const mat = pts.material as THREE.ShaderMaterial;
        if (mat.uniforms?.uViewportHeight) {
          mat.uniforms.uViewportHeight.value = h;
        }
      }
      requestRender();
    });
    resizeObserver.observe(container);

    threeRef.current = {
      renderer,
      scene,
      camera,
      controls,
      rootGroup,
      neuronMesh: null,
      neuronPoints: null,
      pulseMesh: null,
      pulseEdgeIndices: new Int32Array(0),
      selectionRing,
      maxAnisotropy: renderer.capabilities.getMaxAnisotropy(),
      isSoftwareWebGL: isSoftware,
      requestRender,
      afterDraw,
    };

    requestRender();

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      window.clearTimeout(timerId);
      resizeObserver.disconnect();
      controls.removeEventListener('change', requestRender);
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerleave', onPointerLeave);
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);
      controls.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      envTarget.dispose();
      scene.environment = null;
      renderer.dispose();
      setCanvasElement(null);
      threeRef.current = null;
    };
  }, []);

  // Re-frame camera cleanly when switching model, layout mode, or 3D shape
  useEffect(() => {
    const state = threeRef.current;
    if (!state) return;
    const cam = getCameraForNeurons(layoutMode, 'iso', sceneData.sceneBounds, modelShape);
    state.camera.position.set(...cam.pos);
    state.controls.target.set(...cam.target);
    state.controls.update();
    const spanY = Math.max(14, sceneData.sceneBounds.maxY - sceneData.sceneBounds.minY);
    const maxExtent = Math.max(spanY, sceneData.sceneBounds.radius * 2.2);
    state.camera.far = Math.max(480, maxExtent * 7);
    state.camera.updateProjectionMatrix();
    state.controls.maxDistance = Math.max(240, maxExtent * 4);
    state.scene.fog = new THREE.FogExp2(0x07090e, Math.min(0.01, 0.14 / maxExtent));
    state.requestRender();
  }, [model.id, layoutMode, modelShape, sceneData.sceneBounds.layerCount]);

  // Populate 100%-exact 3D neurons, zero-truncation synapses, decks, and labels
  useEffect(() => {
    const state = threeRef.current;
    if (!state) return;
    const { rootGroup, maxAnisotropy, selectionRing } = state;

    while (rootGroup.children.length > 0) {
      const child = rootGroup.children[0];
      rootGroup.remove(child);
      child.traverse((obj) => {
        const meshLike = obj as THREE.Mesh;
        if (meshLike.geometry) meshLike.geometry.dispose();
        const mat = meshLike.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mat)) {
          mat.forEach((m) => {
            const withMap = m as THREE.SpriteMaterial;
            if (withMap.map) withMap.map.dispose();
            m.dispose();
          });
        } else if (mat) {
          const withMap = mat as THREE.SpriteMaterial;
          if (withMap.map) withMap.map.dispose();
          mat.dispose();
        }
      });
    }
    state.neuronMesh = null;
    state.neuronPoints = null;
    state.pulseMesh = null;
    state.pulseEdgeIndices = new Int32Array(0);

    const {
      neuronCount,
      neuronPositions,
      neuronColors,
      neuronRadii,
      edgeCount,
      edgeFrom,
      edgeTo,
      edgeAbsNorm,
      edgeKind,
      decks,
      labels,
    } = sceneData;

    if (neuronCount === 0) {
      selectionRing.visible = false;
      state.requestRender();
      return;
    }

    const hasTrace = pathTrace !== null;

    // ---- 1. Dual-Engine 100%-Exact 3D Neuron Renderer ----
    if (neuronCount <= INSTANCED_SPHERE_THRESHOLD) {
      // Crisp PBR InstancedMesh spheres for <= 8,000 exact neurons (e.g. MicroLlama-4L: 1,728 exact neurons)
      const sphereGeo = new THREE.IcosahedronGeometry(1, state.isSoftwareWebGL ? 1 : 2);
      const sphereMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.28,
        metalness: 0.34,
      });
      const neuronMesh = new THREE.InstancedMesh(sphereGeo, sphereMat, neuronCount);
      const dummy = new THREE.Object3D();
      const color = new THREE.Color();

      for (let i = 0; i < neuronCount; i++) {
        const p3 = i * 3;
        let scale = neuronRadii[i];
        let r = neuronColors[p3];
        let g = neuronColors[p3 + 1];
        let b = neuronColors[p3 + 2];

        if (hasTrace) {
          if (i === pathTrace.selectedId) {
            scale *= 1.9;
            r = 1.0;
            g = 1.0;
            b = 1.0;
          } else if (pathTrace.directNeuronIds.has(i)) {
            scale *= 1.32;
            r = Math.min(1, r * 1.22 + 0.08);
            g = Math.min(1, g * 1.22 + 0.08);
            b = Math.min(1, b * 1.22 + 0.08);
          } else if (pathTrace.cascadeNeuronIds.has(i)) {
            scale *= 1.04;
            r *= 0.85;
            g *= 0.85;
            b *= 0.85;
          } else {
            scale *= 0.72;
            r *= 0.2;
            g *= 0.22;
            b *= 0.26;
          }
        }

        dummy.position.set(neuronPositions[p3], neuronPositions[p3 + 1], neuronPositions[p3 + 2]);
        dummy.scale.setScalar(scale);
        dummy.updateMatrix();
        neuronMesh.setMatrixAt(i, dummy.matrix);
        color.setRGB(r, g, b);
        neuronMesh.setColorAt(i, color);
      }
      neuronMesh.instanceMatrix.needsUpdate = true;
      if (neuronMesh.instanceColor) neuronMesh.instanceColor.needsUpdate = true;
      neuronMesh.computeBoundingSphere();
      rootGroup.add(neuronMesh);
      state.neuronMesh = neuronMesh;
    } else {
      // Custom Analytical 3D Lit-Sphere GLSL Shader: ALL 425,984+ exact neurons in ONE single draw call!
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(neuronPositions, 3));

      let renderColors = neuronColors;
      let renderRadii = neuronRadii;

      if (hasTrace) {
        renderColors = new Float32Array(neuronCount * 3);
        renderRadii = new Float32Array(neuronCount);
        for (let i = 0; i < neuronCount; i++) {
          const p3 = i * 3;
          let r = neuronColors[p3];
          let g = neuronColors[p3 + 1];
          let b = neuronColors[p3 + 2];
          let rad = neuronRadii[i];

          if (i === pathTrace.selectedId) {
            r = 1.0;
            g = 1.0;
            b = 1.0;
            rad *= 3.8;
          } else if (pathTrace.directNeuronIds.has(i)) {
            r = Math.min(1, r * 1.3 + 0.14);
            g = Math.min(1, g * 1.3 + 0.14);
            b = Math.min(1, b * 1.3 + 0.14);
            rad *= 1.55;
          } else {
            r *= 0.44;
            g *= 0.48;
            b *= 0.56;
            rad *= 0.85;
          }
          renderColors[p3] = r;
          renderColors[p3 + 1] = g;
          renderColors[p3 + 2] = b;
          renderRadii[i] = rad;
        }
      }

      geo.setAttribute('aColor', new THREE.BufferAttribute(renderColors, 3));
      geo.setAttribute('aRadius', new THREE.BufferAttribute(renderRadii, 1));

      const maxExtent = Math.max(24, sceneData.sceneBounds.maxY - sceneData.sceneBounds.minY, sceneData.sceneBounds.radius * 2.4);
      const ptsMat = new THREE.ShaderMaterial({
        uniforms: {
          uPixelRatio: { value: state.renderer.getPixelRatio() },
          uViewportHeight: { value: containerRef.current?.clientHeight || 700 },
          uFogStart: { value: maxExtent * 0.9 },
          uFogRange: { value: maxExtent * 2.8 },
        },
        vertexShader: EXACT_NEURON_POINT_VERT,
        fragmentShader: EXACT_NEURON_POINT_FRAG,
        transparent: false,
        depthWrite: true,
        depthTest: true,
      });

      const pts = new THREE.Points(geo, ptsMat);
      pts.frustumCulled = false;
      rootGroup.add(pts);
      state.neuronPoints = pts;
    }

    // Position selection halo
    if (selectedNode) {
      selectionRing.visible = true;
      selectionRing.position.set(...selectedNode.position);
      const ringScale = Math.max(0.7, selectedNode.radius * (neuronCount > INSTANCED_SPHERE_THRESHOLD ? 11.0 : 4.8));
      selectionRing.scale.setScalar(ringScale);
    } else {
      selectionRing.visible = false;
    }

    // ---- 2. Zero-Truncation Exact Synapses (Flat Pre-Sized Typed Arrays, Density-Calibrated NormalBlending) ----
    const effectiveCutoff = connFilter === 'strongest' ? Math.max(weightCutoff, 0.36) : weightCutoff;

    // Pass A: exact count for ambient & highlight buffers split by sign (solid nonnegative vs dashed negative)
    let ambientSolidCount = 0;
    let ambientDashedCount = 0;
    let highlightSolidCount = 0;
    let highlightDashedCount = 0;

    for (let i = 0; i < edgeCount; i++) {
      const kind = edgeKind[i];
      const norm = edgeAbsNorm[i];
      const isNeg = kind === EDGE_KIND_INHIBITORY;
      if (hasTrace) {
        if (pathTrace.directEdgeIndices.has(i)) {
          if (isNeg) highlightDashedCount++;
          else highlightSolidCount++;
        } else if (pathTrace.cascadeEdgeIndices.has(i)) {
          if (isNeg) ambientDashedCount++;
          else ambientSolidCount++;
        } else if (connFilter === 'all' && (norm >= effectiveCutoff || kind === EDGE_KIND_RESIDUAL)) {
          if (isNeg) ambientDashedCount++;
          else ambientSolidCount++;
        }
      } else {
        if (norm < effectiveCutoff && kind !== EDGE_KIND_RESIDUAL) continue;
        const isStrong = norm >= Math.max(0.42, effectiveCutoff + 0.16) || kind === EDGE_KIND_RESIDUAL;
        if (isStrong) {
          if (isNeg) highlightDashedCount++;
          else highlightSolidCount++;
        } else if (connFilter !== 'strongest') {
          if (isNeg) ambientDashedCount++;
          else ambientSolidCount++;
        }
      }
    }

    const ambientCount = ambientSolidCount + ambientDashedCount;
    const highlightCount = highlightSolidCount + highlightDashedCount;

    const ambientSolidPos = new Float32Array(ambientSolidCount * 6);
    const ambientSolidCol = new Float32Array(ambientSolidCount * 6);
    const ambientDashedPos = new Float32Array(ambientDashedCount * 6);
    const ambientDashedCol = new Float32Array(ambientDashedCount * 6);
    const highlightSolidPos = new Float32Array(highlightSolidCount * 6);
    const highlightSolidCol = new Float32Array(highlightSolidCount * 6);
    const highlightDashedPos = new Float32Array(highlightDashedCount * 6);
    const highlightDashedCol = new Float32Array(highlightDashedCount * 6);

    const pulseCap = 220;
    const pulseIndicesTmp = new Int32Array(pulseCap);
    let pulseCollected = 0;
    const pulseStride = Math.max(1, Math.floor(Math.max(1, highlightCount) / pulseCap));

    let aSolidCursor = 0;
    let aDashedCursor = 0;
    let hSolidCursor = 0;
    let hDashedCursor = 0;
    let hSeen = 0;

    const writeSegment = (
      posArr: Float32Array,
      colArr: Float32Array,
      cursor: number,
      ax: number,
      ay: number,
      az: number,
      bx: number,
      by: number,
      bz: number,
      cr: number,
      cg: number,
      cb: number,
    ) => {
      posArr[cursor] = ax;
      posArr[cursor + 1] = ay;
      posArr[cursor + 2] = az;
      posArr[cursor + 3] = bx;
      posArr[cursor + 4] = by;
      posArr[cursor + 5] = bz;
      colArr[cursor] = cr;
      colArr[cursor + 1] = cg;
      colArr[cursor + 2] = cb;
      colArr[cursor + 3] = cr;
      colArr[cursor + 4] = cg;
      colArr[cursor + 5] = cb;
      return cursor + 6;
    };

    for (let i = 0; i < edgeCount; i++) {
      const kind = edgeKind[i];
      const norm = edgeAbsNorm[i];
      const isNeg = kind === EDGE_KIND_INHIBITORY;
      const f3 = edgeFrom[i] * 3;
      const t3 = edgeTo[i] * 3;
      const ax = neuronPositions[f3];
      const ay = neuronPositions[f3 + 1];
      const az = neuronPositions[f3 + 2];
      const bx = neuronPositions[t3];
      const by = neuronPositions[t3 + 1];
      const bz = neuronPositions[t3 + 2];

      if (hasTrace) {
        if (pathTrace.directEdgeIndices.has(i)) {
          const [cr, cg, cb] = getEdgeColorComponents(kind, norm, 1.24);
          if (isNeg) {
            hDashedCursor = writeSegment(highlightDashedPos, highlightDashedCol, hDashedCursor, ax, ay, az, bx, by, bz, cr, cg, cb);
          } else {
            hSolidCursor = writeSegment(highlightSolidPos, highlightSolidCol, hSolidCursor, ax, ay, az, bx, by, bz, cr, cg, cb);
          }
          if (hSeen % pulseStride === 0 && pulseCollected < pulseCap) {
            pulseIndicesTmp[pulseCollected++] = i;
          }
          hSeen++;
        } else if (pathTrace.cascadeEdgeIndices.has(i)) {
          const [cr, cg, cb] = getEdgeColorComponents(kind, norm, 0.78);
          if (isNeg) {
            aDashedCursor = writeSegment(ambientDashedPos, ambientDashedCol, aDashedCursor, ax, ay, az, bx, by, bz, cr, cg, cb);
          } else {
            aSolidCursor = writeSegment(ambientSolidPos, ambientSolidCol, aSolidCursor, ax, ay, az, bx, by, bz, cr, cg, cb);
          }
        } else if (connFilter === 'all' && (norm >= effectiveCutoff || kind === EDGE_KIND_RESIDUAL)) {
          const isRes = kind === EDGE_KIND_RESIDUAL;
          const cr = isRes ? 0.32 : 0.14;
          const cg = isRes ? 0.36 : 0.2;
          const cb = isRes ? 0.68 : 0.3;
          if (isNeg) {
            aDashedCursor = writeSegment(ambientDashedPos, ambientDashedCol, aDashedCursor, ax, ay, az, bx, by, bz, cr, cg, cb);
          } else {
            aSolidCursor = writeSegment(ambientSolidPos, ambientSolidCol, aSolidCursor, ax, ay, az, bx, by, bz, cr, cg, cb);
          }
        }
      } else {
        if (norm < effectiveCutoff && kind !== EDGE_KIND_RESIDUAL) continue;
        const isStrong = norm >= Math.max(0.42, effectiveCutoff + 0.16) || kind === EDGE_KIND_RESIDUAL;
        if (isStrong) {
          const [cr, cg, cb] = getEdgeColorComponents(kind, norm, kind === EDGE_KIND_RESIDUAL ? 0.92 : 1.05);
          if (isNeg) {
            hDashedCursor = writeSegment(highlightDashedPos, highlightDashedCol, hDashedCursor, ax, ay, az, bx, by, bz, cr, cg, cb);
          } else {
            hSolidCursor = writeSegment(highlightSolidPos, highlightSolidCol, hSolidCursor, ax, ay, az, bx, by, bz, cr, cg, cb);
          }
          if (hSeen % pulseStride === 0 && pulseCollected < pulseCap) {
            pulseIndicesTmp[pulseCollected++] = i;
          }
          hSeen++;
        } else if (connFilter !== 'strongest') {
          const [cr, cg, cb] = getEdgeColorComponents(kind, norm, 0.72);
          if (isNeg) {
            aDashedCursor = writeSegment(ambientDashedPos, ambientDashedCol, aDashedCursor, ax, ay, az, bx, by, bz, cr, cg, cb);
          } else {
            aSolidCursor = writeSegment(ambientSolidPos, ambientSolidCol, aSolidCursor, ax, ay, az, bx, by, bz, cr, cg, cb);
          }
        }
      }
    }

    const negDash = VISUAL_ENCODING_TOKENS.negative_edge.dashArray;
    const dashSize = (negDash[0] ?? 6) * 0.08;
    const gapSize = (negDash[1] ?? 4) * 0.08;

    // Density-calibrated NormalBlending opacity prevents solid-white washout even with 176,320+ exact synapses!
    const ambientOpacity = hasTrace
      ? ambientCount > 50_000
        ? 0.025
        : ambientCount > 10_000
          ? 0.055
          : connFilter === 'selected'
            ? 0.32
            : 0.12
      : ambientCount > 80_000
        ? 0.032
        : ambientCount > 20_000
          ? 0.065
          : 0.14;

    if (ambientSolidCount > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(ambientSolidPos, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(ambientSolidCol, 3));
      const mat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: ambientOpacity,
        depthWrite: false,
      });
      rootGroup.add(new THREE.LineSegments(geo, mat));
    }

    if (ambientDashedCount > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(ambientDashedPos, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(ambientDashedCol, 3));
      const mat = new THREE.LineDashedMaterial({
        vertexColors: true,
        transparent: true,
        opacity: Math.min(1, ambientOpacity * 1.25),
        depthWrite: false,
        dashSize,
        gapSize,
      });
      const segs = new THREE.LineSegments(geo, mat);
      segs.computeLineDistances();
      rootGroup.add(segs);
    }

    const highlightOpacity = hasTrace
      ? highlightCount > 6_000
        ? 0.18
        : highlightCount > 1_200
          ? 0.36
          : highlightCount > 250
            ? 0.62
            : 0.92
      : highlightCount > 60_000
        ? 0.075
        : highlightCount > 15_000
          ? 0.15
          : 0.34;

    if (highlightSolidCount > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(highlightSolidPos, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(highlightSolidCol, 3));
      const mat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: highlightOpacity,
        depthWrite: false,
      });
      rootGroup.add(new THREE.LineSegments(geo, mat));
    }

    if (highlightDashedCount > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(highlightDashedPos, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(highlightDashedCol, 3));
      const mat = new THREE.LineDashedMaterial({
        vertexColors: true,
        transparent: true,
        opacity: Math.min(1, highlightOpacity * 1.15),
        depthWrite: false,
        dashSize,
        gapSize,
      });
      const segs = new THREE.LineSegments(geo, mat);
      segs.computeLineDistances();
      rootGroup.add(segs);
    }

    // ---- 3. Subtle Horizontal Layer Decks (Stack & Pyramid shapes) ----
    for (let i = 0; i < decks.length; i++) {
      const d = decks[i];
      const hw = d.width * 0.5;
      const hd = d.depth * 0.5;
      const y = d.y - 0.22;

      const framePts = new Float32Array([
        -hw, y, -hd, hw, y, -hd,
        hw, y, -hd, hw, y, hd,
        hw, y, hd, -hw, y, hd,
        -hw, y, hd, -hw, y, -hd,
      ]);
      const fGeo = new THREE.BufferGeometry();
      fGeo.setAttribute('position', new THREE.BufferAttribute(framePts, 3));
      const fMat = new THREE.LineBasicMaterial({
        color: d.isHighlight ? 0x22d3ee : d.accentHex,
        transparent: true,
        opacity: layoutMode === 'exploded' ? (d.isHighlight ? 0.65 : 0.34) : d.isHighlight ? 0.48 : 0.18,
        depthWrite: false,
      });
      rootGroup.add(new THREE.LineSegments(fGeo, fMat));

      if (layoutMode === 'exploded' || d.isHighlight) {
        const plateGeo = new THREE.PlaneGeometry(d.width, d.depth);
        plateGeo.rotateX(-Math.PI / 2);
        const plateMat = new THREE.MeshBasicMaterial({
          color: d.isHighlight ? 0x0e2a3a : 0x0f172a,
          transparent: true,
          opacity: layoutMode === 'exploded' ? 0.22 : 0.12,
          depthWrite: false,
          side: THREE.DoubleSide,
        });
        const plate = new THREE.Mesh(plateGeo, plateMat);
        plate.position.set(0, y - 0.02, 0);
        rootGroup.add(plate);
      }
    }

    // ---- 4. Crisp Transparent Text-Only Layer Margin Labels ----
    const spanY = Math.max(14, sceneData.sceneBounds.maxY - sceneData.sceneBounds.minY);
    const labelScale = Math.min(2.2, Math.max(1.0, spanY / 18.0));
    for (let i = 0; i < labels.length; i++) {
      const lb = labels[i];
      const sprite = createTextLabelSprite(lb.text, lb.subtext, lb.isHighlight, maxAnisotropy, labelScale);
      const xShift = modelShape === 'stack' ? -(labelScale - 1) * 1.4 : 0;
      sprite.position.set(lb.position[0] + xShift, lb.position[1], lb.position[2]);
      rootGroup.add(sprite);
    }

    // ---- 5. Signal Pulse Particles InstancedMesh (only when Pulse toggle is ON) ----
    if (pulseActive && pulseCollected > 0) {
      const pGeo = new THREE.SphereGeometry(0.085, 8, 6);
      const pMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
      const pMesh = new THREE.InstancedMesh(pGeo, pMat, pulseCollected);
      const pCol = new THREE.Color();
      const chosen = pulseIndicesTmp.subarray(0, pulseCollected);
      for (let i = 0; i < pulseCollected; i++) {
        const eIdx = chosen[i];
        const [cr, cg, cb] = getEdgeColorComponents(edgeKind[eIdx], edgeAbsNorm[eIdx], 1.45);
        pCol.setRGB(cr, cg, cb);
        pMesh.setColorAt(i, pCol);
      }
      if (pMesh.instanceColor) pMesh.instanceColor.needsUpdate = true;
      rootGroup.add(pMesh);
      state.pulseMesh = pMesh;
      state.pulseEdgeIndices = chosen;
    }

    state.requestRender();
  }, [sceneData, pathTrace, selectedNode, connFilter, weightCutoff, layoutMode, modelShape, pulseActive]);

  // Software-WebGL-safe Signal Pulse animation loop (runs ONLY while Pulse toggle is ON)
  useEffect(() => {
    const state = threeRef.current;
    if (!state || !pulseActive) return;

    let cancelled = false;
    const dummy = new THREE.Object3D();
    const afterDraw = state.afterDraw;
    let phase = 0;

    const tick = () => {
      if (cancelled) return;
      const cur = threeRef.current;
      if (!cur || !cur.pulseMesh || cur.pulseEdgeIndices.length === 0) return;

      phase = (phase + 0.018) % 1;
      const data = sceneDataRef.current;
      const pos = data.neuronPositions;
      const indices = cur.pulseEdgeIndices;

      for (let i = 0; i < indices.length; i++) {
        const eIdx = indices[i];
        const f3 = data.edgeFrom[eIdx] * 3;
        const t3 = data.edgeTo[eIdx] * 3;
        const t = (phase + ((i * 0.6180339) % 1)) % 1;
        dummy.position.set(
          pos[f3] + (pos[t3] - pos[f3]) * t,
          pos[f3 + 1] + (pos[t3 + 1] - pos[f3 + 1]) * t,
          pos[f3 + 2] + (pos[t3 + 2] - pos[f3 + 2]) * t,
        );
        const pulseScale = 0.65 + Math.sin(t * Math.PI) * 0.75;
        dummy.scale.setScalar(pulseScale);
        dummy.updateMatrix();
        cur.pulseMesh.setMatrixAt(i, dummy.matrix);
      }
      cur.pulseMesh.instanceMatrix.needsUpdate = true;
      if (cur.selectionRing.visible) {
        cur.selectionRing.lookAt(cur.camera.position);
      }
      cur.renderer.render(cur.scene, cur.camera);

      if (afterDraw) {
        afterDraw(tick);
      } else {
        requestAnimationFrame(tick);
      }
    };

    tick();

    return () => {
      cancelled = true;
    };
  }, [pulseActive, sceneData, pathTrace]);

  const setCameraPreset = (preset: 'iso' | 'top' | 'side' | 'focus') => {
    const state = threeRef.current;
    if (!state) return;
    if (preset === 'focus' && selectedNode) {
      const [x, y, z] = selectedNode.position;
      state.camera.position.set(x + 4.8, y + 2.4, z + 6.2);
      state.controls.target.set(x, y, z);
      state.controls.update();
      state.requestRender();
      return;
    }
    const cam = getCameraForNeurons(
      layoutMode,
      preset === 'focus' ? 'iso' : preset,
      sceneData.sceneBounds,
      modelShape,
    );
    state.camera.position.set(...cam.pos);
    state.controls.target.set(...cam.target);
    state.controls.update();
    state.requestRender();
  };

  const activeTensorName = selectedNode?.tensorName ?? selectedTensorName;
  const activeShapeLabel = MODEL_3D_SHAPES.find((s) => s.id === modelShape)?.label ?? 'Stack';
  const scopeBadge =
    sceneData.effectiveSynapseScope === 'exact-all'
      ? sceneData.totalSynapsePages > 1
        ? `ALL PAGE ${sceneData.synapsePage + 1}/${sceneData.totalSynapsePages}`
        : 'All stored matrix pages'
      : sceneData.effectiveSynapseScope === 'exact-layer'
        ? `Physical ${sceneData.activeLayerTag}`
        : sceneData.effectiveSynapseScope==="exact-matrix"?"Selected matrix slice":"Selected axis incident";

  // Shared readouts describe page data, not filtered links.
  const userCutoffPercent = Math.round(weightCutoff * 100);
  const viewSummary = `${layoutMode} layout, ${activeShapeLabel} shape, scope: ${scopeBadge}, filter: ${connFilter}, user magnitude cutoff: ${userCutoffPercent}%`;
  const pageLabel = `Page ${sceneData.synapsePage + 1}/${sceneData.totalSynapsePages}`;
  const finiteCount = sceneData.renderedSynapseCount.toLocaleString();
  const finiteLabel = `finite stored coefficient${sceneData.renderedSynapseCount === 1 ? '' : 's'} on page before display filters`;
  const pageEvidence = `${sceneData.pageObservedCoefficients.toLocaleString()} of ${sceneData.pageDeclaredCoefficients.toLocaleString()} positions observed, ${sceneData.pageMissingCoefficients.toLocaleString()} unavailable, ${sceneData.pageNonfiniteCoefficients.toLocaleString()} nonfinite omitted`;
  const pageAvailabilityNotice = !sceneData.pageDeclaredCoefficients
    ? 'No eligible stored matrix.'
    : sceneData.hasExactWeightData ? null
      : sceneData.pageMissingCoefficients
        ? sceneData.pageObservedCoefficients
          ? 'All observations nonfinite; other positions unavailable.'
          : 'Page coefficients unavailable; check storage and dtype.'
        : 'Fully observed; all coefficients nonfinite.';

  const [accessibleSummary, liveNeuronAnnouncement] = useMemo(() => {
    const bank = selectedNode && `${selectedNode.layerTag} ${selectedNode.bankLabel}`;
    const selDesc = selectedNode
      ? `${bank} ${selectedNode.axis} ${selectedNode.neuronIndex} in ${selectedNode.tensorName}` : 'none';
    const selText = selectedNode ? `${bank} #${selectedNode.neuronIndex}` : 'no neuron selected';
    return [
      `3D Stored Matrix Connectivity for ${model.fileName}. ${viewSummary}. ${sceneData.renderedNeuronCount.toLocaleString()} row/column axes. ${pageLabel}: ${finiteCount} ${finiteLabel}; ${pageEvidence}. Display filter and selected axis affect drawn links.${pageAvailabilityNotice ? ` ${pageAvailabilityNotice}` : ''} Selected axis: ${selDesc}. Arrow keys orbit; Shift plus Arrow keys pan; Plus or Minus zoom; Home or 0 reset; Left or Right Bracket step neurons; Enter or Space focus neuron; Escape moves focus to the camera toolbar.`,
      `${viewSummary}. ${selText}.`,
    ] as const;
  }, [model.fileName, viewSummary, sceneData, pageLabel, finiteCount, finiteLabel, pageEvidence,
    pageAvailabilityNotice, selectedNode]);

  const accessibleControls = useAccessibleOrbitControls({
    canvasElement,
    getController: () => {
      const state = threeRef.current;
      return state
        ? { camera: state.camera, controls: state.controls, requestRender: state.requestRender }
        : null;
    },
    label: `3D Stored Matrix Connectivity viewport for ${model.fileName}`,
    liveAnnouncement: liveNeuronAnnouncement,
    onResetView: () => setCameraPreset('iso'),
    onStepItem: (delta) => {
      const data = sceneDataRef.current;
      if (data.neuronCount === 0) return 'No neurons in current view';
      const cur = effectiveTraceId ?? -1;
      const nextId =
        cur < 0
          ? delta > 0
            ? 0
            : data.neuronCount - 1
          : (cur + delta + data.neuronCount) % data.neuronCount;
      selectNeuronAndSync(nextId);
      const meta = getNeuronMeta(data, nextId);
      return meta
        ? `Selected ${meta.layerTag} ${meta.bankLabel} #${meta.neuronIndex} (${nextId + 1} of ${data.neuronCount})`
        : `Selected neuron ${nextId + 1} of ${data.neuronCount}`;
    },
    onActivateItem: () => {
      if (selectedNode) {
        setCameraPreset('focus');
        return `Focused camera on ${selectedNode.layerTag} ${selectedNode.bankLabel} #${selectedNode.neuronIndex}`;
      }
      if (sceneDataRef.current.neuronCount > 0) {
        pickPeakNeuron();
        return 'Selected peak activation neuron';
      }
      return 'No neuron available to focus';
    },
  });

  return (
    <Accessible3DViewport
      summary={accessibleSummary}
      controlsApi={accessibleControls}
      dataTestId="scene-3d-neurons"
      canStepItems={sceneData.neuronCount > 0}
      canActivateItem={sceneData.neuronCount > 0}
      activateLabel="Focus"
      itemNoun="neuron"
    >
      {/* Isolated WebGL mount container */}
      <div ref={containerRef} className="absolute inset-0" />

      {/* Graceful WebGL Context Loss Fallback */}
      {contextLost && (
        <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#07090E]/95 text-xs font-mono text-[#94A3B8]">
          WebGL context suspended — restoring stored matrix graph…
        </div>
      )}

      {/* Top-Left Compact Exact Architecture Readout (Zero-Pill, Non-Occluding) */}
      <div className="pointer-events-none absolute top-3 left-3 z-10 px-3 py-2 rounded bg-[#0B0F17]/92 border border-border-subtle text-[11px] font-mono text-[#CBD5E1] max-w-[400px]">
        <div className="flex items-center justify-between gap-3">
          <span className="text-[#F8FAFC] font-semibold tracking-tight">
            STORED MATRIX CONNECTIVITY · {activeShapeLabel.toUpperCase()}
          </span>
          <span className={`whitespace-nowrap ${sceneData.hasExactWeightData ?'text-[#22D3EE]' : 'text-[#F59E0B]'}`}>
            {sceneData.hasExactWeightData?'OWN DECODED COEFFICIENTS':'NO FINITE OWN COEFFICIENTS'}
          </span>
        </div>
        <div className="mt-1 text-[10px] text-[#94A3B8] tabular-nums">
          <span className="text-[#E2E8F0]">
            {sceneData.renderedNeuronCount.toLocaleString()} / {sceneData.totalScopeNodes.toLocaleString()}
          </span>{' '}
          row/column axes (in scope)
          <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
          <span className="text-[#22D3EE]">
            {finiteCount}
          </span>{' '}
          {`${finiteLabel} · ${scopeBadge}`}
          {sceneData.pageDeclaredCoefficients !== sceneData.totalScopeSynapses &&
            ` · ${sceneData.totalScopeSynapses.toLocaleString()} positions declared in scope`}
        </div>
        <div className="text-[10px] text-[#94A3B8] truncate" title={activeTensorName} data-testid="active-matrix-scope">{sceneData.effectiveSynapseScope==="exact-all"?"Independent matrix pages":activeTensorName+" · outer "+selectedOuterIndex}</div>
        <div className="mt-1 text-[10px] text-[#94A3B8]" data-testid="stored-matrix-evidence">{pageLabel} · {pageEvidence}. Independent tensor slices; not execution or activation. GPU colors normalized; wide integer labels exact decimal.</div>
        {pageAvailabilityNotice && (
          <div className="mt-1 text-[10px] text-[#FDE68A] leading-snug" data-testid="stored-matrix-availability">
            {pageAvailabilityNotice}
          </div>
        )}
        <EncodingLegend
          compact
          ariaLabel="Synapse coefficient sign legend"
          items={['nonnegative_edge', 'negative_edge']}
          className="mt-1.5"
        />
      </div>

      {/* Top-Right Selected Neuron Circuit Inspector */}
      {selectedNode && pathTrace && (
        <div className="absolute top-3 right-3 z-10 w-[276px] rounded bg-[#0B0F17]/95 border border-border-subtle text-[11px] font-mono text-[#E2E8F0] shadow-xl">
          <div className="px-3 py-2 border-b border-border-subtle flex items-center justify-between gap-2">
            <div className="truncate">
              <div className="text-[#22D3EE] font-semibold truncate">
                {selectedNode.layerTag} · {selectedNode.bankLabel}
              </div>
              <div className="text-[10px] text-[#94A3B8] truncate tabular-nums">
                {selectedNode.axis} {selectedNode.neuronIndex.toLocaleString()} / {selectedNode.bankTotalNeurons.toLocaleString()} · outer {selectedNode.outerIndex}
              </div>
            </div>
            <button
              type="button"
              onClick={() => clearSelection()}
              aria-label="Clear selected neuron"
              className="p-1 rounded text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-[#141B29] cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="p-3 space-y-2.5">
            <div className="grid grid-cols-3 gap-1.5 text-[10px] tabular-nums">
              <div className="px-2 py-1 rounded bg-[#0E131D] border border-border-subtle">
                <div className="text-text-muted">PAGE RMS</div>
                <div className="text-[#F8FAFC] font-semibold">{selectedNode.inDegree+selectedNode.outDegree>0?selectedNode.activationNorm.toPrecision(5):"n/a"}</div>
              </div>
              <div className="px-2 py-1 rounded bg-[#0E131D] border border-border-subtle">
                <div className="text-text-muted">COLUMN LINKS</div>
                <div className="text-[#22D3EE] font-semibold">
                  {pathTrace.totalIncomingCount.toLocaleString()}
                </div>
              </div>
              <div className="px-2 py-1 rounded bg-[#0E131D] border border-border-subtle">
                <div className="text-text-muted">ROW LINKS</div>
                <div className="text-[#34D399] font-semibold">
                  {pathTrace.totalOutgoingCount.toLocaleString()}
                </div>
              </div>
            </div>

            <div className="text-[10px] text-[#94A3B8] truncate">
              Tensor: <span className="text-[#E2E8F0]">{selectedNode.tensorName} · outer {selectedNode.outerIndex} · {selectedNode.axis} {selectedNode.neuronIndex} · declared {selectedNode.declaredIncidentCount} incident positions</span>
            </div>

            {pathTrace.incomingEdges.length > 0 && (
              <div>
                <div className="text-[10px] text-text-muted uppercase tracking-wider mb-1 flex items-center gap-1">
                  <ArrowDownRight className="w-3 h-3 text-[#22D3EE]" />
                  <span>Strongest page column coefficients ({pathTrace.totalIncomingCount.toLocaleString()} total)</span>
                </div>
                <div className="space-y-1">
                  {pathTrace.incomingEdges.slice(0, 3).map((e) => {
                    const src = getNeuronMeta(sceneData, e.fromId);
                    if (!src) return null;
                    return (
                      <button
                        key={e.index}
                        type="button"
                        title={`${e.tensorName} [outer ${e.outerIndex}, row ${e.row}, col ${e.col}] = ${e.exactValue}${e.numericProjectionExact?"":" (visual magnitude approximated)"}`} onClick={() => selectNeuronAndSync(src.id,{row:e.row,col:e.col,outer:e.outerIndex})}
                        className="w-full px-2 py-1 rounded bg-[#0E131D] hover:bg-[#141B29] border border-control-border hover:border-control-border-hover flex items-center justify-between text-[10px] cursor-pointer transition-colors"
                      >
                        <span className="truncate text-[#CBD5E1]">
                          {src.layerTag} {src.bank.toUpperCase()} #{src.neuronIndex}
                        </span>
                        <span className={e.weight >= 0 ? 'text-[#22D3EE]' : 'text-[#F59E0B]'}>
                          <span title={e.exactValue}>{e.exactValue}</span>
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {pathTrace.outgoingEdges.length > 0 && (
              <div>
                <div className="text-[10px] text-text-muted uppercase tracking-wider mb-1 flex items-center gap-1">
                  <ArrowUpRight className="w-3 h-3 text-[#34D399]" />
                  <span>Strongest page row coefficients ({pathTrace.totalOutgoingCount.toLocaleString()} total)</span>
                </div>
                <div className="space-y-1">
                  {pathTrace.outgoingEdges.slice(0, 3).map((e) => {
                    const dst = getNeuronMeta(sceneData, e.toId);
                    if (!dst) return null;
                    return (
                      <button
                        key={e.index}
                        type="button"
                        title={`${e.tensorName} [outer ${e.outerIndex}, row ${e.row}, col ${e.col}] = ${e.exactValue}${e.numericProjectionExact?"":" (visual magnitude approximated)"}`} onClick={() => selectNeuronAndSync(dst.id,{row:e.row,col:e.col,outer:e.outerIndex})}
                        className="w-full px-2 py-1 rounded bg-[#0E131D] hover:bg-[#141B29] border border-control-border hover:border-control-border-hover flex items-center justify-between text-[10px] cursor-pointer transition-colors"
                      >
                        <span className="truncate text-[#CBD5E1]">
                          {dst.layerTag} {dst.bank.toUpperCase()} #{dst.neuronIndex}
                        </span>
                        <span className={e.weight >= 0 ? 'text-[#22D3EE]' : 'text-[#F59E0B]'}>
                          <span title={e.exactValue}>{e.exactValue}</span>
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="pt-1 flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setCameraPreset('focus')}
                className="flex-1 px-2 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[10px] text-[#E2E8F0] flex items-center justify-center gap-1 cursor-pointer"
              >
                <Crosshair className="w-3 h-3 text-[#22D3EE]" />
                <span>Focus</span>
              </button>
              <button
                type="button"
                onClick={() => onOpenTensor3DEditor(selectedNode.tensorName)}
                className="flex-1 px-2 py-1 rounded bg-[#06B6D4]/18 hover:bg-[#06B6D4]/28 border border-[#06B6D4]/50 text-[10px] text-[#22D3EE] flex items-center justify-center gap-1 cursor-pointer"
              >
                <Binary className="w-3 h-3" />
                <span>Edit 3D</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Hover Readout */}
      {hoveredNeuron && (
        <div className="pointer-events-none absolute bottom-14 left-3 z-10 px-2.5 py-1.5 rounded bg-[#0B0F17]/95 border border-[#06B6D4]/45 text-[11px] font-mono text-[#E2E8F0] tabular-nums">
          <span className="text-[#22D3EE] font-semibold">
            {hoveredNeuron.layerTag} · {hoveredNeuron.bankLabel} #{hoveredNeuron.neuronIndex.toLocaleString()}
          </span>
          <span className="mx-1.5 text-text-muted" aria-hidden="true">|</span>
          <span>Page RMS {hoveredNeuron.inDegree+hoveredNeuron.outDegree?hoveredNeuron.activationNorm.toPrecision(5):"n/a"} · outer {hoveredNeuron.outerIndex}</span>
          <span className="mx-1.5 text-text-muted" aria-hidden="true">|</span>
          <span>
            {hoveredNeuron.inDegree.toLocaleString()} in / {hoveredNeuron.outDegree.toLocaleString()} out
          </span>
          <span className="mx-1.5 text-text-muted" aria-hidden="true">|</span>
          <span className="text-[#94A3B8]">Click a stored row/column axis to inspect its visible incident coefficients</span>
        </div>
      )}

      {/* Compact Collapsible Bottom Control Dock (Zero Backdrop-Blur) */}
      <Scene3DNeuronsDock
        layoutMode={layoutMode}
        setLayoutMode={setLayoutMode}
        modelShape={modelShape}
        setModelShape={setModelShape}
        sceneData={sceneData}
        setSynapseScopeOverride={setSynapseScopeOverride}
        model={model}
        selectedTensorName={selectedTensorName}
        selectedOuterIndex={selectedOuterIndex}
        setSynapsePage={setSynapsePage}
        onSelectCell={onSelectCell}
        selectedAxis={selectedAxis}
        setSelectedAxis={setSelectedAxis}
        connFilter={connFilter}
        setConnFilter={setConnFilter}
        effectiveTraceId={effectiveTraceId}
        pickPeakNeuron={pickPeakNeuron}
        weightCutoff={weightCutoff}
        setWeightCutoff={setWeightCutoff}
        pulseActive={pulseActive}
        setPulseActive={setPulseActive}
        setCameraPreset={setCameraPreset}
        clearSelection={clearSelection}
        activeTensorName={activeTensorName}
        onOpenTensor3DEditor={onOpenTensor3DEditor}
        dockExpanded={dockExpanded}
        setDockExpanded={setDockExpanded}
      />
    </Accessible3DViewport>
  );
};

interface Scene3DNeuronsDockProps {
  layoutMode: NeuronLayoutMode;
  setLayoutMode: (m: NeuronLayoutMode) => void;
  modelShape: Model3DShape;
  setModelShape: (s: Model3DShape) => void;
  sceneData: ReturnType<typeof buildNeuron3DSceneData>;
  setSynapseScopeOverride: (s: NeuronSynapseScope) => void;
  model: UnifiedModel;
  selectedTensorName: string;
  selectedOuterIndex: number;
  setSynapsePage: React.Dispatch<React.SetStateAction<number>>;
  onSelectCell: (row: number, col: number, outerIndex: number) => void;
  selectedAxis: StoredAxisRef | null;
  setSelectedAxis: (a: StoredAxisRef | null) => void;
  connFilter: NeuronConnectionFilter;
  setConnFilter: (f: NeuronConnectionFilter) => void;
  effectiveTraceId: number | null;
  pickPeakNeuron: () => void;
  weightCutoff: number;
  setWeightCutoff: (v: number) => void;
  pulseActive: boolean;
  setPulseActive: React.Dispatch<React.SetStateAction<boolean>>;
  setCameraPreset: (p: 'iso' | 'top') => void;
  clearSelection: () => void;
  activeTensorName: string | null;
  onOpenTensor3DEditor: (name: string) => void;
  dockExpanded: boolean;
  setDockExpanded: (v: boolean) => void;
}

const Scene3DNeuronsDock: React.FC<Scene3DNeuronsDockProps> = ({
  layoutMode,
  setLayoutMode,
  modelShape,
  setModelShape,
  sceneData,
  setSynapseScopeOverride,
  model,
  selectedTensorName,
  selectedOuterIndex,
  setSynapsePage,
  onSelectCell,
  selectedAxis,
  setSelectedAxis,
  connFilter,
  setConnFilter,
  effectiveTraceId,
  pickPeakNeuron,
  weightCutoff,
  setWeightCutoff,
  pulseActive,
  setPulseActive,
  setCameraPreset,
  clearSelection,
  activeTensorName,
  onOpenTensor3DEditor,
  dockExpanded,
  setDockExpanded,
}) => {
  const dockOuterRef = useRef<HTMLDivElement>(null);

  const selectedTensor = useMemo(
    () => model.tensors.find((t) => t.name === selectedTensorName),
    [model.tensors, selectedTensorName],
  );
  const outerCount = selectedTensor
    ? getMatrixDims(selectedTensor.logicalShape).outerDims.reduce((a, b) => a * b, 1)
    : 1;
  const userCutoffPercent = Math.round(weightCutoff * 100);

  const dockItems = useMemo<ResponsiveToolbarItem[]>(() => {
    const items: ResponsiveToolbarItem[] = [
      {
        id: 'layout-mode',
        label: 'Layout mode',
        pinned: true,
        measureKey: `layout:${layoutMode}`,
        renderInline: () => (
          <div className="flex items-center rounded bg-[#111827] border border-border-subtle p-0.5 shrink-0">
            <button
              type="button"
              onClick={() => setLayoutMode('stack')}
              className={`px-1 py-0.5 rounded flex items-center gap-0.5 whitespace-nowrap cursor-pointer transition-colors ${
                layoutMode === 'stack'
                  ? 'bg-[#06B6D4]/20 text-[#22D3EE]'
                  : 'text-[#94A3B8] hover:text-[#F8FAFC]'
              }`}
            >
              <Layers className="w-2.5 h-2.5" />
              <span>Stack</span>
            </button>
            <button
              type="button"
              onClick={() => setLayoutMode('exploded')}
              className={`px-1 py-0.5 rounded whitespace-nowrap cursor-pointer transition-colors ${
                layoutMode === 'exploded'
                  ? 'bg-[#06B6D4]/20 text-[#22D3EE]'
                  : 'text-[#94A3B8] hover:text-[#F8FAFC]'
              }`}
            >
              Explode
            </button>
          </div>
        ),
        renderOverflow: ({ closeMenu }) => (
          <div className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-text-muted">
            <span>Layout</span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => {
                  setLayoutMode('stack');
                  closeMenu();
                }}
                className={`px-1.5 py-0.5 rounded cursor-pointer ${
                  layoutMode === 'stack' ? 'bg-[#06B6D4]/20 text-[#22D3EE]' : 'bg-[#07090E] text-[#CBD5E1]'
                }`}
              >
                Stack
              </button>
              <button
                type="button"
                onClick={() => {
                  setLayoutMode('exploded');
                  closeMenu();
                }}
                className={`px-1.5 py-0.5 rounded cursor-pointer ${
                  layoutMode === 'exploded' ? 'bg-[#06B6D4]/20 text-[#22D3EE]' : 'bg-[#07090E] text-[#CBD5E1]'
                }`}
              >
                Explode
              </button>
            </div>
          </div>
        ),
      },
      {
        id: 'model-shape',
        label: '3D neuron model shape',
        measureKey: `shape:${modelShape}`,
        renderInline: () => (
          <select
            aria-label="3D neuron model shape"
            title="Choose a visual shape; storage edges unchanged"
            value={modelShape}
            onChange={(e) => setModelShape(e.target.value as Model3DShape)}
            className="bg-[#111827] border border-control-border hover:border-control-border-hover rounded px-1 py-0.5 text-[10px] font-mono text-[#22D3EE] focus:border-[#06B6D4] shrink-0 cursor-pointer"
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
              aria-label="3D neuron model shape"
              value={modelShape}
              onChange={(e) => setModelShape(e.target.value as Model3DShape)}
              className="bg-[#111827] border border-control-border hover:border-control-border-hover rounded px-1 py-0.5 text-[10px] font-mono text-[#22D3EE] focus:border-[#06B6D4] shrink-0 cursor-pointer"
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
        id: 'synapse-scope',
        label: 'Stored coefficient scope',
        measureKey: `scope:${sceneData.effectiveSynapseScope}`,
        renderInline: () => (
          <select
            aria-label="Stored coefficient scope"
            title="Declared stored coefficient scopes and bounded pages"
            value={sceneData.effectiveSynapseScope}
            onChange={(e) => setSynapseScopeOverride(e.target.value as NeuronSynapseScope)}
            className="bg-[#111827] border border-control-border hover:border-control-border-hover rounded px-1 py-0.5 text-[10px] font-mono text-[#E2E8F0] focus:border-[#06B6D4] shrink-0 cursor-pointer"
          >
            <option value="exact-all">All matrix pages</option>
            <option value="exact-layer">Physical group</option>
            <option value="exact-matrix">Selected matrix</option>
            <option value="exact-neuron">Incident axis</option>
          </select>
        ),
        renderOverflow: () => (
          <label className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-[#94A3B8]">
            <span>Scope</span>
            <select
              aria-label="Stored coefficient scope"
              value={sceneData.effectiveSynapseScope}
              onChange={(e) => setSynapseScopeOverride(e.target.value as NeuronSynapseScope)}
              className="bg-[#111827] border border-control-border hover:border-control-border-hover rounded px-1 py-0.5 text-[10px] font-mono text-[#E2E8F0] focus:border-[#06B6D4] shrink-0 cursor-pointer"
            >
              <option value="exact-all">All matrix pages</option>
              <option value="exact-layer">Physical group</option>
              <option value="exact-matrix">Selected matrix</option>
              <option value="exact-neuron">Incident axis</option>
            </select>
          </label>
        ),
      },
    ];

    if (outerCount > 1) {
      items.push({
        id: 'outer-index',
        label: 'Stored matrix outer index',
        measureKey: `outer:${outerCount}:${selectedOuterIndex}`,
        renderInline: () => (
          <label className="flex items-center gap-1 shrink-0">
            Outer
            <input
              aria-label="Stored matrix outer index"
              type="number"
              min={0}
              max={outerCount - 1}
              value={Math.min(outerCount - 1, selectedOuterIndex)}
              onChange={(e) => {
                setSynapseScopeOverride('exact-matrix');
                setSynapsePage(0);
                onSelectCell(0, 0, Math.max(0, Math.min(outerCount - 1, Number(e.target.value) || 0)));
              }}
              className="w-16 bg-[#111827] border border-control-border hover:border-control-border-hover text-[#22D3EE] px-1 rounded"
            />
          </label>
        ),
        renderOverflow: () => (
          <label className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-text-muted">
            <span>Outer index</span>
            <input
              aria-label="Stored matrix outer index"
              type="number"
              min={0}
              max={outerCount - 1}
              value={Math.min(outerCount - 1, selectedOuterIndex)}
              onChange={(e) => {
                setSynapseScopeOverride('exact-matrix');
                setSynapsePage(0);
                onSelectCell(0, 0, Math.max(0, Math.min(outerCount - 1, Number(e.target.value) || 0)));
              }}
              className="w-16 bg-[#111827] border border-control-border hover:border-control-border-hover text-[#22D3EE] px-1 rounded"
            />
          </label>
        ),
      });
    }

    if (sceneData.effectiveSynapseScope === 'exact-neuron' && selectedTensor) {
      const d = getMatrixDims(selectedTensor.logicalShape);
      const axis = selectedAxis?.axis ?? 'row';
      const index = selectedAxis?.index ?? 0;
      const choose = (a: 'row' | 'column', n: number) => {
        const max = a === 'row' ? d.rows : d.cols;
        const idx = Math.max(0, Math.min(max - 1, Math.floor(n) || 0));
        setSelectedAxis({ tensorName: selectedTensor.name, outerIndex: selectedOuterIndex, axis: a, index: idx });
        onSelectCell(a === 'row' ? idx : 0, a === 'column' ? idx : 0, selectedOuterIndex);
      };
      items.push({
        id: 'incident-axis',
        label: 'Stored incident axis',
        measureKey: `axis:${axis}:${index}`,
        renderInline: () => (
          <div className="flex items-center gap-1 shrink-0">
            <select
              aria-label="Stored incident axis"
              value={axis}
              onChange={(e) => choose(e.target.value as 'row' | 'column', 0)}
              className="bg-[#111827] border border-border-subtle rounded text-[#22D3EE]"
            >
              <option value="row">Row</option>
              <option value="column">Column</option>
            </select>
            <input
              aria-label="Stored incident index"
              type="number"
              min={0}
              max={(axis === 'row' ? d.rows : d.cols) - 1}
              value={index}
              onChange={(e) => choose(axis, Number(e.target.value))}
              className="w-16 bg-[#111827] border border-border-subtle rounded text-[#22D3EE]"
            />
          </div>
        ),
        renderOverflow: () => (
          <div className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-text-muted">
            <span>Axis</span>
            <div className="flex items-center gap-1">
              <select
                aria-label="Stored incident axis"
                value={axis}
                onChange={(e) => choose(e.target.value as 'row' | 'column', 0)}
                className="bg-[#111827] border border-border-subtle rounded text-[#22D3EE]"
              >
                <option value="row">Row</option>
                <option value="column">Column</option>
              </select>
              <input
                aria-label="Stored incident index"
                type="number"
                min={0}
                max={(axis === 'row' ? d.rows : d.cols) - 1}
                value={index}
                onChange={(e) => choose(axis, Number(e.target.value))}
                className="w-16 bg-[#111827] border border-border-subtle rounded text-[#22D3EE]"
              />
            </div>
          </div>
        ),
      });
    }

    if (sceneData.totalSynapsePages > 1) {
      items.push({
        id: 'synapse-pages',
        label: 'Coefficient page',
        measureKey: `spage:${sceneData.synapsePage + 1}/${sceneData.totalSynapsePages}`,
        renderInline: () => (
          <div className="flex items-center gap-0.5 bg-[#111827] border border-border-subtle rounded px-0.5 py-0.5 shrink-0 tabular-nums">
            <button
              type="button"
              aria-label="Previous stored coefficient page"
              disabled={sceneData.synapsePage <= 0}
              onClick={() => setSynapsePage((p) => Math.max(0, p - 1))}
              className="p-0.5 text-[#94A3B8] hover:text-[#F8FAFC] disabled:opacity-30 cursor-pointer"
            >
              <ChevronLeft className="w-2.5 h-2.5" />
            </button>
            <span className="text-[#22D3EE]">
              {sceneData.synapsePage + 1}/{sceneData.totalSynapsePages}
            </span>
            <button
              type="button"
              aria-label="Next stored coefficient page"
              disabled={sceneData.synapsePage >= sceneData.totalSynapsePages - 1}
              onClick={() => setSynapsePage((p) => Math.min(sceneData.totalSynapsePages - 1, p + 1))}
              className="p-0.5 text-[#94A3B8] hover:text-[#F8FAFC] disabled:opacity-30 cursor-pointer"
            >
              <ChevronRight className="w-2.5 h-2.5" />
            </button>
          </div>
        ),
        renderOverflow: () => (
          <div className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono tabular-nums text-text-muted">
            <span>Page</span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                aria-label="Previous stored coefficient page"
                disabled={sceneData.synapsePage <= 0}
                onClick={() => setSynapsePage((p) => Math.max(0, p - 1))}
                className="p-1 rounded bg-[#07090E] border border-border-subtle text-[#E2E8F0] disabled:opacity-30 cursor-pointer"
              >
                <ChevronLeft className="w-3 h-3" />
              </button>
              <span className="text-[#22D3EE]">
                {sceneData.synapsePage + 1}/{sceneData.totalSynapsePages}
              </span>
              <button
                type="button"
                aria-label="Next stored coefficient page"
                disabled={sceneData.synapsePage >= sceneData.totalSynapsePages - 1}
                onClick={() => setSynapsePage((p) => Math.min(sceneData.totalSynapsePages - 1, p + 1))}
                className="p-1 rounded bg-[#07090E] border border-border-subtle text-[#E2E8F0] disabled:opacity-30 cursor-pointer"
              >
                <ChevronRight className="w-3 h-3" />
              </button>
            </div>
          </div>
        ),
      });
    }

    items.push(
      {
        id: 'conn-filter',
        label: 'Connection filter',
        measureKey: `filter:${connFilter}`,
        renderInline: () => (
          <div className="flex items-center rounded bg-[#111827] border border-border-subtle p-0.5 shrink-0">
            {(
              [
                { id: 'all', label: 'All' },
                { id: 'selected', label: 'Trace' },
                { id: 'strongest', label: 'Top' },
              ] as { id: NeuronConnectionFilter; label: string }[]
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => {
                  setConnFilter(opt.id);
                  if (opt.id === 'selected' && effectiveTraceId === null) {
                    pickPeakNeuron();
                  }
                }}
                className={`px-1 py-0.5 rounded whitespace-nowrap cursor-pointer transition-colors ${
                  connFilter === opt.id
                    ? 'bg-[#06B6D4]/20 text-[#22D3EE]'
                    : 'text-[#94A3B8] hover:text-[#F8FAFC]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        ),
        renderOverflow: () => (
          <div className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-text-muted">
            <span>Filter</span>
            <div className="flex items-center gap-1">
              {(
                [
                  { id: 'all', label: 'All' },
                  { id: 'selected', label: 'Trace' },
                  { id: 'strongest', label: 'Top' },
                ] as { id: NeuronConnectionFilter; label: string }[]
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => {
                    setConnFilter(opt.id);
                    if (opt.id === 'selected' && effectiveTraceId === null) {
                      pickPeakNeuron();
                    }
                  }}
                  className={`px-1.5 py-0.5 rounded cursor-pointer ${
                    connFilter === opt.id
                      ? 'bg-[#06B6D4]/20 text-[#22D3EE]'
                      : 'bg-[#07090E] text-[#CBD5E1]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        ),
      },
      {
        id: 'weight-cutoff',
        label: 'Magnitude threshold',
        measureKey: `cutoff:${userCutoffPercent}`,
        renderInline: () => (
          <label className="flex items-center gap-0.5 text-[10px] text-[#94A3B8] shrink-0 whitespace-nowrap tabular-nums">
            <span>≥{userCutoffPercent}%</span>
            <input
              type="range"
              min={0}
              max={0.75}
              step={0.05}
              value={weightCutoff}
              onChange={(e) => setWeightCutoff(parseFloat(e.target.value))}
              aria-label="Stored coefficient magnitude threshold"
              className="w-8 accent-[#22D3EE] cursor-pointer"
            />
          </label>
        ),
        renderOverflow: () => (
          <label className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-[#94A3B8] tabular-nums">
            <span>Threshold ≥{userCutoffPercent}%</span>
            <input
              type="range"
              min={0}
              max={0.75}
              step={0.05}
              value={weightCutoff}
              onChange={(e) => setWeightCutoff(parseFloat(e.target.value))}
              aria-label="Stored coefficient magnitude threshold"
              className="w-20 accent-[#22D3EE] cursor-pointer"
            />
          </label>
        ),
      },
      {
        id: 'highlight',
        label: 'Highlight',
        measureKey: `pulse:${pulseActive}`,
        renderInline: () => (
          <button
            type="button"
            onClick={() => setPulseActive((v) => !v)}
            className={`px-1 py-0.5 rounded border flex items-center gap-0.5 whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
              pulseActive
                ? 'bg-[#10B981]/20 border-[#10B981]/55 text-[#34D399]'
                : 'bg-[#111827] border-control-border hover:border-control-border-hover text-[#94A3B8] hover:text-[#F8FAFC]'
            }`}
            title="Decorative highlight moving along stored coefficient links; not signal propagation"
          >
            <Activity className="w-2.5 h-2.5" />
            <span>Highlight</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              setPulseActive((v) => !v);
              closeMenu();
            }}
            className={`w-full text-left px-2 py-1.5 rounded text-[11px] font-mono flex items-center gap-2 cursor-pointer ${
              pulseActive ? 'bg-[#10B981]/20 text-[#34D399]' : 'text-[#E2E8F0] hover:bg-[#141B29]'
            }`}
          >
            <Activity className="w-3 h-3" />
            <span>Highlight ({pulseActive ? 'On' : 'Off'})</span>
          </button>
        ),
      },
      {
        id: 'cam-iso',
        label: 'Iso',
        renderInline: () => (
          <button
            type="button"
            onClick={() => setCameraPreset('iso')}
            title="Isometric View"
            className="px-1 py-0.5 rounded bg-[#111827] hover:bg-[#1E293B] text-[#CBD5E1] flex items-center gap-0.5 cursor-pointer whitespace-nowrap"
          >
            <Compass className="w-2.5 h-2.5 text-[#22D3EE]" />
            <span>Iso</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              setCameraPreset('iso');
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded text-[11px] font-mono text-[#E2E8F0] hover:bg-[#141B29] flex items-center gap-2 cursor-pointer"
          >
            <Compass className="w-3 h-3 text-[#22D3EE]" />
            <span>Isometric View (Iso)</span>
          </button>
        ),
      },
      {
        id: 'cam-top',
        label: 'Top',
        renderInline: () => (
          <button
            type="button"
            onClick={() => setCameraPreset('top')}
            title="Top View"
            className="px-1 py-0.5 rounded bg-[#111827] hover:bg-[#1E293B] text-[#CBD5E1] cursor-pointer whitespace-nowrap"
          >
            Top
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              setCameraPreset('top');
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded text-[11px] font-mono text-[#E2E8F0] hover:bg-[#141B29] cursor-pointer"
          >
            Top View
          </button>
        ),
      },
      {
        id: 'cam-reset',
        label: 'Reset View',
        renderInline: () => (
          <button
            type="button"
            onClick={() => {
              clearSelection();
              setConnFilter('all');
              setWeightCutoff(0);
              setCameraPreset('iso');
            }}
            title="Reset View"
            aria-label="Reset view"
            className="p-0.5 rounded bg-[#111827] hover:bg-[#1E293B] text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer"
          >
            <RotateCcw className="w-2.5 h-2.5" aria-hidden="true" />
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              clearSelection();
              setConnFilter('all');
              setWeightCutoff(0);
              setCameraPreset('iso');
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded text-[11px] font-mono text-[#E2E8F0] hover:bg-[#141B29] flex items-center gap-2 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3 text-[#94A3B8]" aria-hidden="true" />
            <span>Reset View</span>
          </button>
        ),
      },
    );

    if (activeTensorName) {
      items.push({
        id: 'edit-3d',
        label: 'Edit 3D',
        measureKey: `edit3d:${activeTensorName}`,
        renderInline: () => (
          <button
            type="button"
            onClick={() => onOpenTensor3DEditor(activeTensorName)}
            className="px-1.5 py-0.5 rounded bg-[#F59E0B]/18 hover:bg-[#F59E0B]/28 border border-[#F59E0B]/55 text-[#FBBF24] flex items-center gap-0.5 font-semibold whitespace-nowrap cursor-pointer"
            title="Open actual selected tensor in 3D byte editor"
          >
            <Binary className="w-2.5 h-2.5" />
            <span>Edit 3D</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              onOpenTensor3DEditor(activeTensorName);
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded bg-[#F59E0B]/18 hover:bg-[#F59E0B]/28 border border-[#F59E0B]/55 text-[#FBBF24] flex items-center gap-2 text-[11px] font-mono font-semibold cursor-pointer"
          >
            <Binary className="w-3 h-3" />
            <span>Edit 3D</span>
          </button>
        ),
      });
    }

    return items;
  }, [
    activeTensorName,
    clearSelection,
    connFilter,
    effectiveTraceId,
    layoutMode,
    modelShape,
    onOpenTensor3DEditor,
    onSelectCell,
    outerCount,
    pickPeakNeuron,
    pulseActive,
    sceneData.effectiveSynapseScope,
    sceneData.synapsePage,
    sceneData.totalSynapsePages,
    selectedAxis,
    selectedOuterIndex,
    selectedTensor,
    setCameraPreset,
    setConnFilter,
    setLayoutMode,
    setModelShape,
    setPulseActive,
    setSelectedAxis,
    setSynapsePage,
    setSynapseScopeOverride,
    setWeightCutoff,
    userCutoffPercent,
    weightCutoff,
  ]);

  return (
    <div
      ref={dockOuterRef}
      className="absolute bottom-3 left-2 right-2 z-20 flex justify-center pointer-events-none"
    >
      {!dockExpanded ? (
        <button
          type="button"
          onClick={() => setDockExpanded(true)}
          className="pointer-events-auto px-3 py-1.5 rounded bg-[#0B0F17]/95 border border-control-border hover:border-[#06B6D4]/50 text-[11px] font-mono text-[#CBD5E1] flex items-center gap-1.5 cursor-pointer"
        >
          <GitBranch className="w-3.5 h-3.5 text-[#22D3EE]" />
          <span>Matrix controls</span>
        </button>
      ) : (
        <div className="pointer-events-auto max-w-full px-1.5 py-1 rounded bg-[#0B0F17]/95 border border-border-subtle flex items-center gap-1 text-[10px] font-mono text-[#CBD5E1] shadow-xl">
          <ResponsiveToolbar
            items={dockItems}
            gap={4}
            popoverPlacement="top"
            popoverAlign="right"
            moreLabel="More controls"
            moreTestId="scene3d-neurons-more"
            popoverTestId="scene3d-neurons-more-menu"
            measureContainerRef={dockOuterRef}
            reservedWidth={40}
            triggerClassName="px-1.5 py-0.5 text-[10px] font-mono"
          />
          <button
            type="button"
            onClick={() => setDockExpanded(false)}
            aria-label="Collapse neuron controls"
            title="Collapse controls"
            className="p-0.5 rounded text-text-muted hover:text-[#E2E8F0] shrink-0 cursor-pointer"
          >
            <X className="w-2.5 h-2.5" />
          </button>
        </div>
      )}
    </div>
  );
};
