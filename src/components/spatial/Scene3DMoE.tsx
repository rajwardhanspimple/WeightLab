import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  Binary,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Compass,
  Crosshair,
  ExternalLink,
  GitBranch,
  Layers,
  RotateCcw,
  X,
} from 'lucide-react';
import {
  buildMoE3DSceneData,
  buildMoERoutingLines,
  getExpertSliceByteRange,
  getMoESelectedScaleXZ,
  makeExpertIdKey,
  MoEArchitectureInfo,
  MoEColorMode,
  MoEExpertBinaryDiff,
  MoEExpertStatus,
  MoEHealthReport,
  MoELayoutMode,
  MoEProjectionKey,
  MoESharedRoleKey,
  resolveMoEProjectionTensor,
} from '../../engines/moe/moeEngine';
import type { TensorRecord } from '../../core/types';
import { physicalRoleLabel } from '../../core/storage/physicalMoEPreview';
import { formatBytes } from '../../core/visualization/colormaps';
import { Accessible3DViewport } from './Accessible3DViewport';
import { EncodingLegend } from '../a11y/EncodingLegend';
import { ResponsiveToolbar, ResponsiveToolbarItem } from '../ui/ResponsiveToolbar';
import { useAccessibleOrbitControls } from './useAccessibleOrbitControls';
import { VISUAL_ENCODING_TOKENS } from '../../core/visualization/visualEncoding';
import { createBoxEdgesGeometry, disposeGroupChildren } from '../../core/visualization/threeDispose';

interface Scene3DMoEProps {
  architecture: MoEArchitectureInfo;
  selectedLayer: number;
  selectedExpert: number;
  modifiedExperts: Map<string, MoEExpertStatus>;
  expertBinaryDiffs: Map<string, MoEExpertBinaryDiff>;
  healthReport: MoEHealthReport | null;
  colorMode: MoEColorMode;
  onColorModeChange: (mode: MoEColorMode) => void;
  editRevision: number;
  onSelectExpert: (layerIndex: number, expertIndex: number) => void;
  onOpenTensorInStudio?: (tensorName: string) => void;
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
 * Chamfered prism geometry for each MoE expert monolith so every one of the 6,144+ experts
 * catches directional highlights cleanly without harsh box silhouettes.
 */
function createExpertMonolithGeometry(): THREE.BufferGeometry {
  const r = 0.48;
  const bevel = 0.1;
  const shape = new THREE.Shape();
  shape.moveTo(-r + bevel, -r);
  shape.lineTo(r - bevel, -r);
  shape.lineTo(r, -r + bevel);
  shape.lineTo(r, r - bevel);
  shape.lineTo(r - bevel, r);
  shape.lineTo(-r + bevel, r);
  shape.lineTo(-r, r - bevel);
  shape.lineTo(-r, -r + bevel);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.92,
    bevelEnabled: true,
    bevelThickness: 0.04,
    bevelSize: 0.03,
    bevelSegments: 1,
    curveSegments: 1,
  });
  geo.rotateX(-Math.PI / 2);
  geo.center();
  return geo;
}

export function Scene3DMoE({
  architecture,
  selectedLayer,
  selectedExpert,
  modifiedExperts,
  expertBinaryDiffs,
  healthReport,
  colorMode,
  onColorModeChange,
  editRevision,
  onSelectExpert,
  onOpenTensorInStudio,
}: Scene3DMoEProps) {
  const [layoutMode, setLayoutMode] = useState<MoELayoutMode>('stack');
  const [showRoutingArcs, setShowRoutingArcs] = useState<boolean>(true);
  const [controlsExpanded, setControlsExpanded] = useState<boolean>(true);
  const [drilldown, setDrilldown] = useState<
    | { kind: 'routed'; layerIndex: number; expertIndex: number; proj: MoEProjectionKey }
    | { kind: 'shared'; layerIndex: number; role: MoESharedRoleKey; tensor: TensorRecord }
    | null
  >(null);
  const [drillBytes, setDrillBytes] = useState<{
    bytes: Uint8Array;
    tensorName: string;
    dtype: string;
    shape: number[];
    byteStart: number;
    byteLength: number;
  } | null>(null);
  const [drillLoading, setDrillLoading] = useState(false);
  const [hoveredExpert, setHoveredExpert] = useState<{
    layerIndex: number;
    expertIndex: number;
    score: number;
    rms: number;
    isTopK: boolean;
    status?: MoEExpertStatus;
    byteDiffPct?: number;
    healthScore?: number | null;
    healthGrade?: string;
  } | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const [canvasElement, setCanvasElement] = useState<HTMLCanvasElement | null>(null);

  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const onSelectExpertRef = useRef(onSelectExpert);
  useEffect(() => {
    onSelectExpertRef.current = onSelectExpert;
  }, [onSelectExpert]);

  const effectiveSelectedLayer = layoutMode === 'layer-focus' ? selectedLayer : -1;

  const sceneData = useMemo(
    () =>
      buildMoE3DSceneData(architecture, {
        layoutMode,
        colorMode,
        selectedLayer: effectiveSelectedLayer,
        selectedExpert: -1,
        showRoutingArcs: false,
        modifiedExperts,
        healthReport,
      }),
    [architecture, layoutMode, colorMode, effectiveSelectedLayer, modifiedExperts, healthReport, editRevision],
  );

  const sceneDataRef = useRef(sceneData);
  sceneDataRef.current = sceneData;

  const selectedLayerRef = useRef(selectedLayer);
  selectedLayerRef.current = selectedLayer;

  const selectedExpertRef = useRef(selectedExpert);
  selectedExpertRef.current = selectedExpert;

  const archRef = useRef(architecture);
  archRef.current = architecture;

  const modifiedRef = useRef(modifiedExperts);
  modifiedRef.current = modifiedExperts;

  const diffsRef = useRef(expertBinaryDiffs);
  diffsRef.current = expertBinaryDiffs;

  const healthRef = useRef(healthReport);
  healthRef.current = healthReport;

  // Imperative handles for updating scene meshes & camera without recreating WebGLRenderer
  const handlesRef = useRef<{
    renderer: THREE.WebGLRenderer;
    isSoftwareGl: boolean;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    dynamicGroup: THREE.Group;
    selectionGroup: THREE.Group;
    expertMesh: THREE.InstancedMesh | null;
    hubMesh: THREE.InstancedMesh | null;
    sharedPillarMesh: THREE.InstancedMesh | null;
    beaconMesh: THREE.InstancedMesh | null;
    appliedSelection: { expertIdx: number; hubIdx: number };
    requestRender: () => void;
    fitCamera: (mode: 'iso' | 'top' | 'focus') => void;
  } | null>(null);

  // Initialize Three.js WebGL context once per mount
  useEffect(() => {
    const mount = canvasMountRef.current;
    if (!mount) return;

    const width = Math.max(320, mount.clientWidth || 800);
    const height = Math.max(240, mount.clientHeight || 600);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    const isSoftwareGl = detectSoftwareWebGL(renderer);
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.96;
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.cursor = 'grab';
    mount.innerHTML = '';
    mount.appendChild(renderer.domElement);
    setCanvasElement(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#07090E');
    scene.fog = new THREE.FogExp2('#07090E', 0.0038);

    // Procedural studio PBR environment so metallic/specular monolith edges read clearly on all GPUs
    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envTarget = pmrem.fromScene(roomEnv, 0.04);
    roomEnv.dispose();
    scene.environment = envTarget.texture;
    scene.environmentIntensity = 0.38;

    const hemi = new THREE.HemisphereLight('#94A3B8', '#090D16', 0.45);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight('#FFF7ED', 1.25);
    keyLight.position.set(32, 52, 38);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight('#22D3EE', 0.52);
    rimLight.position.set(-34, 18, -28);
    scene.add(rimLight);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.2, 650);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.08;
    controls.maxDistance = 280;
    controls.minDistance = 2.5;
    controls.panSpeed = 0.9;
    controls.rotateSpeed = 0.75;

    const dynamicGroup = new THREE.Group();
    scene.add(dynamicGroup);

    const selectionGroup = new THREE.Group();
    scene.add(selectionGroup);

    let rafId: number | null = null;
    let disposed = false;

    const renderNow = () => {
      rafId = null;
      if (disposed) return;
      controls.update();
      renderer.render(scene, camera);
      if (isSoftwareGl) {
        const gl = renderer.getContext();
        gl.flush();
      }
    };

    const requestRender = () => {
      if (disposed) return;
      if (rafId === null) {
        rafId = window.requestAnimationFrame(renderNow);
      }
    };

    const fitCamera = (mode: 'iso' | 'top' | 'focus') => {
      const sd = sceneDataRef.current;
      const [cx, cy, cz] = sd.bounds.center;
      const spanX = Math.max(12, sd.bounds.max[0] - sd.bounds.min[0]);
      const spanY = Math.max(8, sd.bounds.max[1] - sd.bounds.min[1]);
      const spanZ = Math.max(10, sd.bounds.max[2] - sd.bounds.min[2]);
      const r = Math.max(12, sd.bounds.radius);
      const vFovRad = THREE.MathUtils.degToRad(camera.fov);
      const aspect = Math.max(0.6, camera.aspect || 1.35);
      const hFovRad = 2 * Math.atan(Math.tan(vFovRad * 0.5) * aspect);

      // Compute minimum distance so BOTH vertical tower height and horizontal footprint fit comfortably
      const distForY = (spanY * 0.68) / Math.tan(vFovRad * 0.5);
      const distForXZ = (Math.hypot(spanX, spanZ) * 0.54) / Math.tan(Math.min(vFovRad, hFovRad) * 0.5);
      const fitDist = Math.max(r * 2.15, distForY, distForXZ);

      if (mode === 'focus') {
        let fx = cx;
        let fy = cy;
        let fz = cz;
        const focusIdx = sd.expertInstanceLookup.get(
          makeExpertIdKey(selectedLayerRef.current, selectedExpertRef.current),
        );
        if (focusIdx !== undefined) {
          fx = sd.positions[focusIdx * 3];
          fy = sd.positions[focusIdx * 3 + 1];
          fz = sd.positions[focusIdx * 3 + 2];
        }
        const dist = sd.layoutMode === 'layer-focus' ? 11 : 13;
        controls.target.set(fx, fy, fz);
        camera.position.set(fx + dist * 0.75, fy + dist * 0.55, fz + dist * 0.85);
      } else if (mode === 'top') {
        controls.target.set(cx, cy, cz);
        camera.position.set(cx, cy + fitDist * 1.05, cz + 0.01);
      } else {
        controls.target.set(cx, cy, cz);
        if (sd.layoutMode === 'layer-focus') {
          camera.position.set(cx + r * 1.15, cy + r * 1.18, cz + r * 1.52);
        } else if (sd.layoutMode === 'cylinder') {
          camera.position.set(cx + fitDist * 0.66, cy + fitDist * 0.28, cz + fitDist * 0.72);
        } else {
          camera.position.set(cx + fitDist * 0.68, cy + fitDist * 0.24, cz + fitDist * 0.74);
        }
      }
      camera.lookAt(controls.target);
      controls.update();
      requestRender();
    };

    controls.addEventListener('change', requestRender);

    // ResizeObserver for crisp viewport fills
    const ro = new ResizeObserver(() => {
      if (disposed || !mount) return;
      const w = Math.max(320, mount.clientWidth);
      const h = Math.max(240, mount.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      requestRender();
    });
    ro.observe(mount);

    // Raycast picking & throttled hover readout
    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };
    let lastHoverTime = 0;

    const getHitInstance = (
      clientX: number,
      clientY: number,
    ): { kind: 'expert' | 'shared'; instanceId: number } | null => {
      const h = handlesRef.current;
      if (!h) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const targets: THREE.Object3D[] = [];
      if (h.sharedPillarMesh) targets.push(h.sharedPillarMesh);
      if (h.expertMesh) targets.push(h.expertMesh);
      if (targets.length === 0) return null;
      const hits = raycaster.intersectObjects(targets, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) {
        return {
          kind: hits[0].object === h.sharedPillarMesh ? 'shared' : 'expert',
          instanceId: hits[0].instanceId,
        };
      }
      return null;
    };

    const onPointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
      renderer.domElement.style.cursor = 'grabbing';
    };

    const onPointerUp = (e: PointerEvent) => {
      renderer.domElement.style.cursor = 'grab';
      const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      if (dist > 5) return; // Dragged orbit, not click
      const hit = getHitInstance(e.clientX, e.clientY);
      if (!hit) return;
      const sd = sceneDataRef.current;
      if (hit.kind === 'shared') {
        const layerIdx = sd.sharedPillarLayers[hit.instanceId];
        const role = sd.sharedPillarRoles[hit.instanceId];
        const tensor = sd.sharedPillarTensors[hit.instanceId];
        if (layerIdx !== undefined && role && tensor) {
          setDrilldown({ kind: 'shared', layerIndex: layerIdx, role, tensor });
        }
        return;
      }
      const layerIdx = sd.layerIndices[hit.instanceId];
      const expertIdx = sd.expertIndices[hit.instanceId];
      if (layerIdx !== undefined && expertIdx !== undefined) {
        onSelectExpertRef.current(layerIdx, expertIdx);
        setDrilldown((prev) => ({
          kind: 'routed',
          layerIndex: layerIdx,
          expertIndex: expertIdx,
          proj: prev?.kind === 'routed' ? prev.proj : 'gate',
        }));
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastHoverTime < (isSoftwareGl ? 140 : 48)) return;
      lastHoverTime = now;
      const hit = getHitInstance(e.clientX, e.clientY);
      if (hit === null) {
        renderer.domElement.style.cursor = 'grab';
        setHoveredExpert((prev) => (prev === null ? null : null));
        return;
      }
      renderer.domElement.style.cursor = 'pointer';
      if (hit.kind === 'shared') {
        setHoveredExpert(null);
        return;
      }
      const id = hit.instanceId;
      const sd = sceneDataRef.current;
      const layerIndex = sd.layerIndices[id];
      const expertIndex = sd.expertIndices[id];
      const layerRec = archRef.current.layers.find((l) => l.layerIndex === layerIndex);
      const score = layerRec?.routerScores[expertIndex] ?? 0;
      const rms = layerRec?.expertRms[expertIndex] ?? 0;
      const isTopK = sd.isActiveTopK[id] === 1;
      const idKey = makeExpertIdKey(layerIndex, expertIndex);
      const status = modifiedRef.current.get(idKey);
      const diff = diffsRef.current.get(idKey);
      const health = healthRef.current?.expertMap.get(idKey);
      setHoveredExpert({
        layerIndex,
        expertIndex,
        score,
        rms,
        isTopK,
        status,
        byteDiffPct: diff?.byteDiffPct,
        healthScore: health?.qualityScore,
        healthGrade: health?.grade,
      });
    };

    const onPointerLeave = () => {
      setHoveredExpert(null);
    };

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onContextRestored = () => {
      setContextLost(false);
      requestRender();
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerleave', onPointerLeave);
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    handlesRef.current = {
      renderer,
      isSoftwareGl,
      scene,
      camera,
      controls,
      dynamicGroup,
      selectionGroup,
      expertMesh: null,
      hubMesh: null,
      sharedPillarMesh: null,
      beaconMesh: null,
      appliedSelection: { expertIdx: -1, hubIdx: -1 },
      requestRender,
      fitCamera,
    };

    return () => {
      disposed = true;
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.removeEventListener('change', requestRender);
      controls.dispose();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerleave', onPointerLeave);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);

      disposeGroupChildren(dynamicGroup);
      disposeGroupChildren(selectionGroup);
      scene.environment = null;
      envTarget.dispose();
      pmrem.dispose();
      renderer.dispose();
      setCanvasElement(null);
      handlesRef.current = null;
    };
  }, []);

  // Track layout / model identity so we only auto-reframe camera on layout/model switch, not every click
  const lastCameraKeyRef = useRef<string>('');

  // 1. Base instanced MoE meshes: rebuilds expertMesh, hubMesh, and beaconMesh ONLY when base sceneData changes
  useEffect(() => {
    const h = handlesRef.current;
    if (!h) return;

    const { dynamicGroup } = h;
    // Dispose previous base children cleanly
    disposeGroupChildren(dynamicGroup);
    h.expertMesh = null;
    h.hubMesh = null;
    h.beaconMesh = null;
    h.appliedSelection = { expertIdx: -1, hubIdx: -1 };

    const count = sceneData.visibleExperts;
    const expertGeo =
      h.isSoftwareGl || count > 20_000
        ? new THREE.BoxGeometry(0.92, 0.92, 0.92)
        : createExpertMonolithGeometry();
    const expertMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.42,
      metalness: 0.16,
    });
    const expertMesh = new THREE.InstancedMesh(expertGeo, expertMat, Math.max(1, count));
    expertMesh.frustumCulled = false;

    const dummy = new THREE.Object3D();
    const color = new THREE.Color();

    // Group indices for non-color 3D silhouette caps & collar overlays
    type CapEntry = { x: number; y: number; z: number; sx: number; sy: number; sz: number };
    const capBuckets: Record<string, CapEntry[]> = {
      best: [],
      healthy: [],
      redundant: [],
      degrading: [],
      edited: [],
      pasted: [],
      cross_arch: [],
      ablated: [],
      topk: [],
    };

    for (let i = 0; i < count; i++) {
      const px = sceneData.positions[i * 3];
      const py = sceneData.positions[i * 3 + 1];
      const pz = sceneData.positions[i * 3 + 2];
      const sx = sceneData.scales[i * 3];
      const sy = sceneData.scales[i * 3 + 1];
      const sz = sceneData.scales[i * 3 + 2];

      dummy.position.set(px, py, pz);
      dummy.scale.set(sx, sy, sz);
      dummy.rotation.set(0, 0, 0);
      dummy.updateMatrix();
      expertMesh.setMatrixAt(i, dummy.matrix);

      color.setRGB(sceneData.colors[i * 3], sceneData.colors[i * 3 + 1], sceneData.colors[i * 3 + 2]);
      expertMesh.setColorAt(i, color);
      const layerIdx = sceneData.layerIndices[i];
      const expertIdx = sceneData.expertIndices[i];
      const idKey = makeExpertIdKey(layerIdx, expertIdx);
      const entry: CapEntry = { x: px, y: py, z: pz, sx, sy, sz };

      if (colorMode === 'health') {
        const grade = healthReport?.expertMap.get(idKey)?.grade;
        if (grade === 'best') capBuckets.best.push(entry);
        else if (grade === 'healthy') capBuckets.healthy.push(entry);
        else if (grade === 'redundant') capBuckets.redundant.push(entry);
        else if (grade === 'degrading') capBuckets.degrading.push(entry);
      } else {
        const mod = modifiedExperts.get(idKey);
        if (mod === 'edited') capBuckets.edited.push(entry);
        else if (mod === 'pasted') capBuckets.pasted.push(entry);
        else if (mod === 'cross_arch_mixed') capBuckets.cross_arch.push(entry);
        else if (mod === 'ablated') capBuckets.ablated.push(entry);
        else if (sceneData.isActiveTopK[i]) capBuckets.topk.push(entry);
      }
    }
    expertMesh.instanceMatrix.needsUpdate = true;
    if (expertMesh.instanceColor) expertMesh.instanceColor.needsUpdate = true;
    expertMesh.computeBoundingSphere();
    dynamicGroup.add(expertMesh);
    h.expertMesh = expertMesh;

    // Helper to add instanced non-color silhouette caps/collars for a category
    const addInstancedCue = (
      entries: CapEntry[],
      geo: THREE.BufferGeometry,
      hexColor: string,
      place: (e: CapEntry, obj: THREE.Object3D) => void,
    ) => {
      if (entries.length === 0) {
        geo.dispose();
        return;
      }
      const mat = new THREE.MeshStandardMaterial({
        color: hexColor,
        roughness: 0.3,
        metalness: 0.25,
      });
      const inst = new THREE.InstancedMesh(geo, mat, entries.length);
      inst.frustumCulled = false;
      for (let idx = 0; idx < entries.length; idx++) {
        place(entries[idx], dummy);
        dummy.updateMatrix();
        inst.setMatrixAt(idx, dummy.matrix);
      }
      inst.instanceMatrix.needsUpdate = true;
      inst.computeBoundingSphere();
      dynamicGroup.add(inst);
    };

    if (colorMode === 'health') {
      // Best Core: octahedral star/crown cap
      addInstancedCue(
        capBuckets.best,
        new THREE.OctahedronGeometry(0.28, 0),
        VISUAL_ENCODING_TOKENS.health_best.color,
        (e, obj) => {
          obj.position.set(e.x, e.y + e.sy * 0.5 + 0.16, e.z);
          obj.rotation.set(0, Math.PI / 4, 0);
          obj.scale.set(e.sx * 0.85, 0.9, e.sz * 0.85);
        },
      );
      // Healthy: smooth circular dome/cylinder cap
      addInstancedCue(
        capBuckets.healthy,
        new THREE.CylinderGeometry(0.26, 0.28, 0.14, 10),
        VISUAL_ENCODING_TOKENS.health_healthy.color,
        (e, obj) => {
          obj.position.set(e.x, e.y + e.sy * 0.5 + 0.08, e.z);
          obj.rotation.set(0, 0, 0);
          obj.scale.set(e.sx * 0.85, 1, e.sz * 0.85);
        },
      );
      // Redundant: 3-sided triangular wedge cap
      addInstancedCue(
        capBuckets.redundant,
        new THREE.ConeGeometry(0.32, 0.32, 3),
        VISUAL_ENCODING_TOKENS.health_redundant.color,
        (e, obj) => {
          obj.position.set(e.x, e.y + e.sy * 0.5 + 0.17, e.z);
          obj.rotation.set(0, 0, 0);
          obj.scale.set(e.sx * 0.9, 1, e.sz * 0.9);
        },
      );
      // Degrading: inverted spike + collar silhouette
      addInstancedCue(
        capBuckets.degrading,
        new THREE.ConeGeometry(0.28, 0.36, 4),
        VISUAL_ENCODING_TOKENS.health_degrading.color,
        (e, obj) => {
          obj.position.set(e.x, e.y + e.sy * 0.5 + 0.2, e.z);
          obj.rotation.set(Math.PI, Math.PI / 4, 0);
          obj.scale.set(e.sx * 0.9, 1, e.sz * 0.9);
        },
      );
    } else {
      // Top-K: triangular crown peak
      addInstancedCue(
        capBuckets.topk,
        new THREE.ConeGeometry(0.24, 0.26, 3),
        VISUAL_ENCODING_TOKENS.moe_topk.color,
        (e, obj) => {
          obj.position.set(e.x, e.y + e.sy * 0.5 + 0.14, e.z);
          obj.rotation.set(0, 0, 0);
          obj.scale.set(e.sx * 0.85, 1, e.sz * 0.85);
        },
      );
      // Edited: square bevel collar around monolith
      const editCollarGeo = new THREE.TorusGeometry(0.46, 0.06, 4, 4);
      editCollarGeo.rotateX(Math.PI / 2);
      editCollarGeo.rotateY(Math.PI / 4);
      addInstancedCue(
        capBuckets.edited,
        editCollarGeo,
        VISUAL_ENCODING_TOKENS.moe_edited.color,
        (e, obj) => {
          obj.position.set(e.x, e.y + e.sy * 0.35, e.z);
          obj.rotation.set(0, 0, 0);
          obj.scale.set(e.sx * 1.08, 1, e.sz * 1.08);
        },
      );
      // Pasted: circular ring collar
      const pastedCollarGeo = new THREE.TorusGeometry(0.45, 0.065, 6, 12);
      pastedCollarGeo.rotateX(Math.PI / 2);
      addInstancedCue(
        capBuckets.pasted,
        pastedCollarGeo,
        VISUAL_ENCODING_TOKENS.moe_pasted.color,
        (e, obj) => {
          obj.position.set(e.x, e.y + e.sy * 0.4, e.z);
          obj.rotation.set(0, 0, 0);
          obj.scale.set(e.sx * 1.08, 1, e.sz * 1.08);
        },
      );
      // Cross-Arch: diamond octahedral cap
      addInstancedCue(
        capBuckets.cross_arch,
        new THREE.OctahedronGeometry(0.28, 0),
        VISUAL_ENCODING_TOKENS.moe_cross_arch.color,
        (e, obj) => {
          obj.position.set(e.x, e.y + e.sy * 0.5 + 0.18, e.z);
          obj.rotation.set(0, Math.PI / 4, 0);
          obj.scale.set(e.sx * 0.9, 1.15, e.sz * 0.9);
        },
      );
      // Ablated: flat bar cap
      addInstancedCue(
        capBuckets.ablated,
        new THREE.BoxGeometry(0.76, 0.1, 0.18),
        VISUAL_ENCODING_TOKENS.moe_ablated.color,
        (e, obj) => {
          obj.position.set(e.x, e.y + e.sy * 0.5 + 0.08, e.z);
          obj.rotation.set(0, Math.PI / 4, 0);
          obj.scale.set(e.sx, 1, e.sz);
        },
      );
    }

    // Per-layer Router Gate Hubs (octahedral metallic gate nodes)
    const hubCount = sceneData.routerHubLayers.length;
    if (hubCount > 0) {
      const hubGeo = new THREE.OctahedronGeometry(layoutMode === 'layer-focus' ? 0.85 : 0.46, 0);
      const hubMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.22,
        metalness: 0.65,
        emissive: new THREE.Color('#0E3A4A'),
        emissiveIntensity: 0.45,
      });
      const hubMesh = new THREE.InstancedMesh(hubGeo, hubMat, hubCount);
      hubMesh.frustumCulled = false;

      color.set('#22D3EE');
      for (let hi = 0; hi < hubCount; hi++) {
        const hx = sceneData.routerHubPositions[hi * 3];
        const hy = sceneData.routerHubPositions[hi * 3 + 1];
        const hz = sceneData.routerHubPositions[hi * 3 + 2];
        dummy.position.set(hx, hy, hz);
        dummy.scale.set(1.0, 1.0, 1.0);
        dummy.rotation.set(0, Math.PI / 4, 0);
        dummy.updateMatrix();
        hubMesh.setMatrixAt(hi, dummy.matrix);
        hubMesh.setColorAt(hi, color);
      }
      hubMesh.instanceMatrix.needsUpdate = true;
      if (hubMesh.instanceColor) hubMesh.instanceColor.needsUpdate = true;
      hubMesh.computeBoundingSphere();
      dynamicGroup.add(hubMesh);
      h.hubMesh = hubMesh;
    }

    // Distinct central core pillars for always-active shared experts (slot === null)
    const sharedCount = sceneData.sharedPillarLayers.length;
    h.sharedPillarMesh = null;
    if (sharedCount > 0 && sceneData.sharedPillarPositions.length >= sharedCount * 3) {
      const pillarH = layoutMode === 'layer-focus' ? 1.85 : 1.05;
      const pillarGeo = new THREE.CylinderGeometry(
        layoutMode === 'layer-focus' ? 0.36 : 0.24,
        layoutMode === 'layer-focus' ? 0.42 : 0.28,
        pillarH,
        6,
      );
      const pillarMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.22,
        metalness: 0.55,
        emissive: new THREE.Color('#581c87'),
        emissiveIntensity: 0.5,
      });
      const sharedMesh = new THREE.InstancedMesh(pillarGeo, pillarMat, sharedCount);
      sharedMesh.frustumCulled = false;

      color.set('#C084FC');
      for (let si = 0; si < sharedCount; si++) {
        dummy.position.set(
          sceneData.sharedPillarPositions[si * 3],
          sceneData.sharedPillarPositions[si * 3 + 1],
          sceneData.sharedPillarPositions[si * 3 + 2],
        );
        dummy.scale.set(1, 1, 1);
        dummy.rotation.set(0, 0, 0);
        dummy.updateMatrix();
        sharedMesh.setMatrixAt(si, dummy.matrix);
        sharedMesh.setColorAt(si, color);
      }
      sharedMesh.instanceMatrix.needsUpdate = true;
      if (sharedMesh.instanceColor) sharedMesh.instanceColor.needsUpdate = true;
      sharedMesh.computeBoundingSphere();
      dynamicGroup.add(sharedMesh);
      h.sharedPillarMesh = sharedMesh;
    }

    // 3D Binary-Changed Delta Beacons floating directly above every expert modified vs. original model base
    const beaconCount = sceneData.changedExpertCount;
    if (beaconCount > 0 && sceneData.changedBeaconPositions.length >= beaconCount * 3) {
      const beaconGeo = new THREE.OctahedronGeometry(layoutMode === 'layer-focus' ? 0.34 : 0.24, 0);
      const beaconMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.18,
        metalness: 0.45,
        emissive: new THREE.Color('#4A1D96'),
        emissiveIntensity: 0.65,
      });
      const beaconMesh = new THREE.InstancedMesh(beaconGeo, beaconMat, beaconCount);
      beaconMesh.frustumCulled = false;

      for (let bi = 0; bi < beaconCount; bi++) {
        const bx = sceneData.changedBeaconPositions[bi * 3];
        const by = sceneData.changedBeaconPositions[bi * 3 + 1];
        const bz = sceneData.changedBeaconPositions[bi * 3 + 2];
        dummy.position.set(bx, by, bz);
        dummy.scale.set(1.0, 1.45, 1.0);
        dummy.rotation.set(0, Math.PI / 4, 0);
        dummy.updateMatrix();
        beaconMesh.setMatrixAt(bi, dummy.matrix);
        color.setRGB(
          sceneData.changedBeaconColors[bi * 3],
          sceneData.changedBeaconColors[bi * 3 + 1],
          sceneData.changedBeaconColors[bi * 3 + 2],
        );
        beaconMesh.setColorAt(bi, color);
      }
      beaconMesh.instanceMatrix.needsUpdate = true;
      if (beaconMesh.instanceColor) beaconMesh.instanceColor.needsUpdate = true;
      beaconMesh.computeBoundingSphere();
      dynamicGroup.add(beaconMesh);
      h.beaconMesh = beaconMesh;
    }

    const camKey = `${architecture.modelId}:${layoutMode}`;
    if (lastCameraKeyRef.current !== camKey) {
      lastCameraKeyRef.current = camKey;
      h.fitCamera('iso');
    } else {
      h.requestRender();
    }
  }, [sceneData, architecture.modelId, layoutMode, colorMode, healthReport, modifiedExperts]);

  // 2. Lightweight selection sync: updates only affected expert/hub instances and lightweight selectionGroup overlays
  useEffect(() => {
    const h = handlesRef.current;
    if (!h) return;

    const { expertMesh, hubMesh, selectionGroup, appliedSelection } = h;
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();

    const nextExpertIdx = sceneData.expertInstanceLookup.get(makeExpertIdKey(selectedLayer, selectedExpert)) ?? -1;
    const nextHubIdx = sceneData.layerHubLookup.get(selectedLayer) ?? -1;

    // A. Update ONLY previous and newly selected expert instances
    if (expertMesh) {
      let expertDirty = false;
      const prevIdx = appliedSelection.expertIdx;
      if (prevIdx >= 0 && prevIdx < sceneData.visibleExperts && prevIdx !== nextExpertIdx) {
        dummy.position.set(
          sceneData.positions[prevIdx * 3],
          sceneData.positions[prevIdx * 3 + 1],
          sceneData.positions[prevIdx * 3 + 2],
        );
        dummy.scale.set(
          sceneData.scales[prevIdx * 3],
          sceneData.scales[prevIdx * 3 + 1],
          sceneData.scales[prevIdx * 3 + 2],
        );
        dummy.rotation.set(0, 0, 0);
        dummy.updateMatrix();
        expertMesh.setMatrixAt(prevIdx, dummy.matrix);
        color.setRGB(
          sceneData.colors[prevIdx * 3],
          sceneData.colors[prevIdx * 3 + 1],
          sceneData.colors[prevIdx * 3 + 2],
        );
        expertMesh.setColorAt(prevIdx, color);
        expertDirty = true;
      }

      if (nextExpertIdx >= 0 && nextExpertIdx < sceneData.visibleExperts) {
        const px = sceneData.positions[nextExpertIdx * 3];
        const py = sceneData.positions[nextExpertIdx * 3 + 1];
        const pz = sceneData.positions[nextExpertIdx * 3 + 2];
        const baseSx = sceneData.scales[nextExpertIdx * 3];
        const sy = sceneData.scales[nextExpertIdx * 3 + 1];
        const selXZ = getMoESelectedScaleXZ(layoutMode, baseSx, sceneData.isActiveTopK[nextExpertIdx] === 1);

        dummy.position.set(px, py, pz);
        dummy.scale.set(selXZ, sy, selXZ);
        dummy.rotation.set(0, 0, 0);
        dummy.updateMatrix();
        expertMesh.setMatrixAt(nextExpertIdx, dummy.matrix);
        color.setRGB(0.16, 0.92, 1.0);
        expertMesh.setColorAt(nextExpertIdx, color);
        expertDirty = true;
      }

      if (expertDirty) {
        expertMesh.instanceMatrix.needsUpdate = true;
        if (expertMesh.instanceColor) expertMesh.instanceColor.needsUpdate = true;
      }
    }

    // B. Update ONLY previous and newly selected router hub instances
    if (hubMesh) {
      let hubDirty = false;
      const prevHubIdx = appliedSelection.hubIdx;
      const hubCount = sceneData.routerHubLayers.length;
      if (prevHubIdx >= 0 && prevHubIdx < hubCount && prevHubIdx !== nextHubIdx) {
        dummy.position.set(
          sceneData.routerHubPositions[prevHubIdx * 3],
          sceneData.routerHubPositions[prevHubIdx * 3 + 1],
          sceneData.routerHubPositions[prevHubIdx * 3 + 2],
        );
        dummy.scale.set(1.0, 1.0, 1.0);
        dummy.rotation.set(0, Math.PI / 4, 0);
        dummy.updateMatrix();
        hubMesh.setMatrixAt(prevHubIdx, dummy.matrix);
        color.set('#22D3EE');
        hubMesh.setColorAt(prevHubIdx, color);
        hubDirty = true;
      }

      if (nextHubIdx >= 0 && nextHubIdx < hubCount) {
        dummy.position.set(
          sceneData.routerHubPositions[nextHubIdx * 3],
          sceneData.routerHubPositions[nextHubIdx * 3 + 1],
          sceneData.routerHubPositions[nextHubIdx * 3 + 2],
        );
        dummy.scale.set(1.45, 1.45, 1.45);
        dummy.rotation.set(0, Math.PI / 4, 0);
        dummy.updateMatrix();
        hubMesh.setMatrixAt(nextHubIdx, dummy.matrix);
        color.set('#F59E0B');
        hubMesh.setColorAt(nextHubIdx, color);
        hubDirty = true;
      }

      if (hubDirty) {
        hubMesh.instanceMatrix.needsUpdate = true;
        if (hubMesh.instanceColor) hubMesh.instanceColor.needsUpdate = true;
      }
    }

    h.appliedSelection = { expertIdx: nextExpertIdx, hubIdx: nextHubIdx };

    // C. Dispose and rebuild ONLY lightweight selectionGroup overlays (routing arcs, wireframe halo, layer guide plate)
    disposeGroupChildren(selectionGroup);

    // Active Top-K Routing Pathway Arcs
    const routing = buildMoERoutingLines(sceneData, selectedLayer, selectedExpert, showRoutingArcs);
    if (routing.positions.length > 0) {
      const lineGeo = new THREE.BufferGeometry();
      lineGeo.setAttribute('position', new THREE.BufferAttribute(routing.positions, 3));
      lineGeo.setAttribute('color', new THREE.BufferAttribute(routing.colors, 3));
      const lineMat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: layoutMode === 'layer-focus' ? 0.82 : 0.62,
      });
      const lines = new THREE.LineSegments(lineGeo, lineMat);
      lines.frustumCulled = false;
      selectionGroup.add(lines);
    }

    // Selected Expert Wireframe Halo
    if (nextExpertIdx >= 0 && nextExpertIdx < sceneData.visibleExperts) {
      const px = sceneData.positions[nextExpertIdx * 3];
      const py = sceneData.positions[nextExpertIdx * 3 + 1];
      const pz = sceneData.positions[nextExpertIdx * 3 + 2];
      const baseSx = sceneData.scales[nextExpertIdx * 3];
      const sy = sceneData.scales[nextExpertIdx * 3 + 1];
      const selXZ = getMoESelectedScaleXZ(layoutMode, baseSx, sceneData.isActiveTopK[nextExpertIdx] === 1);

      const selEdges = createBoxEdgesGeometry(selXZ * 1.24, sy * 1.18 + 0.14, selXZ * 1.24);
      const selMat = new THREE.LineBasicMaterial({ color: '#22D3EE' });
      const selFrame = new THREE.LineSegments(selEdges, selMat);
      selFrame.position.set(px, py, pz);
      selectionGroup.add(selFrame);
    }

    // Selected Layer Spatial Guide Plate / Ring
    const selectedLayerY = sceneData.layerBaseY.get(selectedLayer) ?? null;
    if (selectedLayerY !== null) {
      if (layoutMode === 'cylinder') {
        const outerR = Math.max(14.3, (sceneData.bounds.max[0] - sceneData.bounds.min[0]) * 0.52);
        const ringGeo = new THREE.RingGeometry(outerR * 0.7, outerR, 64);
        ringGeo.rotateX(-Math.PI / 2);
        const ringMat = new THREE.MeshBasicMaterial({
          color: '#06B6D4',
          transparent: true,
          opacity: 0.08,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.position.set(0, selectedLayerY - 0.04, 0);
        selectionGroup.add(ring);
      } else if (layoutMode === 'stack') {
        const plateW = Math.max(24, sceneData.bounds.max[0] - sceneData.bounds.min[0] + 2);
        const plateD = Math.max(11.5, sceneData.bounds.max[2] - sceneData.bounds.min[2] + 2);
        const plateGeo = new THREE.PlaneGeometry(plateW, plateD);
        plateGeo.rotateX(-Math.PI / 2);
        const plateMat = new THREE.MeshBasicMaterial({
          color: '#06B6D4',
          transparent: true,
          opacity: 0.06,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const plate = new THREE.Mesh(plateGeo, plateMat);
        plate.position.set(sceneData.bounds.center[0], selectedLayerY - 0.05, sceneData.bounds.center[2]);
        selectionGroup.add(plate);
      } else {
        const grid = new THREE.GridHelper(34, 34, '#1E293B', '#0F172A');
        grid.position.set(0, -0.02, 0);
        selectionGroup.add(grid);
      }
    }

    h.requestRender();
  }, [sceneData, layoutMode, selectedLayer, selectedExpert, showRoutingArcs]);

  // Bounded 64-byte on-demand binary drill-down loader for clicked expert monolith or shared pillar
  useEffect(() => {
    let cancelled = false;
    if (!drilldown) {
      setDrillBytes(null);
      setDrillLoading(false);
      return;
    }

    const loadSlice = async () => {
      setDrillLoading(true);
      if (drilldown.kind === 'shared') {
        const t = drilldown.tensor;
        const len = Math.min(64, t.byteLength);
        let bytes: Uint8Array = new Uint8Array(0);
        if (len > 0) {
          if (t.source) {
            bytes = await t.source.readSlice(t.byteOffset, t.byteOffset + len);
          } else if (t.rawBytes) {
            bytes = t.rawBytes.slice(0, len);
          }
        }
        return {
          bytes,
          tensorName: t.name,
          dtype: t.dtype,
          shape: t.logicalShape,
          byteStart: t.byteOffset,
          byteLength: t.byteLength,
        };
      }

      const layerRec = architecture.layers.find((l) => l.layerIndex === drilldown.layerIndex);
      if (!layerRec) return null;
      const resolved = resolveMoEProjectionTensor(layerRec, drilldown.proj, drilldown.expertIndex);
      if (!resolved) return null;
      const range = getExpertSliceByteRange(
        resolved.tensor,
        drilldown.expertIndex,
        resolved.isPacked ? layerRec.expertCount : 1,
      );
      const start = resolved.tensor.byteOffset + range.relativeByteOffset;
      const len = Math.min(64, range.byteLength);
      let bytes: Uint8Array = new Uint8Array(0);
      if (len > 0) {
        if (resolved.tensor.source) {
          bytes = await resolved.tensor.source.readSlice(start, start + len);
        } else if (resolved.tensor.rawBytes) {
          bytes = resolved.tensor.rawBytes.slice(
            range.relativeByteOffset,
            range.relativeByteOffset + len,
          );
        }
      }
      return {
        bytes,
        tensorName: resolved.tensor.name,
        dtype: resolved.tensor.dtype,
        shape: range.sliceShape,
        byteStart: start,
        byteLength: range.byteLength,
      };
    };

    loadSlice()
      .then((res) => {
        if (!cancelled) {
          setDrillBytes(res);
          setDrillLoading(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setDrillBytes(null);
          setDrillLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [drilldown, architecture]);

  const activeLayerRec = architecture.layers.find((l) => l.layerIndex === selectedLayer) ?? architecture.layers[0];
  const minLayer = architecture.layers[0]?.layerIndex ?? 0;
  const maxLayer = architecture.layers[architecture.layers.length - 1]?.layerIndex ?? 0;
  const selectedIdKey = makeExpertIdKey(selectedLayer, selectedExpert);
  const selectedDiff = expertBinaryDiffs.get(selectedIdKey);
  const selectedHealth = healthReport?.expertMap.get(selectedIdKey);

  const accessibleSummary = useMemo(() => {
    const score = activeLayerRec?.routerScores[selectedExpert];
    const scoreText = score !== undefined ? `, router score ${score.toFixed(3)}` : '';
    return `3D Mixture-of-Experts viewport for ${architecture.modelId}. Layout: ${layoutMode}, color mode: ${colorMode}, routing arcs ${showRoutingArcs ? 'on' : 'off'}. Showing ${sceneData.visibleExperts.toLocaleString()} of ${architecture.totalExperts.toLocaleString()} experts across ${architecture.layerCount} layers. Selected: Layer ${selectedLayer}, Expert ${selectedExpert}${scoreText}. Use Arrow keys to orbit, Shift plus Arrow keys to pan, Plus or Minus to zoom, Home or 0 to reset view, Left or Right Bracket to step experts, Enter or Space to focus selected expert, and Escape to move focus to the camera toolbar.`;
  }, [
    architecture.modelId,
    architecture.totalExperts,
    architecture.layerCount,
    layoutMode,
    colorMode,
    showRoutingArcs,
    sceneData.visibleExperts,
    selectedLayer,
    selectedExpert,
    activeLayerRec,
  ]);

  const liveExpertAnnouncement = useMemo(() => {
    return `${layoutMode} layout, ${colorMode} coloring. Selected Layer ${selectedLayer}, Expert ${selectedExpert}.`;
  }, [layoutMode, colorMode, selectedLayer, selectedExpert]);

  const accessibleControls = useAccessibleOrbitControls({
    canvasElement,
    getController: () => {
      const h = handlesRef.current;
      return h ? { camera: h.camera, controls: h.controls, requestRender: h.requestRender } : null;
    },
    label: `3D Mixture-of-Experts viewport for ${architecture.modelId}`,
    liveAnnouncement: liveExpertAnnouncement,
    onResetView: () => handlesRef.current?.fitCamera('iso'),
    onStepItem: (delta) => {
      const sd = sceneDataRef.current;
      if (sd.visibleExperts <= 0) return 'No experts available';
      let curIdx = -1;
      for (let i = 0; i < sd.visibleExperts; i++) {
        if (sd.layerIndices[i] === selectedLayer && sd.expertIndices[i] === selectedExpert) {
          curIdx = i;
          break;
        }
      }
      const nextIdx =
        curIdx < 0
          ? delta > 0
            ? 0
            : sd.visibleExperts - 1
          : (curIdx + delta + sd.visibleExperts) % sd.visibleExperts;
      const nextLayer = sd.layerIndices[nextIdx];
      const nextExpert = sd.expertIndices[nextIdx];
      onSelectExpertRef.current(nextLayer, nextExpert);
      return `Selected Layer ${nextLayer}, Expert ${nextExpert} (${nextIdx + 1} of ${sd.visibleExperts})`;
    },
    onActivateItem: () => {
      handlesRef.current?.fitCamera('focus');
      return `Focused camera on Layer ${selectedLayer}, Expert ${selectedExpert}`;
    },
  });

  return (
    <Accessible3DViewport
      summary={accessibleSummary}
      controlsApi={accessibleControls}
      className="relative flex-1 min-h-0 w-full h-full bg-[#07090E] overflow-hidden select-none"
      dataTestId="scene-3d-moe"
      canStepItems={sceneData.visibleExperts > 0}
      canActivateItem={sceneData.visibleExperts > 0}
      activateLabel="Focus"
      itemNoun="expert"
    >
      {/* Isolated WebGL canvas mount — zero React children inside */}
      <div ref={canvasMountRef} className="absolute inset-0" />

      {/* Minimal unboxed top-left telemetry strip with subtle top gradient scrim for crisp legibility */}
      <div className="pointer-events-none absolute top-0 left-0 right-0 pt-3 pb-6 px-4 bg-gradient-to-b from-[#07090E]/95 via-[#07090E]/70 to-transparent flex flex-col lg:flex-row lg:items-start lg:justify-between gap-2 lg:gap-4">
        <div className="font-mono text-[11px] leading-relaxed">
          <div className="text-[#F8FAFC] font-semibold tracking-tight">
            <span>All-Experts 3D</span>
            <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
            <span className="text-[#22D3EE] tabular-nums">
              {sceneData.visibleExperts.toLocaleString()} / {architecture.totalExperts.toLocaleString()} Experts
            </span>
            <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
            <span className="text-[#94A3B8] tabular-nums">
              {architecture.layerCount}L × {architecture.expertsPerLayer}E (Top-{architecture.expertsUsed})
            </span>
            <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
            <span
              className={
                architecture.metricsSource === 'hf_real' ? 'text-[#34D399]' : 'text-[#94A3B8]'
              }
            >
              {architecture.metricsLabel}
            </span>
            {sceneData.changedExpertCount > 0 && (
              <>
                <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
                <span className="text-[#FDE68A] tabular-nums">
                  Δ {sceneData.changedExpertCount} Binary Changed
                </span>
              </>
            )}
          </div>
          <div className="text-[#94A3B8] tabular-nums mt-0.5">
            <span>
              Selected: <strong className="text-[#22D3EE]">L{selectedLayer} · E{selectedExpert}</strong>
            </span>
            {activeLayerRec && (
              <>
                <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
                <span>
                  Router {(activeLayerRec.routerScores[selectedExpert] ?? 0).toFixed(3)}
                </span>
                <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
                <span>
                  RMS {(activeLayerRec.expertRms[selectedExpert] ?? 0).toFixed(4)}
                </span>
              </>
            )}
            {selectedHealth && (
              <>
                <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
                <span
                  className={
                    selectedHealth.grade === 'best'
                      ? 'text-[#34D399]'
                      : selectedHealth.grade === 'degrading'
                        ? 'text-[#FB7185]'
                        : selectedHealth.grade === 'redundant'
                          ? 'text-[#FDE68A]'
                          : selectedHealth.grade === 'n-a'
                            ? 'text-[#94A3B8]'
                            : 'text-[#38BDF8]'
                  }
                >
                  {selectedHealth.qualityScore !== null
                    ? `Q ${selectedHealth.qualityScore}/100 (${selectedHealth.grade})`
                    : 'Q n-a'}
                </span>
              </>
            )}
            {selectedDiff && (
              <>
                <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
                <span className="text-[#E879F9]">
                  Δ {selectedDiff.byteDiffPct.toFixed(1)}% B vs Base
                </span>
              </>
            )}
            {hoveredExpert && (
              <>
                <span className="mx-2 text-text-muted" aria-hidden="true">|</span>
                <span className="text-[#FDE68A]">
                  Hover L{hoveredExpert.layerIndex} · E{hoveredExpert.expertIndex}
                  {hoveredExpert.byteDiffPct !== undefined
                    ? ` [Δ${hoveredExpert.byteDiffPct.toFixed(1)}% B]`
                    : hoveredExpert.status
                      ? ` [${hoveredExpert.status}]`
                      : hoveredExpert.healthGrade && hoveredExpert.healthScore != null
                        ? ` [Q${hoveredExpert.healthScore} ${hoveredExpert.healthGrade}]`
                        : hoveredExpert.healthGrade === 'n-a'
                          ? ' [Q n-a]'
                          : hoveredExpert.isTopK
                            ? ' [Top-K]'
                            : ''}
                </span>
              </>
            )}
          </div>
        </div>

        {/* Shared shape + label legend (always visible including below xl viewports) */}
        <EncodingLegend
          compact
          ariaLabel={colorMode === 'health' ? 'MoE expert health grade legend' : 'MoE expert state legend'}
          className="shrink-0"
          items={
            colorMode === 'health'
              ? ['health_best', 'health_healthy', 'health_redundant', 'health_degrading', 'moe_binary_delta']
              : ['moe_selected', 'moe_topk', 'moe_edited', 'moe_pasted', 'moe_cross_arch']
          }
        />
      </div>

      {/* WebGL Context Lost Banner */}
      {contextLost && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#07090E]/90 text-xs font-mono text-[#FDA4AF]">
          WebGL context lost. Waiting for GPU recovery…
        </div>
      )}

      {/* Compact Collapsible Bottom Control Dock (solid dark surface — no backdrop-blur over WebGL) */}
      <Scene3DMoEDock
        controlsExpanded={controlsExpanded}
        setControlsExpanded={setControlsExpanded}
        layoutMode={layoutMode}
        setLayoutMode={setLayoutMode}
        colorMode={colorMode}
        onColorModeChange={onColorModeChange}
        minLayer={minLayer}
        maxLayer={maxLayer}
        selectedLayer={selectedLayer}
        selectedExpert={selectedExpert}
        onSelectExpert={onSelectExpert}
        showRoutingArcs={showRoutingArcs}
        setShowRoutingArcs={setShowRoutingArcs}
        fitCamera={(preset) => handlesRef.current?.fitCamera(preset)}
        totalExperts={architecture.totalExperts}
      />

      {/* Click-to-drill-down bounded 64-byte binary drawer */}
      {drilldown && (
        <div
          className="absolute bottom-14 left-3 z-30 w-[340px] max-w-[calc(100%-24px)] rounded-lg border border-cyan-500/50 bg-[#0B111D]/95 p-3 shadow-2xl font-mono text-[11px] text-slate-200 space-y-2"
          data-testid="scene-3d-moe-binary-drilldown"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-cyan-300 font-semibold">
              <Binary className="w-3.5 h-3.5" aria-hidden="true" />
              <span>
                {drilldown.kind === 'shared'
                  ? `L${drilldown.layerIndex} · ${physicalRoleLabel(drilldown.role)}`
                  : `L${drilldown.layerIndex} · E${drilldown.expertIndex} · ${drilldown.proj}`}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setDrilldown(null)}
              aria-label="Close binary drill-down"
              className="p-0.5 rounded hover:bg-slate-800 text-slate-400 hover:text-white cursor-pointer"
            >
              <X className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>

          {drilldown.kind === 'routed' && (
            <div className="flex gap-1">
              {(['gate', 'up', 'down', 'router'] as const).map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => setDrilldown({ ...drilldown, proj: p })}
                  className={`px-2 py-0.5 rounded text-[10px] uppercase cursor-pointer border ${
                    drilldown.proj === p
                      ? 'border-cyan-400 bg-cyan-950/70 text-cyan-200'
                      : 'border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {p}
                </button>
              ))}
            </div>
          )}

          {drillLoading ? (
            <div className="text-slate-400 text-[10px]">Reading bounded 64-byte slice…</div>
          ) : drillBytes ? (
            <>
              <div className="text-[10px] text-slate-300 space-y-0.5">
                <div className="truncate" title={drillBytes.tensorName}>
                  {drillBytes.tensorName}
                </div>
                <div className="text-slate-400">
                  {drillBytes.shape.join(' × ')} · {drillBytes.dtype} · {formatBytes(drillBytes.byteLength)}
                </div>
                <div className="text-teal-300">
                  [{drillBytes.byteStart.toLocaleString('en-US')},{' '}
                  {(drillBytes.byteStart + drillBytes.byteLength).toLocaleString('en-US')})
                </div>
              </div>
              {drillBytes.bytes.byteLength > 0 ? (
                <div className="p-1.5 rounded bg-[#07090E] border border-slate-800 text-[10px] leading-4 tracking-tight text-slate-200 break-all tabular-nums">
                  {Array.from(drillBytes.bytes)
                    .map((b) => b.toString(16).toUpperCase().padStart(2, '0'))
                    .join(' ')}
                </div>
              ) : (
                <div className="text-[10px] text-amber-300">
                  Byte payload not mounted for this tensor.
                </div>
              )}
              {onOpenTensorInStudio && (
                <button
                  type="button"
                  onClick={() => onOpenTensorInStudio(drillBytes.tensorName)}
                  className="w-full inline-flex items-center justify-center gap-1.5 px-2 py-1 rounded border border-cyan-500/60 bg-cyan-950/50 hover:bg-cyan-900/60 text-cyan-200 text-[10px] cursor-pointer"
                >
                  <ExternalLink className="w-3 h-3" aria-hidden="true" />
                  <span>Open tensor in Studio</span>
                </button>
              )}
            </>
          ) : (
            <div className="text-[10px] text-amber-300">
              No projection tensor available for this selection.
            </div>
          )}
        </div>
      )}
    </Accessible3DViewport>
  );
}

interface Scene3DMoEDockProps {
  controlsExpanded: boolean;
  setControlsExpanded: React.Dispatch<React.SetStateAction<boolean>>;
  layoutMode: MoELayoutMode;
  setLayoutMode: (m: MoELayoutMode) => void;
  colorMode: MoEColorMode;
  onColorModeChange: (m: MoEColorMode) => void;
  minLayer: number;
  maxLayer: number;
  selectedLayer: number;
  selectedExpert: number;
  onSelectExpert: (layer: number, expert: number) => void;
  showRoutingArcs: boolean;
  setShowRoutingArcs: React.Dispatch<React.SetStateAction<boolean>>;
  fitCamera: (preset: 'iso' | 'top' | 'focus') => void;
  totalExperts: number;
}

function Scene3DMoEDock({
  controlsExpanded,
  setControlsExpanded,
  layoutMode,
  setLayoutMode,
  colorMode,
  onColorModeChange,
  minLayer,
  maxLayer,
  selectedLayer,
  selectedExpert,
  onSelectExpert,
  showRoutingArcs,
  setShowRoutingArcs,
  fitCamera,
  totalExperts,
}: Scene3DMoEDockProps) {
  const dockOuterRef = useRef<HTMLDivElement>(null);

  const dockItems = useMemo<ResponsiveToolbarItem[]>(
    () => [
      {
        id: 'layout-mode',
        label: '3D layout mode',
        pinned: true,
        measureKey: `layout:${layoutMode}`,
        renderInline: () => (
          <div className="flex items-center gap-1 pr-2 border-r border-border-subtle">
            <Layers className="w-3.5 h-3.5 text-text-muted mr-0.5" aria-hidden="true" />
            {(
              [
                { id: 'stack', label: 'Stack' },
                { id: 'cylinder', label: 'Cylinder' },
                { id: 'layer-focus', label: 'Layer Focus' },
              ] as const
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setLayoutMode(m.id)}
                className={`px-2 py-1 rounded transition-colors cursor-pointer whitespace-nowrap ${
                  layoutMode === m.id
                    ? 'bg-[#06B6D4]/20 text-[#22D3EE] border border-[#06B6D4]/50'
                    : 'text-[#94A3B8] hover:text-[#F8FAFC] border border-transparent'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        ),
        renderOverflow: ({ closeMenu }) => (
          <div className="w-full px-2 py-1 rounded bg-[#141B29]/60 space-y-1 text-[10px] font-mono text-text-muted">
            <div>Layout</div>
            <div className="flex flex-wrap gap-1">
              {(
                [
                  { id: 'stack', label: 'Stack' },
                  { id: 'cylinder', label: 'Cylinder' },
                  { id: 'layer-focus', label: 'Layer Focus' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => {
                    setLayoutMode(m.id);
                    closeMenu();
                  }}
                  className={`px-2 py-1 rounded cursor-pointer ${
                    layoutMode === m.id
                      ? 'bg-[#06B6D4]/20 text-[#22D3EE] border border-[#06B6D4]/50'
                      : 'bg-[#07090E] text-[#CBD5E1] border border-[#1E293B]'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>
        ),
      },
      {
        id: 'color-mode',
        label: 'Color mode',
        measureKey: `color:${colorMode}`,
        renderInline: () => (
          <div className="flex items-center gap-1 pr-2 border-r border-[#1E293B]">
            {(
              [
                { id: 'router', label: 'Router' },
                { id: 'health', label: 'Health' },
                { id: 'edits', label: 'Diff' },
                { id: 'rms', label: 'RMS' },
              ] as const
            ).map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => onColorModeChange(c.id)}
                className={`px-2 py-1 rounded transition-colors cursor-pointer whitespace-nowrap ${
                  colorMode === c.id
                    ? 'bg-[#1E293B] text-[#F8FAFC]'
                    : 'text-[#94A3B8] hover:text-[#F8FAFC]'
                }`}
              >
                {c.label}
              </button>
            ))}
          </div>
        ),
        renderOverflow: ({ closeMenu }) => (
          <div className="w-full px-2 py-1 rounded bg-[#141B29]/60 space-y-1 text-[10px] font-mono text-[#94A3B8]">
            <div>Color</div>
            <div className="flex flex-wrap gap-1">
              {(
                [
                  { id: 'router', label: 'Router' },
                  { id: 'health', label: 'Health' },
                  { id: 'edits', label: 'Diff' },
                  { id: 'rms', label: 'RMS' },
                ] as const
              ).map((c) => (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => {
                    onColorModeChange(c.id);
                    closeMenu();
                  }}
                  className={`px-2 py-1 rounded cursor-pointer ${
                    colorMode === c.id
                      ? 'bg-[#1E293B] text-[#F8FAFC]'
                      : 'bg-[#07090E] text-[#CBD5E1]'
                  }`}
                >
                  {c.label}
                </button>
              ))}
            </div>
          </div>
        ),
      },
      {
        id: 'layer-stepper',
        label: 'Layer stepper',
        measureKey: `layer:${selectedLayer}`,
        renderInline: () => (
          <div className="flex items-center gap-1 pr-2 border-r border-[#1E293B]">
            <button
              type="button"
              aria-label="Previous MoE layer"
              onClick={() => onSelectExpert(Math.max(minLayer, selectedLayer - 1), selectedExpert)}
              disabled={selectedLayer <= minLayer}
              className="p-1 rounded hover:bg-[#1E293B] disabled:opacity-35 cursor-pointer"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <span className="tabular-nums text-[#E2E8F0] min-w-[42px] text-center">
              L{selectedLayer}
            </span>
            <button
              type="button"
              aria-label="Next MoE layer"
              onClick={() => onSelectExpert(Math.min(maxLayer, selectedLayer + 1), selectedExpert)}
              disabled={selectedLayer >= maxLayer}
              className="p-1 rounded hover:bg-[#1E293B] disabled:opacity-35 cursor-pointer"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        ),
        renderOverflow: () => (
          <div className="w-full px-2 py-1 rounded bg-[#141B29]/60 flex items-center justify-between gap-2 text-[10px] font-mono text-[#94A3B8]">
            <span>Layer</span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                aria-label="Previous MoE layer"
                onClick={() => onSelectExpert(Math.max(minLayer, selectedLayer - 1), selectedExpert)}
                disabled={selectedLayer <= minLayer}
                className="p-1 rounded bg-[#07090E] border border-[#1E293B] text-[#E2E8F0] disabled:opacity-35 cursor-pointer"
              >
                <ChevronLeft className="w-3 h-3" />
              </button>
              <span className="tabular-nums text-[#E2E8F0] w-8 text-center">
                L{selectedLayer}
              </span>
              <button
                type="button"
                aria-label="Next MoE layer"
                onClick={() => onSelectExpert(Math.min(maxLayer, selectedLayer + 1), selectedExpert)}
                disabled={selectedLayer >= maxLayer}
                className="p-1 rounded bg-[#07090E] border border-[#1E293B] text-[#E2E8F0] disabled:opacity-35 cursor-pointer"
              >
                <ChevronRight className="w-3 h-3" />
              </button>
            </div>
          </div>
        ),
      },
      {
        id: 'routes-toggle',
        label: 'Routes',
        measureKey: `routes:${showRoutingArcs}`,
        renderInline: () => (
          <button
            type="button"
            onClick={() => setShowRoutingArcs((v) => !v)}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded border transition-colors cursor-pointer whitespace-nowrap ${
              showRoutingArcs
                ? 'bg-[#F59E0B]/15 border-[#F59E0B]/45 text-[#FDE68A]'
                : 'border-transparent text-[#94A3B8] hover:text-[#F8FAFC]'
            }`}
          >
            <GitBranch className="w-3 h-3" aria-hidden="true" />
            <span>Routes</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              setShowRoutingArcs((v) => !v);
              closeMenu();
            }}
            className={`w-full text-left px-2 py-1.5 rounded text-[11px] font-mono flex items-center gap-2 cursor-pointer ${
              showRoutingArcs ? 'bg-[#F59E0B]/15 text-[#FDE68A]' : 'text-[#E2E8F0] hover:bg-[#141B29]'
            }`}
          >
            <GitBranch className="w-3 h-3" aria-hidden="true" />
            <span>Routes ({showRoutingArcs ? 'On' : 'Off'})</span>
          </button>
        ),
      },
      {
        id: 'cam-iso',
        label: 'Iso',
        renderInline: () => (
          <button
            type="button"
            title="Isometric View"
            onClick={() => fitCamera('iso')}
            className="inline-flex items-center gap-1 px-2 py-1 rounded hover:bg-[#1E293B] text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer whitespace-nowrap"
          >
            <RotateCcw className="w-3 h-3" aria-hidden="true" />
            <span>Iso</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              fitCamera('iso');
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded text-[11px] font-mono text-[#E2E8F0] hover:bg-[#141B29] flex items-center gap-2 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3 text-[#94A3B8]" aria-hidden="true" />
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
            title="Top-Down View"
            onClick={() => fitCamera('top')}
            className="inline-flex items-center gap-1 px-2 py-1 rounded hover:bg-[#1E293B] text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer whitespace-nowrap"
          >
            <Compass className="w-3 h-3" aria-hidden="true" />
            <span>Top</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              fitCamera('top');
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded text-[11px] font-mono text-[#E2E8F0] hover:bg-[#141B29] flex items-center gap-2 cursor-pointer"
          >
            <Compass className="w-3 h-3 text-[#94A3B8]" aria-hidden="true" />
            <span>Top-Down View (Top)</span>
          </button>
        ),
      },
      {
        id: 'cam-focus',
        label: 'Focus',
        renderInline: () => (
          <button
            type="button"
            title="Focus Selected Expert"
            onClick={() => fitCamera('focus')}
            className="inline-flex items-center gap-1 px-2 py-1 rounded hover:bg-[#1E293B] text-[#22D3EE] cursor-pointer whitespace-nowrap"
          >
            <Crosshair className="w-3 h-3" aria-hidden="true" />
            <span>Focus</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            onClick={() => {
              fitCamera('focus');
              closeMenu();
            }}
            className="w-full text-left px-2 py-1.5 rounded text-[11px] font-mono text-[#22D3EE] hover:bg-[#141B29] flex items-center gap-2 cursor-pointer"
          >
            <Crosshair className="w-3 h-3" aria-hidden="true" />
            <span>Focus Selected Expert</span>
          </button>
        ),
      },
    ],
    [
      colorMode,
      fitCamera,
      layoutMode,
      maxLayer,
      minLayer,
      onColorModeChange,
      onSelectExpert,
      selectedExpert,
      selectedLayer,
      setLayoutMode,
      setShowRoutingArcs,
      showRoutingArcs,
    ],
  );

  return (
    <div
      ref={dockOuterRef}
      className="absolute bottom-3 left-3 right-3 z-20 flex justify-center pointer-events-none"
    >
      <div className="pointer-events-auto bg-[#0E131D] border border-[#1E293B] rounded-md px-2 py-1 shadow-xl flex items-center gap-1.5 text-[10.5px] font-mono text-[#E2E8F0] max-w-full">
        {controlsExpanded ? (
          <ResponsiveToolbar
            items={dockItems}
            gap={6}
            popoverPlacement="top"
            popoverAlign="right"
            moreLabel="More controls"
            moreTestId="scene3d-moe-more"
            popoverTestId="scene3d-moe-more-menu"
            measureContainerRef={dockOuterRef}
            reservedWidth={48}
            triggerClassName="px-1.5 py-0.5 text-[10.5px] font-mono"
          />
        ) : (
          <span className="text-[#94A3B8] px-1 truncate">
            {layoutMode === 'layer-focus'
              ? `Layer Focus · L${selectedLayer}`
              : `${layoutMode} · ${totalExperts.toLocaleString()} Experts`}
          </span>
        )}

        <button
          type="button"
          onClick={() => setControlsExpanded((v) => !v)}
          aria-label={controlsExpanded ? 'Collapse 3D controls' : 'Expand 3D controls'}
          className="p-1 rounded hover:bg-[#1E293B] text-[#94A3B8] hover:text-[#F8FAFC] shrink-0 cursor-pointer"
        >
          {controlsExpanded ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
        </button>
      </div>
    </div>
  );
}
