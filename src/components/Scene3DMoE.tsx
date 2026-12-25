import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Compass,
  Crosshair,
  GitBranch,
  Layers,
  RotateCcw,
} from 'lucide-react';
import {
  buildMoE3DSceneData,
  makeExpertIdKey,
  MoEArchitectureInfo,
  MoEColorMode,
  MoEExpertBinaryDiff,
  MoEExpertStatus,
  MoEHealthReport,
  MoELayoutMode,
} from '../core/moeEngine';
import { ResponsiveToolbar, ResponsiveToolbarItem } from './ResponsiveToolbar';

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
}: Scene3DMoEProps) {
  const [layoutMode, setLayoutMode] = useState<MoELayoutMode>('stack');
  const [showRoutingArcs, setShowRoutingArcs] = useState<boolean>(true);
  const [controlsExpanded, setControlsExpanded] = useState<boolean>(true);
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

  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const onSelectExpertRef = useRef(onSelectExpert);
  useEffect(() => {
    onSelectExpertRef.current = onSelectExpert;
  }, [onSelectExpert]);

  const sceneData = useMemo(
    () =>
      buildMoE3DSceneData(architecture, {
        layoutMode,
        colorMode,
        selectedLayer,
        selectedExpert,
        showRoutingArcs,
        modifiedExperts,
        healthReport,
      }),
    [architecture, layoutMode, colorMode, selectedLayer, selectedExpert, showRoutingArcs, modifiedExperts, healthReport, editRevision],
  );

  const sceneDataRef = useRef(sceneData);
  sceneDataRef.current = sceneData;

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
    expertMesh: THREE.InstancedMesh | null;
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

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#07090E');
    scene.fog = new THREE.FogExp2('#07090E', 0.0038);

    // Procedural studio PBR environment so metallic/specular monolith edges read clearly on all GPUs
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTarget = pmrem.fromScene(new RoomEnvironment(), 0.04);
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
        for (let i = 0; i < sd.visibleExperts; i++) {
          if (sd.layerIndices[i] === sd.selectedLayer && sd.expertIndices[i] === sd.selectedExpert) {
            fx = sd.positions[i * 3];
            fy = sd.positions[i * 3 + 1];
            fz = sd.positions[i * 3 + 2];
            break;
          }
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

    const getHitInstance = (clientX: number, clientY: number): number | null => {
      const h = handlesRef.current;
      if (!h || !h.expertMesh) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObject(h.expertMesh, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) {
        return hits[0].instanceId;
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
      const id = getHitInstance(e.clientX, e.clientY);
      if (id !== null) {
        const sd = sceneDataRef.current;
        const layerIdx = sd.layerIndices[id];
        const expertIdx = sd.expertIndices[id];
        if (layerIdx !== undefined && expertIdx !== undefined) {
          onSelectExpertRef.current(layerIdx, expertIdx);
        }
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastHoverTime < (isSoftwareGl ? 140 : 48)) return;
      lastHoverTime = now;
      const id = getHitInstance(e.clientX, e.clientY);
      if (id === null) {
        renderer.domElement.style.cursor = 'grab';
        setHoveredExpert((prev) => (prev === null ? null : null));
        return;
      }
      renderer.domElement.style.cursor = 'pointer';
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
      expertMesh: null,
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

      dynamicGroup.traverse((obj) => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        const mat = (obj as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
      envTarget.dispose();
      pmrem.dispose();
      renderer.dispose();
      handlesRef.current = null;
    };
  }, []);

  // Track layout / model identity so we only auto-reframe camera on layout/model switch, not every click
  const lastCameraKeyRef = useRef<string>('');

  // Rebuild instanced MoE meshes whenever sceneData updates
  useEffect(() => {
    const h = handlesRef.current;
    if (!h) return;

    const { dynamicGroup } = h;
    // Dispose previous dynamic children cleanly
    while (dynamicGroup.children.length > 0) {
      const child = dynamicGroup.children[0];
      dynamicGroup.remove(child);
      child.traverse((obj) => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        const mat = (obj as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
    }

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
    let selectedPos: [number, number, number] | null = null;
    let selectedScale: [number, number, number] | null = null;
    let selectedLayerY: number | null = null;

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

      if (sceneData.layerIndices[i] === selectedLayer) {
        if (selectedLayerY === null) selectedLayerY = py - sy * 0.5;
        if (sceneData.expertIndices[i] === selectedExpert) {
          selectedPos = [px, py, pz];
          selectedScale = [sx, sy, sz];
        }
      }
    }
    expertMesh.instanceMatrix.needsUpdate = true;
    if (expertMesh.instanceColor) expertMesh.instanceColor.needsUpdate = true;
    expertMesh.computeBoundingSphere();
    dynamicGroup.add(expertMesh);
    h.expertMesh = expertMesh;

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

      for (let hi = 0; hi < hubCount; hi++) {
        const hx = sceneData.routerHubPositions[hi * 3];
        const hy = sceneData.routerHubPositions[hi * 3 + 1];
        const hz = sceneData.routerHubPositions[hi * 3 + 2];
        const isSelHub = sceneData.routerHubLayers[hi] === selectedLayer;
        dummy.position.set(hx, hy, hz);
        const s = isSelHub ? 1.45 : 1.0;
        dummy.scale.set(s, s, s);
        dummy.rotation.set(0, Math.PI / 4, 0);
        dummy.updateMatrix();
        hubMesh.setMatrixAt(hi, dummy.matrix);
        color.set(isSelHub ? '#F59E0B' : '#22D3EE');
        hubMesh.setColorAt(hi, color);
      }
      hubMesh.instanceMatrix.needsUpdate = true;
      if (hubMesh.instanceColor) hubMesh.instanceColor.needsUpdate = true;
      hubMesh.computeBoundingSphere();
      dynamicGroup.add(hubMesh);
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
    }

    // Active Top-K Routing Pathway Arcs
    if (sceneData.routeLinePositions.length > 0) {
      const lineGeo = new THREE.BufferGeometry();
      lineGeo.setAttribute('position', new THREE.BufferAttribute(sceneData.routeLinePositions, 3));
      lineGeo.setAttribute('color', new THREE.BufferAttribute(sceneData.routeLineColors, 3));
      const lineMat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: layoutMode === 'layer-focus' ? 0.82 : 0.62,
      });
      const lines = new THREE.LineSegments(lineGeo, lineMat);
      lines.frustumCulled = false;
      dynamicGroup.add(lines);
    }

    // Selected Expert Wireframe Halo
    if (selectedPos && selectedScale) {
      const selBoxGeo = new THREE.BoxGeometry(
        selectedScale[0] * 1.24,
        selectedScale[1] * 1.18 + 0.14,
        selectedScale[2] * 1.24,
      );
      const selEdges = new THREE.EdgesGeometry(selBoxGeo);
      selBoxGeo.dispose();
      const selMat = new THREE.LineBasicMaterial({ color: '#22D3EE' });
      const selFrame = new THREE.LineSegments(selEdges, selMat);
      selFrame.position.set(selectedPos[0], selectedPos[1], selectedPos[2]);
      dynamicGroup.add(selFrame);
    }

    // Selected Layer Spatial Guide Plate / Ring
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
        dynamicGroup.add(ring);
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
        dynamicGroup.add(plate);
      } else {
        const grid = new THREE.GridHelper(34, 34, '#1E293B', '#0F172A');
        grid.position.set(0, -0.02, 0);
        dynamicGroup.add(grid);
      }
    }

    const camKey = `${architecture.modelId}:${layoutMode}`;
    if (lastCameraKeyRef.current !== camKey) {
      lastCameraKeyRef.current = camKey;
      h.fitCamera('iso');
    } else {
      h.requestRender();
    }
  }, [sceneData, architecture.modelId, layoutMode, selectedLayer, selectedExpert]);

  const activeLayerRec = architecture.layers.find((l) => l.layerIndex === selectedLayer) ?? architecture.layers[0];
  const minLayer = architecture.layers[0]?.layerIndex ?? 0;
  const maxLayer = architecture.layers[architecture.layers.length - 1]?.layerIndex ?? 0;
  const selectedIdKey = makeExpertIdKey(selectedLayer, selectedExpert);
  const selectedDiff = expertBinaryDiffs.get(selectedIdKey);
  const selectedHealth = healthReport?.expertMap.get(selectedIdKey);

  return (
    <div className="relative flex-1 min-h-0 w-full h-full bg-[#07090E] overflow-hidden select-none">
      {/* Isolated WebGL canvas mount — zero React children inside */}
      <div ref={canvasMountRef} className="absolute inset-0" />

      {/* Minimal unboxed top-left telemetry strip with subtle top gradient scrim for crisp legibility */}
      <div className="pointer-events-none absolute top-0 left-0 right-0 pt-3 pb-6 px-4 bg-gradient-to-b from-[#07090E]/95 via-[#07090E]/70 to-transparent flex items-start justify-between gap-4">
        <div className="font-mono text-[11px] leading-relaxed">
          <div className="text-[#F8FAFC] font-semibold tracking-tight">
            <span>All-Experts 3D</span>
            <span className="mx-1.5 text-text-muted">·</span>
            <span className="text-[#22D3EE] tabular-nums">
              {sceneData.visibleExperts.toLocaleString()} / {architecture.totalExperts.toLocaleString()} Experts
            </span>
            <span className="mx-1.5 text-text-muted">·</span>
            <span className="text-[#94A3B8] tabular-nums">
              {architecture.layerCount}L × {architecture.expertsPerLayer}E (Top-{architecture.expertsUsed})
            </span>
            <span className="mx-1.5 text-text-muted">·</span>
            <span
              className={
                architecture.metricsSource === 'hf_real' ? 'text-[#34D399]' : 'text-[#94A3B8]'
              }
            >
              {architecture.metricsLabel}
            </span>
            {sceneData.changedExpertCount > 0 && (
              <>
                <span className="mx-1.5 text-text-muted">·</span>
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
                <span className="mx-1.5 text-text-muted">·</span>
                <span>
                  Router {(activeLayerRec.routerScores[selectedExpert] ?? 0).toFixed(3)}
                </span>
                <span className="mx-1.5 text-text-muted">·</span>
                <span>
                  RMS {(activeLayerRec.expertRms[selectedExpert] ?? 0).toFixed(4)}
                </span>
              </>
            )}
            {selectedHealth && (
              <>
                <span className="mx-1.5 text-text-muted">·</span>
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
                <span className="mx-1.5 text-text-muted">·</span>
                <span className="text-[#E879F9]">
                  Δ {selectedDiff.byteDiffPct.toFixed(1)}% B vs Base
                </span>
              </>
            )}
            {hoveredExpert && (
              <>
                <span className="mx-2 text-text-muted">|</span>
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

        {/* Compact unboxed color legend */}
        <div className="hidden xl:flex items-center gap-3 font-mono text-[10px] text-[#94A3B8] shrink-0 whitespace-nowrap">
          {colorMode === 'health' ? (
            <>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="w-2 h-2 rounded-xs bg-[#10B981] shrink-0" /> Best Core
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="w-2 h-2 rounded-xs bg-[#38BDF8] shrink-0" /> Healthy
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="w-2 h-2 rounded-xs bg-[#F59E0B] shrink-0" /> Redundant
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="w-2 h-2 rounded-xs bg-[#F43F5E] shrink-0" /> Degrading
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="w-2 h-2 rotate-45 bg-[#A855F7] shrink-0" /> Binary Δ
              </span>
            </>
          ) : (
            <>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-xs bg-[#22D3EE]" /> Selected
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-xs bg-[#34D399]" /> Top-K
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-xs bg-[#F59E0B]" /> Edited
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-xs bg-[#E879F9]" /> Pasted
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-xs bg-[#A855F7]" /> Cross-Arch
              </span>
            </>
          )}
        </div>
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
    </div>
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
              <span className="tabular-nums text-[#E2E8F0] min-w-[32px] text-center">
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
            role="menuitem"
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
            role="menuitem"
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
            role="menuitem"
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
            role="menuitem"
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
