import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RotateCcw } from 'lucide-react';
import type { PhysicalMoELayer, PhysicalMoERole, PhysicalMoERow } from '../../core/storage/physicalMoEInventory';
import {
  computeOrbitBankRange,
  ORBIT_BANK_SIZE,
  physicalRoleLabel,
  ROUTED_ROLES,
} from '../../core/storage/physicalMoEPreview';
import { formatBytes } from '../../core/visualization/colormaps';
import { Accessible3DViewport } from './Accessible3DViewport';
import { useAccessibleOrbitControls } from './useAccessibleOrbitControls';

interface Scene3DPhysicalMoEOrbitProps {
  layer: PhysicalMoELayer;
  selectedSlot: number | null;
  selectedRole: PhysicalMoERole;
  bankIndex: number;
  onSelect: (slot: number | null, role: PhysicalMoERole) => void;
  onOpenSelected?: () => void;
}

interface OrbitHitMeta {
  slot: number | null;
  role: PhysicalMoERole;
  row?: PhysicalMoERow;
}

const ROLE_RINGS: Record<
  'gate' | 'up' | 'down' | 'router',
  { inner: number; outer: number; color: string; emissive: string }
> = {
  gate: { inner: 2.35, outer: 3.15, color: '#5ee3c5', emissive: '#0f4c43' },
  up: { inner: 3.3, outer: 4.1, color: '#83aafb', emissive: '#1e3a6e' },
  down: { inner: 4.25, outer: 5.05, color: '#cba1f7', emissive: '#45206b' },
  router: { inner: 5.2, outer: 5.85, color: '#fbbf24', emissive: '#613c08' },
};

const SHARED_COLOR: Record<string, string> = {
  shared_gate_projection: '#c084fc',
  shared_up: '#e879f9',
  shared_down: '#a855f7',
  shared_router_gate: '#f472b6',
};

function detectSoftwareWebGL(renderer: THREE.WebGLRenderer): boolean {
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (!ext) return false;
    const vendor = String(gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? '').toLowerCase();
    const str = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? '').toLowerCase();
    return /swiftshader|llvmpipe|software|microsoft basic|mesa offscreen/.test(`${vendor} ${str}`);
  } catch {
    return false;
  }
}

function createRingSectorGeometry(
  innerR: number,
  outerR: number,
  startAngle: number,
  endAngle: number,
  height: number,
): THREE.ExtrudeGeometry {
  const shape = new THREE.Shape();
  const segments = Math.max(6, Math.ceil(((endAngle - startAngle) / (Math.PI * 2)) * 48));
  shape.absarc(0, 0, outerR, startAngle, endAngle, false);
  shape.absarc(0, 0, innerR, endAngle, startAngle, true);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: height,
    bevelEnabled: false,
    curveSegments: segments,
  });
  geo.rotateX(-Math.PI / 2);
  return geo;
}

export function Scene3DPhysicalMoEOrbit({
  layer,
  selectedSlot,
  selectedRole,
  bankIndex,
  onSelect,
  onOpenSelected,
}: Scene3DPhysicalMoEOrbitProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [canvasElement, setCanvasElement] = useState<HTMLCanvasElement | null>(null);
  const [hovered, setHovered] = useState<OrbitHitMeta | null>(null);
  const [contextLost, setContextLost] = useState(false);

  const onSelectRef = useRef(onSelect);
  onSelectRef.current = onSelect;
  const onOpenRef = useRef(onOpenSelected);
  onOpenRef.current = onOpenSelected;

  const bank = useMemo(
    () => computeOrbitBankRange(layer.slots, bankIndex, ORBIT_BANK_SIZE),
    [layer.slots, bankIndex],
  );

  const sharedRows = useMemo(
    () => layer.rows.filter((r) => r.slot === null),
    [layer.rows],
  );

  const rowLookup = useMemo(() => {
    const map = new Map<string, PhysicalMoERow>();
    for (const r of layer.rows) {
      map.set(`${r.slot ?? 'shared'}:${r.role}`, r);
    }
    return map;
  }, [layer.rows]);

  const handlesRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    dynamicGroup: THREE.Group;
    pickables: THREE.Object3D[];
    hitMeta: Map<THREE.Object3D, OrbitHitMeta>;
    requestRender: () => void;
    fitCamera: () => void;
  } | null>(null);

  // Initialize Three.js WebGL context once per mount
  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const width = Math.max(300, mount.clientWidth || 720);
    const height = Math.max(240, mount.clientHeight || 400);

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
    renderer.toneMappingExposure = 1.0;
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.cursor = 'grab';
    mount.innerHTML = '';
    mount.appendChild(renderer.domElement);
    setCanvasElement(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#090f19');

    const hemi = new THREE.HemisphereLight('#cbd5e1', '#0f172a', 0.85);
    scene.add(hemi);
    const keyLight = new THREE.DirectionalLight('#fff7ed', 1.35);
    keyLight.position.set(14, 22, 16);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight('#38bdf8', 0.65);
    rimLight.position.set(-16, 10, -14);
    scene.add(rimLight);

    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 200);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.08;
    controls.minDistance = 4.5;
    controls.maxDistance = 32;
    controls.maxPolarAngle = Math.PI * 0.48;

    const dynamicGroup = new THREE.Group();
    scene.add(dynamicGroup);

    // Subtle polar base rings
    const baseGrid = new THREE.PolarGridHelper(6.3, 12, 5, 64, 0x1e293b, 0x162234);
    baseGrid.position.y = -0.02;
    scene.add(baseGrid);

    let rafId = 0;
    const renderNow = () => {
      rafId = 0;
      if (controls.enableDamping) controls.update();
      renderer.render(scene, camera);
    };
    const requestRender = () => {
      if (!rafId) rafId = window.requestAnimationFrame(renderNow);
    };

    const fitCamera = () => {
      controls.target.set(0, 0.25, 0);
      camera.position.set(0, 10.5, 11.2);
      camera.lookAt(controls.target);
      controls.update();
      requestRender();
    };

    controls.addEventListener('change', requestRender);

    handlesRef.current = {
      renderer,
      scene,
      camera,
      controls,
      dynamicGroup,
      pickables: [],
      hitMeta: new Map(),
      requestRender,
      fitCamera,
    };

    fitCamera();

    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect || rect.width < 10 || rect.height < 10) return;
      camera.aspect = rect.width / rect.height;
      camera.updateProjectionMatrix();
      renderer.setSize(Math.floor(rect.width), Math.floor(rect.height), false);
      requestRender();
    });
    ro.observe(mount);

    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    let downPos = { x: 0, y: 0 };
    let lastHover = 0;

    const pickAt = (clientX: number, clientY: number): OrbitHitMeta | null => {
      const h = handlesRef.current;
      if (!h || h.pickables.length === 0) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      ndc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      ndc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObjects(h.pickables, false);
      if (hits.length === 0) return null;
      return h.hitMeta.get(hits[0].object) ?? null;
    };

    const onPointerDown = (e: PointerEvent) => {
      downPos = { x: e.clientX, y: e.clientY };
      renderer.domElement.style.cursor = 'grabbing';
    };

    const onPointerUp = (e: PointerEvent) => {
      renderer.domElement.style.cursor = 'grab';
      if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 5) return;
      const meta = pickAt(e.clientX, e.clientY);
      if (meta) {
        onSelectRef.current(meta.slot, meta.role);
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastHover < (isSoftwareGl ? 120 : 40)) return;
      lastHover = now;
      const meta = pickAt(e.clientX, e.clientY);
      renderer.domElement.style.cursor = meta ? 'pointer' : 'grab';
      setHovered(meta);
    };

    const onPointerLeave = () => setHovered(null);
    const onContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onContextRestored = () => {
      setContextLost(false);
      requestRender();
    };

    const el = renderer.domElement;
    el.addEventListener('pointerdown', onPointerDown);
    el.addEventListener('pointerup', onPointerUp);
    el.addEventListener('pointermove', onPointerMove);
    el.addEventListener('pointerleave', onPointerLeave);
    el.addEventListener('webglcontextlost', onContextLost);
    el.addEventListener('webglcontextrestored', onContextRestored);

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      ro.disconnect();
      el.removeEventListener('pointerdown', onPointerDown);
      el.removeEventListener('pointerup', onPointerUp);
      el.removeEventListener('pointermove', onPointerMove);
      el.removeEventListener('pointerleave', onPointerLeave);
      el.removeEventListener('webglcontextlost', onContextLost);
      el.removeEventListener('webglcontextrestored', onContextRestored);
      controls.dispose();
      renderer.dispose();
      handlesRef.current = null;
      setCanvasElement(null);
    };
  }, []);

  // Rebuild 3D geometry whenever layer, bank, or selection changes
  useEffect(() => {
    const h = handlesRef.current;
    if (!h) return;

    const { dynamicGroup } = h;
    // Dispose old children
    while (dynamicGroup.children.length > 0) {
      const child = dynamicGroup.children.pop()!;
      child.traverse((obj) => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        const mat = (obj as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
    }

    const pickables: THREE.Object3D[] = [];
    const hitMeta = new Map<THREE.Object3D, OrbitHitMeta>();

    const sectorCount = Math.max(1, Math.min(ORBIT_BANK_SIZE, layer.slots));
    const sectorAngle = (Math.PI * 2) / sectorCount;
    const angleGap = Math.min(0.065, sectorAngle * 0.12);

    // 1. Equal-angle radial routed sectors (4 concentric rings: gate, up, down, router)
    for (let j = 0; j < bank.count; j++) {
      const slotIdx = bank.startSlot + j;
      const startA = j * sectorAngle + angleGap * 0.5;
      const endA = (j + 1) * sectorAngle - angleGap * 0.5;
      const isSlotSelected = selectedSlot === slotIdx;

      for (const role of ROUTED_ROLES) {
        const ring = ROLE_RINGS[role];
        const row = rowLookup.get(`${slotIdx}:${role}`);
        const isExactSelected = isSlotSelected && selectedRole === role;

        if (row) {
          const height = isExactSelected ? 0.72 : isSlotSelected ? 0.42 : 0.24;
          const geo = createRingSectorGeometry(ring.inner, ring.outer, startA, endA, height);
          const mat = new THREE.MeshStandardMaterial({
            color: new THREE.Color(ring.color),
            roughness: isExactSelected ? 0.22 : 0.42,
            metalness: isExactSelected ? 0.45 : 0.25,
            emissive: new THREE.Color(isExactSelected ? ring.color : ring.emissive),
            emissiveIntensity: isExactSelected ? 0.55 : isSlotSelected ? 0.3 : 0.14,
          });
          const mesh = new THREE.Mesh(geo, mat);
          dynamicGroup.add(mesh);
          pickables.push(mesh);
          hitMeta.set(mesh, { slot: slotIdx, role, row });

          if (isExactSelected) {
            const edges = new THREE.EdgesGeometry(geo, 20);
            const line = new THREE.LineSegments(
              edges,
              new THREE.LineBasicMaterial({ color: '#f8fafc' }),
            );
            dynamicGroup.add(line);
          }
        } else {
          // Unestablished role: hollow outlined wireframe slot (never active weights)
          const height = isExactSelected ? 0.22 : 0.1;
          const geo = createRingSectorGeometry(ring.inner, ring.outer, startA, endA, height);
          const ghostMat = new THREE.MeshBasicMaterial({
            color: '#1e293b',
            transparent: true,
            opacity: isExactSelected ? 0.28 : 0.08,
            depthWrite: false,
          });
          const ghostMesh = new THREE.Mesh(geo, ghostMat);
          dynamicGroup.add(ghostMesh);
          pickables.push(ghostMesh);
          hitMeta.set(ghostMesh, { slot: slotIdx, role });

          const edges = new THREE.EdgesGeometry(geo, 18);
          const outline = new THREE.LineSegments(
            edges,
            new THREE.LineBasicMaterial({
              color: isExactSelected ? '#f8fafc' : isSlotSelected ? '#94a3b8' : '#475569',
            }),
          );
          dynamicGroup.add(outline);
        }
      }
    }

    // 2. Central hub pedestal + Shared-Expert Core Pillars (slot === null)
    const hubRingGeo = new THREE.RingGeometry(1.75, 1.92, 48);
    hubRingGeo.rotateX(-Math.PI / 2);
    const hubRingMat = new THREE.MeshBasicMaterial({
      color: sharedRows.length > 0 ? '#a855f7' : '#334155',
      side: THREE.DoubleSide,
      transparent: true,
      opacity: sharedRows.length > 0 ? 0.6 : 0.35,
    });
    const hubRing = new THREE.Mesh(hubRingGeo, hubRingMat);
    hubRing.position.y = 0.01;
    dynamicGroup.add(hubRing);

    if (sharedRows.length > 0) {
      const nShared = sharedRows.length;
      const coreR = nShared === 1 ? 0 : 0.92;
      sharedRows.forEach((row, idx) => {
        const angle = (idx / nShared) * Math.PI * 2 - Math.PI / 4;
        const px = Math.cos(angle) * coreR;
        const pz = Math.sin(angle) * coreR;
        const isSelected = selectedSlot === null && selectedRole === row.role;
        const hPillar = isSelected ? 2.15 : 1.55;
        const colHex = SHARED_COLOR[row.role] ?? '#c084fc';

        const pillarGeo = new THREE.CylinderGeometry(0.34, 0.4, hPillar, 6);
        const pillarMat = new THREE.MeshStandardMaterial({
          color: new THREE.Color(colHex),
          roughness: 0.22,
          metalness: 0.52,
          emissive: new THREE.Color(colHex),
          emissiveIntensity: isSelected ? 0.65 : 0.28,
        });
        const pillar = new THREE.Mesh(pillarGeo, pillarMat);
        pillar.position.set(px, hPillar * 0.5, pz);
        dynamicGroup.add(pillar);
        pickables.push(pillar);
        hitMeta.set(pillar, { slot: null, role: row.role, row });

        // Distinct glowing halo cap on shared core pillar
        const capGeo = new THREE.TorusGeometry(0.38, 0.045, 8, 24);
        capGeo.rotateX(Math.PI / 2);
        const capMat = new THREE.MeshBasicMaterial({
          color: isSelected ? '#ffffff' : '#f0abfc',
        });
        const cap = new THREE.Mesh(capGeo, capMat);
        cap.position.set(px, hPillar + 0.06, pz);
        dynamicGroup.add(cap);
      });
    } else {
      const coreMarkerGeo = new THREE.CylinderGeometry(0.35, 0.45, 0.12, 6);
      const coreMarkerMat = new THREE.MeshStandardMaterial({
        color: '#1e293b',
        roughness: 0.6,
        metalness: 0.3,
      });
      const coreMarker = new THREE.Mesh(coreMarkerGeo, coreMarkerMat);
      coreMarker.position.y = 0.06;
      dynamicGroup.add(coreMarker);
    }

    h.pickables = pickables;
    h.hitMeta = hitMeta;
    h.requestRender();
  }, [layer, bank, rowLookup, sharedRows, selectedSlot, selectedRole]);

  const accessibleSummary = useMemo(() => {
    const selLabel =
      selectedSlot === null
        ? physicalRoleLabel(selectedRole)
        : `Expert ${selectedSlot}, ${selectedRole}`;
    return `Read-only 3D physical MoE orbit for Layer ${layer.ordinal}. Showing slots ${bank.startSlot} through ${bank.endSlot} of ${layer.slots} routed slots and ${sharedRows.length} shared core pillars. Runtime top-K is unknown. Selected: ${selLabel}. Use Arrow keys to orbit, Shift plus Arrow keys to pan, Plus or Minus to zoom, Home or 0 to reset camera, Left or Right Bracket to step slots, and Enter to focus selection.`;
  }, [layer.ordinal, layer.slots, bank.startSlot, bank.endSlot, sharedRows.length, selectedSlot, selectedRole]);

  const liveAnnouncement = useMemo(() => {
    return selectedSlot === null
      ? `Layer ${layer.ordinal}, ${physicalRoleLabel(selectedRole)} shared core pillar.`
      : `Layer ${layer.ordinal}, Expert ${selectedSlot}, ${selectedRole} projection.`;
  }, [layer.ordinal, selectedSlot, selectedRole]);

  const accessibleControls = useAccessibleOrbitControls({
    canvasElement,
    getController: () => {
      const h = handlesRef.current;
      return h ? { camera: h.camera, controls: h.controls, requestRender: h.requestRender } : null;
    },
    label: `3D Physical MoE Orbit for Layer ${layer.ordinal}`,
    liveAnnouncement,
    onResetView: () => handlesRef.current?.fitCamera(),
    onStepItem: (delta) => {
      if (selectedSlot === null) {
        if (sharedRows.length > 0) {
          const cur = sharedRows.findIndex((r) => r.role === selectedRole);
          const next = (cur + delta + sharedRows.length) % sharedRows.length;
          onSelectRef.current(null, sharedRows[next].role);
          return `Selected ${physicalRoleLabel(sharedRows[next].role)}`;
        }
        onSelectRef.current(0, 'gate');
        return 'Selected Expert 0';
      }
      const nextSlot = (selectedSlot + delta + layer.slots) % layer.slots;
      onSelectRef.current(nextSlot, selectedRole);
      return `Selected Layer ${layer.ordinal}, Expert ${nextSlot}`;
    },
    onActivateItem: () => {
      onOpenRef.current?.();
      return 'Opened selected descriptor details';
    },
  });

  // Also support 'r'/'R' for camera reset matching native RouteFieldPlate
  useEffect(() => {
    const el = canvasElement;
    if (!el) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.key === 'r' || e.key === 'R') && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        handlesRef.current?.fitCamera();
        accessibleControls.announce('Reset orbit camera');
      }
    };
    el.addEventListener('keydown', onKeyDown);
    return () => el.removeEventListener('keydown', onKeyDown);
  }, [canvasElement, accessibleControls]);

  return (
    <Accessible3DViewport
      summary={accessibleSummary}
      controlsApi={accessibleControls}
      className="relative w-full h-[380px] sm:h-[430px] rounded-xl border border-border-strong bg-surface-deep overflow-hidden select-none"
      dataTestId="physical-moe-orbit-3d"
      controlsOffsetClassName="bottom-3 right-3"
      canStepItems={layer.slots > 0}
      canActivateItem={true}
      activateLabel="Inspect Slice"
      itemNoun="expert"
    >
      <div ref={mountRef} className="absolute inset-0" />

      {/* Top HUD */}
      <div className="pointer-events-none absolute top-0 left-0 right-0 px-3 py-2.5 bg-gradient-to-b from-surface-deep/95 via-surface-deep/65 to-transparent flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-accent-cyan-bright font-semibold uppercase tracking-wider">
            Physical Orbit 3D
          </span>
          <span className="text-text-muted">
            L{layer.ordinal} · E{bank.startSlot}–E{bank.endSlot} / {layer.slots}
          </span>
          {sharedRows.length > 0 && (
            <span className="px-1.5 py-0.5 rounded bg-surface-violet border border-accent-violet/50 text-accent-violet-soft text-[10px]">
              {sharedRows.length} Shared Core {sharedRows.length === 1 ? 'Pillar' : 'Pillars'}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={() => handlesRef.current?.fitCamera()}
          aria-label="Reset 3D orbit camera"
          className="pointer-events-auto inline-flex items-center gap-1 px-2 py-1 rounded bg-surface hover:bg-surface-elevated border border-control-border text-text-primary text-[10px] cursor-pointer"
        >
          <RotateCcw className="w-3 h-3" aria-hidden="true" />
          <span>Reset view</span>
        </button>
      </div>

      {/* Hover readout */}
      {hovered && (
        <div
          className="pointer-events-none absolute top-11 left-3 z-20 px-2.5 py-1.5 rounded bg-obsidian border border-control-border text-[11px] font-mono text-text-bright shadow-lg"
          data-testid="physical-orbit-hover"
        >
          <div className="font-semibold text-accent-cyan-soft">
            {hovered.slot === null
              ? `${physicalRoleLabel(hovered.role)} (Shared Core)`
              : `Expert ${hovered.slot} · ${physicalRoleLabel(hovered.role)}`}
          </div>
          <div className="text-[10px] text-text-on-tint">
            {hovered.row
              ? `${formatBytes(hovered.row.byteLength)} · ${hovered.row.shape.join(' × ')} · ${hovered.row.dtype}`
              : 'Unestablished local descriptor (hollow slot)'}
          </div>
        </div>
      )}

      {/* Bottom Legend & Honest Telemetry Notice */}
      <div className="pointer-events-none absolute bottom-2 left-3 right-28 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] font-mono text-text-on-tint bg-surface-deep/80 px-2 py-1 rounded">
        <span className="inline-flex items-center gap-1">
          <span className="w-2 h-2 rounded-xs bg-status-nominal-soft" /> Gate
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="w-2 h-2 rounded-xs bg-accent-sky" /> Up
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="w-2 h-2 rounded-xs bg-accent-violet-soft" /> Down
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="w-2 h-2 rounded-xs bg-accent-amber" /> Router
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="w-2 h-2 rounded-xs border border-control-border bg-transparent" /> Unestablished
        </span>
        {sharedRows.length > 0 && (
          <span className="inline-flex items-center gap-1 text-accent-violet-soft">
            <span className="w-2 h-2 rounded-full bg-accent-violet" /> Shared Core
          </span>
        )}
        <span className="text-accent-amber-soft ml-auto">
          Equal sectors = stored slots · Top-K: Unknown
        </span>
      </div>

      {contextLost && (
        <div className="absolute inset-0 flex items-center justify-center bg-obsidian text-xs font-mono text-accent-amber-soft">
          WebGL context lost — switch to 2D Table or reload.
        </div>
      )}
    </Accessible3DViewport>
  );
}
