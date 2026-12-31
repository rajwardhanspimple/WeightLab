import React, { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Binary, ChevronRight } from 'lucide-react';
import {
  CameraTransitionState,
  createCameraTransition,
  stepCameraTransition,
  Vec3Tuple,
} from '../../core/visualization/cameraTransition';
import {
  buildSpatialBreadcrumbs,
  resolveActiveSpatialLevel,
  SpatialLevel,
} from '../../core/visualization/spatialNavigation';
import { probeSoftwareWebGL } from '../../core/visualization/threeDispose';
import type { StudioLens, WeightLabStore } from '../../state/useWeightLabStore';
import { Accessible3DViewport } from './Accessible3DViewport';
import { useAccessibleOrbitControls } from './useAccessibleOrbitControls';
import {
  StageAccessibilityConfig,
  StageCameraConfig,
  StagePointerHandlers,
  WebGLStageContext,
  WebGLStageController,
} from './webglStageContext';

import { Scene3DModel } from './Scene3DModel';

const Scene3DNeurons = lazy(() =>
  import('./Scene3DNeurons').then((m) => ({ default: m.Scene3DNeurons })),
);
const Scene3DHeightmap = lazy(() =>
  import('./Scene3DHeightmap').then((m) => ({ default: m.Scene3DHeightmap })),
);
const Scene3DTensorEditor = lazy(() =>
  import('./Scene3DTensorEditor').then((m) => ({ default: m.Scene3DTensorEditor })),
);

export type Active3DLens = '3d-model' | '3d-neurons' | '3d-heightmap';

export interface PersistentWebGLStageProps {
  visible: boolean;
  activeLens: Active3DLens;
  store: WeightLabStore;
  activeGradFloats: Float32Array | null;
  gradientLearningRate: number;
  editing3DTensorName: string | null;
  onSetEditing3DTensorName: (name: string | null) => void;
  onSwitchStudioLens: (lens: StudioLens) => void;
  onOpenBinaryStack: (isolateTensor: boolean) => void;
}

function detectSoftwareWebGL(renderer: THREE.WebGLRenderer): boolean {
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (!ext) return false;
    const info = `${gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? ''} ${gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? ''}`.toLowerCase();
    return /swiftshader|llvmpipe|softpipe|software|microsoft basic|mesa offscreen/.test(info);
  } catch {
    return false;
  }
}

export const PersistentWebGLStage: React.FC<PersistentWebGLStageProps> = ({
  visible,
  activeLens,
  store,
  activeGradFloats,
  gradientLearningRate,
  editing3DTensorName,
  onSetEditing3DTensorName,
  onSwitchStudioLens,
  onOpenBinaryStack,
}) => {
  const {
    model: storeModel,
    selectedTensorName,
    activeTensor,
    activeFloats,
    modifiedTensorNames,
    promotedDtypes,
    colormap,
    selectedCell,
    selectedRegion,
    selectedByteOffset,
    selectedBitIndex,
    blastRadiusCoords,
    heightSource,
    journal,
    hydrationRevision,
    getBaseRawBytes,
    getResolvedRawBytes,
    getResolvedFloats,
    getResolvedDtype,
    selectTensor: onSelectTensor,
    setSelectedCell,
    setSelectedRegion,
    setHeightSource: onChangeHeightSource,
    setSelectedByteOffset: onSetSelectedByteOffset,
    setSelectedBitIndex: onSetSelectedBitIndex,
    flipRawTensorBit: onFlipRawBit,
    patchRawTensorByte: onPatchRawByte,
    editSingleCellFloat: onEditSingleCellFloat,
  } = store;
  const model = storeModel!;
  const editRevision = journal.length + hydrationRevision;
  const onSelectCell = useCallback((row: number, col: number) => setSelectedCell({ row, col }), [setSelectedCell]);
  const onSelectCellWithOuter = useCallback(
    (row: number, col: number, outerIndex: number) => {
      setSelectedRegion((prev) => ({ ...prev, outerIndex }));
      setSelectedCell({ row, col });
    },
    [setSelectedCell, setSelectedRegion],
  );
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [stageController, setStageController] = useState<WebGLStageController | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const [a11yConfig, setA11yConfig] = useState<StageAccessibilityConfig | null>(null);
  const [explicitLevel, setExplicitLevel] = useState<SpatialLevel | null>(null);
  const [spatialFocusReq, setSpatialFocusReq] = useState<{ level: SpatialLevel; seq: number } | null>(null);
  const focusSeqRef = useRef(0);

  const pointerHandlersRef = useRef<StagePointerHandlers | null>(null);
  const resizeHandlerRef = useRef<((w: number, h: number, canvasHeight: number) => void) | null>(null);
  const a11yConfigRef = useRef<StageAccessibilityConfig | null>(null);
  a11yConfigRef.current = a11yConfig;

  // Mount ONE persistent WebGLRenderer, Scene, Camera, OrbitControls, Lighting & PMREM environment
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x07090e);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 260);
    camera.position.set(16, 10, 22);

    const probedSoftwareGl = probeSoftwareWebGL();
    const renderer = new THREE.WebGLRenderer({
      antialias: !probedSoftwareGl,
      powerPreference: 'high-performance',
      alpha: false,
      preserveDrawingBuffer: true,
    });
    const isSoftwareWebGL = probedSoftwareGl || detectSoftwareWebGL(renderer);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.02;
    renderer.shadowMap.enabled = !isSoftwareWebGL;
    renderer.setPixelRatio(isSoftwareWebGL ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    const canvas = renderer.domElement;
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.style.display = 'block';
    canvas.dataset.testid = 'persistent-webgl-canvas';
    container.appendChild(canvas);

    // Standardized PBR lighting & environment across all 3D scene modules
    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envTarget = pmrem.fromScene(roomEnv, 0.04);
    roomEnv.dispose();
    scene.environment = envTarget.texture;

    const hemiLight = new THREE.HemisphereLight(0x7dd3fc, 0x0b1220, 0.72);
    const keyLight = new THREE.DirectionalLight(0xfff4e6, 1.2);
    keyLight.position.set(10, 16, 12);
    const fillLight = new THREE.DirectionalLight(0x06b6d4, 0.55);
    fillLight.position.set(-10, 8, -10);
    scene.add(hemiLight, keyLight, fillLight);

    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = !isSoftwareWebGL;
    controls.dampingFactor = 0.08;
    controls.minDistance = 0.55;
    controls.maxDistance = 160;
    controls.target.set(0, 0, 0);
    controls.update();

    let disposed = false;
    let pendingRaf = 0;
    let needsRender = false;
    let drawing = false;
    let activeTransition: CameraTransitionState | null = null;

    const afterDraw = (done: () => void) => {
      if (!isSoftwareWebGL) return done();
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const sync = typeof gl.fenceSync === 'function' ? gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0) : null;
      if (!sync) return void setTimeout(done, 16);
      gl.flush();
      const t0 = performance.now();
      const poll = () => {
        if (disposed) return gl.deleteSync(sync);
        const s = gl.clientWaitSync(sync, 0, 0);
        if (s === gl.ALREADY_SIGNALED || s === gl.CONDITION_SATISFIED || s === gl.WAIT_FAILED || performance.now() - t0 > 450) {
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

      if (activeTransition) {
        const step = stepCameraTransition(activeTransition, performance.now());
        camera.position.set(step.pos[0], step.pos[1], step.pos[2]);
        controls.target.set(step.target[0], step.target[1], step.target[2]);
        if (step.done) {
          activeTransition = null;
        } else {
          needsRender = true;
        }
      }

      controls.update();
      renderer.render(scene, camera);
      afterDraw(() => {
        drawing = false;
        if ((needsRender || activeTransition) && !disposed) {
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

    const renderNow = () => {
      if (disposed) return;
      controls.update();
      renderer.render(scene, camera);
    };

    const cancelCameraTransition = () => {
      activeTransition = null;
    };

    const transitionCamera = (
      pos: Vec3Tuple,
      target: Vec3Tuple,
      opts?: { durationMs?: number; immediate?: boolean },
    ) => {
      const startPos: Vec3Tuple = [camera.position.x, camera.position.y, camera.position.z];
      const startTarget: Vec3Tuple = [controls.target.x, controls.target.y, controls.target.z];
      const tr = createCameraTransition(startPos, pos, startTarget, target, performance.now(), opts);
      if (tr.durationMs <= 0) {
        activeTransition = null;
        camera.position.set(pos[0], pos[1], pos[2]);
        controls.target.set(target[0], target[1], target[2]);
        controls.update();
        requestRender();
        return;
      }
      activeTransition = tr;
      requestRender();
    };

    const setCameraConfig = (cfg: StageCameraConfig) => {
      let dirty = false;
      for (const k of ['fov', 'near', 'far'] as const) {
        if (cfg[k] !== undefined && camera[k] !== cfg[k]) {
          camera[k] = cfg[k]!;
          dirty = true;
        }
      }
      if (dirty) camera.updateProjectionMatrix();
      if (cfg.minDistance !== undefined) controls.minDistance = cfg.minDistance;
      if (cfg.maxDistance !== undefined) controls.maxDistance = cfg.maxDistance;
    };

    const setSceneFog = (fog: THREE.Fog | THREE.FogExp2 | null) => {
      scene.fog = fog;
    };

    controls.addEventListener('start', cancelCameraTransition);
    controls.addEventListener('change', requestRender);

    const onContextLost = (e: Event) => { e.preventDefault(); setContextLost(true); };
    const onContextRestored = () => { setContextLost(false); requestRender(); };
    const pointerBindings: [string, EventListener][] = [
      ['pointerdown', (e) => pointerHandlersRef.current?.onPointerDown?.(e as PointerEvent)],
      ['pointerup', (e) => pointerHandlersRef.current?.onPointerUp?.(e as PointerEvent)],
      ['pointermove', (e) => pointerHandlersRef.current?.onPointerMove?.(e as PointerEvent)],
      ['pointerleave', (e) => pointerHandlersRef.current?.onPointerLeave?.(e as PointerEvent)],
      ['dblclick', (e) => pointerHandlersRef.current?.onDoubleClick?.(e as MouseEvent)],
      ['webglcontextlost', onContextLost],
      ['webglcontextrestored', onContextRestored],
    ];
    for (const [evt, fn] of pointerBindings) canvas.addEventListener(evt, fn);

    let lastW = width;
    let lastH = height;
    const ro = new ResizeObserver(() => {
      if (disposed) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w <= 0 || h <= 0) return;
      if (w === lastW && h === lastH) return;
      lastW = w;
      lastH = h;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      resizeHandlerRef.current?.(w, h, canvas.height);
      requestRender();
    });
    ro.observe(container);

    const controller: WebGLStageController = {
      renderer,
      scene,
      camera,
      controls,
      canvasElement: canvas,
      maxAnisotropy: renderer.capabilities.getMaxAnisotropy(),
      isSoftwareWebGL,
      contextLost: false,
      requestRender,
      renderNow,
      afterDraw,
      transitionCamera,
      cancelCameraTransition,
      setCameraConfig,
      setSceneFog,
      setPointerHandlers: (handlers) => {
        pointerHandlersRef.current = handlers;
      },
      setResizeHandler: (handler) => {
        resizeHandlerRef.current = handler;
      },
      setAccessibilityConfig: (config) => {
        setA11yConfig(config);
      },
    };
    setStageController(controller);

    return () => {
      disposed = true;
      activeTransition = null;
      if (pendingRaf) cancelAnimationFrame(pendingRaf);
      ro.disconnect();
      controls.removeEventListener('start', cancelCameraTransition);
      controls.removeEventListener('change', requestRender);
      for (const [evt, fn] of pointerBindings) canvas.removeEventListener(evt, fn);
      controls.dispose();
      scene.environment = null;
      envTarget.dispose();
      pmrem.dispose();
      renderer.dispose();
      if (canvas.parentNode === container) {
        container.removeChild(canvas);
      }
      setStageController(null);
    };
  }, []);

  // Trigger a clean render + resize sync when returning to the 3D stage from a non-3D lens (e.g. BinaryStack)
  useEffect(() => {
    if (!visible || !stageController) return;
    const container = containerRef.current;
    if (container && container.clientWidth > 0 && container.clientHeight > 0) {
      const w = container.clientWidth;
      const h = container.clientHeight;
      stageController.camera.aspect = w / h;
      stageController.camera.updateProjectionMatrix();
      stageController.renderer.setSize(w, h, false);
      resizeHandlerRef.current?.(w, h, stageController.canvasElement.height);
    }
    stageController.requestRender();
  }, [visible, stageController]);

  const activeSpatialLevel = useMemo(
    () => resolveActiveSpatialLevel(activeLens, editing3DTensorName, explicitLevel),
    [activeLens, editing3DTensorName, explicitLevel],
  );

  const breadcrumbs = useMemo(
    () =>
      buildSpatialBreadcrumbs({
        model,
        activeTensor,
        resolvedDtype: activeTensor ? getResolvedDtype(activeTensor.name) : undefined,
        rawByteLength: activeTensor ? getResolvedRawBytes(activeTensor.name).length : undefined,
        selectedRegion,
        selectedCell,
        selectedByteOffset,
        selectedBitIndex,
        activeLevel: activeSpatialLevel,
      }),
    [
      model,
      activeTensor,
      getResolvedDtype,
      getResolvedRawBytes,
      selectedRegion,
      selectedCell,
      selectedByteOffset,
      selectedBitIndex,
      activeSpatialLevel,
      editRevision,
    ],
  );

  const handleBreadcrumbJump = useCallback(
    (level: SpatialLevel) => {
      setExplicitLevel(level);
      if (level === 'model' || level === 'layer' || level === 'component' || level === 'tensor') {
        if (editing3DTensorName) onSetEditing3DTensorName(null);
        if (activeLens !== '3d-model') onSwitchStudioLens('3d-model');
        focusSeqRef.current += 1;
        setSpatialFocusReq({ level, seq: focusSeqRef.current });
      } else if (level === 'region' || level === 'weight') {
        if (editing3DTensorName) onSetEditing3DTensorName(null);
        if (activeTensor) {
          onSwitchStudioLens('3d-heightmap');
        }
      } else if (level === 'byte' || level === 'bit') {
        if (activeTensor) {
          onSetEditing3DTensorName(activeTensor.name);
          if (activeLens !== '3d-model') onSwitchStudioLens('3d-model');
        }
      }
    },
    [activeLens, activeTensor, editing3DTensorName, onSetEditing3DTensorName, onSwitchStudioLens],
  );

  const accessibleControls = useAccessibleOrbitControls({
    canvasElement: stageController?.canvasElement ?? null,
    getController: () =>
      stageController
        ? {
            camera: stageController.camera,
            controls: stageController.controls,
            requestRender: stageController.requestRender,
          }
        : null,
    label: a11yConfig?.label ?? `3D Studio viewport for ${model.fileName}`,
    liveAnnouncement: a11yConfig?.liveAnnouncement,
    onResetView: () => a11yConfigRef.current?.onResetView(),
    onStepItem: (delta) => a11yConfigRef.current?.onStepItem?.(delta),
    onActivateItem: () => a11yConfigRef.current?.onActivateItem?.(),
  });

  const activeTestId =
    a11yConfig?.dataTestId ??
    (editing3DTensorName && activeLens === '3d-model'
      ? 'scene-3d-tensor-editor'
      : activeLens === '3d-neurons'
        ? 'scene-3d-neurons'
        : activeLens === '3d-heightmap'
          ? 'scene-3d-heightmap'
          : 'scene-3d-model');

  return (
    <div
      className={visible ? 'w-full h-full flex flex-col min-h-0 bg-[#07090E]' : 'hidden'}
      aria-hidden={!visible}
      inert={!visible ? true : undefined}
      data-testid="persistent-webgl-stage"
    >
      {/* 8-Level Interactive Spatial Hierarchy Breadcrumb Bar */}
      <nav
        aria-label="Spatial hierarchy breadcrumb"
        data-testid="spatial-breadcrumb-bar"
        className="shrink-0 px-2.5 py-1 border-b border-border-subtle bg-[#0E131D] flex items-center justify-between gap-2 text-[10px] font-mono"
      >
        <ol className="flex items-center gap-0.5 min-w-0 flex-1 overflow-x-auto">
          {breadcrumbs.map((item, idx) => (
            <li key={item.level} className="flex items-center gap-0.5 shrink-0">
              {idx > 0 && <ChevronRight className="w-2.5 h-2.5 text-[#475569] shrink-0" aria-hidden="true" />}
              <button
                type="button"
                disabled={!item.available}
                aria-current={item.active ? 'location' : undefined}
                title={item.fullTitle}
                data-testid={`spatial-crumb-${item.level}`}
                onClick={() => handleBreadcrumbJump(item.level)}
                className={`px-1 py-0.5 rounded flex items-center gap-1 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                  item.active
                    ? 'bg-[#06B6D4]/20 text-[#22D3EE] border border-[#06B6D4]/50 font-semibold'
                    : 'text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-[#141B29] border border-transparent'
                }`}
              >
                <span className="text-[9px] uppercase tracking-wider text-[#94A3B8]">{item.kindLabel}</span>
                <span className="truncate" style={{ maxWidth: 96 }}>{item.valueLabel}</span>
              </button>
            </li>
          ))}
        </ol>

        <button
          type="button"
          data-testid="stage-open-binary-stack"
          onClick={() => onOpenBinaryStack(Boolean(editing3DTensorName))}
          title="Open matching tensor and byte offset in accessible Binary Stack"
          className="shrink-0 px-2 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#CBD5E1] hover:text-[#22D3EE] flex items-center gap-1 cursor-pointer transition-colors"
        >
          <Binary className="w-3 h-3 text-[#22D3EE]" aria-hidden="true" />
          <span>Binary Stack</span>
        </button>
      </nav>

      {/* Persistent Single-Canvas Accessible 3D Viewport */}
      <div className="flex-1 min-h-0 relative">
        <Accessible3DViewport
          summary={a11yConfig?.summary ?? `3D Studio stage for ${model.fileName}.`}
          controlsApi={accessibleControls}
          dataTestId={activeTestId}
          controlsOffsetClassName={a11yConfig?.controlsOffsetClassName}
          canStepItems={a11yConfig?.canStepItems ?? true}
          canActivateItem={a11yConfig?.canActivateItem ?? true}
          activateLabel={a11yConfig?.activateLabel ?? 'Activate Item'}
          itemNoun={a11yConfig?.itemNoun ?? 'item'}
        >
          {/* Persistent WebGL canvas mount point */}
          <div ref={containerRef} className="w-full h-full" />

          {contextLost && (
            <div className="absolute inset-0 z-30 flex items-center justify-center bg-[#07090E]/90 text-xs font-mono text-[#F59E0B]">
              WebGL context lost — awaiting browser restore...
            </div>
          )}

          {/* Active Lazy Scene Module (attaches its THREE.Group to stage.scene & renders HUD overlay) */}
          <WebGLStageContext.Provider value={stageController}>
            <Suspense
              fallback={
                <div
                  data-testid="lens-loading"
                  className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center bg-[#07090E]/90 text-xs font-mono text-[#94A3B8]"
                >
                  Loading 3D scene module...
                </div>
              }
            >
              {activeLens === '3d-model' &&
                (editing3DTensorName && activeTensor ? (
                  <Scene3DTensorEditor
                    tensor={activeTensor}
                    resolvedDtype={getResolvedDtype(activeTensor.name)}
                    rawBytes={getResolvedRawBytes(activeTensor.name)}
                    baseRawBytes={getBaseRawBytes(activeTensor.name)}
                    floats={activeFloats}
                    selectedCell={selectedCell}
                    selectedOuterIndex={selectedRegion.outerIndex}
                    selectedByteOffset={selectedByteOffset}
                    selectedBitIndex={selectedBitIndex}
                    isReadOnly={model.isReadOnly}
                    editRevision={editRevision}
                    onSelectCell={onSelectCellWithOuter}
                    onSyncByteBit={(byteIdx, bitIdx) => {
                      onSetSelectedByteOffset(byteIdx);
                      onSetSelectedBitIndex(bitIdx);
                    }}
                    onFlipRawBit={onFlipRawBit}
                    onPatchRawByte={onPatchRawByte}
                    onEditSingleCellFloat={onEditSingleCellFloat}
                    onBackToFullModel={() => {
                      setExplicitLevel('tensor');
                      onSetEditing3DTensorName(null);
                    }}
                    onOpenBinaryStack={() => onOpenBinaryStack(true)}
                  />
                ) : (
                  <Scene3DModel
                    model={model}
                    selectedTensorName={selectedTensorName}
                    modifiedTensorNames={modifiedTensorNames}
                    colormap={colormap}
                    selectedCell={selectedCell}
                    blastRadiusCoords={blastRadiusCoords}
                    editRevision={editRevision}
                    spatialFocusRequest={spatialFocusReq}
                    getResolvedRawBytes={getResolvedRawBytes}
                    getResolvedFloats={getResolvedFloats}
                    getResolvedDtype={promotedDtypes.size ? getResolvedDtype : undefined}
                    onSelectTensor={(name) => {
                      setExplicitLevel('tensor');
                      onSelectTensor(name);
                    }}
                    onOpenTensor3DEditor={(name) => {
                      if (name !== selectedTensorName) onSelectTensor(name);
                      setExplicitLevel('bit');
                      onSetEditing3DTensorName(name);
                    }}
                    onDrillToHeightmap={(name) => {
                      onSelectTensor(name);
                      setExplicitLevel('weight');
                      onSwitchStudioLens('3d-heightmap');
                    }}
                  />
                ))}

              {activeLens === '3d-neurons' && (
                <Scene3DNeurons
                  model={model}
                  selectedTensorName={selectedTensorName}
                  modifiedTensorNames={modifiedTensorNames}
                  colormap={colormap}
                  editRevision={editRevision}
                  getResolvedFloats={getResolvedFloats}
                  getResolvedRawBytes={getResolvedRawBytes}
                  getResolvedDtype={getResolvedDtype}
                  selectedOuterIndex={selectedRegion.outerIndex}
                  onSelectTensor={onSelectTensor}
                  onSelectCell={onSelectCellWithOuter}
                  onOpenTensor3DEditor={(name) => {
                    if (name !== selectedTensorName) onSelectTensor(name);
                    setExplicitLevel('bit');
                    onSetEditing3DTensorName(name);
                    onSwitchStudioLens('3d-model');
                  }}
                />
              )}

              {activeLens === '3d-heightmap' && activeTensor && (
                <Scene3DHeightmap
                  tensor={activeTensor}
                  values={activeFloats}
                  gradValues={activeGradFloats}
                  heightSource={heightSource}
                  outerIndex={selectedRegion.outerIndex}
                  learningRate={gradientLearningRate}
                  onChangeHeightSource={onChangeHeightSource}
                  colormap={colormap}
                  selectedCell={selectedCell}
                  blastRadiusCoords={blastRadiusCoords}
                  onSelectCell={onSelectCell}
                />
              )}
            </Suspense>
          </WebGLStageContext.Provider>
        </Accessible3DViewport>
      </div>
    </div>
  );
};
