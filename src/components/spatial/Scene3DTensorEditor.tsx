import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  ArrowLeft,
  Binary,
  ChevronLeft,
  ChevronRight,
  Code2,
  MousePointerClick,
  RotateCcw,
  Zap,
} from 'lucide-react';
import { GLYPH_ATLAS_CHARS, GLYPH_ATLAS_COUNT } from '../../core/visualization/binary3DLayout';
import { formatBytes } from '../../core/visualization/colormaps';
import { parseStrictFiniteNumber } from '../../core/editing/numericInputValidation';
import {
  buildTensorEditor3DData,
  collectDirtyEditorByteIndices,
  computeTensorEditorSelectionBoxes,
  describeTensorByte,
  byteIndexForPhysicalCell,
  formatTensorBytecodeLine,
  patchTensorEditorByteGlyphs,
  TENSOR_EDITOR_BYTES_PER_SLICE,
  TensorEditorPickHitbox,
  TensorEditorViewMode,
} from '../../core/visualization/tensorEditor3DLayout';
import { TensorRecord } from '../../core/types';
import {
  createBoxEdgesGeometry,
  createInstancedPlaneGeometry,
  disposeGroupChildren,
  disposeObject3D,
  probeSoftwareWebGL,
} from '../../core/visualization/threeDispose';
import { Accessible3DViewport } from './Accessible3DViewport';
import { useAccessibleOrbitControls } from './useAccessibleOrbitControls';

interface Scene3DTensorEditorProps {
  tensor: TensorRecord;
  resolvedDtype: string;
  rawBytes: Uint8Array;
  baseRawBytes?: Uint8Array;
  floats: Float32Array;
  selectedCell: { row: number; col: number };
  selectedOuterIndex:number;
  isReadOnly: boolean;
  editRevision: number;
  onSelectCell: (row: number, col: number, outerIndex:number) => void;
  onFlipRawBit: (tensorName: string, byteIndex: number, bitIndexFromMsb: number) => void;
  onPatchRawByte: (tensorName: string, byteIndex: number, newByteValue: number) => void;
  onEditSingleCellFloat: (row: number, col: number, newValue: number) => void;
  onBackToFullModel: () => void;
}

function isSoftwareGlContext(gl: WebGLRenderingContext | WebGL2RenderingContext | null): boolean {
  try {
    if (!gl) return false;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (!ext) return false;
    const info = `${gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? ''} ${gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? ''}`.toLowerCase();
    return /swiftshader|llvmpipe|software|microsoft basic|mesa offscreen/.test(info);
  } catch {
    return false;
  }
}

function createEditorGlyphAtlas(maxAnisotropy: number): THREE.CanvasTexture {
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
    ctx.shadowColor = 'rgba(255, 255, 255, 0.45)';
    ctx.shadowBlur = 4;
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

function createEditorLabelSprite(
  title: string,
  subtitle: string,
  isHighlight: boolean,
  maxAnisotropy: number,
  centered = true,
): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 768;
  canvas.height = 108;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.textAlign = centered ? 'center' : 'left';
    ctx.textBaseline = 'middle';
    const x = centered ? canvas.width * 0.5 : 14;
    ctx.font = '700 28px ui-monospace, "JetBrains Mono", Consolas, monospace';
    ctx.fillStyle = isHighlight ? '#22D3EE' : '#94A3B8';
    ctx.fillText(title, x, 34, canvas.width - 28);

    ctx.font = '500 21px ui-monospace, "JetBrains Mono", Consolas, monospace';
    const mutedTextColor =
      (typeof document !== 'undefined'
        ? getComputedStyle(document.documentElement).getPropertyValue('--color-text-muted').trim()
        : '') || '#94A3B8';
    ctx.fillStyle = isHighlight ? '#CBD5E1' : mutedTextColor;
    ctx.fillText(subtitle, x, 72, canvas.width - 28);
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
  sprite.scale.set(8.8, 1.25, 1);
  return sprite;
}

const EDITOR_VERTEX_SHADER = `attribute vec3 aPos;attribute vec2 aScaleChar;attribute vec3 aColor;varying vec2 vUv;varying vec3 vColor;varying float vDepth;uniform float uGlyphCount;void main(){vUv=vec2((uv.x+aScaleChar.y)/uGlyphCount,uv.y);vColor=aColor;vec4 mvCenter=modelViewMatrix*vec4(aPos,1.0);float s=aScaleChar.x;mvCenter.xy+=position.xy*vec2(s,s*1.24);vDepth=-mvCenter.z;gl_Position=projectionMatrix*mvCenter;}`;

const EDITOR_FRAGMENT_SHADER = `uniform sampler2D uAtlas;varying vec2 vUv;varying vec3 vColor;varying float vDepth;void main(){vec4 tex=texture2D(uAtlas,vUv);if(tex.a<0.24)discard;gl_FragColor=vec4(mix(vColor*tex.rgb,vec3(0.027,0.035,0.055),clamp((vDepth-14.0)/48.0,0.0,0.45)),tex.a);}`;

export const Scene3DTensorEditor:React.FC<Scene3DTensorEditorProps>=(props)=>{
 const {tensor,resolvedDtype,selectedCell,selectedOuterIndex,rawBytes}=props;const byte=byteIndexForPhysicalCell(tensor,resolvedDtype,selectedCell.row,selectedCell.col,selectedOuterIndex,rawBytes.length);
 if(byte===null||tensor.wmapTile)return <div data-testid="scene-3d-tensor-editor-unavailable" className="w-full h-full flex items-center justify-center bg-[#07090E] p-5 text-[#CBD5E1] font-mono"><div className="max-w-md space-y-3"><div className="text-sm text-[#F8FAFC]">Selected physical coordinate unavailable</div><p className="text-xs break-all">{tensor.name} · outer {selectedOuterIndex} · [{selectedCell.row},{selectedCell.col}]</p><p className="text-xs">{rawBytes.length.toLocaleString()} own loaded bytes / {tensor.byteLength.toLocaleString()} original declared bytes. No complete own block; no byte or neighboring coordinate is selected. Choose an available explicit cell or load the original source.</p><button type="button" onClick={props.onBackToFullModel} className="bg-[#141B29] border border-[#06B6D4] rounded px-3 py-2 text-xs text-[#22D3EE]">Back to 3D Model</button></div></div>;
 return <ActualTensorByteEditor key={tensor.name+":"+resolvedDtype} {...props}/>;
};
const ActualTensorByteEditor: React.FC<Scene3DTensorEditorProps> = ({
  tensor,
  resolvedDtype,
  rawBytes,
  baseRawBytes,
  floats,
  selectedCell,
  selectedOuterIndex,
  isReadOnly,
  editRevision,
  onSelectCell,
  onFlipRawBit,
  onPatchRawByte,
  onEditSingleCellFloat,
  onBackToFullModel,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [viewMode, setViewMode] = useState<TensorEditorViewMode>('all-binary-hex');
  const [clickMode, setClickMode] = useState<'inspect' | 'flip'>('inspect');
  const [selectedByteIndex, setSelectedByteIndex] = useState<number>(() =>
    byteIndexForPhysicalCell(tensor,resolvedDtype,selectedCell.row,selectedCell.col,selectedOuterIndex,rawBytes.length)!,
  );
  const [selectedBitIndex, setSelectedBitIndex] = useState<number>(0);
  const [hexDraft, setHexDraft] = useState<string>('00');
  const [floatDraft, setFloatDraft] = useState<string>('0');
  const [floatError, setFloatError] = useState<string | null>(null);
  const [hoveredInfo, setHoveredInfo] = useState<{ byteIndex: number; bitIndex: number } | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const [canvasElement, setCanvasElement] = useState<HTMLCanvasElement | null>(null);

  const emittedCell=useRef<string|null>(null);
  const token=`${tensor.name}:${selectedOuterIndex}:${selectedCell.row}:${selectedCell.col}`;
  useEffect(()=>{if(emittedCell.current===token){emittedCell.current=null;return;}const next=byteIndexForPhysicalCell(tensor,resolvedDtype,selectedCell.row,selectedCell.col,selectedOuterIndex,rawBytes.length);if(next!==null){setSelectedByteIndex(next);setSelectedBitIndex(0);}},[token,resolvedDtype,rawBytes.length]);

  const activeByteIndex=selectedByteIndex>=0&&selectedByteIndex<rawBytes.length?selectedByteIndex:byteIndexForPhysicalCell(tensor,resolvedDtype,selectedCell.row,selectedCell.col,selectedOuterIndex,rawBytes.length)!;
  const byteDesc = useMemo(
    () => describeTensorByte(tensor, resolvedDtype, rawBytes, baseRawBytes, floats, activeByteIndex),
    [tensor, resolvedDtype, rawBytes, baseRawBytes, floats, activeByteIndex, editRevision],
  );

  const bytecodeLine = useMemo(
    () => formatTensorBytecodeLine(byteDesc, rawBytes),
    [byteDesc, rawBytes, editRevision],
  );

  useEffect(() => {
    setHexDraft(byteDesc.hex);
    const initial=byteIndexForPhysicalCell(tensor,resolvedDtype,selectedCell.row,selectedCell.col,selectedOuterIndex,rawBytes.length);const flat=selectedOuterIndex*(tensor.logicalShape.at(-2)??1)*(tensor.logicalShape.at(-1)??1)+selectedCell.row*(tensor.logicalShape.at(-1)??1)+selectedCell.col;setFloatDraft(initial===null?"":byteDesc.representativeSharedBlock?(flat<floats.length?String(floats[flat]):""):byteDesc.decodedAvailable?byteDesc.decodedLabel:"");
    setFloatError(null);
  }, [byteDesc.byteIndex,byteDesc.hex,byteDesc.decodedFloat,selectedOuterIndex,selectedCell.row,selectedCell.col]);

  const rawBytesRef = useRef(rawBytes);
  rawBytesRef.current = rawBytes;
  const baseRawBytesRef = useRef(baseRawBytes);
  baseRawBytesRef.current = baseRawBytes;
  const floatsRef = useRef(floats);
  floatsRef.current = floats;

  const activeSliceIndex = Math.floor(activeByteIndex / TENSOR_EDITOR_BYTES_PER_SLICE);

  // Structural 3D layout memo: rebuilds ONLY when tensor, dtype, byte length, viewMode, or visible slice changes.
  // Same-slice byte/bit selections and single-bit edits patch GPU buffers in place without rebuilding sceneData.
  const sceneData = useMemo(
    () =>
      buildTensorEditor3DData({
        tensor,
        dtype: resolvedDtype,
        rawBytes: rawBytesRef.current,
        baseRawBytes: baseRawBytesRef.current,
        floats: floatsRef.current,
        selectedByteIndex: activeSliceIndex * TENSOR_EDITOR_BYTES_PER_SLICE,
        selectedBitIndex: 0,
        viewMode,
        sliceSpread: 1.0,
        includeSelectionHighlight: false,
      }),
    [tensor, resolvedDtype, rawBytes.byteLength, viewMode, activeSliceIndex],
  );

  // Latest refs for WebGL event listeners (never tear down renderer on state updates)
  const pickHitboxesRef = useRef<TensorEditorPickHitbox[]>(sceneData.pickHitboxes);
  pickHitboxesRef.current = sceneData.pickHitboxes;
  const sliceHitboxesRef = useRef(sceneData.sliceHitboxes);
  sliceHitboxesRef.current = sceneData.sliceHitboxes;
  const clickModeRef = useRef(clickMode);
  clickModeRef.current = clickMode;
  const isReadOnlyRef = useRef(isReadOnly);
  isReadOnlyRef.current = isReadOnly;
  const tensorRef = useRef(tensor);
  tensorRef.current = tensor;
  const resolvedDtypeRef = useRef(resolvedDtype);
  resolvedDtypeRef.current = resolvedDtype;
  const bytesPerSliceRef = useRef(sceneData.bytesPerSlice);
  bytesPerSliceRef.current = sceneData.bytesPerSlice;

  const onSelectCellRef = useRef(onSelectCell);
  onSelectCellRef.current = onSelectCell;
  const onFlipRawBitRef = useRef(onFlipRawBit);
  onFlipRawBitRef.current = onFlipRawBit;

  const sceneApiRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    atlasTex: THREE.CanvasTexture;
    glyphMesh: THREE.Mesh | null;
    pickProxyMesh: THREE.InstancedMesh | null;
    sliceProxyMesh: THREE.InstancedMesh | null;
    frameGroup: THREE.Group;
    labelGroup: THREE.Group;
    cursorGroup: THREE.Group;
    byteCursorWire: THREE.LineSegments | null;
    bitCursorWire: THREE.LineSegments | null;
    sliceFrameEntries: Array<{ sliceIndex: number; mat: THREE.LineBasicMaterial }>;
    rowLabelEntries: Array<{ rowStartByte: number; rowEndByte: number; sprite: THREE.Sprite }>;
    appliedByteIndex: number;
    renderedByteSnapshot: Uint8Array;
    appliedBaseRawBytes: Uint8Array | undefined;
    requestRender: () => void;
    setCameraPreset: (preset: 'iso' | 'front' | 'top') => void;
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
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 220);
    camera.position.set(7.4, 3.8, 25.8);

    let isSoftwareGl = probeSoftwareWebGL();

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
      alpha: false,
      preserveDrawingBuffer: true,
    });
    if (!isSoftwareGl && isSoftwareGlContext(renderer.getContext())) {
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
    const atlasTex = createEditorGlyphAtlas(maxAnisotropy);

    const grid = new THREE.GridHelper(32, 32, 0x162033, 0x0c1320);
    grid.position.y = -4.8;
    scene.add(grid);

    const frameGroup = new THREE.Group();
    scene.add(frameGroup);
    const labelGroup = new THREE.Group();
    scene.add(labelGroup);
    const cursorGroup = new THREE.Group();
    scene.add(cursorGroup);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.08;
    controls.maxDistance = 76;
    controls.minDistance = 1.4;
    controls.target.set(-0.3, -0.25, -1.6);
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
        if (needsRender && !disposed) requestRender();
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

    const setCameraPreset = (preset: 'iso' | 'front' | 'top') => {
      if (preset === 'front') {
        camera.position.set(-0.2, -0.2, 24.8);
        controls.target.set(-0.2, -0.25, 0);
      } else if (preset === 'top') {
        camera.position.set(0.01, 26, 0.01);
        controls.target.set(0, 0, -4);
      } else {
        camera.position.set(7.4, 3.8, 25.8);
        controls.target.set(-0.3, -0.25, -1.6);
      }
      controls.update();
      requestRender();
    };

    // High-performance 3D bit & byte raycasting
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };

    const raycastBitOrSlice = (clientX: number, clientY: number) => {
      const api = sceneApiRef.current;
      if (!api) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);

      if (api.pickProxyMesh) {
        const hits = raycaster.intersectObject(api.pickProxyMesh, false);
        if (hits.length > 0 && hits[0].instanceId !== undefined) {
          const box = pickHitboxesRef.current[hits[0].instanceId];
          if (box) return { kind: 'cell' as const, box };
        }
      }
      if (api.sliceProxyMesh) {
        const sHits = raycaster.intersectObject(api.sliceProxyMesh, false);
        if (sHits.length > 0 && sHits[0].instanceId !== undefined) {
          const sBox = sliceHitboxesRef.current[sHits[0].instanceId];
          if (sBox) return { kind: 'slice' as const, sliceIndex: sBox.sliceIndex };
        }
      }
      return null;
    };

    const onPointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
    };

    const syncByteSelection = (byteIndex: number, bitIndex?: number) => {
      setSelectedByteIndex(byteIndex);
      if (bitIndex !== undefined) setSelectedBitIndex(bitIndex);
      const desc = describeTensorByte(
        tensorRef.current,
        resolvedDtypeRef.current,
        rawBytesRef.current,
        undefined,
        floatsRef.current,
        byteIndex,
      );
      if (desc.decodedAvailable) {
        emittedCell.current = `${tensorRef.current.name}:${desc.outerIndex}:${desc.row}:${desc.col}`;
        onSelectCellRef.current(desc.row, desc.col, desc.outerIndex);
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y) > 6) return;
      const hit = raycastBitOrSlice(e.clientX, e.clientY);
      if (!hit) return;

      if (hit.kind === 'slice') {
        const targetByte = hit.sliceIndex * bytesPerSliceRef.current;
        if (targetByte < rawBytesRef.current.length) syncByteSelection(targetByte, 0);
        return;
      }

      const { byteIndex, bitIndex } = hit.box;
      syncByteSelection(byteIndex, bitIndex >= 0 ? bitIndex : undefined);

      // Direct 3D bit-flipping when in Flip Bit mode (or Shift+Click)
      if (!isReadOnlyRef.current && bitIndex >= 0 && (clickModeRef.current === 'flip' || e.shiftKey)) {
        onFlipRawBitRef.current(tensorRef.current.name, byteIndex, bitIndex);
      }
    };

    let lastMoveTs = 0;
    const onPointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastMoveTs < 40) return;
      lastMoveTs = now;
      const hit = raycastBitOrSlice(e.clientX, e.clientY);
      if (hit && hit.kind === 'cell') {
        setHoveredInfo({ byteIndex: hit.box.byteIndex, bitIndex: hit.box.bitIndex });
        renderer.domElement.style.cursor = clickModeRef.current === 'flip' ? 'crosshair' : 'pointer';
      } else if (hit && hit.kind === 'slice') {
        setHoveredInfo(null);
        renderer.domElement.style.cursor = 'pointer';
      } else {
        setHoveredInfo(null);
        renderer.domElement.style.cursor = 'grab';
      }
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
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
      pickProxyMesh: null,
      sliceProxyMesh: null,
      frameGroup,
      labelGroup,
      cursorGroup,
      byteCursorWire: null,
      bitCursorWire: null,
      sliceFrameEntries: [],
      rowLabelEntries: [],
      appliedByteIndex: -1,
      renderedByteSnapshot: new Uint8Array(0),
      appliedBaseRawBytes: undefined,
      requestRender,
      setCameraPreset,
      maxAnisotropy,
    };

    return () => {
      disposed = true;
      if (pendingRaf) cancelAnimationFrame(pendingRaf);
      ro.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      disposeObject3D(scene, { skipTextures: new Set([atlasTex]) });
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

  // Structural WebGL sync: mounts glyphMesh, pickProxyMesh, sliceProxyMesh, frameGroup, cursorGroup, and labelGroup.
  // Runs ONLY when structural sceneData changes (tensor, dtype, viewMode, or active slice window).
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { scene, atlasTex, frameGroup, labelGroup, cursorGroup, requestRender, maxAnisotropy } = api;
    const skipTextures = new Set<THREE.Texture>([atlasTex]);

    if (api.glyphMesh) {
      scene.remove(api.glyphMesh);
      disposeObject3D(api.glyphMesh, { skipTextures });
      api.glyphMesh = null;
    }
    if (api.pickProxyMesh) {
      scene.remove(api.pickProxyMesh);
      disposeObject3D(api.pickProxyMesh, { skipTextures });
      api.pickProxyMesh = null;
    }
    if (api.sliceProxyMesh) {
      scene.remove(api.sliceProxyMesh);
      disposeObject3D(api.sliceProxyMesh, { skipTextures });
      api.sliceProxyMesh = null;
    }
    disposeGroupChildren(frameGroup, { skipTextures });
    disposeGroupChildren(cursorGroup, { skipTextures });
    disposeGroupChildren(labelGroup, { skipTextures });
    api.byteCursorWire = api.bitCursorWire = null;
    api.sliceFrameEntries = [];
    api.rowLabelEntries = [];
    api.appliedByteIndex = -1;
    api.renderedByteSnapshot = new Uint8Array(0);
    api.appliedBaseRawBytes = undefined;

    if (sceneData.glyphCount === 0) {
      requestRender();
      return;
    }

    // 1. Single zero-matrix-overhead GPU draw call for all 3D binary bits & hex bytecode
    const instGeo = createInstancedPlaneGeometry();
    instGeo.instanceCount = sceneData.glyphCount;
    instGeo.setAttribute('aPos', new THREE.InstancedBufferAttribute(sceneData.positions, 3));
    instGeo.setAttribute('aScaleChar', new THREE.InstancedBufferAttribute(sceneData.scaleChar, 2));
    instGeo.setAttribute('aColor', new THREE.InstancedBufferAttribute(sceneData.colorsU8, 3, true));

    const glyphMat = new THREE.ShaderMaterial({
      uniforms: {
        uAtlas: { value: atlasTex },
        uGlyphCount: { value: GLYPH_ATLAS_COUNT },
      },
      vertexShader: EDITOR_VERTEX_SHADER,
      fragmentShader: EDITOR_FRAGMENT_SHADER,
      transparent: false,
      depthWrite: true,
      depthTest: true,
      side: THREE.DoubleSide,
    });

    const glyphMesh = new THREE.Mesh(instGeo, glyphMat);
    glyphMesh.frustumCulled = false;
    scene.add(glyphMesh);
    api.glyphMesh = glyphMesh;

    // 2. Crisp wireframe frames for each 3D memory slice (bright cyan on active editing slice)
    const sliceFrameEntries: Array<{ sliceIndex: number; mat: THREE.LineBasicMaterial }> = [];
    for (const sf of sceneData.sliceFrames) {
      const edgeGeo = createBoxEdgesGeometry(sf.width, sf.height, 0.02);
      const edgeMat = new THREE.LineBasicMaterial({
        color: sf.isActiveSlice ? 0x22d3ee : 0x1e2d44,
        transparent: true,
        opacity: sf.isActiveSlice ? 0.72 : 0.35,
      });
      const frame = new THREE.LineSegments(edgeGeo, edgeMat);
      frame.position.set(0, 0, sf.z);
      frameGroup.add(frame);
      sliceFrameEntries.push({ sliceIndex: sf.sliceIndex, mat: edgeMat });

      if (sf.isActiveSlice) {
        const tintPlane = new THREE.Mesh(
          new THREE.PlaneGeometry(sf.width, sf.height),
          new THREE.MeshBasicMaterial({
            color: 0x0b1526,
            transparent: true,
            opacity: 0.28,
            depthWrite: false,
            side: THREE.DoubleSide,
          }),
        );
        tintPlane.position.set(0, 0, sf.z - 0.04);
        frameGroup.add(tintPlane);
      }
    }
    api.sliceFrameEntries = sliceFrameEntries;

    // 3. Persistent unit-box selection cursors (repositioned/scaled in place on selection changes)
    const makeCursorWire = (color: number, opacity: number) => {
      const wire = new THREE.LineSegments(
        createBoxEdgesGeometry(1, 1, 1),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity }),
      );
      wire.visible = false;
      cursorGroup.add(wire);
      return wire;
    };
    api.byteCursorWire = makeCursorWire(0x22d3ee, 0.95);
    api.bitCursorWire = makeCursorWire(0xf59e0b, 1.0);

    // 4. Invisible raycast proxy hitboxes for direct 3D bit/byte clicking
    const dummy = new THREE.Object3D();
    const makeProxyMesh = (boxes: { center: [number, number, number]; size: [number, number, number] }[]) => {
      if (boxes.length === 0) return null;
      const mesh = new THREE.InstancedMesh(
        new THREE.BoxGeometry(1, 1, 1),
        new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, transparent: true, opacity: 0 }),
        boxes.length,
      );
      mesh.frustumCulled = false;
      boxes.forEach((b, idx) => {
        dummy.position.set(b.center[0], b.center[1], b.center[2]);
        dummy.scale.set(b.size[0], b.size[1], b.size[2]);
        dummy.updateMatrix();
        mesh.setMatrixAt(idx, dummy.matrix);
      });
      mesh.instanceMatrix.needsUpdate = true;
      scene.add(mesh);
      return mesh;
    };
    api.pickProxyMesh = makeProxyMesh(sceneData.pickHitboxes);
    api.sliceProxyMesh = makeProxyMesh(sceneData.sliceHitboxes);

    // 5. Floating memory address & section headers (mounted once per slice window)
    const rowLabelEntries: Array<{ rowStartByte: number; rowEndByte: number; sprite: THREE.Sprite }> = [];
    for (const lbl of sceneData.labels) {
      const isLeftOffset = lbl.position[0] < -5;
      const sprite = createEditorLabelSprite(
        lbl.text,
        lbl.subtext,
        Boolean(lbl.isHighlight),
        maxAnisotropy,
        !isLeftOffset,
      );
      sprite.position.set(lbl.position[0], lbl.position[1], lbl.position[2]);
      const sc = lbl.scale ?? 1.0;
      sprite.scale.set(8.8 * sc, 1.25 * sc, 1);
      labelGroup.add(sprite);

      if (isLeftOffset) {
        const match = /^B(\d+)/.exec(lbl.subtext);
        if (match) {
          const rowStartByte = Number(match[1]);
          rowLabelEntries.push({
            rowStartByte,
            rowEndByte: rowStartByte + sceneData.bytesPerRow,
            sprite,
          });
        }
      }
    }
    api.rowLabelEntries = rowLabelEntries;

    // Snapshot initial visible bytes so subsequent edits patch only modified byte ranges
    const raw = rawBytesRef.current;
    const endByte = Math.min(raw.byteLength, sceneData.firstRenderedByte + sceneData.renderedBytes);
    api.renderedByteSnapshot = raw.slice(sceneData.firstRenderedByte, endByte);
    api.appliedBaseRawBytes = baseRawBytesRef.current;

    requestRender();
  }, [sceneData]);

  // In-place GPU buffer patching for same-slice byte/bit selections and single-bit/byte edits.
  // Zero geometry or CanvasTexture disposals: patches only affected byte glyphs via BufferAttribute.addUpdateRange().
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api || !api.glyphMesh || sceneData.glyphCount === 0) return;

    // 1. Detect any raw byte changes since last patch (e.g. bit flip, hex patch, float edit, undo/reset)
    const editedBytes: number[] = [];
    const snapshot = api.renderedByteSnapshot;
    const minByte = sceneData.firstRenderedByte;
    const maxVisible = Math.min(rawBytes.byteLength, minByte + sceneData.renderedBytes);
    const baseChanged = api.appliedBaseRawBytes !== baseRawBytes;
    const prevBase = api.appliedBaseRawBytes;

    for (let byteIdx = minByte; byteIdx < maxVisible; byteIdx++) {
      const localIdx = byteIdx - minByte;
      const curVal = rawBytes[byteIdx];
      let changed = localIdx < snapshot.length && snapshot[localIdx] !== curVal;
      if (changed) {
        snapshot[localIdx] = curVal;
      } else if (baseChanged) {
        const wasMod = Boolean(prevBase && byteIdx < prevBase.byteLength && prevBase[byteIdx] !== curVal);
        const nowMod = Boolean(baseRawBytes && byteIdx < baseRawBytes.byteLength && baseRawBytes[byteIdx] !== curVal);
        if (wasMod !== nowMod) changed = true;
      }
      if (changed) editedBytes.push(byteIdx);
    }
    api.appliedBaseRawBytes = baseRawBytes;

    // 2. Patch only previous/next selected bytes (plus quantized block peers & edited bytes) in place
    const dirtyByteIndices = collectDirtyEditorByteIndices({
      sceneData,
      dtype: resolvedDtype,
      prevByteIndex: api.appliedByteIndex,
      nextByteIndex: activeByteIndex,
      editedByteIndices: editedBytes,
    });

    const glyphRanges = patchTensorEditorByteGlyphs({
      sceneData,
      dtype: resolvedDtype,
      rawBytes,
      baseRawBytes,
      viewMode,
      selectedByteIndex: activeByteIndex,
      selectedBitIndex,
      dirtyByteIndices,
    });

    if (glyphRanges.length > 0) {
      const aColorAttr = api.glyphMesh.geometry.getAttribute('aColor') as THREE.BufferAttribute | undefined;
      const aScaleCharAttr = api.glyphMesh.geometry.getAttribute('aScaleChar') as THREE.BufferAttribute | undefined;
      const aPosAttr = api.glyphMesh.geometry.getAttribute('aPos') as THREE.BufferAttribute | undefined;
      if (aColorAttr && aScaleCharAttr && aPosAttr) {
        aColorAttr.clearUpdateRanges();
        aScaleCharAttr.clearUpdateRanges();
        aPosAttr.clearUpdateRanges();
        for (let i = 0; i < glyphRanges.length; i++) {
          const r = glyphRanges[i];
          aColorAttr.addUpdateRange(r.start * 3, r.count * 3);
          aScaleCharAttr.addUpdateRange(r.start * 2, r.count * 2);
          aPosAttr.addUpdateRange(r.start * 3, r.count * 3);
        }
        aColorAttr.needsUpdate = true;
        aScaleCharAttr.needsUpdate = true;
        aPosAttr.needsUpdate = true;
      }
    }
    api.appliedByteIndex = activeByteIndex;

    // 3. Update cursorGroup transforms in place (zero geometry/material disposal)
    const { selectedByteBox, selectedBitBox } = computeTensorEditorSelectionBoxes({
      sceneData,
      viewMode,
      selectedByteIndex: activeByteIndex,
      selectedBitIndex,
    });
    const applyCursorBox = (
      wire: THREE.LineSegments | null,
      box: { center: [number, number, number]; size: [number, number, number] } | null,
    ) => {
      if (!wire) return;
      wire.visible = Boolean(box);
      if (box) {
        wire.position.set(box.center[0], box.center[1], box.center[2]);
        wire.scale.set(box.size[0], box.size[1], box.size[2]);
      }
    };
    applyCursorBox(api.byteCursorWire, selectedByteBox);
    applyCursorBox(api.bitCursorWire, selectedBitBox);

    // 4. Update active slice frame material & row-label tint in place (zero CanvasTexture disposal)
    for (let i = 0; i < api.sliceFrameEntries.length; i++) {
      const entry = api.sliceFrameEntries[i];
      const isActive = entry.sliceIndex === activeSliceIndex;
      entry.mat.color.setHex(isActive ? 0x22d3ee : 0x1e2d44);
      entry.mat.opacity = isActive ? 0.72 : 0.35;
    }
    for (let i = 0; i < api.rowLabelEntries.length; i++) {
      const entry = api.rowLabelEntries[i];
      const isRowActive = activeByteIndex >= entry.rowStartByte && activeByteIndex < entry.rowEndByte;
      const mat = entry.sprite.material as THREE.SpriteMaterial;
      mat.color.setHex(isRowActive ? 0x22d3ee : 0xffffff);
    }

    api.requestRender();
  }, [sceneData, activeByteIndex, selectedBitIndex, activeSliceIndex, viewMode, resolvedDtype, editRevision, rawBytes, baseRawBytes]);

  const handleApplyHex = (e: React.FormEvent) => {
    e.preventDefault();
    if (isReadOnly) return;
    const cleaned = hexDraft.trim().replace(/^0x/i, '');
    if (!/^[0-9a-fA-F]{1,2}$/.test(cleaned)) return;
    const val = parseInt(cleaned, 16);
    if (!Number.isNaN(val)) {
      onPatchRawByte(tensor.name, byteDesc.byteIndex, val);
    }
  };

  const floatEditDisabled =
    isReadOnly ||
    !byteDesc.decodedAvailable ||
    !Number.isFinite(byteDesc.decodedFloat) ||
    ['F64', 'I64', 'U64', 'I32', 'U32'].includes(resolvedDtype.toUpperCase());

  const handleApplyFloat = (e: React.FormEvent) => {
    e.preventDefault();
    if (floatEditDisabled) return;
    const res = parseStrictFiniteNumber(floatDraft, 'Value');
    if (!res.ok) {
      setFloatError(res.error);
      return;
    }
    setFloatError(null);
    onEditSingleCellFloat(selectedCell.row, selectedCell.col, res.value);
  };

  const selectByteAndSync = (nextByte: number, nextBit = 0) => {
    setSelectedByteIndex(nextByte);
    setSelectedBitIndex(nextBit);
    const nextDesc = describeTensorByte(
      tensorRef.current,
      resolvedDtypeRef.current,
      rawBytesRef.current,
      baseRawBytesRef.current,
      floatsRef.current,
      nextByte,
    );
    if (nextDesc.decodedAvailable) {
      emittedCell.current = `${tensorRef.current.name}:${nextDesc.outerIndex}:${nextDesc.row}:${nextDesc.col}`;
      onSelectCellRef.current(nextDesc.row, nextDesc.col, nextDesc.outerIndex);
    }
    return nextDesc;
  };

  const jumpSlice = (delta: number) => {
    const nextSlice = Math.max(0, Math.min(sceneData.sliceCount - 1, sceneData.activeSliceIndex + delta));
    selectByteAndSync(Math.min(Math.max(0, sceneData.totalBytes - 1), nextSlice * sceneData.bytesPerSlice), 0);
  };

  const sliceSummary = `View ${viewMode}, slice ${sceneData.activeSliceIndex + 1}/${sceneData.sliceCount}, byte #${byteDesc.byteIndex} (0x${byteDesc.hex}, bit b${7 - selectedBitIndex})`;
  const [accessibleSummary, liveByteAnnouncement] = useMemo(
    () =>
      [
        `3D Tensor Byte Editor for ${tensor.name} (${resolvedDtype}). ${sliceSummary}, bits ${byteDesc.bits}, ${clickMode}, ${isReadOnly ? 'read-only' : 'editable'}, ${sceneData.totalBytes.toLocaleString()} B, outer ${selectedOuterIndex} [${selectedCell.row},${selectedCell.col}]. Arrow keys orbit; Shift+Arrow pan; +/- zoom; Home/0 reset; [ ] step bytes; Enter/Space flip bit; Escape toolbar.`,
        `${sliceSummary}.`,
      ] as const,
    [
      tensor.name,
      resolvedDtype,
      sliceSummary,
      byteDesc.bits,
      clickMode,
      isReadOnly,
      sceneData.totalBytes,
      selectedOuterIndex,
      selectedCell.row,
      selectedCell.col,
    ],
  );

  const accessibleControls = useAccessibleOrbitControls({
    canvasElement,
    getController: () => {
      const api = sceneApiRef.current;
      return api ? { camera: api.camera, controls: api.controls, requestRender: api.requestRender } : null;
    },
    label: `3D Tensor Byte Editor viewport for ${tensor.name}`,
    liveAnnouncement: liveByteAnnouncement,
    onResetView: () => sceneApiRef.current?.setCameraPreset('iso'),
    onStepItem: (delta) => {
      const total = rawBytesRef.current.length;
      if (total <= 0) return 'No bytes available';
      const nextByte = (activeByteIndex + delta + total) % total;
      const nextDesc = selectByteAndSync(nextByte, 0);
      return `Selected byte #${nextByte} (0x${nextDesc.hex}, bit b7)`;
    },
    onActivateItem: () => {
      if (isReadOnlyRef.current) {
        return `Read-only mode: cannot flip bit b${7 - selectedBitIndex} of byte #${activeByteIndex}`;
      }
      onFlipRawBitRef.current(tensorRef.current.name, activeByteIndex, selectedBitIndex);
      return `Flipped bit b${7 - selectedBitIndex} of byte #${activeByteIndex}`;
    },
  });

  return (
    <Accessible3DViewport
      summary={accessibleSummary}
      controlsApi={accessibleControls}
      dataTestId="scene-3d-tensor-editor"
      controlsOffsetClassName="bottom-36 right-3"
      canStepItems={rawBytes.length > 0}
      canActivateItem={!isReadOnly && rawBytes.length > 0}
      activateLabel="Flip Bit"
      itemNoun="byte"
    >
      <div ref={containerRef} className="w-full h-full" />

      {/* Unified non-colliding Top HUD Strip */}
      <div className="pointer-events-none absolute top-2.5 left-2.5 right-2.5 flex items-start justify-between gap-2">
        <div className="flex items-start gap-2 min-w-0">
          <button
            type="button"
            onClick={onBackToFullModel}
            className="pointer-events-auto px-2 py-1.5 rounded bg-[#0E131D] hover:bg-[#141B29] border border-[#06B6D4]/60 text-[#22D3EE] text-[10px] font-mono font-medium flex items-center gap-1 shrink-0 cursor-pointer"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to 3D Model
          </button>

          <div className="bg-[#0E131D] border border-border-subtle rounded px-2 py-1 text-[10px] font-mono text-[#94A3B8] min-w-0">
            <div className="text-[#F8FAFC] font-semibold flex items-center gap-1 truncate">
              <Code2 className="w-3 h-3 text-[#F59E0B] shrink-0" />
              <span className="truncate">{tensor.name}</span>
              <span className="text-text-muted" aria-hidden="true">·</span>
              <span className="text-[#22D3EE] shrink-0">{resolvedDtype}</span>
            </div>
            <div className="text-[9.5px] text-text-muted mt-0.5 truncate tabular-nums">
              {sceneData.totalBytes.toLocaleString()} own loaded / {tensor.byteLength.toLocaleString()} original B ·{' '}
              {sceneData.renderedBytes === sceneData.totalBytes ? 'all loaded bytes in 3D' : `${sceneData.renderedBytes.toLocaleString()} B`} ·{' '}
              {formatBytes(sceneData.totalBytes)}
            </div>
          </div>
        </div>

        {/* Right Byte Disassembly Readout */}
        <div className="bg-[#0E131D] border border-border-subtle rounded px-2 py-1 text-[10px] font-mono max-w-[290px] shrink-0">
          <div className="flex items-center justify-between gap-2 text-[#F8FAFC]">
            <span className="truncate font-semibold">{byteDesc.roleLabel}</span>
            <span className={byteDesc.isModified ? 'text-[#F59E0B] shrink-0' : 'text-[#22D3EE] shrink-0'}>
              0x{byteDesc.hex}
            </span>
          </div>
          <div className="text-[#94A3B8] text-[9.5px] mt-0.5 truncate tabular-nums">
            {bytecodeLine}
            <div className="text-[#22D3EE]" data-testid="physical-byte-cell-address">Current physical outer {selectedOuterIndex} · [{selectedCell.row},{selectedCell.col}] · B#{byteDesc.byteIndex}</div>
          </div>
          {hoveredInfo && (
            <div className="text-text-muted text-[9.5px] mt-0.5 tabular-nums">
              Hover: B#{hoveredInfo.byteIndex}
              {hoveredInfo.bitIndex >= 0 ? ` · b${7 - hoveredInfo.bitIndex}` : ' (hex)'}
              {clickMode === 'flip' ? ' · click to flip' : ' · click to select'}
            </div>
          )}
        </div>
      </div>

      {contextLost && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#07090E]/90 text-xs font-mono text-[#F59E0B]">
          WebGL context lost — awaiting browser restore...
        </div>
      )}

      {/* Bottom 2-Row Compact 3D Binary & Code Editor Dock */}
      <div className="absolute bottom-3 left-1/2 -translate-x-1/2 bg-[#0E131D] border border-border-subtle rounded px-2.5 py-2 flex flex-col gap-1.5 max-w-[97%] shadow-xl">
        {/* Row 1: 3D View Controls, Click-to-Flip Toggle & Slice Pager */}
        <div className="flex items-center justify-between gap-2 text-[10px] font-mono flex-wrap">
          <div className="flex items-center gap-1.5">
            <div className="flex items-center gap-0.5 bg-[#07090E] border border-border-subtle rounded p-0.5" role="group" aria-label="3D tensor editor code view">
              {(
                [
                  { id: 'all-binary-hex', label: 'Bin+Hex' },
                  { id: 'binary-only', label: '0/1' },
                  { id: 'hex-code', label: 'Hex' },
                ] as { id: TensorEditorViewMode; label: string }[]
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setViewMode(m.id)}
                  className={`px-1.5 py-0.5 rounded transition-colors cursor-pointer ${
                    viewMode === m.id
                      ?'bg-[#06B6D4]/20 text-[#22D3EE]'
                      : 'text-[#94A3B8] hover:text-[#F8FAFC]'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-0.5 bg-[#07090E] border border-border-subtle rounded p-0.5" role="group" aria-label="3D click behavior">
              <button
                type="button"
                onClick={() => setClickMode('inspect')}
                className={`px-1.5 py-0.5 rounded flex items-center gap-1 cursor-pointer ${
                  clickMode ==='inspect'
                    ? 'bg-[#06B6D4]/20 text-[#22D3EE]'
                    : 'text-[#94A3B8] hover:text-[#F8FAFC]'
                }`}
                title="Click any 3D bit or hex byte to inspect it"
              >
                <MousePointerClick className="w-3 h-3" />
                Inspect
              </button>
              <button
                type="button"
                disabled={isReadOnly}
                onClick={() => setClickMode('flip')}
                className={`px-1.5 py-0.5 rounded flex items-center gap-1 cursor-pointer disabled:opacity-40 ${
                  clickMode ==='flip'
                    ? 'bg-[#F59E0B]/25 text-[#FBBF24]'
                    : 'text-[#94A3B8] hover:text-[#F8FAFC]'
                }`}
                title="Click directly on any 0 or 1 in the 3D model to flip that bit live"
              >
                <Zap className="w-3 h-3" />
                3D Flip
              </button>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <div className="flex items-center gap-1 bg-[#07090E] border border-border-subtle rounded px-1 py-0.5">
              <button
                type="button"
                onClick={() => jumpSlice(-1)}
                disabled={sceneData.activeSliceIndex <= 0}
                aria-label="Previous memory slice"
                className="p-0.5 text-[#94A3B8] hover:text-[#F8FAFC] disabled:opacity-30 cursor-pointer"
              >
                <ChevronLeft className="w-3 h-3" />
              </button>
              <span className="text-[#E2E8F0] px-1 tabular-nums">
                Slice {sceneData.activeSliceIndex + 1}/{sceneData.sliceCount}
              </span>
              <button
                type="button"
                onClick={() => jumpSlice(1)}
                disabled={sceneData.activeSliceIndex >= sceneData.sliceCount - 1}
                aria-label="Next memory slice"
                className="p-0.5 text-[#94A3B8] hover:text-[#F8FAFC] disabled:opacity-30 cursor-pointer"
              >
                <ChevronRight className="w-3 h-3" />
              </button>
            </div>

            <button
              type="button"
              onClick={() => sceneApiRef.current?.setCameraPreset('front')}
              className="px-1.5 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0] cursor-pointer"
            >
              Front
            </button>
            <button
              type="button"
              onClick={() => sceneApiRef.current?.setCameraPreset('iso')}
              className="px-1.5 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0] flex items-center gap-0.5 cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              Iso
            </button>
          </div>
        </div>

        {/* Row 2: Direct Live 8-Bit Switches + Hex Bytecode Patch + Decoded Float Editor */}
        <div className="flex items-center gap-2 pt-1 border-t border-border-subtle text-[10px] font-mono flex-wrap">
          <div className="flex items-center gap-1">
            <Binary className="w-3 h-3 text-[#06B6D4] shrink-0" />
            <span className="text-[#94A3B8] tabular-nums">B#{byteDesc.byteIndex}</span>
            <div className="flex items-center gap-0.5" role="group" aria-label="Live byte binary bits">
              {byteDesc.bits.split('').map((bitChar, idx) => {
                const bitLabel = `b${7 - idx}`;
                const isOne = bitChar === '1';
                const isSel = idx === selectedBitIndex;
                return (
                  <button
                    key={bitLabel}
                    type="button"
                    disabled={isReadOnly}
                    aria-label={`Toggle ${bitLabel} currently ${bitChar}`}
                    onClick={() => {
                      setSelectedBitIndex(idx);
                      onFlipRawBit(tensor.name, byteDesc.byteIndex, idx);
                    }}
                    className={`w-6 h-6 rounded border text-[11px] font-bold flex flex-col items-center justify-center leading-none transition-colors cursor-pointer disabled:opacity-40 ${
                      isSel
                        ?'border-[#F59E0B] bg-[#F59E0B]/20 text-[#FDE68A]'
                        : isOne
                          ? 'border-[#06B6D4]/60 bg-[#06B6D4]/15 text-[#22D3EE] hover:bg-[#06B6D4]/30'
                          : 'border-control-border bg-[#07090E] text-text-muted hover:text-[#E2E8F0] hover:border-control-border-hover'
                    }`}
                    title={`Click to flip ${bitLabel} (${bitChar} → ${isOne ? '0' : '1'})`}
                  >
                    <span>{bitChar}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <span className="w-px h-5 bg-[#1E293B] shrink-0" />

          <form onSubmit={handleApplyHex} className="flex items-center gap-1">
            <label className="text-[#94A3B8]" htmlFor="editor-3d-hex-input">
              Hex 0x
            </label>
            <input
              id="editor-3d-hex-input"
              type="text"
              maxLength={2}
              disabled={isReadOnly}
              value={hexDraft}
              onChange={(e) => setHexDraft(e.target.value.toUpperCase())}
              className="w-9 px-1 py-0.5 rounded bg-[#07090E] border border-control-border hover:border-control-border-hover text-[#34D399] text-center uppercase focus:border-[#06B6D4] disabled:opacity-40"
            />
            <button
              type="submit"
              disabled={isReadOnly}
              className="px-1.5 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] cursor-pointer disabled:opacity-40"
            >
              Patch
            </button>
          </form>

          <span className="w-px h-5 bg-[#1E293B] shrink-0" />

          <form onSubmit={handleApplyFloat} className="flex items-center gap-1 flex-wrap">
            <label className="text-[#94A3B8]" htmlFor="editor-3d-float-input">
              Selected w[{selectedOuterIndex},{selectedCell.row},{selectedCell.col}]
            </label>
            <input
              id="editor-3d-float-input"
              type="text"
              disabled={floatEditDisabled}
              value={floatDraft}
              onChange={(e) => {
                setFloatDraft(e.target.value);
                if (floatError !== null) setFloatError(null);
              }}
              aria-invalid={floatError ? 'true' : undefined}
              aria-describedby={floatError ? 'editor-3d-float-error' : undefined}
              className={`w-20 px-1.5 py-0.5 rounded bg-[#07090E] border text-[#E2E8F0] tabular-nums disabled:opacity-40 ${
                floatError
                  ? 'border-[#F43F5E] focus:border-[#F43F5E]'
                  : 'border-control-border hover:border-control-border-hover focus:border-[#06B6D4]'
              }`}
            />
            <button
              type="submit"
              disabled={floatEditDisabled}
              className="px-1.5 py-0.5 rounded bg-[#06B6D4]/20 hover:bg-[#06B6D4]/30 border border-[#06B6D4]/50 text-[#22D3EE] cursor-pointer disabled:opacity-40"
            >
              Set
            </button>
            {floatError && (
              <span
                id="editor-3d-float-error"
                role="alert"
                aria-live="assertive"
                data-testid="editor-3d-float-error"
                className="text-[10px] font-mono text-[#FDA4AF] bg-[#F43F5E]/15 border border-[#F43F5E]/50 rounded px-1.5 py-0.5"
              >
                {floatError}
              </span>
            )}
          </form>
        </div>
      </div>
    </Accessible3DViewport>
  );
};
