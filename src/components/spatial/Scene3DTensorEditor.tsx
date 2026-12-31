import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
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
  describeTensorByte,
  byteIndexForPhysicalCell,
  formatTensorBytecodeLine,
  TensorEditorPickHitbox,
  TensorEditorViewMode,
} from '../../core/visualization/tensorEditor3DLayout';
import { TensorRecord } from '../../core/types';
import {
  createBoxEdgesGeometry,
  disposeGroupChildren,
} from '../../core/visualization/threeDispose';
import {
  createGlyphAtlasTexture,
  createInstancedGlyphMesh,
  createStageLabelSprite,
  disposeObject3D,
  removeAndDispose,
  setRaycasterFromPointer,
  useWebGLStage,
} from './webglStageContext';

interface Scene3DTensorEditorProps {
  tensor: TensorRecord;
  resolvedDtype: string;
  rawBytes: Uint8Array;
  baseRawBytes?: Uint8Array;
  floats: Float32Array;
  selectedCell: { row: number; col: number };
  selectedOuterIndex:number;
  selectedByteOffset?: number | null;
  selectedBitIndex?: number;
  isReadOnly: boolean;
  editRevision: number;
  onSelectCell: (row: number, col: number, outerIndex:number) => void;
  onSyncByteBit?: (byteIndex: number, bitIndex: number) => void;
  onFlipRawBit: (tensorName: string, byteIndex: number, bitIndexFromMsb: number) => void;
  onPatchRawByte: (tensorName: string, byteIndex: number, newByteValue: number) => void;
  onEditSingleCellFloat: (row: number, col: number, newValue: number) => void;
  onBackToFullModel: () => void;
  onOpenBinaryStack?: () => void;
}

function createEditorGlyphAtlas(maxAnisotropy: number): THREE.CanvasTexture {
  return createGlyphAtlasTexture(GLYPH_ATLAS_CHARS, maxAnisotropy, 4);
}

function createEditorLabelSprite(
  title: string,
  subtitle: string,
  isHighlight: boolean,
  maxAnisotropy: number,
  centered = true,
): THREE.Sprite {
  const mutedTextColor =
    (typeof document !== 'undefined'
      ? getComputedStyle(document.documentElement).getPropertyValue('--color-text-muted').trim()
      : '') || '#94A3B8';
  return createStageLabelSprite({
    title,
    subtitle,
    isHighlight,
    maxAnisotropy,
    height: 108,
    centered,
    subtitleColor: mutedTextColor,
    titleSize: 28,
    subtitleSize: 21,
    scale: [8.8, 1.25],
  });
}

// Shared GPU billboard shaders imported from webglStageContext.

export const Scene3DTensorEditor:React.FC<Scene3DTensorEditorProps>=(props)=>{
 const {tensor,resolvedDtype,selectedCell,selectedOuterIndex,rawBytes}=props;const byte=byteIndexForPhysicalCell(tensor,resolvedDtype,selectedCell.row,selectedCell.col,selectedOuterIndex,rawBytes.length);
 if(byte===null||tensor.wmapTile)return <div data-testid="scene-3d-tensor-editor-unavailable" className="absolute inset-0 z-20 flex items-center justify-center bg-[#07090E]/95 p-5 text-[#CBD5E1] font-mono"><div className="max-w-md space-y-3"><div className="text-sm text-[#F8FAFC]">Selected physical coordinate unavailable</div><p className="text-xs break-all">{tensor.name} · outer {selectedOuterIndex} · [{selectedCell.row},{selectedCell.col}]</p><p className="text-xs">{rawBytes.length.toLocaleString()} own loaded bytes / {tensor.byteLength.toLocaleString()} original declared bytes. No complete own block; no byte or neighboring coordinate is selected. Choose an available explicit cell or load the original source.</p><button type="button" onClick={props.onBackToFullModel} className="bg-[#141B29] border border-[#06B6D4] rounded px-3 py-2 text-xs text-[#22D3EE]">Back to 3D Model</button></div></div>;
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
  selectedByteOffset,
  selectedBitIndex: externalBitIndex,
  isReadOnly,
  editRevision,
  onSelectCell,
  onSyncByteBit,
  onFlipRawBit,
  onPatchRawByte,
  onEditSingleCellFloat,
  onBackToFullModel,
}) => {
  const stage = useWebGLStage();
  const [viewMode, setViewMode] = useState<TensorEditorViewMode>('all-binary-hex');
  const [clickMode, setClickMode] = useState<'inspect' | 'flip'>('inspect');
  const [selectedByteIndex, setSelectedByteIndex] = useState<number>(() => {
    if (selectedByteOffset !== null && selectedByteOffset !== undefined && selectedByteOffset >= 0 && selectedByteOffset < rawBytes.length) {
      return selectedByteOffset;
    }
    return byteIndexForPhysicalCell(tensor,resolvedDtype,selectedCell.row,selectedCell.col,selectedOuterIndex,rawBytes.length)!;
  });
  const [selectedBitIndex, setSelectedBitIndex] = useState<number>(externalBitIndex ?? 0);
  const [hexDraft, setHexDraft] = useState<string>('00');
  const [floatDraft, setFloatDraft] = useState<string>('0');
  const [floatError, setFloatError] = useState<string | null>(null);
  const [hoveredInfo, setHoveredInfo] = useState<{ byteIndex: number; bitIndex: number } | null>(null);

  const emittedCell=useRef<string|null>(null);
  const token=`${tensor.name}:${selectedOuterIndex}:${selectedCell.row}:${selectedCell.col}`;
  useEffect(()=>{if(emittedCell.current===token){emittedCell.current=null;return;}if(selectedByteOffset!==null&&selectedByteOffset!==undefined&&selectedByteOffset>=0&&selectedByteOffset<rawBytes.length){setSelectedByteIndex(selectedByteOffset);return;}const next=byteIndexForPhysicalCell(tensor,resolvedDtype,selectedCell.row,selectedCell.col,selectedOuterIndex,rawBytes.length);if(next!==null){setSelectedByteIndex(next);setSelectedBitIndex(0);}},[token,resolvedDtype,rawBytes.length,selectedByteOffset]);

  const activeByteIndex=selectedByteIndex>=0&&selectedByteIndex<rawBytes.length?selectedByteIndex:byteIndexForPhysicalCell(tensor,resolvedDtype,selectedCell.row,selectedCell.col,selectedOuterIndex,rawBytes.length)!;
  useEffect(() => {
    onSyncByteBit?.(activeByteIndex, selectedBitIndex);
  }, [activeByteIndex, selectedBitIndex, onSyncByteBit]);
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

  const sceneData = useMemo(
    () =>
      buildTensorEditor3DData({
        tensor,
        dtype: resolvedDtype,
        rawBytes,
        baseRawBytes,
        floats,
        selectedByteIndex:activeByteIndex,
        selectedBitIndex,
        viewMode,
        sliceSpread: 1.0,
      }),
    [tensor, resolvedDtype, rawBytes, baseRawBytes, floats, activeByteIndex, selectedBitIndex, viewMode, editRevision],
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
  const rawBytesRef = useRef(rawBytes);
  rawBytesRef.current = rawBytes;
  const floatsRef = useRef(floats);
  floatsRef.current = floats;
  const bytesPerSliceRef = useRef(sceneData.bytesPerSlice);
  bytesPerSliceRef.current = sceneData.bytesPerSlice;

  const onSelectCellRef = useRef(onSelectCell);
  onSelectCellRef.current = onSelectCell;
  const onFlipRawBitRef = useRef(onFlipRawBit);
  onFlipRawBitRef.current = onFlipRawBit;

  const sceneApiRef = useRef<{
    rootGroup: THREE.Group;
    atlasTex: THREE.CanvasTexture;
    glyphMesh: THREE.Mesh | null;
    pickProxyMesh: THREE.InstancedMesh | null;
    sliceProxyMesh: THREE.InstancedMesh | null;
    frameGroup: THREE.Group;
    labelGroup: THREE.Group;
    cursorGroup: THREE.Group;
    requestRender: () => void;
    setCameraPreset: (preset: 'iso' | 'front' | 'top') => void;
    maxAnisotropy: number;
  } | null>(null);

  // Attach 3D tensor editor group to shared PersistentWebGLStage
  useEffect(() => {
    if (!stage) return;

    const rootGroup = new THREE.Group();
    rootGroup.name = 'scene-3d-tensor-editor-group';
    stage.scene.add(rootGroup);

    const atlasTex = createEditorGlyphAtlas(stage.maxAnisotropy);

    const grid = new THREE.GridHelper(32, 32, 0x162033, 0x0c1320);
    grid.position.y = -4.8;
    rootGroup.add(grid);

    const frameGroup = new THREE.Group();
    rootGroup.add(frameGroup);
    const labelGroup = new THREE.Group();
    rootGroup.add(labelGroup);
    const cursorGroup = new THREE.Group();
    rootGroup.add(cursorGroup);

    stage.setSceneFog(null);
    stage.setCameraConfig({ fov: 40, near: 0.1, far: 220, minDistance: 1.4, maxDistance: 76 });

    const setCameraPreset = (preset: 'iso' | 'front' | 'top') => {
      if (preset === 'front') {
        stage.transitionCamera([-0.2, -0.2, 24.8], [-0.2, -0.25, 0]);
      } else if (preset === 'top') {
        stage.transitionCamera([0.01, 26, 0.01], [0, 0, -4]);
      } else {
        stage.transitionCamera([7.4, 3.8, 25.8], [-0.3, -0.25, -1.6]);
      }
    };

    stage.transitionCamera([7.4, 3.8, 25.8], [-0.3, -0.25, -1.6]);

    // High-performance 3D bit & byte raycasting
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };

    const raycastBitOrSlice = (clientX: number, clientY: number) => {
      const api = sceneApiRef.current;
      if (!api || !setRaycasterFromPointer(raycaster, pointer, stage.canvasElement, stage.camera, clientX, clientY)) {
        return null;
      }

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

    let lastMoveTs = 0;
    stage.setPointerHandlers({
      onPointerDown: (e) => {
        pointerDownPos = { x: e.clientX, y: e.clientY };
      },
      onPointerUp: (e) => {
        if (Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y) > 6) return;
        const hit = raycastBitOrSlice(e.clientX, e.clientY);
        if (!hit) return;

        if (hit.kind === 'slice') {
          const targetByte=hit.sliceIndex*bytesPerSliceRef.current;if(targetByte>=rawBytesRef.current.length)return;setSelectedByteIndex(targetByte);setSelectedBitIndex(0);const d=describeTensorByte(tensorRef.current,resolvedDtypeRef.current,rawBytesRef.current,undefined,floatsRef.current,targetByte);if(d.decodedAvailable){emittedCell.current=`${tensorRef.current.name}:${d.outerIndex}:${d.row}:${d.col}`;onSelectCellRef.current(d.row,d.col,d.outerIndex);}return;
        }

        const { byteIndex, bitIndex } = hit.box;
        setSelectedByteIndex(byteIndex);
        if (bitIndex >= 0) {
          setSelectedBitIndex(bitIndex);
        }

        const desc = describeTensorByte(
          tensorRef.current,
          resolvedDtypeRef.current,
          rawBytesRef.current,
          undefined,
          floatsRef.current,
          byteIndex,
        );
        if(desc.decodedAvailable){emittedCell.current=`${tensorRef.current.name}:${desc.outerIndex}:${desc.row}:${desc.col}`;onSelectCellRef.current(desc.row,desc.col,desc.outerIndex);}

        // Direct 3D bit-flipping when in Flip Bit mode (or Shift+Click)
        if (!isReadOnlyRef.current && bitIndex >= 0 && (clickModeRef.current === 'flip' || e.shiftKey)) {
          onFlipRawBitRef.current(tensorRef.current.name, byteIndex, bitIndex);
        }
      },
      onPointerMove: (e) => {
        const now = performance.now();
        if (now - lastMoveTs < 40) return;
        lastMoveTs = now;
        const hit = raycastBitOrSlice(e.clientX, e.clientY);
        if (hit && hit.kind === 'cell') {
          setHoveredInfo({ byteIndex: hit.box.byteIndex, bitIndex: hit.box.bitIndex });
          stage.canvasElement.style.cursor = clickModeRef.current === 'flip' ? 'crosshair' : 'pointer';
        } else if (hit && hit.kind === 'slice') {
          setHoveredInfo(null);
          stage.canvasElement.style.cursor = 'pointer';
        } else {
          setHoveredInfo(null);
          stage.canvasElement.style.cursor = 'grab';
        }
      },
      onPointerLeave: () => {
        setHoveredInfo(null);
        stage.canvasElement.style.cursor = 'grab';
      },
    });

    sceneApiRef.current = {
      rootGroup,
      atlasTex,
      glyphMesh: null,
      pickProxyMesh: null,
      sliceProxyMesh: null,
      frameGroup,
      labelGroup,
      cursorGroup,
      requestRender: stage.requestRender,
      setCameraPreset,
      maxAnisotropy: stage.maxAnisotropy,
    };

    return () => {
      stage.setPointerHandlers(null);
      stage.scene.remove(rootGroup);
      disposeObject3D(rootGroup, { skipTextures: new Set([atlasTex]) });
      atlasTex.dispose();
      sceneApiRef.current = null;
      stage.requestRender();
    };
  }, [stage]);

  // Sync 3D binary+hex glyphs, slice frames, pick hitboxes, selection cursor, and labels
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { rootGroup: scene, atlasTex, frameGroup, labelGroup, cursorGroup, requestRender, maxAnisotropy } = api;
    const skipTextures = new Set<THREE.Texture>([atlasTex]);

    api.glyphMesh = removeAndDispose(scene, api.glyphMesh, { skipTextures });
    api.pickProxyMesh = removeAndDispose(scene, api.pickProxyMesh, { skipTextures });
    api.sliceProxyMesh = removeAndDispose(scene, api.sliceProxyMesh, { skipTextures });
    disposeGroupChildren(frameGroup, { skipTextures });
    disposeGroupChildren(cursorGroup, { skipTextures });
    disposeGroupChildren(labelGroup, { skipTextures });

    if (sceneData.glyphCount === 0) {
      requestRender();
      return;
    }

    const glyphMesh = createInstancedGlyphMesh({
      glyphCount: sceneData.glyphCount,
      positions: sceneData.positions,
      scaleChar: sceneData.scaleChar,
      colorsU8: sceneData.colorsU8,
      atlasTex,
      atlasCount: GLYPH_ATLAS_COUNT,
      fogStart: 14.0,
      fogRange: 48.0,
      fogMax: 0.45,
    });
    scene.add(glyphMesh);
    api.glyphMesh = glyphMesh;

    // 2. Crisp wireframe frames for each 3D memory slice (bright cyan on active editing slice)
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

    // 3. Highlighted selection cursors around active byte (cyan) and active bit (bright amber/white)
    if (sceneData.selectedByteBox) {
      const b = sceneData.selectedByteBox;
      const boxEdges = createBoxEdgesGeometry(b.size[0], b.size[1], b.size[2]);
      const wire = new THREE.LineSegments(
        boxEdges,
        new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.95 }),
      );
      wire.position.set(b.center[0], b.center[1], b.center[2]);
      cursorGroup.add(wire);
    }
    if (sceneData.selectedBitBox) {
      const b = sceneData.selectedBitBox;
      const bitEdges = createBoxEdgesGeometry(b.size[0], b.size[1], b.size[2]);
      const wire = new THREE.LineSegments(
        bitEdges,
        new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 1.0 }),
      );
      wire.position.set(b.center[0], b.center[1], b.center[2]);
      cursorGroup.add(wire);
    }

    // 4. Invisible raycast proxy hitboxes for direct 3D bit/byte clicking
    const dummy = new THREE.Object3D();
    if (sceneData.pickHitboxes.length > 0) {
      const proxyGeo = new THREE.BoxGeometry(1, 1, 1);
      const proxyMat = new THREE.MeshBasicMaterial({
        colorWrite: false,
        depthWrite: false,
        transparent: true,
        opacity: 0,
      });
      const pickProxyMesh = new THREE.InstancedMesh(proxyGeo, proxyMat, sceneData.pickHitboxes.length);
      pickProxyMesh.frustumCulled = false;
      sceneData.pickHitboxes.forEach((hb, idx) => {
        dummy.position.set(hb.center[0], hb.center[1], hb.center[2]);
        dummy.scale.set(hb.size[0], hb.size[1], hb.size[2]);
        dummy.updateMatrix();
        pickProxyMesh.setMatrixAt(idx, dummy.matrix);
      });
      pickProxyMesh.instanceMatrix.needsUpdate = true;
      scene.add(pickProxyMesh);
      api.pickProxyMesh = pickProxyMesh;
    }

    if (sceneData.sliceHitboxes.length > 0) {
      const sGeo = new THREE.BoxGeometry(1, 1, 1);
      const sMat = new THREE.MeshBasicMaterial({
        colorWrite: false,
        depthWrite: false,
        transparent: true,
        opacity: 0,
      });
      const sliceProxyMesh = new THREE.InstancedMesh(sGeo, sMat, sceneData.sliceHitboxes.length);
      sliceProxyMesh.frustumCulled = false;
      sceneData.sliceHitboxes.forEach((sb, idx) => {
        dummy.position.set(sb.center[0], sb.center[1], sb.center[2]);
        dummy.scale.set(sb.size[0], sb.size[1], sb.size[2]);
        dummy.updateMatrix();
        sliceProxyMesh.setMatrixAt(idx, dummy.matrix);
      });
      sliceProxyMesh.instanceMatrix.needsUpdate = true;
      scene.add(sliceProxyMesh);
      api.sliceProxyMesh = sliceProxyMesh;
    }

    // 5. Floating memory address & section headers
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
    }

    requestRender();
  }, [stage, sceneData]);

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
    onEditSingleCellFloat(selectedCell.row,selectedCell.col,res.value);
  };

  const jumpSlice = (delta: number) => {
    const nextSlice = Math.max(0, Math.min(sceneData.sliceCount - 1, sceneData.activeSliceIndex + delta));
    const nextByte = Math.min(Math.max(0, sceneData.totalBytes - 1), nextSlice * sceneData.bytesPerSlice);
    setSelectedByteIndex(nextByte);
    setSelectedBitIndex(0);
    const nextDesc = describeTensorByte(tensor, resolvedDtype, rawBytes, baseRawBytes, floats, nextByte);
    if(nextDesc.decodedAvailable){emittedCell.current=`${tensor.name}:${nextDesc.outerIndex}:${nextDesc.row}:${nextDesc.col}`;onSelectCell(nextDesc.row,nextDesc.col,nextDesc.outerIndex);}
  };

  const accessibleSummary = useMemo(() => {
    return `3D Tensor Byte Editor for ${tensor.name} (${resolvedDtype}). View mode: ${viewMode}, click mode: ${clickMode}, ${isReadOnly ? 'read-only' : 'editable'}. Slice ${sceneData.activeSliceIndex + 1} of ${sceneData.sliceCount}, ${sceneData.totalBytes.toLocaleString()} loaded bytes. Selected byte #${byteDesc.byteIndex} (0x${byteDesc.hex}, bits ${byteDesc.bits}, active bit b${7 - selectedBitIndex}) at outer ${selectedOuterIndex} cell [${selectedCell.row}, ${selectedCell.col}]. Use Arrow keys to orbit, Shift plus Arrow keys to pan, Plus or Minus to zoom, Home or 0 to reset view, Left or Right Bracket to step bytes, Enter or Space to flip the active bit, and Escape to move focus to the camera toolbar.`;
  }, [
    tensor.name,
    resolvedDtype,
    viewMode,
    clickMode,
    isReadOnly,
    sceneData.activeSliceIndex,
    sceneData.sliceCount,
    sceneData.totalBytes,
    byteDesc.byteIndex,
    byteDesc.hex,
    byteDesc.bits,
    selectedBitIndex,
    selectedOuterIndex,
    selectedCell.row,
    selectedCell.col,
  ]);

  const liveByteAnnouncement = useMemo(() => {
    return `View ${viewMode}, slice ${sceneData.activeSliceIndex + 1} of ${sceneData.sliceCount}. Byte #${byteDesc.byteIndex} hex 0x${byteDesc.hex}, bit b${7 - selectedBitIndex}.`;
  }, [viewMode, sceneData.activeSliceIndex, sceneData.sliceCount, byteDesc.byteIndex, byteDesc.hex, selectedBitIndex]);

  useEffect(() => {
    if (!stage) return;
    stage.setAccessibilityConfig({
      label: `3D Tensor Byte Editor viewport for ${tensor.name}`,
      summary: accessibleSummary,
      liveAnnouncement: liveByteAnnouncement,
      dataTestId: 'scene-3d-tensor-editor',
      controlsOffsetClassName: 'bottom-36 right-3',
      canStepItems: rawBytes.length > 0,
      canActivateItem: !isReadOnly && rawBytes.length > 0,
      activateLabel: 'Flip Bit',
      itemNoun: 'byte',
      onResetView: () => sceneApiRef.current?.setCameraPreset('iso'),
      onStepItem: (delta) => {
        const total = rawBytesRef.current.length;
        if (total <= 0) return 'No bytes available';
        const nextByte = (activeByteIndex + delta + total) % total;
        setSelectedByteIndex(nextByte);
        setSelectedBitIndex(0);
        const nextDesc = describeTensorByte(
          tensorRef.current,
          resolvedDtypeRef.current,
          rawBytesRef.current,
          baseRawBytes,
          floatsRef.current,
          nextByte,
        );
        if (nextDesc.decodedAvailable) {
          emittedCell.current = `${tensorRef.current.name}:${nextDesc.outerIndex}:${nextDesc.row}:${nextDesc.col}`;
          onSelectCellRef.current(nextDesc.row, nextDesc.col, nextDesc.outerIndex);
        }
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
  }, [stage, tensor.name, accessibleSummary, liveByteAnnouncement, rawBytes.length, isReadOnly, activeByteIndex, selectedBitIndex, baseRawBytes]);

  return (
    <>
      {!stage && <div className="sr-only" data-testid="accessible-3d-summary">{accessibleSummary}</div>}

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
    </>
  );
};
