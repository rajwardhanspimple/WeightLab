import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { Compass, Grid3x3, Mountain, RotateCcw } from 'lucide-react';
import { ColormapName, formatNumber, sampleColormap, valueToNormalized } from '../../core/visualization/colormaps';
import { getMatrixDims, TensorRecord } from '../../core/types';
import { computeLodChannels } from '../../core/weightMath';
import {matrixEvidenceText,patternScopeLabel} from '../../core/storage/matrixEvidence';
import { VISUAL_ENCODING_TOKENS } from '../../core/visualization/visualEncoding';
import { EncodingLegend } from '../a11y/EncodingLegend';
import { disposeObject3D, removeAndDispose, setRaycasterFromPointer, useWebGLStage } from './webglStageContext';

interface Scene3DHeightmapProps {
  tensor: TensorRecord;
  values: Float32Array;
  gradValues: Float32Array | null;
  heightSource: 'weights' | 'gradients' | 'delta';
  outerIndex:number;
  learningRate?: number;
  onChangeHeightSource: (src: 'weights' | 'gradients' | 'delta') => void;
  colormap: ColormapName;
  selectedCell: { row: number; col: number };
  blastRadiusCoords: [number, number][];
  onSelectCell: (row: number, col: number) => void;
}

export const Scene3DHeightmap: React.FC<Scene3DHeightmapProps> = ({
  tensor,
  values,
  gradValues,
  heightSource,
  outerIndex,
  learningRate = 0.05,
  onChangeHeightSource,
  colormap,
  selectedCell,
  blastRadiusCoords,
  onSelectCell,
}) => {
  const stage = useWebGLStage();
  const [heightScale, setHeightScale] = useState(2.35);
  const [wireframe, setWireframe] = useState(false);
  const [dockExpanded, setDockExpanded] = useState(true);
  const [hoverInfo, setHoverInfo] = useState<{ row: number; col: number; value: number|undefined;observed?:number;expected?:number;finite?:number } | null>(null);

  const onSelectCellRef = useRef(onSelectCell);
  onSelectCellRef.current = onSelectCell;

  const { rows: fullRows, cols: fullCols } = useMemo(() => tensor.wmapTile?{rows:tensor.wmapTile.rows,cols:tensor.wmapTile.cols}:getMatrixDims(tensor.logicalShape), [tensor]);

  // Resolve active display scalar field (Weights, Gradients, or Step Delta -η*G)
  const effectiveEta = Number.isFinite(learningRate) ? Math.abs(learningRate) : 0.05;
  const displaySource = useMemo(() => {
    if (tensor.wmapTile) {
      return { tile: tensor.wmapTile, sourceLabel: 'Derived WMAP · '+patternScopeLabel(tensor.wmapTile) };
    }
    let arr = values;
    let sourceLabel = 'Weights';
    if (heightSource === 'gradients' && gradValues && gradValues.length === values.length) {
      arr = gradValues;
      sourceLabel = 'Gradients (G)';
    } else if (heightSource === 'delta' && gradValues && gradValues.length === values.length) {
      const delta = new Float32Array(values.length);
      for (let i = 0; i < values.length; i++) delta[i] = -effectiveEta * gradValues[i];
      arr = delta;
      sourceLabel = `Step Delta (-η·G, η=${effectiveEta})`;
    }
    if(heightSource!=="weights"&&sourceLabel==="Weights"){arr=new Float32Array(0);sourceLabel="Requested gradient/delta field unavailable";}
    const tile = computeLodChannels(arr, tensor.logicalShape, 64, 64, outerIndex);
    return { tile, sourceLabel:sourceLabel+` · outer ${outerIndex} · pooled observed values` };
  }, [tensor, values, gradValues, heightSource, effectiveEta,outerIndex]);

  const tileRef = useRef(displaySource.tile);
  tileRef.current = displaySource.tile;
  const fullDimsRef = useRef({ rows: fullRows, cols: fullCols });
  fullDimsRef.current = { rows: fullRows, cols: fullCols };

  const sceneApiRef = useRef<{
    rootGroup: THREE.Group;
    terrainMesh: THREE.Mesh | null;
    markerMesh: THREE.Mesh | null;
    stateMarkers: THREE.Object3D[];
    requestRender: () => void;
    setCameraPreset: (preset: 'iso' | 'top' | 'low') => void;
    widthWorld: number;
    depthWorld: number;
    heightBound: number;
  } | null>(null);

  // Attach heightmap scene group to shared PersistentWebGLStage
  useEffect(() => {
    if (!stage) return;

    const rootGroup = new THREE.Group();
    rootGroup.name = 'scene-3d-heightmap-group';
    stage.scene.add(rootGroup);

    // Calibrated reference grid positioned cleanly below lowest negative troughs
    const grid = new THREE.GridHelper(14, 14, 0x1e293b, 0x111827);
    grid.position.y = -3.0;
    rootGroup.add(grid);

    stage.setSceneFog(null);
    stage.setCameraConfig({ fov: 42, near: 0.1, far: 200, minDistance: 2.5, maxDistance: 38 });

    const setCameraPreset = (preset: 'iso' | 'top' | 'low') => {
      if (preset === 'iso') stage.transitionCamera([8.8, 7.6, 9.8], [0, 0.4, 0]);
      else if (preset === 'top') stage.transitionCamera([0.01, 15.5, 0.01], [0, 0.4, 0]);
      else stage.transitionCamera([0, 3.2, 12.2], [0, 0.4, 0]);
    };

    stage.transitionCamera([8.8, 7.6, 9.8], [0, 0, 0]);

    // Raycast hover + click to pick tensor cell
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos = { x: 0, y: 0 };

    const pickCell = (clientX: number, clientY: number) => {
      const api = sceneApiRef.current;
      if (!api?.terrainMesh || !setRaycasterFromPointer(raycaster, pointer, stage.canvasElement, stage.camera, clientX, clientY)) {
        return null;
      }
      const hits = raycaster.intersectObject(api.terrainMesh, false);
      if (hits.length === 0) return null;
      const pt = hits[0].point;
      const u = Math.max(0, Math.min(1, (pt.x + api.widthWorld / 2) / api.widthWorld));
      const v = Math.max(0, Math.min(1, (pt.z + api.depthWorld / 2) / api.depthWorld));
      const tile = tileRef.current;
      const tr = Math.min(tile.rows - 1, Math.floor(v * tile.rows));
      const tc = Math.min(tile.cols - 1, Math.floor(u * tile.cols));
      const idx=tr*tile.cols+tc;const observed=tile.observedCounts?.[idx],expected=tile.expectedCounts?.[idx],finite=tile.finiteCounts?.[idx];const val=tile.patternScope?.kind==="unavailable"||observed===0?undefined:tile.signedMean[idx];

      const full = fullDimsRef.current;
      const row = Math.min(full.rows - 1, Math.floor(v * full.rows));
      const col = Math.min(full.cols - 1, Math.floor(u * full.cols));
      return { row,col,value:val,observed,expected,finite };
    };

    let lastMove = 0;
    stage.setPointerHandlers({
      onPointerDown: (e) => {
        downPos = { x: e.clientX, y: e.clientY };
      },
      onPointerUp: (e) => {
        if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 6) return;
        const hit = pickCell(e.clientX, e.clientY);
        if (hit) {
          onSelectCellRef.current(hit.row, hit.col);
        }
      },
      onPointerMove: (e) => {
        const now = performance.now();
        if (now - lastMove < 40) return;
        lastMove = now;
        const hit = pickCell(e.clientX, e.clientY);
        setHoverInfo(hit);
        stage.canvasElement.style.cursor = hit ? 'crosshair' : 'grab';
      },
      onPointerLeave: () => {
        setHoverInfo(null);
        stage.canvasElement.style.cursor = 'grab';
      },
    });

    sceneApiRef.current = {
      rootGroup,
      terrainMesh: null,
      markerMesh: null,
      stateMarkers: [],
      requestRender: stage.requestRender,
      setCameraPreset,
      widthWorld: 10,
      depthWorld: 10,
      heightBound: 1e-4,
    };

    return () => {
      stage.setPointerHandlers(null);
      stage.scene.remove(rootGroup);
      disposeObject3D(rootGroup);
      sceneApiRef.current = null;
      stage.requestRender();
    };
  }, [stage]);

  // Rebuild heightmap geometry on data / colormap / blast-radius / wireframe changes
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { rootGroup: scene, requestRender } = api;

    api.terrainMesh = removeAndDispose(scene, api.terrainMesh);
    for (const obj of api.stateMarkers) removeAndDispose(scene, obj);
    api.stateMarkers = [];

    const { tile } = displaySource;
    const rows = Math.max(2, tile.rows);
    const cols = Math.max(2, tile.cols);
    const widthWorld = 10;
    const depthWorld = Math.max(3.5, Math.min(10, (rows / Math.max(1, cols)) * 10));
    api.widthWorld = widthWorld;
    api.depthWorld = depthWorld;

    const geo = new THREE.PlaneGeometry(widthWorld, depthWorld, cols - 1, rows - 1);
    geo.rotateX(-Math.PI / 2);

    // Map blast-radius tensor coords onto LOD tile cells for amber highlight
    const blastSet = new Set<number>();
    for (const [r, c] of blastRadiusCoords) {
      const tr = Math.min(rows - 1, Math.floor((r / Math.max(1, fullRows)) * rows));
      const tc = Math.min(cols - 1, Math.floor((c / Math.max(1, fullCols)) * cols));
      blastSet.add(tr * cols + tc);
    }

    // Compute robust RMS-based dynamic range so single extreme outliers don't wash out terrain contrast
    let sumSq=0,nFinite=0;for(const v of tile.signedMean)if(Number.isFinite(v)){sumSq+=v*v;nFinite++;}
    const rms=Math.sqrt(sumSq/Math.max(1,nFinite));
    const colorBound = Math.max(rms * 2.2, 1e-4);
    const heightBound = Math.max(rms * 3.0, 1e-4);
    api.heightBound = heightBound;

    const pos = geo.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    const tmpColor = new THREE.Color();

    // Procedural surface pattern texture (white on normal vertices so vertexColors pass through untouched)
    const tilePx = 8;
    const texCanvas = document.createElement('canvas');
    texCanvas.width = Math.max(8, cols * tilePx);
    texCanvas.height = Math.max(8, rows * tilePx);
    const texCtx = texCanvas.getContext('2d');
    if (texCtx) {
      texCtx.fillStyle = '#FFFFFF';
      texCtx.fillRect(0, 0, texCanvas.width, texCanvas.height);
    }

    const nonfinitePositions: [number, number, number][] = [];
    const blastPositions: [number, number, number][] = [];
    const maxBeacons = 512;

    const unHex = new THREE.Color(VISUAL_ENCODING_TOKENS.unavailable.color).getHex();
    const nfHex = new THREE.Color(VISUAL_ENCODING_TOKENS.nonfinite.color).getHex();
    const brHex = new THREE.Color(VISUAL_ENCODING_TOKENS.blast_radius.color).getHex();

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const vIdx = r * cols + c;
        if (vIdx >= pos.count) continue;
        const srcR = Math.min(tile.rows - 1, r);
        const srcC = Math.min(tile.cols - 1, c);
        const tIdx = srcR * tile.cols + srcC;
        const val=tile.signedMean[tIdx],observed=tile.observedCounts?.[tIdx],finite=tile.finiteCounts?.[tIdx],expected=tile.expectedCounts?.[tIdx],missing=tile.patternScope?.kind==="unavailable"||observed===0,nonfinite=!missing&&!Number.isFinite(val),partial=observed!==undefined&&expected!==undefined&&finite!==expected;
        const clampedH=missing||nonfinite?0:Math.max(-1.6,Math.min(1.6,val/heightBound));
        const y = clampedH * heightScale * 0.72;
        pos.setY(vIdx, y);

        const isBlastOrPartial = partial || blastSet.has(vIdx);
        if (missing || nonfinite || isBlastOrPartial) {
          tmpColor.setHex(missing ? unHex : nonfinite ? nfHex : brHex);
          colors[vIdx * 3] = tmpColor.r;
          colors[vIdx * 3 + 1] = tmpColor.g;
          colors[vIdx * 3 + 2] = tmpColor.b;

          if (texCtx) {
            const tx = c * tilePx;
            const ty = r * tilePx;
            if (missing) {
              // Diagonal hatch pattern for unavailable cells
              texCtx.fillStyle = '#B8C4D4';
              texCtx.fillRect(tx, ty, tilePx, tilePx);
              texCtx.strokeStyle = '#334155';
              texCtx.lineWidth = 1.4;
              texCtx.beginPath();
              texCtx.moveTo(tx, ty + tilePx);
              texCtx.lineTo(tx + tilePx, ty);
              texCtx.stroke();
            } else if (nonfinite) {
              // High-contrast crosshatch for non-finite cells
              texCtx.fillStyle = '#FFE4E6';
              texCtx.fillRect(tx, ty, tilePx, tilePx);
              texCtx.strokeStyle = '#1E293B';
              texCtx.lineWidth = 1.5;
              texCtx.beginPath();
              texCtx.moveTo(tx, ty);
              texCtx.lineTo(tx + tilePx, ty + tilePx);
              texCtx.moveTo(tx + tilePx, ty);
              texCtx.lineTo(tx, ty + tilePx);
              texCtx.stroke();
            } else {
              // Dotted corner brackets for partial / blast-radius cells
              texCtx.fillStyle = '#FEF3C7';
              texCtx.fillRect(tx, ty, tilePx, tilePx);
              texCtx.strokeStyle = '#1E293B';
              texCtx.lineWidth = 1.3;
              texCtx.strokeRect(tx + 1, ty + 1, tilePx - 2, tilePx - 2);
            }
          }

          const wx = pos.getX(vIdx);
          const wz = pos.getZ(vIdx);
          if (nonfinite && nonfinitePositions.length < maxBeacons) {
            nonfinitePositions.push([wx, y, wz]);
          } else if (isBlastOrPartial && blastPositions.length < maxBeacons) {
            blastPositions.push([wx, y, wz]);
          }
        } else {
          const norm = valueToNormalized(val, -colorBound, colorBound, colormap !== 'viridis');
          const rgb = sampleColormap(norm, colormap);
          tmpColor.setRGB(rgb.r / 255, rgb.g / 255, rgb.b / 255, THREE.SRGBColorSpace);
          colors[vIdx * 3] = tmpColor.r;
          colors[vIdx * 3 + 1] = tmpColor.g;
          colors[vIdx * 3 + 2] = tmpColor.b;
        }
      }
    }

    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();

    const patternTex = new THREE.CanvasTexture(texCanvas);
    patternTex.colorSpace = THREE.SRGBColorSpace;
    patternTex.minFilter = THREE.LinearFilter;
    patternTex.magFilter = THREE.NearestFilter;
    patternTex.needsUpdate = true;

    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      map: patternTex,
      roughness: 0.56,
      metalness: 0.1,
      envMapIntensity: 0.42,
      side: THREE.DoubleSide,
      wireframe,
    });
    const mesh = new THREE.Mesh(geo, mat);
    scene.add(mesh);
    api.terrainMesh = mesh;

    // Instanced 3D non-color beacon markers for non-finite (pyramids) and blast-radius/partial (rings)
    const dummy = new THREE.Object3D();
    if (nonfinitePositions.length > 0) {
      const nfGeo = new THREE.ConeGeometry(0.11, 0.28, 4);
      const nfMat = new THREE.MeshStandardMaterial({
        color: VISUAL_ENCODING_TOKENS.nonfinite.color,
        roughness: 0.3,
        metalness: 0.2,
      });
      const nfInst = new THREE.InstancedMesh(nfGeo, nfMat, nonfinitePositions.length);
      for (let i = 0; i < nonfinitePositions.length; i++) {
        const [bx, by, bz] = nonfinitePositions[i];
        dummy.position.set(bx, by + 0.16, bz);
        dummy.rotation.set(0, Math.PI / 4, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        nfInst.setMatrixAt(i, dummy.matrix);
      }
      nfInst.instanceMatrix.needsUpdate = true;
      scene.add(nfInst);
      api.stateMarkers.push(nfInst);
    }

    if (blastPositions.length > 0) {
      const brGeo = new THREE.TorusGeometry(0.12, 0.03, 6, 12);
      brGeo.rotateX(Math.PI / 2);
      const brMat = new THREE.MeshStandardMaterial({
        color: VISUAL_ENCODING_TOKENS.blast_radius.color,
        roughness: 0.3,
        metalness: 0.2,
      });
      const brInst = new THREE.InstancedMesh(brGeo, brMat, blastPositions.length);
      for (let i = 0; i < blastPositions.length; i++) {
        const [bx, by, bz] = blastPositions[i];
        dummy.position.set(bx, by + 0.08, bz);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        brInst.setMatrixAt(i, dummy.matrix);
      }
      brInst.instanceMatrix.needsUpdate = true;
      scene.add(brInst);
      api.stateMarkers.push(brInst);
    }

    requestRender();
  }, [stage, displaySource, colormap, heightScale, wireframe, blastRadiusCoords, fullRows, fullCols]);

  // Lightweight marker-position sync on cell selection (avoids rebuilding terrain geometry/normals)
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { rootGroup: scene, requestRender } = api;

    if (!api.markerMesh) {
      const pinGeo = new THREE.SphereGeometry(0.14, 12, 12);
      const pinMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
      const pin = new THREE.Mesh(pinGeo, pinMat);
      scene.add(pin);
      api.markerMesh = pin;
    }

    const { tile } = displaySource;
    const selU = (selectedCell.col + 0.5) / Math.max(1, fullCols);
    const selV = (selectedCell.row + 0.5) / Math.max(1, fullRows);
    const selTr = Math.min(tile.rows - 1, Math.floor(selV * tile.rows));
    const selTc = Math.min(tile.cols - 1, Math.floor(selU * tile.cols));
    const selIdx = selTr * tile.cols + selTc;
    const selVal = tile.signedMean[selIdx];
    const selY = Number.isFinite(selVal)
      ? Math.max(-1.6, Math.min(1.6, selVal / api.heightBound)) * heightScale * 0.72
      : 0;

    api.markerMesh.position.set(
      selU * api.widthWorld - api.widthWorld / 2,
      selY + 0.18,
      selV * api.depthWorld - api.depthWorld / 2,
    );

    requestRender();
  }, [stage, selectedCell, displaySource, heightScale, fullRows, fullCols]);

  const hasGrads = Boolean(gradValues && gradValues.length === values.length && !tensor.wmapTile);

  const totalCells = Math.max(0, fullRows * fullCols);

  // This describes the displayed LOD tile, not the selected original value.
  const selectedCellReadout = useMemo(() => {
    const label = `Selected cell [${selectedCell.row}, ${selectedCell.col}]; pooled mean `;
    const tile = displaySource.tile;
    if (tile.rows <= 0 || tile.cols <= 0 || tile.patternScope?.kind === 'unavailable') return label + 'Unavailable';
    const selU = (selectedCell.col + 0.5) / Math.max(1, fullCols);
    const selV = (selectedCell.row + 0.5) / Math.max(1, fullRows);
    const tr = Math.min(tile.rows - 1, Math.floor(selV * tile.rows));
    const tc = Math.min(tile.cols - 1, Math.floor(selU * tile.cols));
    const idx = tr * tile.cols + tc;
    const observed = tile.observedCounts?.[idx], finite = tile.finiteCounts?.[idx], expected = tile.expectedCounts?.[idx];
    const val = observed === 0 ? undefined : tile.signedMean[idx];
    const counts = [finite, observed, expected].every(Number.isFinite)
      ? `; ${finite} finite, ${observed} of ${expected} observed` : '';
    return label + matrixEvidenceText(val, formatNumber) + counts;
  }, [displaySource.tile, selectedCell.row, selectedCell.col, fullRows, fullCols]);

  const accessibleSummary = useMemo(() => {
    return `3D Heightmap for ${tensor.name}. Source: ${displaySource.sourceLabel}, LOD grid ${displaySource.tile.rows} by ${displaySource.tile.cols}, full matrix ${fullRows} by ${fullCols}, wireframe ${wireframe ? 'on' : 'off'}, height scale ${heightScale.toFixed(2)}. ${selectedCellReadout}. Arrow keys orbit; Shift plus Arrow keys pan; Plus or Minus zoom; Home or 0 reset; Left or Right Bracket step cells; Enter or Space inspect cell; Escape moves focus to the camera toolbar.`;
  }, [
    tensor.name,
    displaySource.sourceLabel,
    displaySource.tile.rows,
    displaySource.tile.cols,
    fullRows,
    fullCols,
    wireframe,
    heightScale,
    selectedCellReadout,
  ]);

  const liveCellAnnouncement = `${displaySource.sourceLabel}. ${selectedCellReadout}.`;

  useEffect(() => {
    if (!stage) return;
    stage.setAccessibilityConfig({
      label: `3D Heightmap viewport for ${tensor.name}`,
      summary: accessibleSummary,
      liveAnnouncement: liveCellAnnouncement,
      dataTestId: 'scene-3d-heightmap',
      canStepItems: totalCells > 0,
      canActivateItem: totalCells > 0,
      activateLabel: 'Inspect Cell',
      itemNoun: 'cell',
      onResetView: () => sceneApiRef.current?.setCameraPreset('iso'),
      onStepItem: (delta) => {
        const dims = fullDimsRef.current;
        const total = dims.rows * dims.cols;
        if (total <= 0) return 'No grid cells available';
        const curIdx = selectedCell.row * dims.cols + selectedCell.col;
        const nextIdx = (curIdx + delta + total) % total;
        const nextRow = Math.floor(nextIdx / dims.cols);
        const nextCol = nextIdx % dims.cols;
        onSelectCellRef.current(nextRow, nextCol);
        return `Selected cell [${nextRow}, ${nextCol}]`;
      },
      onActivateItem: () => {
        onSelectCellRef.current(selectedCell.row, selectedCell.col);
        return selectedCellReadout;
      },
    });
  }, [stage, tensor.name, accessibleSummary, liveCellAnnouncement, totalCells, selectedCell.row, selectedCell.col, selectedCellReadout]);

  return (
    <>
      {!stage && <div className="sr-only" data-testid="accessible-3d-summary">{accessibleSummary}</div>}

      {/* Top-left coordinate & surface readout */}
      <div className="pointer-events-none absolute top-3 left-3 bg-[#0E131D] border border-border-subtle rounded px-2.5 py-1.5 text-[11px] font-mono">
        <div className="text-[#F8FAFC] font-semibold flex items-center gap-1.5">
          <Mountain className="w-3.5 h-3.5 text-[#06B6D4]" />
          <span className="truncate max-w-[260px]">{tensor.name}</span>
        </div>
        <div className="text-[10px] text-[#94A3B8] mt-0.5 tabular-nums space-y-1">
          <div>
            {displaySource.sourceLabel} · LOD {displaySource.tile.rows}×{displaySource.tile.cols}
            {blastRadiusCoords.length > 0 && (
              <span className="text-[#F59E0B]"> · Blast radius {blastRadiusCoords.length}</span>
            )}
          </div>
          {!tensor.wmapTile && (
            <EncodingLegend
              compact
              ariaLabel="3D heightmap diagnostic pattern legend"
              items={[
                { tokenKey: 'unavailable', label: 'Hatch: unavailable' },
                { tokenKey: 'nonfinite', label: 'Crosshatch + pyramid: non-finite' },
                { tokenKey: 'blast_radius', label: 'Brackets + ring: partial/blast' },
              ]}
            />
          )}
        </div>
      </div>

      {/* Top-right live probe */}
      <div className="pointer-events-none absolute top-3 right-3 bg-[#0E131D] border border-border-subtle rounded px-2.5 py-1.5 text-[11px] font-mono tabular-nums">
        {hoverInfo ? (
          <>
            <div className="text-[#22D3EE]">
              [{hoverInfo.row}, {hoverInfo.col}]
            </div>
            <div className="text-[#F8FAFC] text-[11px]">{matrixEvidenceText(hoverInfo.value,formatNumber)}{hoverInfo.value!==undefined?" · pooled mean":""}</div>
            {hoverInfo.expected!==undefined&&<div className="text-[10px] text-[#94A3B8]">{hoverInfo.finite}/{hoverInfo.expected} finite · {hoverInfo.observed}/{hoverInfo.expected} observed</div>}
            {(fullRows > displaySource.tile.rows || fullCols > displaySource.tile.cols) && (
              <div className="text-[9px] text-text-muted">
                Pooled {displaySource.tile.rows}×{displaySource.tile.cols} LOD mean
              </div>
            )}
          </>
        ) : (
          <>
            <div className="text-text-muted">
              Selected [{selectedCell.row}, {selectedCell.col}]
            </div>
            <div className="text-[#94A3B8] text-[10px]">Click terrain to inspect cell</div>
          </>
        )}
      </div>

      {/* Collapsible compact bottom dock */}
      <div className="absolute bottom-3 left-1/2 -translate-x-1/2 flex items-center gap-1.5 bg-[#0E131D] border border-border-subtle rounded px-2 py-1.5 text-[11px]">
        <button
          type="button"
          onClick={() => setDockExpanded((v) => !v)}
          className="px-1.5 py-0.5 text-[#94A3B8] hover:text-[#F8FAFC] flex items-center gap-1"
          title="Toggle heightmap controls"
        >
          <Compass className="w-3.5 h-3.5 text-[#06B6D4]" />
          <span className="font-mono text-[10px] uppercase tracking-wider">3D</span>
        </button>

        {dockExpanded && (
          <>
            <span className="w-px h-4 bg-[#1E293B]" />
            <button
              type="button"
              onClick={() => sceneApiRef.current?.setCameraPreset('iso')}
              className="px-2 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0] flex items-center gap-1"
            >
              <RotateCcw className="w-3 h-3" />
              Iso
            </button>
            <button
              type="button"
              onClick={() => sceneApiRef.current?.setCameraPreset('top')}
              className="px-2 py-0.5 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0]"
            >
              Top
            </button>
            <button
              type="button"
              onClick={() => setWireframe((w) => !w)}
              className={`px-2 py-0.5 rounded flex items-center gap-1 ${
                wireframe
                  ?'bg-[#06B6D4]/20 text-[#22D3EE] border border-[#06B6D4]/50'
                  : 'bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0]'
              }`}
            >
              <Grid3x3 className="w-3 h-3" />
              Wire
            </button>
            <span className="w-px h-4 bg-[#1E293B]" />
            <label className="flex items-center gap-1.5 text-[10px] font-mono text-[#94A3B8]">
              Z
              <input
                type="range"
                min={0.5}
                max={4.5}
                step={0.15}
                value={heightScale}
                onChange={(e) => setHeightScale(Number(e.target.value))}
                className="w-16 accent-[#06B6D4]"
                aria-label="Height displacement scale"
              />
            </label>
            {hasGrads && (
              <>
                <span className="w-px h-4 bg-[#1E293B]" />
                <select
                  aria-label="3D heightmap data source"
                  value={heightSource}
                  onChange={(e) => onChangeHeightSource(e.target.value as 'weights' | 'gradients' | 'delta')}
                  className="bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[11px] font-mono text-[#E2E8F0]"
                >
                  <option value="weights">Weights</option>
                  <option value="gradients">Gradients</option>
                  <option value="delta">Step Δ (-η·G)</option>
                </select>
              </>
            )}
          </>
        )}
      </div>
    </>
  );
};
