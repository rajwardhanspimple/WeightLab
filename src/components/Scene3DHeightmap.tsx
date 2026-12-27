import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Compass, Grid3x3, Mountain, RotateCcw } from 'lucide-react';
import { ColormapName, formatNumber, sampleColormap, valueToNormalized } from '../core/colormaps';
import { getMatrixDims, TensorRecord } from '../core/types';
import { computeLodChannels } from '../core/weightMath';
import {matrixEvidenceText,patternScopeLabel} from '../core/matrixEvidence';
import { Accessible3DViewport } from './Accessible3DViewport';
import { useAccessibleOrbitControls } from './useAccessibleOrbitControls';
import { VISUAL_ENCODING_TOKENS } from '../core/visualEncoding';
import { EncodingLegend } from './EncodingLegend';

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
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [heightScale, setHeightScale] = useState(2.35);
  const [wireframe, setWireframe] = useState(false);
  const [dockExpanded, setDockExpanded] = useState(true);
  const [contextLost, setContextLost] = useState(false);
  const [canvasElement, setCanvasElement] = useState<HTMLCanvasElement | null>(null);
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
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    terrainMesh: THREE.Mesh | null;
    markerMesh: THREE.Mesh | null;
    stateMarkers: THREE.Object3D[];
    requestRender: () => void;
    setCameraPreset: (preset: 'iso' | 'top' | 'low') => void;
    widthWorld: number;
    depthWorld: number;
    heightBound: number;
  } | null>(null);

  // Mount Three.js renderer ONCE
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x07090e);

    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 200);
    camera.position.set(8.8, 7.6, 9.8);

    let isSoftwareGl = false;
    try {
      const probe = document.createElement('canvas');
      const gl = probe.getContext('webgl2') || probe.getContext('webgl');
      if (gl) {
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        if (ext) {
          const info = `${gl.getParameter(ext.UNMASKED_VENDOR_WEBGL)} ${gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)}`.toLowerCase();
          isSoftwareGl = /swiftshader|llvmpipe|software|microsoft basic|mesa offscreen/.test(info);
        }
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
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.02;
    renderer.shadowMap.enabled = !isSoftwareGl;
    container.appendChild(renderer.domElement);
    setCanvasElement(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;

    scene.add(new THREE.HemisphereLight(0x7dd3fc, 0x0b1220, 0.72));
    const key = new THREE.DirectionalLight(0xfff4e6, 1.2);
    key.position.set(10, 16, 12);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0x06b6d4, 0.55);
    fill.position.set(-10, 8, -10);
    scene.add(fill);

    // Calibrated reference grid positioned cleanly below lowest negative troughs
    const grid = new THREE.GridHelper(14, 14, 0x1e293b, 0x111827);
    grid.position.y = -3.0;
    scene.add(grid);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.08;
    controls.maxDistance = 38;
    controls.minDistance = 2.5;
    controls.target.set(0, 0, 0);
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
          performance.now() - startTs > 120
        ) {
          gl.deleteSync(sync);
          done();
        } else {
          setTimeout(poll, 10);
        }
      };
      setTimeout(poll, 10);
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
      if (!pendingRaf) pendingRaf = requestAnimationFrame(doRender);
    };

    controls.addEventListener('change', requestRender);

    const setCameraPreset = (preset: 'iso' | 'top' | 'low') => {
      if (preset === 'iso') camera.position.set(8.8, 7.6, 9.8);
      else if (preset === 'top') camera.position.set(0.01, 15.5, 0.01);
      else camera.position.set(0, 3.2, 12.2);
      controls.target.set(0, 0.4, 0);
      controls.update();
      requestRender();
    };

    // Raycast hover + click to pick tensor cell
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos = { x: 0, y: 0 };

    const pickCell = (clientX: number, clientY: number) => {
      const api = sceneApiRef.current;
      if (!api || !api.terrainMesh) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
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

    const onPointerDown = (e: PointerEvent) => {
      downPos = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 6) return;
      const hit = pickCell(e.clientX, e.clientY);
      if (hit) {
        onSelectCellRef.current(hit.row, hit.col);
      }
    };

    let lastMove = 0;
    const onPointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastMove < 40) return;
      lastMove = now;
      const hit = pickCell(e.clientX, e.clientY);
      setHoverInfo(hit);
      renderer.domElement.style.cursor = hit ? 'crosshair' : 'grab';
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
      terrainMesh: null,
      markerMesh: null,
      stateMarkers: [],
      requestRender,
      setCameraPreset,
      widthWorld: 10,
      depthWorld: 10,
      heightBound: 1e-4,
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
      if (sceneApiRef.current?.terrainMesh) {
        scene.remove(sceneApiRef.current.terrainMesh);
        sceneApiRef.current.terrainMesh.geometry.dispose();
        (sceneApiRef.current.terrainMesh.material as THREE.Material).dispose();
      }
      if (sceneApiRef.current?.markerMesh) {
        scene.remove(sceneApiRef.current.markerMesh);
        sceneApiRef.current.markerMesh.geometry.dispose();
        (sceneApiRef.current.markerMesh.material as THREE.Material).dispose();
      }
      controls.dispose();
      const apiOnUnmount = sceneApiRef.current;
      if (apiOnUnmount) {
        if (apiOnUnmount.terrainMesh) {
          apiOnUnmount.terrainMesh.geometry.dispose();
          const tMat = apiOnUnmount.terrainMesh.material as THREE.MeshStandardMaterial;
          tMat.map?.dispose();
          tMat.dispose();
        }
        if (apiOnUnmount.markerMesh) {
          apiOnUnmount.markerMesh.geometry.dispose();
          (apiOnUnmount.markerMesh.material as THREE.Material).dispose();
        }
        for (const obj of apiOnUnmount.stateMarkers) {
          const meshLike = obj as THREE.Mesh;
          meshLike.geometry?.dispose();
          const m = meshLike.material;
          if (Array.isArray(m)) m.forEach((mat) => mat.dispose());
          else if (m) m.dispose();
        }
      }
      envTex.dispose();
      pmrem.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      setCanvasElement(null);
      sceneApiRef.current = null;
    };
  }, []);

  // Rebuild heightmap geometry on data / colormap / blast-radius / wireframe changes
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { scene, requestRender } = api;

    if (api.terrainMesh) {
      scene.remove(api.terrainMesh);
      api.terrainMesh.geometry.dispose();
      const tMat = api.terrainMesh.material as THREE.MeshStandardMaterial;
      tMat.map?.dispose();
      tMat.dispose();
      api.terrainMesh = null;
    }
    if (api.stateMarkers.length > 0) {
      for (const obj of api.stateMarkers) {
        scene.remove(obj);
        const meshLike = obj as THREE.Mesh;
        meshLike.geometry?.dispose();
        const m = meshLike.material;
        if (Array.isArray(m)) m.forEach((mat) => mat.dispose());
        else if (m) m.dispose();
      }
      api.stateMarkers = [];
    }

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
  }, [displaySource, colormap, heightScale, wireframe, blastRadiusCoords, fullRows, fullCols]);

  // Lightweight marker-position sync on cell selection (avoids rebuilding terrain geometry/normals)
  useEffect(() => {
    const api = sceneApiRef.current;
    if (!api) return;
    const { scene, requestRender } = api;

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
  }, [selectedCell, displaySource, heightScale, fullRows, fullCols]);

  const hasGrads = Boolean(gradValues && gradValues.length === values.length && !tensor.wmapTile);

  const totalCells = Math.max(0, fullRows * fullCols);

  const selectedCellSummaryValue = useMemo(() => {
    const tile = displaySource.tile;
    if (tile.rows <= 0 || tile.cols <= 0) return 'unavailable';
    const selU = (selectedCell.col + 0.5) / Math.max(1, fullCols);
    const selV = (selectedCell.row + 0.5) / Math.max(1, fullRows);
    const tr = Math.min(tile.rows - 1, Math.floor(selV * tile.rows));
    const tc = Math.min(tile.cols - 1, Math.floor(selU * tile.cols));
    const idx = tr * tile.cols + tc;
    const observed = tile.observedCounts?.[idx];
    const val = tile.patternScope?.kind === 'unavailable' || observed === 0 ? undefined : tile.signedMean[idx];
    return matrixEvidenceText(val, formatNumber);
  }, [displaySource.tile, selectedCell.row, selectedCell.col, fullRows, fullCols]);

  const accessibleSummary = useMemo(() => {
    return `3D Heightmap for ${tensor.name}. Source: ${displaySource.sourceLabel}, LOD grid ${displaySource.tile.rows} by ${displaySource.tile.cols}, full matrix ${fullRows} by ${fullCols}, wireframe ${wireframe ? 'on' : 'off'}, height scale ${heightScale.toFixed(2)}. Selected cell [${selectedCell.row}, ${selectedCell.col}] value ${selectedCellSummaryValue}. Use Arrow keys to orbit, Shift plus Arrow keys to pan, Plus or Minus to zoom, Home or 0 to reset view, Left or Right Bracket to step grid cells, Enter or Space to inspect selected cell, and Escape to move focus to the camera toolbar.`;
  }, [
    tensor.name,
    displaySource.sourceLabel,
    displaySource.tile.rows,
    displaySource.tile.cols,
    fullRows,
    fullCols,
    wireframe,
    heightScale,
    selectedCell.row,
    selectedCell.col,
    selectedCellSummaryValue,
  ]);

  const liveCellAnnouncement = useMemo(() => {
    return `${displaySource.sourceLabel}. Selected cell [${selectedCell.row}, ${selectedCell.col}], value ${selectedCellSummaryValue}.`;
  }, [displaySource.sourceLabel, selectedCell.row, selectedCell.col, selectedCellSummaryValue]);

  const accessibleControls = useAccessibleOrbitControls({
    canvasElement,
    getController: () => {
      const api = sceneApiRef.current;
      return api ? { camera: api.camera, controls: api.controls, requestRender: api.requestRender } : null;
    },
    label: `3D Heightmap viewport for ${tensor.name}`,
    liveAnnouncement: liveCellAnnouncement,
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
      return `Cell [${selectedCell.row}, ${selectedCell.col}] value ${selectedCellSummaryValue}`;
    },
  });

  return (
    <Accessible3DViewport
      summary={accessibleSummary}
      controlsApi={accessibleControls}
      dataTestId="scene-3d-heightmap"
      canStepItems={totalCells > 0}
      canActivateItem={totalCells > 0}
      activateLabel="Inspect Cell"
      itemNoun="cell"
    >
      <div ref={containerRef} className="w-full h-full" />

      {/* Top-left coordinate & surface readout */}
      <div className="pointer-events-none absolute top-3 left-3 bg-surface border border-border-subtle rounded px-2.5 py-1.5 text-[11px] font-mono">
        <div className="text-text-bright font-semibold flex items-center gap-1.5">
          <Mountain className="w-3.5 h-3.5 text-accent-cyan" />
          <span className="truncate max-w-[260px]">{tensor.name}</span>
        </div>
        <div className="text-[10px] text-text-muted mt-0.5 tabular-nums space-y-1">
          <div>
            {displaySource.sourceLabel} · LOD {displaySource.tile.rows}×{displaySource.tile.cols}
            {blastRadiusCoords.length > 0 && (
              <span className="text-accent-amber"> · Blast radius {blastRadiusCoords.length}</span>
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
      <div className="pointer-events-none absolute top-3 right-3 bg-surface border border-border-subtle rounded px-2.5 py-1.5 text-[11px] font-mono tabular-nums">
        {hoverInfo ? (
          <>
            <div className="text-accent-cyan-bright">
              [{hoverInfo.row}, {hoverInfo.col}]
            </div>
            <div className="text-text-bright text-[11px]">{matrixEvidenceText(hoverInfo.value,formatNumber)}{hoverInfo.value!==undefined?" · pooled mean":""}</div>
            {hoverInfo.expected!==undefined&&<div className="text-[10px] text-text-muted">{hoverInfo.finite}/{hoverInfo.expected} finite · {hoverInfo.observed}/{hoverInfo.expected} observed</div>}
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
            <div className="text-text-muted text-[10px]">Click terrain to inspect cell</div>
          </>
        )}
      </div>

      {contextLost && (
        <div className="absolute inset-0 flex items-center justify-center bg-obsidian/90 text-xs font-mono text-accent-amber">
          WebGL context lost — awaiting browser restore...
        </div>
      )}

      {/* Collapsible compact bottom dock */}
      <div className="absolute bottom-3 left-1/2 -translate-x-1/2 flex items-center gap-1.5 bg-surface border border-border-subtle rounded px-2 py-1.5 text-[11px]">
        <button
          type="button"
          onClick={() => setDockExpanded((v) => !v)}
          className="px-1.5 py-0.5 text-text-muted hover:text-text-bright flex items-center gap-1"
          title="Toggle heightmap controls"
        >
          <Compass className="w-3.5 h-3.5 text-accent-cyan" />
          <span className="font-mono text-[10px] uppercase tracking-wider">3D</span>
        </button>

        {dockExpanded && (
          <>
            <span className="w-px h-4 bg-surface-hover" />
            <button
              type="button"
              onClick={() => sceneApiRef.current?.setCameraPreset('iso')}
              className="px-2 py-0.5 rounded bg-surface-elevated hover:bg-surface-hover text-text-primary flex items-center gap-1"
            >
              <RotateCcw className="w-3 h-3" />
              Iso
            </button>
            <button
              type="button"
              onClick={() => sceneApiRef.current?.setCameraPreset('top')}
              className="px-2 py-0.5 rounded bg-surface-elevated hover:bg-surface-hover text-text-primary"
            >
              Top
            </button>
            <button
              type="button"
              onClick={() => setWireframe((w) => !w)}
              className={`px-2 py-0.5 rounded flex items-center gap-1 ${
                wireframe
                  ?'bg-accent-cyan/20 text-accent-cyan-bright border border-accent-cyan/50'
                  : 'bg-surface-elevated hover:bg-surface-hover text-text-primary'
              }`}
            >
              <Grid3x3 className="w-3 h-3" />
              Wire
            </button>
            <span className="w-px h-4 bg-surface-hover" />
            <label className="flex items-center gap-1.5 text-[10px] font-mono text-text-muted">
              Z
              <input
                type="range"
                min={0.5}
                max={4.5}
                step={0.15}
                value={heightScale}
                onChange={(e) => setHeightScale(Number(e.target.value))}
                className="w-16 accent-accent-cyan"
                aria-label="Height displacement scale"
              />
            </label>
            {hasGrads && (
              <>
                <span className="w-px h-4 bg-surface-hover" />
                <select
                  aria-label="3D heightmap data source"
                  value={heightSource}
                  onChange={(e) => onChangeHeightSource(e.target.value as 'weights' | 'gradients' | 'delta')}
                  className="bg-surface-elevated border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[11px] font-mono text-text-primary"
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
    </Accessible3DViewport>
  );
};
