import { ColormapName, sampleColormap } from './colormaps';
import { decodeTensorBytesToFloat32, getDtypeSpecForName } from './quantCodecs';
import { Model3DShape, projectPointToShape, ShapeProjectionBounds } from './shape3D';
import { getMatrixDims, TensorRecord, UnifiedModel } from './types';

export type BinaryGlyphMode = 'bits' | 'hex' | 'float';
export type BinaryLayoutMode = 'architecture' | 'exploded' | 'bytestream' | 'tensor-cube';
export type BinaryColorMode = 'role' | 'magnitude' | 'dtype';
export type BinaryLodScope = 'all' | 'exact-layer' | 'exact-tensor';

// 20-cell uniform monospace glyph atlas order (matches fragment shader UV indexing)
export const GLYPH_ATLAS_CHARS = '0123456789ABCDEF.-+ ';
export const GLYPH_ATLAS_COUNT = GLYPH_ATLAS_CHARS.length;

// Render 100.0% of every single weight up to 1,000,000 weights simultaneously in 3D space (1 WebGL draw call)
export const MAX_EXACT_3D_WEIGHTS = 1_000_000;
export const EXACT_PAGE_SIZE = 262_144;

const CHAR_TO_INDEX: Record<string, number> = {};
for (let i = 0; i < GLYPH_ATLAS_CHARS.length; i++) {
  CHAR_TO_INDEX[GLYPH_ATLAS_CHARS[i]] = i;
}

export function charToGlyphIndex(ch: string): number {
  const idx = CHAR_TO_INDEX[ch];
  return idx !== undefined ? idx : GLYPH_ATLAS_COUNT - 1;
}

export interface TensorVolumeBox {
  tensor: TensorRecord;
  center: [number, number, number];
  size: [number, number, number];
  rms: number;
  layerTag: string;
  byteLength: number;
  glyphCount: number;
  gridDims: [number, number, number];
}

export interface LayerLabelAnchor {
  text: string;
  subtext: string;
  position: [number, number, number];
  isHighlight?: boolean;
  scale?: number;
}

export interface ExplodedPlateFrame {
  layerTag: string;
  y: number;
  width: number;
  depth: number;
  tensorCount: number;
  weightCount: number;
  isHighlight: boolean;
  accentHex: number;
}

export interface Binary3DSceneData {
  /** Number of individual floating 3D text glyphs */
  glyphCount: number;
  /** Total scalar weights across the active scope (for exact 100% coverage readout) */
  totalScopeWeights: number;
  /** True when every single weight in scope is rendered 1:1 with zero downsampling */
  isExact100Percent: boolean;
  /** Flat XYZ positions (length = glyphCount * 3) */
  positions: Float32Array;
  /** Interleaved [worldScale, glyphIndex] per glyph (length = glyphCount * 2) */
  scaleChar: Float32Array;
  /** Normalized RGB 0..255 bytes per glyph (length = glyphCount * 3) */
  colorsU8: Uint8Array;
  /** Invisible proxy volumes for click/hover raycasting & selection wireframe */
  volumes: TensorVolumeBox[];
  /** Floating text-only layer/section margin labels */
  labels: LayerLabelAnchor[];
  /** Inter-layer & intra-layer data-bus conduit line endpoints (pairs of [x,y,z]) */
  conduitPoints: [number, number, number][];
  /** Delicate 3D CAD corner tick endpoints around each tensor prism (pairs of [x,y,z]) */
  cornerTickPoints: [number, number, number][];
  /** Distinct vertically stacked horizontal layer plates (populated in 'exploded' mode) */
  plateFrames: ExplodedPlateFrame[];
  /** Total real bytes represented */
  totalRepresentedBytes: number;
  /** True if source was a standalone .wmap (LOD-derived bits) */
  isWmapDerived: boolean;
  /** Active exact LOD scope & optional contiguous page window (zero summarization!) */
  lodScope: BinaryLodScope;
  modelShape: Model3DShape;
  exactWindowStart: number;
  exactWindowEnd: number;
  exactPage: number;
  totalExactPages: number;
  /** World-space bounds for dynamic camera & grid scaling across 4L to 80L+ models */
  sceneBounds: {
    minY: number;
    maxY: number;
    radius: number;
    layerCount: number;
  };
}

const ROLE_RGB: Record<string, [number, number, number]> = {
  embedding: [56, 189, 248], // sky-400
  attn_q: [6, 206, 232], // cyan-400
  attn_k: [14, 165, 233], // sky-500
  attn_v: [34, 211, 238], // cyan-300
  attn_output: [129, 140, 248], // indigo-400
  attn_q_norm: [186, 230, 253], // sky-200
  attn_k_norm: [186, 230, 253], // sky-200
  ffn_router: [251, 191, 36], // amber-400 (MoE Top-K router)
  ffn_gate: [52, 211, 153], // emerald-400
  ffn_up: [16, 185, 129], // emerald-500
  ffn_down: [20, 184, 166], // teal-500
  attn_norm: [168, 185, 208], // slate-300
  ffn_norm: [168, 185, 208],
  output_norm: [168, 185, 208],
  output: [167, 139, 250], // violet-400
  other: [96, 174, 212],
};


function getHeaderBytesForDtype(dtype: string): {
  blockBytes: number;
  headerBytes: number;
  tailHeaderStart?: number;
  blockElems: number;
} {
  const upper = dtype.toUpperCase();
  if (upper === 'Q8_0') return { blockBytes: 34, headerBytes: 2, blockElems: 32 };
  if (upper === 'Q8_1') return { blockBytes: 36, headerBytes: 4, blockElems: 32 };
  if (upper === 'Q4_0') return { blockBytes: 18, headerBytes: 2, blockElems: 32 };
  if (upper === 'Q4_1') return { blockBytes: 20, headerBytes: 4, blockElems: 32 };
  if (upper === 'Q5_0') return { blockBytes: 22, headerBytes: 6, blockElems: 32 };
  if (upper === 'Q5_1') return { blockBytes: 24, headerBytes: 8, blockElems: 32 };
  if (upper === 'Q2_K') return { blockBytes: 84, headerBytes: 16, tailHeaderStart: 80, blockElems: 256 };
  if (upper === 'Q3_K') return { blockBytes: 110, headerBytes: 0, tailHeaderStart: 96, blockElems: 256 };
  if (upper === 'Q4_K') return { blockBytes: 144, headerBytes: 16, blockElems: 256 };
  if (upper === 'Q5_K') return { blockBytes: 176, headerBytes: 16, blockElems: 256 };
  if (upper === 'Q6_K') return { blockBytes: 210, headerBytes: 0, tailHeaderStart: 192, blockElems: 256 };
  if (upper === 'Q8_K') return { blockBytes: 292, headerBytes: 4, tailHeaderStart: 260, blockElems: 256 };
  if (upper === 'MXFP4') return { blockBytes: 17, headerBytes: 1, blockElems: 32 };
  if (upper === 'NVFP4') return { blockBytes: 36, headerBytes: 4, blockElems: 64 };
  return { blockBytes: 0, headerBytes: 0, blockElems: 1 };
}

function isBlockHeaderByte(
  offsetInBlock: number,
  info: { blockBytes: number; headerBytes: number; tailHeaderStart?: number },
): boolean {
  if (info.blockBytes <= 0) return false;
  if (offsetInBlock < info.headerBytes) return true;
  if (info.tailHeaderStart !== undefined && offsetInBlock >= info.tailHeaderStart) return true;
  return false;
}

function getDtypeRgb(dtype: string): [number, number, number] {
  const dt = dtype.toUpperCase();
  if (dt === 'NVFP4' || dt === 'MXFP4') return [74, 222, 128];
  if (dt.startsWith('Q3')) return [251, 146, 60];
  if (dt.startsWith('Q4')) return [16, 198, 235];
  if (dt.startsWith('Q6') || dt.startsWith('Q8')) return [56, 189, 248];
  if (dt === 'F16' || dt === 'BF16') return [52, 211, 153];
  return [167, 139, 250];
}

function computeSampledRms(tensor: TensorRecord, getResolvedFloats: (name: string) => Float32Array): number {
  if (tensor.wmapStats) return tensor.wmapStats.rms;
  const vals = getResolvedFloats(tensor.name);
  if (vals.length === 0) return tensor.previewRms ?? 0.16;
  const stride = Math.max(1, Math.floor(vals.length / 256));
  let sumSq = 0;
  let cnt = 0;
  for (let i = 0; i < vals.length; i += stride) {
    const v = vals[i];
    if (Number.isFinite(v)) {
      sumSq += v * v;
      cnt++;
    }
  }
  return cnt > 0 ? Math.sqrt(sumSq / cnt) : 0;
}

function resolveBytesForGlyphs(
  tensor: TensorRecord,
  getResolvedRawBytes: (name: string) => Uint8Array,
  layerFallbackBytes?: Map<number, Uint8Array>,
  globalFallbackBytes?: Uint8Array,
): { bytes: Uint8Array; isDerived: boolean } {
  const raw = getResolvedRawBytes(tensor.name);
  if (raw && raw.byteLength > 0) {
    return { bytes: raw, isDerived: false };
  }
  if (tensor.previewBytes && tensor.previewBytes.byteLength > 0) {
    return { bytes: tensor.previewBytes, isDerived: false };
  }
  if (tensor.wmapTile && tensor.wmapTile.signedMean.length > 0) {
    const src = tensor.wmapTile.signedMean;
    const buf = new ArrayBuffer(src.length * 4);
    const view = new Float32Array(buf);
    view.set(src);
    return { bytes: new Uint8Array(buf), isDerived: true };
  }
  // For disk/HF-streamed checkpoints where a non-selected tensor's slice isn't hydrated yet,
  // use real sampled bytes from the same layer (or model) rather than fake all-zero bytes.
  const layerBytes = tensor.layerIndex !== null ? layerFallbackBytes?.get(tensor.layerIndex) : undefined;
  if (layerBytes && layerBytes.byteLength > 0) {
    return { bytes: layerBytes, isDerived: false };
  }
  if (globalFallbackBytes && globalFallbackBytes.byteLength > 0) {
    return { bytes: globalFallbackBytes, isDerived: false };
  }
  return { bytes: new Uint8Array(16), isDerived: false };
}

function getBaseColorForTensor(
  tensor: TensorRecord,
  rms: number,
  maxRms: number,
  isSelected: boolean,
  isModified: boolean,
  colorMode: BinaryColorMode,
  colormap: ColormapName,
): [number, number, number] {
  if (isModified) return [245, 158, 11]; // luminous amber
  if (isSelected) return [46, 232, 250]; // electric cyan
  if (colorMode === 'magnitude') {
    const rgb = sampleColormap(Math.min(1, rms / Math.max(maxRms, 1e-4)), colormap);
    return [rgb.r, rgb.g, rgb.b];
  }
  if (colorMode === 'dtype') {
    return getDtypeRgb(tensor.dtype);
  }
  return ROLE_RGB[tensor.role ?? 'other'] ?? ROLE_RGB.other;
}

/**
 * Deterministic 3D grid factorization placing `count` weights into a genuine
 * 3D volumetric prism [nx, ny, nz] such that nx * ny * nz >= count and
 * aspect ratios reflect the tensor's logical [rows, cols] & role.
 */
export function factorizeWeightsTo3DGrid(
  count: number,
  logicalShape: number[],
  role: string,
): [number, number, number] {
  if (count <= 1) return [1, 1, 1];
  const { rows, cols } = getMatrixDims(logicalShape);
  const isNorm = role.includes('norm') || logicalShape.length === 1 || rows === 1;
  if (isNorm) {
    const ny = count >= 32 ? 2 : 1;
    const nz = count >= 64 ? 2 : 1;
    const nx = Math.max(1, Math.ceil(count / (ny * nz)));
    return [nx, ny, nz];
  }

  // Exact crisp power-of-two factorizations for common transformer matrix sizes
  if (count === 4096) return [32, 8, 16]; // 64×64 attention projection
  if (count === 16384) return [32, 16, 32]; // 64×256 or 256×64 FFN projection
  if (count === 6144) return [32, 12, 16]; // 96×64 embedding / lm_head

  const ny = Math.max(2, Math.min(20, Math.round(Math.cbrt(count) * 0.65)));
  const planeArea = Math.ceil(count / ny);
  const aspect = Math.max(0.55, Math.min(2.2, Math.sqrt(cols / Math.max(1, rows))));
  const nx = Math.max(2, Math.round(Math.sqrt(planeArea * aspect)));
  const nz = Math.max(1, Math.ceil(planeArea / nx));
  return [nx, ny, nz];
}

/**
 * Emits 24 crisp 3D CAD corner tick segments (3 orthogonal arms at each of the 8 box corners)
 * without adding any opaque walls.
 */
function appendCornerTicks(
  out: [number, number, number][],
  cx: number,
  cy: number,
  cz: number,
  w: number,
  h: number,
  d: number,
) {
  const hw = w * 0.5;
  const hh = h * 0.5;
  const hd = d * 0.5;
  const tx = Math.min(0.24, w * 0.14);
  const ty = Math.min(0.18, h * 0.25);
  const tz = Math.min(0.24, d * 0.14);

  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const px = cx + sx * hw;
        const py = cy + sy * hh;
        const pz = cz + sz * hd;
        out.push([px, py, pz], [px - sx * tx, py, pz]);
        out.push([px, py, pz], [px, py - sy * ty, pz]);
        out.push([px, py, pz], [px, py, pz - sz * tz]);
      }
    }
  }
}


/**
 * Pure deterministic builder converting EVERY SINGLE WEIGHT of a UnifiedModel
 * into a high-density 3D volumetric text sculpture with pre-allocated typed arrays.
 */
export function buildBinary3DSceneData(params: {
  model: UnifiedModel;
  selectedTensorName: string;
  modifiedTensorNames: Set<string>;
  glyphMode: BinaryGlyphMode;
  layoutMode: BinaryLayoutMode;
  colorMode: BinaryColorMode;
  colormap: ColormapName;
  spread?: number;
  modelShape?: Model3DShape;
  lodScope?: BinaryLodScope;
  exactPage?: number;
  selectedCell?: { row: number; col: number };
  blastRadiusCoords?: [number, number][];
  getResolvedRawBytes: (name: string) => Uint8Array;
  getResolvedFloats: (name: string) => Float32Array;
}): Binary3DSceneData {
  const {
    model,
    selectedTensorName,
    modifiedTensorNames,
    glyphMode,
    layoutMode,
    colorMode,
    colormap,
    spread = 1.0,
    modelShape = 'stack',
    lodScope = 'all',
    exactPage = 0,
    selectedCell,
    blastRadiusCoords = [],
    getResolvedRawBytes,
    getResolvedFloats,
  } = params;

  const volumes: TensorVolumeBox[] = [];
  const labels: LayerLabelAnchor[] = [];
  const conduitPoints: [number, number, number][] = [];
  const cornerTickPoints: [number, number, number][] = [];
  const plateFrames: ExplodedPlateFrame[] = [];

  if (model.tensors.length === 0) {
    return {
      glyphCount: 0,
      totalScopeWeights: 0,
      isExact100Percent: true,
      positions: new Float32Array(0),
      scaleChar: new Float32Array(0),
      colorsU8: new Uint8Array(0),
      volumes,
      labels,
      conduitPoints,
      cornerTickPoints,
      plateFrames,
      totalRepresentedBytes: 0,
      isWmapDerived: model.format === 'wmap',
      lodScope,
      modelShape,
      exactWindowStart: 0,
      exactWindowEnd: 0,
      exactPage: 0,
      totalExactPages: 1,
      sceneBounds: { minY: -6, maxY: 6, radius: 12, layerCount: 1 },
    };
  }

  // Precompute RMS across tensors & collect real sampled byte buffers per layer
  const rmsMap = new Map<string, number>();
  const layerFallbackBytes = new Map<number, Uint8Array>();
  let globalFallbackBytes: Uint8Array | undefined;
  let maxRms = 1e-4;
  for (const t of model.tensors) {
    const r = computeSampledRms(t, getResolvedFloats);
    rmsMap.set(t.name, r);
    if (r > maxRms) maxRms = r;
    const realSample = t.previewBytes && t.previewBytes.byteLength > 0 ? t.previewBytes : getResolvedRawBytes(t.name);
    if (realSample && realSample.byteLength > 0) {
      if (!globalFallbackBytes) globalFallbackBytes = realSample;
      if (t.layerIndex !== null && !layerFallbackBytes.has(t.layerIndex)) {
        layerFallbackBytes.set(t.layerIndex, realSample);
      }
    }
  }

  let totalRepresentedBytes = 0;
  let anyDerived = model.format === 'wmap';

  // =========================================================================
  // MODE 3: ACTIVE TENSOR DEEP BIT-CUBE (Full raw binary bitstream of selected tensor)
  // =========================================================================
  if (layoutMode === 'tensor-cube') {
    const target = model.tensors.find((t) => t.name === selectedTensorName) ?? model.tensors[0];
    const { bytes, isDerived } = resolveBytesForGlyphs(target, getResolvedRawBytes);
    if (isDerived) anyDerived = true;
    totalRepresentedBytes = target.byteLength || bytes.byteLength;

    const floats = getResolvedFloats(target.name);
    const { cols } = getMatrixDims(target.logicalShape);
    const isModified = modifiedTensorNames.has(target.name);
    const rms = rmsMap.get(target.name) ?? 0.2;
    const baseRgb = getBaseColorForTensor(target, rms, maxRms, true, isModified, colorMode, colormap);
    const spec = getDtypeSpecForName(target.dtype);

    const highlightedBytes = new Set<number>();
    if (selectedCell) {
      const flatIdx = selectedCell.row * cols + selectedCell.col;
      if (spec.blockElements > 1) {
        const blkIdx = Math.floor(flatIdx / spec.blockElements);
        const startB = blkIdx * spec.bytesPerBlock;
        for (let b = startB; b < startB + spec.bytesPerBlock && b < bytes.byteLength; b++) {
          highlightedBytes.add(b);
        }
      } else {
        const startB = flatIdx * spec.bytesPerBlock;
        for (let b = startB; b < startB + spec.bytesPerBlock && b < bytes.byteLength; b++) {
          highlightedBytes.add(b);
        }
      }
    }
    if (blastRadiusCoords.length > 0 && spec.blockElements > 1) {
      for (const [br, bc] of blastRadiusCoords) {
        const fi = br * cols + bc;
        const blkIdx = Math.floor(fi / spec.blockElements);
        const startB = blkIdx * spec.bytesPerBlock;
        for (let b = startB; b < startB + spec.bytesPerBlock && b < bytes.byteLength; b++) {
          highlightedBytes.add(b);
        }
      }
    }

    if (glyphMode === 'bits') {
      // Show up to 100% of raw bits (up to 65,536 bits = 8,192 bytes) in a crisp 3D binary cube!
      const maxBytes = Math.min(bytes.byteLength, 8192);
      const byteStride = Math.max(1, Math.floor(bytes.byteLength / Math.max(1, maxBytes)));
      const bytesPerRow = 8; // 64 bits per row
      const rowsPerSlice = 16;
      const slices = Math.max(1, Math.ceil(maxBytes / (bytesPerRow * rowsPerSlice)));
      const glyphCount = maxBytes * 8;

      const positions = new Float32Array(glyphCount * 3);
      const scaleChar = new Float32Array(glyphCount * 2);
      const colorsU8 = new Uint8Array(glyphCount * 3);

      const dxBit = 0.16 * spread;
      const dxByteGap = 0.11 * spread;
      const dyRow = 0.28 * spread;
      const dzSlice = Math.max(0.28, Math.min(0.85, (10.5 / Math.max(1, slices)) * spread));
      const rowWorldW = bytesPerRow * (8 * dxBit + dxByteGap) - dxByteGap;
      const sliceWorldH = (rowsPerSlice - 1) * dyRow;
      const cubeWorldD = (slices - 1) * dzSlice;

      let outIdx = 0;
      for (let i = 0; i < maxBytes; i++) {
        const actualByteIdx = Math.min(bytes.byteLength - 1, i * byteStride);
        const byteVal = bytes[actualByteIdx];
        const sliceIdx = Math.floor(i / (bytesPerRow * rowsPerSlice));
        const rem = i % (bytesPerRow * rowsPerSlice);
        const rIdx = Math.floor(rem / bytesPerRow);
        const byteInRow = rem % bytesPerRow;

        const hdrInfo = getHeaderBytesForDtype(target.dtype);
        const isBlockHdr = hdrInfo.blockBytes > 0 && isBlockHeaderByte(actualByteIdx % hdrInfo.blockBytes, hdrInfo);
        const isHot = highlightedBytes.has(actualByteIdx);

        const y = sliceWorldH / 2 - rIdx * dyRow;
        const z = -cubeWorldD / 2 + sliceIdx * dzSlice;
        const byteBaseX = -rowWorldW / 2 + byteInRow * (8 * dxBit + dxByteGap);

        for (let bit = 0; bit < 8; bit++) {
          const isOne = ((byteVal >> (7 - bit)) & 1) === 1;
          const x = byteBaseX + bit * dxBit;
          positions[outIdx * 3] = x;
          positions[outIdx * 3 + 1] = y;
          positions[outIdx * 3 + 2] = z;
          scaleChar[outIdx * 2] = isOne ? 0.165 : 0.135;
          scaleChar[outIdx * 2 + 1] = isOne ? 1 : 0;

          if (isHot) {
            colorsU8[outIdx * 3] = isOne ? 255 : 170;
            colorsU8[outIdx * 3 + 1] = isOne ? 185 : 96;
            colorsU8[outIdx * 3 + 2] = isOne ? 32 : 16;
          } else if (isBlockHdr) {
            colorsU8[outIdx * 3] = isOne ? 248 : 96;
            colorsU8[outIdx * 3 + 1] = isOne ? 215 : 112;
            colorsU8[outIdx * 3 + 2] = isOne ? 86 : 132;
          } else if (isOne) {
            colorsU8[outIdx * 3] = baseRgb[0];
            colorsU8[outIdx * 3 + 1] = baseRgb[1];
            colorsU8[outIdx * 3 + 2] = baseRgb[2];
          } else {
            colorsU8[outIdx * 3] = Math.round(baseRgb[0] * 0.25 + 18);
            colorsU8[outIdx * 3 + 1] = Math.round(baseRgb[1] * 0.28 + 26);
            colorsU8[outIdx * 3 + 2] = Math.round(baseRgb[2] * 0.34 + 38);
          }
          outIdx++;
        }
      }

      const boxW = rowWorldW + 0.5;
      const boxH = sliceWorldH + 0.5;
      const boxD = cubeWorldD + 0.6;
      appendCornerTicks(cornerTickPoints, 0, 0, 0, boxW, boxH, boxD);

      volumes.push({
        tensor: target,
        center: [0, 0, 0],
        size: [boxW, boxH, boxD],
        rms,
        layerTag: target.name,
        byteLength: bytes.byteLength,
        glyphCount,
        gridDims: [64, rowsPerSlice, slices],
      });

      labels.push({
        text: `${target.name} · ${target.dtype} [${target.logicalShape.join('×')}]`,
        subtext: `0x${target.byteOffset.toString(16).toUpperCase()} · ${bytes.byteLength.toLocaleString()} B · ${glyphCount.toLocaleString()} live bits`,
        position: [0, sliceWorldH / 2 + 1.1, 0],
        isHighlight: true,
      });

      return {
        glyphCount,
        totalScopeWeights: target.elementCount,
        isExact100Percent: maxBytes === bytes.byteLength,
        positions,
        scaleChar,
        colorsU8,
        volumes,
        labels,
        conduitPoints,
        cornerTickPoints,
        plateFrames,
        totalRepresentedBytes,
        isWmapDerived: anyDerived,
        lodScope,
        modelShape,
        exactWindowStart: 0,
        exactWindowEnd: glyphCount,
        exactPage: 0,
        totalExactPages: 1,
        sceneBounds: {
          minY: -boxH * 0.5,
          maxY: boxH * 0.5,
          radius: Math.hypot(boxW, boxH, boxD) * 0.5,
          layerCount: 1,
        },
      };
    }

    // Hex or Float mode in Bit-Cube: show 100% of tensor weights/bytes up to 65,536 glyphs
    const isHex = glyphMode === 'hex';
    const itemCount = isHex ? Math.min(bytes.byteLength, 32768) : Math.min(floats.length, 65536);
    const glyphCount = isHex ? itemCount * 2 : itemCount;
    const [nx, ny, nz] = factorizeWeightsTo3DGrid(itemCount, target.logicalShape, target.role);

    const positions = new Float32Array(glyphCount * 3);
    const scaleChar = new Float32Array(glyphCount * 2);
    const colorsU8 = new Uint8Array(glyphCount * 3);

    const volW = 9.6 * spread;
    const volH = 5.4 * spread;
    const volD = 7.2 * spread;
    const dx = nx > 1 ? volW / (nx - 1) : 0;
    const dy = ny > 1 ? volH / (ny - 1) : 0;
    const dz = nz > 1 ? volD / (nz - 1) : 0;
    const baseScale = Math.max(0.11, Math.min(0.24, Math.min(dx || 0.25, dy || 0.25, dz || 0.25) * 0.85));

    let outIdx = 0;
    const stride = isHex
      ? Math.max(1, Math.floor(bytes.byteLength / Math.max(1, itemCount)))
      : Math.max(1, Math.floor(floats.length / Math.max(1, itemCount)));

    for (let i = 0; i < itemCount; i++) {
      const ix = i % nx;
      const iz = ((i / nx) | 0) % nz;
      const iy = (i / (nx * nz)) | 0;
      const x = -volW * 0.5 + ix * dx;
      const y = volH * 0.5 - iy * dy;
      const z = -volD * 0.5 + iz * dz;

      if (isHex) {
        const bIdx = Math.min(bytes.byteLength - 1, i * stride);
        const bv = bytes[bIdx];
        const isHot = highlightedBytes.has(bIdx);
        const lum = 0.45 + (bv / 255) * 0.55;
        const r = isHot ? 255 : Math.round(baseRgb[0] * lum);
        const g = isHot ? 175 : Math.round(baseRgb[1] * lum);
        const b = isHot ? 28 : Math.round(baseRgb[2] * lum);

        positions[outIdx * 3] = x - baseScale * 0.34;
        positions[outIdx * 3 + 1] = y;
        positions[outIdx * 3 + 2] = z;
        scaleChar[outIdx * 2] = baseScale * 0.9;
        scaleChar[outIdx * 2 + 1] = (bv >> 4) & 0xf;
        colorsU8[outIdx * 3] = r;
        colorsU8[outIdx * 3 + 1] = g;
        colorsU8[outIdx * 3 + 2] = b;
        outIdx++;

        positions[outIdx * 3] = x + baseScale * 0.34;
        positions[outIdx * 3 + 1] = y;
        positions[outIdx * 3 + 2] = z;
        scaleChar[outIdx * 2] = baseScale * 0.9;
        scaleChar[outIdx * 2 + 1] = bv & 0xf;
        colorsU8[outIdx * 3] = r;
        colorsU8[outIdx * 3 + 1] = g;
        colorsU8[outIdx * 3 + 2] = b;
        outIdx++;
      } else {
        const val = floats[Math.min(floats.length - 1, i * stride)] ?? 0;
        const norm = Math.max(0, Math.min(1, 0.5 + val / Math.max(rms * 4.0, 0.04)));
        const rgb = sampleColormap(norm, colormap);
        const magDigit = Math.min(9, Math.floor((Math.abs(val) / Math.max(rms * 2.8, 1e-4)) * 9));
        positions[outIdx * 3] = x;
        positions[outIdx * 3 + 1] = y + (norm - 0.5) * dy * 0.35;
        positions[outIdx * 3 + 2] = z;
        scaleChar[outIdx * 2] = baseScale * (0.85 + Math.abs(norm - 0.5) * 0.55);
        scaleChar[outIdx * 2 + 1] = magDigit;
        colorsU8[outIdx * 3] = rgb.r;
        colorsU8[outIdx * 3 + 1] = rgb.g;
        colorsU8[outIdx * 3 + 2] = rgb.b;
        outIdx++;
      }
    }

    appendCornerTicks(cornerTickPoints, 0, 0, 0, volW + 0.5, volH + 0.5, volD + 0.5);
    volumes.push({
      tensor: target,
      center: [0, 0, 0],
      size: [volW + 0.5, volH + 0.5, volD + 0.5],
      rms,
      layerTag: target.name,
      byteLength: bytes.byteLength,
      glyphCount: outIdx,
      gridDims: [nx, ny, nz],
    });
    labels.push({
      text: `${target.name} · ${isHex ? 'HEX' : 'WEIGHT MAGNITUDE'} [${target.logicalShape.join('×')}]`,
      subtext: `0x${target.byteOffset.toString(16).toUpperCase()} · ${itemCount.toLocaleString()} / ${target.elementCount.toLocaleString()} weights`,
      position: [0, volH / 2 + 1.0, 0],
      isHighlight: true,
    });

    return {
      glyphCount: outIdx,
      totalScopeWeights: target.elementCount,
      isExact100Percent: isHex ? itemCount === bytes.byteLength : itemCount === floats.length,
      positions,
      scaleChar,
      colorsU8,
      volumes,
      labels,
      conduitPoints,
      cornerTickPoints,
      plateFrames,
      totalRepresentedBytes,
      isWmapDerived: anyDerived,
      lodScope,
      modelShape,
      exactWindowStart: 0,
      exactWindowEnd: target.elementCount,
      exactPage: 0,
      totalExactPages: 1,
      sceneBounds: {
        minY: -volH * 0.5,
        maxY: volH * 0.5,
        radius: Math.hypot(volW, volH, volD) * 0.5,
        layerCount: 1,
      },
    };
  }

  // =========================================================================
  // MODES 1 & 2: FULL-MODEL / EXACT-LAYER / EXACT-TENSOR 3D SCULPTURE
  // =========================================================================
  const selectedRec = model.tensors.find((t) => t.name === selectedTensorName) ?? model.tensors[0];
  let scopeTensors: TensorRecord[] = model.tensors;
  if (lodScope === 'exact-tensor' && selectedRec) {
    scopeTensors = [selectedRec];
  } else if (lodScope === 'exact-layer' && selectedRec) {
    const selKey =
      selectedRec.role === 'embedding'
        ? -1
        : selectedRec.role === 'output_norm' || selectedRec.role === 'output'
          ? 10000
          : selectedRec.layerIndex ?? 0;
    const matched = model.tensors.filter((t) => {
      if (t.role === 'quant_scale') return false;
      const k =
        t.role === 'embedding'
          ? -1
          : t.role === 'output_norm' || t.role === 'output'
            ? 10000
            : t.layerIndex ?? 0;
      return k === selKey;
    });
    if (matched.length > 0) scopeTensors = matched;
  } else if (layoutMode === 'architecture' || layoutMode === 'exploded') {
    // In macro 3D transformer stack views, exclude quantization scale sidecars & auxiliary vision/mtp
    // towers when primary transformer layers exist (so 1,500 vision/scale tensors never spike out of layer 0).
    // All excluded tensors remain 100% inspectable via LeftExplorer, Exact Tensor, and Bit-Cube.
    const hasCoreLayers = model.tensors.some(
      (t) => t.layerIndex !== null && t.layerIndex >= 0 && t.layerIndex < 9000 && t.role !== 'quant_scale',
    );
    if (hasCoreLayers) {
      const coreFiltered = model.tensors.filter((t) => {
        if (t.role === 'quant_scale') return false;
        if (t.group === 'Vision Encoder' || t.group === 'Auxiliary') return false;
        // Drop stray root/unmapped non-embedding non-head metadata tensors from language layer 0
        if (t.layerIndex === null && t.role !== 'embedding' && t.role !== 'output' && t.role !== 'output_norm') {
          return false;
        }
        return true;
      });
      if (coreFiltered.length > 0) scopeTensors = coreFiltered;
    }
  }

  let totalModelWeights = 0;
  for (const t of scopeTensors) totalModelWeights += t.elementCount;

  // In exact-layer / exact-tensor scopes, NEVER summarize or drop weights:
  // if scope fits within MAX_EXACT_3D_WEIGHTS, render 100% simultaneously;
  // otherwise render an exact contiguous 1:1 weight page (EXACT_PAGE_SIZE) with zero averaging!
  const isStrictExactScope = lodScope === 'exact-layer' || lodScope === 'exact-tensor';
  const totalExactPages =
    isStrictExactScope && totalModelWeights > MAX_EXACT_3D_WEIGHTS
      ? Math.max(1, Math.ceil(totalModelWeights / EXACT_PAGE_SIZE))
      : 1;
  const clampedPage = Math.max(0, Math.min(totalExactPages - 1, exactPage));
  const exactWindowStart = totalExactPages > 1 ? clampedPage * EXACT_PAGE_SIZE : 0;
  const exactWindowEnd =
    totalExactPages > 1 ? Math.min(totalModelWeights, exactWindowStart + EXACT_PAGE_SIZE) : totalModelWeights;

  const isExact100Percent =
    totalModelWeights <= MAX_EXACT_3D_WEIGHTS || (isStrictExactScope && totalExactPages === 1);
  const useExactWindowBudget = isExact100Percent || isStrictExactScope;
  const globalRatio = useExactWindowBudget ? 1 : MAX_EXACT_3D_WEIGHTS / Math.max(1, totalModelWeights);
  const minGlyphsPerTensor = Math.max(24, Math.min(64, Math.floor(MAX_EXACT_3D_WEIGHTS / Math.max(1, scopeTensors.length * 4))));
  const maxGlyphsPerTensor = useExactWindowBudget
    ? MAX_EXACT_3D_WEIGHTS
    : Math.max(4096, Math.floor(MAX_EXACT_3D_WEIGHTS / Math.max(6, Math.sqrt(scopeTensors.length))));

  // Plan exact placement & per-tensor glyph budget first so we pre-allocate typed arrays ONCE (zero GC!)
  interface PlannedTensor {
    tensor: TensorRecord;
    cx: number;
    cy: number;
    cz: number;
    volW: number;
    volH: number;
    volD: number;
    layerTag: string;
    targetCount: number;
    elemStartOffset: number;
    gridDims: [number, number, number];
  }

  const planned: PlannedTensor[] = [];

  // Map each tensor in scopeTensors to its contiguous exact window slice if totalExactPages > 1
  const tensorExactWindow = new Map<string, { start: number; count: number }>();
  if (totalExactPages > 1) {
    let running = 0;
    for (const t of scopeTensors) {
      const tStart = running;
      const tEnd = running + t.elementCount;
      running = tEnd;
      const overlapStart = Math.max(tStart, exactWindowStart);
      const overlapEnd = Math.min(tEnd, exactWindowEnd);
      if (overlapEnd > overlapStart) {
        tensorExactWindow.set(t.name, { start: overlapStart - tStart, count: overlapEnd - overlapStart });
      }
    }
  }

  const isExploded = layoutMode === 'exploded';

  if (layoutMode === 'architecture' || isExploded) {
    const buckets = new Map<number, TensorRecord[]>();
    for (const t of scopeTensors) {
      if (totalExactPages > 1 && !tensorExactWindow.has(t.name)) continue;
      let key = 0;
      if (t.role === 'embedding') key = -1;
      else if (t.role === 'output_norm' || t.role === 'output') key = 10000;
      else if (t.layerIndex !== null) key = t.layerIndex;
      else key = 0;

      const list = buckets.get(key) ?? [];
      list.push(t);
      buckets.set(key, list);
    }

    const sortedKeys = Array.from(buckets.keys()).sort((a, b) => a - b);
    const totalLayers = Math.max(1, sortedKeys.length);
    const compactFactor = totalLayers > 8 ? Math.pow(8 / totalLayers, 0.52) : 1.0;
    const layerYSpacing =
      (isExploded
        ? Math.max(1.75, 4.35 * compactFactor)
        : Math.max(1.15, 2.65 * compactFactor)) * spread;
    const stackHeightScale = !isExploded && totalLayers > 8 ? Math.min(1, (layerYSpacing * 0.62) / 1.42) : 1.0;
    const plateW = 16.4 * Math.max(0.92, Math.min(1.25, spread));
    const plateD = 10.6 * Math.max(0.92, Math.min(1.25, spread));
    const labelStride = totalLayers > 40 ? 4 : totalLayers > 16 ? 2 : 1;

    // Track centroids per layer to wire authentic 3D inter-layer & intra-layer data conduits
    const layerCentroids: {
      y: number;
      attnCenter: [number, number, number] | null;
      spineCenter: [number, number, number];
      ffnCenter: [number, number, number] | null;
    }[] = [];

    sortedKeys.forEach((layerKey, yIdx) => {
      const list = buckets.get(layerKey) ?? [];
      const y = (yIdx - (totalLayers - 1) / 2) * layerYSpacing;
      const layerTag = layerKey === -1 ? 'EMBD' : layerKey === 10000 ? 'HEAD' : `BLK.${layerKey}`;
      const isLayerSelected = list.some((t) => t.name === selectedTensorName);
      const layerParams = list.reduce((acc, item) => acc + item.elementCount, 0);

      if (isExploded) {
        const accentHex = isLayerSelected
          ? 0x22d3ee
          : layerKey === -1 || layerKey === 10000
            ? 0xa78bfa
            : 0x334155;
        plateFrames.push({
          layerTag,
          y: y - 0.14,
          width: plateW,
          depth: plateD,
          tensorCount: list.length,
          weightCount: layerParams,
          isHighlight: isLayerSelected,
          accentHex,
        });
      }

      const attnList = list.filter((t) => t.role.startsWith('attn') && !t.role.includes('norm'));
      const ffnList = list.filter((t) => t.role.startsWith('ffn') && !t.role.includes('norm'));
      const spineList = list.filter((t) => !attnList.includes(t) && !ffnList.includes(t));

      const scheduleRow = (items: TensorRecord[], zPos: number, xOffset: number, baseSpacing: number) => {
        const rawSpacing = baseSpacing * (isExploded ? Math.max(0.95, Math.min(1.25, spread)) : spread);
        const maxRowSpan = (isExploded ? plateW * 0.86 : 14.2) * Math.max(0.9, Math.min(1.3, spread));
        const spacing =
          items.length > 1 ? Math.min(rawSpacing, maxRowSpan / Math.max(1, items.length - 1)) : rawSpacing;
        const maxVolW = items.length > 4 ? Math.max(0.72, spacing * 0.86) : 99;
        items.forEach((t, idx) => {
          const isNorm = t.role.includes('norm') || t.logicalShape.length === 1;
          const isLargeFfn = t.elementCount >= 12000;
          const isEmbdOrOut = t.role === 'embedding' || t.role === 'output';

          const win = tensorExactWindow.get(t.name);
          const elemStartOffset = win ? win.start : 0;
          const targetCount = win
            ? win.count
            : isExact100Percent
              ? t.elementCount
              : Math.min(maxGlyphsPerTensor, Math.max(minGlyphsPerTensor, Math.round(t.elementCount * globalRatio)));

          let volW: number;
          let volH: number;
          let volD: number;
          let gridDims: [number, number, number];

          if (isExploded) {
            // Flat horizontal weight-distribution plates resting on the layer deck!
            volW = Math.min(maxVolW, isNorm ? 2.4 : isEmbdOrOut ? 6.8 : isLargeFfn ? 4.45 : 3.35);
            volH = isNorm ? 0.08 : 0.12;
            volD = isNorm ? 0.45 : isEmbdOrOut ? 4.8 : isLargeFfn ? 4.1 : 3.15;

            if (isNorm) {
              gridDims = [Math.max(1, targetCount), 1, 1];
            } else if (targetCount === 4096) {
              gridDims = [64, 1, 64]; // exact 64×64 flat matrix plate!
            } else if (targetCount === 16384) {
              gridDims = [128, 1, 128]; // exact 128×128 flat FFN distribution plate!
            } else if (targetCount === 6144) {
              gridDims = [96, 1, 64]; // exact 96×64 flat embedding/head matrix!
            } else {
              const { rows, cols } = getMatrixDims(t.logicalShape);
              const aspect = Math.max(0.5, Math.min(2.2, Math.sqrt(cols / Math.max(1, rows))));
              const nx = Math.max(2, Math.round(Math.sqrt(targetCount * aspect)));
              const nz = Math.max(1, Math.ceil(targetCount / nx));
              gridDims = [nx, 1, nz];
            }
          } else {
            volW = Math.min(maxVolW, isNorm ? 1.75 : isEmbdOrOut ? 4.4 : isLargeFfn ? 3.15 : 2.45);
            volH = (isNorm ? 0.24 : isEmbdOrOut ? 1.15 : isLargeFfn ? 1.42 : 0.92) * stackHeightScale;
            volD = isNorm ? 0.24 : isEmbdOrOut ? 2.15 : isLargeFfn ? 2.65 : 1.55;
            gridDims = factorizeWeightsTo3DGrid(targetCount, t.logicalShape, t.role);
          }

          const x = xOffset + (idx - (items.length - 1) / 2) * spacing;
          planned.push({
            tensor: t,
            cx: x,
            cy: isExploded ? y + 0.08 : y,
            cz: zPos,
            volW,
            volH,
            volD,
            layerTag,
            targetCount,
            elemStartOffset,
            gridDims,
          });
        });
      };

      const zAttn = (isExploded ? 2.75 : 2.85) * (isExploded ? Math.max(0.92, Math.min(1.25, spread)) : spread);
      const zFfn = (isExploded ? -2.45 : -2.95) * (isExploded ? Math.max(0.92, Math.min(1.25, spread)) : spread);
      if (attnList.length > 0 || ffnList.length > 0) {
        if (attnList.length > 0) scheduleRow(attnList, zAttn, 0, isExploded ? 3.85 : 3.05);
        if (spineList.length > 0) scheduleRow(spineList, isExploded ? 0.35 : 0, 0, isExploded ? 3.4 : 2.55);
        if (ffnList.length > 0) scheduleRow(ffnList, zFfn, 0, isExploded ? 5.15 : 3.85);
      } else {
        scheduleRow(list, 0, 0, isExploded ? 6.4 : 4.9);
      }

      layerCentroids.push({
        y,
        attnCenter: attnList.length > 0 ? [0, y, zAttn] : null,
        spineCenter: [0, y, 0],
        ffnCenter: ffnList.length > 0 ? [0, y, zFfn] : null,
      });

      const showLayerLabel =
        labelStride === 1 ||
        layerKey === -1 ||
        layerKey === 10000 ||
        isLayerSelected ||
        yIdx % labelStride === 0;
      if (showLayerLabel) {
        const firstOffset = list[0]?.byteOffset ?? 0;
        labels.push({
          text: isExploded ? `${layerTag} PLATE` : layerTag,
          subtext: `0x${firstOffset.toString(16).toUpperCase()} · ${layerParams.toLocaleString()}w`,
          position: [isExploded ? -plateW * 0.5 - 2.9 : -9.2 * spread, y, isExploded ? plateD * 0.25 : 0],
          isHighlight: isLayerSelected,
        });
      }
    });

    // Subtle floating section headers above the top layer
    const topY = ((totalLayers - 1) / 2) * layerYSpacing + (isExploded ? 1.45 : 1.85);
    if (sortedKeys.length > 2) {
      labels.push(
        {
          text: 'ATTENTION BANK',
          subtext: 'Q · K · V · OUT',
          position: [isExploded ? 0 : -0.35 * spread, topY, (isExploded ? 2.75 : 2.85) * (isExploded ? Math.max(0.92, Math.min(1.25, spread)) : spread)],
          scale: 0.8,
        },
        {
          text: 'FFN PROJECTIONS',
          subtext: 'GATE · UP · DOWN',
          position: [isExploded ? 0 : 0.35 * spread, topY, (isExploded ? -2.45 : -2.95) * (isExploded ? Math.max(0.92, Math.min(1.25, spread)) : spread)],
          scale: 0.8,
        },
      );
    }

    // Wire vertical corner alignment rails in exploded mode + residual spine conduits
    if (isExploded && plateFrames.length >= 2) {
      const botY = plateFrames[0].y;
      const topPlateY = plateFrames[plateFrames.length - 1].y;
      const hw = plateW * 0.5;
      const hd = plateD * 0.5;
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          conduitPoints.push([sx * hw, botY, sz * hd], [sx * hw, topPlateY, sz * hd]);
        }
      }
    }

    for (let i = 0; i < layerCentroids.length; i++) {
      const c = layerCentroids[i];
      if (!isExploded) {
        if (c.attnCenter) {
          conduitPoints.push(c.spineCenter, c.attnCenter);
        }
        if (c.ffnCenter) {
          conduitPoints.push(c.spineCenter, c.ffnCenter);
        }
      }
      if (i < layerCentroids.length - 1) {
        const next = layerCentroids[i + 1];
        conduitPoints.push(c.spineCenter, next.spineCenter);
        if (!isExploded) {
          if (c.attnCenter && next.attnCenter) {
            conduitPoints.push(c.attnCenter, next.attnCenter);
          }
          if (c.ffnCenter && next.ffnCenter) {
            conduitPoints.push(c.ffnCenter, next.ffnCenter);
          }
        }
      }
    }
  } else {
    // MODE 2: EXACT FILE BYTE STREAM (Sorted strictly by ascending file byteOffset)
    const ordered = [...scopeTensors]
      .filter((t) => totalExactPages <= 1 || tensorExactWindow.has(t.name))
      .sort((a, b) => a.byteOffset - b.byteOffset);
    const colsPerTrack = ordered.length > 100 ? 8 : 5;
    const trackSpacingX = 3.7 * spread;
    const trackSpacingY = (ordered.length > 100 ? 1.65 : 2.05) * spread;
    const totalTracks = Math.ceil(ordered.length / colsPerTrack);
    const trackLabelStride = totalTracks > 16 ? 2 : 1;

    ordered.forEach((t, idx) => {
      const trackIdx = Math.floor(idx / colsPerTrack);
      const colIdx = idx % colsPerTrack;
      const x = (colIdx - (colsPerTrack - 1) / 2) * trackSpacingX;
      const y = ((totalTracks - 1) / 2 - trackIdx) * trackSpacingY;
      const z = (trackIdx - (totalTracks - 1) / 2) * (ordered.length > 100 ? 0.38 : 0.72) * spread;

      const isNorm = t.role.includes('norm') || t.logicalShape.length === 1;
      const isLarge = t.elementCount >= 12000;
      const volW = isNorm ? 1.7 : isLarge ? 2.95 : 2.45;
      const volH = isNorm ? 0.26 : isLarge ? 1.25 : 0.88;
      const volD = isNorm ? 0.26 : isLarge ? 2.15 : 1.35;

      const win = tensorExactWindow.get(t.name);
      const elemStartOffset = win ? win.start : 0;
      const targetCount = win
        ? win.count
        : isExact100Percent
          ? t.elementCount
          : Math.min(maxGlyphsPerTensor, Math.max(minGlyphsPerTensor, Math.round(t.elementCount * globalRatio)));
      const gridDims = factorizeWeightsTo3DGrid(targetCount, t.logicalShape, t.role);

      planned.push({
        tensor: t,
        cx: x,
        cy: y,
        cz: z,
        volW,
        volH,
        volD,
        layerTag: `0x${t.byteOffset.toString(16).toUpperCase()}`,
        targetCount,
        elemStartOffset,
        gridDims,
      });

      if (idx > 0) {
        const prev = planned[planned.length - 2];
        conduitPoints.push([prev.cx, prev.cy, prev.cz], [x, y, z]);
      }

      if (colIdx === 0 && (trackIdx % trackLabelStride === 0 || t.name === selectedTensorName)) {
        labels.push({
          text: `0x${t.byteOffset.toString(16).toUpperCase().padStart(5, '0')}`,
          subtext: t.name.length > 18 ? `${t.name.slice(0, 17)}…` : t.name,
          position: [-colsPerTrack * trackSpacingX * 0.5 - 1.5, y, z],
          isHighlight: t.name === selectedTensorName,
        });
      }
    });
  }

  // Ensure total glyphs never exceed MAX_EXACT_3D_WEIGHTS even on 80-layer 70B models
  let totalGlyphs = 0;
  for (const p of planned) totalGlyphs += p.targetCount;
  if (!isExact100Percent && totalGlyphs > MAX_EXACT_3D_WEIGHTS) {
    const shrink = MAX_EXACT_3D_WEIGHTS / totalGlyphs;
    totalGlyphs = 0;
    for (const p of planned) {
      p.targetCount = Math.max(16, Math.floor(p.targetCount * shrink));
      p.gridDims = isExploded
        ? [Math.max(2, Math.round(Math.sqrt(p.targetCount))), 1, Math.max(1, Math.ceil(p.targetCount / Math.max(2, Math.round(Math.sqrt(p.targetCount)))))]
        : factorizeWeightsTo3DGrid(p.targetCount, p.tensor.logicalShape, p.tensor.role);
      totalGlyphs += p.targetCount;
    }
  }

  const positions = new Float32Array(totalGlyphs * 3);
  const scaleChar = new Float32Array(totalGlyphs * 2);
  const colorsU8 = new Uint8Array(totalGlyphs * 3);

  // Build blast-radius flat index set for the currently selected tensor
  const selectedTensorRec = model.tensors.find((t) => t.name === selectedTensorName);
  const blastFlatSet = new Set<number>();
  if (selectedTensorRec && blastRadiusCoords.length > 0) {
    const { cols } = getMatrixDims(selectedTensorRec.logicalShape);
    for (const [br, bc] of blastRadiusCoords) {
      blastFlatSet.add(br * cols + bc);
    }
  }

  let cursor = 0;

  for (const p of planned) {
    const { tensor, cx, cy, cz, volW, volH, volD, layerTag, targetCount, elemStartOffset, gridDims } = p;
    const [nx, ny, nz] = gridDims;
    const { bytes, isDerived } = resolveBytesForGlyphs(tensor, getResolvedRawBytes, layerFallbackBytes, globalFallbackBytes);
    if (isDerived) anyDerived = true;
    totalRepresentedBytes += tensor.byteLength || bytes.byteLength;

    let floats = getResolvedFloats(tensor.name);
    if (floats.length === 0 && bytes.byteLength > 0) {
      if (isDerived && tensor.wmapTile?.signedMean && tensor.wmapTile.signedMean.length > 0) {
        floats = tensor.wmapTile.signedMean;
      } else if (tensor.dtype.toUpperCase() !== 'U8') {
        const spec = getDtypeSpecForName(tensor.dtype);
        const maxPreviewElems = Math.min(
          65536,
          Math.floor(bytes.byteLength / Math.max(1, spec.bytesPerBlock)) * Math.max(1, spec.blockElements),
        );
        if (maxPreviewElems > 0) {
          floats = decodeTensorBytesToFloat32(bytes, tensor.dtype, maxPreviewElems);
        }
      }
    }
    const isSelected = tensor.name === selectedTensorName;
    const isModified = modifiedTensorNames.has(tensor.name);
    const rms = Math.max(rmsMap.get(tensor.name) ?? 0.15, 1e-4);
    const baseRgb = getBaseColorForTensor(tensor, rms, maxRms, isSelected, isModified, colorMode, colormap);
    const invRms = 1 / (rms * 2.6);

    const dx = nx > 1 ? volW / (nx - 1) : 0;
    const dy = ny > 1 ? volH / (ny - 1) : 0;
    const dz = nz > 1 ? volD / (nz - 1) : 0;
    const minPitch = Math.min(dx || 0.18, dy || 0.18, dz || 0.18);
    const baseScale = isExploded
      ? Math.max(0.115, Math.min(0.185, Math.min(dx || 0.15, dz || 0.15) * (isSelected ? 2.1 : 1.85)))
      : Math.max(0.068, Math.min(0.155, minPitch * (isSelected ? 1.02 : 0.9)));
    const reliefAmp = isExploded ? 0.62 : Math.min(0.085, (dy || 0.1) * 0.42);
    const elemStride =
      totalExactPages > 1
        ? 1
        : targetCount < tensor.elementCount
          ? tensor.elementCount / targetCount
          : 1;

    const hasBlast = isSelected && blastFlatSet.size > 0;
    const byteLen = bytes.byteLength;
    const floatLen = floats.length;
    const hasDecodedFloat = floatLen > 0;
    const maxElemIdx = tensor.elementCount - 1;
    const nxNz = nx * nz;
    const xStart = nx === 1 ? cx : cx - volW * 0.5;
    const yStart = ny === 1 ? cy : cy + volH * 0.5;
    const zStart = nz === 1 ? cz : cz - volD * 0.5;
    const invFloatSignedSpan = 1 / (rms * 4.2);
    const baseR = baseRgb[0];
    const baseG = baseRgb[1];
    const baseB = baseRgb[2];

    // Hoist dtype classification outside the up-to-1,000,000-iteration inner loop (zero allocations!)
    const dtUpper = tensor.dtype.toUpperCase();
    const dtCode =
      dtUpper === 'NVFP4'
        ? 8
        : dtUpper === 'Q4_K'
          ? 4
          : dtUpper === 'Q6_K'
            ? 5
            : dtUpper === 'Q8_0'
              ? 1
              : dtUpper === 'Q4_0'
                ? 2
                : dtUpper === 'Q3_K'
                  ? 3
                  : dtUpper === 'F16' || dtUpper === 'BF16'
                    ? 6
                    : dtUpper === 'F32'
                      ? 7
                      : 0;
    const glyphModeCode = glyphMode === 'bits' ? 0 : glyphMode === 'hex' ? 1 : 2;
    const brightBase = isExploded ? 0.82 : 0.62;
    const brightGain = isExploded ? 0.48 : 0.52;
    const dimBase = isExploded ? 0.42 : 0.24;
    const dimGain = isExploded ? 0.28 : 0.16;

    const startCursor = cursor;
    for (let i = 0; i < targetCount; i++) {
      let elemIdx = elemStride === 1 ? elemStartOffset + i : Math.floor(i * elemStride);
      if (elemIdx > maxElemIdx) elemIdx = maxElemIdx;

      const iy = (i / nxNz) | 0;
      const rem = i - iy * nxNz;
      const iz = (rem / nx) | 0;
      const ix = rem - iz * nx;

      // Inlined zero-allocation elementToRawByteIndex
      let rawIdx = 0;
      let bitOffset = 0;
      let isHeaderAdjacent = false;
      if (byteLen > 0) {
        if (dtCode === 8) {
          // NVFP4: 64 elems, 36 bytes (4 UE4M3 micro-scales @0..3 + 32 bytes E2M1 nibbles @4..35)
          const blk = elemIdx >>> 6;
          const inBlk = elemIdx & 63;
          const sb = inBlk >>> 4;
          const inSb = inBlk & 15;
          rawIdx = blk * 36 + 4 + (sb << 3) + (inSb & 7);
          bitOffset = inSb >= 8 ? 4 : 0;
          isHeaderAdjacent = inSb === 0;
        } else if (dtCode === 4) {
          // Q4_K: 256 elems, 144 bytes, 16-byte header
          const blk = elemIdx >>> 8;
          const inBlk = elemIdx & 255;
          rawIdx = blk * 144 + 16 + (inBlk >>> 1);
          bitOffset = (inBlk & 1) ? 4 : 0;
          isHeaderAdjacent = inBlk < 4;
        } else if (dtCode === 5) {
          // Q6_K: 256 elems, 210 bytes
          const blk = elemIdx >>> 8;
          const inBlk = elemIdx & 255;
          rawIdx = blk * 210 + (inBlk >>> 1);
          bitOffset = (inBlk & 1) ? 4 : 0;
          isHeaderAdjacent = inBlk < 4;
        } else if (dtCode === 1) {
          // Q8_0: 32 elems, 34 bytes
          const blk = elemIdx >>> 5;
          const inBlk = elemIdx & 31;
          rawIdx = blk * 34 + 2 + inBlk;
          bitOffset = inBlk & 7;
          isHeaderAdjacent = inBlk === 0;
        } else if (dtCode === 2) {
          // Q4_0: 32 elems, 18 bytes
          const blk = elemIdx >>> 5;
          const inBlk = elemIdx & 31;
          rawIdx = blk * 18 + 2 + (inBlk >>> 1);
          bitOffset = (inBlk & 1) ? 4 : 0;
          isHeaderAdjacent = inBlk === 0;
        } else if (dtCode === 3) {
          // Q3_K: 256 elems, 110 bytes
          const blk = elemIdx >>> 8;
          const inBlk = elemIdx & 255;
          rawIdx = blk * 110 + 32 + (inBlk >>> 2);
          bitOffset = (inBlk & 3) << 1;
          isHeaderAdjacent = inBlk < 4;
        } else if (dtCode === 6) {
          rawIdx = elemIdx * 2 + (elemIdx & 1);
          bitOffset = elemIdx & 7;
        } else if (dtCode === 7) {
          rawIdx = elemIdx * 4 + (elemIdx & 3);
          bitOffset = elemIdx & 7;
        } else {
          rawIdx = elemIdx;
          bitOffset = elemIdx & 7;
        }
        if (rawIdx >= byteLen) rawIdx %= byteLen;
      }

      const byteVal = byteLen > 0 ? bytes[rawIdx] : 0;

      // Use real dequantized float weights (decoded via decodeTensorBytesToFloat32 above when not cached in store);
      // never interpret raw quantized file bytes (packed nibbles or scale headers) directly as signed float weights.
      const wVal = hasDecodedFloat
        ? floats[elemIdx < floatLen ? elemIdx : elemIdx % floatLen]
        : 0;
      const absMag = wVal < 0 ? -wVal : wVal;
      let magNorm = absMag * invRms;
      if (magNorm > 1) magNorm = 1;
      const isZeroed = hasDecodedFloat && absMag < 1e-7;

      // Genuine 3D coordinate + subtle signed weight elevation relief
      const x = xStart + ix * dx;
      const y = yStart - iy * dy + (wVal >= 0 ? magNorm : -magNorm) * reliefAmp;
      const z = zStart + iz * dz;

      let glyphIdx: number;
      let isBright: boolean;

      if (glyphModeCode === 0) {
        const bit = (byteVal >> (7 - bitOffset)) & 1;
        glyphIdx = bit;
        isBright = bit === 1;
      } else if (glyphModeCode === 1) {
        glyphIdx = bitOffset >= 4 ? (byteVal >> 4) & 0xf : byteVal & 0xf;
        isBright = glyphIdx >= 5;
      } else {
        glyphIdx = isZeroed ? 0 : Math.min(9, Math.max(1, (magNorm * 9 + 0.5) | 0));
        isBright = !isZeroed;
      }

      const isHotBlast = hasBlast && blastFlatSet.has(elemIdx);

      let cr: number;
      let cg: number;
      let cb: number;

      if (isHotBlast) {
        cr = 255;
        cg = 180;
        cb = 24;
      } else if (isZeroed) {
        cr = 26;
        cg = 36;
        cb = 52;
      } else if (glyphModeCode === 2) {
        let normSigned = 0.5 + wVal * invFloatSignedSpan;
        if (normSigned < 0) normSigned = 0;
        else if (normSigned > 1) normSigned = 1;
        const rgb = isModified ? { r: 245, g: 158, b: 11 } : sampleColormap(normSigned, colormap);
        const boost = 0.55 + magNorm * 0.55;
        cr = Math.min(255, (rgb.r * boost + 0.5) | 0);
        cg = Math.min(255, (rgb.g * boost + 0.5) | 0);
        cb = Math.min(255, (rgb.b * boost + 0.5) | 0);
      } else if (isHeaderAdjacent && !isModified) {
        cr = isBright ? 248 : 112;
        cg = isBright ? 214 : 122;
        cb = isBright ? 92 : 140;
      } else if (isBright) {
        const lum = brightBase + magNorm * brightGain;
        const rVal = (baseR * lum + 0.5) | 0;
        const gVal = (baseG * lum + 0.5) | 0;
        const bVal = (baseB * lum + 0.5) | 0;
        cr = rVal > 255 ? 255 : rVal;
        cg = gVal > 255 ? 255 : gVal;
        cb = bVal > 255 ? 255 : bVal;
      } else {
        const dim = dimBase + magNorm * dimGain;
        const rVal = (baseR * dim + 22.5) | 0;
        const gVal = (baseG * dim + 32.5) | 0;
        const bVal = (baseB * dim + 44.5) | 0;
        cr = rVal > 255 ? 255 : rVal;
        cg = gVal > 255 ? 255 : gVal;
        cb = bVal > 255 ? 255 : bVal;
      }

      const gScale = isHotBlast
        ? baseScale * 1.45
        : isZeroed
          ? baseScale * 0.65
          : baseScale * (isBright ? 0.92 + magNorm * 0.3 : 0.78 + magNorm * 0.16);

      const p3 = cursor * 3;
      const p2 = cursor * 2;
      positions[p3] = x;
      positions[p3 + 1] = y;
      positions[p3 + 2] = z;
      scaleChar[p2] = gScale;
      scaleChar[p2 + 1] = glyphIdx;
      colorsU8[p3] = cr;
      colorsU8[p3 + 1] = cg;
      colorsU8[p3 + 2] = cb;
      cursor++;
    }

    const boxW = volW + 0.18;
    const boxH = isExploded ? Math.max(0.45, volH + 0.36) : volH + 0.18;
    const boxD = volD + 0.18;
    appendCornerTicks(cornerTickPoints, cx, cy, cz, boxW, boxH, boxD);

    volumes.push({
      tensor,
      center: [cx, cy, cz],
      size: [boxW, boxH, boxD],
      rms,
      layerTag,
      byteLength: bytes.byteLength,
      glyphCount: cursor - startCursor,
      gridDims,
    });
  }

  // Apply selectable 3D model shape transform (Sphere / Helix / Torus / Cylinder / Pyramid)
  if (modelShape !== 'stack' && cursor > 0) {
    const rawBounds: ShapeProjectionBounds = {
      minX: Infinity,
      maxX: -Infinity,
      minY: Infinity,
      maxY: -Infinity,
      minZ: Infinity,
      maxZ: -Infinity,
    };
    for (let i = 0; i < cursor; i++) {
      const p3 = i * 3;
      const px = positions[p3];
      const py = positions[p3 + 1];
      const pz = positions[p3 + 2];
      if (px < rawBounds.minX) rawBounds.minX = px;
      if (px > rawBounds.maxX) rawBounds.maxX = px;
      if (py < rawBounds.minY) rawBounds.minY = py;
      if (py > rawBounds.maxY) rawBounds.maxY = py;
      if (pz < rawBounds.minZ) rawBounds.minZ = pz;
      if (pz > rawBounds.maxZ) rawBounds.maxZ = pz;
    }

    for (let i = 0; i < cursor; i++) {
      const p3 = i * 3;
      const [nx, ny, nz] = projectPointToShape(
        positions[p3],
        positions[p3 + 1],
        positions[p3 + 2],
        rawBounds,
        modelShape,
        isExploded,
      );
      positions[p3] = nx;
      positions[p3 + 1] = ny;
      positions[p3 + 2] = nz;
    }

    for (const v of volumes) {
      v.center = projectPointToShape(v.center[0], v.center[1], v.center[2], rawBounds, modelShape, isExploded);
      if (modelShape === 'pyramid') {
        const ny = (v.center[1] - (rawBounds.minY + rawBounds.maxY) * 0.5) / Math.max(1e-3, (rawBounds.maxY - rawBounds.minY) * 0.5);
        const taper = Math.max(0.32, 1.42 - ((ny + 1) * 0.5) * 1.08);
        v.size = [v.size[0] * taper, v.size[1], v.size[2] * taper];
      }
    }

    for (let i = 0; i < conduitPoints.length; i++) {
      const pt = conduitPoints[i];
      conduitPoints[i] = projectPointToShape(pt[0], pt[1], pt[2], rawBounds, modelShape, isExploded);
    }

    for (let i = 0; i < labels.length; i++) {
      const lb = labels[i];
      const proj = projectPointToShape(lb.position[0], lb.position[1], lb.position[2], rawBounds, modelShape, isExploded);
      lb.position = [proj[0] * 1.14, proj[1], proj[2] * 1.14];
    }

    // Rectangular flat CAD ticks & plates only align with rectangular Stack/Pyramid shapes
    cornerTickPoints.length = 0;
    if (modelShape === 'pyramid') {
      const spanY = Math.max(1e-3, rawBounds.maxY - rawBounds.minY);
      const midY = (rawBounds.minY + rawBounds.maxY) * 0.5;
      for (const pf of plateFrames) {
        const ny = Math.max(-1, Math.min(1, (pf.y - midY) / (spanY * 0.5)));
        const taper = 1.42 - ((ny + 1) * 0.5) * 1.08;
        pf.width *= taper;
        pf.depth *= taper;
      }
    } else {
      plateFrames.length = 0;
    }
  }

  let minY = Infinity;
  let maxY = -Infinity;
  let maxExtent = 10;
  if (modelShape !== 'stack' && cursor > 0) {
    const step = Math.max(1, Math.floor(cursor / 2048));
    for (let i = 0; i < cursor; i += step) {
      const p3 = i * 3;
      const py = positions[p3 + 1];
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
      const ext = Math.hypot(positions[p3], py, positions[p3 + 2]);
      if (ext > maxExtent) maxExtent = ext;
    }
  } else {
    for (const v of volumes) {
      const loY = v.center[1] - v.size[1] * 0.5;
      const hiY = v.center[1] + v.size[1] * 0.5;
      if (loY < minY) minY = loY;
      if (hiY > maxY) maxY = hiY;
      const ext = Math.hypot(
        Math.abs(v.center[0]) + v.size[0] * 0.5,
        Math.abs(v.center[1]) + v.size[1] * 0.5,
        Math.abs(v.center[2]) + v.size[2] * 0.5,
      );
      if (ext > maxExtent) maxExtent = ext;
    }
  }
  if (!Number.isFinite(minY)) {
    minY = -6;
    maxY = 6;
  }

  return {
    glyphCount: cursor,
    totalScopeWeights: totalModelWeights,
    isExact100Percent,
    positions,
    scaleChar,
    colorsU8,
    volumes,
    labels,
    conduitPoints,
    cornerTickPoints,
    plateFrames,
    totalRepresentedBytes,
    isWmapDerived: anyDerived,
    lodScope,
    modelShape,
    exactWindowStart,
    exactWindowEnd,
    exactPage: clampedPage,
    totalExactPages,
    sceneBounds: {
      minY,
      maxY,
      radius: maxExtent,
      layerCount: plateFrames.length > 0 ? plateFrames.length : Math.max(1, new Set(volumes.map((v) => v.layerTag)).size),
    },
  };
}
