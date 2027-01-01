import { ColormapName, sampleColormap } from './colormaps';
import { decodeTensorBytesToFloat32, getDtypeSpecForName } from '../formats/quantCodecs';
import { Model3DShape, projectPointToShape, ShapeProjectionBounds } from './shape3D';
import { getMatrixDims, TensorRecord, UnifiedModel } from '../types';
import { physicalStorageGroups, storedAtlasIdentities } from '../storage/storageTopology';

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
export const CORNER_TICK_FLOATS_PER_BOX = 144; // 8 corners * 3 arms * 2 endpoints * 3 floats
export const MAX_BYTESTREAM_TRACK_LABELS = 32;
export const MAX_ARCHITECTURE_LAYER_LABELS = 32;

export type SpatialChunkLodTier = 'quads' | 'points' | 'proxy';

export interface SpatialChunkRange {
  id: number;
  layerTag: string;
  volumeStart: number;
  volumeCount: number;
  glyphStart: number;
  glyphCount: number;
  center: [number, number, number];
  radius: number;
}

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
  /** Own observed byte prefix (zero if unavailable or derived). */
  byteLength: number;
  declaredByteLength: number;
  observedElements: number;
  evidence: 'own-full' | 'own-prefix' | 'unavailable' | 'derived-wmap';
  glyphStart: number;
  glyphCount: number;
  baseScale: number;
  selectedScale: number;
  elemStartOffset: number;
  elemStride: number;
  gridDims: [number, number, number];
  /** Unselected base RGB (0..255) for PBR tensor prism and rim tinting (role, RMS magnitude, dtype, or modified amber). */
  prismRgb: [number, number, number];
  /** Honest 0..1 activity metric derived from actual resolved tensor RMS and observed glyph density. */
  dataActivity: number;
}

export interface LayerLabelAnchor {
  text: string;
  subtext: string;
  position: [number, number, number];
  layerTag?: string;
  tensorName?: string;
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
  baseAccentHex: number;
  /** True when the layer deck separates Attention, Norm, and FFN storage lanes. */
  hasRoleLanes?: boolean;
  /** Z coordinate dividing Attention front lane from Norm center lane. */
  attnDividerZ?: number;
  /** Z coordinate dividing Norm center lane from FFN back lane. */
  ffnDividerZ?: number;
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
  /** Reserved geometry guide points; stored descriptors never generate execution edges. */
  conduitPoints: [number, number, number][];
  /** Delicate 3D CAD corner tick endpoints around each tensor prism (flat xyz pairs, 144 floats/box) */
  cornerTickPoints: Float32Array;
  /** Distinct vertically stacked horizontal layer plates (populated in 'exploded' mode) */
  plateFrames: ExplodedPlateFrame[];
  /** Declared storage bytes in this represented scope; not read/verified bytes. */
  totalRepresentedBytes: number;
  observedSourceBytes: number;
  observedScalarPositions: number;
  unavailableTensors: number;
  partialTensors: number;
  nonFiniteSampledOmitted:number;
  glyphDenominator: number;
  glyphUnit: 'scalar-position fragments' | 'raw bits' | 'raw nibbles' | 'magnitude digits';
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

// Six distinct high-contrast hue families aligned with BinaryStack lane separation:
// Embedding (orange), Attention (cyan/sky), Norm (warm gold), FFN (vivid emerald), Output (violet), MoE Router (rose)
const ROLE_RGB: Record<string, [number, number, number]> = {
  embedding: [251, 113, 48], // vivid coral-orange
  attn_q: [34, 211, 238], // electric cyan-400
  attn_k: [56, 189, 248], // sky-400
  attn_v: [6, 228, 212], // bright aqua
  attn_output: [96, 165, 250], // blue-400
  attn_q_norm: [165, 243, 252], // pale cyan-200
  attn_k_norm: [165, 243, 252], // pale cyan-200
  ffn_router: [244, 114, 182], // rose-magenta (MoE Top-K router)
  ffn_gate: [52, 211, 153], // emerald-400
  ffn_up: [34, 229, 136], // vivid mint-emerald
  ffn_down: [74, 222, 128], // green-400
  attn_norm: [250, 220, 92], // bright warm gold
  ffn_norm: [245, 212, 82], // warm gold
  output_norm: [253, 232, 128], // bright champagne gold
  output: [192, 132, 252], // vivid violet-400
  other: [148, 163, 184], // clean slate-400
};

function getGlyphLuminanceParams(isExploded: boolean): {
  brightBase: number;
  brightGain: number;
  dimBase: number;
  dimGain: number;
} {
  return {
    brightBase: isExploded ? 0.88 : 0.82,
    brightGain: isExploded ? 0.42 : 0.44,
    dimBase: isExploded ? 0.48 : 0.44,
    dimGain: isExploded ? 0.26 : 0.24,
  };
}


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
  if (tensor.wmapStats) return Number.isFinite(tensor.wmapStats.rms)?tensor.wmapStats.rms:0;
  if(tensor.isRawOnly||tensor.dtype.toUpperCase()==='U8')return 0;
  const vals = getResolvedFloats(tensor.name);
  if (vals.length === 0) return tensor.previewBytes?.byteLength && tensor.previewRms!==undefined ? tensor.previewRms : 0;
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

function resolveBytesForGlyphs(tensor:TensorRecord,getResolvedRawBytes:(name:string)=>Uint8Array):{bytes:Uint8Array;isDerived:boolean}{
  const raw=getResolvedRawBytes(tensor.name);
  if(raw?.byteLength)return {bytes:raw.length<=tensor.byteLength?raw:raw.subarray(0,tensor.byteLength),isDerived:false};
  if(tensor.previewBytes?.byteLength)return {bytes:tensor.previewBytes.subarray(0,tensor.byteLength),isDerived:false};
  if(tensor.wmapTile?.signedMean.length){
    const src=tensor.wmapTile.signedMean;const copy=new Float32Array(src);
    return {bytes:new Uint8Array(copy.buffer),isDerived:true};
  }
  return {bytes:new Uint8Array(0),isDerived:false};
}

const KNOWN_SCALAR_STORAGE=new Set(['F64','F32','F16','BF16','I64','I32','I16','I8','U64','U32','U16','U8','BOOL','F8_E4M3','F8_E5M2']);
function ownCompleteElements(t:TensorRecord,bytes:Uint8Array):number{
  const spec=getDtypeSpecForName(t.dtype);
  if(spec.id===-1&&!KNOWN_SCALAR_STORAGE.has(t.dtype.toUpperCase()))return 0;
  return spec.bytesPerBlock>0&&spec.blockElements>0?Math.min(t.elementCount,Math.floor(bytes.byteLength/spec.bytesPerBlock)*spec.blockElements):0;
}
function sourceEvidence(t:TensorRecord,bytes:Uint8Array,derived:boolean):Pick<TensorVolumeBox,'byteLength'|'declaredByteLength'|'observedElements'|'evidence'>{
  const observed=derived?0:bytes.byteLength;
  return {byteLength:observed,declaredByteLength:t.byteLength,observedElements:derived?0:ownCompleteElements(t,bytes),evidence:derived?'derived-wmap':observed===0?'unavailable':observed===t.byteLength?'own-full':'own-prefix'};
}

/** Actual stored fragment for each complete own element/block. Multi-plane formats expose a lower-code fragment, not the complete decoded coefficient. */
export function storedGlyphFragment(dtype:string,element:number,bytes:Uint8Array):{value:number;width:number;absoluteByteIndex:number}|null{
  return resolveStoredGlyphFragment(dtype.toUpperCase(),element,bytes,getDtypeSpecForName(dtype));
}
function resolveStoredGlyphFragmentOffset(dt:string,element:number,bytes:Uint8Array,spec:ReturnType<typeof getDtypeSpecForName>):number{
  if(spec.blockElements<=0||spec.bytesPerBlock<=0||element<0)return -1;
  const block=(element/spec.blockElements)|0,lane=element-block*spec.blockElements,base=block*spec.bytesPerBlock;
  if(base+spec.bytesPerBlock>bytes.byteLength)return -1;
  let offset=0,shift=0,width=4;
  if(dt==='Q4_0'||dt==='Q4_1'||dt==='Q5_0'||dt==='Q5_1'||dt==='MXFP4'){
    const header=dt==='Q4_0'?2:dt==='Q4_1'?4:dt==='Q5_0'?6:dt==='Q5_1'?8:1;
    offset=header+(lane&15);shift=lane>=16?4:0;
  }else if(dt==='NVFP4'){
    offset=4+((lane>>4)<<3)+(lane&7);shift=(lane&15)>=8?4:0;
  }else if(dt==='Q4_K'||dt==='Q5_K'){
    offset=(dt==='Q4_K'?16:48)+((lane>>6)<<5)+(lane&31);shift=(lane&63)>=32?4:0;
  }else if(dt==='Q6_K'){
    const group=lane&127;offset=((lane>>7)<<6)+(group&31)+(((group>>5)&1)<<5);shift=group>=64?4:0;
  }else if(dt==='Q3_K'||dt==='Q2_K'){
    offset=(dt==='Q3_K'?32:16)+((lane>>7)<<5)+(lane&31);shift=((lane&127)>>5)<<1;width=2;
  }else if(dt==='Q8_0'||dt==='Q8_1'||dt==='Q8_K'){
    offset=(dt==='Q8_0'?2:4)+lane;shift=(lane&1)<<2;
  }else {
    offset=spec.blockElements===1?element%spec.bytesPerBlock:Math.min(spec.bytesPerBlock-1,Math.floor(lane*spec.bytesPerBlock/spec.blockElements));
    shift=(element&1)<<2;
  }
  const absoluteByteIndex=base+offset;
  if(absoluteByteIndex>=base+spec.bytesPerBlock)return -1;
  const val=(bytes[absoluteByteIndex]>>>shift)&((1<<width)-1);
  return (width<<8)|val;
}
function resolveStoredGlyphFragment(dt:string,element:number,bytes:Uint8Array,spec:ReturnType<typeof getDtypeSpecForName>):{value:number;width:number;absoluteByteIndex:number}|null{
  const packed=resolveStoredGlyphFragmentOffset(dt,element,bytes,spec);
  if(packed<0)return null;
  const block=(element/spec.blockElements)|0,lane=element-block*spec.blockElements,base=block*spec.bytesPerBlock;
  let offset=0;
  if(dt==='Q4_0'||dt==='Q4_1'||dt==='Q5_0'||dt==='Q5_1'||dt==='MXFP4')offset=(dt==='Q4_0'?2:dt==='Q4_1'?4:dt==='Q5_0'?6:dt==='Q5_1'?8:1)+(lane&15);
  else if(dt==='NVFP4')offset=4+((lane>>4)<<3)+(lane&7);
  else if(dt==='Q4_K'||dt==='Q5_K')offset=(dt==='Q4_K'?16:48)+((lane>>6)<<5)+(lane&31);
  else if(dt==='Q6_K'){const g=lane&127;offset=((lane>>7)<<6)+(g&31)+(((g>>5)&1)<<5);}
  else if(dt==='Q3_K'||dt==='Q2_K')offset=(dt==='Q3_K'?32:16)+((lane>>7)<<5)+(lane&31);
  else if(dt==='Q8_0'||dt==='Q8_1'||dt==='Q8_K')offset=(dt==='Q8_0'?2:4)+lane;
  else offset=spec.blockElements===1?element%spec.bytesPerBlock:Math.min(spec.bytesPerBlock-1,Math.floor(lane*spec.bytesPerBlock/spec.blockElements));
  return {value:packed&0xff,width:packed>>>8,absoluteByteIndex:base+offset};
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
 * directly into a pre-allocated flat Float32Array without allocating temporary tuple arrays.
 */
function appendCornerTicks(
  out: Float32Array,
  offset: number,
  cx: number,
  cy: number,
  cz: number,
  w: number,
  h: number,
  d: number,
): number {
  const hw = w * 0.5;
  const hh = h * 0.5;
  const hd = d * 0.5;
  const tx = Math.min(0.24, w * 0.14);
  const ty = Math.min(0.18, h * 0.25);
  const tz = Math.min(0.24, d * 0.14);

  let o = offset;
  for (let ix = -1; ix <= 1; ix += 2) {
    const px = cx + ix * hw;
    const armX = px - ix * tx;
    for (let iy = -1; iy <= 1; iy += 2) {
      const py = cy + iy * hh;
      const armY = py - iy * ty;
      for (let iz = -1; iz <= 1; iz += 2) {
        const pz = cz + iz * hd;
        const armZ = pz - iz * tz;
        // X arm
        out[o++] = px; out[o++] = py; out[o++] = pz;
        out[o++] = armX; out[o++] = py; out[o++] = pz;
        // Y arm
        out[o++] = px; out[o++] = py; out[o++] = pz;
        out[o++] = px; out[o++] = armY; out[o++] = pz;
        // Z arm
        out[o++] = px; out[o++] = py; out[o++] = pz;
        out[o++] = px; out[o++] = py; out[o++] = armZ;
      }
    }
  }
  return o;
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
  /** When false, non-cube modes emit pure unselected base colors/scales/plates/labels for in-place patching. */
  highlightSelection?: boolean;
  getResolvedRawBytes: (name: string) => Uint8Array;
  getResolvedFloats: (name: string) => Float32Array;
  getResolvedDtype?: (name:string)=>string;
}): Binary3DSceneData {
  const {
    model:inputModel,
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
    highlightSelection = true,
    getResolvedRawBytes,
    getResolvedFloats,
    getResolvedDtype,
  } = params;
  const model=getResolvedDtype?{...inputModel,tensors:inputModel.tensors.map(t=>{const dtype=getResolvedDtype(t.name);if(dtype===t.dtype)return t;const spec=getDtypeSpecForName(dtype);return {...t,dtype,byteLength:Math.ceil(t.elementCount/spec.blockElements)*spec.bytesPerBlock,isRawOnly:false,previewBytes:undefined,previewRms:undefined};})}:inputModel;

  const volumes: TensorVolumeBox[] = [];
  const labels: LayerLabelAnchor[] = [];
  const conduitPoints: [number, number, number][] = [];
  let cornerTickPoints: Float32Array = new Float32Array(0);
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
      observedSourceBytes:0,observedScalarPositions:0,unavailableTensors:0,partialTensors:0,nonFiniteSampledOmitted:0,glyphDenominator:0,glyphUnit:'scalar-position fragments',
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

  function evidenceCounters(vols:TensorVolumeBox[]){return {observedSourceBytes:vols.reduce((a,v)=>a+v.byteLength,0),observedScalarPositions:vols.reduce((a,v)=>a+v.observedElements,0),unavailableTensors:vols.filter(v=>v.evidence==='unavailable').length,partialTensors:vols.filter(v=>v.evidence==='own-prefix').length};}
  let totalRepresentedBytes = 0;
  let anyDerived = model.format === 'wmap';

  // =========================================================================
  // MODE 3: ACTIVE TENSOR DEEP BIT-CUBE (Full raw binary bitstream of selected tensor)
  // =========================================================================
  if (layoutMode === 'tensor-cube') {
    const target = model.tensors.find((t) => t.name === selectedTensorName) ?? model.tensors[0];
    const targetRms = computeSampledRms(target, getResolvedFloats);
    const maxRms = Math.max(1e-4, targetRms);
    const { bytes, isDerived } = resolveBytesForGlyphs(target, getResolvedRawBytes);
    if (isDerived) anyDerived = true;
    totalRepresentedBytes = target.byteLength;

    const ownElements=ownCompleteElements(target,bytes);
    let floats: Float32Array = getResolvedFloats(target.name);
    if(isDerived)floats=target.wmapTile?.signedMean??new Float32Array(0);
    else if(target.isRawOnly||target.dtype.toUpperCase()==='U8')floats=new Float32Array(0);
    else if(!floats.length&&ownElements>0)floats=decodeTensorBytesToFloat32(bytes,target.dtype,ownElements,65536);
    if(!isDerived&&floats.length>ownElements)floats=floats.subarray(0,ownElements);
    const { cols } = getMatrixDims(target.logicalShape);
    const isModified = modifiedTensorNames.has(target.name);
    const rms = targetRms || 0.2;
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
      cornerTickPoints = new Float32Array(CORNER_TICK_FLOATS_PER_BOX);
      appendCornerTicks(cornerTickPoints, 0, 0, 0, 0, boxW, boxH, boxD);

      volumes.push({
        tensor: target,
        center: [0, 0, 0],
        size: [boxW, boxH, boxD],
        rms,
        layerTag: target.name,
        ...sourceEvidence(target,bytes,isDerived),
        glyphStart: 0,
        glyphCount,
        baseScale: 0.165,
        selectedScale: 0.165,
        elemStartOffset: 0,
        elemStride: 1,
        gridDims: [64, rowsPerSlice, slices],
        prismRgb: getBaseColorForTensor(target, rms, maxRms, false, isModified, colorMode, colormap),
        dataActivity: Math.min(1, rms / Math.max(maxRms, 1e-4)),
      });

      labels.push({
        text: `${target.name} · ${target.dtype} [${target.logicalShape.join('×')}]`,
        subtext: isDerived?`${glyphCount.toLocaleString()} derived pattern bits (not source)`:`0x${target.byteOffset.toString(16).toUpperCase()} · ${maxBytes.toLocaleString()} sampled / ${target.byteLength.toLocaleString()} declared B · ${glyphCount.toLocaleString()} raw bits`,
        position: [0, sliceWorldH / 2 + 1.1, 0],
        isHighlight: true,
      });

      return {
        glyphCount,
        totalScopeWeights: target.elementCount,
        isExact100Percent: !isDerived && bytes.byteLength===target.byteLength && maxBytes===bytes.byteLength,
        positions,
        scaleChar,
        colorsU8,
        volumes,
        labels,
        conduitPoints,
        cornerTickPoints,
        plateFrames,
        totalRepresentedBytes,
        ...evidenceCounters(volumes),nonFiniteSampledOmitted:0,glyphDenominator:target.byteLength*8,glyphUnit:'raw bits',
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

    let outIdx = 0,nonFiniteSampledOmitted=0;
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
        const val = floats[Math.min(floats.length - 1, i * stride)];
        if(!Number.isFinite(val)){nonFiniteSampledOmitted++;continue;}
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

    cornerTickPoints = new Float32Array(CORNER_TICK_FLOATS_PER_BOX);
    appendCornerTicks(cornerTickPoints, 0, 0, 0, 0, volW + 0.5, volH + 0.5, volD + 0.5);
    volumes.push({
      tensor: target,
      center: [0, 0, 0],
      size: [volW + 0.5, volH + 0.5, volD + 0.5],
      rms,
      layerTag: target.name,
      ...sourceEvidence(target,bytes,isDerived),
      glyphStart: 0,
      glyphCount: outIdx,
      baseScale,
      selectedScale: baseScale,
      elemStartOffset: 0,
      elemStride: stride,
      gridDims: [nx, ny, nz],
      prismRgb: getBaseColorForTensor(target, rms, maxRms, false, isModified, colorMode, colormap),
      dataActivity: Math.min(1, rms / Math.max(maxRms, 1e-4)),
    });
    labels.push({
      text: `${target.name} · ${isHex ? 'HEX' : 'WEIGHT MAGNITUDE'} [${target.logicalShape.join('×')}]`,
      subtext: isDerived?`${outIdx.toLocaleString()} derived pattern glyphs (not source)`:isHex?`0x${target.byteOffset.toString(16).toUpperCase()} · ${itemCount.toLocaleString()} sampled / ${target.byteLength.toLocaleString()} declared B`:`${outIdx.toLocaleString()} finite magnitude digits / ${target.elementCount.toLocaleString()} declared positions · ${nonFiniteSampledOmitted} nonfinite omitted`,
      position: [0, volH / 2 + 1.0, 0],
      isHighlight: true,
    });

    return {
      glyphCount: outIdx,
      totalScopeWeights: target.elementCount,
      isExact100Percent: !isDerived && (isHex ? itemCount===target.byteLength && bytes.byteLength===target.byteLength : outIdx===target.elementCount),
      positions:positions.subarray(0,outIdx*3),
      scaleChar:scaleChar.subarray(0,outIdx*2),
      colorsU8:colorsU8.subarray(0,outIdx*3),
      volumes,
      labels,
      conduitPoints,
      cornerTickPoints,
      plateFrames,
      totalRepresentedBytes,
      ...evidenceCounters(volumes),nonFiniteSampledOmitted,glyphDenominator:isHex?target.byteLength*2:target.elementCount,glyphUnit:isHex?'raw nibbles':'magnitude digits',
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
  const isExploded = layoutMode === 'exploded';
  const needsTopology = layoutMode === 'architecture' || isExploded || lodScope === 'exact-layer';
  const identities = needsTopology
    ? new Map(storedAtlasIdentities(model.tensors).map((t) => [t.name, t]))
    : null;
  const physicalGroups = needsTopology ? physicalStorageGroups(model.tensors) : [];
  const physicalGroupMap = new Map(physicalGroups.map((g) => [g.key, g]));
  function macroKey(t: TensorRecord): string {
    const id = identities!.get(t.name)!;
    if (id.scope === 'Global' && id.role === 'Embedding') return 'global-embedding';
    if (id.scope === 'Global' && (id.role === 'Output' || id.role === 'Norm')) return 'global-output-norm';
    return id.groupKey;
  }
  function macroLabel(key: string): string {
    if (key === 'global-embedding') return 'EMBD';
    if (key === 'global-output-norm') return 'HEAD';
    const g = physicalGroupMap.get(key);
    if (!g) return 'GLOBAL';
    return g.scope === 'Language layer' && g.ordinal !== null ? 'BLK.' + g.ordinal : g.label.toUpperCase();
  }
  const macroOrder = new Map<string, number>(physicalGroups.map((g, i) => [g.key, i]));
  macroOrder.set('global-embedding', -1);
  macroOrder.set('global-output-norm', physicalGroups.length + 1);

  const selectedRec = model.tensors.find((t) => t.name === selectedTensorName) ?? model.tensors[0];
  let scopeTensors: TensorRecord[] = model.tensors;
  if (lodScope === 'exact-tensor' && selectedRec) {
    scopeTensors = [selectedRec];
  } else if (lodScope === 'exact-layer' && selectedRec) {
    const key = macroKey(selectedRec);
    scopeTensors = model.tensors.filter((t) => macroKey(t) === key);
  }

  // Real own value previews only; scoped strictly to tensors in the active scope.
  const rmsMap = new Map<string, number>();
  const emptyPreviews = new Set<string>();
  function resolvePreview(name: string) {
    const values = getResolvedFloats(name);
    if (!values.length) emptyPreviews.add(name);
    return values;
  }
  let maxRms = 1e-4;
  for (const t of scopeTensors) {
    const r = computeSampledRms(t, resolvePreview);
    rmsMap.set(t.name, r);
    if (r > maxRms) maxRms = r;
  }

  let totalModelWeights = 0;
  for (const t of scopeTensors){totalModelWeights+=t.elementCount;totalRepresentedBytes+=t.byteLength;}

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

  if (layoutMode === 'architecture' || isExploded) {
    const buckets=new Map<string,TensorRecord[]>();
    for(const t of scopeTensors){if(totalExactPages>1&&!tensorExactWindow.has(t.name))continue;const key=macroKey(t);const list=buckets.get(key)??[];list.push(t);buckets.set(key,list);}
    const sortedKeys=[...buckets.keys()].sort((a,b)=>(macroOrder.get(a)??0)-(macroOrder.get(b)??0)||a.localeCompare(b));
    const totalLayers = Math.max(1, sortedKeys.length);
    const compactFactor = totalLayers > 8 ? Math.pow(8 / totalLayers, 0.52) : 1.0;
    const layerYSpacing =
      (isExploded
        ? Math.max(1.75, 4.35 * compactFactor)
        : Math.max(1.15, 2.65 * compactFactor)) * spread;
    const stackHeightScale = !isExploded && totalLayers > 8 ? Math.min(1, (layerYSpacing * 0.62) / 1.42) : 1.0;
    const plateW = 16.4 * Math.max(0.92, Math.min(1.25, spread));
    const plateD = 10.6 * Math.max(0.92, Math.min(1.25, spread));
    const labelStride =
      totalLayers > 16 ? Math.max(2, Math.ceil(totalLayers / MAX_ARCHITECTURE_LAYER_LABELS)) : 1;

    sortedKeys.forEach((layerKey, yIdx) => {
      const list = buckets.get(layerKey) ?? [];
      const y = (yIdx - (totalLayers - 1) / 2) * layerYSpacing;
      const layerTag = macroLabel(layerKey);
      const isLayerSelected = highlightSelection && list.some((t) => t.name === selectedTensorName);
      const layerParams = list.reduce((acc, item) => acc + item.elementCount, 0);

      const attnList=list.filter(t=>identities!.get(t.name)?.role==='Attention');
      const ffnList=list.filter(t=>['Feedforward','Router','Expert','Shared expert projection','Shared gate'].includes(identities!.get(t.name)?.role??'Other'));
      const spineList = list.filter((t) => !attnList.includes(t) && !ffnList.includes(t));

      const hasRoleLanes = attnList.length > 0 || ffnList.length > 0;
      const zScale = isExploded ? Math.max(0.92, Math.min(1.25, spread)) : spread;
      const zAttn = (isExploded ? 2.75 : 2.85) * zScale;
      const zFfn = (isExploded ? -2.45 : -2.95) * zScale;
      const maxLayerVolH = isExploded
        ? 0.12
        : list.reduce((maxH, t) => {
            const isNorm = t.role.includes('norm') || t.logicalShape.length === 1;
            const isLargeFfn = t.elementCount >= 12000;
            const isEmbdOrOut = t.role === 'embedding' || t.role === 'output';
            const vh = (isNorm ? 0.24 : isEmbdOrOut ? 1.15 : isLargeFfn ? 1.42 : 0.92) * stackHeightScale;
            return vh > maxH ? vh : maxH;
          }, 0.24 * stackHeightScale);

      const baseAccentHex =
        layerKey === 'global-embedding'
          ? 0xfb923c
          : layerKey === 'global-output-norm'
            ? 0xc084fc
            : 0x3b6088;
      const accentHex = isLayerSelected ? 0x22d3ee : baseAccentHex;
      plateFrames.push({
        layerTag,
        y: isExploded ? y - 0.14 : y - maxLayerVolH * 0.5 - 0.06,
        width: plateW,
        depth: plateD,
        tensorCount: list.length,
        weightCount: layerParams,
        isHighlight: isLayerSelected,
        accentHex,
        baseAccentHex,
        hasRoleLanes,
        attnDividerZ: hasRoleLanes ? (isExploded ? 0.95 : 1.15) * zScale : undefined,
        ffnDividerZ: hasRoleLanes ? (isExploded ? -0.35 : -1.05) * zScale : undefined,
      });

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
              : Math.min(t.elementCount,maxGlyphsPerTensor,Math.max(minGlyphsPerTensor,Math.round(t.elementCount*globalRatio)));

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

      if (hasRoleLanes) {
        if (attnList.length > 0) scheduleRow(attnList, zAttn, 0, isExploded ? 3.85 : 3.05);
        if (spineList.length > 0) scheduleRow(spineList, isExploded ? 0.35 : 0, 0, isExploded ? 3.4 : 2.55);
        if (ffnList.length > 0) scheduleRow(ffnList, zFfn, 0, isExploded ? 5.15 : 3.85);
      } else {
        scheduleRow(list, 0, 0, isExploded ? 6.4 : 4.9);
      }


      const showLayerLabel =
        labelStride === 1 ||
        layerKey === 'global-embedding' ||
        layerKey === 'global-output-norm' ||
        isLayerSelected ||
        yIdx % labelStride === 0;
      if (showLayerLabel) {
        const firstOffset = list[0]?.byteOffset ?? 0;
        labels.push({
          text: isExploded ? `${layerTag} PLATE` : layerTag,
          subtext: `0x${firstOffset.toString(16).toUpperCase()} · ${layerParams.toLocaleString()}w`,
          position: [isExploded ? -plateW * 0.5 - 2.9 : -9.2 * spread, y, isExploded ? plateD * 0.25 : 0],
          layerTag,
          isHighlight: isLayerSelected,
        });
      }
    });

    // Subtle floating section headers above the top layer
    const topY = ((totalLayers - 1) / 2) * layerYSpacing + (isExploded ? 1.45 : 1.85);
    if (sortedKeys.length > 2) {
      labels.push(
        {
          text: 'ATTENTION STORAGE',
          subtext: 'NAMED PROJECTIONS',
          position: [isExploded ? 0 : -0.35 * spread, topY, (isExploded ? 2.75 : 2.85) * (isExploded ? Math.max(0.92, Math.min(1.25, spread)) : spread)],
          scale: 0.8,
        },
        {
          text: 'FFN / EXPERT STORAGE',
          subtext: 'NAMED ROLES',
          position: [isExploded ? 0 : 0.35 * spread, topY, (isExploded ? -2.45 : -2.95) * (isExploded ? Math.max(0.92, Math.min(1.25, spread)) : spread)],
          scale: 0.8,
        },
      );
    }

    // Physical tensor containers do not declare computation edges. Corner/plate guides are geometry only.
  } else {
    // MODE 2: EXACT FILE BYTE STREAM (Sorted strictly by ascending file byteOffset)
    const ordered = [...scopeTensors]
      .filter((t) => totalExactPages <= 1 || tensorExactWindow.has(t.name))
      .sort((a, b) => a.byteOffset - b.byteOffset);
    const colsPerTrack = ordered.length > 100 ? 8 : 5;
    const trackSpacingX = 3.7 * spread;
    const trackSpacingY = (ordered.length > 100 ? 1.65 : 2.05) * spread;
    const totalTracks = Math.ceil(ordered.length / colsPerTrack);
    const trackLabelStride = Math.max(1, Math.ceil(totalTracks / MAX_BYTESTREAM_TRACK_LABELS));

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
          : Math.min(t.elementCount,maxGlyphsPerTensor,Math.max(minGlyphsPerTensor,Math.round(t.elementCount*globalRatio)));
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

      if (colIdx === 0 && (trackIdx % trackLabelStride === 0 || (highlightSelection && t.name === selectedTensorName))) {
        labels.push({
          text: `0x${t.byteOffset.toString(16).toUpperCase().padStart(5, '0')}`,
          subtext: t.name.length > 18 ? `${t.name.slice(0, 17)}…` : t.name,
          position: [-colsPerTrack * trackSpacingX * 0.5 - 1.5, y, z],
          layerTag: `0x${t.byteOffset.toString(16).toUpperCase()}`,
          tensorName: t.name,
          isHighlight: highlightSelection && t.name === selectedTensorName,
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
      p.targetCount = Math.min(p.targetCount,p.tensor.elementCount,Math.max(0,Math.floor(p.targetCount*shrink)));
      p.gridDims = isExploded
        ? [Math.max(2, Math.round(Math.sqrt(p.targetCount))), 1, Math.max(1, Math.ceil(p.targetCount / Math.max(2, Math.round(Math.sqrt(p.targetCount)))))]
        : factorizeWeightsTo3DGrid(p.targetCount, p.tensor.logicalShape, p.tensor.role);
      totalGlyphs += p.targetCount;
    }
  }

  const positions = new Float32Array(totalGlyphs * 3);
  const scaleChar = new Float32Array(totalGlyphs * 2);
  const colorsU8 = new Uint8Array(totalGlyphs * 3);
  const emitCornerTicks = modelShape === 'stack' && planned.length > 0;
  cornerTickPoints = emitCornerTicks
    ? new Float32Array(planned.length * CORNER_TICK_FLOATS_PER_BOX)
    : new Float32Array(0);
  let cornerTickOffset = 0;

  // Build blast-radius flat index set for the currently selected tensor
  const selectedTensorRec = highlightSelection ? model.tensors.find((t) => t.name === selectedTensorName) : undefined;
  const blastFlatSet = new Set<number>();
  if (selectedTensorRec && blastRadiusCoords.length > 0) {
    const { cols } = getMatrixDims(selectedTensorRec.logicalShape);
    for (const [br, bc] of blastRadiusCoords) {
      blastFlatSet.add(br * cols + bc);
    }
  }

  const emptyFloats = new Float32Array(0);
  let cursor = 0,nonFiniteSampledOmitted=0;

  // Keep the per-volume loop small enough for the JS engine to optimize on large checkpoints.
  function emitVolume(p: PlannedTensor) {
    const { tensor, cx, cy, cz, volW, volH, volD, layerTag, targetCount, elemStartOffset, gridDims } = p;
    const [nx, ny, nz] = gridDims;
    const { bytes, isDerived } = resolveBytesForGlyphs(tensor,getResolvedRawBytes);
    const ownElements=ownCompleteElements(tensor,bytes);
    const ownSpec=getDtypeSpecForName(tensor.dtype),ownDtype=tensor.dtype.toUpperCase();
    if (isDerived) anyDerived = true;

    let floats = isDerived ? tensor.wmapTile?.signedMean ?? emptyFloats :
      tensor.isRawOnly || ownDtype === 'U8' || emptyPreviews.has(tensor.name) ? emptyFloats : getResolvedFloats(tensor.name);
    // Defer expensive decodeTensorBytesToFloat32 in bits/hex modes to visible/near-camera chunks.
    if (floats.length === 0 && bytes.byteLength > 0 && (glyphMode === 'float' || isDerived)) {
      if (isDerived && tensor.wmapTile?.signedMean && tensor.wmapTile.signedMean.length > 0) {
        floats = tensor.wmapTile.signedMean;
      } else if (!tensor.isRawOnly && tensor.dtype.toUpperCase() !== 'U8') {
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
    if(!isDerived&&floats.length>ownElements)floats=floats.subarray(0,ownElements);
    const isSelected = highlightSelection && tensor.name === selectedTensorName;
    const isModified = modifiedTensorNames.has(tensor.name);
    const rms = Math.max(rmsMap.get(tensor.name) ?? 0.15, 1e-4);
    const baseRgb = getBaseColorForTensor(tensor, rms, maxRms, isSelected, isModified, colorMode, colormap);
    const invRms = 1 / (rms * 2.6);

    const dx = nx > 1 ? volW / (nx - 1) : 0;
    const dy = ny > 1 ? volH / (ny - 1) : 0;
    const dz = nz > 1 ? volD / (nz - 1) : 0;
    const minPitch = Math.min(dx || 0.18, dy || 0.18, dz || 0.18);
    const unselectedBaseScale = isExploded
      ? Math.max(0.12, Math.min(0.19, Math.min(dx || 0.15, dz || 0.15) * 1.85))
      : Math.max(0.095, Math.min(0.185, minPitch * 1.15));
    const selectedBaseScale = isExploded
      ? Math.max(0.12, Math.min(0.19, Math.min(dx || 0.15, dz || 0.15) * 2.1))
      : Math.max(0.105, Math.min(0.2, minPitch * 1.28));
    const baseScale = isSelected ? selectedBaseScale : unselectedBaseScale;
    const reliefAmp = isExploded ? 0.62 : Math.min(0.085, (dy || 0.1) * 0.42);
    const elemStride =
      totalExactPages > 1
        ? 1
        : targetCount < tensor.elementCount
          ? tensor.elementCount / targetCount
          : 1;

    const hasBlast = isSelected && blastFlatSet.size > 0;
    const floatLen = floats.length;
    const maxElemIdx = tensor.elementCount - 1;
    const nxNz = nx * nz;
    const xStart = nx === 1 ? cx : cx - volW * 0.5;
    const yStart = ny === 1 ? cy : cy + volH * 0.5;
    const zStart = nz === 1 ? cz : cz - volD * 0.5;
    const invFloatSignedSpan = 1 / (rms * 4.2);
    const baseR = baseRgb[0];
    const baseG = baseRgb[1];
    const baseB = baseRgb[2];

    const glyphModeCode = glyphMode === 'bits' ? 0 : glyphMode === 'hex' ? 1 : 2;
    const { brightBase, brightGain, dimBase, dimGain } = getGlyphLuminanceParams(isExploded);

    const startCursor = cursor;
    let brightGlyphCount = 0;
    let nonZeroGlyphCount = 0;
    for (let i = 0; i < targetCount; i++) {
      let elemIdx = elemStride === 1 ? elemStartOffset + i : Math.floor(i * elemStride);
      if (elemIdx > maxElemIdx) continue;
      if(maxElemIdx<0)continue;
      if(isDerived){
        if(i>=floatLen)continue;elemIdx=i;
      }else if(elemIdx>=ownElements)continue;
      if(glyphModeCode===2&&elemIdx>=floatLen)continue;
      const packed=isDerived?-1:resolveStoredGlyphFragmentOffset(ownDtype,elemIdx,bytes,ownSpec);
      if(!isDerived&&glyphModeCode!==2&&packed<0)continue;
      const iy = (i / nxNz) | 0;
      const rem = i - iy * nxNz;
      const iz = (rem / nx) | 0;
      const ix = rem - iz * nx;

      // No cross-tensor or modulo repetition. A missing decoded sample has no value magnitude.
      const hasDecodedFloat=elemIdx<floatLen&&Number.isFinite(floats[elemIdx]);
      if(glyphModeCode===2&&!hasDecodedFloat){nonFiniteSampledOmitted++;continue;}
      const wVal=hasDecodedFloat?floats[elemIdx]:0;
      // Derived WMAP glyphs encode tile-pattern magnitude only; never original stored bits/bytes.
      const derivedCode=Math.min(15,Math.round(Math.abs(wVal)*15));
      const fragmentValue=isDerived?derivedCode:(packed>=0?(packed&0xff):0);
      const fragmentWidth=isDerived?4:(packed>=0?(packed>>>8):4);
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
        const bit = (fragmentValue >> (fragmentWidth-1-(elemIdx%fragmentWidth))) & 1;
        glyphIdx = bit;
        isBright = bit === 1;
      } else if (glyphModeCode === 1) {
        glyphIdx = fragmentValue;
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

      if (isBright) brightGlyphCount++;
      if (!isZeroed) nonZeroGlyphCount++;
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
    if (emitCornerTicks) {
      cornerTickOffset = appendCornerTicks(cornerTickPoints, cornerTickOffset, cx, cy, cz, boxW, boxH, boxD);
    }

    const emittedGlyphs = cursor - startCursor;
    const rmsNorm = Math.min(1, rms / Math.max(maxRms, 1e-4));
    const observedDensity = emittedGlyphs > 0 ? (brightGlyphCount * 0.65 + nonZeroGlyphCount * 0.35) / emittedGlyphs : 0;
    const dataActivity = emittedGlyphs > 0 ? Math.min(1, rmsNorm * 0.55 + observedDensity * 0.45) : 0;
    const prismRgb = getBaseColorForTensor(tensor, rms, maxRms, false, isModified, colorMode, colormap);

    volumes.push({
      tensor,
      center: [cx, cy, cz],
      size: [boxW, boxH, boxD],
      rms,
      layerTag,
      byteLength: isDerived ? 0 : bytes.byteLength,
      declaredByteLength: tensor.byteLength,
      observedElements: isDerived ? 0 : ownElements,
      evidence: isDerived ? 'derived-wmap' : !bytes.length ? 'unavailable' :
        bytes.length === tensor.byteLength ? 'own-full' : 'own-prefix',
      glyphStart: startCursor,
      glyphCount: emittedGlyphs,
      baseScale: unselectedBaseScale,
      selectedScale: selectedBaseScale,
      elemStartOffset,
      elemStride,
      gridDims,
      prismRgb,
      dataActivity,
    });
  }

  for (const volume of planned) emitVolume(volume);

  // Apply selectable 3D model shape transform (Sphere / Helix / Torus / Cylinder / Pyramid)
  if (modelShape !== 'stack' && volumes.length > 0) {
    const rawBounds: ShapeProjectionBounds = {
      minX: Infinity,
      maxX: -Infinity,
      minY: Infinity,
      maxY: -Infinity,
      minZ: Infinity,
      maxZ: -Infinity,
    };
    for(const v of volumes){rawBounds.minX=Math.min(rawBounds.minX,v.center[0]-v.size[0]/2);rawBounds.maxX=Math.max(rawBounds.maxX,v.center[0]+v.size[0]/2);rawBounds.minY=Math.min(rawBounds.minY,v.center[1]-v.size[1]/2);rawBounds.maxY=Math.max(rawBounds.maxY,v.center[1]+v.size[1]/2);rawBounds.minZ=Math.min(rawBounds.minZ,v.center[2]-v.size[2]/2);rawBounds.maxZ=Math.max(rawBounds.maxZ,v.center[2]+v.size[2]/2);}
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
    cornerTickPoints = new Float32Array(0);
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
    isExact100Percent: isExact100Percent&&!anyDerived&&cursor===totalModelWeights&&volumes.every(v=>v.evidence==='own-full'),
    positions:positions.subarray(0,cursor*3),
    scaleChar:scaleChar.subarray(0,cursor*2),
    colorsU8:colorsU8.subarray(0,cursor*3),
    volumes,
    labels,
    conduitPoints,
    cornerTickPoints,
    plateFrames,
    totalRepresentedBytes,
    ...evidenceCounters(volumes),nonFiniteSampledOmitted,glyphDenominator:totalModelWeights,glyphUnit:glyphMode==='float'?'magnitude digits':'scalar-position fragments',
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

/**
 * Maps each tensor name to its macro-layer key, matching `buildBinary3DSceneData`
 * so `Scene3DModel` can detect macro-layer changes in `exact-layer` scope without rebuilding.
 */
export function buildTensorMacroKeyMap(model: UnifiedModel): Map<string, string> {
  const map = new Map<string, string>();
  if (model.tensors.length === 0) return map;
  for (const id of storedAtlasIdentities(model.tensors)) {
    const key =
      id.scope === 'Global' && id.role === 'Embedding'
        ? 'global-embedding'
        : id.scope === 'Global' && (id.role === 'Output' || id.role === 'Norm')
          ? 'global-output-norm'
          : id.groupKey;
    map.set(id.name, key);
  }
  return map;
}

export interface Binary3DGlyphSliceBackup {
  glyphStart: number;
  glyphCount: number;
  origColorsU8: Uint8Array;
  origScaleChar: Float32Array;
}

/**
 * Restores a previously patched tensor's glyph color and scale slice back to its base values.
 */
export function restoreBinary3DGlyphSelection(
  colorsU8: Uint8Array,
  scaleChar: Float32Array,
  backup: Binary3DGlyphSliceBackup,
): { start: number; count: number } {
  const { glyphStart, glyphCount, origColorsU8, origScaleChar } = backup;
  if (glyphCount > 0) {
    colorsU8.set(origColorsU8, glyphStart * 3);
    scaleChar.set(origScaleChar, glyphStart * 2);
  }
  return { start: glyphStart, count: glyphCount };
}

/**
 * Patches ONLY the selected tensor's glyph slice in `colorsU8` and `scaleChar` in-place
 * to match full `buildBinary3DSceneData` selection styling (cyan tint `[46, 232, 250]`,
 * selected scale boost, and optional `blastRadiusCoords` amber highlight).
 * Returns a compact slice backup for exact O(tensorGlyphCount) restoration on deselection.
 */
export function patchBinary3DGlyphSelection(params: {
  colorsU8: Uint8Array;
  scaleChar: Float32Array;
  volume: TensorVolumeBox;
  layoutMode: BinaryLayoutMode;
  glyphMode: BinaryGlyphMode;
  isModified: boolean;
  blastRadiusCoords?: [number, number][];
}): Binary3DGlyphSliceBackup | null {
  const { colorsU8, scaleChar, volume, layoutMode, glyphMode, isModified, blastRadiusCoords = [] } = params;
  const { glyphStart, glyphCount, baseScale, selectedScale, elemStartOffset, elemStride } = volume;
  if (glyphCount <= 0) return null;

  const cStart = glyphStart * 3;
  const sStart = glyphStart * 2;
  const origColorsU8 = colorsU8.slice(cStart, cStart + glyphCount * 3);
  const origScaleChar = scaleChar.slice(sStart, sStart + glyphCount * 2);

  const isExploded = layoutMode === 'exploded';
  const glyphModeCode = glyphMode === 'bits' ? 0 : glyphMode === 'hex' ? 1 : 2;
  const { brightBase, brightGain, dimBase, dimGain } = getGlyphLuminanceParams(isExploded);

  const scaleRatio = baseScale > 0 ? selectedScale / baseScale : 1;
  const applyCyanTint = !isModified && glyphModeCode !== 2;

  let blastFlatSet: Set<number> | null = null;
  if (blastRadiusCoords.length > 0) {
    const { cols } = getMatrixDims(volume.tensor.logicalShape);
    blastFlatSet = new Set<number>();
    for (const [br, bc] of blastRadiusCoords) {
      blastFlatSet.add(br * cols + bc);
    }
  }

  for (let i = 0; i < glyphCount; i++) {
    const p3 = cStart + i * 3;
    const p2 = sStart + i * 2;
    const origScale = origScaleChar[i * 2];
    const glyphIdx = origScaleChar[i * 2 + 1];

    let isHotBlast = false;
    if (blastFlatSet !== null) {
      const elemIdx = elemStride === 1 ? elemStartOffset + i : Math.floor(i * elemStride);
      isHotBlast = blastFlatSet.has(elemIdx);
    }

    if (isHotBlast) {
      colorsU8[p3] = 255;
      colorsU8[p3 + 1] = 180;
      colorsU8[p3 + 2] = 24;
      scaleChar[p2] = selectedScale * 1.45;
      continue;
    }

    scaleChar[p2] = origScale * scaleRatio;

    if (applyCyanTint) {
      const oR = origColorsU8[i * 3];
      const oG = origColorsU8[i * 3 + 1];
      const oB = origColorsU8[i * 3 + 2];
      const factor = baseScale > 0 ? origScale / baseScale : 0;
      const isZeroed = oR === 26 && oG === 36 && oB === 52 && Math.abs(factor - 0.65) < 1e-4;
      if (!isZeroed) {
        const isBright = glyphModeCode === 0 ? glyphIdx === 1 : glyphIdx >= 5;
        if (isBright) {
          let magNorm = (factor - 0.92) / 0.3;
          if (magNorm < 0) magNorm = 0;
          else if (magNorm > 1) magNorm = 1;
          const lum = brightBase + magNorm * brightGain;
          const rVal = (46 * lum + 0.5) | 0;
          const gVal = (232 * lum + 0.5) | 0;
          const bVal = (250 * lum + 0.5) | 0;
          colorsU8[p3] = rVal > 255 ? 255 : rVal;
          colorsU8[p3 + 1] = gVal > 255 ? 255 : gVal;
          colorsU8[p3 + 2] = bVal > 255 ? 255 : bVal;
        } else {
          let magNorm = (factor - 0.78) / 0.16;
          if (magNorm < 0) magNorm = 0;
          else if (magNorm > 1) magNorm = 1;
          const dim = dimBase + magNorm * dimGain;
          const rVal = (46 * dim + 22.5) | 0;
          const gVal = (232 * dim + 32.5) | 0;
          const bVal = (250 * dim + 44.5) | 0;
          colorsU8[p3] = rVal > 255 ? 255 : rVal;
          colorsU8[p3 + 1] = gVal > 255 ? 255 : gVal;
          colorsU8[p3 + 2] = bVal > 255 ? 255 : bVal;
        }
      }
    }
  }

  return { glyphStart, glyphCount, origColorsU8, origScaleChar };
}

/**
 * Partitions ordered `volumes` and their contiguous glyph ranges into spatial layer chunks
 * with conservative world-space bounding spheres for `frustumCulled = true` and progressive LOD.
 */
export function buildSpatialChunks(
  volumes: TensorVolumeBox[],
  positions: Float32Array,
  layoutMode: BinaryLayoutMode,
  modelShape: Model3DShape,
): SpatialChunkRange[] {
  if (volumes.length === 0) return [];

  const groups: Array<{ layerTag: string; volumeStart: number; volumeCount: number }> = [];

  if (layoutMode === 'tensor-cube' || volumes.length <= 8) {
    groups.push({
      layerTag: volumes[0].layerTag,
      volumeStart: 0,
      volumeCount: volumes.length,
    });
  } else if (layoutMode === 'bytestream') {
    const targetChunks = Math.min(32, Math.max(4, Math.ceil(volumes.length / 64)));
    const volsPerChunk = Math.max(1, Math.ceil(volumes.length / targetChunks));
    for (let start = 0; start < volumes.length; start += volsPerChunk) {
      const count = Math.min(volsPerChunk, volumes.length - start);
      groups.push({
        layerTag: volumes[start].layerTag,
        volumeStart: start,
        volumeCount: count,
      });
    }
  } else {
    // Group contiguous volumes by layerTag first
    const layerRuns: Array<{ layerTag: string; volumeStart: number; volumeCount: number }> = [];
    let runStart = 0;
    for (let i = 1; i <= volumes.length; i++) {
      if (i === volumes.length || volumes[i].layerTag !== volumes[runStart].layerTag) {
        layerRuns.push({
          layerTag: volumes[runStart].layerTag,
          volumeStart: runStart,
          volumeCount: i - runStart,
        });
        runStart = i;
      }
    }
    // Cap total chunks at ~32 by merging adjacent small layers when layer count is very large
    const layersPerChunk = layerRuns.length > 32 ? Math.ceil(layerRuns.length / 32) : 1;
    for (let i = 0; i < layerRuns.length; i += layersPerChunk) {
      const end = Math.min(layerRuns.length, i + layersPerChunk);
      const first = layerRuns[i];
      let volCount = 0;
      for (let j = i; j < end; j++) volCount += layerRuns[j].volumeCount;
      groups.push({
        layerTag: first.layerTag,
        volumeStart: first.volumeStart,
        volumeCount: volCount,
      });
    }
  }

  const chunks: SpatialChunkRange[] = [];
  for (let idx = 0; idx < groups.length; idx++) {
    const g = groups[idx];
    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;

    let glyphStart = Infinity;
    let glyphEnd = 0;

    for (let vIdx = g.volumeStart; vIdx < g.volumeStart + g.volumeCount; vIdx++) {
      const v = volumes[vIdx];
      const hw = v.size[0] * 0.5;
      const hh = v.size[1] * 0.5;
      const hd = v.size[2] * 0.5;
      if (v.center[0] - hw < minX) minX = v.center[0] - hw;
      if (v.center[0] + hw > maxX) maxX = v.center[0] + hw;
      if (v.center[1] - hh < minY) minY = v.center[1] - hh;
      if (v.center[1] + hh > maxY) maxY = v.center[1] + hh;
      if (v.center[2] - hd < minZ) minZ = v.center[2] - hd;
      if (v.center[2] + hd > maxZ) maxZ = v.center[2] + hd;

      if (v.glyphCount > 0) {
        if (v.glyphStart < glyphStart) glyphStart = v.glyphStart;
        const end = v.glyphStart + v.glyphCount;
        if (end > glyphEnd) glyphEnd = end;
      }
    }

    const glyphCount = glyphStart < glyphEnd ? glyphEnd - glyphStart : 0;
    const resolvedGlyphStart = glyphCount > 0 ? glyphStart : 0;

    // For non-stack curved shapes, also sample glyph positions so the bounding sphere is strictly conservative.
    if (modelShape !== 'stack' && glyphCount > 0) {
      const step = Math.max(1, Math.floor(glyphCount / 256));
      for (let gi = resolvedGlyphStart; gi < resolvedGlyphStart + glyphCount; gi += step) {
        const p3 = gi * 3;
        const px = positions[p3];
        const py = positions[p3 + 1];
        const pz = positions[p3 + 2];
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
        if (pz < minZ) minZ = pz;
        if (pz > maxZ) maxZ = pz;
      }
    }

    if (!Number.isFinite(minX)) {
      minX = -1;
      maxX = 1;
      minY = -1;
      maxY = 1;
      minZ = -1;
      maxZ = 1;
    }

    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const radius = Math.max(0.5, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5 + 0.35);

    chunks.push({
      id: idx,
      layerTag: g.layerTag,
      volumeStart: g.volumeStart,
      volumeCount: g.volumeCount,
      glyphStart: resolvedGlyphStart,
      glyphCount,
      center: [cx, cy, cz],
      radius,
    });
  }

  return chunks;
}

/**
 * Selects the progressive LOD tier for a spatial chunk based on camera surface distance,
 * chunk bounding radius, and chunk glyph density, with hysteresis to prevent flickering.
 */
export function selectChunkLodTier(params: {
  distanceToCenter: number;
  chunkRadius: number;
  chunkGlyphCount: number;
  currentTier?: SpatialChunkLodTier | null;
  forceDetailed?: boolean;
}): SpatialChunkLodTier {
  const { distanceToCenter, chunkRadius, chunkGlyphCount, currentTier = null, forceDetailed = false } = params;
  if (chunkGlyphCount <= 0) return 'proxy';

  const surfaceDist = Math.max(0, distanceToCenter - chunkRadius);
  const densityScale = chunkGlyphCount > 120_000 ? 0.55 : chunkGlyphCount > 45_000 ? 0.8 : 1.0;
  const quadDist = Math.max(16, chunkRadius * 2.4) * densityScale;
  const pointsDist = Math.max(54, chunkRadius * 6.2);

  if (forceDetailed) {
    return surfaceDist <= quadDist * 1.6 || chunkGlyphCount <= 65_536 ? 'quads' : 'points';
  }

  const hyst = 0.08;
  if (currentTier === 'quads') {
    if (surfaceDist <= quadDist * (1 + hyst)) return 'quads';
    if (surfaceDist <= pointsDist) return 'points';
    return 'proxy';
  }
  if (currentTier === 'points') {
    if (surfaceDist <= quadDist * (1 - hyst)) return 'quads';
    if (surfaceDist <= pointsDist * (1 + hyst)) return 'points';
    return 'proxy';
  }
  if (currentTier === 'proxy') {
    if (surfaceDist <= quadDist * (1 - hyst)) return 'quads';
    if (surfaceDist <= pointsDist * (1 - hyst)) return 'points';
    return 'proxy';
  }

  if (surfaceDist <= quadDist) return 'quads';
  if (surfaceDist <= pointsDist) return 'points';
  return 'proxy';
}

/**
 * On-demand float hydration for a visible/near-camera spatial chunk in `bits` or `hex` mode.
 * Decodes tensor bytes via `decodeTensorBytesToFloat32` ONLY for volumes in this chunk that
 * lacked cached floats during initial layout, and updates `colorsU8` and `scaleChar` relief
 * shading in-place. Returns true if any glyphs were updated.
 */
export function hydrateBinary3DChunkFloats(params: {
  chunk: SpatialChunkRange;
  volumes: TensorVolumeBox[];
  colorsU8: Uint8Array;
  scaleChar: Float32Array;
  layoutMode: BinaryLayoutMode;
  glyphMode: BinaryGlyphMode;
  colorMode: BinaryColorMode;
  colormap: ColormapName;
  modifiedTensorNames: Set<string>;
  selectedTensorName: string;
  getResolvedRawBytes: (name: string) => Uint8Array;
  getResolvedFloats: (name: string) => Float32Array;
}): boolean {
  const {
    chunk,
    volumes,
    colorsU8,
    scaleChar,
    layoutMode,
    glyphMode,
    colorMode,
    colormap,
    modifiedTensorNames,
    selectedTensorName,
    getResolvedRawBytes,
    getResolvedFloats,
  } = params;
  if (glyphMode === 'float' || chunk.glyphCount <= 0) return false;

  const isExploded = layoutMode === 'exploded';
  const { brightBase, brightGain, dimBase, dimGain } = getGlyphLuminanceParams(isExploded);
  const glyphModeCode = glyphMode === 'bits' ? 0 : 1;

  let updated = false;
  let maxRms = 1e-4;
  for (let vIdx = chunk.volumeStart; vIdx < chunk.volumeStart + chunk.volumeCount; vIdx++) {
    const vol = volumes[vIdx];
    if (vol.rms > maxRms) maxRms = vol.rms;
  }

  for (let vIdx = chunk.volumeStart; vIdx < chunk.volumeStart + chunk.volumeCount; vIdx++) {
    const vol = volumes[vIdx];
    if (vol.glyphCount <= 0 || vol.evidence === 'unavailable' || vol.evidence === 'derived-wmap') continue;
    const tensor = vol.tensor;
    if (tensor.isRawOnly || tensor.dtype.toUpperCase() === 'U8') continue;
    // Skip if already cached/resolved during initial build
    if (getResolvedFloats(tensor.name).length > 0) continue;

    const { bytes, isDerived } = resolveBytesForGlyphs(tensor, getResolvedRawBytes);
    if (isDerived || bytes.byteLength === 0) continue;
    const spec = getDtypeSpecForName(tensor.dtype);
    const maxElems = Math.min(
      65536,
      Math.floor(bytes.byteLength / Math.max(1, spec.bytesPerBlock)) * Math.max(1, spec.blockElements),
    );
    if (maxElems <= 0) continue;

    const floats = decodeTensorBytesToFloat32(bytes, tensor.dtype, maxElems);
    if (floats.length === 0) continue;

    const isSelected = tensor.name === selectedTensorName;
    const isModified = modifiedTensorNames.has(tensor.name);
    const rms = Math.max(vol.rms || 0.15, 1e-4);
    const baseRgb = getBaseColorForTensor(tensor, rms, maxRms, isSelected, isModified, colorMode, colormap);
    const invRms = 1 / (rms * 2.6);
    const baseScale = isSelected ? vol.selectedScale : vol.baseScale;

    for (let i = 0; i < vol.glyphCount; i++) {
      const elemIdx = vol.elemStride === 1 ? vol.elemStartOffset + i : Math.floor(i * vol.elemStride);
      if (elemIdx >= floats.length) continue;
      const wVal = floats[elemIdx];
      if (!Number.isFinite(wVal)) continue;

      const absMag = wVal < 0 ? -wVal : wVal;
      let magNorm = absMag * invRms;
      if (magNorm > 1) magNorm = 1;
      const isZeroed = absMag < 1e-7;

      const gIdx = vol.glyphStart + i;
      const p3 = gIdx * 3;
      const p2 = gIdx * 2;
      const glyphIdx = scaleChar[p2 + 1];
      const isBright = glyphModeCode === 0 ? glyphIdx === 1 : glyphIdx >= 5;

      if (isZeroed) {
        colorsU8[p3] = 26;
        colorsU8[p3 + 1] = 36;
        colorsU8[p3 + 2] = 52;
        scaleChar[p2] = baseScale * 0.65;
      } else if (isBright) {
        const lum = brightBase + magNorm * brightGain;
        colorsU8[p3] = Math.min(255, (baseRgb[0] * lum + 0.5) | 0);
        colorsU8[p3 + 1] = Math.min(255, (baseRgb[1] * lum + 0.5) | 0);
        colorsU8[p3 + 2] = Math.min(255, (baseRgb[2] * lum + 0.5) | 0);
        scaleChar[p2] = baseScale * (0.92 + magNorm * 0.3);
      } else {
        const dim = dimBase + magNorm * dimGain;
        colorsU8[p3] = Math.min(255, (baseRgb[0] * dim + 22.5) | 0);
        colorsU8[p3 + 1] = Math.min(255, (baseRgb[1] * dim + 32.5) | 0);
        colorsU8[p3 + 2] = Math.min(255, (baseRgb[2] * dim + 44.5) | 0);
        scaleChar[p2] = baseScale * (0.78 + magNorm * 0.16);
      }
      updated = true;
    }
  }

  return updated;
}
