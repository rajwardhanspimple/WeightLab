import { getDtypeSpecForName,storedBlockAddress,decodeTensorBytesToFloat32 } from '../formats/quantCodecs';
import { getMatrixDims, TensorRecord } from '../types';

export type TensorEditorViewMode = 'all-binary-hex' | 'binary-only' | 'hex-code';

export interface TensorByteDescriptor {
  byteIndex: number;
  fileOffset: number;
  byteValue: number;
  hex: string;
  bits: string; // 8-char MSB..LSB e.g. '01011010'
  blockIndex: number;
  offsetInBlock: number;
  blockBytes: number;
  blockElements: number;
  roleLabel: string;
  isHeaderByte: boolean;
  elementIndex: number;
  row: number;
  col: number;
  outerIndex:number;
  decodedFloat: number;
  decodedAvailable:boolean;
  decodedLabel:string;
  representativeSharedBlock:boolean;
  isModified: boolean;
  blastRadiusCount: number;
}

export interface TensorEditorPickHitbox {
  /** Byte index in raw tensor bytes */
  byteIndex: number;
  /** Optional bit index 0..7 (MSB..LSB) for direct 3D bit picking, or -1 for whole byte */
  bitIndex: number;
  center: [number, number, number];
  size: [number, number, number];
}

export interface TensorEditorSliceFrame {
  sliceIndex: number;
  startByte: number;
  endByte: number;
  z: number;
  width: number;
  height: number;
  isActiveSlice: boolean;
}

export interface TensorEditorLabel {
  text: string;
  subtext: string;
  position: [number, number, number];
  isHighlight?: boolean;
  scale?: number;
}

export interface TensorEditor3DSceneData {
  tensorName: string;
  dtype: string;
  totalBytes: number;
  totalBits: number;
  renderedBytes: number;
  glyphCount: number;
  sliceCount: number;
  bytesPerRow: number;
  rowsPerSlice: number;
  bytesPerSlice: number;
  activeSliceIndex: number;
  sliceStart: number;
  sliceEnd: number;
  firstRenderedByte: number;
  glyphsPerByte: number;
  sliceZPitch: number;
  positions: Float32Array;
  scaleChar: Float32Array;
  colorsU8: Uint8Array;
  /** Invisible interactive hitboxes on the active slice (individual bits + hex bytes) */
  pickHitboxes: TensorEditorPickHitbox[];
  /** Whole-slice quick-jump hitboxes for background slices */
  sliceHitboxes: { sliceIndex: number; center: [number, number, number]; size: [number, number, number] }[];
  sliceFrames: TensorEditorSliceFrame[];
  labels: TensorEditorLabel[];
  selectedByteBox: { center: [number, number, number]; size: [number, number, number] } | null;
  selectedBitBox: { center: [number, number, number]; size: [number, number, number] } | null;
}

/**
 * Describes a single raw byte inside any supported tensor dtype (GGUF quantized blocks or IEEE-754 scalars),
 * mapping it back to its exact block field, element [row, col], decoded float, and blast radius.
 */
export function byteIndexForPhysicalCell(tensor:TensorRecord,dtype:string,row:number,col:number,outerIndex:number,ownLength:number):number|null{
 if(tensor.isRawOnly||tensor.wmapTile)return null;
 const a=storedBlockAddress(tensor.logicalShape,dtype,row,col,outerIndex,ownLength);if(!a)return null;const i=a.indexInBlock;let off=0;
 switch(dtype.toUpperCase()){
 case "Q8_0":off=2+i;break;case "Q4_0":off=2+i%16;break;case "Q4_1":off=4+i%16;break;
 case "Q5_0":off=6+i%16;break;case "Q5_1":off=8+i%16;break;
 case "Q4_K":off=16+Math.floor(i/64)*32+i%32;break;case "Q5_K":off=48+Math.floor(i/64)*32+i%32;break;
 case "Q6_K":off=Math.floor(i/128)*64+i%64;break;case "NVFP4":off=4+Math.floor(i/16)*8+i%8;break;case "MXFP4":off=1+i%16;break;
 }
 return off<a.blockByteLength?a.blockStartByte+off:null;
}

export function describeTensorByte(
  tensor: TensorRecord,
  dtype: string,
  rawBytes: Uint8Array,
  baseRawBytes: Uint8Array | undefined,
  _floats: Float32Array,
  byteIndex: number,
): TensorByteDescriptor {
  if(!Number.isSafeInteger(byteIndex)||byteIndex<0||byteIndex>=rawBytes.length)throw new RangeError("Selected raw byte is unavailable");
  const safeByteIdx=byteIndex,byteValue=rawBytes[byteIndex];
  const hex = byteValue.toString(16).toUpperCase().padStart(2, '0');
  const bits = byteValue.toString(2).padStart(8, '0');
  const upper = dtype.toUpperCase();
  const spec = getDtypeSpecForName(dtype);
  const { rows,cols } = getMatrixDims(tensor.logicalShape);

  const blockBytes = Math.max(1, spec.bytesPerBlock);
  const blockElements = Math.max(1, spec.blockElements);
  const blockIndex = Math.floor(safeByteIdx / blockBytes);
  const offsetInBlock = safeByteIdx % blockBytes;

  const clampEl = (v: number) => Math.min(tensor.elementCount - 1, v);
  const remEl = (base: number, max: number) => Math.min(max, tensor.elementCount - base);
  const blk = `Block #${blockIndex}`;
  const sblk = `Superblock #${blockIndex}`;
  let isHeaderByte = false;
  let roleLabel = `${upper} byte +${offsetInBlock}`;
  let elementIndex = clampEl(blockIndex * blockElements);
  let blastRadiusCount = 1;

  if (upper === 'Q8_0' || upper === 'Q4_0') {
    if (offsetInBlock < 2) {
      isHeaderByte = true;
      roleLabel = `${blk} FP16 Scale d[${offsetInBlock}]`;
      elementIndex = clampEl(blockIndex * 32);
      blastRadiusCount = remEl(blockIndex * 32, 32);
    } else {
      const idx = offsetInBlock - 2;
      roleLabel = upper === 'Q8_0' ? `${blk} int8 qs[${idx}]` : `${blk} Q4 pair qs[${idx}] (el ${idx}/${idx + 16})`;
      elementIndex = clampEl(blockIndex * 32 + idx);
      blastRadiusCount = upper === 'Q8_0' ? 1 : 2;
    }
  } else if (upper === 'Q4_K') {
    if (offsetInBlock < 4) {
      isHeaderByte = true;
      roleLabel = offsetInBlock < 2 ? `${sblk} FP16 d[${offsetInBlock}]` : `${sblk} FP16 dmin[${offsetInBlock - 2}]`;
      elementIndex = clampEl(blockIndex * 256);
      blastRadiusCount = remEl(blockIndex * 256, 256);
    } else if (offsetInBlock < 16) {
      isHeaderByte = true;
      roleLabel = `${sblk} packed scales[${offsetInBlock - 4}]`;
      elementIndex = clampEl(blockIndex * 256);
      blastRadiusCount = 32;
    } else {
      const qsIdx = offsetInBlock - 16;
      const low = Math.floor(qsIdx / 32) * 64 + (qsIdx % 32);
      roleLabel = `${sblk} Q4_K pair qs[${qsIdx}] (el ${low}/${low + 32})`;
      elementIndex = clampEl(blockIndex * 256 + low);
      blastRadiusCount = 2;
    }
  } else if (upper === 'Q6_K') {
    if (offsetInBlock >= 208) {
      isHeaderByte = true;
      roleLabel = `${sblk} FP16 d[${offsetInBlock - 208}]`;
      elementIndex = clampEl(blockIndex * 256);
      blastRadiusCount = remEl(blockIndex * 256, 256);
    } else if (offsetInBlock >= 192) {
      isHeaderByte = true;
      roleLabel = `${sblk} int8 scale[${offsetInBlock - 192}]`;
      elementIndex = clampEl(blockIndex * 256 + (offsetInBlock - 192) * 16);
      blastRadiusCount = 16;
    } else if (offsetInBlock >= 128) {
      const qhIdx = offsetInBlock - 128;
      roleLabel = `${sblk} qh[${qhIdx}] (high 2 bits × 4 weights)`;
      elementIndex = clampEl(blockIndex * 256 + Math.floor(qhIdx / 32) * 128 + (qhIdx % 32));
      blastRadiusCount = 4;
    } else {
      const inHalf = offsetInBlock % 64;
      const wA = Math.floor(offsetInBlock / 64) * 128 + (inHalf >= 32 ? 32 : 0) + (inHalf % 32);
      roleLabel = `${sblk} ql[${offsetInBlock}] (low 4 bits for el ${wA}/${wA + 64})`;
      elementIndex = clampEl(blockIndex * 256 + wA);
      blastRadiusCount = 2;
    }
  } else if (upper === 'NVFP4') {
    if (offsetInBlock < 4) {
      isHeaderByte = true;
      roleLabel = `${blk} UE4M3 micro-scale d[${offsetInBlock}] (16w)`;
      elementIndex = clampEl(blockIndex * 64 + offsetInBlock * 16);
      blastRadiusCount = 16;
    } else {
      const qByte = offsetInBlock - 4;
      const wBase = Math.floor(qByte / 8) * 16 + (qByte % 8);
      roleLabel = `${blk} E2M1 FP4 pair qs[${qByte}] (el ${wBase}/${wBase + 8})`;
      elementIndex = clampEl(blockIndex * 64 + wBase);
      blastRadiusCount = 2;
    }
  } else if (upper === 'MXFP4') {
    if (offsetInBlock === 0) {
      isHeaderByte = true;
      roleLabel = `${blk} E8M0 shared exponent (32w)`;
      elementIndex = clampEl(blockIndex * 32);
      blastRadiusCount = remEl(blockIndex * 32, 32);
    } else {
      const pairIdx = offsetInBlock - 1;
      roleLabel = `${blk} E2M1 FP4 pair qs[${pairIdx}]`;
      elementIndex = clampEl(blockIndex * 32 + pairIdx);
      blastRadiusCount = 2;
    }
  } else if (upper === 'F16' || upper === 'BF16') {
    elementIndex = clampEl(Math.floor(safeByteIdx / 2));
    roleLabel = `${upper} scalar[${elementIndex}] ${offsetInBlock === 0 ? 'lo-byte (mantissa)' : 'hi-byte (sign+exp)'}`;
  } else if (upper === 'F32') {
    elementIndex = clampEl(Math.floor(safeByteIdx / 4));
    const names = ['b0 (mantissa lo)', 'b1 (mantissa mid)', 'b2 (exp/mant)', 'b3 (sign+exp hi)'];
    roleLabel = `F32 scalar[${elementIndex}] ${names[offsetInBlock] ?? ''}`;
  }

  const outerIndex=Math.floor(elementIndex/(rows*cols)),local=elementIndex-outerIndex*rows*cols,row=Math.floor(local/cols),col=local%cols;
  const start=blockIndex*blockBytes,complete=start+blockBytes<=rawBytes.length&&elementIndex>=0&&elementIndex<tensor.elementCount;
  let decodedFloat=NaN,decodedLabel="Unavailable";let decodedAvailable=false;
  if(complete&&!tensor.wmapTile){const block=rawBytes.subarray(start,start+blockBytes),dv=new DataView(block.buffer,block.byteOffset,block.byteLength);let exact:bigint|undefined;switch(upper){case "F64":decodedFloat=dv.getFloat64(0,true);break;case "I32":decodedFloat=dv.getInt32(0,true);break;case "U32":decodedFloat=dv.getUint32(0,true);break;case "I64":exact=dv.getBigInt64(0,true);break;case "U64":exact=dv.getBigUint64(0,true);break;default:if(!tensor.isRawOnly){const v=decodeTensorBytesToFloat32(block,upper,blockElements)[elementIndex-blockIndex*blockElements];if(v!==undefined){decodedFloat=v;decodedAvailable=true;}}}
    if(["F64","I32","U32"].includes(upper))decodedAvailable=true;if(exact!==undefined){decodedFloat=Number(exact);decodedLabel=exact.toString();decodedAvailable=true;}else if(decodedAvailable)decodedLabel=Object.is(decodedFloat,-0)?"-0":String(decodedFloat);}
  const representativeSharedBlock=blockElements>1;
  const isModified = Boolean(baseRawBytes && safeByteIdx < baseRawBytes.byteLength && baseRawBytes[safeByteIdx] !== byteValue);

  return {
    byteIndex: safeByteIdx,
    fileOffset: tensor.byteOffset + safeByteIdx,
    byteValue,
    hex,
    bits,
    blockIndex,
    offsetInBlock,
    blockBytes,
    blockElements,
    roleLabel,
    isHeaderByte,
    elementIndex,
    row,col,outerIndex,decodedFloat,decodedAvailable,decodedLabel,representativeSharedBlock,
    isModified,
    blastRadiusCount,
  };
}

/**
 * Formats a concise machine-code + binary representation line for the active byte & surrounding word.
 */
export function formatTensorBytecodeLine(
  desc: TensorByteDescriptor,
  rawBytes: Uint8Array,
): string {
  const rowBase = Math.floor(desc.byteIndex / 8) * 8;
  const hexParts: string[] = [];
  for (let i = 0; i < 8 && rowBase + i < rawBytes.byteLength; i++) {
    const b = rawBytes[rowBase + i];
    const h = b.toString(16).toUpperCase().padStart(2, '0');
    hexParts.push(rowBase + i === desc.byteIndex ? `[${h}]` : h);
  }
  return `0x${(desc.fileOffset-(desc.byteIndex-rowBase)).toString(16).toUpperCase().padStart(5,"0")}: ${hexParts.join(" ")} | 0b${desc.bits} | ${desc.representativeSharedBlock?"Block representative":"w"}[outer ${desc.outerIndex},${desc.row},${desc.col}]=${desc.decodedAvailable?desc.decodedLabel:"Unavailable"}`;
}

/**
 * Computes which [row, col] coordinates are affected when editing a given byte index.
 */
export function computeByteBlastRadiusCoords(
  tensor: TensorRecord,
  dtype: string,
  byteIndex: number,
): [number, number][] {
  const spec = getDtypeSpecForName(dtype);
  const { cols } = getMatrixDims(tensor.logicalShape);
  const blockIndex = Math.floor(byteIndex / Math.max(1, spec.bytesPerBlock));
  const startElem = blockIndex * spec.blockElements;
  const coords: [number, number][] = [];
  const limit = Math.min(tensor.elementCount, startElem + spec.blockElements);
  for (let e = startElem; e < limit; e++) {
    coords.push([Math.floor(e / Math.max(1, cols)), e % Math.max(1, cols)]);
  }
  return coords;
}

export interface TensorEditorGlyphRange {
  start: number;
  count: number;
}

export const TENSOR_EDITOR_BYTES_PER_ROW = 8;
export const TENSOR_EDITOR_ROWS_PER_SLICE = 16;
export const TENSOR_EDITOR_BYTES_PER_SLICE = TENSOR_EDITOR_BYTES_PER_ROW * TENSOR_EDITOR_ROWS_PER_SLICE;

function getTensorEditorHeaderLen(upper: string): number {
  return upper === 'NVFP4'
    ? 4
    : upper === 'MXFP4'
      ? 1
      : upper === 'Q8_0' || upper === 'Q4_0'
        ? 2
        : upper === 'Q4_K'
          ? 16
          : upper === 'Q6_K'
            ? 18
            : 0;
}

const BIT_PITCH = 0.21;
const BYTE_GAP = 0.22;
const BYTE_BIT_W = 8 * BIT_PITCH;
const HEX_PITCH = 0.23;
const HEX_BYTE_GAP = 0.2;
const ROW_PITCH = 0.42;
const TOTAL_PLANE_H = (TENSOR_EDITOR_ROWS_PER_SLICE - 1) * ROW_PITCH;
const BINARY_ZONE_W = TENSOR_EDITOR_BYTES_PER_ROW * (BYTE_BIT_W + BYTE_GAP) - BYTE_GAP;
const HEX_ZONE_W = TENSOR_EDITOR_BYTES_PER_ROW * (2 * HEX_PITCH + HEX_BYTE_GAP) - HEX_BYTE_GAP;

function getTensorEditorPlaneMetrics(
  viewMode: TensorEditorViewMode,
  visibleSliceCount: number,
  sliceSpread: number,
): readonly [number, number, number, number] {
  const zoneDivider = viewMode === 'all-binary-hex' ? 1.05 : 0;
  const totalPlaneW =
    viewMode === 'all-binary-hex'
      ? BINARY_ZONE_W + zoneDivider + HEX_ZONE_W
      : viewMode === 'binary-only'
        ? BINARY_ZONE_W
        : HEX_ZONE_W;
  const sliceZPitch = Math.max(0.75, Math.min(2.1, (16.0 / Math.max(4, visibleSliceCount)) * sliceSpread));
  const binaryLeftX = -totalPlaneW * 0.5;
  const hexLeftX = viewMode === 'all-binary-hex' ? binaryLeftX + BINARY_ZONE_W + zoneDivider : binaryLeftX;
  return [totalPlaneW, sliceZPitch, binaryLeftX, hexLeftX];
}

/**
 * Pure deterministic 3D builder for the dedicated Interactive 3D Tensor Binary & Code Editor.
 * Renders EVERY byte of the selected tensor as stacked 3D memory planes of live 0/1 binary bits
 * paired side-by-side with 3D Hex machine-code bytes (zero opaque walls), plus interactive
 * per-bit and per-byte 3D raycast hitboxes on the active focus slice!
 */
export function buildTensorEditor3DData(params: {
  tensor: TensorRecord;
  dtype: string;
  rawBytes: Uint8Array;
  baseRawBytes?: Uint8Array;
  floats: Float32Array;
  selectedByteIndex: number;
  selectedBitIndex: number; // 0..7 (MSB..LSB)
  viewMode: TensorEditorViewMode;
  sliceSpread?: number;
  maxVisibleSlices?: number;
  includeSelectionHighlight?: boolean;
}): TensorEditor3DSceneData {
  const {
    tensor,
    dtype,
    rawBytes,
    baseRawBytes,
    selectedByteIndex,
    selectedBitIndex,
    viewMode,
    sliceSpread = 1.0,
    maxVisibleSlices = 18,
    includeSelectionHighlight = true,
  } = params;

  const totalBytes = rawBytes.byteLength;
  const bytesPerRow = TENSOR_EDITOR_BYTES_PER_ROW; // 8 bytes = 64 bits + 16 hex chars per horizontal memory line
  const rowsPerSlice = TENSOR_EDITOR_ROWS_PER_SLICE; // 128 bytes = 1,024 live bits per crisp 3D memory plane
  const bytesPerSlice = TENSOR_EDITOR_BYTES_PER_SLICE;
  const totalSlices = Math.max(1, Math.ceil(totalBytes / bytesPerSlice));

  const selectionValid=Number.isSafeInteger(selectedByteIndex)&&selectedByteIndex>=0&&selectedByteIndex<totalBytes;
  const activeSliceIndex=selectionValid?Math.floor(selectedByteIndex/bytesPerSlice):0;
  const safeByte=includeSelectionHighlight&&selectionValid?selectedByteIndex:-1;

  // Choose a crisp 3D window of slices centered around the active editing slice
  // (for MicroLlama 4.3KB tensors = 34 slices; we can render ALL slices up to 64 directly = 100% of all bytes!)
  const renderAllSlices = totalBytes <= 12_288; // 100% exact for all tensors up to 12 KB (including all 4K Attention & 6K Emb/Head tensors!)
  let sliceStart = 0;
  let sliceEnd = totalSlices - 1;
  if (!renderAllSlices && totalSlices > maxVisibleSlices) {
    const half = Math.floor(maxVisibleSlices / 2);
    sliceStart = Math.max(0, Math.min(totalSlices - maxVisibleSlices, activeSliceIndex - half));
    sliceEnd = Math.min(totalSlices - 1, sliceStart + maxVisibleSlices - 1);
  }

  const visibleSliceCount = sliceEnd - sliceStart + 1;
  const spec = getDtypeSpecForName(dtype);
  const blockBytes = Math.max(1, spec.bytesPerBlock);

  // Count rendered bytes & exact glyphs per byte
  let renderedBytes = 0;
  for (let s = sliceStart; s <= sliceEnd; s++) {
    const sStart = s * bytesPerSlice;
    const sEnd = Math.min(totalBytes, sStart + bytesPerSlice);
    renderedBytes += Math.max(0, sEnd - sStart);
  }

  const glyphsPerByte = viewMode === 'all-binary-hex' ? 10 : viewMode === 'binary-only' ? 8 : 2;
  const glyphCount = renderedBytes * glyphsPerByte;

  const positions = new Float32Array(glyphCount * 3);
  const scaleChar = new Float32Array(glyphCount * 2);
  const colorsU8 = new Uint8Array(glyphCount * 3);

  const pickHitboxes: TensorEditorPickHitbox[] = [];
  const sliceHitboxes: { sliceIndex: number; center: [number, number, number]; size: [number, number, number] }[] = [];
  const sliceFrames: TensorEditorSliceFrame[] = [];
  const labels: TensorEditorLabel[] = [];

  // World layout metrics (generous readable spacing so EVERY bit and hex digit can be clicked & read!)
  const [totalPlaneW, sliceZPitch, binaryLeftX, hexLeftX] = getTensorEditorPlaneMetrics(
    viewMode,
    visibleSliceCount,
    sliceSpread,
  );

  let cursor = 0;

  // Position active slice cleanly near z = 0 (foreground-center) so camera focuses right onto it!
  for (let s = sliceStart; s <= sliceEnd; s++) {
    const relSlice = s - activeSliceIndex;
    // Active slice at z = 0; later slices recede into -Z depth, earlier slices sit gently behind or offset
    const z = -relSlice * sliceZPitch;
    const isActiveSlice = s === activeSliceIndex;

    const sStart = s * bytesPerSlice;
    const sEnd = Math.min(totalBytes, sStart + bytesPerSlice);

    sliceFrames.push({
      sliceIndex: s,
      startByte: sStart,
      endByte: Math.max(sStart, sEnd - 1),
      z,
      width: totalPlaneW + 1.0,
      height: TOTAL_PLANE_H + 0.9,
      isActiveSlice,
    });

    if (!isActiveSlice) {
      sliceHitboxes.push({
        sliceIndex: s,
        center: [0, 0, z],
        size: [totalPlaneW + 0.8, TOTAL_PLANE_H + 0.8, 0.25],
      });
    }

    // Add 3D slice header label on active slice; keep background slice tags cleanly off to the far-right margin
    const startHex = `0x${(tensor.byteOffset + sStart).toString(16).toUpperCase().padStart(5, '0')}`;
    const startBlk = Math.floor(sStart / blockBytes);
    if (isActiveSlice) {
      labels.push({
        text: `ACTIVE SLICE ${s + 1}/${totalSlices} · ${startHex} (BLK #${startBlk})`,
        subtext: `${tensor.name} · ${dtype} · ${viewMode === 'all-binary-hex' ? 'LIVE 0/1 BINARY + HEX BYTECODE' : viewMode.toUpperCase()}`,
        position: [0, TOTAL_PLANE_H * 0.5 + 0.85, z],
        isHighlight: true,
        scale: 0.96,
      });
    } else if ((s - sliceStart) % 6 === 0) {
      labels.push({
        text: `S${s + 1} · ${startHex}`,
        subtext: `bytes ${sStart}..${Math.max(sStart, sEnd - 1)}`,
        position: [totalPlaneW * 0.5 + 2.2, TOTAL_PLANE_H * 0.5 + 0.25, z],
        isHighlight: false,
        scale: 0.45,
      });
    }

    for (let byteIdx = sStart; byteIdx < sEnd; byteIdx++) {
      const localIdx = byteIdx - sStart;
      const rIdx = Math.floor(localIdx / bytesPerRow);
      const cIdx = localIdx % bytesPerRow;
      const y = TOTAL_PLANE_H * 0.5 - rIdx * ROW_PITCH;

      const byteBinLeftX = binaryLeftX + cIdx * (BYTE_BIT_W + BYTE_GAP);
      const byteHexLeftX = hexLeftX + cIdx * (2 * HEX_PITCH + HEX_BYTE_GAP);
      // Write XY positions & hitboxes; Z/scale/char/color are populated via patchTensorEditorByteGlyphs
      if (viewMode === 'all-binary-hex' || viewMode === 'binary-only') {
        for (let bit = 0; bit < 8; bit++) {
          const x = byteBinLeftX + bit * BIT_PITCH + BIT_PITCH * 0.5;
          const p3 = cursor * 3;
          positions[p3] = x;
          positions[p3 + 1] = y;
          cursor++;

          if (isActiveSlice) {
            pickHitboxes.push({
              byteIndex: byteIdx,
              bitIndex: bit,
              center: [x, y, z],
              size: [BIT_PITCH * 0.96, ROW_PITCH * 0.84, 0.22],
            });
          }
        }
      }

      if (viewMode === 'all-binary-hex' || viewMode === 'hex-code') {
        for (let nib = 0; nib < 2; nib++) {
          const x = byteHexLeftX + nib * HEX_PITCH + HEX_PITCH * 0.5;
          const p3 = cursor * 3;
          positions[p3] = x;
          positions[p3 + 1] = y;
          cursor++;
        }

        if (isActiveSlice) {
          pickHitboxes.push({
            byteIndex: byteIdx,
            bitIndex: -1,
            center: [byteHexLeftX + HEX_PITCH, y, z],
            size: [2 * HEX_PITCH + 0.08, ROW_PITCH * 0.84, 0.22],
          });
        }
      }
    }
  }

  // Row-offset margin labels along the left edge of the active slice
  const activeStart = activeSliceIndex * bytesPerSlice;
  for (let r = 0; r < rowsPerSlice; r += 2) {
    const rowByte = activeStart + r * bytesPerRow;
    if (rowByte >= totalBytes) break;
    const y = TOTAL_PLANE_H * 0.5 - r * ROW_PITCH;
    const blk = Math.floor(rowByte / blockBytes);
    labels.push({
      text: `0x${(tensor.byteOffset + rowByte).toString(16).toUpperCase().padStart(5, '0')}`,
      subtext: `B${rowByte} · #${blk}`,
      position: [-totalPlaneW * 0.5 - 2.3, y, 0],
      isHighlight: safeByte >= rowByte && safeByte < rowByte + bytesPerRow,
      scale: 0.46,
    });
  }

  // Column section titles above the active slice
  if (viewMode === 'all-binary-hex') {
    labels.push(
      {
        text: 'RAW BINARY BITS (0/1)',
        subtext: '8 bytes × 8 bits / row · click any bit',
        position: [binaryLeftX + BINARY_ZONE_W * 0.5, TOTAL_PLANE_H * 0.5 + 1.65, 0],
        scale: 0.65,
      },
      {
        text: 'HEX BYTECODE',
        subtext: 'raw hex machine bytes',
        position: [hexLeftX + HEX_ZONE_W * 0.5, TOTAL_PLANE_H * 0.5 + 1.65, 0],
        scale: 0.65,
      },
    );
  }

  const sceneData: TensorEditor3DSceneData = {
    tensorName: tensor.name,
    dtype,
    totalBytes,
    totalBits: totalBytes * 8,
    renderedBytes,
    glyphCount: cursor,
    sliceCount: totalSlices,
    bytesPerRow,
    rowsPerSlice,
    bytesPerSlice,
    activeSliceIndex,
    sliceStart,
    sliceEnd,
    firstRenderedByte: sliceStart * bytesPerSlice,
    glyphsPerByte,
    sliceZPitch,
    positions,
    scaleChar,
    colorsU8,
    pickHitboxes,
    sliceHitboxes,
    sliceFrames,
    labels,
    selectedByteBox: null,
    selectedBitBox: null,
  };
  patchTensorEditorByteGlyphs({
    sceneData,
    dtype,
    rawBytes,
    baseRawBytes,
    viewMode,
    selectedByteIndex: safeByte,
    selectedBitIndex,
  });
  if (safeByte >= 0) {
    const boxes = computeTensorEditorSelectionBoxes({
      sceneData,
      viewMode,
      selectedByteIndex: safeByte,
      selectedBitIndex,
    });
    sceneData.selectedByteBox = boxes.selectedByteBox;
    sceneData.selectedBitBox = boxes.selectedBitBox;
  }
  return sceneData;
}

/**
 * Computes the 3D wireframe cursor boxes for the selected byte and bit in O(1) without rebuilding sceneData.
 */
export function computeTensorEditorSelectionBoxes(params: {
  sceneData: TensorEditor3DSceneData;
  viewMode: TensorEditorViewMode;
  selectedByteIndex: number;
  selectedBitIndex: number;
}): {
  selectedByteBox: { center: [number, number, number]; size: [number, number, number] } | null;
  selectedBitBox: { center: [number, number, number]; size: [number, number, number] } | null;
} {
  const { sceneData, viewMode, selectedByteIndex, selectedBitIndex } = params;
  if (
    !Number.isSafeInteger(selectedByteIndex) ||
    selectedByteIndex < sceneData.firstRenderedByte ||
    selectedByteIndex >= sceneData.firstRenderedByte + sceneData.renderedBytes
  ) {
    return { selectedByteBox: null, selectedBitBox: null };
  }

  const visibleSliceCount = sceneData.sliceEnd - sceneData.sliceStart + 1;
  const [, , binaryLeftX, hexLeftX] = getTensorEditorPlaneMetrics(viewMode, visibleSliceCount, 1.0);

  const s = Math.floor(selectedByteIndex / sceneData.bytesPerSlice);
  const relSlice = s - sceneData.activeSliceIndex;
  const z = -relSlice * sceneData.sliceZPitch;
  const localIdx = selectedByteIndex - s * sceneData.bytesPerSlice;
  const rIdx = Math.floor(localIdx / sceneData.bytesPerRow);
  const cIdx = localIdx % sceneData.bytesPerRow;
  const y = TOTAL_PLANE_H * 0.5 - rIdx * ROW_PITCH;
  const byteBinLeftX = binaryLeftX + cIdx * (BYTE_BIT_W + BYTE_GAP);
  const byteHexLeftX = hexLeftX + cIdx * (2 * HEX_PITCH + HEX_BYTE_GAP);

  let selectedByteBox: { center: [number, number, number]; size: [number, number, number] } | null = null;
  let selectedBitBox: { center: [number, number, number]; size: [number, number, number] } | null = null;

  if (viewMode === 'all-binary-hex' || viewMode === 'binary-only') {
    selectedByteBox = {
      center: [byteBinLeftX + BYTE_BIT_W * 0.5, y, z + 0.03],
      size: [BYTE_BIT_W + 0.12, ROW_PITCH * 0.9, 0.18],
    };
    if (selectedBitIndex >= 0 && selectedBitIndex < 8) {
      const x = byteBinLeftX + selectedBitIndex * BIT_PITCH + BIT_PITCH * 0.5;
      selectedBitBox = {
        center: [x, y, z + 0.06],
        size: [BIT_PITCH * 1.15, ROW_PITCH * 0.82, 0.16],
      };
    }
  } else {
    selectedByteBox = {
      center: [byteHexLeftX + HEX_PITCH, y, z + 0.03],
      size: [2 * HEX_PITCH + 0.14, ROW_PITCH * 0.9, 0.18],
    };
  }

  return { selectedByteBox, selectedBitBox };
}

/**
 * Collects the minimal set of visible byte indices affected by a selection change and/or raw byte edits.
 */
export function collectDirtyEditorByteIndices(params: {
  sceneData: TensorEditor3DSceneData;
  dtype: string;
  prevByteIndex: number;
  nextByteIndex: number;
  editedByteIndices?: Iterable<number>;
}): number[] {
  const { sceneData, dtype, prevByteIndex, nextByteIndex, editedByteIndices } = params;
  const minByte = sceneData.firstRenderedByte;
  const maxByte = minByte + sceneData.renderedBytes;
  const activeStart = sceneData.activeSliceIndex * sceneData.bytesPerSlice;
  const activeEnd = Math.min(maxByte, activeStart + sceneData.bytesPerSlice);

  const dirty = new Set<number>();
  const addIfVisible = (idx: number) => {
    if (idx >= minByte && idx < maxByte) dirty.add(idx);
  };

  addIfVisible(prevByteIndex);
  addIfVisible(nextByteIndex);

  const spec = getDtypeSpecForName(dtype);
  if (spec.blockElements > 1) {
    const blockBytes = Math.max(1, spec.bytesPerBlock);
    const addBlockOnActiveSlice = (byteIdx: number) => {
      if (byteIdx < 0) return;
      const blk = Math.floor(byteIdx / blockBytes);
      const start = Math.max(activeStart, blk * blockBytes);
      const end = Math.min(activeEnd, (blk + 1) * blockBytes);
      for (let b = start; b < end; b++) dirty.add(b);
    };
    const prevBlk = prevByteIndex >= 0 ? Math.floor(prevByteIndex / blockBytes) : -1;
    const nextBlk = nextByteIndex >= 0 ? Math.floor(nextByteIndex / blockBytes) : -1;
    if (prevBlk !== nextBlk) {
      addBlockOnActiveSlice(prevByteIndex);
      addBlockOnActiveSlice(nextByteIndex);
    }
  }

  if (editedByteIndices) {
    for (const idx of editedByteIndices) {
      addIfVisible(idx);
    }
  }

  return Array.from(dirty).sort((a, b) => a - b);
}

/**
 * Patches ONLY the specified byte indices (or all rendered bytes if omitted) in `sceneData.positions` (Z offset),
 * `sceneData.scaleChar`, and `sceneData.colorsU8` in place, returning merged contiguous glyph ranges for `BufferAttribute.addUpdateRange`.
 */
export function patchTensorEditorByteGlyphs(params: {
  sceneData: TensorEditor3DSceneData;
  dtype: string;
  rawBytes: Uint8Array;
  baseRawBytes?: Uint8Array;
  viewMode: TensorEditorViewMode;
  selectedByteIndex: number;
  selectedBitIndex: number;
  dirtyByteIndices?: number[];
}): TensorEditorGlyphRange[] {
  const {
    sceneData,
    dtype,
    rawBytes,
    baseRawBytes,
    viewMode,
    selectedByteIndex,
    selectedBitIndex,
    dirtyByteIndices,
  } = params;

  if (sceneData.glyphCount === 0 || (dirtyByteIndices && dirtyByteIndices.length === 0)) return [];

  const minByte = sceneData.firstRenderedByte;
  const maxByte = minByte + sceneData.renderedBytes;
  const glyphsPerByte = sceneData.glyphsPerByte;
  const bytesPerSlice = sceneData.bytesPerSlice;
  const activeSliceIndex = sceneData.activeSliceIndex;
  const sliceZPitch = sceneData.sliceZPitch;

  const spec = getDtypeSpecForName(dtype);
  const upper = dtype.toUpperCase();
  const blockBytes = Math.max(1, spec.bytesPerBlock);
  const headerLen = getTensorEditorHeaderLen(upper);
  const safeByte =
    Number.isSafeInteger(selectedByteIndex) && selectedByteIndex >= 0 && selectedByteIndex < rawBytes.byteLength
      ? selectedByteIndex
      : -1;
  const selectedBlockIndex = safeByte >= 0 ? Math.floor(safeByte / blockBytes) : -1;

  const { positions, scaleChar, colorsU8 } = sceneData;
  const ranges: TensorEditorGlyphRange[] = [];
  const count = dirtyByteIndices ? dirtyByteIndices.length : sceneData.renderedBytes;

  for (let d = 0; d < count; d++) {
    const byteIdx = dirtyByteIndices ? dirtyByteIndices[d] : minByte + d;
    if (byteIdx < minByte || byteIdx >= maxByte || byteIdx >= rawBytes.byteLength) continue;

    const s = Math.floor(byteIdx / bytesPerSlice);
    const relSlice = s - activeSliceIndex;
    const z = -relSlice * sliceZPitch;
    const isActiveSlice = s === activeSliceIndex;
    const depthFade = isActiveSlice ? 1.0 : Math.max(0.32, 1.0 - Math.abs(relSlice) * 0.12);

    const byteVal = rawBytes[byteIdx];
    const isModified = Boolean(baseRawBytes && byteIdx < baseRawBytes.byteLength && baseRawBytes[byteIdx] !== byteVal);
    const offInBlk = byteIdx % blockBytes;
    const isHeader = headerLen > 0 && (upper === 'Q6_K' ? offInBlk >= 192 : offInBlk < headerLen);
    const isSelectedByte = byteIdx === safeByte;
    const isSameBlockAsSelected = Math.floor(byteIdx / blockBytes) === selectedBlockIndex && spec.blockElements > 1;

    const glyphStart = (byteIdx - minByte) * glyphsPerByte;
    let cursor = glyphStart;
    const brightRgb: [number, number, number] = isSelectedByte
      ? [64, 245, 255]
      : isModified
        ? [255, 178, 28]
        : isSameBlockAsSelected && isActiveSlice
          ? [245, 198, 72]
          : isHeader
            ? [248, 212, 92]
            : [52, 211, 238];
    const dimRgb: [number, number, number] = isSelectedByte
      ? [22, 130, 155]
      : isModified
        ? [132, 82, 14]
        : isSameBlockAsSelected && isActiveSlice
          ? [96, 84, 42]
          : isHeader
            ? [90, 82, 46]
            : [28, 52, 74];

    if (viewMode === 'all-binary-hex' || viewMode === 'binary-only') {
      const scaleBase = isActiveSlice ? 0.2 : 0.155;
      for (let bit = 0; bit < 8; bit++) {
        const isOne = ((byteVal >> (7 - bit)) & 1) === 1;
        const isSelectedBit = isSelectedByte && bit === selectedBitIndex;
        const p3 = cursor * 3;
        const p2 = cursor * 2;
        positions[p3 + 2] = z + (isSelectedBit ? 0.08 : isSelectedByte ? 0.04 : 0);
        scaleChar[p2] = isSelectedBit ? scaleBase * 1.38 : isOne ? scaleBase * 1.06 : scaleBase * 0.88;
        scaleChar[p2 + 1] = isOne ? 1 : 0;
        if (isSelectedBit) {
          colorsU8[p3] = colorsU8[p3 + 1] = colorsU8[p3 + 2] = 255;
        } else {
          const src = isOne ? brightRgb : dimRgb;
          colorsU8[p3] = Math.round(src[0] * depthFade);
          colorsU8[p3 + 1] = Math.round(src[1] * depthFade);
          colorsU8[p3 + 2] = Math.round(src[2] * depthFade);
        }
        cursor++;
      }
    }

    if (viewMode === 'all-binary-hex' || viewMode === 'hex-code') {
      const hexRgb: [number, number, number] = isSelectedByte
        ? [64, 245, 255]
        : isModified
          ? [255, 178, 28]
          : isHeader
            ? [248, 212, 92]
            : [52, 211, 153];
      for (let nib = 0; nib < 2; nib++) {
        const val = nib === 0 ? (byteVal >> 4) & 0xf : byteVal & 0xf;
        const p3 = cursor * 3;
        const p2 = cursor * 2;
        positions[p3 + 2] = z + (isSelectedByte ? 0.04 : 0);
        scaleChar[p2] = isActiveSlice ? (isSelectedByte ? 0.24 : 0.205) : 0.155;
        scaleChar[p2 + 1] = val;
        const lum = (0.65 + (val / 15) * 0.35) * depthFade;
        colorsU8[p3] = Math.min(255, Math.round(hexRgb[0] * lum));
        colorsU8[p3 + 1] = Math.min(255, Math.round(hexRgb[1] * lum));
        colorsU8[p3 + 2] = Math.min(255, Math.round(hexRgb[2] * lum));
        cursor++;
      }
    }

    const last = ranges.length > 0 ? ranges[ranges.length - 1] : null;
    if (last && last.start + last.count === glyphStart) last.count += glyphsPerByte;
    else ranges.push({ start: glyphStart, count: glyphsPerByte });
  }

  return ranges;
}
