import { storedAtlasIdentities } from '../storage/storageTopology';
import { byteIndexForPhysicalCell } from './tensorEditor3DLayout';
import type { SliceRegion, TensorRecord, UnifiedModel } from '../types';

export type SpatialLevel =
  | 'model'
  | 'layer'
  | 'component'
  | 'tensor'
  | 'region'
  | 'weight'
  | 'byte'
  | 'bit';

export const SPATIAL_LEVEL_ORDER: readonly SpatialLevel[] = [
  'model',
  'layer',
  'component',
  'tensor',
  'region',
  'weight',
  'byte',
  'bit',
] as const;

export const SPATIAL_LEVEL_LABELS: Record<SpatialLevel, string> = {
  model: 'Model',
  layer: 'Layer',
  component: 'Component',
  tensor: 'Tensor',
  region: 'Region',
  weight: 'Weight',
  byte: 'Byte',
  bit: 'Bit',
};

export interface SpatialBreadcrumbItem {
  level: SpatialLevel;
  kindLabel: string;
  valueLabel: string;
  fullTitle: string;
  active: boolean;
  available: boolean;
}

export interface BuildSpatialBreadcrumbsInput {
  model: UnifiedModel;
  activeTensor: TensorRecord | null;
  resolvedDtype?: string;
  rawByteLength?: number;
  selectedRegion: SliceRegion;
  selectedCell: { row: number; col: number };
  selectedByteOffset: number | null;
  selectedBitIndex: number;
  activeLevel: SpatialLevel;
}

export function resolveActiveSpatialLevel(
  studioLens: string,
  editing3DTensorName: string | null,
  explicitLevel: SpatialLevel | null,
): SpatialLevel {
  if (editing3DTensorName) {
    if (explicitLevel === 'byte' || explicitLevel === 'bit') return explicitLevel;
    return 'bit';
  }
  if (studioLens === '3d-heightmap') {
    if (explicitLevel === 'region' || explicitLevel === 'weight') return explicitLevel;
    return 'weight';
  }
  if (studioLens === '3d-neurons') {
    if (explicitLevel === 'layer' || explicitLevel === 'component' || explicitLevel === 'tensor' || explicitLevel === 'weight') {
      return explicitLevel;
    }
    return 'tensor';
  }
  return explicitLevel ?? 'model';
}

function compactTensorLabel(name: string): string {
  if (name.length <= 28) return name;
  const parts = name.split('.');
  if (parts.length >= 2) {
    const tail = parts.slice(-2).join('.');
    if (tail.length <= 28) return `…${tail}`;
  }
  return `${name.slice(0, 12)}…${name.slice(-13)}`;
}

export function buildSpatialBreadcrumbs({
  model,
  activeTensor,
  resolvedDtype,
  rawByteLength,
  selectedRegion,
  selectedCell,
  selectedByteOffset,
  selectedBitIndex,
  activeLevel,
}: BuildSpatialBreadcrumbsInput): SpatialBreadcrumbItem[] {
  const identity = activeTensor ? storedAtlasIdentities([activeTensor])[0] : null;
  const effectiveByte =
    selectedByteOffset !== null
      ? selectedByteOffset
      : activeTensor
        ? byteIndexForPhysicalCell(
            activeTensor,
            resolvedDtype ?? activeTensor.dtype,
            selectedCell.row,
            selectedCell.col,
            selectedRegion.outerIndex,
            rawByteLength ?? activeTensor.byteLength,
          )
        : null;

  const hasTensor = activeTensor !== null;
  const hasByte = hasTensor && effectiveByte !== null;
  const bitNum = Math.max(0, Math.min(7, 7 - selectedBitIndex));

  const regionText =
    selectedRegion.rowEnd > selectedRegion.rowStart || selectedRegion.colEnd > selectedRegion.colStart
      ? `o${selectedRegion.outerIndex} r${selectedRegion.rowStart}–${selectedRegion.rowEnd}`
      : `outer ${selectedRegion.outerIndex}`;

  const entries: Record<SpatialLevel, [string, string, boolean]> = {
    model: [
      model.fileName.length > 24 ? `${model.fileName.slice(0, 21)}…` : model.fileName,
      `Model: ${model.fileName} (${model.arch})`,
      true,
    ],
    layer: [identity?.groupLabel ?? 'Global', `Layer: ${identity?.groupLabel ?? 'Global'}`, hasTensor],
    component: [identity?.role ?? 'Other', `Component: ${identity?.role ?? 'Other'}`, hasTensor],
    tensor: [
      activeTensor ? compactTensorLabel(activeTensor.name) : 'None',
      activeTensor ? `Tensor: ${activeTensor.name}` : 'No tensor selected',
      hasTensor,
    ],
    region: [
      hasTensor ? regionText : '—',
      hasTensor
        ? `Region: outer ${selectedRegion.outerIndex}, rows ${selectedRegion.rowStart}–${selectedRegion.rowEnd}, cols ${selectedRegion.colStart}–${selectedRegion.colEnd}`
        : 'No region selected',
      hasTensor,
    ],
    weight: [
      hasTensor ? `[${selectedCell.row}, ${selectedCell.col}]` : '—',
      hasTensor ? `Weight cell [${selectedCell.row}, ${selectedCell.col}]` : 'No weight selected',
      hasTensor,
    ],
    byte: [hasByte ? `+${effectiveByte}` : '—', hasByte ? `Byte offset +${effectiveByte}` : 'Byte offset unavailable', hasByte],
    bit: [hasByte ? `b${bitNum}` : '—', hasByte ? `Bit b${bitNum} (MSB index ${selectedBitIndex})` : 'Bit unavailable', hasByte],
  };

  return SPATIAL_LEVEL_ORDER.map((level) => {
    const [valueLabel, fullTitle, available] = entries[level];
    return {
      level,
      kindLabel: SPATIAL_LEVEL_LABELS[level],
      valueLabel,
      fullTitle,
      active: level === activeLevel,
      available,
    };
  });
}
