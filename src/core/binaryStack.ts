import { parseExpertSliceKey } from './moeKeys';

/** One real tensor per plane. No synthesized bytes or repeated texture tiles. */
export const STACK_SIZE = 5;
export const PREVIEW_BYTES = 60;
export const EDIT_BYTES = 8;

export function hasExpertSliceOverlayForTensor(keys: Iterable<string>, tensorName: string): boolean {
  for (const key of keys) {
    if (parseExpertSliceKey(key)?.tensorName === tensorName) return true;
  }
  return false;
}

export function getBitPlaneLockReason(
  conflict: boolean,
  readOnly: boolean,
  layerOverride: boolean,
  expertOverlay: boolean,
  rawOnly: boolean,
  wmapTile: boolean,
  hydrating: boolean,
): string | null {
  if (conflict) return 'Conflicting MoE projection';
  if (readOnly) return 'Read-only model';
  if (layerOverride) return 'Layer binary override active';
  if (expertOverlay) return 'MoE 3D expert edit on this tensor';
  if (rawOnly) return 'Raw-only tensor';
  if (wmapTile) return 'Tiled .wmap tensor';
  if (hydrating) return 'Loading tensor bytes…';
  return null;
}

export function resolveSyncedBitCursor(byte: number | null, lower: number, length: number): number | null {
  return byte !== null && Number.isInteger(byte) && lower >= 0 && byte >= lower && byte < length ? byte * 8 : null;
}

export function binaryRows(bytes: Uint8Array, preview?: Uint8Array): string[] {
  const sample = (bytes.length ? bytes : preview)?.subarray(0, PREVIEW_BYTES);
  if (!sample?.length) return [];
  const width = Math.ceil(Math.sqrt(sample.length / 2.4));
  const rows: string[] = [];
  for (let i = 0; i < sample.length; i += width) {
    rows.push(Array.from(sample.subarray(i, i + width), binary).join(' '));
  }
  return rows;
}

export function binary(value: number): string {
  return value.toString(2).padStart(8, '0');
}

export function stackStart(selected: number, count: number) {
  return Math.max(0, Math.min(selected - Math.floor(STACK_SIZE / 2), count - STACK_SIZE));
}

/** The visible byte number is relative to the selected tensor, including in a partial load. */
export function pageStart(index: number, length: number): number {
  return Math.floor(Math.max(0, Math.min(index, length - 1)) / EDIT_BYTES) * EDIT_BYTES;
}

export function canFlipByte(
  index: number, length: number, blockBytes: number, locked: boolean,
) {
  return !locked && Number.isSafeInteger(index) && index >= 0 && blockBytes > 0 &&
    (Math.floor(index / blockBytes) + 1) * blockBytes <= length;
}
