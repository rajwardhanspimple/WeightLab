/** One real tensor per plane. No synthesized bytes or repeated texture tiles. */
export const STACK_SIZE = 5;
export const PREVIEW_BYTES = 60;
export const EDIT_BYTES = 8;

export function binaryRows(bytes: Uint8Array, preview?: Uint8Array): string[] {
  const sample = (bytes.length ? bytes : preview)?.subarray(0, PREVIEW_BYTES);
  if (!sample?.length) return [];
  const width = Math.ceil(Math.sqrt(sample.length / 2.4));
  const rows: string[] = [];
  for (let i = 0; i < sample.length; i += width) {
    rows.push(Array.from(sample.subarray(i, i + width), byte => binary(byte)).join(' '));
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

export type BinaryStackMode = 'Layers' | 'Tensors' | 'Experts';

export function availableStackModes(hasExperts: boolean): readonly BinaryStackMode[] {
  return hasExperts ? ['Layers', 'Tensors', 'Experts'] : ['Layers', 'Tensors'];
}

export function scopedByteLength(members: ReadonlyArray<{ byteLength: number }>): number {
  return members.reduce((sum, member) => sum + member.byteLength, 0);
}

export interface SlicePagerBounds {
  start: number;
  end: number;
  relStart: number;
  relEnd: number;
  relOffset: number;
  sliceLength: number;
}

export function slicePagerBounds(offset: number, lower: number, length: number): SlicePagerBounds {
  const sliceLength = Math.max(0, length - lower);
  const relOffset = Math.max(0, Math.min(offset - lower, Math.max(0, sliceLength - 1)));
  const relStart = pageStart(relOffset, sliceLength);
  const start = lower + relStart;
  const end = Math.min(length, start + EDIT_BYTES);
  const relEnd = Math.max(relStart, end - 1 - lower);
  return { start, end, relStart, relEnd, relOffset, sliceLength };
}

export function resolveRelativeByteOffset(
  relativeByte: number, lower: number, length: number,
): number | null {
  const sliceLength = length - lower;
  if (!Number.isInteger(relativeByte) || relativeByte < 0 || relativeByte >= sliceLength) {
    return null;
  }
  return lower + relativeByte;
}

export function canFlipByte(
  index: number, length: number, blockBytes: number, locked: boolean,
) {
  return !locked && Number.isSafeInteger(index) && index >= 0 && blockBytes > 0 &&
    (Math.floor(index / blockBytes) + 1) * blockBytes <= length;
}
